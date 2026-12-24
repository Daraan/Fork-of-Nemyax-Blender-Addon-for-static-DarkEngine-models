//! Ordering strategies behind one trait, and the conflict-driven driver they share
//! (core.md 5.2, 5.3).
//!
//! Objective, in this order: correct draw order, fit the limits, the smallest final file
//! (fewest new faces from cuts), then fewer split nodes, then a balanced tree.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::census::{self, Census, Face};
use crate::conflict::Graph;
use crate::geom::{BACK, FRONT, Geo, Poly, PolyId, V3, dot, len, sub};
use crate::{FLAG_UNTEXTURED, OwnLists};

/// Semantic tree of one subobject. `neg`/`pos` are the two sides of plane `plane` of the
/// kernel: the plane of that input polygon, or a free plane (`Geo::add_plane`) if the id is
/// not below the number of input polygons; `before`/`after` are drawn before and after both subtrees.
#[derive(Clone, Debug, PartialEq)]
pub enum Tree {
    List(Vec<PolyId>),
    Split { plane: u32, neg: Box<Tree>, pos: Box<Tree>, before: Vec<PolyId>, after: Vec<PolyId> },
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Edges and cyclic components of the conflict graph over each subobject's whole set.
    pub conflict_edges: usize,
    pub cyclic_sccs: usize,
    /// Tree nodes where no plane could separate a cycle; the list there may be mis-ordered.
    pub unresolved: usize,
    /// Builds the search finished on the subobject that got the fewest, restart 0 included;
    /// 0 if no subobject needed a search.
    pub restarts_done: usize,
    /// Cuts where the face that gave the plane really touches the face it cut. The rest were
    /// cut by the infinite plane only.
    pub cuts_touching: usize,
    /// Pairs of faces of a subobject's whole set that straddle each other's plane (a forced
    /// conflict cycle of two), and how many of those really touch.
    pub mutual_pairs: usize,
    pub mutual_touching: usize,
    /// Cuts that every correct tree needs at least. Two faces that touch cannot be ordered
    /// until one is cut along the line their planes share, and one cut of a face serves only
    /// the partners that meet it on that line. Counted over touching pairs of which no two
    /// share such a (face, line) cut.
    pub min_cuts: usize,
    /// `lookahead` reached its deadline and picked the remaining planes as greedy does.
    pub time_up: bool,
    /// Faces that crossed a split plane and were left whole (`params.keep_whole`).
    pub kept_whole: usize,
    /// Measure-only counters (`params.census`).
    pub census: Census,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.conflict_edges += o.conflict_edges;
        self.cyclic_sccs += o.cyclic_sccs;
        self.unresolved += o.unresolved;
        self.cuts_touching += o.cuts_touching;
        self.mutual_pairs += o.mutual_pairs;
        self.mutual_touching += o.mutual_touching;
        self.min_cuts += o.min_cuts;
        self.time_up |= o.time_up;
        self.kept_whole += o.kept_whole;
        self.census.add(&o.census);
    }
}

/// Shared services of a build: the geometry kernel and the settings every strategy obeys.
pub struct Env<'a> {
    pub geo: &'a mut Geo,
    /// Flags per input polygon.
    pub flags: &'a [u8],
    pub eps: f64,
    pub subobject: u32,
    pub own_lists: OwnLists,
    /// Also try split planes that are no polygon's plane and cut nothing (`params.free_planes`).
    pub free_planes: bool,
    /// Also try such planes along the normals of the node's faces and 13 fixed directions,
    /// at the offset that cuts nothing (`params.sweep_planes`).
    pub sweep_planes: u8,
    /// Leave a face that crosses the split plane whole in one child where no pair is drawn
    /// wrongly for it (`params.keep_whole`); the tree is then right pair by pair, but a face
    /// may reach out of its node's cell.
    pub keep_whole: bool,
    pub stats: &'a mut Stats,
}

/// One ordering approach. Receives the order-sensitive polygons of one subobject.
pub trait Strategy: Sync {
    fn name(&self) -> &'static str;
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree;
}

/// A split plane the driver could use at one tree node, with what it would do to the set.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Index into the node's polygon set of a polygon that lies on the plane.
    pub member: usize,
    /// File bytes the cuts would add (cost model of core.md 5.2).
    pub cut_bytes: u64,
    pub cuts: u32,
    pub neg: u32,
    pub pos: u32,
    /// Polygons on the plane that face the way it does, the candidate's own included.
    pub facing: u32,
    /// Set for a free plane: no polygon lies on it by construction and `member` is past the set.
    pub free: Option<Free>,
}

/// A split plane that is no polygon's plane, found between two faces that do not touch.
#[derive(Clone, Debug)]
pub struct Free {
    pub plane: [f64; 4],
    /// Per set member: -1 / +1 for the side it goes to.
    pub side: Vec<i8>,
}

/// Pairs of faces per node that free planes are derived from, and free planes kept per node.
const FREE_PAIRS: usize = 512;
const FREE_KEEP: usize = 8;

/// One tree node's polygon set, analysed: what a plane picker sees.
pub struct Node<'a> {
    pub set: &'a [PolyId],
    pub graph: Graph,
    /// Per set member: on a conflict cycle.
    pub cyclic: Vec<bool>,
    pub sccs: usize,
    /// Per set member: id of its strongly connected component.
    pub group: Vec<u32>,
    /// Seconds spent on the conflict graph.
    pub graph_seconds: f64,
    /// Members drawn before and after both subtrees; they need no plane.
    pub before: Vec<usize>,
    pub after: Vec<usize>,
    /// Set members the plane has to partition (the cyclic middle).
    pub middle: Vec<usize>,
    pub candidates: Vec<Candidate>,
}

impl<'a> Node<'a> {
    /// `stop`: the conflict-driven rules (stop when acyclic, peel before and after, planes of
    /// cyclic polygons only). Without it every polygon plane is a candidate and nothing is
    /// peeled: the classic BSP.
    pub fn new(set: &'a [PolyId], env: &Env<'_>, stop: bool) -> Node<'a> {
        let t = Instant::now();
        let graph = Graph::new(env.geo, set, env.eps);
        let graph_seconds = t.elapsed().as_secs_f64();
        let (cyclic, sccs, group) = graph.cyclic();
        let mut node = Node { set, graph, cyclic, sccs, group, graph_seconds, before: Vec::new(), after: Vec::new(), middle: Vec::new(), candidates: Vec::new() };
        if stop && sccs == 0 {
            return node;
        }
        // Peel: what can be drawn before every cycle, and what after every cycle, needs no plane.
        let from_cycle = node.graph.reach(&node.cyclic, true);
        let to_cycle = node.graph.reach(&node.cyclic, false);
        for i in 0..set.len() {
            if stop && !from_cycle[i] && env.own_lists != OwnLists::Untrusted {
                node.before.push(i);
            } else if stop && from_cycle[i] && !to_cycle[i] && env.own_lists == OwnLists::BeforeChildrenAfter {
                node.after.push(i);
            } else {
                node.middle.push(i);
            }
        }
        // Candidate planes, one per distinct plane: first the planes of polygons on a cycle
        // (all polygon planes without `stop`). `clean`: only a plane that cuts nothing.
        let (g, mut seen) = (&node.graph, HashSet::new());
        let mut rate = |c: usize, clean: bool| -> Option<Candidate> {
            let src = env.geo.polys[set[c] as usize].src;
            if !seen.insert(env.geo.planes[src as usize].map(f64::to_bits)) {
                return None;
            }
            let mut cand = Candidate { member: c, cut_bytes: 0, cuts: 0, neg: 0, pos: 0, facing: 0, free: None };
            for &m in &node.middle {
                match g.cls[c * g.n + m] {
                    x if x == FRONT => cand.pos += 1,
                    x if x == BACK => cand.neg += 1,
                    0 => {
                        if facing(env.geo, set[c], set[m]) > 0 {
                            cand.pos += 1;
                            cand.facing += 1;
                        } else {
                            cand.neg += 1;
                        }
                    }
                    _ if clean => return None,
                    _ => {
                        let poly = &env.geo.polys[set[m] as usize];
                        let signs = env.geo.signs(src, poly, env.eps);
                        cand.cut_bytes += match Geo::cut_plan(&signs) {
                            Some(plan) => cut_bytes_of(poly.verts.len(), &plan, env.flags[poly.src as usize] & FLAG_UNTEXTURED != 0),
                            None => UNCUTTABLE,
                        };
                        cand.cuts += 1;
                        cand.neg += 1;
                        cand.pos += 1;
                    }
                }
            }
            (cand.neg > 0 && cand.pos > 0).then_some(cand)
        };
        let mut on_cycle = vec![false; set.len()];
        for &c in node.middle.iter().filter(|&&i| !stop || node.cyclic[i]) {
            on_cycle[c] = true;
            node.candidates.extend(rate(c, false));
        }
        // Where every such plane has to cut something, the plane of any other polygon of the set
        // will do if it cuts nothing and has part of the middle on each side: an opaque face
        // between two groups of cards, a wall between two bottles. That polygon may itself be
        // peeled off into the before or after list; only its plane is used.
        if stop && node.candidates.iter().all(|c| c.cut_bytes > 0) {
            let clean: Vec<Candidate> = (0..set.len()).filter(|&c| !on_cycle[c]).filter_map(|c| rate(c, true)).collect();
            node.candidates.extend(clean);
        }
        // free planes only where every polygon plane has to cut something
        let all_cut = stop && node.candidates.iter().all(|c| c.cut_bytes > 0);
        if all_cut && env.free_planes {
            node.add_free_planes(env);
        }
        if all_cut && env.sweep_planes > 0 {
            node.add_sweep_planes(env);
        }
        node
    }

    /// Adds planes that cut nothing and pass between two faces on a cycle which straddle each
    /// other's plane without touching. (Free planes that cut something were tried too: greedy
    /// and lookahead both got worse with them on the foliage model and on DTrees.) Such a pair is a forced cycle for polygon planes, and
    /// a plane between two convex faces that do not meet always exists: its normal is the
    /// cross product of an edge of one and an edge of the other.
    fn add_free_planes(&mut self, env: &Env<'_>) {
        let (g, set, geo, both) = (&self.graph, self.set, &*env.geo, FRONT | BACK);
        let cyc: Vec<usize> = self.middle.iter().copied().filter(|&i| self.cyclic[i]).collect();
        let mut pairs = Vec::new();
        for (k, &i) in cyc.iter().enumerate() {
            for &j in &cyc[k + 1..] {
                if g.cls[i * g.n + j] == both && g.cls[j * g.n + i] == both && !geo.touches(&geo.polys[set[i] as usize], &geo.polys[set[j] as usize], env.eps) {
                    pairs.push((i, j));
                }
            }
        }
        let points = |i: usize| geo.polys[set[i] as usize].verts.iter().map(|&v| geo.pos[v as usize]).collect::<Vec<V3>>();
        let span = |pts: &[V3], axis: &V3| pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(dot(axis, p)), hi.max(dot(axis, p))));
        let (mut seen, mut found) = (HashSet::new(), Vec::new());
        for &(i, j) in pairs.iter().step_by(pairs.len().div_ceil(FREE_PAIRS).max(1)) {
            let (a, b) = (points(i), points(j));
            let gap = 4.0 * geo.band(geo.polys[set[i] as usize].src, geo.polys[set[j] as usize].src, env.eps);
            for ea in 0..a.len() {
                for eb in 0..b.len() {
                    let (u, v) = (sub(&a[(ea + 1) % a.len()], &a[ea]), sub(&b[(eb + 1) % b.len()], &b[eb]));
                    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                    if len(&n) < 1e-12 {
                        continue;
                    }
                    let n = n.map(|x| x / len(&n));
                    let ((a0, a1), (b0, b1)) = (span(&a, &n), span(&b, &n));
                    // a on the negative side, b on the positive side, the plane halfway between
                    let (n, d) = if b0 - a1 > gap {
                        (n, -(a1 + b0) / 2.0)
                    } else if a0 - b1 > gap {
                        (n.map(|x| -x), (b1 + a0) / 2.0)
                    } else {
                        continue;
                    };
                    // the f32 values that get written are the plane; "+ 0.0" turns -0.0 into 0.0,
                    // so the writer's byte-wise normal table does not get (-0, 1, -0) next to (0, 1, 0)
                    let plane = [n[0], n[1], n[2], d].map(|x| (x as f32) as f64 + 0.0);
                    if !seen.insert(plane.map(f64::to_bits)) {
                        continue;
                    }
                    // a whole face on each side, so both children are smaller than this set
                    found.extend(self.free_candidate(plane, env).filter(|c| c.free.as_ref().is_some_and(|f| f.side[i] == -1 && f.side[j] == 1)));
                }
            }
        }
        self.keep_free(found);
    }

    /// A plane that is no polygon's plane as a candidate, if it cuts nothing: the side of
    /// every member of the middle.
    fn free_candidate(&self, plane: [f64; 4], env: &Env<'_>) -> Option<Candidate> {
        let (geo, set) = (&*env.geo, self.set);
        let mut cand = Candidate { member: 0, cut_bytes: 0, cuts: 0, neg: 0, pos: 0, facing: 0, free: None };
        let mut side = vec![0i8; set.len()];
        for &m in &self.middle {
            let poly = &geo.polys[set[m] as usize];
            let signs = geo.signs_at(&plane, env.eps + geo.dev[poly.src as usize], poly);
            side[m] = match (signs.contains(&1), signs.contains(&-1)) {
                (true, true) => return None,
                (true, false) => 1,
                (false, true) => -1,
                // lies in the plane: to the side it faces, as for polygon planes
                (false, false) => {
                    let pl = &geo.planes[poly.src as usize];
                    if dot(&[plane[0], plane[1], plane[2]], &[pl[0], pl[1], pl[2]]) >= 0.0 { 1 } else { -1 }
                }
            };
            cand.neg += (side[m] < 0) as u32;
            cand.pos += (side[m] > 0) as u32;
        }
        cand.free = Some(Free { plane, side });
        Some(cand)
    }

    /// Keeps the best balanced of the free planes found, numbered after the set's members.
    fn keep_free(&mut self, mut found: Vec<Candidate>) {
        found.sort_by_key(|c| c.neg.abs_diff(c.pos));
        found.truncate(FREE_KEEP);
        let first = self.set.len() + self.candidates.iter().filter(|c| c.free.is_some()).count();
        for (k, mut cand) in found.into_iter().enumerate() {
            cand.member = first + k;
            self.candidates.push(cand);
        }
    }

    /// Adds planes that cut nothing along the normals of the node's own faces (a shifted copy
    /// of a face's plane reuses its stored normal) and along 13 fixed directions, each at
    /// the offset that splits the faces most evenly with a whole cyclic face on each side.
    fn add_sweep_planes(&mut self, env: &Env<'_>) {
        let (geo, set) = (&*env.geo, self.set);
        let poly = |m: usize| &geo.polys[set[m] as usize];
        let mut seen = HashSet::new();
        let normals = self.middle.iter().map(|&m| {
            let pl = geo.planes[poly(m).src as usize];
            [pl[0], pl[1], pl[2]]
        });
        let dirs: Vec<V3> = normals.filter(|_| env.sweep_planes > 1).chain(census::fixed_directions()).filter(|n| seen.insert(n.map(f64::to_bits)) && seen.insert(n.map(|x| (-x).to_bits()))).collect();
        let (mut planes, mut found) = (HashSet::new(), Vec::new());
        for n in dirs {
            let spans: Vec<(f64, f64, bool)> = self
                .middle
                .iter()
                .map(|&m| {
                    let (lo, hi) = census::span(geo, poly(m), &n, env.eps + geo.dev[poly(m).src as usize]);
                    (lo, hi, self.cyclic[m])
                })
                .collect();
            let Some(t) = census::gap(&spans) else { continue };
            // the f32 values that get written are the plane, without negative zeros
            let plane = [n[0], n[1], n[2], -t].map(|x| (x as f32) as f64 + 0.0);
            if !planes.insert(plane.map(f64::to_bits)) {
                continue;
            }
            // after rounding it must still cut nothing and leave a cyclic face on each side
            let whole = |c: &Candidate, s: i8| c.free.as_ref().is_some_and(|f| self.middle.iter().any(|&m| self.cyclic[m] && f.side[m] == s));
            found.extend(self.free_candidate(plane, env).filter(|c| whole(c, -1) && whole(c, 1)));
        }
        self.keep_free(found);
    }

    /// -1 / +1: the side a middle member goes to; 0: it straddles and would be cut.
    pub fn side(&self, geo: &Geo, cand: &Candidate, member: usize) -> i8 {
        if let Some(free) = &cand.free {
            return free.side[member];
        }
        let n = self.graph.n;
        match self.graph.cls[cand.member * n + member] {
            c if c == FRONT => 1,
            c if c == BACK => -1,
            0 => facing(geo, self.set[cand.member], self.set[member]),
            _ => 0,
        }
    }

    /// Conflict edges between cyclic members that the plane separates. More is better: fewer
    /// cycles are left for later splits.
    pub fn edges_broken(&self, geo: &Geo, cand: &Candidate) -> usize {
        let mut side = vec![0i8; self.graph.n];
        for &m in &self.middle {
            side[m] = self.side(geo, cand, m);
        }
        self.middle
            .iter()
            .filter(|&&i| self.cyclic[i] && side[i] != 0)
            .map(|&i| self.graph.succ[i].iter().filter(|&&j| self.cyclic[j as usize] && side[j as usize] == -side[i]).count())
            .sum()
    }

    /// The given members as polygon ids in a valid draw order (ties by source, then id).
    pub fn order(&self, geo: &Geo, members: &[usize]) -> Vec<PolyId> {
        let key = |i: usize| (geo.polys[self.set[i] as usize].src, self.set[i]);
        self.graph.topo(members, key).into_iter().map(|i| self.set[i]).collect()
    }

    /// For every member of the middle (in its order): -1 / +1 if it straddles the candidate's
    /// plane but may go whole to that child, else 0 (`params.keep_whole`).
    ///
    /// A straddler fits a child if no face of the other child is drawn wrongly against it
    /// (`census::pair_ok`). The other child holds the faces on its side, the straddlers
    /// already kept there, and of every other straddler the half a cut would leave there;
    /// a straddler decided later is tested against this one whole, so each pair is covered.
    /// Where both children fit, the one in which the face is in fewer cycles of two with
    /// whole faces wins, then the smaller one. If a child would get no whole face, nothing
    /// is kept: the split would not shrink both sets.
    fn kept_whole(&self, cand: &Candidate, sides: &[i8], env: &Env<'_>) -> Vec<i8> {
        let (geo, set, g) = (&*env.geo, self.set, &self.graph);
        let h = geo.planes[geo.polys[set[cand.member] as usize].src as usize];
        let faces: Vec<Face> = self.middle.iter().map(|&m| Face::of(geo, &geo.polys[set[m] as usize])).collect();
        let halves: Vec<[Option<Face>; 2]> = (0..faces.len()).map(|k| if sides[k] == 0 { [faces[k].half(&h, -1.0), faces[k].half(&h, 1.0)] } else { [None, None] }).collect();
        let mut keep = vec![0i8; faces.len()];
        let mut whole = [sides.iter().filter(|&&s| s < 0).count(), sides.iter().filter(|&&s| s > 0).count()];
        let both = FRONT | BACK;
        for k in (0..faces.len()).filter(|&k| sides[k] == 0) {
            let fits = |to: i8| {
                (0..faces.len()).filter(|&j| j != k).all(|j| {
                    let other = match (sides[j], keep[j]) {
                        (s, _) if s == -to => Some(&faces[j]),
                        (0, kept) if kept == -to => Some(&faces[j]),
                        (0, 0) => halves[j][(to < 0) as usize].as_ref(),
                        _ => None,
                    };
                    other.is_none_or(|o| if to < 0 { census::pair_ok(&faces[k], o, &h, env.eps) } else { census::pair_ok(o, &faces[k], &h, env.eps) })
                })
            };
            // cycles of two with the whole faces of a child: each needs a split there
            let cycles = |to: i8| {
                let (a, n) = (self.middle[k], g.n);
                (0..faces.len()).filter(|&j| sides[j] == to || (sides[j] == 0 && keep[j] == to)).filter(|&j| g.cls[a * n + self.middle[j]] == both && g.cls[self.middle[j] * n + a] == both).count()
            };
            keep[k] = match (fits(-1), fits(1)) {
                (true, true) => if (cycles(-1), whole[0]) <= (cycles(1), whole[1]) { -1 } else { 1 },
                (true, false) => -1,
                (false, true) => 1,
                _ => 0,
            };
            whole[0] += (keep[k] < 0) as usize;
            whole[1] += (keep[k] > 0) as usize;
        }
        if whole[0] == 0 || whole[1] == 0 {
            keep.fill(0);
        }
        keep
    }

    /// Splits the middle by the candidate's plane, cutting the straddlers (or keeping them
    /// whole, see `kept_whole`).
    pub fn partition(&self, cand: &Candidate, env: &mut Env<'_>) -> Parts {
        let set = self.set;
        let plane = match &cand.free {
            Some(free) => env.geo.add_plane(free.plane),
            None => env.geo.polys[set[cand.member] as usize].src,
        };
        let sides: Vec<i8> = self.middle.iter().map(|&m| self.side(env.geo, cand, m)).collect();
        let keep = if env.keep_whole && cand.cuts > 0 { self.kept_whole(cand, &sides, env) } else { Vec::new() };
        let kept = keep.iter().filter(|&&k| k != 0).count();
        // with nothing kept the cost is the candidate's own; else that of the cuts still made
        let mut cut_bytes = if kept == 0 { cand.cut_bytes } else { 0 };
        let (mut neg, mut pos) = (Vec::new(), Vec::new());
        for (k, &m) in self.middle.iter().enumerate() {
            match sides[k] + keep.get(k).copied().unwrap_or(0) {
                1 => pos.push(set[m]),
                -1 => neg.push(set[m]),
                _ => {
                    if kept > 0 {
                        let poly = &env.geo.polys[set[m] as usize];
                        cut_bytes += match Geo::cut_plan(&env.geo.signs(plane, poly, env.eps)) {
                            Some(plan) => cut_bytes_of(poly.verts.len(), &plan, env.flags[poly.src as usize] & FLAG_UNTEXTURED != 0),
                            None => UNCUTTABLE,
                        };
                    }
                    match env.geo.cut(plane, set[m], env.eps, env.subobject) {
                    Some((f, b)) => {
                        pos.push(f);
                        neg.push(b);
                    }
                        None => {
                            if env.geo.centroid_side(plane, &env.geo.polys[set[m] as usize]) >= 0.0 { pos.push(set[m]) } else { neg.push(set[m]) }
                        }
                    }
                }
            }
        }
        Parts { plane, neg, pos, cut_bytes, kept }
    }
}

/// What a split did to a node's middle: the plane's id in the kernel, the two sides, the
/// file bytes its cuts cost and how many straddlers stayed whole.
pub struct Parts {
    pub plane: u32,
    pub neg: Vec<PolyId>,
    pub pos: Vec<PolyId>,
    pub cut_bytes: u64,
    pub kept: usize,
}

/// The child an on-plane polygon goes to: the one it faces (core.md 5.2).
fn facing(geo: &Geo, plane_poly: PolyId, poly: PolyId) -> i8 {
    let a = &geo.planes[geo.polys[plane_poly as usize].src as usize];
    let b = &geo.planes[geo.polys[poly as usize].src as usize];
    if dot(&[a[0], a[1], a[2]], &[b[0], b[1], b[2]]) >= 0.0 { 1 } else { -1 }
}

/// File bytes one cut adds: the two fragment records minus the original, one more node list
/// entry, and about 28 bytes per edge crossed for the new vertex, UV and light entry.
fn cut_bytes_of(corners: usize, plan: &crate::geom::CutPlan, untextured: bool) -> u64 {
    let per_corner = if untextured { 4 } else { 6 };
    (13 + per_corner * (plan.front + plan.back - corners) + 2 + 28 * plan.crossings) as u64
}

/// Penalty for a straddler that cannot be cut cleanly: never pick such a plane if avoidable.
const UNCUTTABLE: u64 = 1 << 40;

/// Search nodes the exact cover bound may spend per subobject; beyond that it reports a range.
const COVER_NODES: u64 = 20_000;

/// Chooses among the candidate planes of a node; returns an index into `node.candidates`.
pub type Pick<'p> = &'p mut dyn FnMut(&Node, &mut Env<'_>) -> usize;

/// The driver all tree strategies share. `stop` selects the conflict-driven rules of
/// `Node::new`; `pick` chooses the plane.
pub fn conflict_driven(set: Vec<PolyId>, env: &mut Env<'_>, top: bool, stop: bool, pick: Pick) -> Tree {
    let t = Instant::now();
    let node = Node::new(&set, env, stop);
    env.stats.census.seconds[0] += node.graph_seconds;
    env.stats.census.seconds[1] += t.elapsed().as_secs_f64() - node.graph_seconds;
    if top {
        env.stats.conflict_edges += node.graph.edges;
        env.stats.cyclic_sccs += node.sccs;
        let (g, both) = (&node.graph, FRONT | BACK);
        // The line the planes of two polygons share: a direction and the point nearest the
        // origin. One cut of a face along a line serves every partner that meets it on that
        // line: both sides of a double-sided face, and all cards that cross on one axis.
        let line = |a: PolyId, b: PolyId| -> (V3, V3) {
            let (pa, pb) = (env.geo.planes[env.geo.polys[a as usize].src as usize], env.geo.planes[env.geo.polys[b as usize].src as usize]);
            let (na, nb) = ([pa[0], pa[1], pa[2]], [pb[0], pb[1], pb[2]]);
            let cross = |u: &V3, v: &V3| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let d = cross(&na, &nb);
            let (x, y, l2) = (cross(&nb, &d), cross(&d, &na), dot(&d, &d));
            (d.map(|c| c / l2.sqrt()), [0, 1, 2].map(|k| (-pa[3] * x[k] - pb[3] * y[k]) / l2))
        };
        let same = |p: &(V3, V3), q: &(V3, V3)| (dot(&p.0, &q.0).abs() - 1.0).abs() < 1e-9 && len(&sub(&p.1, &q.1)) < 64.0 * env.eps;
        let mut used: Vec<Vec<(V3, V3)>> = vec![Vec::new(); g.n];
        // census: every (face, line) cut as a vertex, every touching pair as an edge between
        // the two cuts that could resolve it; a minimum vertex cover is the fewest cuts
        let mut cuts_of: Vec<Vec<((V3, V3), u32)>> = vec![Vec::new(); g.n];
        let (mut n_cuts, mut pairs) = (0u32, Vec::new());
        for i in 0..g.n {
            for j in i + 1..g.n {
                if g.cls[i * g.n + j] == both && g.cls[j * g.n + i] == both {
                    env.stats.mutual_pairs += 1;
                    if env.geo.touches(&env.geo.polys[set[i] as usize], &env.geo.polys[set[j] as usize], env.eps) {
                        env.stats.mutual_touching += 1;
                        let l = line(set[i], set[j]);
                        if env.stats.census.on {
                            let mut cut_id = |face: usize| match cuts_of[face].iter().find(|(k, _)| same(k, &l)) {
                                Some(&(_, id)) => id,
                                None => {
                                    cuts_of[face].push((l, n_cuts));
                                    n_cuts += 1;
                                    n_cuts - 1
                                }
                            };
                            pairs.push((cut_id(i), cut_id(j)));
                        }
                        if !used[i].iter().chain(&used[j]).any(|k| same(k, &l)) {
                            used[i].push(l);
                            used[j].push(l);
                            env.stats.min_cuts += 1;
                        }
                    }
                }
            }
        }
        if env.stats.census.on {
            let (lower, upper) = crate::cover::vertex_cover(n_cuts as usize, &pairs, COVER_NODES);
            env.stats.census.cover = (env.stats.census.cover.0 + lower, env.stats.census.cover.1 + upper);
        }
    }
    let all: Vec<usize> = (0..set.len()).collect();
    if node.candidates.is_empty() {
        // acyclic, or no plane separates this set: one list; say so if a cycle is left in it
        env.stats.unresolved += (node.sccs > 0) as usize;
        return Tree::List(node.order(env.geo, &all));
    }
    let t = Instant::now();
    let chosen = pick(&node, env);
    env.stats.census.seconds[2] += t.elapsed().as_secs_f64();
    let cand = &node.candidates[chosen];
    if env.stats.census.on {
        census_node(&node, cand, env);
    }
    for &m in node.middle.iter().filter(|&&m| cand.free.is_none() && node.side(env.geo, cand, m) == 0) {
        let face = &env.geo.polys[set[cand.member] as usize];
        // the whole input face that gave the plane: arena entry `src`
        env.stats.cuts_touching += env.geo.touches(&env.geo.polys[face.src as usize], &env.geo.polys[set[m] as usize], env.eps) as usize;
    }
    let t = Instant::now();
    let Parts { plane, neg, pos, kept, .. } = node.partition(cand, env);
    env.stats.census.seconds[3] += t.elapsed().as_secs_f64();
    env.stats.kept_whole += kept;
    if neg.is_empty() || pos.is_empty() {
        env.stats.unresolved += 1;
        return Tree::List(node.order(env.geo, &all));
    }
    let (before, after) = (node.order(env.geo, &node.before), node.order(env.geo, &node.after));
    drop(node);
    Tree::Split {
        plane,
        neg: Box::new(conflict_driven(neg, env, false, stop, pick)),
        pos: Box::new(conflict_driven(pos, env, false, stop, pick)),
        before,
        after,
    }
}

/// What the ideas of core.md 7.3 could have saved at this node, given the plane that was chosen.
fn census_node(node: &Node, cand: &Candidate, env: &mut Env<'_>) {
    let mut c = std::mem::take(&mut env.stats.census);
    census_of(node, cand, env, &mut c);
    env.stats.census = c;
}

fn census_of(node: &Node, cand: &Candidate, env: &Env<'_>, c: &mut Census) {
    let (geo, set) = (&*env.geo, node.set);
    let poly = |m: usize| -> &Poly { &geo.polys[set[m] as usize] };
    let face = |m: usize| Face::of(geo, poly(m));
    let on_side = |s: i8| -> Vec<Face> { node.middle.iter().filter(|&&m| node.side(geo, cand, m) == s).map(|&m| face(m)).collect() };
    let cut: Vec<usize> = node.middle.iter().copied().filter(|&m| node.side(geo, cand, m) == 0).collect();
    c.split_nodes += 1;
    c.multi_group_nodes += (node.sccs > 1) as usize;
    if cut.is_empty() {
        return;
    }
    c.cutting_nodes += 1;
    c.cuts += cut.len();
    // only a polygon plane cuts: free planes are kept only if they cut nothing
    let h = geo.planes[poly(cand.member).src as usize];
    c.cuts_other_group += cut.iter().filter(|&&m| node.group[m] != node.group[cand.member]).count();

    let (neg, pos, across): (Vec<Face>, Vec<Face>, Vec<Face>) = (on_side(-1), on_side(1), cut.iter().map(|&m| face(m)).collect());
    for (k, q) in across.iter().enumerate() {
        let (neg, pos): (Vec<&Face>, Vec<&Face>) = (neg.iter().collect(), pos.iter().collect());
        if census::stays_whole(q, &neg, &pos, &h, env.eps) {
            c.whole_loose += 1;
            let others = across.iter().enumerate().filter(|&(j, _)| j != k).map(|(_, f)| f);
            let (neg, pos): (Vec<&Face>, Vec<&Face>) = (neg.iter().copied().chain(others.clone()).collect(), pos.iter().copied().chain(others).collect());
            c.whole_strict += census::stays_whole(q, &neg, &pos, &h, env.eps) as usize;
        }
    }

    let left = |cand: &Candidate| -> usize {
        let sides: Vec<i8> = node.middle.iter().map(|&m| node.side(geo, cand, m)).collect();
        cand.cuts as usize - node.kept_whole(cand, &sides, env).iter().filter(|&&k| k != 0).count()
    };
    c.whole_kept += cut.len() - left(cand);
    if node.middle.len() <= 200 {
        let least = node.candidates.iter().filter(|x| x.free.is_none() && x.cuts > 0).map(left).min().unwrap_or(0);
        c.whole_best += cut.len().saturating_sub(least);
    }

    let best = |dirs: Vec<V3>| -> Option<usize> {
        dirs.iter()
            .filter_map(|n| {
                let spans: Vec<(f64, f64, bool)> = node
                    .middle
                    .iter()
                    .map(|&m| {
                        let (lo, hi) = census::span(geo, poly(m), n, env.eps + geo.dev[poly(m).src as usize]);
                        (lo, hi, node.cyclic[m])
                    })
                    .collect();
                census::sweep(&spans)
            })
            .min()
    };
    let mut seen = HashSet::new();
    let normals: Vec<V3> = node
        .middle
        .iter()
        .map(|&m| {
            let pl = geo.planes[poly(m).src as usize];
            [pl[0], pl[1], pl[2]]
        })
        .filter(|n| seen.insert(n.map(f64::to_bits)) && seen.insert(n.map(|x| (-x).to_bits())))
        .collect();
    // the whole input face that gave the plane: arena entry `src`
    let face = &geo.polys[poly(cand.member).src as usize];
    let untouching = cut.iter().filter(|&&m| !geo.touches(face, poly(m), env.eps)).count();
    let (best_offset, best_fixed) = (best(normals), best(census::fixed_directions()));
    for (sweep, best) in [(&mut c.offset, best_offset), (&mut c.fixed, best_fixed)] {
        if let Some(b) = best.filter(|&b| b < cut.len()) {
            sweep.cheaper_nodes += 1;
            sweep.zero_nodes += (b == 0) as usize;
            sweep.cuts_saved += cut.len() - b;
            sweep.saved_untouching += untouching.saturating_sub(b);
        }
    }
}

/// Input order, no tree. Stub parity and the byte oracle against the old exporter.
pub struct NoSort;

impl Strategy for NoSort {
    fn name(&self) -> &'static str {
        "none"
    }
    fn build(&self, set: Vec<PolyId>, _: &mut Env<'_>) -> Tree {
        Tree::List(set)
    }
}

/// D+A: a plane that cuts nothing if there is one; otherwise the plane whose cuts add the
/// fewest file bytes. Ties: more conflict edges broken, then the better balance, then input
/// order. Deterministic.
pub struct Greedy;

/// Among the cheapest planes, only this many are compared by edges broken (it costs O(edges)).
const TIE_LIMIT: usize = 32;

pub fn greedy_pick(node: &Node, env: &mut Env<'_>) -> usize {
    let best = node.candidates.iter().map(|c| c.cut_bytes).min().unwrap();
    node.candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.cut_bytes == best)
        .take(TIE_LIMIT)
        .min_by_key(|(_, c)| (Reverse(node.edges_broken(env.geo, c)), c.neg.abs_diff(c.pos), c.member))
        .map(|(i, _)| i)
        .unwrap()
}

impl Strategy for Greedy {
    fn name(&self) -> &'static str {
        "greedy"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        conflict_driven(set, env, true, true, &mut greedy_pick)
    }
}

/// Greedy's own pick first, then the next cheapest planes: at most `k` candidate indices.
fn shortlist(node: &Node, env: &mut Env<'_>, k: usize) -> Vec<usize> {
    let first = greedy_pick(node, env);
    let mut rest: Vec<usize> = (0..node.candidates.len()).filter(|&i| i != first).collect();
    rest.sort_by_key(|&i| {
        let c = &node.candidates[i];
        (c.cut_bytes, c.neg.abs_diff(c.pos), c.member)
    });
    rest.truncate(k.max(1) - 1);
    rest.insert(0, first);
    rest
}

/// D+B: each plane of the shortlist is rated by its own cut bytes plus the cut bytes greedy
/// then needs in both children, `depth` levels down (default: to the leaves, a full greedy
/// rollout). Greedy's own pick is rated first, so the tree never costs more cut bytes than
/// greedy's. Deterministic unless the deadline is reached.
pub struct Lookahead {
    pub width: usize,
    pub depth: usize,
    /// No candidate is rated after this; a rollout that has started is finished.
    pub deadline: Instant,
}

/// Cut bytes greedy spends on `set` within `depth` further levels. Cuts stay in `env.geo`;
/// the caller rolls them back.
fn greedy_cost(set: &[PolyId], env: &mut Env<'_>, depth: usize) -> u64 {
    let node = Node::new(set, env, true);
    if node.candidates.is_empty() {
        return if node.sccs > 0 { UNCUTTABLE } else { 0 };
    }
    let cand = &node.candidates[greedy_pick(&node, env)];
    if depth == 0 {
        return cand.cut_bytes;
    }
    let parts = node.partition(cand, env);
    drop(node);
    parts.cut_bytes + greedy_cost(&parts.neg, env, depth - 1) + greedy_cost(&parts.pos, env, depth - 1)
}

impl Strategy for Lookahead {
    fn name(&self) -> &'static str {
        "lookahead"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        conflict_driven(set, env, true, true, &mut |node, env| {
            // the shortlist starts with greedy's pick, and only a strictly lower cost replaces it
            let list = shortlist(node, env, self.width);
            let (mut best, mut best_cost) = (list[0], u64::MAX);
            let mut rated = Vec::new();
            for &i in &list {
                if Instant::now() >= self.deadline {
                    env.stats.time_up = true;
                    break;
                }
                let cand = &node.candidates[i];
                let mark = env.geo.mark();
                let parts = node.partition(cand, env);
                let cost = parts.cut_bytes + greedy_cost(&parts.neg, env, self.depth) + greedy_cost(&parts.pos, env, self.depth);
                env.geo.rollback(mark);
                if cost < best_cost {
                    (best, best_cost) = (i, cost);
                }
                rated.push((i, cost));
            }
            if env.stats.census.on && rated.len() > 1 {
                for (i, cost) in rated {
                    let c = &node.candidates[i];
                    let row = [node.middle.len() as u64, (i == list[0]) as u64, c.cut_bytes, c.cuts as u64, node.edges_broken(env.geo, c) as u64, c.neg.abs_diff(c.pos) as u64, cost, (i == best) as u64];
                    env.stats.census.picks.push(row);
                }
            }
            best
        })
    }
}

/// splitmix64: small, seedable, the same on every platform.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Polygon bytes, split nodes and depth of a tree.
fn tree_cost(tree: &Tree, geo: &Geo, flags: &[u8]) -> (u64, u64, u64) {
    let bytes = |list: &[PolyId]| -> u64 {
        list.iter()
            .map(|&p| {
                let poly = &geo.polys[p as usize];
                13 + if flags[poly.src as usize] & FLAG_UNTEXTURED != 0 { 4 } else { 6 } * poly.verts.len() as u64
            })
            .sum()
    };
    match tree {
        Tree::List(list) => (bytes(list), 0, 0),
        Tree::Split { neg, pos, before, after, .. } => {
            let (a, b) = (tree_cost(neg, geo, flags), tree_cost(pos, geo, flags));
            (a.0 + b.0 + bytes(before) + bytes(after), a.1 + b.1 + 1, a.2.max(b.2) + 1)
        }
    }
}

/// D+C: seeded random builds, the best one kept. Restart 0 is plain greedy, so the result is
/// never worse than greedy's. Restart i depends only on (seed, subobject, i), not on threads.
pub struct Restarts {
    /// Builds per subobject, restart 0 included.
    pub count: usize,
    /// Planes a random build chooses among at each node.
    pub top_k: usize,
    /// Bytes of extra cut cost that make a plane e times less likely.
    pub temperature: f64,
    pub seed: u64,
    pub threads: usize,
    /// No restart is started after this.
    pub deadline: Instant,
}

/// One finished build. `key` orders builds as core.md 5.3 compares results: unresolved,
/// uncuttable, polygon bytes, new vertices, split nodes, depth, then the restart index.
struct Run {
    key: (usize, usize, u64, usize, u64, u64, usize),
    geo: Geo,
    stats: Stats,
    tree: Tree,
}

impl Restarts {
    fn sample(&self, node: &Node, env: &mut Env<'_>, rng: &mut Rng) -> usize {
        let list = shortlist(node, env, self.top_k);
        let best = node.candidates[list[0]].cut_bytes;
        let weight: Vec<f64> = list.iter().map(|&i| (-((node.candidates[i].cut_bytes - best) as f64) / self.temperature).exp()).collect();
        let mut x = rng.unit() * weight.iter().sum::<f64>();
        for (k, w) in weight.iter().enumerate() {
            x -= w;
            if x < 0.0 {
                return list[k];
            }
        }
        list[0]
    }
}

impl Strategy for Restarts {
    fn name(&self) -> &'static str {
        "restarts"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        let (flags, eps, subobject, own_lists, free_planes, sweep_planes, keep_whole) = (env.flags, env.eps, env.subobject, env.own_lists, env.free_planes, env.sweep_planes, env.keep_whole);
        let (best, done) = {
            let base: &Geo = env.geo;
            let one = |i: usize| {
                let (mut geo, mut stats) = (base.clone(), Stats::default());
                let mut e = Env { geo: &mut geo, flags, eps, subobject, own_lists, free_planes, sweep_planes, keep_whole, stats: &mut stats };
                let tree = if i == 0 {
                    conflict_driven(set.clone(), &mut e, true, true, &mut greedy_pick)
                } else {
                    let mut rng = Rng(self.seed ^ (subobject as u64) << 40 ^ i as u64);
                    rng.next();
                    conflict_driven(set.clone(), &mut e, true, true, &mut |node, e| self.sample(node, e, &mut rng))
                };
                let (bytes, splits, depth) = tree_cost(&tree, &geo, flags);
                Run { key: (stats.unresolved, geo.uncuttable, bytes, geo.new_vertices.len(), splits, depth, i), geo, stats, tree }
            };
            let (mut best, mut done) = (one(0), 1);
            // a set that needs no plane has nothing to search
            if matches!(best.tree, Tree::Split { .. }) {
                let next = AtomicUsize::new(1);
                let worker = || {
                    let (mut best, mut n): (Option<Run>, usize) = (None, 0);
                    while Instant::now() < self.deadline {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= self.count {
                            break;
                        }
                        let run = one(i);
                        n += 1;
                        if best.as_ref().is_none_or(|b| run.key < b.key) {
                            best = Some(run);
                        }
                    }
                    (best, n)
                };
                let threads = if self.threads > 0 { self.threads } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
                let results: Vec<(Option<Run>, usize)> = std::thread::scope(|s| {
                    let handles: Vec<_> = (0..threads.min(self.count.saturating_sub(1)))
                        .map(|_| std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(s, &worker).expect("spawn restart thread"))
                        .collect();
                    handles.into_iter().map(|h| h.join().expect("restart thread panicked")).collect()
                });
                for (run, n) in results {
                    done += n;
                    if let Some(run) = run.filter(|r| r.key < best.key) {
                        best = run;
                    }
                }
            } else {
                done = 0;
            }
            (best, done)
        };
        *env.geo = best.geo;
        env.stats.add(&best.stats);
        if done > 0 {
            env.stats.restarts_done = if env.stats.restarts_done == 0 { done } else { env.stats.restarts_done.min(done) };
        }
        best.tree
    }
}

/// The textbook BSP (qbsp3's plane score): splits while any polygon plane has polygons on both
/// sides, with no conflict stop and no peeling. Shows what the conflict stop saves.
pub struct BaselineQbsp;

impl Strategy for BaselineQbsp {
    fn name(&self) -> &'static str {
        "baseline_qbsp"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        conflict_driven(set, env, true, false, &mut |node, _| {
            let score = |c: &Candidate| 5 * c.facing as i64 - 5 * c.cuts as i64 - (c.neg as i64 - c.pos as i64).abs();
            (0..node.candidates.len()).min_by_key(|&i| (Reverse(score(&node.candidates[i])), node.candidates[i].member)).unwrap()
        })
    }
}

/// Port of the old exporter's BSP sort (`io_scene_dark_bin.py`, `do_bsp`, `slash`, `rate`,
/// `walk`): every face becomes a plane in turn, everything left is cut by it and assigned by
/// centroid, and the tree is flattened to one static list. What users have today.
pub struct BaselineOld;

/// `bisect_plane(dist=0.05)` of the old exporter: vertices this close count as on the plane.
const OLD_DIST: f64 = 0.05;

fn centroid(geo: &Geo, p: PolyId) -> V3 {
    let verts = &geo.polys[p as usize].verts;
    let mut c = [0.0; 3];
    for &v in verts {
        for k in 0..3 {
            c[k] += geo.pos[v as usize][k] / verts.len() as f64;
        }
    }
    c
}

fn area(geo: &Geo, p: PolyId) -> f64 {
    let verts = &geo.polys[p as usize].verts;
    let mut n = [0.0f64; 3];
    for i in 0..verts.len() {
        let (a, b) = (geo.pos[verts[i] as usize], geo.pos[verts[(i + 1) % verts.len()] as usize]);
        for k in 0..3 {
            n[k] += (a[(k + 1) % 3] - b[(k + 1) % 3]) * (a[(k + 2) % 3] + b[(k + 2) % 3]);
        }
    }
    0.5 * dot(&n, &n).sqrt()
}

/// One node of the old tree. Post-order (behind, front, self) into two lists, as `walk` does.
fn old_node(mut group: Vec<PolyId>, front_child: bool, env: &mut Env<'_>, lists: &mut [Vec<PolyId>; 2]) {
    if group.is_empty() {
        return;
    }
    let cents: Vec<V3> = group.iter().map(|&p| centroid(env.geo, p)).collect();
    let mut c = [0.0; 3];
    for cent in &cents {
        for k in 0..3 {
            c[k] += cent[k] / cents.len() as f64;
        }
    }
    // rate(): the face lying furthest behind the group's centre along its own normal; ties
    // by the larger area, then by list order
    let rate = |i: usize| {
        let pl = &env.geo.planes[env.geo.polys[group[i] as usize].src as usize];
        (dot(&[pl[0], pl[1], pl[2]], &crate::geom::sub(&cents[i], &c)), -area(env.geo, group[i]))
    };
    let best = (0..group.len()).min_by(|&a, &b| rate(a).partial_cmp(&rate(b)).unwrap()).unwrap();
    let face = group.remove(best);
    let plane = env.geo.polys[face as usize].src;
    let (mut behind, mut front) = (Vec::new(), Vec::new());
    for p in group {
        let parts = match env.geo.cut(plane, p, OLD_DIST, env.subobject) {
            Some((f, b)) => vec![f, b],
            None => vec![p],
        };
        for part in parts {
            if env.geo.centroid_side(plane, &env.geo.polys[part as usize]) >= 0.0 { front.push(part) } else { behind.push(part) }
        }
    }
    old_node(behind, false, env, lists);
    old_node(front, true, env, lists);
    lists[front_child as usize].push(face);
}

impl Strategy for BaselineOld {
    fn name(&self) -> &'static str {
        "baseline_old"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        let mut lists = [Vec::new(), Vec::new()];
        old_node(set, true, env, &mut lists);
        let [behind, front] = lists;
        Tree::List(front.into_iter().rev().chain(behind.into_iter().rev()).collect())
    }
}
