//! Ordering strategies behind one trait, and the conflict-driven driver they share
//! (core.md 5.2, 5.3).
//!
//! Objective, in this order: correct draw order, fit the limits, the smallest final file
//! (fewest new faces from cuts), then fewer split nodes, then a balanced tree.

use std::cmp::Reverse;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::census::{self, Census};
use crate::conflict::Graph;
use crate::geom::{BACK, FRONT, Geo, Poly, PolyId, V3, dist, dot, len, sub};
use crate::{FLAG_UNTEXTURED, OwnLists, child, control};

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
    /// Per split node on a hand plane (`Env::hand`): subobject, plane, faces cut.
    pub hand: Vec<(u32, u32, u32)>,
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
    /// `lookahead` reached its deadline (`time_budget_ms`) and picked the remaining planes as
    /// greedy does. The only path whose output depends on the machine.
    pub time_up: bool,
    /// Work units the lookahead rollouts used: the square of the size of every set a rollout
    /// rated (a node rates each face's plane against every face).
    pub work: u64,
    /// `lookahead` reached `work_limit` and picked the remaining planes as greedy does.
    pub work_up: bool,
    /// Child subobjects left on a cycle that no plane could separate (core.md 5.4).
    pub children_stuck: Vec<u32>,
    /// Measure-only counters (`params.census`).
    pub census: Census,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.conflict_edges += o.conflict_edges;
        self.cyclic_sccs += o.cyclic_sccs;
        self.unresolved += o.unresolved;
        self.hand.extend(&o.hand);
        self.cuts_touching += o.cuts_touching;
        self.mutual_pairs += o.mutual_pairs;
        self.mutual_touching += o.mutual_touching;
        self.min_cuts += o.min_cuts;
        self.time_up |= o.time_up;
        self.work += o.work;
        self.work_up |= o.work_up;
        self.children_stuck.extend(&o.children_stuck);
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
    /// Split planes set by hand for this subobject (`Mesh::split_planes`), each once.
    pub hand: &'a [[f64; 4]],
    /// Relaxed cut rule (`params.cut_rule = 1`): a straddler is cut only if it really crosses
    /// a face that lies on the plane, and only if the smaller piece holds at least this share of
    /// its area (`params.min_part`). Otherwise it stays whole. None: every straddler is cut.
    pub relaxed: Option<f64>,
    /// Per input polygon, only under the relaxed cut rule: how many faces of the subobject lie
    /// behind its plane. The more, the further out it is and the later it is drawn where no
    /// order is right. Set by `conflict_driven` at the root.
    pub outer: Vec<u32>,
    pub stats: &'a mut Stats,
}

impl Env<'_> {
    /// Whether a straddler of input polygon `plane_src`'s plane stays whole under the relaxed
    /// cut rule and goes to the side of its centre. It may then be drawn in the wrong order.
    /// `on_plane`: the candidate's; coplanar faces share one candidate, and any of them may be
    /// the one the straddler really crosses.
    fn kept_whole(&self, on_plane: &[PolyId], plane_src: u32, poly: &Poly) -> bool {
        self.relaxed.is_some_and(|min_part| {
            // first the whole input face that gave the plane: arena entry `plane_src`
            let crosses = [plane_src].iter().chain(on_plane).any(|&p| self.geo.touches(&self.geo.polys[p as usize], poly, self.eps));
            !crosses || (min_part > 0.0 && self.geo.minor_share(plane_src, poly) < min_part)
        })
    }
}

/// One ordering approach. Receives the order-sensitive polygons of one subobject.
pub trait Strategy: Sync {
    fn name(&self) -> &'static str;
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree;
}

impl<S: Strategy> Strategy for &S {
    fn name(&self) -> &'static str {
        (**self).name()
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        (**self).build(set, env)
    }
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
    /// Straddlers the relaxed cut rule keeps whole; `cuts` does not count them.
    pub kept: u32,
    /// Polygons on the plane that face the way it does, the candidate's own included.
    pub facing: u32,
    /// The faces of the middle that lie on the plane. Only filled under the relaxed cut rule.
    pub on_plane: Vec<PolyId>,
    /// Set for a free plane: no polygon lies on it by construction and `member` is past the set.
    pub free: Option<Free>,
}

/// A split plane that is no polygon's plane: between two faces that do not touch, or along a
/// side of a child.
#[derive(Clone, Debug)]
pub struct Free {
    pub plane: [f64; 4],
    /// Per set member: -1 / +1 for the side it goes to, 0 if it is cut (only planes along a
    /// child cut anything).
    pub side: Vec<i8>,
    /// The plane's index in `Env::hand`, if it was set by hand.
    pub hand: Option<u32>,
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
    /// Per set member: a child subobject's volume, not a polygon. It is never cut, gives no
    /// plane and stays out of the before and after lists.
    pub child: Vec<bool>,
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
    ///
    /// `cls`: the set's classification if the caller has it (`Node::inherit`), else it is made here.
    pub fn new(set: &'a [PolyId], env: &Env<'_>, stop: bool, cls: Option<Vec<u8>>) -> Node<'a> {
        control::check();
        let t = Instant::now();
        let child: Vec<bool> = set.iter().map(|&p| env.geo.child(&env.geo.polys[p as usize]).is_some()).collect();
        let child_last = env.own_lists != OwnLists::BeforeChildrenAfter;
        let graph = match cls {
            Some(cls) => {
                // every node of the debug test runs checks the inherited classification
                debug_assert!(cls == Graph::new(env.geo, set, env.eps, child_last).cls, "an inherited classification differs from a new one");
                Graph::from_cls(cls, &child, child_last)
            }
            None => Graph::new(env.geo, set, env.eps, child_last),
        };
        let graph_seconds = t.elapsed().as_secs_f64();
        let (cyclic, sccs, group) = graph.cyclic();
        let mut node = Node { set, graph, cyclic, sccs, group, child, graph_seconds, before: Vec::new(), after: Vec::new(), middle: Vec::new(), candidates: Vec::new() };
        if stop && sccs == 0 {
            return node;
        }
        // Peel: what can be drawn before every cycle, and what after every cycle, needs no plane.
        // A child stays in the middle (a split node's own lists hold polygons only), and so
        // does whatever has to be drawn between a child and a cycle.
        let held: Vec<bool> = (0..set.len()).map(|i| node.cyclic[i] || node.child[i]).collect();
        let from_cycle = node.graph.reach(&held, true);
        let to_cycle = node.graph.reach(&held, false);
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
            let on_plane = node.middle.iter().filter(|&&m| env.relaxed.is_some() && g.cls[c * g.n + m] == 0 && !node.child[m]).map(|&m| set[m]).collect();
            let mut cand = Candidate { member: c, cut_bytes: 0, cuts: 0, kept: 0, neg: 0, pos: 0, facing: 0, on_plane, free: None };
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
                    // a plane through a child is no use: a child cannot be cut
                    _ if clean || node.child[m] => return None,
                    _ => {
                        let poly = &env.geo.polys[set[m] as usize];
                        cand.cut_bytes += match env.geo.plan(src, poly, env.eps) {
                            Some(plan) => cut_bytes(poly.verts.len(), &plan, env.flags[poly.src as usize] & FLAG_UNTEXTURED != 0),
                            None => UNCUTTABLE,
                        };
                        // rated like a cut, so a plane that keeps every order is still preferred
                        if env.kept_whole(&cand.on_plane, src, poly) {
                            if env.geo.centroid_side(src, poly) >= 0.0 { cand.pos += 1 } else { cand.neg += 1 }
                            cand.kept += 1;
                            continue;
                        }
                        cand.cuts += 1;
                        cand.neg += 1;
                        cand.pos += 1;
                    }
                }
            }
            (cand.neg > 0 && cand.pos > 0).then_some(cand)
        };
        let mut on_cycle = vec![false; set.len()];
        for &c in node.middle.iter().filter(|&&i| (!stop || node.cyclic[i]) && !node.child[i]) {
            on_cycle[c] = true;
            node.candidates.extend(rate(c, false));
        }
        // Where every such plane has to cut something, the plane of any other polygon of the set
        // will do if it cuts nothing and has part of the middle on each side: an opaque face
        // between two groups of cards, a wall between two bottles. That polygon may itself be
        // peeled off into the before or after list; only its plane is used.
        if stop && node.candidates.iter().all(|c| c.cut_bytes > 0) {
            let clean: Vec<Candidate> = (0..set.len()).filter(|&c| !on_cycle[c] && !node.child[c]).filter_map(|c| rate(c, true)).collect();
            node.candidates.extend(clean);
        }
        // free planes only where every polygon plane has to cut something
        let all_cut = stop && node.candidates.iter().all(|c| c.cut_bytes > 0);
        if all_cut && env.free_planes {
            node.add_free_planes(env);
        }
        // a child on a cycle can only be freed by a plane that cuts nothing, option or not
        let child_cycle = node.middle.iter().any(|&m| node.child[m] && node.cyclic[m]);
        if all_cut && (env.sweep_planes > 0 || child_cycle) {
            node.add_sweep_planes(env, if child_cycle { 2 } else { env.sweep_planes });
        }
        // Every plane left runs through a child. Cut faces to give it a region of its own, if
        // that makes its order right, or if the faces need more planes anyway. Not under the
        // relaxed cut rule, which is there to save cuts.
        if stop && child_cycle && node.candidates.is_empty() && env.relaxed.is_none() && (node.children_are_clear(env) || node.set_aside(env).is_some_and(|s| s.broken)) {
            node.add_child_planes(env);
        }
        node.prefer_hand(env);
        node
    }

    /// Puts the hand planes before the planes found above. Those that cut nothing replace all
    /// others. Failing that, a plane found above that cuts nothing still wins; failing that, the
    /// hand planes that cut replace all others. Under the relaxed cut rule, which is there to
    /// save cuts, a hand plane that cuts is not taken.
    fn prefer_hand(&mut self, env: &Env<'_>) {
        let first = self.set.len() + self.candidates.len();
        let mut found = Vec::new();
        for (k, &plane) in env.hand.iter().enumerate() {
            // Only with faces on both sides, those lying on it not counted (a cut face is on
            // both). Then nothing below is left to divide, and a path takes a plane once.
            let mut sides = 0;
            let divides = self.middle.iter().any(|&m| {
                let poly = &env.geo.polys[self.set[m] as usize];
                sides |= env.geo.classify_at(&plane, env.geo.width(0.0, poly, env.eps), poly);
                sides == FRONT | BACK
            });
            if !divides {
                continue;
            }
            let Some(mut cand) = self.free_candidate(plane, env, true).filter(|c| c.cut_bytes < UNCUTTABLE) else { continue };
            cand.member = first + k;
            if let Some(free) = &mut cand.free {
                free.hand = Some(k as u32);
            }
            found.push(cand);
        }
        let cut_free = |c: &Candidate| c.cut_bytes == 0;
        if found.iter().any(cut_free) {
            found.retain(cut_free);
            self.candidates = found;
        } else if !found.is_empty() && env.relaxed.is_none() && !self.candidates.iter().any(cut_free) {
            self.candidates = found;
        }
    }

    /// Whether no face on a cycle runs through a child on a cycle, as far as the directions of
    /// `child::apart` tell: then an order exists that is right from every side.
    fn children_are_clear(&self, env: &Env<'_>) -> bool {
        let points = |m: usize| -> Vec<V3> {
            let poly = &env.geo.polys[self.set[m] as usize];
            poly.verts.iter().map(|&v| env.geo.points(poly)[v as usize]).collect()
        };
        let cyc: Vec<usize> = self.middle.iter().copied().filter(|&m| self.cyclic[m]).collect();
        cyc.iter().filter(|&&c| self.child[c]).all(|&c| {
            let (cloud, dirs) = (points(c), self.child_dirs(env.geo, c));
            cyc.iter().filter(|&&f| f != c).all(|&f| child::apart(&points(f), &cloud, &dirs, env.eps))
        })
    }

    fn child_dirs(&self, geo: &Geo, member: usize) -> Vec<V3> {
        let own = geo.child(&geo.polys[self.set[member] as usize]).map_or(&[][..], |c| &c.dirs);
        census::fixed_directions().iter().chain(own).copied().collect()
    }

    /// Adds the planes that touch a child on a cycle on either side, along its own face normals
    /// and 13 fixed directions. They cut the faces in their way, never a child. Each has a
    /// piece of a cyclic face beyond it, so it is used at most once on the way to a leaf.
    fn add_child_planes(&mut self, env: &Env<'_>) {
        let (mut seen, mut found) = (HashSet::new(), Vec::new());
        for &c in self.middle.iter().filter(|&&m| self.child[m] && self.cyclic[m]) {
            let poly = &env.geo.polys[self.set[c] as usize];
            for n in self.child_dirs(env.geo, c) {
                let (lo, hi) = census::span(env.geo, poly, &n, 0.0);
                for (t, beyond) in [(lo, -1), (hi, 1)] {
                    let plane = [n[0], n[1], n[2], -t].map(|x| (x as f32) as f64 + 0.0);
                    if !seen.insert(plane.map(f64::to_bits)) {
                        continue;
                    }
                    let useful = |f: &Free| f.side[c] == -beyond && self.middle.iter().any(|&m| self.cyclic[m] && !self.child[m] && f.side[m] != -beyond);
                    found.extend(self.free_candidate(plane, env, true).filter(|c| c.free.as_ref().is_some_and(useful)));
                }
            }
        }
        self.keep_free(found);
    }

    /// For a set that no plane splits any further: the children on its cycles and everything
    /// else. The faces get their own tree and the children are placed in it (`place_child`).
    /// None without such a child.
    fn set_aside(&self, env: &Env<'_>) -> Option<Aside> {
        let held = |m: usize| self.child[m] && self.cyclic[m];
        if !(0..self.set.len()).any(held) {
            return None;
        }
        let all: Vec<usize> = (0..self.set.len()).collect();
        let key = |i: usize| (env.geo.polys[self.set[i] as usize].src, self.set[i]);
        let mut rank = vec![0; all.len()];
        for (r, i) in self.graph.topo(&all, key).into_iter().enumerate() {
            rank[i] = r;
        }
        let broken = env.relaxed.is_some() || all.iter().any(|&i| !held(i) && self.graph.succ[i].iter().any(|&j| !held(j as usize) && rank[j as usize] < rank[i]));
        let ids = |kids: bool| all.iter().filter(|&&m| held(m) == kids).map(|&m| self.set[m]).collect();
        Some(Aside { children: ids(true), rest: ids(false), broken })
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
                if !self.child[i] && !self.child[j] && g.cls[i * g.n + j] == both && g.cls[j * g.n + i] == both && !geo.touches(&geo.polys[set[i] as usize], &geo.polys[set[j] as usize], env.eps) {
                    pairs.push((i, j));
                }
            }
        }
        let points = |i: usize| geo.polys[set[i] as usize].verts.iter().map(|&v| geo.pos[v as usize]).collect::<Vec<V3>>();
        let span = |pts: &[V3], axis: &V3| pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(dot(axis, p)), hi.max(dot(axis, p))));
        let (mut seen, mut found, mut last) = (HashSet::new(), Vec::new(), usize::MAX);
        for &(i, j) in pairs.iter().step_by(pairs.len().div_ceil(FREE_PAIRS).max(1)) {
            let (a, b) = (points(i), points(j));
            let gap = 4.0 * (env.eps + geo.dev[geo.polys[set[i] as usize].src as usize] + geo.dev[geo.polys[set[j] as usize].src as usize]);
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
                    // (a plane cut by a face is refused each time it comes up, so `seen` needs only the others)
                    if self.straddled(&plane, env, &mut last) || !seen.insert(plane.map(f64::to_bits)) {
                        continue;
                    }
                    // a whole face on each side, so both children are smaller than this set
                    found.extend(self.free_candidate(plane, env, false).filter(|c| c.free.as_ref().is_some_and(|f| f.side[i] == -1 && f.side[j] == 1)));
                }
            }
        }
        self.keep_free(found);
    }

    /// Whether the plane cuts a member of the middle, so that `free_candidate` without `cutting`
    /// refuses it. Most trial planes are refused, and planes tried one after the other are alike:
    /// the member that refused the last one (`last`) is asked first.
    fn straddled(&self, plane: &[f64; 4], env: &Env<'_>, last: &mut usize) -> bool {
        let geo = &*env.geo;
        let cuts = |m: usize| {
            let poly = &geo.polys[self.set[m] as usize];
            geo.classify_at(plane, geo.width(0.0, poly, env.eps), poly) == FRONT | BACK
        };
        if *last < self.set.len() && cuts(*last) {
            return true;
        }
        self.middle.iter().find(|&&m| cuts(m)).inspect(|&&m| *last = m).is_some()
    }

    /// A plane that is no polygon's plane as a candidate: the side of every member of the
    /// middle. None if it has to cut a child, or anything at all without `cutting`.
    fn free_candidate(&self, plane: [f64; 4], env: &Env<'_>, cutting: bool) -> Option<Candidate> {
        let (geo, set) = (&*env.geo, self.set);
        let mut cand = Candidate { member: 0, cut_bytes: 0, cuts: 0, kept: 0, neg: 0, pos: 0, facing: 0, on_plane: Vec::new(), free: None };
        let mut side = vec![0i8; set.len()];
        for &m in &self.middle {
            let (poly, both) = (&geo.polys[set[m] as usize], FRONT | BACK);
            // the signs only for a face that is cut: most trial planes are refused at a straddler
            let w = geo.width(0.0, poly, env.eps);
            side[m] = match geo.classify_at(&plane, w, poly) {
                b if b == both && (!cutting || self.child[m]) => return None,
                b if b == both => {
                    let signs = geo.signs_at(&plane, w, poly);
                    cand.cut_bytes += Geo::cut_plan(&signs).map_or(UNCUTTABLE, |plan| cut_bytes(poly.verts.len(), &plan, env.flags[poly.src as usize] & FLAG_UNTEXTURED != 0));
                    cand.cuts += 1;
                    0
                }
                FRONT => 1,
                BACK => -1,
                // lies in the plane: to the side it faces, as for polygon planes
                _ => {
                    let pl = &geo.planes[poly.src as usize];
                    if dot(&[plane[0], plane[1], plane[2]], &[pl[0], pl[1], pl[2]]) >= 0.0 { 1 } else { -1 }
                }
            };
            cand.neg += (side[m] <= 0) as u32;
            cand.pos += (side[m] >= 0) as u32;
        }
        cand.free = Some(Free { plane, side, hand: None });
        Some(cand)
    }

    /// Keeps the cheapest, then best balanced of the free planes found, numbered after the
    /// set's members.
    fn keep_free(&mut self, mut found: Vec<Candidate>) {
        found.sort_by_key(|c| (c.cut_bytes, c.neg.abs_diff(c.pos)));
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
    fn add_sweep_planes(&mut self, env: &Env<'_>, level: u8) {
        let (geo, set) = (&*env.geo, self.set);
        let poly = |m: usize| &geo.polys[set[m] as usize];
        let mut seen = HashSet::new();
        // a child has no plane; the normals of its own faces stand in
        let normals = self.middle.iter().flat_map(|&m| match geo.child(poly(m)) {
            Some(child) => child.dirs.clone(),
            None => {
                let pl = geo.planes[poly(m).src as usize];
                vec![[pl[0], pl[1], pl[2]]]
            }
        });
        let dirs: Vec<V3> = normals.filter(|_| level > 1).chain(census::fixed_directions()).filter(|n| seen.insert(n.map(f64::to_bits)) && seen.insert(n.map(|x| (-x).to_bits()))).collect();
        let (mut planes, mut found, mut last) = (HashSet::new(), Vec::new(), usize::MAX);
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
            if self.straddled(&plane, env, &mut last) || !planes.insert(plane.map(f64::to_bits)) {
                continue;
            }
            // after rounding it must still cut nothing and leave a cyclic face on each side
            let whole = |c: &Candidate, s: i8| c.free.as_ref().is_some_and(|f| self.middle.iter().any(|&m| self.cyclic[m] && f.side[m] == s));
            found.extend(self.free_candidate(plane, env, false).filter(|c| whole(c, -1) && whole(c, 1)));
        }
        self.keep_free(found);
    }

    /// -1 / +1: the side a middle member goes to; 0: it straddles and would be cut (or, under
    /// the relaxed cut rule, stays whole: `cuts`).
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

    /// Whether the plane would cut the member.
    fn cuts(&self, env: &Env<'_>, cand: &Candidate, member: usize) -> bool {
        self.side(env.geo, cand, member) == 0
            && (cand.free.is_some() || !env.kept_whole(&cand.on_plane, env.geo.polys[self.set[cand.member] as usize].src, &env.geo.polys[self.set[member] as usize]))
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

    /// The members that the plane cuts and that really cross a face lying on it (`Score::Needed`).
    fn needed(&self, env: &Env<'_>, cand: &Candidate) -> usize {
        if cand.free.is_some() {
            return 0;
        }
        let class = |m: usize| self.graph.cls[cand.member * self.graph.n + m];
        let poly = |m: usize| &env.geo.polys[self.set[m] as usize];
        let faces = || self.middle.iter().copied().filter(|&m| !self.child[m]);
        let on: Vec<usize> = faces().filter(|&m| class(m) == 0).collect();
        faces().filter(|&m| self.cuts(env, cand, m) && on.iter().any(|&o| env.geo.touches(poly(o), poly(m), env.eps))).count()
    }

    /// The given members as polygon ids in a valid draw order (ties by source, then id).
    ///
    /// Members on a cycle have none. Under the relaxed cut rule, which leaves such lists on
    /// purpose, the order among them is then by `Env::outer` alone: outer faces are drawn later.
    /// (Breaking the cycle at the innermost face and following the edges from there is worse:
    /// one wrong step drags the rest along.)
    pub fn order(&self, env: &Env<'_>, members: &[usize]) -> Vec<PolyId> {
        let src = |i: usize| env.geo.polys[self.set[i] as usize].src;
        let order = if env.relaxed.is_some() && members.iter().any(|&i| self.cyclic[i]) {
            let succ = (0..self.graph.n).map(|i| self.graph.succ[i].iter().copied().filter(|&j| self.group[j as usize] != self.group[i]).collect()).collect();
            let between = Graph { n: self.graph.n, cls: Vec::new(), succ, edges: 0 };
            between.topo(members, |i| (env.outer.get(src(i) as usize).copied().unwrap_or(0), src(i), self.set[i]))
        } else {
            self.graph.topo(members, |i| (src(i), self.set[i]))
        };
        order.into_iter().map(|i| self.set[i]).collect()
    }

    /// Splits the middle by the candidate's plane, cutting the straddlers (those that the
    /// relaxed cut rule does not keep whole): the plane's id in the kernel, the negative side
    /// and the positive side.
    pub fn partition(&self, cand: &Candidate, env: &mut Env<'_>) -> (u32, Part, Part) {
        let set = self.set;
        let plane = match &cand.free {
            Some(free) => env.geo.add_plane(free.plane),
            None => env.geo.polys[set[cand.member] as usize].src,
        };
        let (mut neg, mut pos) = (Part::default(), Part::default());
        for &m in &self.middle {
            let side = self.side(env.geo, cand, m);
            let parts = if side == 0 && (cand.free.is_some() || !env.kept_whole(&cand.on_plane, plane, &env.geo.polys[set[m] as usize])) { env.geo.cut(plane, set[m], env.eps, env.subobject) } else { None };
            match (side, parts) {
                (1, _) => pos.push(set[m], m),
                (-1, _) => neg.push(set[m], m),
                (_, Some((f, b))) => {
                    for (part, id) in [(&mut pos, f), (&mut neg, b)] {
                        if env.geo.hides(id) {
                            part.dropped.push(env.geo.polys[id as usize].verts.len());
                            env.geo.dropped.push(id);
                        } else {
                            part.push(id, m)
                        }
                    }
                }
                (_, None) => {
                    if env.geo.centroid_side(plane, &env.geo.polys[set[m] as usize]) >= 0.0 { pos.push(set[m], m) } else { neg.push(set[m], m) }
                }
            }
        }
        (plane, neg, pos)
    }

    /// The classification (`Graph::cls`) of one side of `partition`, taken from this node's.
    ///
    /// An entry of the side is the one of this set wherever its column's face is a member of this
    /// set unchanged: a row's plane is the input plane of its face, which a fragment shares with
    /// the member it was cut from. So only the columns of the new fragments are classified, a few
    /// per row, where a new graph classifies every pair. `Node::new` checks the result against a
    /// new one in debug builds. The simpler version, which classified every node anew: pass None
    /// to `Node::new` (commit d6b8ff7 did so everywhere). Nothing here is kept past a
    /// `Geo::rollback`, which gives fragment ids out again.
    pub fn inherit(&self, geo: &Geo, part: &Part, eps: f64) -> Vec<u8> {
        let (n, old, Part { ids, from, .. }) = (part.ids.len(), self.graph.n, part);
        let kept: Vec<bool> = (0..n).map(|k| ids[k] == self.set[from[k] as usize]).collect();
        let mut cls = vec![0u8; n * n];
        for (a, out) in cls.chunks_exact_mut(n.max(1)).enumerate().take(n) {
            let poly = &geo.polys[ids[a] as usize];
            if geo.child(poly).is_some() {
                // as `Graph::new` has it: a child has no plane
                out.fill(FRONT | BACK);
                out[a] = 0;
                continue;
            }
            let row = &self.graph.cls[from[a] as usize * old..][..old];
            for b in 0..n {
                out[b] = if kept[b] { row[from[b] as usize] } else { geo.classify(poly.src, &geo.polys[ids[b] as usize], eps) };
            }
        }
        cls
    }
}

/// One side of a split: polygon ids, and per id the member of the split set that it is or was
/// cut from (for `Node::inherit`).
#[derive(Default)]
pub struct Part {
    pub ids: Vec<PolyId>,
    from: Vec<u32>,
    /// Corner counts of the pieces on this side that lie inside a solid and were left out.
    dropped: Vec<usize>,
}

impl Part {
    fn push(&mut self, id: PolyId, member: usize) {
        self.ids.push(id);
        self.from.push(member as u32);
    }
}

/// A side's inherited classification is kept for its turn, while the other side's subtree is
/// built, only up to this many members (16 MB); a larger side is classified anew when its turn
/// comes. The sides kept along one path through the tree have at most the faces plus the cuts
/// as members together, so they hold at most this many times that many bytes.
const KEEP_MEMBERS: usize = 4096;

/// `Node::inherit` for the side whose turn comes second, if it is small enough to keep.
fn kept(node: &Node, env: &Env<'_>, part: &Part) -> Option<Vec<u8>> {
    (part.ids.len() <= KEEP_MEMBERS).then(|| node.inherit(env.geo, part, env.eps))
}

/// The child an on-plane polygon goes to: the one it faces (core.md 5.2).
fn facing(geo: &Geo, plane_poly: PolyId, poly: PolyId) -> i8 {
    let a = &geo.planes[geo.polys[plane_poly as usize].src as usize];
    let b = &geo.planes[geo.polys[poly as usize].src as usize];
    if dot(&[a[0], a[1], a[2]], &[b[0], b[1], b[2]]) >= 0.0 { 1 } else { -1 }
}

/// File bytes one cut adds: the two fragment records minus the original, one more node list
/// entry, and about 28 bytes per edge crossed for the new vertex, UV and light entry.
fn cut_bytes(corners: usize, plan: &crate::geom::CutPlan, untextured: bool) -> u64 {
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
    grow(set, None, env, top, stop, pick)
}

/// `conflict_driven` for a set whose classification may be known (`Node::new`).
fn grow(set: Vec<PolyId>, cls: Option<Vec<u8>>, env: &mut Env<'_>, top: bool, stop: bool, pick: Pick) -> Tree {
    let t = Instant::now();
    let node = Node::new(&set, env, stop, cls);
    env.stats.census.seconds[0] += node.graph_seconds;
    env.stats.census.seconds[1] += t.elapsed().as_secs_f64() - node.graph_seconds;
    if top && env.relaxed.is_some() {
        env.outer = outerness(&set, env);
    }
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
                if !node.child[i] && !node.child[j] && g.cls[i * g.n + j] == both && g.cls[j * g.n + i] == both {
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
    // no plane separates this set: one list, and the children on a cycle in it are named
    let stuck = |node: &Node, env: &mut Env<'_>| {
        env.stats.unresolved += 1;
        let on_cycle = (0..node.set.len()).filter(|&i| node.child[i] && node.cyclic[i]);
        let subs: Vec<u32> = on_cycle.filter_map(|i| env.geo.child(&env.geo.polys[node.set[i] as usize]).map(|c| c.sub)).collect();
        env.stats.children_stuck.extend(subs);
    };
    if node.candidates.is_empty() {
        // acyclic, or stuck
        if node.sccs > 0 {
            if let Some(Aside { children, rest, .. }) = node.set_aside(env) {
                let alone = node.child.iter().filter(|&&c| c).count() == 1;
                drop(node);
                let mut tree = conflict_driven(rest, env, false, stop, pick);
                for c in children {
                    // two children are only right with a plane between them, which nobody checked
                    if place_child(&mut tree, c, env) > 0 || !alone {
                        env.stats.unresolved += 1;
                        env.stats.children_stuck.extend(env.geo.child(&env.geo.polys[c as usize]).map(|c| c.sub));
                    }
                }
                return tree;
            }
            stuck(&node, env);
        }
        return Tree::List(node.order(env, &all));
    }
    let t = Instant::now();
    let chosen = pick(&node, env);
    env.stats.census.seconds[2] += t.elapsed().as_secs_f64();
    let cand = &node.candidates[chosen];
    if env.stats.census.on {
        census_node(&node, cand, env);
    }
    let cut: Vec<usize> = node.middle.iter().copied().filter(|&m| node.cuts(env, cand, m)).collect();
    // (a free plane is no face's, so nothing touches it)
    for m in cut.into_iter().filter(|_| cand.free.is_none()) {
        let face = &env.geo.polys[set[cand.member] as usize];
        // the whole input face that gave the plane: arena entry `src`
        env.stats.cuts_touching += env.geo.touches(&env.geo.polys[face.src as usize], &env.geo.polys[set[m] as usize], env.eps) as usize;
    }
    let hand = cand.free.as_ref().and_then(|f| f.hand).map(|k| (env.subobject, k, cand.cuts));
    let t = Instant::now();
    let (plane, neg, pos) = node.partition(cand, env);
    env.stats.census.seconds[3] += t.elapsed().as_secs_f64();
    if neg.ids.is_empty() || pos.ids.is_empty() {
        if neg.dropped.len() + pos.dropped.len() > 0 {
            // all of one side was inside solids: no plane needed, order what is left anew
            let rest = node.before.iter().chain(&node.after).map(|&i| set[i]).chain(neg.ids).chain(pos.ids).collect();
            drop(node);
            return grow(rest, None, env, false, stop, pick);
        }
        stuck(&node, env);
        return Tree::List(node.order(env, &all));
    }
    let (before, after) = (node.order(env, &node.before), node.order(env, &node.after));
    env.stats.hand.extend(hand);
    let (neg_cls, pos_cls) = (node.inherit(env.geo, &neg, env.eps), kept(&node, env, &pos));
    drop(node);
    Tree::Split {
        plane,
        neg: Box::new(grow(neg.ids, Some(neg_cls), env, false, stop, pick)),
        pos: Box::new(grow(pos.ids, pos_cls, env, false, stop, pick)),
        before,
        after,
    }
}

/// `Node::set_aside`. `broken`: one list of all would break the order of the faces (always so under
/// the relaxed cut rule).
struct Aside {
    children: Vec<PolyId>,
    rest: Vec<PolyId>,
    broken: bool,
}

/// `Env::outer` for the faces of `set`. A count, not a distance, so that a decal and the wall it
/// lies on tie whatever the rounding, and keep their input order.
fn outerness(set: &[PolyId], env: &Env<'_>) -> Vec<u32> {
    let geo = &*env.geo;
    let faces: Vec<&Poly> = set.iter().map(|&p| &geo.polys[p as usize]).filter(|p| geo.child(p).is_none()).collect();
    let centres: Vec<V3> = faces.iter().map(|p| [0, 1, 2].map(|k| p.verts.iter().map(|&v| geo.pos[v as usize][k]).sum::<f64>() / p.verts.len() as f64)).collect();
    let mut out = vec![0; geo.first_child as usize];
    for f in faces {
        let (plane, w) = (&geo.planes[f.src as usize], env.eps + geo.dev[f.src as usize]);
        out[f.src as usize] = centres.iter().filter(|c| dist(plane, c) < -w).count() as u32;
    }
    out
}

/// What it costs to draw the child `poly` after face `f`, and before it: the share of the child's
/// depth that lies behind the face, and in front of it, in thousandths (0 only if nothing does).
/// A part pushed a little into a face so goes after that face, which hides only its inner end.
fn sides(f: PolyId, poly: &Poly, env: &Env<'_>) -> (usize, usize) {
    let geo = &*env.geo;
    let src = geo.polys[f as usize].src;
    let bits = geo.classify(src, poly, env.eps);
    let (back, front) = poly.verts.iter().map(|&v| dist(&geo.planes[src as usize], &geo.points(poly)[v as usize])).fold((0.0f64, 0.0f64), |(b, f), d| (b.max(-d), f.max(d)));
    match bits {
        0 => (0, 0),
        FRONT => (0, 1000),
        BACK => (1000, 0),
        _ => {
            let behind = ((1000.0 * back / (back + front)) as usize).clamp(1, 999);
            (behind, 1000 - behind)
        }
    }
}

/// Puts a child that no order fits into the tree of the other members, at the place where the
/// faces drawn on the wrong side of it cost least (`sides`). Ties: the side its centre is on,
/// then late in the list. Returns that cost; 0: the order is right.
fn place_child(tree: &mut Tree, id: PolyId, env: &Env<'_>) -> usize {
    let (cost, path, at) = child_spot(tree, id, env);
    let mut t = tree;
    let mut path = path.into_iter().rev();
    loop {
        match t {
            Tree::List(list) => {
                *list = around_child(list, id, env);
                list.insert(at, id);
                return cost;
            }
            Tree::Split { neg, pos, .. } => t = if path.next().unwrap() { pos } else { neg },
        }
    }
}

/// A leaf's list in an order that is as right for its faces and better for the child: the faces it
/// is mostly in front of, with all that has to be drawn before them, then the others.
fn around_child(list: &[PolyId], id: PolyId, env: &Env<'_>) -> Vec<PolyId> {
    let geo = &*env.geo;
    let bits = |f: PolyId, of: PolyId| geo.classify(geo.polys[f as usize].src, &geo.polys[of as usize], env.eps);
    if env.own_lists != OwnLists::BeforeChildrenAfter || list.iter().any(|&f| geo.child(&geo.polys[f as usize]).is_some()) {
        return list.to_vec();
    }
    let mut first = vec![false; list.len()];
    for i in (0..list.len()).rev() {
        // it must stay before a later face that can hide it
        let (after, before) = sides(list[i], &geo.polys[id as usize], env);
        first[i] = after < before || (i + 1..list.len()).any(|j| first[j] && bits(list[j], list[i]) & BACK != 0 && bits(list[i], list[j]) & FRONT != 0);
    }
    let part = |want: bool| list.iter().zip(&first).filter(move |x| *x.1 == want).map(|x| *x.0);
    part(true).chain(part(false)).collect()
}

/// The best spot for the child in the tree: what the faces it is in the wrong order with cost,
/// the way there from the leaf up (true: the positive side), and the index in the leaf's list.
fn child_spot(tree: &Tree, id: PolyId, env: &Env<'_>) -> (usize, Vec<bool>, usize) {
    let geo = &*env.geo;
    let poly = &geo.polys[id as usize];
    let cloud: Vec<V3> = poly.verts.iter().map(|&v| geo.points(poly)[v as usize]).collect();
    // a face drawn first is wrong if it can hide the child, one drawn later if it can be hidden
    let wrong = |list: &[PolyId], bit: u8| -> usize {
        let cost = list.iter().filter(|&&f| geo.child(&geo.polys[f as usize]).is_none()).map(|&f| sides(f, poly, env));
        cost.map(|(after, before)| if bit == BACK { after } else { before }).sum()
    };
    match tree {
        Tree::List(list) => {
            // a second child in a list costs the first its place: both hang behind all faces
            if list.iter().any(|&f| geo.child(&geo.polys[f as usize]).is_some()) {
                return (1000 * list.len(), Vec::new(), list.len());
            }
            let list = around_child(list, id, env);
            let first = if env.own_lists == OwnLists::BeforeChildrenAfter { 0 } else { list.len() };
            let (cost, Reverse(at)) = (first..=list.len()).map(|k| (wrong(&list[..k], BACK) + wrong(&list[k..], FRONT), Reverse(k))).min().unwrap();
            (cost, Vec::new(), at)
        }
        Tree::Split { plane, neg, pos, before, after } => {
            let pl = geo.planes[*plane as usize];
            // exact, as `Geo::classify` is for a child (core.md 8.1)
            let exact = |src: u32| env.eps + geo.plane_slack(geo.dev[src as usize], env.eps);
            let w = exact(*plane);
            // the faces of the other side that are in the wrong order with what the child has there
            let across = |other: &Tree, side: f64| -> usize {
                let past: Vec<(&V3, f64)> = cloud.iter().map(|x| (x, side * dist(&pl, x))).filter(|x| x.1 > w).collect();
                if past.is_empty() {
                    return 0;
                }
                let mut faces = Vec::new();
                collect(other, &mut faces);
                let bad = |f: &&PolyId| {
                    let f = &geo.polys[**f as usize];
                    let (own, near) = (&geo.planes[f.src as usize], f.verts.iter().map(|&v| side * dist(&pl, &geo.points(f)[v as usize])).fold(f64::INFINITY, f64::min));
                    let band = exact(f.src);
                    // seen from there the child is in front of the face, or from here behind it
                    geo.child(f).is_none() && past.iter().any(|&(x, far)| dist(own, x) > band || (dist(own, x) < -band && near < far))
                };
                1000 * faces.iter().filter(bad).count()
            };
            let fixed = wrong(before, BACK) + wrong(after, FRONT);
            let centre: f64 = cloud.iter().map(|x| dist(&pl, x)).sum();
            let at = |positive: bool| {
                let (own, other, side) = if positive { (pos, neg, -1.0) } else { (neg, pos, 1.0) };
                let (cost, mut path, at) = child_spot(own, id, env);
                path.push(positive);
                (cost + across(other, side) + fixed, path, at)
            };
            let (home, away) = (at(centre >= 0.0), at(centre < 0.0));
            if away.0 < home.0 { away } else { home }
        }
    }
}

/// Every member of a tree, in no particular order.
fn collect(tree: &Tree, out: &mut Vec<PolyId>) {
    match tree {
        Tree::List(list) => out.extend(list),
        Tree::Split { neg, pos, before, after, .. } => {
            out.extend(before.iter().chain(after));
            collect(neg, out);
            collect(pos, out);
        }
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
    let cut: Vec<usize> = node.middle.iter().copied().filter(|&m| node.cuts(env, cand, m)).collect();
    c.split_nodes += 1;
    c.multi_group_nodes += (node.sccs > 1) as usize;
    if cut.is_empty() {
        return;
    }
    c.cutting_nodes += 1;
    c.cuts += cut.len();
    // the ideas are about polygon planes; a plane along a child has to cut
    if cand.free.is_some() {
        return;
    }
    c.cuts_other_group += cut.iter().filter(|&&m| node.group[m] != node.group[cand.member]).count();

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

/// How the planes of a node that all cut something are compared (core.md 5.3). A plane that
/// cuts nothing always wins first, whatever the score.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Score {
    /// The fewest file bytes for its own cuts, then more conflict edges broken, then balance.
    #[default]
    Bytes,
    /// Cuts now plus the cuts to expect further down: Ns + 0.5 (Nf^1.5 + Nb^1.5).
    Expected,
    /// Wasted cuts - 0.5 needed cuts + 0.3 (Nf^1.5 + Nb^1.5). A cut is needed if the cut face really
    /// crosses a face on the plane: one of the two has to be cut on that line in any tree. A cut
    /// by the plane's extension only is wasted (docs/research/plane-choice.md, section 5).
    Needed,
    /// Cut bytes per conflict edge broken, among the `TIE_LIMIT` cheapest planes.
    Conflicts,
}

/// D+A: a plane that cuts nothing if there is one; otherwise the best by its `Score`. With
/// `Score::Bytes` (the strategy `greedy`): the plane whose cuts add the fewest file bytes.
/// Ties: more conflict edges broken, then the better balance, then input order. Deterministic.
pub struct Greedy(pub Score);

/// Among the cheapest planes, only this many are compared by edges broken (it costs O(edges)).
const TIE_LIMIT: usize = 32;

/// The candidates ordered by `score`, the best first; uncuttable ones last. With
/// `Score::Conflicts` only the `TIE_LIMIT` cheapest.
fn ranked(node: &Node, env: &Env<'_>, score: Score) -> Vec<usize> {
    let c = &node.candidates;
    let mut all: Vec<usize> = (0..c.len()).collect();
    if score == Score::Conflicts {
        all.sort_by_key(|&i| (c[i].cut_bytes, c[i].member));
        all.truncate(TIE_LIMIT);
    }
    // x * sqrt(x), not powf: the same bits on every platform
    let grown = |n: u32| n as f64 * (n as f64).sqrt();
    let mut keyed: Vec<(bool, f64, u32, usize, usize)> = all
        .into_iter()
        .map(|i| {
            let x = &c[i];
            let (value, balance) = match score {
                Score::Bytes => (x.cut_bytes as f64, x.neg.abs_diff(x.pos)),
                // a straddler the relaxed rule keeps whole counts as a cut here too, so planes
                // that keep every order are still preferred
                Score::Expected => ((x.cuts + x.kept) as f64 + 0.5 * (grown(x.pos) + grown(x.neg)), 0),
                Score::Needed => {
                    ((x.cuts + x.kept) as f64 - 1.5 * node.needed(env, x) as f64 + 0.3 * (grown(x.pos) + grown(x.neg)), 0)
                }
                Score::Conflicts => (x.cut_bytes as f64 / node.edges_broken(env.geo, x).max(1) as f64, x.neg.abs_diff(x.pos)),
            };
            (x.cut_bytes >= UNCUTTABLE, value, balance, x.member, i)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then((a.2, a.3).cmp(&(b.2, b.3))));
    keyed.into_iter().map(|k| k.4).collect()
}

pub fn greedy_pick(node: &Node, env: &mut Env<'_>, score: Score) -> usize {
    let best = node.candidates.iter().map(|c| c.cut_bytes).min().unwrap();
    if best > 0 && score != Score::Bytes {
        return ranked(node, env, score)[0];
    }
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
        conflict_driven(set, env, true, true, &mut |node, env| greedy_pick(node, env, self.0))
    }
}

/// Greedy's own pick first, then the next best planes by `score` (by bytes where the pick
/// cuts nothing): at most `k` candidate indices.
fn shortlist(node: &Node, env: &mut Env<'_>, k: usize, score: Score) -> Vec<usize> {
    let first = greedy_pick(node, env, score);
    let by = if node.candidates[first].cut_bytes > 0 { score } else { Score::Bytes };
    let mut rest = ranked(node, env, by);
    rest.retain(|&i| i != first);
    rest.truncate(k.max(1) - 1);
    rest.insert(0, first);
    rest
}

/// D+B: each plane of the shortlist is rated by its own cut bytes plus the cut bytes greedy
/// then needs in both children, `depth` levels down (default: to the leaves, a full greedy
/// rollout). Greedy's own pick is rated first, so the tree never costs more cut bytes than
/// greedy's. Bounded by counted work, so the same input gives the same tree on any machine,
/// unless the optional deadline is reached first.
pub struct Lookahead {
    pub width: usize,
    pub depth: usize,
    /// Compares the planes, for greedy's pick, the shortlist and the rollouts.
    pub score: Score,
    /// Rollouts charge 10 per cut and 1 per split node instead of cut bytes.
    pub counts: bool,
    /// No candidate is rated once the rollouts have used this much work (`Stats::work`); a
    /// rollout that has started is finished.
    pub work_limit: u64,
    /// The same by wall time (`time_budget_ms`), off if None.
    pub deadline: Option<Instant>,
    /// Report the work used (`params.progress`).
    pub progress: Option<Arc<Progress>>,
    /// The part of this search's work that `progress` already has.
    pub reported: AtomicU64,
}

/// The work used by all searches of one build, which may run on several threads: the share of
/// `total` for `Control`, and a line to stderr every 10 %.
pub struct Progress {
    total: u64,
    done: AtomicU64,
    /// The last share printed, in per cent.
    printed: Mutex<u64>,
}

impl Progress {
    pub fn new(total: u64) -> Progress {
        Progress { total, done: 0.into(), printed: Mutex::new(0) }
    }

    fn add(&self, work: u64) {
        let done = self.done.fetch_add(work, Ordering::Relaxed).saturating_add(work);
        control::set_share(done, self.total);
        let share = done.min(self.total).saturating_mul(10) / self.total.max(1) * 10;
        let mut printed = self.printed.lock().unwrap();
        if share > *printed {
            *printed = share;
            eprintln!("[darkbsp] search: {share} % of the work limit used");
        }
    }
}

/// What a set costs that no plane splits any further although it holds a cycle: nothing may
/// be left that way, except under the relaxed cut rule, where it counts by the conflict edges
/// on its cycles, each like a quad cut in two (`quad_cut`; without the new vertices). The rule is about
/// faces: a child on a cycle is as bad as without it.
fn stuck_cost(node: &Node, env: &Env<'_>, quad_cut: u64) -> u64 {
    if env.relaxed.is_none() || (0..node.graph.n).any(|i| node.child[i] && node.cyclic[i]) {
        return UNCUTTABLE;
    }
    quad_cut * (0..node.graph.n).filter(|&i| node.cyclic[i]).map(|i| node.graph.succ[i].iter().filter(|&&j| node.group[j as usize] == node.group[i]).count() as u64).sum::<u64>()
}

impl Lookahead {
    /// What a rollout charges for a split plane (see `counts`).
    fn charge(&self, c: &Candidate) -> u64 {
        if self.counts && c.cut_bytes < UNCUTTABLE { 10 * (c.cuts + c.kept) as u64 + 1 } else { c.cut_bytes }
    }

    /// What a split saves by the pieces it leaves out (hidden.rs), in the units of `charge`.
    fn saved(&self, neg: &Part, pos: &Part) -> u64 {
        neg.dropped.iter().chain(&pos.dropped).map(|&n| if self.counts { 10 } else { 15 + 6 * n as u64 }).sum()
    }

    /// What greedy spends on `set` within `depth` further levels. Cuts stay in `env.geo`;
    /// the caller rolls them back. `cls`: the set's classification, if known (`Node::new`).
    /// `limit`: the cost at which the plane has lost. The rollout ends there, with at least that much.
    fn greedy_cost(&self, set: &[PolyId], cls: Option<Vec<u8>>, env: &mut Env<'_>, depth: usize, limit: u64) -> u64 {
        if limit == 0 {
            return 0;
        }
        env.stats.work += (set.len() * (set.len() + env.hand.len())) as u64;  // a node rates every plane against every face
        let node = Node::new(set, env, true, cls);
        if node.candidates.is_empty() {
            if node.sccs == 0 {
                return 0;
            }
            return match node.set_aside(env) {
                Some(Aside { rest, broken: true, .. }) => {
                    drop(node);
                    UNCUTTABLE + self.greedy_cost(&rest, None, env, depth, limit)
                }
                _ => stuck_cost(&node, env, if self.counts { 10 } else { 37 }),
            };
        }
        let cand = &node.candidates[greedy_pick(&node, env, self.score)];
        let own = self.charge(cand);
        if depth == 0 {
            return own;
        }
        let (_, neg, pos) = node.partition(cand, env);
        // a straddler that could not be cut left everything on one side: `conflict_driven` stops here
        let own = own.saturating_sub(self.saved(&neg, &pos));
        if (neg.ids.is_empty() || pos.ids.is_empty()) && neg.dropped.len() + pos.dropped.len() == 0 {
            return own;
        }
        let (neg_cls, pos_cls) = (node.inherit(env.geo, &neg, env.eps), kept(&node, env, &pos));
        drop(node);
        let cost = own + self.greedy_cost(&neg.ids, Some(neg_cls), env, depth - 1, limit.saturating_sub(own));
        cost + self.greedy_cost(&pos.ids, pos_cls, env, depth - 1, limit.saturating_sub(cost))
    }
}

impl Strategy for Lookahead {
    fn name(&self) -> &'static str {
        "lookahead"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        conflict_driven(set, env, true, true, &mut |node, env| {
            // the shortlist starts with greedy's pick, and only a strictly lower cost replaces it
            let list = shortlist(node, env, self.width, self.score);
            let (mut best, mut best_cost) = (list[0], u64::MAX);
            let mut rated = Vec::new();
            for &i in &list {
                if self.deadline.is_some_and(|d| Instant::now() >= d) {
                    env.stats.time_up = true;
                    break;
                }
                if env.stats.work >= self.work_limit {
                    env.stats.work_up = true;
                    break;
                }
                let cand = &node.candidates[i];
                let mark = env.geo.mark();
                let (_, neg, pos) = node.partition(cand, env);
                // the node lives on, so each side's classification is taken when its turn comes
                let mut cost = self.charge(cand).saturating_sub(self.saved(&neg, &pos));
                for side in [&neg, &pos] {
                    if cost < best_cost {
                        cost += self.greedy_cost(&side.ids, Some(node.inherit(env.geo, side, env.eps)), env, self.depth, best_cost - cost);
                    }
                }
                env.geo.rollback(mark);
                if let Some(progress) = &self.progress {
                    progress.add(env.stats.work.saturating_sub(self.reported.swap(env.stats.work, Ordering::Relaxed)));
                }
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
            .map(|&p| &geo.polys[p as usize])
            .filter(|poly| geo.child(poly).is_none())
            .map(|poly| 13 + if flags[poly.src as usize] & FLAG_UNTEXTURED != 0 { 4 } else { 6 } * poly.verts.len() as u64)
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
    /// No restart is started after this; None: all `count` restarts (deterministic).
    pub deadline: Option<Instant>,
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
        let list = shortlist(node, env, self.top_k, Score::Bytes);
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
        let (flags, eps, subobject, own_lists, free_planes, sweep_planes, relaxed, hand) = (env.flags, env.eps, env.subobject, env.own_lists, env.free_planes, env.sweep_planes, env.relaxed, env.hand);
        let (best, done) = {
            let base: &Geo = env.geo;
            let one = |i: usize| {
                let (mut geo, mut stats) = (base.clone(), Stats::default());
                let mut e = Env { geo: &mut geo, flags, eps, subobject, own_lists, free_planes, sweep_planes, hand, relaxed, outer: Vec::new(), stats: &mut stats };
                let tree = if i == 0 {
                    conflict_driven(set.clone(), &mut e, true, true, &mut |node, e| greedy_pick(node, e, Score::Bytes))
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
                    while self.deadline.is_none_or(|d| Instant::now() < d) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Mode, Options, StrategyName, validate};

    /// Runs `test` on 20 crossing cards.
    fn with_cards(relaxed: Option<f64>, test: impl FnOnce(&[PolyId], &mut Env<'_>)) {
        let owned = crate::generate::cards(20, 1);
        let m = owned.as_mesh();
        let set: Vec<PolyId> = (0..m.poly_flags.len() as u32).collect();
        let val = validate::validate(&m, &[set.clone()], &Options::new(Mode::Full, StrategyName::Greedy));
        let polys = set.iter().map(|&p| {
            let r = m.poly_loop_start[p as usize]..m.poly_loop_start[p as usize + 1];
            Poly { verts: m.loop_vertex[r.start as usize..r.end as usize].to_vec(), corners: r.collect(), src: p }
        });
        let f64s = |v: &[f32; 4]| v.map(|x| x as f64);
        let mut geo = Geo::new(m.vertices.iter().map(|v| v.map(|x| x as f64)).collect(), val.planes.iter().map(f64s).collect(), val.dev.clone(), polys.collect());
        let mut stats = Stats::default();
        let mut env = Env { geo: &mut geo, flags: m.poly_flags, eps: val.eps[0], subobject: 0, own_lists: OwnLists::BeforeChildrenAfter,
                            free_planes: true, sweep_planes: 1, hand: &[], relaxed, outer: Vec::new(), stats: &mut stats };
        test(&set, &mut env);
    }

    /// A rollout that ends early must never look cheaper than its limit, and one that stays
    /// below its limit must cost what the whole one does: then `best_cost` picks the same plane.
    #[test]
    fn a_limit_on_a_rollout_never_changes_which_plane_wins() {
        with_cards(None, |set, env| {
            for score in [Score::Bytes, Score::Needed] {
                let search = Lookahead { width: 8, depth: usize::MAX, score, counts: false, work_limit: u64::MAX, deadline: None, progress: None, reported: 0.into() };
                let mut cost = |limit| {
                    let mark = env.geo.mark();
                    let c = search.greedy_cost(set, None, env, usize::MAX, limit);
                    env.geo.rollback(mark);
                    c
                };
                let whole = cost(u64::MAX);
                assert!(whole > 100);
                assert_eq!(cost(whole + 1), whole);
                for limit in [whole, whole - 1, whole / 2, whole / 7, 1] {
                    assert!(cost(limit) >= limit, "limit {limit} of {whole}");
                }
            }
        });
    }

    /// Under the relaxed rule a crossing face with a small piece beyond the plane stays whole. It is
    /// wrong order, not progress.
    #[test]
    fn a_face_kept_whole_is_no_needed_cut() {
        with_cards(Some(0.3), |set, env| {
            let node = Node::new(set, env, true, None);
            let on = |x: &Candidate, m: usize| node.graph.cls[x.member * node.graph.n + m] == 0;
            let touching = |x: &Candidate, m: usize| (0..set.len()).any(|o| on(x, o) && env.geo.touches(&env.geo.polys[set[o] as usize], &env.geo.polys[set[m] as usize], env.eps));
            let kept = |x: &&Candidate| x.free.is_none() && node.middle.iter().any(|&m| node.side(env.geo, x, m) == 0 && !node.cuts(env, x, m) && touching(x, m));
            assert!(node.candidates.iter().any(|x| kept(&x)), "no card is kept whole: the test shows nothing");
            for x in &node.candidates {
                let want = if x.free.is_some() { 0 } else { node.middle.iter().filter(|&&m| node.cuts(env, x, m) && touching(x, m)).count() };
                assert_eq!(node.needed(env, x), want);
                assert!(want <= x.cuts as usize);
            }
        });
    }
}
