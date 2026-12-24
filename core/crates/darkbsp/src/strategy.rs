//! Ordering strategies behind one trait, and the conflict-driven driver they share
//! (core.md 5.2, 5.3).
//!
//! Objective, in this order: correct draw order, fit the limits, the smallest final file
//! (fewest new faces from cuts), then fewer split nodes, then a balanced tree.

use std::collections::HashSet;

use crate::conflict::Graph;
use crate::geom::{BACK, FRONT, Geo, PolyId, dot};
use crate::{FLAG_UNTEXTURED, OwnLists};

/// Semantic tree of one subobject. `neg`/`pos` are the two sides of the plane of input
/// polygon `plane`; `before`/`after` are drawn before and after both subtrees.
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
}

/// Shared services of a build: the geometry kernel and the settings every strategy obeys.
pub struct Env<'a> {
    pub geo: &'a mut Geo,
    /// Flags per input polygon.
    pub flags: &'a [u8],
    pub eps: f64,
    pub subobject: u32,
    pub own_lists: OwnLists,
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
}

/// What a plane picker sees at one tree node.
pub struct Node<'a> {
    pub set: &'a [PolyId],
    pub graph: &'a Graph,
    /// Per set member: on a conflict cycle.
    pub cyclic: &'a [bool],
    /// Set members the plane has to partition (the cyclic middle).
    pub middle: &'a [usize],
    pub candidates: &'a [Candidate],
}

impl Node<'_> {
    /// -1 / +1: the side a middle member goes to; 0: it straddles and would be cut.
    pub fn side(&self, geo: &Geo, cand: &Candidate, member: usize) -> i8 {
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
        for &m in self.middle {
            side[m] = self.side(geo, cand, m);
        }
        self.middle
            .iter()
            .filter(|&&i| self.cyclic[i] && side[i] != 0)
            .map(|&i| self.graph.succ[i].iter().filter(|&&j| self.cyclic[j as usize] && side[j as usize] == -side[i]).count())
            .sum()
    }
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

/// The conflict-driven driver. `pick` chooses among the candidate planes of a node.
pub fn conflict_driven(set: Vec<PolyId>, env: &mut Env<'_>, top: bool, pick: &mut dyn FnMut(&Node, &Geo) -> usize) -> Tree {
    let g = Graph::new(env.geo, &set, env.eps);
    let (cyclic, sccs) = g.cyclic();
    if top {
        env.stats.conflict_edges += g.edges;
        env.stats.cyclic_sccs += sccs;
    }
    let keys: Vec<(u32, u32)> = set.iter().map(|&p| (env.geo.polys[p as usize].src, p)).collect();
    let key = |i: usize| keys[i];
    let ids = |order: Vec<usize>| order.into_iter().map(|i| set[i]).collect::<Vec<PolyId>>();
    let all: Vec<usize> = (0..set.len()).collect();
    if sccs == 0 {
        return Tree::List(ids(g.topo(&all, key)));
    }

    // Peel: what can be drawn before every cycle, and what after every cycle, needs no plane.
    let from_cycle = g.reach(&cyclic, true);
    let to_cycle = g.reach(&cyclic, false);
    let (mut before, mut after, mut middle) = (Vec::new(), Vec::new(), Vec::new());
    for i in all {
        let peel_before = !from_cycle[i] && env.own_lists != OwnLists::Untrusted;
        let peel_after = from_cycle[i] && !to_cycle[i] && env.own_lists == OwnLists::BeforeChildrenAfter;
        if peel_before {
            before.push(i);
        } else if peel_after {
            after.push(i);
        } else {
            middle.push(i);
        }
    }

    // Candidate planes: the planes of polygons on a cycle, one per distinct plane.
    let mut seen = HashSet::new();
    let mut candidates = Vec::new();
    for &c in middle.iter().filter(|&&i| cyclic[i]) {
        let src = env.geo.polys[set[c] as usize].src;
        if !seen.insert(env.geo.planes[src as usize].map(f64::to_bits)) {
            continue;
        }
        let mut cand = Candidate { member: c, cut_bytes: 0, cuts: 0, neg: 0, pos: 0 };
        for &m in &middle {
            match g.cls[c * g.n + m] {
                x if x == FRONT => cand.pos += 1,
                x if x == BACK => cand.neg += 1,
                0 => {
                    if facing(env.geo, set[c], set[m]) > 0 { cand.pos += 1 } else { cand.neg += 1 }
                }
                _ => {
                    let poly = &env.geo.polys[set[m] as usize];
                    let signs = env.geo.signs(src, poly, env.eps);
                    cand.cut_bytes += match Geo::cut_plan(&signs) {
                        Some(plan) => cut_bytes(poly.verts.len(), &plan, env.flags[poly.src as usize] & FLAG_UNTEXTURED != 0),
                        None => UNCUTTABLE,
                    };
                    cand.cuts += 1;
                    cand.neg += 1;
                    cand.pos += 1;
                }
            }
        }
        if cand.neg > 0 && cand.pos > 0 {
            candidates.push(cand);
        }
    }
    let unresolved = |env: &mut Env<'_>| {
        // no plane separates this set: keep it as one list and say so
        env.stats.unresolved += 1;
        Tree::List(ids(g.topo(&(0..set.len()).collect::<Vec<_>>(), key)))
    };
    if candidates.is_empty() {
        return unresolved(env);
    }
    let node = Node { set: &set, graph: &g, cyclic: &cyclic, middle: &middle, candidates: &candidates };
    let chosen = &candidates[pick(&node, env.geo)];
    let plane = env.geo.polys[set[chosen.member] as usize].src;

    let (mut neg, mut pos) = (Vec::new(), Vec::new());
    for &m in &middle {
        match node.side(env.geo, chosen, m) {
            1 => pos.push(set[m]),
            -1 => neg.push(set[m]),
            _ => match env.geo.cut(plane, set[m], env.eps, env.subobject) {
                Some((f, b)) => {
                    pos.push(f);
                    neg.push(b);
                }
                None => {
                    if env.geo.centroid_side(plane, &env.geo.polys[set[m] as usize]) >= 0.0 { pos.push(set[m]) } else { neg.push(set[m]) }
                }
            },
        }
    }
    if neg.is_empty() || pos.is_empty() {
        return unresolved(env);
    }
    let (before, after) = (ids(g.topo(&before, key)), ids(g.topo(&after, key)));
    drop(g);
    Tree::Split {
        plane,
        neg: Box::new(conflict_driven(neg, env, false, pick)),
        pos: Box::new(conflict_driven(pos, env, false, pick)),
        before,
        after,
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

pub fn greedy_pick(node: &Node, geo: &Geo) -> usize {
    let best = node.candidates.iter().map(|c| c.cut_bytes).min().unwrap();
    node.candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.cut_bytes == best)
        .take(TIE_LIMIT)
        .min_by_key(|(_, c)| (std::cmp::Reverse(node.edges_broken(geo, c)), c.neg.abs_diff(c.pos), c.member))
        .map(|(i, _)| i)
        .unwrap()
}

impl Strategy for Greedy {
    fn name(&self) -> &'static str {
        "greedy"
    }
    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        conflict_driven(set, env, true, &mut greedy_pick)
    }
}
