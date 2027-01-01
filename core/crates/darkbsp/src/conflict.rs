//! The occlusion relation as a digraph, its strongly connected components and stable
//! topological orders (core.md 5.1, 5.2).
//!
//! occ(A, B): some vertex of B is behind A's plane and some vertex of A is in front of B's
//! plane, both by more than the band. Then A can hide B, so B must be drawn before A. The
//! condition is necessary for occlusion, so the relation is conservative.
//!
//! A child subobject in the set (`Geo::child`) is a volume without a plane and is never culled:
//! A can hide it if it has a point behind A's plane, and it can hide A if it has a point in
//! front of A's plane. Two children can always hide each other.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::geom::{BACK, FRONT, Geo, PolyId};

pub struct Graph {
    pub n: usize,
    /// `cls[a * n + b]`: FRONT | BACK bits of polygon b against the plane of polygon a.
    pub cls: Vec<u8>,
    /// `succ[i]` holds j when i must be drawn before j.
    pub succ: Vec<Vec<u32>>,
    pub edges: usize,
}

impl Graph {
    // shortcut: O(n^2) time and n^2 bytes per tree node; fine up to the ~5000 polygons the
    // format's byte budget allows. Upgrade to a spatial index if that ever changes.
    /// `child_last`: a call node's after-list is not trusted, so a polygon that would have to
    /// be drawn after a child is in conflict with it.
    pub fn new(geo: &Geo, set: &[PolyId], eps: f64, child_last: bool) -> Graph {
        let n = set.len();
        let mut cls = vec![0u8; n * n];
        let child = Graph::children(geo, set);
        for (a, row) in cls.chunks_mut(n.max(1)).enumerate() {
            Graph::classify(geo, set, &child, eps, a, row);
        }
        Graph::from_cls(cls, &child, child_last)
    }

    /// Per member of the set, whether it is a child volume.
    pub fn children(geo: &Geo, set: &[PolyId]) -> Vec<bool> {
        set.iter().map(|&p| geo.child(&geo.polys[p as usize]).is_some()).collect()
    }

    /// Row `a` of `cls`: every member against the plane of member `a`.
    pub fn classify(geo: &Geo, set: &[PolyId], child: &[bool], eps: f64, a: usize, row: &mut [u8]) {
        if child[a] {
            // no plane: with both bits set, the edge rule below reads only the other's plane
            row.fill(FRONT | BACK);
            row[a] = 0;
            return;
        }
        let plane = geo.polys[set[a] as usize].src;
        for (c, &b) in row.iter_mut().zip(set) {
            *c = geo.classify(plane, &geo.polys[b as usize], eps);
        }
    }

    /// The graph of a classification `cls` (as the field); `child`: per member, a child volume.
    pub fn from_cls(cls: Vec<u8>, child: &[bool], child_last: bool) -> Graph {
        let n = child.len();
        let mut succ = vec![Vec::new(); n];
        let mut edges = 0;
        // In tiles, so that the reads down a column, cls[j * n + i], stay in the cache. succ[i]
        // still gets its j in rising order.
        const TILE: usize = 64;
        for i0 in (0..n).step_by(TILE) {
            for j0 in (0..n).step_by(TILE) {
                for i in i0..n.min(i0 + TILE) {
                    for j in j0..n.min(j0 + TILE) {
                        // i before j  <=>  occ(j, i): i has a vertex behind j's plane, j one in front of i's
                        if cls[j * n + i] & BACK != 0 && cls[i * n + j] & FRONT != 0 {
                            succ[i].push(j as u32);
                            edges += 1;
                        }
                    }
                }
            }
        }
        for c in (0..n).filter(|&c| child_last && child[c]) {
            for p in succ[c].clone() {
                if !succ[p as usize].contains(&(c as u32)) {
                    succ[p as usize].push(c as u32);
                    edges += 1;
                }
            }
        }
        Graph { n, cls, succ, edges }
    }

    /// Per node: whether it lies on a cycle (its strongly connected component has more than
    /// one node); the number of such components; and per node the id of its component.
    /// Iterative Tarjan, so deep graphs cannot overflow the stack.
    pub fn cyclic(&self) -> (Vec<bool>, usize, Vec<u32>) {
        const NONE: u32 = u32::MAX;
        let n = self.n;
        let (mut index, mut low) = (vec![NONE; n], vec![0u32; n]);
        let (mut on_stack, mut stack) = (vec![false; n], Vec::new());
        let (mut cyclic, mut group, mut groups) = (vec![false; n], vec![0u32; n], 0u32);
        let (mut next, mut sccs) = (0u32, 0usize);
        let mut work: Vec<(u32, usize)> = Vec::new();
        for root in 0..n {
            if index[root] != NONE {
                continue;
            }
            work.push((root as u32, 0));
            while let Some(&(v, i)) = work.last() {
                let vu = v as usize;
                if i == 0 {
                    index[vu] = next;
                    low[vu] = next;
                    next += 1;
                    stack.push(v);
                    on_stack[vu] = true;
                }
                if let Some(&w) = self.succ[vu].get(i) {
                    work.last_mut().unwrap().1 += 1;
                    let wu = w as usize;
                    if index[wu] == NONE {
                        work.push((w, 0));
                    } else if on_stack[wu] {
                        low[vu] = low[vu].min(index[wu]);
                    }
                    continue;
                }
                work.pop();
                if let Some(&(parent, _)) = work.last() {
                    low[parent as usize] = low[parent as usize].min(low[vu]);
                }
                if low[vu] == index[vu] {
                    let start = stack.iter().rposition(|&x| x == v).unwrap();
                    let comp: Vec<u32> = stack.drain(start..).collect();
                    for &x in &comp {
                        on_stack[x as usize] = false;
                        cyclic[x as usize] = comp.len() > 1;
                        group[x as usize] = groups;
                    }
                    groups += 1;
                    sccs += usize::from(comp.len() > 1);
                }
            }
        }
        (cyclic, sccs, group)
    }

    /// Nodes reachable from `start` along `succ` (forward) or against it (backward).
    pub fn reach(&self, start: &[bool], forward: bool) -> Vec<bool> {
        let pred: Vec<Vec<u32>>;
        let adj = if forward {
            &self.succ
        } else {
            let mut p = vec![Vec::new(); self.n];
            for (i, s) in self.succ.iter().enumerate() {
                for &j in s {
                    p[j as usize].push(i as u32);
                }
            }
            pred = p;
            &pred
        };
        let mut seen = start.to_vec();
        let mut todo: Vec<u32> = (0..self.n as u32).filter(|&i| start[i as usize]).collect();
        while let Some(v) = todo.pop() {
            for &w in &adj[v as usize] {
                if !seen[w as usize] {
                    seen[w as usize] = true;
                    todo.push(w);
                }
            }
        }
        seen
    }

    /// A draw order of the nodes in `members` that respects every edge between them. Ties go
    /// to the smaller `key` (input order), so decals stay above their base. If the members
    /// hold a cycle, it is broken at the smallest key; the caller counts that as unresolved.
    pub fn topo<K: Ord + Copy>(&self, members: &[usize], key: impl Fn(usize) -> K) -> Vec<usize> {
        let mut inside = vec![false; self.n];
        for &i in members {
            inside[i] = true;
        }
        let mut indeg = vec![0u32; self.n];
        for &i in members {
            for &j in &self.succ[i] {
                if inside[j as usize] {
                    indeg[j as usize] += 1;
                }
            }
        }
        let mut ready: BinaryHeap<Reverse<(K, usize)>> =
            members.iter().filter(|&&i| indeg[i] == 0).map(|&i| Reverse((key(i), i))).collect();
        let mut done = vec![false; self.n];
        let mut out = Vec::with_capacity(members.len());
        while out.len() < members.len() {
            let i = match ready.pop() {
                Some(Reverse((_, i))) => i,
                None => *members.iter().filter(|&&i| !done[i]).min_by_key(|&&i| key(i)).unwrap(),
            };
            if done[i] {
                continue;
            }
            done[i] = true;
            out.push(i);
            for &j in &self.succ[i] {
                let j = j as usize;
                if inside[j] && !done[j] {
                    indeg[j] = indeg[j].saturating_sub(1);
                    if indeg[j] == 0 {
                        ready.push(Reverse((key(j), j)));
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(n: usize, edges: &[(u32, u32)]) -> Graph {
        let mut succ = vec![Vec::new(); n];
        for &(a, b) in edges {
            succ[a as usize].push(b);
        }
        Graph { n, cls: Vec::new(), succ, edges: edges.len() }
    }

    #[test]
    fn cycle_members_are_found_and_the_tail_is_not() {
        let g = graph(5, &[(0, 1), (1, 2), (2, 0), (2, 3), (4, 0)]);
        let (cyclic, sccs, group) = g.cyclic();
        assert_eq!(cyclic, vec![true, true, true, false, false]);
        assert_eq!(sccs, 1);
        assert!(group[0] == group[1] && group[1] == group[2] && group[3] != group[0] && group[4] != group[0] && group[3] != group[4]);
        assert_eq!(g.reach(&cyclic, true), vec![true, true, true, true, false]);
        assert_eq!(g.reach(&cyclic, false), vec![true, true, true, false, true]);
    }

    #[test]
    fn topological_order_respects_edges_and_breaks_ties_by_key() {
        let g = graph(4, &[(3, 0), (2, 0)]);
        assert_eq!(g.topo(&[0, 1, 2, 3], |i| (i as u32, 0)), vec![1, 2, 3, 0]);
        assert_eq!(g.topo(&[0, 1], |i| (i as u32, 0)), vec![0, 1]);
    }

    #[test]
    fn topological_order_of_a_cycle_still_lists_every_member_once() {
        let g = graph(3, &[(0, 1), (1, 2), (2, 0)]);
        let mut o = g.topo(&[0, 1, 2], |i| (i as u32, 0));
        o.sort();
        assert_eq!(o, vec![0, 1, 2]);
    }

    #[test]
    fn a_long_chain_does_not_overflow_the_stack() {
        let n = 200_000;
        let edges: Vec<(u32, u32)> = (0..n as u32 - 1).map(|i| (i, i + 1)).collect();
        assert_eq!(graph(n, &edges).cyclic().1, 0);
    }
}
