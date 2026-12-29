//! Semantic trees -> the file-level node table and polygon order (core.md 3.3, 5.4, 5.5).
//! The only code that reads `Traversal`.

use std::collections::HashMap;

use crate::geom::{Geo, PolyId, dist};
use crate::strategy::Tree;
use crate::{EyeFrontFirst, FLAG_UNTEXTURED, ListOrder, Mesh, Output, Traversal};

#[derive(Clone, Copy)]
enum Ref {
    None,
    Value(i32),
    Row(usize),
    /// the `subobj` node of a subobject, known once every block is laid out
    Sub(usize),
}

struct Row {
    ty: u8,
    a: Ref,
    b: Ref,
    plane: [f32; 4],
    plane_poly: i32,
    list: Vec<PolyId>,
    before: u32,
    sub: usize,
}

#[derive(Default)]
pub struct Emitted {
    pub out: Output,
    pub pgon_bytes: u64,
    pub node_bytes: u64,
    /// per subobject: polygon bytes, node bytes, polygons out, split nodes, depth
    pub sub_pgon: Vec<u64>,
    pub sub_node: Vec<u64>,
    pub sub_polys: Vec<u64>,
    pub sub_splits: Vec<u64>,
    pub sub_depth: Vec<u64>,
    pub leaves: u64,
    pub leaf_depth_sum: u64,
}

struct Emitter<'a> {
    geo: &'a Geo,
    t: &'a Traversal,
    planes: &'a [[f32; 4]],
    rows: Vec<Row>,
    kids_at: HashMap<usize, Vec<usize>>,
    leaf: usize,
    sub: usize,
    e: Emitted,
}

/// The corners of each polygon to write for a convex piece with `n` corners. A cut can leave a
/// piece one corner bigger than the face was; over `MAX_CORNERS` it is halved along a diagonal.
/// The halves lie in one plane and one list, so their order does not matter.
fn halves(corners: Vec<usize>) -> Vec<Vec<usize>> {
    if corners.len() <= crate::validate::MAX_CORNERS {
        return vec![corners];
    }
    let k = corners.len() / 2;
    let second = corners[k..].iter().chain(&corners[..1]).copied().collect();
    [corners[..=k].to_vec(), second].into_iter().flat_map(halves).collect()
}

fn leaves(t: &Tree) -> usize {
    match t {
        Tree::List(_) => 1,
        Tree::Split { neg, pos, .. } => leaves(neg) + leaves(pos),
    }
}

/// Index (negative side first) of the leaf whose region contains `p`.
fn leaf_of(t: &Tree, geo: &Geo, p: &[f64; 3]) -> usize {
    match t {
        Tree::List(_) => 0,
        Tree::Split { plane, neg, pos, .. } => {
            if dist(&geo.planes[*plane as usize], p) < 0.0 { leaf_of(neg, geo, p) } else { leaves(neg) + leaf_of(pos, geo, p) }
        }
    }
}

impl Emitter<'_> {
    fn ordered(&self, mut list: Vec<PolyId>) -> Vec<PolyId> {
        if self.t.list_order == ListOrder::Reverse {
            list.reverse();
        }
        list
    }

    fn row(&mut self, ty: u8, a: Ref, b: Ref, list: Vec<PolyId>, before: u32) -> usize {
        self.rows.push(Row { ty, a, b, plane: [0.0; 4], plane_poly: -1, list, before, sub: self.sub });
        self.rows.len() - 1
    }

    /// Emits the subtree in depth-first order and returns the row of its root.
    /// `extra`: polygons drawn before everything in this subtree (partial mode's opaque list).
    fn tree(&mut self, t: &Tree, extra: Vec<PolyId>, depth: u64) -> usize {
        match t {
            Tree::List(l) => {
                // children the builder ordered inside this list (core.md 5.4)
                let (mut polys, mut called) = (Vec::new(), Vec::new());
                for &id in l {
                    match self.geo.child(&self.geo.polys[id as usize]) {
                        Some(child) => called.push((polys.len(), child.sub as usize)),
                        None => polys.push(id),
                    }
                }
                let mut kids = self.kids_at.remove(&self.leaf).unwrap_or_default();
                self.leaf += 1;
                self.e.leaves += 1;
                self.e.leaf_depth_sum += depth;
                self.e.sub_depth[self.sub] = self.e.sub_depth[self.sub].max(depth);
                if let &[(at, child)] = &called[..] {
                    // children without faces draw nothing: they hang on forks above the call
                    let first = self.rows.len();
                    for (i, &kid) in kids.iter().enumerate() {
                        self.row(1, Ref::Sub(kid), Ref::Row(first + i + 1), Vec::new(), 0);
                    }
                    // one child: the polygons before it, the call, the polygons after it
                    let before = self.ordered(extra.into_iter().chain(polys[..at].iter().copied()).collect());
                    let nb = before.len() as u32;
                    let list = before.into_iter().chain(self.ordered(polys[at..].to_vec())).collect();
                    self.row(2, Ref::Sub(child), Ref::None, list, nb);
                    return first;
                }
                // several children in one list: the builder found no order (it says so), and
                // they hang on a fork chain after all polygons, as in the legacy layout
                kids.extend(called.iter().map(|c| c.1));
                kids.sort_unstable();
                let list = self.ordered(extra.into_iter().chain(polys).collect());
                let n = list.len() as u32;
                match kids.len() {
                    0 => self.row(0, Ref::None, Ref::None, list, n),
                    1 => self.row(2, Ref::Sub(kids[0]), Ref::None, list, n),
                    k => {
                        // fork chain (core.md 3.3): behind = child i, front = next fork or last child
                        let first = self.rows.len();
                        let mut list = Some(list);
                        for i in 0..k - 1 {
                            let next = if i == k - 2 { Ref::Sub(kids[k - 1]) } else { Ref::Row(first + i + 1) };
                            let l = list.take().unwrap_or_default();
                            let nl = l.len() as u32;
                            self.row(1, Ref::Sub(kids[i]), next, l, nl);
                        }
                        first
                    }
                }
            }
            Tree::Split { plane, neg, pos, before, after } => {
                let b = self.ordered(extra.into_iter().chain(before.iter().copied()).collect());
                let nb = b.len() as u32;
                let list: Vec<PolyId> = b.into_iter().chain(self.ordered(after.clone())).collect();
                let i = self.row(1, Ref::None, Ref::None, list, nb);
                let (n, p) = (self.tree(neg, Vec::new(), depth + 1), self.tree(pos, Vec::new(), depth + 1));
                // the negative side is drawn first when the eye is in front of the plane
                let (a, b) = if self.t.eye_front_first == EyeFrontFirst::Behind { (n, p) } else { (p, n) };
                // a free plane has no polygon to take the normal from (core.md 3.3)
                let poly_plane = (*plane as usize) < self.planes.len();
                let pl = if poly_plane { self.planes[*plane as usize] } else { self.geo.planes[*plane as usize].map(|x| x as f32) };
                let r = &mut self.rows[i];
                r.a = Ref::Row(a);
                r.b = Ref::Row(b);
                r.plane = [pl[0], pl[1], pl[2], pl[3] * self.t.plane_d_sign as f32];
                r.plane_poly = if poly_plane { *plane as i32 } else { -1 };
                self.e.sub_splits[self.sub] += 1;
                i
            }
        }
    }
}

/// `trees[s]`: the tree of subobject s. `opaque[s]`: polygons drawn before the tree, uncut.
pub fn emit(m: &Mesh, t: &Traversal, geo: &Geo, planes: &[[f32; 4]], trees: &[Tree], opaque: &[Vec<PolyId>]) -> Emitted {
    let s_count = m.subobjects.len();
    let mut em = Emitter {
        geo,
        t,
        planes,
        rows: Vec::new(),
        kids_at: HashMap::new(),
        leaf: 0,
        sub: 0,
        e: Emitted {
            sub_pgon: vec![0; s_count],
            sub_node: vec![0; s_count],
            sub_polys: vec![0; s_count],
            sub_splits: vec![0; s_count],
            sub_depth: vec![0; s_count],
            ..Default::default()
        },
    };
    let mut sub_row = Vec::with_capacity(s_count);
    for s in 0..s_count {
        em.sub = s;
        em.leaf = 0;
        em.kids_at.clear();
        // a child subobject the builder did not order hangs on the leaf whose region contains
        // its anchor (core.md 5.4)
        for (c, child) in m.subobjects.iter().enumerate() {
            if child.parent == s as i32 && em.geo.children.iter().all(|k| k.sub != c as u32) {
                let anchor = child.anchor.map(|x| x as f64);
                em.kids_at.entry(leaf_of(&trees[s], em.geo, &anchor)).or_default().push(c);
            }
        }
        sub_row.push(em.row(4, Ref::Value(s as i32), Ref::None, Vec::new(), 0) as u32);
        em.tree(&trees[s], opaque[s].clone(), 1);
    }

    let Emitter { rows, mut e, .. } = em;
    let out = &mut e.out;
    // polygon chunk: grouped by subobject (blocks are in index order), then first appearance
    let mut out_ids: HashMap<PolyId, std::ops::Range<u32>> = HashMap::new();
    out.poly_loop_start.push(0);
    for r in &rows {
        for &id in &r.list {
            let p = &geo.polys[id as usize];
            let first = out.poly_source.len() as u32;
            for part in halves((0..p.verts.len()).collect()) {
                out.loop_vertex.extend(part.iter().map(|&i| p.verts[i]));
                out.loop_corner.extend(part.iter().map(|&i| p.corners[i]));
                out.poly_loop_start.push(out.loop_vertex.len() as u32);
                out.poly_source.push(p.src);
                out.poly_offset.push(e.pgon_bytes as u32);
                let per_corner = if m.poly_flags[p.src as usize] & FLAG_UNTEXTURED != 0 { 4 } else { 6 };
                let size = 13 + per_corner * part.len() as u64;
                e.pgon_bytes += size;
                e.sub_pgon[r.sub] += size;
                e.sub_polys[r.sub] += 1;
            }
            out_ids.insert(id, first..out.poly_source.len() as u32);
        }
    }
    let resolve = |r: Ref| match r {
        Ref::None => -1,
        Ref::Value(v) => v,
        Ref::Row(i) => i as i32,
        Ref::Sub(s) => sub_row[s] as i32,
    };
    out.node_list_start.push(0);
    for r in &rows {
        let written = |list: &[PolyId]| list.iter().map(|id| out_ids[id].len() as u32).sum::<u32>();
        let entries = written(&r.list) as u64;
        let size = match r.ty {
            4 => 3,
            0 => 19 + 2 * entries,
            1 => 31 + 2 * entries,
            _ => 23 + 2 * entries,
        };
        out.node_type.push(r.ty);
        out.node_offset.push(e.node_bytes as u32);
        e.node_bytes += size;
        e.sub_node[r.sub] += size;
        out.node_a.push(resolve(r.a));
        out.node_b.push(resolve(r.b));
        out.node_plane.push(r.plane);
        out.node_plane_poly.push(r.plane_poly);
        out.node_sphere.push(m.subobjects[r.sub].sphere);
        out.node_list.extend(r.list.iter().flat_map(|id| out_ids[id].clone()));
        out.node_list_start.push(out.node_list.len() as u32);
        out.node_before.push(written(&r.list[..r.before as usize]));
    }
    out.subobj_node = sub_row;
    out.new_vertices = geo.new_vertices.clone();
    out.new_vert_src = geo.new_vert_src.clone();
    out.new_vert_t = geo.new_vert_t.clone();
    out.new_vert_subobject = geo.new_vert_subobject.clone();
    out.corner_src = geo.corner_src.clone();
    out.corner_t = geo.corner_t.clone();
    out.input_planes = planes.to_vec();
    e
}
