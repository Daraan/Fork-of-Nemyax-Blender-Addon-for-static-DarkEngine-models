//! Independent draw-order checker for Dark Engine `.bin` node trees (docs/design/core.md 6.1).
//!
//! It reads a file-level node table and a traversal model and proves, without viewpoints, that
//! the emitted order is correct for every eye position: the static certificate. It shares no
//! code with the builder (`darkbsp`) and must never depend on it.
//!
//! A draw order is right if it is right for every pair of polygons. Two polygons in the two
//! children of a split are drawn in an order that depends on the side the eye is on, so the
//! pair is wrong only if the one drawn first can hide the other from an eye on that side. If
//! each lies on its own child's side that cannot happen. A polygon that reaches over the plane
//! is counted (`Verdict::overhang`) and tested pair by pair.
//!
//! Every result is relative to the traversal model it was checked against. Zero violations
//! under a guessed model prove nothing about the engine.

use std::collections::HashMap;

mod raster;
pub use raster::{RasterVerdict, raster};

/// Was the partner of a polygon on the wrong side of a split plane; no longer produced.
pub const NO_POLY: u32 = u32::MAX;
/// At most this many violating pairs are kept in `Verdict::hard`; `hard_total` counts all.
pub const MAX_LISTED: usize = 1000;

/// The node table as it stands in the file, plus the geometry it refers to.
pub struct Model<'a> {
    pub vertices: &'a [[f32; 3]],
    pub poly_loop_start: &'a [u32],
    pub loop_vertex: &'a [u32],
    /// The plane stored with each polygon: (n, d) with n.p + d = 0.
    pub poly_plane: &'a [[f32; 4]],
    pub poly_translucent: &'a [bool],
    /// 0 raw, 1 split, 2 call, 4 subobj
    pub node_type: &'a [u8],
    /// split: node index in the `node_behind` field; call: callee; subobj: subobject index
    pub node_a: &'a [i32],
    /// split: node index in the `node_front` field
    pub node_b: &'a [i32],
    /// split: normal and d exactly as written to the file. All zero = fork node.
    pub node_plane: &'a [[f32; 4]],
    pub node_list_start: &'a [u32],
    pub node_list: &'a [u32],
    /// split/call: how many list entries are `pgons_before`
    pub node_before: &'a [u32],
    pub subobj_node: &'a [u32],
}

/// The engine traversal model the check is relative to (core.md section 2).
#[derive(Clone, Debug)]
pub struct Traversal {
    /// written d = sign * d of the plane n.p + d = 0
    pub plane_d_sign: i32,
    /// eye on the +n side: the child in the `node_behind` field is drawn first
    pub eye_front_first_behind: bool,
    /// a polygon list is drawn back to front
    pub list_reverse: bool,
    /// opaque polygons are depth-tested: a pair is order-sensitive only if the nearer
    /// polygon is translucent
    pub zbuffer_opaque: bool,
    /// thick-plane half-width; 0 = automatic per subobject
    pub epsilon: f64,
}

impl Traversal {
    /// Preset H0 with the painter depth model.
    pub fn h0() -> Traversal {
        Traversal { plane_d_sign: 1, eye_front_first_behind: true, list_reverse: false,
                    zbuffer_opaque: false, epsilon: 0.0 }
    }
}

#[derive(Debug, Default)]
pub struct Verdict {
    /// (i, j): i is drawn before j but can hide it, by more than the band.
    pub hard: Vec<(u32, u32)>,
    pub hard_total: usize,
    /// Polygons that reach over a split plane to the other child's side by more than the
    /// band. Not wrong by itself (`hard` says whether a pair is), but a tree whose every
    /// polygon lies in its node's cell has none.
    pub overhang: usize,
    /// Violations beyond eps that the warp of the faces involved explains (core.md 8.1).
    pub band: usize,
    /// Broken structure: bad indices, a node reached twice, polygons in no list or in two.
    pub structure: Vec<String>,
}

impl Verdict {
    pub fn ok(&self) -> bool {
        self.hard_total == 0 && self.structure.is_empty()
    }
}

fn dist(pl: &[f64; 4], p: &[f64; 3]) -> f64 {
    pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3]
}

struct Check<'a> {
    m: &'a Model<'a>,
    t: &'a Traversal,
    pos: Vec<[f64; 3]>,
    plane: Vec<[f64; 4]>,
    /// Off-plane distance per polygon: the largest among all polygons storing the same plane.
    dev: Vec<f64>,
    plane_dev: HashMap<[u32; 4], f64>,
    seen_node: Vec<bool>,
    seen_poly: Vec<u32>,
    /// Scratch flags per polygon: reaches over the split plane being checked.
    over: Vec<bool>,
    eps: f64,
    out: Verdict,
}

impl<'a> Check<'a> {
    fn verts(&self, p: u32) -> &'a [u32] {
        let (a, b) = (self.m.poly_loop_start[p as usize], self.m.poly_loop_start[p as usize + 1]);
        &self.m.loop_vertex[a as usize..b as usize]
    }

    fn hard(&mut self, i: u32, j: u32) {
        self.out.hard_total += 1;
        if self.out.hard.len() < MAX_LISTED {
            self.out.hard.push((i, j));
        }
    }

    /// i is drawn before j: wrong if i can hide j.
    fn pair(&mut self, i: u32, j: u32) {
        if self.t.zbuffer_opaque && !self.m.poly_translucent[i as usize] {
            return;
        }
        let (pi, pj) = (self.plane[i as usize], self.plane[j as usize]);
        let behind = self.verts(j).iter().map(|&v| -dist(&pi, &self.pos[v as usize])).fold(f64::MIN, f64::max);
        if behind <= self.eps {
            return;
        }
        let front = self.verts(i).iter().map(|&v| dist(&pj, &self.pos[v as usize])).fold(f64::MIN, f64::max);
        let depth = behind.min(front);
        if depth > self.eps + self.dev[i as usize] + self.dev[j as usize] {
            self.hard(i, j);
        } else if depth > self.eps {
            self.out.band += 1;
        }
    }

    fn within(&mut self, list: &[u32]) {
        for a in 0..list.len() {
            for b in a + 1..list.len() {
                self.pair(list[a], list[b]);
            }
        }
    }

    fn cross(&mut self, first: &[u32], then: &[u32]) {
        for &i in first {
            for &j in then {
                self.pair(i, j);
            }
        }
    }

    /// Flags the polygons of `polys` that do not lie on side `side` (-1 back, +1 front) of `pl`.
    fn overhanging(&mut self, polys: &[u32], pl: &[f64; 4], plane_dev: f64, side: f64) {
        for &p in polys {
            let out = self.verts(p).iter().map(|&v| -side * dist(pl, &self.pos[v as usize])).fold(f64::MIN, f64::max);
            if out > self.eps + plane_dev + self.dev[p as usize] {
                self.over[p as usize] = true;
                self.out.overhang += 1;
            } else if out > self.eps {
                self.out.band += 1;
            }
        }
    }

    /// Range of `side * distance to pl` over the part of polygon `p` that lies beyond `margin`
    /// on one side of plane `clip` (`sign` +1: in front). None if it has no such part.
    fn range(&self, p: u32, clip: &[f64; 4], margin: f64, sign: f64, pl: &[f64; 4], side: f64) -> Option<(f64, f64)> {
        let pts: Vec<[f64; 3]> = self.verts(p).iter().map(|&v| self.pos[v as usize]).collect();
        let k: Vec<f64> = pts.iter().map(|q| sign * dist(clip, q) - margin).collect();
        let (mut lo, mut hi) = (f64::MAX, f64::MIN);
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            if k[i] > 0.0 {
                let s = side * dist(pl, &pts[i]);
                (lo, hi) = (lo.min(s), hi.max(s));
            }
            if (k[i] > 0.0) != (k[j] > 0.0) {
                let t = k[i] / (k[i] - k[j]);
                let s = side * dist(pl, &[0, 1, 2].map(|c| pts[i][c] + t * (pts[j][c] - pts[i][c])));
                (lo, hi) = (lo.min(s), hi.max(s));
            }
        }
        (lo <= hi).then_some((lo, hi))
    }

    /// i is drawn before j whenever the eye is on side `side` of `pl`: wrong if i can hide j
    /// from such an eye. The eye sees both from the front, so it lies on a ray from a point b
    /// of j behind i's plane through a point a of i in front of j's plane, beyond a. It is on
    /// the side for a short ray if a is, and for a long one if a lies further that way than b.
    fn pair_from(&mut self, i: u32, j: u32, pl: &[f64; 4], plane_dev: f64, side: f64) {
        if self.t.zbuffer_opaque && !self.m.poly_translucent[i as usize] {
            return;
        }
        let (pi, pj) = (self.plane[i as usize], self.plane[j as usize]);
        let can = |margin: f64, tol: f64| -> bool {
            match (self.range(i, &pj, margin, 1.0, pl, side), self.range(j, &pi, margin, -1.0, pl, side)) {
                (Some(a), Some(b)) => a.1 > tol || a.1 - b.0 > tol,
                _ => false,
            }
        };
        if can(self.eps + self.dev[i as usize] + self.dev[j as usize], self.eps + plane_dev) {
            self.hard(i, j);
        } else if can(self.eps, self.eps) {
            self.out.band += 1;
        }
    }

    /// The polygon list of `node`, entries `from..to`, in draw order.
    fn list(&mut self, node: usize, part: u8) -> Vec<u32> {
        let (s, e) = (self.m.node_list_start[node] as usize, self.m.node_list_start[node + 1] as usize);
        let nb = (self.m.node_before[node] as usize).min(e - s);
        let range = match part {
            0 => s..e,
            1 => s..s + nb,
            _ => s + nb..e,
        };
        let mut l = Vec::new();
        for &q in &self.m.node_list[range] {
            if (q as usize) < self.seen_poly.len() {
                self.seen_poly[q as usize] += 1;
                l.push(q);
            } else {
                self.out.structure.push(format!("node {node}: polygon id {q} out of range"));
            }
        }
        if self.t.list_reverse {
            l.reverse();
        }
        l
    }

    fn child(&mut self, node: usize, c: i32) -> Option<usize> {
        if c < 0 || c as usize >= self.m.node_type.len() {
            self.out.structure.push(format!("node {node}: child index {c} out of range"));
            return None;
        }
        Some(c as usize)
    }

    /// Structure pass: the polygons under `node`, without following calls into other subobjects.
    fn collect(&self, node: usize, depth: usize, out: &mut Vec<u32>) {
        if node >= self.m.node_type.len() || depth > self.m.node_type.len() {
            return;
        }
        let (s, e) = (self.m.node_list_start[node] as usize, self.m.node_list_start[node + 1] as usize);
        out.extend(self.m.node_list[s..e].iter().filter(|&&q| (q as usize) < self.plane.len()));
        if self.m.node_type[node] == 1 && self.m.node_plane[node] != [0.0; 4] {
            for c in [self.m.node_a[node], self.m.node_b[node]] {
                if c >= 0 {
                    self.collect(c as usize, depth + 1, out);
                }
            }
        }
    }

    /// Checks the subtree and returns its polygons.
    fn check(&mut self, node: usize) -> Vec<u32> {
        if self.seen_node[node] {
            self.out.structure.push(format!("node {node} is reached twice"));
            return Vec::new();
        }
        self.seen_node[node] = true;
        match self.m.node_type[node] {
            0 => {
                let l = self.list(node, 0);
                self.within(&l);
                l
            }
            2 => {
                let (before, after) = (self.list(node, 1), self.list(node, 2));
                self.within(&before);
                self.within(&after);
                self.cross(&before, &after);
                [before, after].concat()
            }
            1 if self.m.node_plane[node] == [0.0; 4] => {
                // fork node: its children are other subobjects and carry no order
                let l = self.list(node, 0);
                self.within(&l);
                l
            }
            1 => {
                let f = self.m.node_plane[node];
                let d_geo = f[3] * self.t.plane_d_sign as f32;
                let pl = [f[0] as f64, f[1] as f64, f[2] as f64, d_geo as f64];
                let (before, after) = (self.list(node, 1), self.list(node, 2));
                let (a, b) = (self.m.node_a[node], self.m.node_b[node]);
                // the child drawn first when the eye is in front must hold the far (back) side
                let (first, second) = if self.t.eye_front_first_behind { (a, b) } else { (b, a) };
                let back = self.child(node, first).map(|c| self.check(c)).unwrap_or_default();
                let front = self.child(node, second).map(|c| self.check(c)).unwrap_or_default();
                // the plane is as warped as the polygons that store it
                let all: Vec<u32> = back.iter().chain(&front).chain(&before).chain(&after).copied().collect();
                let plane_dev = self.plane_dev.get(&[f[0], f[1], f[2], d_geo].map(f32::to_bits)).copied().unwrap_or(0.0);
                // the eye in front draws `back` first, the eye behind draws `front` first; only
                // a polygon that reaches over the plane can be drawn wrongly against the other child
                self.overhanging(&back, &pl, plane_dev, -1.0);
                self.overhanging(&front, &pl, plane_dev, 1.0);
                if back.iter().chain(&front).any(|&p| self.over[p as usize]) {
                    for &x in &back {
                        for &y in &front {
                            if self.over[x as usize] || self.over[y as usize] {
                                self.pair_from(x, y, &pl, plane_dev, 1.0);
                                self.pair_from(y, x, &pl, plane_dev, -1.0);
                            }
                        }
                    }
                    for &p in back.iter().chain(&front) {
                        self.over[p as usize] = false;
                    }
                }
                self.within(&before);
                self.within(&after);
                self.cross(&before, &back);
                self.cross(&before, &front);
                self.cross(&before, &after);
                self.cross(&back, &after);
                self.cross(&front, &after);
                all
            }
            t => {
                self.out.structure.push(format!("node {node}: type {t} inside a tree"));
                Vec::new()
            }
        }
    }

    fn run(mut self) -> Verdict {
        let n_nodes = self.m.node_type.len();
        for (s, &row) in self.m.subobj_node.iter().enumerate() {
            let (row, root) = (row as usize, row as usize + 1);
            if row >= n_nodes || self.m.node_type[row] != 4 || root >= n_nodes || self.m.node_type[root] == 4 {
                self.out.structure.push(format!("subobject {s}: no subobj node followed by a tree at row {row}"));
                continue;
            }
            let mut polys = Vec::new();
            self.collect(root, 0, &mut polys);
            self.eps = if self.t.epsilon > 0.0 { self.t.epsilon } else { auto_eps(&self, &polys) };
            self.check(root);
        }
        let missing = self.seen_poly.iter().filter(|&&c| c == 0).count();
        let twice = self.seen_poly.iter().filter(|&&c| c > 1).count();
        if missing > 0 {
            self.out.structure.push(format!("{missing} polygon(s) are in no node list"));
        }
        if twice > 0 {
            self.out.structure.push(format!("{twice} polygon(s) are in more than one node list"));
        }
        self.out
    }
}

/// max(1e-5 * half bounding-box diagonal, 4 f32 ulps at the largest coordinate)
fn auto_eps(c: &Check, polys: &[u32]) -> f64 {
    let (mut lo, mut hi, mut big) = ([f64::MAX; 3], [f64::MIN; 3], 0.0f64);
    for &p in polys {
        for &v in c.verts(p) {
            for k in 0..3 {
                let x = c.pos[v as usize][k];
                lo[k] = lo[k].min(x);
                hi[k] = hi[k].max(x);
                big = big.max(x.abs());
            }
        }
    }
    if polys.is_empty() {
        return 0.0;
    }
    let r = 0.5 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt();
    (1e-5 * r).max(4.8e-7 * big)
}

/// The static certificate. A verdict with `ok()` proves the draw order correct for every
/// viewpoint, under `t` and the occlusion model of core.md 5.1.
pub fn certify(m: &Model, t: &Traversal) -> Verdict {
    let mut out = Verdict::default();
    let q = m.poly_plane.len();
    let n = m.node_type.len();
    let sizes_ok = m.poly_loop_start.len() == q + 1
        && m.poly_translucent.len() == q
        && m.node_a.len() == n && m.node_b.len() == n && m.node_plane.len() == n
        && m.node_before.len() == n && m.node_list_start.len() == n + 1
        && m.poly_loop_start.windows(2).all(|w| w[0] <= w[1])
        && m.poly_loop_start.last().is_none_or(|&l| l as usize == m.loop_vertex.len())
        && m.loop_vertex.iter().all(|&v| (v as usize) < m.vertices.len())
        && m.node_list_start.windows(2).all(|w| w[0] <= w[1])
        && m.node_list_start.last().is_none_or(|&l| l as usize == m.node_list.len());
    if !sizes_ok {
        out.structure.push("array lengths or index ranges are inconsistent".into());
        return out;
    }
    let pos: Vec<[f64; 3]> = m.vertices.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect();
    let plane: Vec<[f64; 4]> = m.poly_plane.iter().map(|p| p.map(|x| x as f64)).collect();
    // A polygon is as warped as all polygons that store its plane: fragments of one face
    // share the face's plane, and the builder gives each of them the whole face's band.
    let own: Vec<f64> = (0..q)
        .map(|p| {
            let (a, b) = (m.poly_loop_start[p] as usize, m.poly_loop_start[p + 1] as usize);
            m.loop_vertex[a..b].iter().map(|&v| dist(&plane[p], &pos[v as usize]).abs()).fold(0.0, f64::max)
        })
        .collect();
    let mut plane_dev: HashMap<[u32; 4], f64> = HashMap::new();
    for p in 0..q {
        let e = plane_dev.entry(m.poly_plane[p].map(f32::to_bits)).or_insert(0.0);
        *e = e.max(own[p]);
    }
    let dev = (0..q).map(|p| plane_dev[&m.poly_plane[p].map(f32::to_bits)]).collect();
    let check = Check { m, t, pos, plane, dev, plane_dev, seen_node: vec![false; n], seen_poly: vec![0; q], over: vec![false; q], eps: 0.0, out };
    // deep trees recurse deeply: run on a thread with a large stack
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn_scoped(s, move || check.run())
            .expect("spawn checker thread")
            .join()
            .expect("checker thread panicked")
    })
}
