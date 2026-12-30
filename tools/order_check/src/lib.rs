//! Independent draw-order checker for Dark Engine `.bin` node trees (docs/design/core.md 6.1).
//!
//! It reads a file-level node table and a traversal model and proves, without viewpoints, that
//! the emitted order is correct for every eye position: the static certificate. It shares no
//! code with the builder (`darkbsp`) and must never depend on it.
//!
//! Every result is relative to the traversal model it was checked against. Zero violations
//! under a guessed model prove nothing about the engine.

/// Marks a containment violation: the polygon is on the wrong side of a split plane.
use std::collections::HashMap;

pub mod look;
mod raster;
mod world;
pub use raster::{RasterVerdict, draw_order, raster, raster_inside};
use world::World;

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
    /// Per subobject: its parent, -1 for a root. A parent comes before its children.
    pub subobj_parent: &'a [i32],
    /// Per subobject: the map into its parent's space at rest, as three rows [b0 b1 b2 t]:
    /// p_parent = B * p + t. Both empty: every subobject is checked on its own and calls into
    /// other subobjects are not followed.
    pub subobj_matrix: &'a [[f32; 12]],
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
    /// The share of a face's warp that widens its plane for other faces, 0 to 1 (core.md 8.1).
    /// 1, the core's default: all of it. 0: none. It must be the value the file was built with.
    pub warp_band: f64,
    /// The grazing limit the file was built with (core.md 8.1), 0 = none: a share of the largest
    /// side of the subobject's bounding box. A polygon may reach across a plane with a piece as
    /// large as a square with that side.
    pub graze: f64,
}

impl Traversal {
    /// Preset H0 with the painter depth model.
    pub fn h0() -> Traversal {
        Traversal { plane_d_sign: 1, eye_front_first_behind: true, list_reverse: false,
                    zbuffer_opaque: false, epsilon: 0.0, warp_band: 1.0, graze: 0.0 }
    }
}

#[derive(Debug, Default)]
pub struct Verdict {
    /// (i, j): i is drawn before j but can hide it. (p, NO_POLY): p is on the wrong side of a
    /// split plane. Violated by more than the band.
    pub hard: Vec<(u32, u32)>,
    pub hard_total: usize,
    /// How many of `hard_total` are between polygons of two subobjects, or between a polygon
    /// and a split plane of another subobject. Judged with every joint at rest.
    pub cross_total: usize,
    /// Pairs of polygons (drawn first, drawn later) for which an eye position exists from which
    /// the first hides the second. Unlike `hard` this holds pairs only: a polygon that lies
    /// across a split plane counts with those polygons beyond the plane that it can really be
    /// drawn wrong against, and not at all if there are none. Each pair once; at most
    /// `MAX_LISTED` are kept, `wrong_total` counts all.
    pub wrong: Vec<(u32, u32)>,
    pub wrong_total: usize,
    /// Every polygon of those pairs, ascending.
    pub wrong_polys: Vec<u32>,
    /// Violations beyond eps that warp explains (core.md 8.1): the warp of the faces involved,
    /// and with `warp_band` 0 only that of the violating polygon itself.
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

/// The part of a convex polygon where side * dist > w.
fn clip(pts: &[[f64; 3]], pl: &[f64; 4], side: f64, w: f64) -> Vec<[f64; 3]> {
    let h: Vec<f64> = pts.iter().map(|x| side * dist(pl, x) - w).collect();
    let mut out = Vec::new();
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        if h[i] > 0.0 {
            out.push(pts[i]);
        }
        if h[i] * h[j] < 0.0 {
            let t = h[i] / (h[i] - h[j]);
            out.push([0, 1, 2].map(|k| pts[i][k] + t * (pts[j][k] - pts[i][k])));
        }
    }
    out
}

/// The area of a polygon.
fn area(q: &[[f64; 3]]) -> f64 {
    let mut n = [0.0f64; 3];
    for i in 1..q.len().saturating_sub(1) {
        let (u, v) = ([0, 1, 2].map(|k| q[i][k] - q[0][k]), [0, 1, 2].map(|k| q[i + 1][k] - q[0][k]));
        for k in 0..3 {
            n[k] += u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3];
        }
    }
    0.5 * n.iter().map(|x| x * x).sum::<f64>().sqrt()
}

struct Check<'a> {
    m: &'a Model<'a>,
    t: &'a Traversal,
    w: World,
    /// The subobject whose tree is being checked.
    cur: usize,
    /// Off-plane distance per polygon: the largest among all polygons storing the same plane.
    dev: Vec<f64>,
    /// The same per (subobject, stored plane): the warp of a split plane.
    plane_dev: HashMap<(usize, [u32; 4]), f64>,
    seen_node: Vec<bool>,
    seen_poly: Vec<u32>,
    /// Per polygon: in a pair of `Verdict::wrong`.
    in_wrong: Vec<bool>,
    eps: f64,
    /// `Traversal::graze` of the subobject being checked, as a length in the root's space.
    g: f64,
    out: Verdict,
}

impl<'a> Check<'a> {
    fn hard(&mut self, i: u32, j: u32) {
        self.out.hard_total += 1;
        let other = if j == NO_POLY { self.cur } else { self.w.poly_sub[j as usize] };
        self.out.cross_total += (self.w.poly_sub[i as usize] != other) as usize;
        if self.out.hard.len() < MAX_LISTED {
            self.out.hard.push((i, j));
        }
    }

    fn wrong(&mut self, i: u32, j: u32) {
        self.out.wrong_total += 1;
        self.in_wrong[i as usize] = true;
        self.in_wrong[j as usize] = true;
        if self.out.wrong.len() < MAX_LISTED {
            self.out.wrong.push((i, j));
        }
    }

    /// How far polygon `p` may reach across the plane `pl` and still count as not across
    /// (core.md 8.1). `plane_dev`: the warp of the face that stores the plane.
    /// - eps, plus any warp of the plane's face below eps: that is rounding, not shape.
    /// - The warp of `p` itself: a warped face is placed as if it were flat on its plane. A
    ///   fragment has the warp of the whole face, as in the builder.
    /// - The share `warp_band` of the plane's warp. With 0 the warp of a face excuses no
    ///   other face.
    fn slack(&self, plane_dev: f64, p: u32) -> f64 {
        self.eps + if plane_dev <= self.eps { plane_dev } else { self.t.warp_band * plane_dev } + self.dev[p as usize]
    }

    /// Whether the grazing limit excuses that polygon `p` reaches further than `slack` over to
    /// side `side` of `pl`: its piece there is no larger than a square with side `g`. Only for
    /// the faces of the subobject whose tree is being checked; the builder judges the faces of a
    /// child exactly (core.md 8.1).
    fn grazes(&self, p: u32, pl: &[f64; 4], side: f64, slack: f64) -> bool {
        self.g > 0.0 && self.w.poly_sub[p as usize] == self.cur && area(&clip(&self.w.pts[p as usize], pl, side, slack)) <= self.g * self.g
    }

    /// `grazes` of polygon `p` against the plane of polygon `of`, a face of the same subobject.
    fn grazes_face(&self, of: u32, p: u32, side: f64) -> bool {
        self.w.poly_sub[of as usize] == self.cur && self.grazes(p, &self.w.plane[of as usize], side, self.slack(self.dev[of as usize], p))
    }

    /// i is drawn before j: wrong if i can hide j. True if that is a hard violation.
    fn pair(&mut self, i: u32, j: u32) -> bool {
        if self.t.zbuffer_opaque && !self.m.poly_translucent[i as usize] {
            return false;
        }
        let (pi, pj) = (self.w.plane[i as usize], self.w.plane[j as usize]);
        let behind = self.w.pts[j as usize].iter().map(|x| -dist(&pi, x)).fold(f64::MIN, f64::max);
        if behind <= self.eps {
            return false;
        }
        let front = self.w.pts[i as usize].iter().map(|x| dist(&pj, x)).fold(f64::MIN, f64::max);
        if behind > self.slack(self.dev[i as usize], j) && front > self.slack(self.dev[j as usize], i) {
            // what only `graze` excuses is not band: that is for warp
            if !self.grazes_face(i, j, -1.0) && !self.grazes_face(j, i, 1.0) {
                self.hard(i, j);
                return true;
            }
        } else if behind.min(front) > self.eps {
            self.out.band += 1;
        }
        false
    }

    fn within(&mut self, list: &[u32]) {
        for a in 0..list.len() {
            for b in a + 1..list.len() {
                if self.pair(list[a], list[b]) {
                    self.wrong(list[a], list[b]);
                }
            }
        }
    }

    fn cross(&mut self, first: &[u32], then: &[u32]) {
        for &i in first {
            for &j in then {
                if self.pair(i, j) {
                    self.wrong(i, j);
                }
            }
        }
    }

    /// Two branches in an order nothing decides: a pair is wrong if either can hide the other.
    fn unordered(&mut self, a: &[u32], b: &[u32]) {
        for &i in a {
            for &j in b {
                let (ij, ji) = (self.pair(i, j), self.pair(j, i));
                if ij || ji {
                    self.wrong(if ij { i } else { j }, if ij { j } else { i });
                }
            }
        }
    }

    /// Whether i can hide j from an eye strictly on side `side` of `pl`, where i is drawn first.
    /// The eye lies on the ray from a point y of j through a point x of i, beyond x. It sees
    /// both fronts if x is in front of j's plane and y behind i's. It gets to that side of `pl`
    /// if x is there, or if y is on the other side and further from it than x.
    fn hides_from(&self, i: u32, j: u32, pl: &[f64; 4], plane_dev: f64, side: f64) -> bool {
        if self.t.zbuffer_opaque && !self.m.poly_translucent[i as usize] {
            return false;
        }
        let x = clip(&self.w.pts[i as usize], &self.w.plane[j as usize], 1.0, self.slack(self.dev[j as usize], i));
        let y = clip(&self.w.pts[j as usize], &self.w.plane[i as usize], -1.0, self.slack(self.dev[i as usize], j));
        if x.is_empty() || y.is_empty() || self.grazes_face(j, i, 1.0) || self.grazes_face(i, j, -1.0) {
            return false;
        }
        let high = x.iter().map(|p| side * dist(pl, p)).fold(f64::MIN, f64::max);
        let low = y.iter().map(|p| side * dist(pl, p)).fold(f64::MAX, f64::min);
        high > self.slack(plane_dev, i) || (low < -self.slack(plane_dev, j) && low < high)
    }

    /// The pairs across a split plane that can be drawn wrong. `back` is drawn first for an eye in
    /// front of `pl`, `front` for an eye behind it. If neither polygon of a pair reaches over
    /// the plane, no eye can see the wrong order.
    fn across(&mut self, back: &[u32], front: &[u32], pl: &[f64; 4], plane_dev: f64) {
        let over = |list: &[u32], side: f64| -> Vec<bool> {
            list.iter()
                .map(|&p| {
                    let slack = self.slack(plane_dev, p);
                    self.w.pts[p as usize].iter().any(|x| side * dist(pl, x) > slack) && !self.grazes(p, pl, side, slack)
                })
                .collect()
        };
        let (back_over, front_over) = (over(back, 1.0), over(front, -1.0));
        for (&b, &b_over) in back.iter().zip(&back_over) {
            for (&f, &f_over) in front.iter().zip(&front_over) {
                if !(b_over || f_over) {
                    continue;
                }
                if self.hides_from(b, f, pl, plane_dev, 1.0) {
                    self.wrong(b, f);
                } else if self.hides_from(f, b, pl, plane_dev, -1.0) {
                    self.wrong(f, b);
                }
            }
        }
    }

    /// Every polygon of `polys` must lie on side `side` (-1 back, +1 front) of `pl`.
    fn contained(&mut self, polys: &[u32], pl: &[f64; 4], plane_dev: f64, side: f64) {
        for &p in polys {
            let out = self.w.pts[p as usize].iter().map(|x| -side * dist(pl, x)).fold(f64::MIN, f64::max);
            let slack = self.slack(plane_dev, p);
            if out > slack {
                if !self.grazes(p, pl, -side, slack) {
                    self.hard(p, NO_POLY);
                }
            } else if out > self.eps {
                self.out.band += 1;
            }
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
        out.extend(self.m.node_list[s..e].iter().filter(|&&q| (q as usize) < self.w.plane.len()));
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
                let called = self.branch(node, self.m.node_a[node]);
                self.within(&before);
                self.within(&after);
                self.cross(&before, &after);
                self.cross(&before, &called);
                self.cross(&called, &after);
                [before, called, after].concat()
            }
            1 if self.m.node_plane[node] == [0.0; 4] => {
                // fork node: its list first, then its two branches in an order that no plane
                // of the model decides, so neither may be able to hide the other
                let l = self.list(node, 0);
                self.within(&l);
                let (a, b) = (self.branch(node, self.m.node_a[node]), self.branch(node, self.m.node_b[node]));
                self.cross(&l, &a);
                self.cross(&l, &b);
                self.unordered(&a, &b);
                [l, a, b].concat()
            }
            1 => {
                let f = self.m.node_plane[node];
                let d_geo = f[3] * self.t.plane_d_sign as f32;
                let pl = self.w.node_plane[node];
                let (before, after) = (self.list(node, 1), self.list(node, 2));
                let (a, b) = (self.m.node_a[node], self.m.node_b[node]);
                // the child drawn first when the eye is in front must hold the far (back) side
                let (first, second) = if self.t.eye_front_first_behind { (a, b) } else { (b, a) };
                let back = self.child(node, first).map(|c| self.check(c)).unwrap_or_default();
                let front = self.child(node, second).map(|c| self.check(c)).unwrap_or_default();
                // the plane is as warped as the polygons that store it
                let all: Vec<u32> = back.iter().chain(&front).chain(&before).chain(&after).copied().collect();
                let plane_dev = self.plane_dev.get(&(self.cur, [f[0], f[1], f[2], d_geo].map(f32::to_bits))).copied().unwrap_or(0.0);
                self.contained(&back, &pl, plane_dev, -1.0);
                self.contained(&front, &pl, plane_dev, 1.0);
                self.across(&back, &front, &pl, plane_dev);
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

    /// What a call node or a fork node leads to, checked: the polygons under it. Nothing if
    /// the model does not say where the subobjects are.
    fn branch(&mut self, node: usize, c: i32) -> Vec<u32> {
        if !self.w.follow {
            return Vec::new();
        }
        match self.child(node, c) {
            Some(c) if self.m.node_type[c] == 4 => self.subobject(c),
            Some(c) => self.check(c),
            None => Vec::new(),
        }
    }

    /// Checks the tree behind the subobj node at `row` and returns its polygons, those of the
    /// subobjects it calls included.
    fn subobject(&mut self, row: usize) -> Vec<u32> {
        let (root, n_nodes) = (row + 1, self.m.node_type.len());
        if root >= n_nodes || self.m.node_type[root] == 4 {
            self.out.structure.push(format!("no tree behind the subobj node at row {row}"));
            return Vec::new();
        }
        let mut polys = Vec::new();
        self.collect(root, 0, &mut polys);
        let outer = (self.eps, self.cur, self.g);
        self.eps = auto_eps(self, &polys, self.t.epsilon);
        self.cur = self.m.node_a[row] as usize;
        // the builder measures in the subobject's own space, the checker in the root's
        let stretch = self.w.stretch.get(self.cur).copied().unwrap_or(1.0);
        self.g = if self.t.graze > 0.0 { self.t.graze * largest_side(self.m, &polys) * stretch } else { 0.0 };
        let all = self.check(root);
        (self.eps, self.cur, self.g) = outer;
        all
    }

    fn run(mut self) -> Verdict {
        let n_nodes = self.m.node_type.len();
        self.out.structure.append(&mut self.w.errors);
        for (s, &row) in self.m.subobj_node.iter().enumerate() {
            let row = row as usize;
            if row >= n_nodes || self.m.node_type[row] != 4 {
                self.out.structure.push(format!("subobject {s}: no subobj node at row {row}"));
                continue;
            }
            // a child was checked with the subobject that calls it
            if row + 1 < n_nodes && self.seen_node[row + 1] {
                continue;
            }
            self.subobject(row);
        }
        let missing = self.seen_poly.iter().filter(|&&c| c == 0).count();
        let twice = self.seen_poly.iter().filter(|&&c| c > 1).count();
        if missing > 0 {
            self.out.structure.push(format!("{missing} polygon(s) are in no node list"));
        }
        if twice > 0 {
            self.out.structure.push(format!("{twice} polygon(s) are in more than one node list"));
        }
        self.out.wrong_polys = (0..self.in_wrong.len() as u32).filter(|&p| self.in_wrong[p as usize]).collect();
        self.out
    }
}

/// The largest side of the bounding box of the polygons, in their subobject's own space.
fn largest_side(m: &Model, polys: &[u32]) -> f64 {
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for &p in polys {
        for &v in &m.loop_vertex[m.poly_loop_start[p as usize] as usize..m.poly_loop_start[p as usize + 1] as usize] {
            for k in 0..3 {
                lo[k] = lo[k].min(m.vertices[v as usize][k] as f64);
                hi[k] = hi[k].max(m.vertices[v as usize][k] as f64);
            }
        }
    }
    (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max)
}

/// max(1e-5 * half bounding-box diagonal, 4 f32 ulps at the largest coordinate); a set
/// `epsilon` replaces the first term, as in the builder (darkbsp's validate.rs)
fn auto_eps(c: &Check, polys: &[u32], epsilon: f64) -> f64 {
    let (mut lo, mut hi, mut big) = ([f64::MAX; 3], [f64::MIN; 3], 0.0f64);
    for &p in polys {
        for x in &c.w.pts[p as usize] {
            for k in 0..3 {
                lo[k] = lo[k].min(x[k]);
                hi[k] = hi[k].max(x[k]);
                big = big.max(x[k].abs());
            }
        }
    }
    if polys.is_empty() {
        return epsilon;
    }
    let r = 0.5 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt();
    (if epsilon > 0.0 { epsilon } else { 1e-5 * r }).max(4.8e-7 * big)
}

/// The static certificate. A verdict with `ok()` proves the draw order correct for every
/// viewpoint, under `t` and the occlusion model of core.md 5.1, up to the warp of the faces:
/// what only their warp explains is counted in `band` and is no violation (core.md 8.1).
pub fn certify(m: &Model, t: &Traversal) -> Verdict {
    run(m, t, true)
}

/// The certificate with no allowance for warp: every face is taken as flat on its stored plane.
/// What `certify` counts in `band` is a violation here, so `wrong` holds the pairs that the
/// band lets through. For a warped face the stored plane is itself only near the surface: a
/// clean verdict proves nothing about the faces that are warped.
pub fn certify_flat(m: &Model, t: &Traversal) -> Verdict {
    run(m, t, false)
}

fn run(m: &Model, t: &Traversal, warp: bool) -> Verdict {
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
            if !warp {
                return 0.0;
            }
            m.loop_vertex[a..b].iter().map(|&v| dist(&plane[p], &pos[v as usize]).abs()).fold(0.0, f64::max)
        })
        .collect();
    let w = World::new(m, t.plane_d_sign);
    // planes are subobject-local: equal bits in two subobjects are two planes
    let key = |p: usize| (w.poly_sub[p], m.poly_plane[p].map(f32::to_bits));
    let mut plane_dev: HashMap<(usize, [u32; 4]), f64> = HashMap::new();
    for p in 0..q {
        let e = plane_dev.entry(key(p)).or_insert(0.0);
        *e = e.max(own[p]);
    }
    let dev = (0..q).map(|p| plane_dev[&key(p)]).collect();
    let check = Check { m, t, w, cur: usize::MAX, dev, plane_dev, seen_node: vec![false; n], seen_poly: vec![0; q], in_wrong: vec![false; q], eps: 0.0, g: 0.0, out };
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
