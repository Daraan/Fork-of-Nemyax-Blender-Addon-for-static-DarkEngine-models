//! Geometry kernel: planes, thick-plane classification, cutting, the shared vertex pool and
//! the per-corner derivation table (core.md 3.3, 3.4, 8, 8.1).
//!
//! All arithmetic is f64 on the f32 input values. One classification rule serves the conflict
//! graph, the partitioning and the cutting; that consistency is what termination rests on.

use std::collections::HashMap;

pub type V3 = [f64; 3];
pub type PolyId = u32;

pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn len(a: &V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Signed distance of `p` from the plane n.p + d = 0 (positive = in front).
pub fn dist(pl: &[f64; 4], p: &V3) -> f64 {
    pl[0] * p[0] + pl[1] * p[1] + pl[2] * p[2] + pl[3]
}

/// A polygon or a fragment of one. `src` is the input polygon it comes from: plane, flags and
/// material are looked up there.
#[derive(Clone, Debug)]
pub struct Poly {
    pub verts: Vec<u32>,
    pub corners: Vec<u32>,
    pub src: u32,
}

/// A child subobject as its parent's tree sees it (core.md 5.4): one item that cannot be cut
/// and has no plane. Its polygon entry holds indices into `Geo::cloud`.
#[derive(Clone, Debug)]
pub struct Child {
    pub sub: u32,
    /// Directions worth trying for a plane next to it: the normals of its faces.
    pub dirs: Vec<V3>,
}

/// Has a vertex in front of the plane.
pub const FRONT: u8 = 1;
/// Has a vertex behind the plane.
pub const BACK: u8 = 2;

/// How a cut would split a polygon: corner counts of the two fragments and edges crossed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutPlan {
    pub front: usize,
    pub back: usize,
    pub crossings: usize,
}

// subobject first: positions are subobject-local, so equal bits in two subobjects are
// different vertices (each subobject's vertex range is its own in the file)
type PoolKey = (u32, [u32; 3], [u32; 3], [u64; 4]);

/// All geometry of one build: input polygons, fragments, new vertices, derived corners.
#[derive(Clone)]
pub struct Geo {
    /// `params.warp_band`, 0 to 1: the share of a face's warp that widens its plane for other
    /// faces (core.md 8.1). 1, the default: all of it. 0: none.
    pub plane_warp: f64,
    /// `params.graze` as a length in the subobject being ordered, 0: off. A face that crosses a
    /// plane with a piece no larger than a square with this side counts as wholly on the other side.
    pub graze: f64,
    /// `params.hidden`: the solids of the subobject being ordered; pieces inside them are left out.
    pub hidden: Option<std::sync::Arc<crate::hidden::Hidden>>,
    /// Positions of all vertices, input then new, as the f32 values that get written.
    pub pos: Vec<V3>,
    /// Plane and off-plane distance (warp) per input polygon.
    pub planes: Vec<[f64; 4]>,
    pub dev: Vec<f64>,
    /// Arena: the first P entries are the input polygons, fragments follow.
    pub polys: Vec<Poly>,
    /// The polygons and fragments left out because they lie inside a solid (hidden.rs), by id.
    pub dropped: Vec<PolyId>,
    /// Corner points of the child volumes, apart from `pos` so that vertex ids stay the file's.
    pub cloud: Vec<V3>,
    /// A child volume is the arena entry and the plane slot `first_child + k`, right after
    /// the input polygons; its plane is zero.
    pub first_child: u32,
    pub children: Vec<Child>,
    pub n_in_verts: usize,
    pub n_in_loops: usize,
    pub new_vertices: Vec<[f32; 3]>,
    pub new_vert_src: Vec<[u32; 2]>,
    pub new_vert_t: Vec<f32>,
    pub new_vert_subobject: Vec<u32>,
    pub corner_src: Vec<[u32; 2]>,
    pub corner_t: Vec<f32>,
    pool: HashMap<PoolKey, u32>,
    pub cuts: usize,
    /// Straddlers that could not be cut cleanly (more than two crossings). Should stay 0.
    pub uncuttable: usize,
}

fn bits(p: &V3) -> [u32; 3] {
    // + 0.0 turns -0.0 into 0.0, so equal positions give equal keys
    [0, 1, 2].map(|k| (p[k] as f32 + 0.0).to_bits())
}

impl Geo {
    pub fn new(pos: Vec<V3>, planes: Vec<[f64; 4]>, dev: Vec<f64>, polys: Vec<Poly>) -> Geo {
        let n_in_loops = polys.iter().map(|p| p.verts.len()).sum();
        Geo {
            plane_warp: crate::DEFAULT_WARP_BAND,
            graze: 0.0,
            hidden: None,
            n_in_verts: pos.len(),
            n_in_loops,
            pos,
            planes,
            dev,
            cloud: Vec::new(),
            first_child: polys.len() as u32,
            children: Vec::new(),
            polys,
            dropped: Vec::new(),
            new_vertices: Vec::new(),
            new_vert_src: Vec::new(),
            new_vert_t: Vec::new(),
            new_vert_subobject: Vec::new(),
            corner_src: Vec::new(),
            corner_t: Vec::new(),
            pool: HashMap::new(),
            cuts: 0,
            uncuttable: 0,
        }
    }

    /// Adds child subobject `sub` as a volume with the given corner points and returns its id.
    /// Only before the first cut and the first free plane.
    pub fn add_child(&mut self, sub: u32, points: &[V3], dirs: Vec<V3>) -> PolyId {
        let id = self.polys.len() as u32;
        assert!(id == self.first_child + self.children.len() as u32 && id as usize == self.planes.len(), "children come right after the input polygons");
        let start = self.cloud.len() as u32;
        self.cloud.extend_from_slice(points);
        self.polys.push(Poly { verts: (start..start + points.len() as u32).collect(), corners: Vec::new(), src: id });
        self.planes.push([0.0; 4]);
        self.dev.push(0.0);
        self.children.push(Child { sub, dirs });
        id
    }

    /// The child volume behind a polygon entry, if it is one.
    pub fn child(&self, poly: &Poly) -> Option<&Child> {
        self.children.get(poly.src.wrapping_sub(self.first_child) as usize)
    }

    /// Whether polygon `id` lies inside a solid and can be left out (hidden.rs).
    pub fn hides(&self, id: PolyId) -> bool {
        let poly = &self.polys[id as usize];
        self.hidden.as_ref().is_some_and(|h| {
            let p = self.planes[poly.src as usize];
            h.hides(poly, &[p[0], p[1], p[2]], self.dev[poly.src as usize], &self.pos)
        })
    }

    /// The positions that `poly.verts` index.
    pub fn points(&self, poly: &Poly) -> &[V3] {
        if self.child(poly).is_some() { &self.cloud } else { &self.pos }
    }

    /// Half-width of the thick plane of a face for `poly` (core.md 8.1). `plane_dev`: the warp
    /// of the face whose plane it is, 0 for a free plane.
    ///
    /// - eps, plus the plane's warp if that is below eps: rounding, not shape, and it counts as
    ///   it always did.
    /// - The polygon's own warp. A warped face is placed as if it were flat on its plane, so a
    ///   corner within its warp of a plane counts as on that plane. This keeps the face on its
    ///   own plane, and lets a saddle next to a plane almost parallel to it cross that plane at
    ///   most twice, as its flat projection does.
    /// - The share `plane_warp` of the plane's warp (`params.warp_band`). With 0 the warp of
    ///   a face does not widen its plane for any other face, not even for a neighbour that
    ///   shares a corner lying off the plane.
    pub fn width(&self, plane_dev: f64, poly: &Poly, eps: f64) -> f64 {
        eps + self.plane_slack(plane_dev, eps) + self.dev[poly.src as usize]
    }

    /// What the warp of a plane's own face adds to the plane's half-width for others:
    /// all of it below eps (rounding), else the share `plane_warp` (`params.warp_band`).
    pub fn plane_slack(&self, plane_dev: f64, eps: f64) -> f64 {
        if plane_dev <= eps { plane_dev } else { self.plane_warp * plane_dev }
    }

    /// `width` for the plane of input polygon `plane_src` (or a free plane's id).
    fn width_of(&self, plane_src: u32, poly: &Poly, eps: f64) -> f64 {
        self.width(self.dev[plane_src as usize], poly, eps)
    }

    /// Per vertex: +1 in front of the plane, -1 behind, 0 on it.
    pub fn signs(&self, plane_src: u32, poly: &Poly, eps: f64) -> Vec<i8> {
        self.signs_at(&self.planes[plane_src as usize], self.width_of(plane_src, poly, eps), poly)
    }

    /// The side a grazing face loses (core.md 8.1): a face that crosses the plane, with corners
    /// beyond `w` on both sides, does not count as being on the side with the smaller piece if
    /// that has at most the area `graze`². FRONT, BACK or 0. Never a child's volume.
    fn grazed(&self, pl: &[f64; 4], w: f64, poly: &Poly) -> u8 {
        if self.graze <= 0.0 || self.child(poly).is_some() {
            return 0;
        }
        let at = |i: usize| &self.pos[poly.verts[i] as usize];
        let (n, first) = (poly.verts.len(), *at(0));
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        for i in 0..n {
            let d = dist(pl, at(i));
            (lo, hi) = (lo.min(d), hi.max(d));
        }
        if hi <= w || -lo <= w {
            return 0;
        }
        // twice the area vectors of the whole face and of its piece in front, edge by edge
        let add = |n: &mut V3, u: &V3, v: &V3, f: f64| {
            for k in 0..3 {
                n[k] += f * (u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3]);
            }
        };
        let (mut whole, mut front) = ([0.0f64; 3], [0.0f64; 3]);
        let mut line: Option<V3> = None; // where the outline first meets the plane
        let (mut u, mut du) = (sub(at(n - 1), &first), dist(pl, at(n - 1)));
        for i in 0..n {
            let (v, dv) = (sub(at(i), &first), dist(pl, at(i)));
            add(&mut whole, &u, &v, 1.0);
            if (du > 0.0) != (dv > 0.0) {
                let x = [0, 1, 2].map(|k| u[k] + du / (du - dv) * (v[k] - u[k]));
                // the piece's outline goes to x, or starts there, and closes along the cut line
                let out = du > 0.0;
                if out { add(&mut front, &u, &x, 1.0) } else { add(&mut front, &x, &v, 1.0) }
                match &line {
                    Some(l) => add(&mut front, l, &x, if out { -1.0 } else { 1.0 }),
                    None => line = Some(x),
                }
            } else if du > 0.0 {
                add(&mut front, &u, &v, 1.0);
            }
            (u, du) = (v, dv);
        }
        let (front, back) = (0.5 * len(&front), 0.5 * len(&sub(&whole, &front)));
        if front.min(back) > self.graze * self.graze { 0 } else if front < back { FRONT } else { BACK }
    }

    /// `signs` against any plane, with half-width `w`.
    pub fn signs_at(&self, pl: &[f64; 4], w: f64, poly: &Poly) -> Vec<i8> {
        let mut signs = vec![0; poly.verts.len()];
        self.fill_signs(pl, w, poly, &mut signs);
        signs
    }

    /// `signs_at` into `out`, which has one entry per corner.
    fn fill_signs(&self, pl: &[f64; 4], w: f64, poly: &Poly, out: &mut [i8]) {
        let (pos, lost) = (self.points(poly), self.grazed(pl, w, poly));
        for (s, &v) in out.iter_mut().zip(&poly.verts) {
            let d = dist(pl, &pos[v as usize]);
            *s = if d > w && lost != FRONT { 1 } else if d < -w && lost != BACK { -1 } else { 0 };
        }
    }

    /// FRONT | BACK bits of the polygon against the plane; 0 = on the plane.
    pub fn classify(&self, plane_src: u32, poly: &Poly, eps: f64) -> u8 {
        self.classify_at(&self.planes[plane_src as usize], self.width_of(plane_src, poly, eps), poly)
    }

    /// `classify` against any plane, with half-width `w`: which signs `signs_at` would give.
    pub fn classify_at(&self, pl: &[f64; 4], w: f64, poly: &Poly) -> u8 {
        let (pos, mut c) = (self.points(poly), 0);
        for &v in &poly.verts {
            let d = dist(pl, &pos[v as usize]);
            if d > w {
                c |= FRONT;
            } else if d < -w {
                c |= BACK;
            }
        }
        if c == FRONT | BACK { c & !self.grazed(pl, w, poly) } else { c }
    }

    /// Which fragments each vertex joins (FRONT | BACK bits), for a polygon with vertices on
    /// both sides. On-plane vertices between the two arcs join both; one inside an arc joins
    /// that arc only. None if the outline crosses the plane more than twice.
    fn membership(signs: &[i8]) -> Option<Vec<u8>> {
        let n = signs.len();
        let nonzero: Vec<i8> = signs.iter().copied().filter(|&s| s != 0).collect();
        let changes = (0..nonzero.len()).filter(|&i| nonzero[i] != nonzero[(i + 1) % nonzero.len()]).count();
        if changes != 2 {
            return None;
        }
        let side = |s: i8| if s > 0 { FRONT } else { BACK };
        Some(
            (0..n)
                .map(|i| {
                    if signs[i] != 0 {
                        return side(signs[i]);
                    }
                    let prev = (1..n).map(|k| signs[(i + n - k) % n]).find(|&s| s != 0).unwrap();
                    let next = (1..n).map(|k| signs[(i + k) % n]).find(|&s| s != 0).unwrap();
                    side(prev) | side(next)
                })
                .collect(),
        )
    }

    /// Corner counts a cut would produce. None: not a straddler, or not cuttable. For a warped
    /// face it can count a few corners too many (`cut` shares only one band vertex per side).
    ///
    /// The counts of `membership` without its allocations (planes are rated by the million):
    /// one walk around the outline from a corner off the plane, where a run of corners on the
    /// plane joins the arc on each side of it. The test `cut_plan_counts_as_membership_does`
    /// checks it against `membership`. The simpler version, which counted `membership`'s
    /// result: the test's `reference`, and commit ce2ad72.
    pub fn cut_plan(signs: &[i8]) -> Option<CutPlan> {
        let n = signs.len();
        let start = signs.iter().position(|&s| s != 0)?;
        let side = |s: i8| (s < 0) as usize; // 0: front, 1: back
        let (mut count, mut changes, mut run, mut cur) = ([0usize; 2], 0, 0, signs[start]);
        count[side(cur)] += 1;
        for k in 1..=n {
            let s = signs[(start + k) % n];
            if s == 0 {
                run += 1;
                continue;
            }
            if s == cur {
                count[side(s)] += run;
            } else {
                changes += 1;
                (count[0], count[1]) = (count[0] + run, count[1] + run);
            }
            (run, cur) = (0, s);
            if k < n {
                count[side(s)] += 1;
            }
        }
        // 0 changes: all on one side; more than 2: the outline crosses the plane too often
        if changes != 2 {
            return None;
        }
        let crossings = (0..n).filter(|&i| signs[i] * signs[(i + 1) % n] < 0).count();
        Some(CutPlan { front: count[0] + crossings, back: count[1] + crossings, crossings })
    }

    /// `cut_plan(&signs(..))` without allocating for faces of up to 64 corners.
    pub fn plan(&self, plane_src: u32, poly: &Poly, eps: f64) -> Option<CutPlan> {
        let mut buf = [0i8; 64];
        let Some(signs) = buf.get_mut(..poly.verts.len()) else { return Geo::cut_plan(&self.signs(plane_src, poly, eps)) };
        self.fill_signs(&self.planes[plane_src as usize], self.width_of(plane_src, poly, eps), poly, signs);
        Geo::cut_plan(signs)
    }

    /// The vertex where edge (va, vb) meets the plane, and the derived corner for it.
    /// The edge is taken in lexicographic position order, so two polygons that share it get
    /// the same bits even with different vertex ids (core.md 3.4).
    fn cut_edge(&mut self, plane_src: u32, mut e: [(u32, u32); 2], subobject: u32) -> (u32, u32) {
        if self.pos[e[0].0 as usize].partial_cmp(&self.pos[e[1].0 as usize]) == Some(std::cmp::Ordering::Greater) {
            e.swap(0, 1);
        }
        let [(va, ca), (vb, cb)] = e;
        let pl = self.planes[plane_src as usize];
        let (a, b) = (self.pos[va as usize], self.pos[vb as usize]);
        let (da, db) = (dist(&pl, &a), dist(&pl, &b));
        let t = da / (da - db);
        let key = (subobject, bits(&a), bits(&b), pl.map(f64::to_bits));
        let vid = match self.pool.get(&key) {
            Some(&v) => v,
            None => {
                let p = [0, 1, 2].map(|k| (a[k] + t * (b[k] - a[k])) as f32 + 0.0);
                let v = (self.n_in_verts + self.new_vertices.len()) as u32;
                self.new_vertices.push(p);
                self.new_vert_src.push([va, vb]);
                self.new_vert_t.push(t as f32);
                self.new_vert_subobject.push(subobject);
                self.pos.push(p.map(|x| x as f64));
                self.pool.insert(key, v);
                v
            }
        };
        let corner = (self.n_in_loops + self.corner_src.len()) as u32;
        self.corner_src.push([ca, cb]);
        self.corner_t.push(t as f32);
        (vid, corner)
    }

    /// Cuts polygon `id` by the plane of input polygon `plane_src`. Returns the ids of the
    /// (front, back) fragments, or None if the polygon does not straddle or cannot be cut.
    pub fn cut(&mut self, plane_src: u32, id: PolyId, eps: f64, subobject: u32) -> Option<(PolyId, PolyId)> {
        let poly = self.polys[id as usize].clone();
        let signs = self.signs(plane_src, &poly, eps);
        if !signs.contains(&1) || !signs.contains(&-1) {
            return None;
        }
        let Some(mut member) = Geo::membership(&signs) else {
            self.uncuttable += 1;
            return None;
        };
        let n = signs.len();
        // The two pieces share one chord: one vertex or cut point between the arcs on each
        // side. Of several vertices in the band there, only the one nearest the plane joins
        // both pieces; the others go with the arc next to them. For a flat face they would lie
        // on one line. For a warped face (core.md 8.1) they do not, and pieces that both took
        // all of them overlapped.
        let pl = self.planes[plane_src as usize];
        let off: Vec<f64> = poly.verts.iter().map(|&v| dist(&pl, &self.pos[v as usize]).abs()).collect();
        for i in 0..n {
            let at = |k: usize| (i + k) % n;
            if member[i] != FRONT | BACK || member[at(n - 1)] == FRONT | BACK {
                continue;
            }
            let len = (1..n).find(|&k| member[at(k)] != FRONT | BACK).unwrap();
            if len < 2 {
                continue;
            }
            let nearest = (0..len).min_by(|&a, &b| off[at(a)].total_cmp(&off[at(b)])).unwrap();
            let (before, after) = (member[at(n - 1)], member[at(len)]);
            for k in (0..len).filter(|&k| k != nearest) {
                member[at(k)] = if k < nearest { before } else { after };
            }
        }
        let mut parts = [Poly { verts: vec![], corners: vec![], src: poly.src }, Poly { verts: vec![], corners: vec![], src: poly.src }];
        for i in 0..n {
            for (part, bit) in parts.iter_mut().zip([FRONT, BACK]) {
                if member[i] & bit != 0 {
                    part.verts.push(poly.verts[i]);
                    part.corners.push(poly.corners[i]);
                }
            }
            let j = (i + 1) % n;
            if signs[i] * signs[j] < 0 {
                let (v, c) = self.cut_edge(plane_src, [(poly.verts[i], poly.corners[i]), (poly.verts[j], poly.corners[j])], subobject);
                for part in &mut parts {
                    part.verts.push(v);
                    part.corners.push(c);
                }
            }
        }
        self.cuts += 1;
        let [front, back] = parts;
        let f = self.polys.len() as u32;
        self.polys.push(front);
        self.polys.push(back);
        Some((f, f + 1))
    }

    /// Whether two faces that straddle each other's plane really meet: both cross the line the
    /// two planes share, and the stretches they cover on it overlap by more than `eps`. If
    /// not, only the infinite planes cross and a plane between the two faces would cut neither.
    pub fn touches(&self, a: &Poly, b: &Poly, eps: f64) -> bool {
        let (pa, pb) = (&self.planes[a.src as usize], &self.planes[b.src as usize]);
        let dir = [pa[1] * pb[2] - pa[2] * pb[1], pa[2] * pb[0] - pa[0] * pb[2], pa[0] * pb[1] - pa[1] * pb[0]];
        if len(&dir) < 1e-12 {
            return false;
        }
        // the stretch of the shared line that a polygon's outline covers where it crosses `pl`
        let span = |poly: &Poly, pl: &[f64; 4]| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..poly.verts.len() {
                let (p, q) = (self.pos[poly.verts[i] as usize], self.pos[poly.verts[(i + 1) % poly.verts.len()] as usize]);
                let (dp, dq) = (dist(pl, &p), dist(pl, &q));
                if dp == 0.0 || dp * dq < 0.0 {
                    let t = if dp == 0.0 { 0.0 } else { dp / (dp - dq) };
                    let x = dot(&dir, &[0, 1, 2].map(|k| p[k] + t * (q[k] - p[k])));
                    (lo, hi) = (lo.min(x), hi.max(x));
                }
            }
            (lo, hi)
        };
        let ((a0, a1), (b0, b1)) = (span(a, pb), span(b, pa));
        a1.min(b1) - a0.max(b0) > eps * len(&dir)
    }

    /// The share of the polygon's area on the side of the plane that holds less of it, 0 to 0.5.
    pub fn minor_share(&self, plane_src: u32, poly: &Poly) -> f64 {
        let pts: Vec<V3> = poly.verts.iter().map(|&v| self.pos[v as usize]).collect();
        let d: Vec<f64> = pts.iter().map(|p| dist(&self.planes[plane_src as usize], p)).collect();
        let mut front = Vec::new();
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            if d[i] >= 0.0 {
                front.push(pts[i]);
            }
            if d[i] * d[j] < 0.0 {
                let t = d[i] / (d[i] - d[j]);
                front.push([0, 1, 2].map(|k| pts[i][k] + t * (pts[j][k] - pts[i][k])));
            }
        }
        let area = |q: &[V3]| -> f64 {
            (1..q.len().saturating_sub(1))
                .map(|i| {
                    let (u, v) = (sub(&q[i], &q[0]), sub(&q[i + 1], &q[0]));
                    0.5 * len(&[u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])
                })
                .sum()
        };
        let (whole, part) = (area(&pts), area(&front));
        (part.min(whole - part) / whole).max(0.0)
    }

    /// Adds a split plane that is no polygon's plane (a free plane) and returns its id. Ids
    /// below the number of input polygons are polygon planes.
    pub fn add_plane(&mut self, pl: [f64; 4]) -> u32 {
        self.planes.push(pl);
        self.dev.push(0.0);
        (self.planes.len() - 1) as u32
    }

    /// A point to roll back to: everything cut or added after it can be undone.
    pub fn mark(&self) -> [usize; 6] {
        [self.polys.len(), self.new_vertices.len(), self.corner_src.len(), self.cuts, self.uncuttable, self.planes.len()]
    }

    /// Undoes every cut made since `mark`.
    pub fn rollback(&mut self, mark: [usize; 6]) {
        let [polys, verts, corners, cuts, uncuttable, planes] = mark;
        self.planes.truncate(planes);
        self.dev.truncate(planes);
        self.polys.truncate(polys);
        self.dropped.retain(|&p| (p as usize) < polys);
        self.new_vertices.truncate(verts);
        self.new_vert_src.truncate(verts);
        self.new_vert_t.truncate(verts);
        self.new_vert_subobject.truncate(verts);
        self.pos.truncate(self.n_in_verts + verts);
        self.corner_src.truncate(corners);
        self.corner_t.truncate(corners);
        let limit = (self.n_in_verts + verts) as u32;
        self.pool.retain(|_, v| *v < limit);
        (self.cuts, self.uncuttable) = (cuts, uncuttable);
    }

    /// Sign of the polygon's centroid against the plane; the fallback side for a straddler
    /// that cannot be cut.
    pub fn centroid_side(&self, plane_src: u32, poly: &Poly) -> f64 {
        let pl = &self.planes[plane_src as usize];
        poly.verts.iter().map(|&v| dist(pl, &self.pos[v as usize])).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Polygon 0 is the plane z = 0 (a big quad); polygon 1 is the given outline.
    fn geo(outline: &[[f64; 3]]) -> Geo {
        let mut pos = vec![[-9.0, -9.0, 0.0], [9.0, -9.0, 0.0], [9.0, 9.0, 0.0], [-9.0, 9.0, 0.0]];
        pos.extend_from_slice(outline);
        let n = outline.len() as u32;
        let polys = vec![
            Poly { verts: vec![0, 1, 2, 3], corners: vec![0, 1, 2, 3], src: 0 },
            Poly { verts: (4..4 + n).collect(), corners: (4..4 + n).collect(), src: 1 },
        ];
        Geo::new(pos, vec![[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]], vec![0.0, 0.0], polys)
    }

    const QUAD: [[f64; 3]; 4] = [[0.0, 0.0, -1.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]];

    #[test]
    fn quad_through_the_middle_gives_two_quads_and_two_new_vertices() {
        let mut g = geo(&QUAD);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        assert_eq!((g.polys[f as usize].verts.len(), g.polys[b as usize].verts.len()), (4, 4));
        assert_eq!(g.new_vertices, vec![[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        assert_eq!(g.cuts, 1);
        // each new vertex has one derived corner, shared by both fragments
        assert_eq!(g.corner_src.len(), 2);
        assert_eq!(g.polys[f as usize].corners.iter().filter(|&&c| c >= 8).count(), 2);
        assert_eq!(Geo::cut_plan(&[-1, -1, 1, 1]), Some(CutPlan { front: 4, back: 4, crossings: 2 }));
    }

    #[test]
    fn a_rolled_back_cut_leaves_no_trace_and_can_be_made_again() {
        let mut g = geo(&QUAD);
        let mark = g.mark();
        let first = g.cut(0, 1, 1e-6, 0).unwrap();
        let verts = g.new_vertices.clone();
        g.rollback(mark);
        assert_eq!((g.polys.len(), g.pos.len(), g.new_vertices.len(), g.corner_src.len(), g.cuts), (2, 8, 0, 0, 0));
        assert_eq!((g.cut(0, 1, 1e-6, 0).unwrap(), &g.new_vertices), (first, &verts));
    }

    #[test]
    fn two_faces_touch_only_if_they_meet_on_the_line_their_planes_share() {
        // polygon 0 is z = 0 with |x|, |y| <= 9; QUAD stands in y = 0 and crosses it
        let g = geo(&QUAD);
        assert!(g.touches(&g.polys[0], &g.polys[1], 1e-6));
        assert!(g.touches(&g.polys[1], &g.polys[0], 1e-6));
        // the same quad far outside polygon 0: each still straddles the other's plane
        let far: Vec<V3> = QUAD.iter().map(|p| [p[0] + 20.0, p[1], p[2]]).collect();
        let g = geo(&far);
        assert_eq!((g.classify(0, &g.polys[1], 1e-6), g.touches(&g.polys[0], &g.polys[1], 1e-6)), (FRONT | BACK, false));
    }

    #[test]
    fn the_minor_share_is_the_smaller_piece_of_a_cut_whichever_side_it_is_on() {
        for (lo, hi, want) in [(-1.0, 1.0, 0.5), (-1.0, 3.0, 0.25), (-3.0, 1.0, 0.25), (0.0, 1.0, 0.0), (1.0, 2.0, 0.0)] {
            let g = geo(&[[0.0, 0.0, lo], [2.0, 0.0, lo], [2.0, 0.0, hi], [0.0, 0.0, hi]]);
            assert!((g.minor_share(0, &g.polys[1]) - want).abs() < 1e-12, "{lo}..{hi}");
        }
    }

    #[test]
    fn fragments_keep_the_winding_and_the_source() {
        let mut g = geo(&QUAD);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        for id in [f, b] {
            let p = &g.polys[id as usize];
            assert_eq!(p.src, 1);
            let pts: Vec<V3> = p.verts.iter().map(|&v| g.pos[v as usize]).collect();
            // the source's winding gives a Newell normal along -y; the fragments must keep it
            let ny: f64 = (0..4).map(|i| (pts[i][2] - pts[(i + 1) % 4][2]) * (pts[i][0] + pts[(i + 1) % 4][0])).sum();
            assert!(ny < 0.0, "{pts:?}");
        }
        assert!(g.polys[f as usize].verts.iter().all(|&v| g.pos[v as usize][2] >= 0.0));
        assert!(g.polys[b as usize].verts.iter().all(|&v| g.pos[v as usize][2] <= 0.0));
    }

    #[test]
    fn a_vertex_on_the_plane_joins_both_fragments_without_a_new_vertex_there() {
        // triangle with one corner on the plane: one new vertex, two triangles
        let mut g = geo(&[[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0]]);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        assert_eq!((g.polys[f as usize].verts.len(), g.polys[b as usize].verts.len()), (3, 3));
        assert_eq!(g.new_vertices.len(), 1);
        assert_eq!(Geo::cut_plan(&[0, -1, 1]), Some(CutPlan { front: 3, back: 3, crossings: 1 }));
    }

    #[test]
    fn cutting_a_corner_off_adds_one_corner_to_the_rest() {
        let mut g = geo(&[[0.0, 0.0, -3.0], [2.0, 0.0, -3.0], [2.0, 0.0, -1.0], [1.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        assert_eq!((g.polys[f as usize].verts.len(), g.polys[b as usize].verts.len()), (3, 6));
    }

    #[test]
    fn touching_or_one_sided_polygons_are_not_cut() {
        let mut g = geo(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        assert_eq!(g.classify(0, &g.polys[1].clone(), 1e-6), FRONT);
        assert!(g.cut(0, 1, 1e-6, 0).is_none());
        assert_eq!((g.cuts, g.uncuttable), (0, 0));
    }

    #[test]
    fn two_polygons_sharing_an_edge_get_the_same_cut_vertex() {
        // the same outline twice with its own vertex ids and the opposite winding
        let mut g = geo(&QUAD);
        let base = g.pos.len() as u32;
        g.pos.extend(QUAD.iter().rev());
        g.n_in_verts = g.pos.len();
        g.polys.push(Poly { verts: (base..base + 4).collect(), corners: (8..12).collect(), src: 1 });
        g.n_in_loops = 12;
        g.cut(0, 1, 1e-6, 0).unwrap();
        g.cut(0, 2, 1e-6, 0).unwrap();
        assert_eq!(g.new_vertices.len(), 2, "the pool must merge by position");
        assert_eq!(g.corner_src.len(), 4, "corners stay per polygon");
        // both polygons derive the shared vertex with the same t
        assert_eq!((g.corner_t[0], g.corner_t[1]), (g.corner_t[2], g.corner_t[3]));
    }

    #[test]
    fn equal_positions_in_two_subobjects_get_their_own_cut_vertices() {
        // a cloned child: the same local outline in subobject 1 must not reuse subobject 0's vertex
        let mut g = geo(&QUAD);
        let base = g.pos.len() as u32;
        g.pos.extend(QUAD.iter());
        g.n_in_verts = g.pos.len();
        g.polys.push(Poly { verts: (base..base + 4).collect(), corners: (8..12).collect(), src: 1 });
        g.n_in_loops = 12;
        g.cut(0, 1, 1e-6, 0).unwrap();
        g.cut(0, 2, 1e-6, 1).unwrap();
        assert_eq!(g.new_vertices.len(), 4);
        assert_eq!(g.new_vert_subobject, vec![0, 0, 1, 1]);
    }

    #[test]
    fn warp_widens_the_band_so_a_polygon_is_on_its_own_plane() {
        let mut g = geo(&[[0.0, 0.0, 0.004], [2.0, 0.0, -0.004], [2.0, 1.0, 0.004], [0.0, 1.0, -0.004]]);
        g.planes[1] = [0.0, 0.0, 1.0, 0.0];
        g.dev[1] = 0.004;
        assert_eq!(g.classify(1, &g.polys[1].clone(), 1e-6), 0);
        // and against the flat polygon 0's plane z = 0 it is on-plane too, not a straddler:
        // all of it is within its own warp of that plane
        assert_eq!(g.classify(0, &g.polys[1].clone(), 1e-6), 0);
    }

    #[test]
    fn the_warp_of_a_face_does_not_widen_its_plane_for_another_face() {
        // polygon 1 is warped by 0.004 around z = 0 (a saddle); polygon 0 is flat, 0.002 below
        let mut g = geo(&[[0.0, 0.0, 0.004], [2.0, 0.0, -0.004], [2.0, 1.0, 0.004], [0.0, 1.0, -0.004]]);
        (g.planes[1], g.dev[1]) = ([0.0, 0.0, 1.0, 0.0], 0.004);
        for v in 0..4 {
            g.pos[v][2] = -0.002;
        }
        g.planes[0] = [0.0, 0.0, 1.0, 0.002];
        // warp_band 1, the default: anything within a face's warp lies on its plane
        assert_eq!(g.classify(1, &g.polys[0].clone(), 1e-6), 0);
        g.plane_warp = 0.0;
        assert_eq!(g.classify(1, &g.polys[0].clone(), 1e-6), BACK);
        // The saddle is 0.006 over the flat one's plane at two corners and 0.002 under it at the
        // other two: four crossings, no clean cut at eps. Its own warp is its slack, and the
        // two low corners count as on the plane.
        assert_eq!(Geo::cut_plan(&g.signs_at(&g.planes[0], 1e-6, &g.polys[1])), None);
        assert_eq!(g.classify(0, &g.polys[1].clone(), 1e-6), FRONT);
        assert!(g.cut(0, 1, 1e-6, 0).is_none());
        assert_eq!(g.uncuttable, 0);
    }

    #[test]
    fn a_warped_face_is_cut_where_it_crosses_a_plane_by_more_than_its_warp() {
        // polygon 1 stands in y = 0, warped by 0.004 in y, and crosses polygon 0 (z = 0) twice
        let mut g = geo(&[[0.0, 0.004, -1.0], [2.0, -0.004, -1.0], [2.0, 0.004, 1.0], [0.0, -0.004, 1.0]]);
        g.dev[1] = 0.004;
        assert_eq!(g.classify(1, &g.polys[1].clone(), 1e-6), 0);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        // the cut is made in the plane itself: each fragment is on one side
        assert_eq!((g.classify(0, &g.polys[f as usize].clone(), 1e-6), g.classify(0, &g.polys[b as usize].clone(), 1e-6)), (FRONT, BACK));
        // a corner 0.003 under the plane is within the face's warp of 0.004 and counts as on
        // it; a corner 0.005 under it does not
        g.pos[4][2] = -0.003;
        g.pos[5][2] = 0.5;
        assert_eq!(g.classify(0, &g.polys[1].clone(), 1e-6), FRONT);
        g.pos[4][2] = -0.005;
        assert_eq!(g.classify(0, &g.polys[1].clone(), 1e-6), FRONT | BACK);
    }

    #[test]
    fn the_pieces_of_a_cut_warped_face_do_not_overlap() {
        // Polygon 1 stands in y = 0 and crosses z = 0. Two of its corners, C and D, are 0.003
        // under and over that plane: inside the band of its warp (0.004), not on the plane.
        // Both pieces got both of them and overlapped by the triangle C, D, cut point.
        let mut g = geo(&[[0.0, 0.0, -1.0], [2.0, 0.0, -1.0], [2.2, 0.0, -0.003], [2.2, 0.0, 0.003], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        g.dev[1] = 0.004;
        let area = |g: &Geo, id: PolyId| {
            let v: Vec<V3> = g.polys[id as usize].verts.iter().map(|&v| g.pos[v as usize]).collect();
            (0..v.len()).map(|i| (v[i][2] * v[(i + 1) % v.len()][0] - v[i][0] * v[(i + 1) % v.len()][2]) / 2.0).sum::<f64>()
        };
        let whole = area(&g, 1);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        assert!((area(&g, f) + area(&g, b) - whole).abs() < 1e-9, "{} + {} != {whole}", area(&g, f), area(&g, b));
        // exactly one of the two joins both pieces
        let shared = g.polys[f as usize].verts.iter().filter(|v| g.polys[b as usize].verts.contains(v)).count();
        assert_eq!(shared, 2, "one band corner and the cut point");
        // The second way to the same overlap (face 11 of the warped rock): an edge E-A of the
        // face lies in the plane, and on the other side one corner C is in the band. The
        // pieces are C, D, E and E, A, B, C; before, both held E, A and C.
        let mut g = geo(&[[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [2.0, 0.0, 0.002], [1.0, 0.0, 1.0], [0.5, 0.0, 0.0]]);
        g.dev[1] = 0.004;
        let whole = area(&g, 1);
        let (f, b) = g.cut(0, 1, 1e-6, 0).unwrap();
        assert!((area(&g, f) + area(&g, b) - whole).abs() < 1e-9, "{} + {} != {whole}", area(&g, f), area(&g, b));
        assert_eq!((g.polys[f as usize].verts.len(), g.polys[b as usize].verts.len()), (3, 4));
    }

    #[test]
    fn a_grazing_face_loses_its_smaller_piece_and_nothing_else_does() {
        // polygon 1 stands in y = 0, 2 wide, and reaches 0.01 under polygon 0 (z = 0), 1 over it:
        // the piece under it is as large as a square with side 0.1414
        let mut g = geo(&[[0.0, 0.0, -0.01], [2.0, 0.0, -0.01], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
        let face = g.polys[1].clone();
        assert_eq!(g.classify(0, &face, 1e-6), FRONT | BACK);
        g.graze = 0.14;
        assert_eq!(g.classify(0, &face, 1e-6), FRONT | BACK);
        g.graze = 0.142;
        assert_eq!((g.classify(0, &face, 1e-6), g.signs(0, &face, 1e-6)), (FRONT, vec![0, 0, 1, 1]));
        assert!(g.cut(0, 1, 1e-6, 0).is_none());
        // the same face upside down loses its front side
        for v in 4..8 {
            g.pos[v][2] = -g.pos[v][2];
        }
        assert_eq!(g.classify(0, &face, 1e-6), BACK);
        // a face that does not cross keeps its side, however close it is
        for (v, z) in (4..8).zip([0.001, 0.001, 0.002, 0.002]) {
            g.pos[v][2] = z;
        }
        assert_eq!(g.classify(0, &face, 1e-6), FRONT);
        // a child's volume is never grazed
        let child = g.add_child(1, &[[0.0, 0.0, -0.01], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]], Vec::new());
        assert_eq!(g.classify(0, &g.polys[child as usize].clone(), 1e-6), FRONT | BACK);
    }

    #[test]
    fn cut_plan_counts_as_membership_does() {
        // the counts as they were taken from `membership`, before `cut_plan` had its own walk
        let reference = |signs: &[i8]| -> Option<CutPlan> {
            if !signs.contains(&1) || !signs.contains(&-1) {
                return None;
            }
            let m = Geo::membership(signs)?;
            let n = signs.len();
            let crossings = (0..n).filter(|&i| signs[i] * signs[(i + 1) % n] < 0).count();
            let count = |bit: u8| m.iter().filter(|&&b| b & bit != 0).count() + crossings;
            Some(CutPlan { front: count(FRONT), back: count(BACK), crossings })
        };
        // every outline of 1 to 8 corners, each corner in front, behind or on the plane
        for n in 1..=8u32 {
            for code in 0..3u32.pow(n) {
                let signs: Vec<i8> = (0..n).map(|k| (code / 3u32.pow(k) % 3) as i8 - 1).collect();
                assert_eq!(Geo::cut_plan(&signs), reference(&signs), "{signs:?}");
            }
        }
    }

    #[test]
    fn an_outline_that_crosses_four_times_is_refused_not_mangled() {
        assert_eq!(Geo::cut_plan(&[1, -1, 1, -1]), None);
        let mut g = geo(&[[0.0, 0.0, 1.0], [1.0, 0.0, -1.0], [2.0, 0.0, 1.0], [3.0, 0.0, -1.0]]);
        assert!(g.cut(0, 1, 1e-6, 0).is_none());
        assert_eq!(g.uncuttable, 1);
    }
}
