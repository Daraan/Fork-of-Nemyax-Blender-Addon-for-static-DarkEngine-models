//! Measure-only counters for the experiments of core.md 7.3, switched on by `params.census`:
//! each says how much one idea could save on the tree that was built anyway and changes no
//! tree. Also the geometry those counters share with the opt-in experiments built on them
//! (`params.keep_whole`, `params.sweep_planes`).

use crate::geom::{Geo, Poly, V3, dist, dot};

/// What a wider family of split planes would have offered at the nodes that cut something.
#[derive(Clone, Debug, Default)]
pub struct Sweep {
    /// Nodes where the family holds a plane that cuts fewer faces than the chosen one.
    pub cheaper_nodes: usize,
    /// Of those, nodes where it holds a plane that cuts nothing.
    pub zero_nodes: usize,
    /// Cuts saved at those nodes, counted at the node only (nothing is known about its children).
    pub cuts_saved: usize,
    /// The same, but counting only cuts of faces that do not touch the face that gave the
    /// chosen plane. A face that touches it has to be cut on that line sooner or later.
    pub saved_untouching: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Census {
    pub on: bool,
    /// Split nodes of the final tree, those whose plane cut something, and the cuts.
    pub split_nodes: usize,
    pub cutting_nodes: usize,
    pub cuts: usize,
    /// Idea 1, pairwise-correct tree: cuts where the face could have stayed whole in one child.
    /// `strict` tests it against every other straddler too, as if they were all on the other
    /// side; `loose` only against the faces that lie wholly on the other side.
    pub whole_strict: usize,
    pub whole_loose: usize,
    /// What `params.keep_whole` would really keep at the chosen plane (a child that gets no
    /// whole face keeps nothing), and the cuts saved at the node if the plane were chosen
    /// for the fewest cuts after keeping (nodes of up to 200 faces).
    pub whole_kept: usize,
    pub whole_best: usize,
    /// Idea 2, one subtree per cycle group: nodes whose set holds more than one cyclic group,
    /// and cuts of faces outside the group of the face that gave the plane.
    pub multi_group_nodes: usize,
    pub cuts_other_group: usize,
    /// Idea 3: planes parallel to a face of the node, and planes along 13 fixed directions.
    pub offset: Sweep,
    pub fixed: Sweep,
    /// Idea 4: minimum vertex cover of the touching pairs, as (lower, upper) bound.
    pub cover: (usize, usize),
    /// Idea 5: one row per plane that lookahead rated: faces to partition, is greedy's pick,
    /// cut bytes, cuts, conflict edges broken, imbalance, rollout cost, was chosen.
    pub picks: Vec<[u64; 8]>,
    /// Seconds in: conflict graph, rest of the node analysis, plane choice, partition.
    pub seconds: [f64; 4],
}

impl Census {
    pub fn add(&mut self, o: &Census) {
        self.split_nodes += o.split_nodes;
        self.cutting_nodes += o.cutting_nodes;
        self.cuts += o.cuts;
        self.whole_strict += o.whole_strict;
        self.whole_loose += o.whole_loose;
        self.whole_kept += o.whole_kept;
        self.whole_best += o.whole_best;
        self.multi_group_nodes += o.multi_group_nodes;
        self.cuts_other_group += o.cuts_other_group;
        for (a, b) in [(&mut self.offset, &o.offset), (&mut self.fixed, &o.fixed)] {
            a.cheaper_nodes += b.cheaper_nodes;
            a.zero_nodes += b.zero_nodes;
            a.cuts_saved += b.cuts_saved;
            a.saved_untouching += b.saved_untouching;
        }
        self.cover = (self.cover.0 + o.cover.0, self.cover.1 + o.cover.1);
        self.picks.extend_from_slice(&o.picks);
        for k in 0..4 {
            self.seconds[k] += o.seconds[k];
        }
    }
}

/// A convex face as the pair test needs it: corners, plane and warp.
#[derive(Clone, Debug)]
pub struct Face {
    pub pts: Vec<V3>,
    pub plane: [f64; 4],
    pub dev: f64,
}

impl Face {
    pub fn of(geo: &Geo, p: &Poly) -> Face {
        Face { pts: p.verts.iter().map(|&v| geo.pos[v as usize]).collect(), plane: geo.planes[p.src as usize], dev: geo.dev[p.src as usize] }
    }

    /// The part on one side of plane `h` (`side` +1: where h is positive), as a cut would
    /// leave it. None if nothing is there.
    pub fn half(&self, h: &[f64; 4], side: f64) -> Option<Face> {
        let k: Vec<f64> = self.pts.iter().map(|q| side * dist(h, q)).collect();
        let mut pts = Vec::new();
        for i in 0..self.pts.len() {
            let j = (i + 1) % self.pts.len();
            if k[i] >= 0.0 {
                pts.push(self.pts[i]);
            }
            if (k[i] > 0.0 && k[j] < 0.0) || (k[i] < 0.0 && k[j] > 0.0) {
                let t = k[i] / (k[i] - k[j]);
                pts.push([0, 1, 2].map(|c| self.pts[i][c] + t * (self.pts[j][c] - self.pts[i][c])));
            }
        }
        (pts.len() >= 3).then(|| Face { pts, plane: self.plane, dev: self.dev })
    }

    /// Range of `h` over the part beyond band `w` on one side of `clip` (`sign` +1: in front).
    /// None if no corner is beyond the band.
    fn extent(&self, clip: &[f64; 4], w: f64, sign: f64, h: &[f64; 4]) -> Option<(f64, f64)> {
        let pts = &self.pts;
        let k: Vec<f64> = pts.iter().map(|q| sign * dist(clip, q) - w).collect();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut add = |q: &V3| {
            let s = dist(h, q);
            (lo, hi) = (lo.min(s), hi.max(s));
        };
        for i in 0..pts.len() {
            let j = (i + 1) % pts.len();
            if k[i] > 0.0 {
                add(&pts[i]);
            }
            if (k[i] > 0.0) != (k[j] > 0.0) {
                let t = k[i] / (k[i] - k[j]);
                add(&[0, 1, 2].map(|c| pts[i][c] + t * (pts[j][c] - pts[i][c])));
            }
        }
        (lo <= hi).then_some((lo, hi))
    }
}

/// Whether `x` can hide `y` from an eye on one side of plane `h` (`side` +1: where h is
/// positive). With backface culling the eye sees both from the front, so it sits on a ray
/// from a point b of y behind x's plane through a point a of x in front of y's plane, beyond
/// a. Such an eye is on the side for a short ray if a is, and for a long one if a lies further
/// that way than b. Exact for two convex faces, up to the bands.
pub fn hides_from(x: &Face, y: &Face, h: &[f64; 4], side: i8, eps: f64) -> bool {
    let w = eps + x.dev + y.dev;
    let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) = (x.extent(&y.plane, w, 1.0, h), y.extent(&x.plane, w, -1.0, h)) else {
        return false;
    };
    if side > 0 { a_hi > eps || a_hi - b_lo > eps } else { a_lo < -eps || a_lo - b_hi < -eps }
}

/// Whether the split by `h` draws `x` of the negative child and `y` of the positive child in
/// a right order for every eye. The eye on the positive side draws the negative child first,
/// and the other way round; the pair is wrong if the face drawn first hides the other from
/// such an eye. Always true if each lies on its own side.
pub fn pair_ok(x: &Face, y: &Face, h: &[f64; 4], eps: f64) -> bool {
    !hides_from(x, y, h, 1, eps) && !hides_from(y, x, h, -1, eps)
}

/// Whether straddler `q` could go uncut to one child of a split by `h`: to the negative child
/// if no face of `pos` is drawn wrongly against it, or to the positive child likewise with `neg`.
pub fn stays_whole(q: &Face, neg: &[&Face], pos: &[&Face], h: &[f64; 4], eps: f64) -> bool {
    pos.iter().all(|y| pair_ok(q, y, h, eps)) || neg.iter().all(|x| pair_ok(x, q, h, eps))
}

/// Fewest faces a plane with a given normal cuts, over all its offsets. `spans`: per face its
/// range along the normal, already shrunk by its band, and whether it is on a cycle. Only
/// offsets with a whole cyclic face on each side count, so both children get smaller.
pub fn sweep(spans: &[(f64, f64, bool)]) -> Option<usize> {
    let below = spans.iter().filter(|s| s.2).map(|s| s.1).fold(f64::INFINITY, f64::min);
    let above = spans.iter().filter(|s| s.2).map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
    let (mut los, mut his): (Vec<f64>, Vec<f64>) = spans.iter().filter(|s| s.0 < s.1).map(|s| (s.0, s.1)).unzip();
    los.sort_by(f64::total_cmp);
    his.sort_by(f64::total_cmp);
    // the count changes only at span ends, and a face is not cut by a plane at its own end
    spans
        .iter()
        .flat_map(|s| [s.0, s.1])
        .filter(|&t| t >= below && t <= above)
        .map(|t| los.partition_point(|&lo| lo < t) - his.partition_point(|&hi| hi <= t))
        .min()
}

/// The offset along a normal at which a plane cuts no face and splits the faces most evenly,
/// with a whole cyclic face on each side; `spans` as for `sweep`. The middle of a gap if
/// there is one, else a point where spans only touch.
pub fn gap(spans: &[(f64, f64, bool)]) -> Option<f64> {
    let below = spans.iter().filter(|s| s.2).map(|s| s.1).fold(f64::INFINITY, f64::min);
    let above = spans.iter().filter(|s| s.2).map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
    let (mut los, mut his): (Vec<f64>, Vec<f64>) = spans.iter().filter(|s| s.0 < s.1).map(|s| (s.0, s.1)).unzip();
    los.sort_by(f64::total_cmp);
    his.sort_by(f64::total_cmp);
    let mut ends: Vec<f64> = los.iter().chain(&his).copied().filter(|&t| t >= below && t <= above).collect();
    ends.sort_by(f64::total_cmp);
    ends.dedup();
    let middles: Vec<f64> = ends.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    // (imbalance, at a span end, offset): a gap's middle wins over its ends
    let rate = |t: f64, end: bool| {
        let (under, over) = (his.partition_point(|&hi| hi <= t), los.len() - los.partition_point(|&lo| lo < t));
        (los.partition_point(|&lo| lo < t) == under).then_some((under.abs_diff(over), end, t))
    };
    middles
        .iter()
        .filter_map(|&t| rate(t, false))
        .chain(ends.iter().filter_map(|&t| rate(t, true)))
        .min_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)))
        .map(|r| r.2)
}

/// The 13 directions of a cube's axes, face diagonals and space diagonals.
pub fn fixed_directions() -> Vec<V3> {
    let mut out = Vec::new();
    for x in -1i32..=1 {
        for y in -1i32..=1 {
            for z in -1i32..=1 {
                // one of each opposite pair: the first non-zero component is positive
                if [x, y, z].into_iter().find(|&c| c != 0) == Some(1) {
                    let l = ((x * x + y * y + z * z) as f64).sqrt();
                    out.push([x as f64 / l, y as f64 / l, z as f64 / l]);
                }
            }
        }
    }
    out
}

/// Span of a face along `n`, shrunk by `w` at both ends.
pub fn span(geo: &Geo, p: &Poly, n: &V3, w: f64) -> (f64, f64) {
    let (lo, hi) = p.verts.iter().map(|&v| dot(n, &geo.pos[v as usize])).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| (lo.min(s), hi.max(s)));
    (lo + w, hi - w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate;
    use crate::strategy::Rng;

    /// Quads from corner lists; the plane is taken from the first three corners (CCW = front).
    fn scene(quads: &[[V3; 4]]) -> Geo {
        let (mut pos, mut planes, mut polys) = (Vec::new(), Vec::new(), Vec::new());
        for (k, q) in quads.iter().enumerate() {
            let (u, v) = ([0, 1, 2].map(|c| q[1][c] - q[0][c]), [0, 1, 2].map(|c| q[2][c] - q[0][c]));
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let l = dot(&n, &n).sqrt();
            let n = n.map(|c| c / l);
            planes.push([n[0], n[1], n[2], -dot(&n, &q[0])]);
            polys.push(Poly { verts: (0..4).map(|i| (4 * k + i) as u32).collect(), corners: (0..4).map(|i| (4 * k + i) as u32).collect(), src: k as u32 });
            pos.extend_from_slice(q);
        }
        let dev = vec![0.0; quads.len()];
        Geo::new(pos, planes, dev, polys)
    }

    /// Horizontal quad at height z over [x0, x1] x [-1, 1], facing up or down.
    fn flat(x0: f64, x1: f64, z: f64, up: bool) -> [V3; 4] {
        let q = [[x0, -1.0, z], [x1, -1.0, z], [x1, 1.0, z], [x0, 1.0, z]];
        if up { q } else { [q[3], q[2], q[1], q[0]] }
    }

    fn face(g: &Geo, i: usize) -> Face {
        Face::of(g, &g.polys[i])
    }

    const EPS: f64 = 1e-6;
    const X0: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
    const Z0: [f64; 4] = [0.0, 0.0, 1.0, 0.0];

    #[test]
    fn a_face_hides_another_only_from_the_side_its_rays_lead_to() {
        // upper quad at x in [1, 2], lower quad at x in [-2, -1], both facing up: every ray
        // from the lower through the upper one runs towards +x
        let g = scene(&[flat(1.0, 2.0, 1.0, true), flat(-2.0, -1.0, 0.0, true)]);
        let (upper, lower) = (&face(&g, 0), &face(&g, 1));
        assert!(hides_from(upper, lower, &X0, 1, EPS));
        assert!(!hides_from(upper, lower, &X0, -1, EPS));
        // the lower one is never in front of the upper one
        assert!(!hides_from(lower, upper, &X0, 1, EPS) && !hides_from(lower, upper, &X0, -1, EPS));
    }

    /// Random unit cards (`generate::cards`), each moved by up to 2 so that many do not cross.
    fn cards(n: usize, seed: u64) -> Geo {
        let (m, mut rng) = (generate::cards(n, seed), Rng(seed ^ 99));
        let quads: Vec<[V3; 4]> = (0..n)
            .map(|p| {
                let shift = [0, 1, 2].map(|_| 4.0 * rng.unit() - 2.0);
                [0, 1, 2, 3].map(|i| {
                    let v = m.vertices[m.loop_vertex[m.poly_loop_start[p] as usize + i] as usize];
                    [0, 1, 2].map(|k| v[k] as f64 + shift[k])
                })
            })
            .collect();
        scene(&quads)
    }

    const PLANES: [[f64; 4]; 3] = [X0, Z0, [0.6, 0.0, 0.8, 0.1]];

    #[test]
    fn faces_on_their_own_sides_of_a_plane_are_never_drawn_wrongly() {
        // the ordinary BSP case: x on the negative side, y on the positive side, any shapes
        let g = cards(40, 7);
        let (mut tested, n) = (0, g.polys.len());
        for h in PLANES {
            let range = |p: &Poly| p.verts.iter().map(|&v| dist(&h, &g.pos[v as usize])).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| (lo.min(s), hi.max(s)));
            for i in 0..n {
                for j in 0..n {
                    if range(&g.polys[i]).1 <= 0.0 && range(&g.polys[j]).0 >= 0.0 {
                        tested += 1;
                        assert!(pair_ok(&face(&g, i), &face(&g, j), &h, EPS));
                    }
                }
            }
        }
        assert!(tested > 100, "{tested}");
    }

    #[test]
    fn no_sampled_eye_sees_what_the_test_rules_out() {
        // random pairs and random eyes on rays b -> a: wherever an eye in front of both faces
        // sees a before b, the test for that side must say so
        let g = cards(30, 11);
        let mut rng = Rng(5);
        let point = |p: &Poly, rng: &mut Rng| -> V3 {
            let (u, v) = (rng.unit(), rng.unit());
            let c = [0, 1, 2, 3].map(|i| g.pos[p.verts[i] as usize]);
            [0, 1, 2].map(|k| (1.0 - u) * ((1.0 - v) * c[0][k] + v * c[1][k]) + u * ((1.0 - v) * c[3][k] + v * c[2][k]))
        };
        let (mut witnesses, mut ruled_out, n) = (0, 0, g.polys.len());
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let (x, y) = (&g.polys[i], &g.polys[j]);
                for h in PLANES {
                    ruled_out += !hides_from(&face(&g, i), &face(&g, j), &h, 1, EPS) as usize + !hides_from(&face(&g, i), &face(&g, j), &h, -1, EPS) as usize;
                }
                for _ in 0..40 {
                    let (a, b, t) = (point(x, &mut rng), point(y, &mut rng), rng.unit() * 6.0);
                    let eye = [0, 1, 2].map(|k| a[k] + t * (a[k] - b[k]));
                    if dist(&g.planes[i], &eye) > 1e-3 && dist(&g.planes[j], &eye) > 1e-3 {
                        for h in PLANES {
                            let s = dist(&h, &eye);
                            if s.abs() > 1e-3 {
                                witnesses += 1;
                                assert!(hides_from(&face(&g, i), &face(&g, j), &h, if s > 0.0 { 1 } else { -1 }, EPS), "faces {i} {j}, eye {eye:?}");
                            }
                        }
                    }
                }
            }
        }
        // the test must also rule something out, or it would pass by always saying yes
        assert!(witnesses > 1000 && ruled_out > 1000, "{witnesses} {ruled_out}");
    }

    #[test]
    fn a_straddler_stays_whole_only_if_neither_child_is_drawn_wrongly_against_it() {
        // split plane z = 0; q is an upright quad far out at x = 20, crossing the plane
        let q = [[20.0, 0.0, -0.5], [21.0, 0.0, -0.5], [21.0, 0.0, 0.5], [20.0, 0.0, 0.5]];
        // below the plane and facing down: q's lower half is never between it and an eye
        // that sees both, so q can go whole to the positive child
        let g = scene(&[q, flat(-1.0, 1.0, -1.0, false)]);
        assert!(stays_whole(&face(&g, 0), &[&face(&g, 1)], &[], &Z0, EPS));
        // its upper half alone lies on the positive side and is fine in either child
        let upper = face(&g, 0).half(&Z0, 1.0).unwrap();
        assert!(upper.pts.iter().all(|p| p[2] >= 0.0) && upper.pts.len() == 4);
        assert!(pair_ok(&face(&g, 1), &upper, &Z0, EPS));
        // facing up it is seen from below the plane with q's lower half in front of it
        let g = scene(&[q, flat(-1.0, 1.0, -1.0, true)]);
        assert!(!stays_whole(&face(&g, 0), &[&face(&g, 1)], &[&face(&g, 1)], &Z0, EPS));
    }

    #[test]
    fn the_sweep_finds_the_offset_that_cuts_least_between_two_cyclic_faces() {
        assert_eq!(sweep(&[(0.0, 1.0, true), (2.0, 3.0, true)]), Some(0));
        // nested spans: no offset has a whole cyclic face on each side
        assert_eq!(sweep(&[(0.0, 3.0, true), (1.0, 2.0, true)]), None);
        // a face across the gap is cut wherever the plane goes
        assert_eq!(sweep(&[(0.0, 1.0, true), (0.5, 2.5, false), (2.0, 3.0, true)]), Some(1));
        // a face thinner than its band is never cut
        assert_eq!(sweep(&[(0.0, 1.0, true), (1.5, 1.4, false), (2.0, 3.0, true)]), Some(0));
        assert_eq!(fixed_directions().len(), 13);
        // the plane goes to the middle of the gap that splits most evenly and cuts nothing
        assert_eq!(gap(&[(0.0, 1.0, true), (2.0, 3.0, true)]), Some(1.5));
        assert_eq!(gap(&[(0.0, 1.0, true), (2.0, 3.0, false), (4.0, 5.0, false), (6.0, 7.0, true)]), Some(3.5));
        assert_eq!(gap(&[(0.0, 3.0, true), (1.0, 2.0, true)]), None);
        assert_eq!(gap(&[(0.0, 1.0, true), (0.5, 2.5, false), (2.0, 3.0, true)]), None);
        // spans that only touch leave one point
        assert_eq!(gap(&[(0.0, 1.0, true), (1.0, 2.0, true)]), Some(1.0));
    }
}
