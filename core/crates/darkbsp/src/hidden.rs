//! `params.hidden = 1` (core.md 5.4a): faces and cut pieces that lie inside a closed solid part of the
//! same subobject are left out of the tree and of the file. Nobody outside a solid sees them, but for hair-thin edges (`margin`).
//!
//! A solid is a connected group of opaque faces (`FLAG_NO_COVER` not set) in which every edge is
//! used as often in one direction as in the other, with the normals outward (positive volume). A closed group with
//! its normals inward is a cavity: nothing in it counts as hidden. A piece is hidden if a copy of
//! it, moved a hair to its front and shrunk by a hair, lies in a solid, no face of that solid runs
//! through the copy, and no cavity comes near it. Everything else is kept, so an open mesh or a
//! gap costs bytes, not a hole.

use std::collections::HashMap;

use crate::geom::{Poly, V3, dot, len, sub};
use crate::{FLAG_NO_COVER, FLAG_TRANSLUCENT, Mesh};

type Tri = [V3; 3];

struct Group {
    tris: Vec<Tri>,
    lo: V3,
    hi: V3,
    solid: bool,
}

#[derive(Default)]
pub struct Hidden {
    groups: Vec<Group>,
    /// Per input polygon: the groups its box meets. Empty: it can never be hidden.
    near: Vec<Vec<u32>>,
    margin: f64,
    /// The largest warp of a covering face: its real surface may lie this far off its plane.
    warp: f64,
}

fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn bounds<'a>(pts: impl Iterator<Item = &'a V3>) -> (V3, V3) {
    pts.fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k]))))
}

fn boxes_meet(a: &(V3, V3), b: &(V3, V3), gap: f64) -> bool {
    (0..3).all(|k| a.0[k] <= b.1[k] + gap && b.0[k] <= a.1[k] + gap)
}

/// Whether the triangle and the flat convex polygon cross in more than a point.
fn crosses(t: &Tri, q: &[V3], n: &V3) -> bool {
    let tn = cross(&sub(&t[1], &t[0]), &sub(&t[2], &t[0]));
    let dir = cross(&tn, n);
    if len(&dir) <= 1e-12 * len(&tn) {
        return false; // parallel
    }
    // the stretch of the shared line that the outline covers
    let span = |p: &[V3], n: &V3, o: &V3| {
        let d: Vec<f64> = p.iter().map(|x| dot(n, &sub(x, o))).collect();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..p.len() {
            let j = (i + 1) % p.len();
            if (d[i] > 0.0) != (d[j] > 0.0) {
                let s = d[i] / (d[i] - d[j]);
                let x = dot(&dir, &[0, 1, 2].map(|k| p[i][k] + s * (p[j][k] - p[i][k])));
                (lo, hi) = (lo.min(x), hi.max(x));
            }
        }
        (lo, hi)
    };
    let (a, b) = (span(t, n, &q[0]), span(q, &tn, &t[0]));
    a.1.min(b.1) > a.0.max(b.0)
}

/// How often the triangles enclose `p`: the sum of their solid angles.
fn winding(tris: &[Tri], p: &V3) -> f64 {
    let angle = |t: &Tri| {
        let [a, b, c] = [sub(&t[0], p), sub(&t[1], p), sub(&t[2], p)];
        let (la, lb, lc) = (len(&a), len(&b), len(&c));
        2.0 * dot(&a, &cross(&b, &c)).atan2(la * lb * lc + dot(&a, &b) * lc + dot(&b, &c) * la + dot(&c, &a) * lb)
    };
    tris.iter().map(angle).sum::<f64>() / (4.0 * std::f64::consts::PI)
}

impl Hidden {
    /// `polys`: the input polygons of one subobject.
    pub fn new(m: &Mesh, polys: &[u32], eps: f64, dev: &[f64]) -> Hidden {
        let at = |c: usize| m.vertices[m.loop_vertex[c] as usize];
        let corners = |p: u32| (m.poly_loop_start[p as usize] as usize)..(m.poly_loop_start[p as usize + 1] as usize);
        // vertices at one place are one, whatever their ids
        let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
        let faces: Vec<(u32, Vec<u32>)> = polys
            .iter()
            .filter(|&&p| m.poly_flags[p as usize] & (FLAG_NO_COVER | FLAG_TRANSLUCENT) == 0)
            .map(|&p| (p, corners(p).map(|c| { let next = ids.len() as u32; *ids.entry(at(c).map(|x| (x + 0.0).to_bits())).or_insert(next) }).collect()))
            .collect();
        // groups of faces that share edges
        let mut root: Vec<usize> = (0..faces.len()).collect();
        fn find(root: &mut [usize], mut i: usize) -> usize {
            while root[i] != i {
                root[i] = root[root[i]];
                i = root[i];
            }
            i
        }
        let mut places = vec![[0.0f64; 3]; ids.len()];
        ids.iter().for_each(|(k, &i)| places[i as usize] = k.map(|b| f32::from_bits(b) as f64));
        // an edge ends at every corner that lies on it: cut models have a long edge on one side
        // and several short ones on the other
        let chain = |a: u32, b: u32| {
            let (p, q) = (places[a as usize], places[b as usize]);
            let (d, bx) = (sub(&q, &p), bounds([p, q].iter()));
            let l = len(&d);
            let mut on: Vec<(f64, u32)> = vec![(0.0, a), (l, b)];
            for (i, x) in places.iter().enumerate() {
                if (0..3).all(|k| x[k] >= bx.0[k] - eps && x[k] <= bx.1[k] + eps) {
                    let u = sub(x, &p);
                    let t = dot(&u, &d) / l;
                    if t > eps && t < l - eps && len(&cross(&u, &d)) <= eps * l {
                        on.push((t, i as u32));
                    }
                }
            }
            on.sort_by(|x, y| x.0.total_cmp(&y.0));
            on.into_iter().map(|x| x.1).collect::<Vec<u32>>()
        };
        let mut edges: HashMap<(u32, u32), (usize, i32)> = HashMap::new();
        for (f, (_, v)) in faces.iter().enumerate() {
            let path: Vec<u32> = (0..v.len()).flat_map(|i| { let mut c = chain(v[i], v[(i + 1) % v.len()]); c.pop(); c }).collect();
            for i in 0..path.len() {
                let (a, b) = (path[i], path[(i + 1) % path.len()]);
                let e = edges.entry((a.min(b), a.max(b))).or_insert((f, 0));
                e.1 += if a < b { 1 } else { -1 };
                let (x, y) = (find(&mut root, f), find(&mut root, e.0));
                root[x] = y;
            }
        }
        let open: Vec<usize> = edges.values().filter(|e| e.1 != 0).map(|e| e.0).collect();
        let open: Vec<usize> = open.into_iter().map(|f| find(&mut root, f)).collect();
        let mut by_root: std::collections::BTreeMap<usize, Vec<Tri>> = Default::default();
        for (f, (p, _)) in faces.iter().enumerate() {
            let r = find(&mut root, f);
            let pts: Vec<V3> = corners(*p).map(|c| at(c).map(|x| x as f64)).collect();
            by_root.entry(r).or_default().extend((1..pts.len() - 1).map(|i| [pts[0], pts[i], pts[i + 1]]));
        }
        let groups: Vec<Group> = by_root
            .into_iter()
            .filter(|(r, _)| !open.contains(r))
            .filter_map(|(_, tris)| {
                let volume: f64 = tris.iter().map(|t| dot(&sub(&t[0], &tris[0][0]), &cross(&sub(&t[1], &tris[0][0]), &sub(&t[2], &tris[0][0])))).sum();
                let (lo, hi) = bounds(tris.iter().flatten());
                (volume != 0.0).then_some(Group { tris, lo, hi, solid: volume > 0.0 })
            })
            .collect();
        let margin = 4.0 * eps;
        let mut near = vec![Vec::new(); m.poly_flags.len()];
        if groups.iter().any(|g| g.solid) {
            for &p in polys {
                let pts: Vec<V3> = corners(p).map(|c| at(c).map(|x| x as f64)).collect();
                let b = bounds(pts.iter());
                near[p as usize] = (0..groups.len() as u32).filter(|&g| boxes_meet(&b, &(groups[g as usize].lo, groups[g as usize].hi), margin)).collect();
                if near[p as usize].iter().all(|&g| !groups[g as usize].solid) {
                    near[p as usize].clear();
                }
            }
        }
        let warp = faces.iter().map(|f| dev[f.0 as usize]).fold(0.0, f64::max);
        Hidden { groups, near, margin, warp }
    }

    pub fn solids(&self) -> usize {
        self.groups.iter().filter(|g| g.solid).count()
    }

    /// Whether pieces of input polygon `p` can be hidden.
    pub fn may_hide(&self, p: u32) -> bool {
        self.near.get(p as usize).is_some_and(|n| !n.is_empty())
    }

    /// Whether the piece lies inside a solid. `normal`: its input face's. `pos`: all positions.
    pub fn hides(&self, poly: &Poly, normal: &V3, dev: f64, pos: &[V3]) -> bool {
        let Some(near) = self.near.get(poly.src as usize).filter(|n| !n.is_empty()) else { return false };
        let n = poly.verts.len();
        let l = len(normal);
        let step = (self.margin + dev + self.warp) / l;
        let mid = [0, 1, 2].map(|k| poly.verts.iter().map(|&v| pos[v as usize][k]).sum::<f64>() / n as f64 + step * normal[k]);
        let q: Vec<V3> = poly
            .verts
            .iter()
            .map(|&v| {
                let p = [0, 1, 2].map(|k| pos[v as usize][k] + step * normal[k]);
                let d = sub(&mid, &p);
                let s = (self.margin / len(&d).max(1e-300)).min(0.9);
                [0, 1, 2].map(|k| p[k] + s * d[k])
            })
            .collect();
        let b = bounds(q.iter());
        let met = |g: &Group| boxes_meet(&b, &(g.lo, g.hi), 0.0);
        // a warped piece is judged by its triangles
        let flat = dev <= self.margin;
        let cut_by = |g: &Group| {
            g.tris.iter().any(|t| {
                boxes_meet(&b, &bounds(t.iter()), 0.0)
                    && if flat { crosses(t, &q, normal) } else {
                        (1..n - 1).any(|i| { let x = [q[0], q[i], q[i + 1]]; crosses(t, &x, &cross(&sub(&x[1], &x[0]), &sub(&x[2], &x[0]))) })
                    }
            })
        };
        let groups = || near.iter().map(|&g| &self.groups[g as usize]).filter(|g| met(g));
        groups().filter(|g| g.solid).any(|g| !cut_by(g) && winding(&g.tris, &mid) > 0.5) && groups().filter(|g| !g.solid).all(|g| !cut_by(g) && winding(&g.tris, &mid) > -0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_json::OwnedMesh;
    use crate::{Mode, Options, StrategyName};

    /// Boxes as (low corner, high corner, normals inward, flags).
    fn boxes(list: &[([f32; 3], [f32; 3], bool, u8)]) -> OwnedMesh {
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let (mut v, mut faces, mut all): (Vec<[f32; 3]>, _, _) = (Vec::new(), Vec::new(), Vec::new());
        for (lo, hi, inward, flags) in list {
            let base = v.len() as u32;
            v.extend((0..8).map(|i| [0, 1, 2].map(|k| if i >> k & 1 == 1 { hi[k] } else { lo[k] })));
            for q in quads {
                let mut q = q.map(|i| base + i).to_vec();
                if *inward {
                    q.reverse();
                }
                faces.push(q.iter().map(|&i| v[i as usize]).collect::<Vec<[f32; 3]>>());
                all.push(*flags);
            }
        }
        OwnedMesh::from_polygons(&faces, &all)
    }

    fn polys_out(m: &OwnedMesh, hidden: f64) -> usize {
        let mut o = Options::new(Mode::Full, StrategyName::Greedy);
        o.params.insert("hidden".into(), hidden);
        let out = crate::build(&m.as_mesh(), &o).unwrap();
        assert_eq!(out.report["ok"], true, "{}", out.report);
        out.poly_source.len()
    }

    const OUTER: ([f32; 3], [f32; 3]) = ([0.0; 3], [4.0; 3]);
    const INNER: ([f32; 3], [f32; 3]) = ([1.0; 3], [2.0; 3]);

    #[test]
    fn a_box_in_a_solid_box_is_left_out_unless_the_outer_one_is_glass_or_the_room_is_hollow() {
        let of = |inner_in: bool, flags: u8| boxes(&[(OUTER.0, OUTER.1, false, flags), (INNER.0, INNER.1, inner_in, 0)]);
        assert_eq!(polys_out(&of(false, 0), 0.0), 12);
        assert_eq!(polys_out(&of(false, 0), 1.0), 6);
        assert_eq!(polys_out(&of(false, FLAG_TRANSLUCENT), 1.0), 12);
        assert_eq!(polys_out(&of(false, FLAG_NO_COVER), 1.0), 12);
        assert_eq!(polys_out(&of(true, 0), 1.0), 12); // a cavity: its walls face an inner room
        // a box in that room
        let room = boxes(&[(OUTER.0, OUTER.1, false, 0), ([0.5; 3], [3.5; 3], true, 0), (INNER.0, INNER.1, false, 0)]);
        assert_eq!(polys_out(&room, 1.0), 18);
    }

    #[test]
    fn faces_left_out_do_not_count_as_over_the_limit_before_any_cut() {
        let m = boxes(&[(OUTER.0, OUTER.1, false, 0), (INNER.0, INNER.1, false, 0)]);
        for (hidden, limit, ok, over) in [(0.0, 300, false, true), (1.0, 300, true, false), (1.0, 200, false, true)] {
            let mut o = Options::new(Mode::Full, StrategyName::Auto);
            o.params.insert("hidden".into(), hidden);
            o.pgon_limit = limit;
            let r = crate::build(&m.as_mesh(), &o).unwrap().report;
            assert_eq!((&r["ok"], &r["budgets"]["over_before_cuts"]), (&ok.into(), &over.into()), "{hidden} {limit}");
        }
    }

    #[test]
    fn an_open_box_hides_nothing() {
        let mut m = boxes(&[(OUTER.0, OUTER.1, false, 0), (INNER.0, INNER.1, false, 0)]);
        m.poly_flags[0] = FLAG_NO_COVER;
        assert_eq!(polys_out(&m, 1.0), 12);
    }

    #[test]
    fn a_post_through_a_rail_loses_its_middle() {
        let m = boxes(&[([0.0, 0.0, 0.0], [1.0, 1.0, 9.0], false, 0), ([-3.0, -1.0, 4.0], [3.0, 2.0, 5.0], false, 0)]);
        // the post: 2 caps, 4 sides in two visible pieces each; the rail: its top and bottom are
        // cut around the post and the piece inside the post is left out
        let with = polys_out(&m, 1.0);
        assert!(with < polys_out(&m, 0.0), "{with}");
    }

    #[test]
    fn two_boxes_side_by_side_lose_the_faces_between_them_and_flush_faces_stay() {
        let m = boxes(&[([0.0; 3], [1.0; 3], false, 0), ([1.0, 0.0, 0.0], [2.0, 1.0, 1.0], false, 0)]);
        assert_eq!(polys_out(&m, 1.0), 10);
    }
}
