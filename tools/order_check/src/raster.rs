//! The raster check (docs/design/core.md 6.2): an empirical test that shares no reasoning with
//! the certificate. For many eye points it replays the engine's traversal to get the draw
//! order, casts a grid of rays, and reports every ray on which a nearer polygon is drawn
//! before a farther one. It proves nothing; it catches what the occlusion model may miss.
//!
//! Eyes lie outside the subobject's bounding sphere, at 1.3 and 2.5 radii, on a Fibonacci
//! sphere, or (`raster_inside`) evenly spread in its bounding box. A subobject is looked at together with the subobjects it calls, all joints at rest. Polygons are treated as flat on their stored planes and culled when back-facing.
//! Hits within a small margin of a polygon's outline are ignored.

use std::collections::HashSet;

use crate::world::World;
use crate::{Model, Traversal};

type V = [f64; 3];

#[derive(Debug, Default)]
pub struct RasterVerdict {
    /// Eye points tried, summed over subobjects.
    pub views: usize,
    /// Eye points with at least one wrong ray.
    pub bad_views: usize,
    /// Rays on which some nearer polygon is drawn before a farther one.
    pub error_pixels: u64,
    /// Those of them on which the nearest polygon is not the last one drawn: what is wrong even
    /// where every face is opaque.
    pub top_errors: u64,
    /// Distinct (nearer polygon that is drawn first, farther polygon drawn after it), sorted,
    /// at most `MAX_LISTED`.
    pub pairs: Vec<(u32, u32)>,
}

pub(crate) fn sub(a: &V, b: &V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn dot(a: &V, b: &V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: &V, b: &V) -> V {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub(crate) fn unit(a: &V) -> V {
    let l = dot(a, a).sqrt();
    a.map(|x| x / l)
}

/// Replays the traversal for one eye and appends the polygons in draw order. Calls into
/// other subobjects are followed if the model says where they are, as in the certificate. A
/// fork's branches are drawn in file order: the plane that orders them is not in the model.
fn draw(m: &Model, w: &World, t: &Traversal, mut node: usize, eye: &V, depth: usize, out: &mut Vec<u32>) {
    // a subobj node leads to the tree that follows it
    node += (node < m.node_type.len() && m.node_type[node] == 4) as usize;
    if node >= m.node_type.len() || depth > m.node_type.len() {
        return;
    }
    let branch = |c: i32, out: &mut Vec<u32>| {
        if w.follow && c >= 0 {
            draw(m, w, t, c as usize, eye, depth + 1, out);
        }
    };
    let (s, e) = (m.node_list_start[node] as usize, m.node_list_start[node + 1] as usize);
    let nb = (m.node_before[node] as usize).min(e - s);
    let list = |range: std::ops::Range<usize>, out: &mut Vec<u32>| {
        let mut l: Vec<u32> = m.node_list[range].iter().copied().filter(|&q| (q as usize) < m.poly_plane.len()).collect();
        if t.list_reverse {
            l.reverse();
        }
        out.extend(l);
    };
    let f = m.node_plane[node];
    if m.node_type[node] == 2 {
        list(s..s + nb, out);
        branch(m.node_a[node], out);
        list(s + nb..e, out);
    } else if m.node_type[node] != 1 {
        list(s..e, out);
    } else if f == [0.0; 4] {
        list(s..e, out);
        branch(m.node_a[node], out);
        branch(m.node_b[node], out);
    } else {
        let pl = &w.node_plane[node];
        let side = pl[0] * eye[0] + pl[1] * eye[1] + pl[2] * eye[2] + pl[3];
        // eye in front: the child named by the traversal model first; eye behind: the other
        let (mut first, mut second) = if t.eye_front_first_behind { (m.node_a[node], m.node_b[node]) } else { (m.node_b[node], m.node_a[node]) };
        if side < 0.0 {
            std::mem::swap(&mut first, &mut second);
        }
        list(s..s + nb, out);
        for c in [first, second] {
            if c >= 0 {
                draw(m, w, t, c as usize, eye, depth + 1, out);
            }
        }
        list(s + nb..e, out);
    }
}

/// Every polygon in the order traversal `t` paints it for an eye in the root's space: joints at
/// rest, nothing culled, each root subobject with the subobjects it calls. For tests that keep
/// other walkers (tools/viewer2) in step with this one.
pub fn draw_order(m: &Model, t: &Traversal, eye: [f64; 3]) -> Vec<u32> {
    let (w, mut out) = (World::new(m, t.plane_d_sign), Vec::new());
    for (s, &row) in m.subobj_node.iter().enumerate() {
        if m.subobj_parent.get(s).is_none_or(|&p| p < 0) {
            draw(m, &w, t, row as usize + 1, &eye, 0, &mut out);
        }
    }
    out
}

/// Casts `size` x `size` rays from each of `views` eye points per subobject, all outside it.
pub fn raster(m: &Model, t: &Traversal, views: usize, size: usize) -> RasterVerdict {
    cast(m, t, views, size, false)
}

/// The same from eye points spread evenly inside the subobject's bounding box, with the rays
/// going in all directions.
pub fn raster_inside(m: &Model, t: &Traversal, views: usize, size: usize) -> RasterVerdict {
    cast(m, t, views, size, true)
}

/// Point `k` of `n` spread evenly on the unit sphere (Fibonacci).
fn on_sphere(k: usize, n: usize) -> V {
    let z = 1.0 - (2 * k + 1) as f64 / n as f64;
    let (ring, phi) = ((1.0 - z * z).sqrt(), k as f64 * 2.399963229728653);
    [ring * phi.cos(), ring * phi.sin(), z]
}

fn cast(m: &Model, t: &Traversal, views: usize, size: usize, inside: bool) -> RasterVerdict {
    let q = m.poly_plane.len();
    let w = World::new(m, t.plane_d_sign);
    let (pts, plane) = (&w.pts, &w.plane);
    let dist = |p: usize, x: &V| plane[p][0] * x[0] + plane[p][1] * x[1] + plane[p][2] * x[2] + plane[p][3];
    let (mut out, mut pairs) = (RasterVerdict::default(), HashSet::new());
    let mut rank = vec![u32::MAX; q];
    for &row in m.subobj_node {
        let (root, mut polys) = (row as usize + 1, Vec::new());
        draw(m, &w, t, root, &[0.0; 3], 0, &mut polys);
        if polys.is_empty() {
            continue;
        }
        let (mut lo, mut hi, mut warp) = ([f64::MAX; 3], [f64::MIN; 3], 0.0f64);
        for &p in &polys {
            for x in &pts[p as usize] {
                for k in 0..3 {
                    lo[k] = lo[k].min(x[k]);
                    hi[k] = hi[k].max(x[k]);
                }
                warp = warp.max(dist(p as usize, x).abs());
            }
        }
        let c = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
        let r = (0.5 * dot(&sub(&hi, &lo), &sub(&hi, &lo)).sqrt()).max(1e-9);
        // Two hits closer than this along a ray are not compared, and a hit closer than this to
        // its polygon's outline does not count: at shared edges and cut lines the order is a
        // matter of rounding, and of warp where the faces are not flat (the certificate's
        // "band" class). Without the second rule a grazing ray along the shared edge of two
        // warped faces is reported.
        let tol = 1e-4 * r + 2.0 * warp;
        for k in 0..views {
            let dir = on_sphere(k, views);
            let far = if k % 2 == 0 { 2.5 * r } else { 1.3 * r };
            let eye = if inside {
                // the additive sequence of the generalised golden ratio fills a box evenly
                let step = [0.8191725133961645, 0.6710436067037893, 0.5497004779019703];
                [0, 1, 2].map(|i| lo[i] + (0.5 + (k + 1) as f64 * step[i]).fract() * (hi[i] - lo[i]))
            } else {
                [0, 1, 2].map(|i| c[i] + far * dir[i])
            };
            let mut order = Vec::new();
            draw(m, &w, t, root, &eye, 0, &mut order);
            for (i, &p) in order.iter().enumerate() {
                rank[p as usize] = i as u32;
            }
            let visible: Vec<usize> = order.iter().map(|&p| p as usize).filter(|&p| dist(p, &eye) > 0.0).collect();
            let fwd = dir.map(|x| -x);
            let right = unit(&cross(&fwd, &if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] }));
            let up = cross(&right, &fwd);
            let tan = 1.02 * r / (far * far - r * r).sqrt();
            let (mut bad, mut hits) = (false, Vec::new());
            for py in 0..size {
                for px in 0..size {
                    // from outside a grid over the bounding sphere, from inside all round
                    let (x, y) = (tan * ((2 * px + 1) as f64 / size as f64 - 1.0), tan * ((2 * py + 1) as f64 / size as f64 - 1.0));
                    let rd = if inside { on_sphere(py * size + px, size * size) } else { unit(&[0, 1, 2].map(|i| fwd[i] + x * right[i] + y * up[i])) };
                    hits.clear();
                    for &p in &visible {
                        let n = [plane[p][0], plane[p][1], plane[p][2]];
                        let along = dot(&n, &rd);
                        if along >= -1e-12 {
                            continue;
                        }
                        let s = -dist(p, &eye) / along;
                        let hit = [0, 1, 2].map(|i| eye[i] + s * rd[i]);
                        let poly = &pts[p];
                        // On the inner side of every edge, whichever way round the vertices are
                        // listed: a .bin lists them clockwise seen from the front, the core's
                        // result counter-clockwise.
                        let hit_it = [1.0, -1.0].iter().any(|turn| {
                            (0..poly.len()).all(|i| {
                                let edge = sub(&poly[(i + 1) % poly.len()], &poly[i]);
                                turn * dot(&cross(&edge, &sub(&hit, &poly[i])), &n) >= tol * dot(&edge, &edge).sqrt()
                            })
                        });
                        if s > 0.0 && hit_it {
                            hits.push((s, p as u32));
                        }
                    }
                    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let (mut wrong, mut top) = (false, false);
                    for a in 0..hits.len() {
                        for b in a + 1..hits.len() {
                            let ((sn, near), (sf, far_poly)) = (hits[a], hits[b]);
                            let sensitive = !t.zbuffer_opaque || m.poly_translucent[near as usize];
                            if sf - sn > tol && sensitive && rank[near as usize] < rank[far_poly as usize] {
                                wrong = true;
                                top |= a == 0;
                                pairs.insert((near, far_poly));
                            }
                        }
                    }
                    out.error_pixels += wrong as u64;
                    out.top_errors += top as u64;
                    bad |= wrong;
                }
            }
            out.views += 1;
            out.bad_views += bad as usize;
        }
    }
    out.pairs = pairs.into_iter().collect();
    out.pairs.sort();
    out.pairs.truncate(crate::MAX_LISTED);
    out
}
