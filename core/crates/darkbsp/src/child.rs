//! Child subobjects as volumes in their parent's space (core.md 5.4).
//!
//! The parent's tree has to order each child against the parent's polygons and against the
//! other children. For that a child, with everything attached to it, is a set of points whose
//! hull holds it: at rest, and over the whole range of its joints (the swept volume).

use std::collections::HashSet;
use std::f64::consts::{FRAC_PI_4, TAU};

use crate::census::fixed_directions;
use crate::geom::{V3, dist, dot};
use crate::{Mesh, Subobject};

/// One child subobject seen from its parent.
#[derive(Clone, Debug, Default)]
pub struct Volume {
    /// Corner points with every joint at rest.
    pub rest: Vec<V3>,
    /// Corner points of the hull of all poses, if a joint in the subtree moves.
    pub swept: Option<Vec<V3>>,
    /// Normals of the faces at rest: directions to try for a plane next to the child.
    pub dirs: Vec<V3>,
}

/// A point set above this size is replaced by the corners of its bounding box.
const MAX_POINTS: usize = 4096;
const MAX_DIRS: usize = 64;

fn place(s: &Subobject, p: &V3) -> V3 {
    [0, 1, 2].map(|i| (0..3).map(|j| s.basis[i][j] as f64 * p[j]).sum::<f64>() + s.anchor[i] as f64)
}

fn turn(s: &Subobject, n: &V3) -> V3 {
    [0, 1, 2].map(|i| (0..3).map(|j| s.basis[i][j] as f64 * n[j]).sum())
}

/// The joint's range with the rest pose in it. The two ends may come in either order.
fn range(s: &Subobject) -> (f64, f64) {
    let [a, b] = s.range.map(|x| x as f64);
    (a.min(b).min(0.0), a.max(b).max(0.0))
}

fn moves(s: &Subobject) -> bool {
    let (a, b) = range(s);
    s.motion != 0 && a < b
}

/// Points whose hull holds `p` in every pose of the subobject's own joint.
fn sweep(s: &Subobject, p: &V3, out: &mut Vec<V3>) {
    let (a, b) = range(s);
    if !moves(s) {
        out.push(*p);
    } else if s.motion == 2 {
        out.extend([[p[0] + a, p[1], p[2]], [p[0] + b, p[1], p[2]]]);
    } else {
        // An arc about x in steps of at most 45 degrees. Each step lies inside the triangle of
        // its two ends and the point where the tangents at the ends meet.
        let span = (b - a).min(TAU);
        let n = (span / FRAC_PI_4).ceil().max(1.0);
        let (step, at) = (span / n, |t: f64, r: f64| [p[0], r * (p[1] * t.cos() - p[2] * t.sin()), r * (p[1] * t.sin() + p[2] * t.cos())]);
        for i in 0..=n as usize {
            out.push(at(a + i as f64 * step, 1.0));
        }
        for i in 0..n as usize {
            out.push(at(a + (i as f64 + 0.5) * step, 1.0 / (step / 2.0).cos()));
        }
    }
}

fn shrink(pts: &mut Vec<V3>) {
    let mut seen = HashSet::new();
    pts.retain(|p| seen.insert(p.map(f64::to_bits)));
    if pts.len() > MAX_POINTS {
        let (lo, hi) = pts.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k]))));
        *pts = (0..8).map(|c| [0, 1, 2].map(|k| if c >> k & 1 == 0 { lo[k] } else { hi[k] })).collect();
    }
}

/// The volume of every subobject in its parent's space; empty for a root. `planes`: the plane
/// of each input polygon.
pub fn volumes(m: &Mesh, planes: &[[f32; 4]]) -> Vec<Volume> {
    let s_count = m.subobjects.len();
    // per subobject in its own space, before its own joint: at rest, over all poses, normals
    let (mut rest, mut swept, mut dirs): (Vec<Vec<V3>>, Vec<Vec<V3>>, Vec<Vec<V3>>) = (vec![Vec::new(); s_count], vec![Vec::new(); s_count], vec![Vec::new(); s_count]);
    let mut moving = vec![false; s_count];
    for p in 0..m.poly_flags.len() {
        let s = m.poly_subobject[p] as usize;
        let own = m.loop_vertex[m.poly_loop_start[p] as usize..m.poly_loop_start[p + 1] as usize].iter().map(|&v| m.vertices[v as usize].map(|x| x as f64));
        rest[s].extend(own);
        dirs[s].push([planes[p][0] as f64, planes[p][1] as f64, planes[p][2] as f64]);
    }
    let mut out = vec![Volume::default(); s_count];
    // children come after their parents, so the last subobject has none
    for c in (0..s_count).rev() {
        let sub = &m.subobjects[c];
        let own = rest[c].clone();
        swept[c].extend(own);
        shrink(&mut rest[c]);
        shrink(&mut swept[c]);
        let mut seen = HashSet::new();
        dirs[c].retain(|n| dot(n, n) > 0.0 && seen.insert(n.map(|x| (x as f32).to_bits())) && seen.insert(n.map(|x| (-x as f32).to_bits())));
        dirs[c].truncate(MAX_DIRS);
        moving[c] |= moves(sub);
        let Ok(parent) = usize::try_from(sub.parent) else { continue };
        let mut all = Vec::new();
        for p in &swept[c] {
            sweep(sub, p, &mut all);
        }
        let v = Volume {
            rest: rest[c].iter().map(|p| place(sub, p)).collect(),
            swept: moving[c].then(|| all.iter().map(|p| place(sub, p)).collect()),
            dirs: dirs[c].iter().map(|n| turn(sub, n)).collect(),
        };
        rest[parent].extend(&v.rest);
        swept[parent].extend(v.swept.as_ref().unwrap_or(&v.rest));
        dirs[parent].extend(&v.dirs);
        moving[parent] |= moving[c];
        out[c] = v;
    }
    out
}

/// Whether a plane along one of `dirs` has `a` on one side and `b` on the other; they may
/// touch within `eps`.
pub(crate) fn apart(a: &[V3], b: &[V3], dirs: &[V3], eps: f64) -> bool {
    let span = |pts: &[V3], n: &V3| pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(dot(n, p)), hi.max(dot(n, p))));
    dirs.iter().any(|n| {
        let ((a0, a1), (b0, b1)) = (span(a, n), span(b, n));
        b0 - a1 >= -eps || a0 - b1 >= -eps
    })
}

/// More point pairs than this across a plane: the volume is clipped as its bounding box.
const MAX_PAIRS: usize = 1 << 20;

/// Corner points of the part of the hull of `pts` on one side of a plane: `side` 1.0 keeps
/// the front, -1.0 the back. Every point of the hull on the plane lies between two of `pts`
/// on opposite sides, so those crossings and the points kept span exactly that part.
fn clip(pts: &[V3], pl: &[f64; 4], side: f64) -> Vec<V3> {
    let mut pts = pts.to_vec();
    let split = |pts: &[V3]| -> (Vec<V3>, Vec<V3>) { pts.iter().partition(|p| side * dist(pl, p) >= 0.0) };
    let (mut keep, mut cut) = split(&pts);
    if keep.len() * cut.len() > MAX_PAIRS {
        pts.truncate(0);
        pts.extend(keep.iter().chain(&cut));
        let (lo, hi) = pts.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k]))));
        pts = (0..8).map(|c| [0, 1, 2].map(|k| if c >> k & 1 == 0 { lo[k] } else { hi[k] })).collect();
        (keep, cut) = split(&pts);
    }
    let mut out = keep.clone();
    for a in &keep {
        for b in &cut {
            let (da, db) = (dist(pl, a), dist(pl, b));
            let t = da / (da - db);
            out.push([0, 1, 2].map(|k| a[k] + t * (b[k] - a[k])));
        }
    }
    let exact = out.len();
    shrink(&mut out);
    // replaced by a bounding box, which reaches back over a slanted plane: clip the box too
    if exact > MAX_POINTS && out.len() == 8 { clip(&out, pl, side) } else { out }
}

/// What stands in the way of the moving children (core.md 5.4).
#[derive(Debug, Default, PartialEq)]
pub struct Blocked {
    /// Children ordered for their rest pose only, each with the parent's polygons its swept
    /// volume runs through (none: it runs into another child).
    pub at_rest: Vec<(u32, Vec<u32>)>,
    /// Children whose swept volume was cut back to their rest side of these polygons of the
    /// parent; `Volume::swept` holds what is left.
    pub limited: Vec<(u32, Vec<u32>)>,
}

/// Finds the moving children whose swept volume cannot be ordered as it is: it runs through a
/// polygon of the parent or into another child.
///
/// A polygon that has the child's rest pose on one side cuts the volume back to that side: the
/// child is then ordered for every pose in which it stays there. A door that grazes its frame
/// on the way keeps the rest of its swing. The polygon passed least far is tried first. A
/// child that rests on both sides of a polygon in its way, or meets another child, is ordered
/// for its rest pose.
///
/// `sets[s]`: the polygons of subobject s that take part in the ordering; `eps`: the thick
/// plane's half-width per subobject; `dev`: the warp per polygon.
pub fn blocked(m: &Mesh, vols: &mut [Volume], planes: &[[f32; 4]], sets: &[Vec<u32>], eps: &[f64], dev: &[f64], plane_warp: f64) -> Blocked {
    let s_count = m.subobjects.len();
    let fixed = fixed_directions();
    let mut out = Blocked::default();
    let mut rest_only = vec![false; s_count];
    for c in 0..s_count {
        let (Some(mut cloud), Ok(parent)) = (vols[c].swept.clone(), usize::try_from(m.subobjects[c].parent)) else { continue };
        let dirs: Vec<V3> = fixed.iter().chain(&vols[c].dirs).copied().collect();
        // a face's warp widens its plane for a child by the share `plane_warp` (core.md 8.1);
        // a warp below eps is rounding and counts in full
        let band = |p: u32| (planes[p as usize].map(|x| x as f64), eps[parent] + if dev[p as usize] <= eps[parent] { dev[p as usize] } else { plane_warp * dev[p as usize] });
        let in_the_way = |cloud: &[V3]| -> Vec<u32> {
            let hit = |&&p: &&u32| {
                let (pl, w) = band(p);
                // only a face whose plane the volume crosses is in the way
                if !(cloud.iter().any(|x| dist(&pl, x) > w) && cloud.iter().any(|x| dist(&pl, x) < -w)) {
                    return false;
                }
                let face: Vec<V3> = m.loop_vertex[m.poly_loop_start[p as usize] as usize..m.poly_loop_start[p as usize + 1] as usize].iter().map(|&v| m.vertices[v as usize].map(|x| x as f64)).collect();
                !apart(&face, cloud, &dirs, w)
            };
            sets[parent].iter().filter(hit).copied().collect()
        };
        let first = in_the_way(&cloud);
        let (mut hits, mut limits) = (first.clone(), Vec::new());
        while !hits.is_empty() {
            // the side the child rests on, and how far the volume reaches past the plane
            let passed = |&p: &u32| {
                let (pl, w) = band(p);
                let side = [1.0, -1.0].into_iter().find(|s| vols[c].rest.iter().all(|x| s * dist(&pl, x) >= -w) && vols[c].rest.iter().any(|x| s * dist(&pl, x) > w))?;
                Some((cloud.iter().map(|x| -side * dist(&pl, x)).fold(0.0, f64::max), p, side))
            };
            let Some((_, p, side)) = hits.iter().filter(|p| !limits.contains(*p)).filter_map(passed).min_by(|a, b| a.0.total_cmp(&b.0)) else { break };
            cloud = clip(&cloud, &band(p).0, side);
            limits.push(p);
            hits = in_the_way(&cloud);
        }
        if !hits.is_empty() {
            rest_only[c] = true;
            out.at_rest.push((c as u32, first));
        } else if !limits.is_empty() {
            limits.sort_unstable();
            vols[c].swept = Some(cloud);
            out.limited.push((c as u32, limits));
        }
    }
    let now = |c: usize, rest_only: &[bool]| if rest_only[c] { &vols[c].rest } else { vols[c].swept.as_ref().unwrap_or(&vols[c].rest) };
    for a in 0..s_count {
        for b in a + 1..s_count {
            let (pa, pb) = (m.subobjects[a].parent, m.subobjects[b].parent);
            if pa < 0 || pa != pb || (vols[a].swept.is_none() && vols[b].swept.is_none()) {
                continue;
            }
            let dirs: Vec<V3> = fixed.iter().chain(&vols[a].dirs).chain(&vols[b].dirs).copied().collect();
            if !apart(now(a, &rest_only), now(b, &rest_only), &dirs, eps[pa as usize]) {
                for c in [a, b] {
                    if vols[c].swept.is_some() && !rest_only[c] {
                        rest_only[c] = true;
                        out.at_rest.push((c as u32, Vec::new()));
                    }
                }
            }
        }
    }
    out.at_rest.sort();
    out.limited.retain(|l| !rest_only[l.0 as usize]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sub(motion: u8, range: [f32; 2]) -> Subobject {
        Subobject { motion, range, ..Subobject::fixed(0, [0.0; 4], [0.0; 3]) }
    }

    /// Distance of `p` outside the hull of `pts`, tested along many directions.
    fn outside(pts: &[V3], p: &V3) -> f64 {
        let mut worst: f64 = 0.0;
        for i in 0..200 {
            let (z, phi) = (1.0 - (2 * i + 1) as f64 / 200.0, i as f64 * 2.399963229728653);
            let n = [(1.0 - z * z).sqrt() * phi.cos(), (1.0 - z * z).sqrt() * phi.sin(), z];
            worst = worst.max(dot(&n, p) - pts.iter().map(|q| dot(&n, q)).fold(f64::NEG_INFINITY, f64::max));
        }
        worst
    }

    #[test]
    fn the_hull_of_a_turn_holds_every_pose_and_stays_close_to_the_arc() {
        let (s, p) = (sub(1, [-0.5, 2.0]), [0.3, 1.0, 0.5]);
        let mut hull = Vec::new();
        sweep(&s, &p, &mut hull);
        for k in 0..=100 {
            let t = -0.5 + 2.5 * k as f64 / 100.0;
            let q = [p[0], p[1] * t.cos() - p[2] * t.sin(), p[1] * t.sin() + p[2] * t.cos()];
            assert!(outside(&hull, &q) < 1e-9, "pose {t} is outside by {}", outside(&hull, &q));
        }
        // nothing reaches further from the axis than the radius over cos(22.5 degrees)
        let r = (p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!(hull.iter().all(|q| (q[1] * q[1] + q[2] * q[2]).sqrt() <= r / (FRAC_PI_4 / 2.0).cos() + 1e-12 && q[0] == p[0]));
        // a pose outside the range is outside the hull
        assert!(outside(&hull, &[p[0], -p[1], -p[2]]) > 0.1);
    }

    #[test]
    fn clipping_keeps_exactly_the_part_of_the_hull_on_one_side() {
        // a tetrahedron with its tip above the plane z = 1
        let pts = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        let cut = clip(&pts, &[0.0, 0.0, 1.0, -1.0], -1.0);
        assert!(cut.iter().all(|p| p[2] <= 1.0 + 1e-12), "{cut:?}");
        // the cut face is the triangle (0,0,1) (3,0,1) (0,3,1): its corner (3,0,1) is in the part
        // kept, and moving the tip straight down onto the plane would not give it
        assert!(outside(&cut, &[3.0, 0.0, 1.0]) < 1e-9 && outside(&cut, &[0.0, 3.0, 1.0]) < 1e-9);
        // nothing is added: a point outside the tetrahedron stays outside
        assert!(outside(&cut, &[2.0, 2.0, 1.0]) > 0.1);
        // the other side: the tip alone
        let tip = clip(&pts, &[0.0, 0.0, 1.0, -1.0], 1.0);
        assert!(tip.iter().all(|p| p[2] >= 1.0 - 1e-12) && outside(&tip, &[0.0, 0.0, 4.0]) < 1e-9 && outside(&tip, &[0.0, 0.0, 0.5]) > 0.1);
    }

    #[test]
    fn clipping_a_detailed_volume_at_a_slanted_plane_stays_on_its_side() {
        // 128 points on each side of the plane: more crossings than MAX_POINTS
        let pts: Vec<V3> = (0..256).map(|k| { let a = TAU * (k as f64 + 0.5) / 256.0; [a.cos(), a.sin(), 0.1 * a.cos()] }).collect();
        let pl = [0.6, 0.8, 0.0, 0.0];
        let cut = clip(&pts, &pl, 1.0);
        assert!(cut.len() <= MAX_POINTS && cut.iter().all(|p| dist(&pl, p) >= -1e-9), "{} points", cut.len());
        // nothing of the part kept is lost
        assert!(pts.iter().filter(|p| dist(&pl, p) >= 0.0).all(|p| outside(&cut, p) < 1e-9));
    }

    #[test]
    fn a_slide_spans_from_min_to_max_with_the_rest_pose_and_a_fixed_joint_is_one_point() {
        let mut out = Vec::new();
        sweep(&sub(2, [0.5, 2.0]), &[1.0, 2.0, 3.0], &mut out);
        assert_eq!(out, vec![[1.0, 2.0, 3.0], [3.0, 2.0, 3.0]]);
        out.clear();
        sweep(&sub(1, [0.0, 0.0]), &[1.0, 2.0, 3.0], &mut out);
        sweep(&sub(0, [0.0, 1.0]), &[1.0, 2.0, 3.0], &mut out);
        assert_eq!(out, vec![[1.0, 2.0, 3.0]; 2]);
    }

    #[test]
    fn a_range_with_its_ends_swapped_is_the_same_range() {
        for (motion, given, ordered) in [(1, [0.0, -1.5], [-1.5, 0.0]), (2, [1.0, -1.0], [-1.0, 1.0])] {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            sweep(&sub(motion, given), &[1.0, 2.0, 3.0], &mut a);
            sweep(&sub(motion, ordered), &[1.0, 2.0, 3.0], &mut b);
            assert!(moves(&sub(motion, given)) && a == b, "{a:?} {b:?}");
        }
    }
}
