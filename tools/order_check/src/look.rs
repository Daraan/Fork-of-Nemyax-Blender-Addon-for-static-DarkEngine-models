//! How wrong a file looks: wrong pixels, from the outside and from close by, holes of the textures
//! included. The certificate counts pairs of faces that could show in the wrong order; most of them
//! hardly show. This counts what is seen, as the game paints an object with the property
//! Transparency (alpha): in file order, without a depth test.
//!
//! It shares no code with the builder, and its eye points are not those of the strategy `visible`.

use crate::raster::{cross, dot, sub, unit};
use crate::world::World;
use crate::{Model, Traversal};

type V = [f64; 3];

/// The alpha of a texture, row 0 on top.
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub alpha: Vec<u8>,
}

pub struct Look<'a> {
    /// Per corner (`Model::loop_vertex`).
    pub uv: &'a [[f32; 2]],
    /// Per polygon: its material, and per material its mask. None: solid.
    pub material: &'a [u32],
    pub masks: &'a [Option<Mask>],
}

#[derive(Clone, Debug, Default)]
pub struct View {
    pub set: &'static str,
    /// Pixels that show the model, in % of the picture.
    pub covered: f64,
    /// In % of the pixels that show the model: a face shows that is behind the right one; the part of
    /// it where the two have different materials; the largest connected patch of wrong pixels.
    pub wrong: f64,
    pub material: f64,
    pub patch: f64,
}

/// Per pixel the polygon that shows and the one that should; `u32::MAX`: none.
pub struct Picture {
    pub shown: Vec<u32>,
    pub right: Vec<u32>,
}

/// The eye points: (set, eye, looks at, half the picture's width at distance 1).
pub fn eyes(lo: &V, hi: &V) -> Vec<(&'static str, V, V, f64)> {
    let c = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let side = sub(hi, lo);
    let size = dot(&side, &side).sqrt();
    let ring = |n: usize, k: usize, turn: f64| {
        let a = std::f64::consts::TAU * k as f64 / n as f64 + turn;
        [a.cos(), a.sin()]
    };
    let mut out = Vec::new();
    for k in 0..12 {
        let a = ring(12, k, 0.13);
        out.push(("around", [c[0] + 1.6 * size * a[0], c[1] + 1.6 * size * a[1], c[2]], c, 0.36));
    }
    for k in 0..8 {
        let a = ring(8, k, 0.3);
        out.push(("around", [c[0] + 0.62 * size * a[0], c[1] + 0.62 * size * a[1], lo[2] + 0.26 * side[2]], c, 0.75));
    }
    for (set, up, turn) in [("above", 0.9, 0.2), ("below", -0.7, 0.5)] {
        for k in 0..5 {
            let a = ring(5, k, turn);
            out.push((set, [c[0] + 0.9 * size * a[0], c[1] + 0.9 * size * a[1], c[2] + up * size], c, 0.5));
        }
    }
    for k in 0..8 {
        let a = ring(8, k, 0.7);
        let r = [0, 1].map(|i| 0.6 * side[i].max(0.35 * size));
        out.push(("close", [c[0] + r[0] * a[0], c[1] + r[1] * a[1], lo[2] + side[2] * [0.2, 0.5][k % 2]], c, 0.8));
    }
    for k in 0..6 {
        let a = ring(6, k, 0.4);
        out.push(("inside", [c[0] + 0.25 * side[0] * a[0], c[1] + 0.25 * side[1] * a[1], lo[2] + 0.17 * side[2]], [c[0], c[1], c[2] + 0.02 * size], 1.0));
    }
    out
}

struct Face {
    n: V,
    d: f64,
    /// Edges as (corner, inward direction).
    edges: Vec<(V, V)>,
    /// uv = uv0 + (p - p0) . (gu, gv)
    p0: V,
    uv0: [f64; 2],
    gu: V,
    gv: V,
}

fn face(pts: &[V], plane: &[f64; 4], uv: &[[f32; 2]]) -> Face {
    let n = [plane[0], plane[1], plane[2]];
    let mid = [0, 1, 2].map(|k| pts.iter().map(|p| p[k]).sum::<f64>() / pts.len() as f64);
    let edges = (0..pts.len())
        .map(|i| {
            let inward = cross(&n, &sub(&pts[(i + 1) % pts.len()], &pts[i]));
            // a .bin lists the corners the other way round than the core
            let s = if dot(&inward, &sub(&mid, &pts[i])) < 0.0 { -1.0 } else { 1.0 };
            (pts[i], inward.map(|x| s * x))
        })
        .collect();
    // the texture's gradient on the face, from its largest corner triangle
    let mut best = (0.0, 1, 2);
    for i in 1..pts.len() {
        for j in i + 1..pts.len() {
            let c = cross(&sub(&pts[i], &pts[0]), &sub(&pts[j], &pts[0]));
            if dot(&c, &c) > best.0 {
                best = (dot(&c, &c), i, j);
            }
        }
    }
    let (_, i, j) = best;
    let (a, b) = (sub(&pts[i], &pts[0]), sub(&pts[j], &pts[0]));
    let (aa, ab, bb) = (dot(&a, &a), dot(&a, &b), dot(&b, &b));
    let det = (aa * bb - ab * ab).max(1e-300);
    let at = |k: usize| uv.get(k).map_or([0.0; 2], |x| x.map(|x| x as f64));
    let grad = |c: usize| {
        let (da, db) = (at(i)[c] - at(0)[c], at(j)[c] - at(0)[c]);
        let (x, y) = ((da * bb - db * ab) / det, (db * aa - da * ab) / det);
        [0, 1, 2].map(|k| x * a[k] + y * b[k])
    };
    Face { n, d: plane[3], edges, p0: pts[0], uv0: at(0), gu: grad(0), gv: grad(1) }
}

/// Looks at the file from every one of `eyes`, `size` x `size` pixels each.
pub fn look(m: &Model, t: &Traversal, l: &Look, size: usize, threads: usize) -> Vec<(View, Picture)> {
    let w = World::new(m, t.plane_d_sign);
    let used: Vec<usize> = (0..w.pts.len()).filter(|&p| w.poly_sub[p] != usize::MAX).collect();
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for x in used.iter().flat_map(|&p| &w.pts[p]) {
        for k in 0..3 {
            lo[k] = lo[k].min(x[k]);
            hi[k] = hi[k].max(x[k]);
        }
    }
    let tol = 0.001 * dot(&sub(&hi, &lo), &sub(&hi, &lo)).sqrt();
    let faces: Vec<Option<Face>> = (0..w.pts.len())
        .map(|p| {
            let (a, b) = (m.poly_loop_start[p] as usize, m.poly_loop_start[p + 1] as usize);
            (w.poly_sub[p] != usize::MAX).then(|| face(&w.pts[p], &w.plane[p], l.uv.get(a..b).unwrap_or(&[])))
        })
        .collect();
    let views = eyes(&lo, &hi);
    let one = |v: usize| {
        let (set, eye, target, zoom) = views[v];
        let mut rank = vec![0u32; faces.len()];
        for (k, p) in crate::raster::draw_order(m, t, eye).into_iter().enumerate() {
            rank[p as usize] = k as u32 + 1;
        }
        let fwd = unit(&sub(&target, &eye));
        let right = unit(&cross(&fwd, &if fwd[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] }));
        let up = cross(&right, &fwd);
        // per pixel: nearest solid face, last painted solid face, each with its depth
        let mut near = vec![(f64::MAX, u32::MAX); size * size];
        let mut last = vec![(0u32, f64::MAX, u32::MAX); size * size];
        for (p, f) in faces.iter().enumerate() {
            let Some(f) = f else { continue };
            let away = dot(&f.n, &eye) + f.d;
            if away <= 0.0 || rank[p] == 0 {
                continue;
            }
            // the box of the corners on the screen; all of it if one is beside or behind the eye
            let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for q in &w.pts[p] {
                let r = sub(q, &eye);
                let z = dot(&r, &fwd);
                if z < 10.0 * tol {
                    (x0, x1, y0, y1) = (-1.0, 1.0, -1.0, 1.0);
                    break;
                }
                let (x, y) = (dot(&r, &right) / z / zoom, dot(&r, &up) / z / zoom);
                (x0, x1, y0, y1) = (x0.min(x), x1.max(x), y0.min(y), y1.max(y));
            }
            let cell = |x: f64| ((x.clamp(-1.0, 1.0) + 1.0) * 0.5 * size as f64) as usize;
            let mask = l.masks.get(l.material.get(p).copied().unwrap_or(u32::MAX) as usize).and_then(|m| m.as_ref());
            for py in cell(-y1)..(cell(-y0) + 1).min(size) {
                for px in cell(x0)..(cell(x1) + 1).min(size) {
                    let (sx, sy) = (zoom * ((2 * px + 1) as f64 / size as f64 - 1.0), -zoom * ((2 * py + 1) as f64 / size as f64 - 1.0));
                    let ray = [0, 1, 2].map(|k| fwd[k] + sx * right[k] + sy * up[k]);
                    let along = -dot(&f.n, &ray);
                    if along <= 1e-12 {
                        continue;
                    }
                    let z = away / along;
                    let hit = [0, 1, 2].map(|k| eye[k] + z * ray[k]);
                    if !f.edges.iter().all(|(c, inward)| dot(inward, &sub(&hit, c)) >= 0.0) {
                        continue;
                    }
                    if let Some(mask) = mask {
                        let q = sub(&hit, &f.p0);
                        let texel = |x: f64, n: usize| (((x - x.floor()) * n as f64) as usize).min(n - 1);
                        let (u, v) = (f.uv0[0] + dot(&f.gu, &q), f.uv0[1] + dot(&f.gv, &q));
                        if mask.alpha[texel(v, mask.h) * mask.w + texel(u, mask.w)] < 128 {
                            continue;
                        }
                    }
                    let i = py * size + px;
                    if z < near[i].0 {
                        near[i] = (z, p as u32);
                    }
                    if rank[p] > last[i].0 {
                        last[i] = (rank[p], z, p as u32);
                    }
                }
            }
        }
        let bad: Vec<bool> = (0..size * size).map(|i| near[i].1 != u32::MAX && last[i].1 - near[i].0 > tol).collect();
        let covered = near.iter().filter(|x| x.1 != u32::MAX).count();
        let share = |n: usize| 100.0 * n as f64 / covered.max(1) as f64;
        let mat = |p: u32| l.material.get(p as usize).copied().unwrap_or(0);
        let view = View {
            set,
            covered: 100.0 * covered as f64 / (size * size) as f64,
            wrong: share(bad.iter().filter(|b| **b).count()),
            material: share((0..size * size).filter(|&i| bad[i] && mat(near[i].1) != mat(last[i].2)).count()),
            patch: share(largest(&bad, size)),
        };
        (view, Picture { shown: last.iter().map(|x| x.2).collect(), right: near.iter().map(|x| x.1).collect() })
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        loop {
            let v = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if v >= views.len() {
                return done;
            }
            done.push((v, one(v)));
        }
    };
    let mut all: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads.max(1)).map(|_| s.spawn(worker)).collect();
        handles.into_iter().flat_map(|h| h.join().expect("view")).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// The size of the largest patch of set pixels that touch at their sides.
fn largest(bad: &[bool], size: usize) -> usize {
    let (mut left, mut best) = (bad.to_vec(), 0);
    for start in 0..bad.len() {
        if !left[start] {
            continue;
        }
        let (mut stack, mut n) = (vec![start], 0);
        left[start] = false;
        while let Some(i) = stack.pop() {
            n += 1;
            let (x, y) = (i % size, i / size);
            for (ok, j) in [(x > 0, i.wrapping_sub(1)), (x + 1 < size, i + 1), (y > 0, i.wrapping_sub(size)), (y + 1 < size, i + size)] {
                if ok && left[j] {
                    left[j] = false;
                    stack.push(j);
                }
            }
        }
        best = best.max(n);
    }
    best
}
