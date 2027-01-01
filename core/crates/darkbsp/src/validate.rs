//! Input checks. `check_input` rejects malformed buffers and options (an `InputError`).
//! `validate` judges the geometry and reports it with the codes of core.md 3.3; the
//! pure-Python stub (`core/python/darkbsp/_stub.py`) does the same arithmetic in the same order.

use crate::geom::{V3, dot, len, sub};
use crate::{InputError, MAX_PLANAR_TOL, Mesh, OnPlane, Options};

pub fn check_input(m: &Mesh, o: &Options) -> Result<(), InputError> {
    let err = |s: String| Err(InputError(s));
    let (p, v, l, s) = (m.poly_flags.len(), m.vertices.len(), m.loop_vertex.len(), m.subobjects.len());
    if m.poly_loop_start.len() != p + 1 || m.poly_subobject.len() != p {
        return err(format!("poly_loop_start needs P + 1 = {} items and poly_subobject P = {p}", p + 1));
    }
    if m.poly_planes.is_some_and(|pl| pl.len() != p) {
        return err(format!("poly_planes needs P = {p} planes"));
    }
    if m.split_planes.len() != m.split_subobject.len() || m.split_subobject.iter().any(|&i| i as usize >= s) {
        return err("split_subobject needs the index of an existing subobject for each of the split_planes".into());
    }
    let unit = |p: &[f32; 4]| (len(&[p[0] as f64, p[1] as f64, p[2] as f64]) - 1.0).abs() <= 1e-3;
    if m.split_planes.iter().any(|p| !p.iter().all(|x| x.is_finite()) || !unit(p)) {
        return err("split_planes: not a finite plane with a unit normal".into());
    }
    let ls = m.poly_loop_start;
    if ls[0] != 0 || ls[p] as usize != l || ls.windows(2).any(|w| w[0] > w[1]) {
        return err("poly_loop_start must rise from 0 to the loop count".into());
    }
    if m.loop_vertex.iter().any(|&i| i as usize >= v) {
        return err("loop_vertex index out of range".into());
    }
    if m.poly_subobject.iter().any(|&i| i as usize >= s) {
        return err("poly_subobject index out of range".into());
    }
    for (i, sub) in m.subobjects.iter().enumerate() {
        if sub.parent < -1 || sub.parent >= i as i32 {
            return err(format!("subobject {i} has parent {}; a parent must come first", sub.parent));
        }
        if sub.motion > 2 {
            return err(format!("subobject {i} has motion {} (0 none, 1 rotate, 2 slide)", sub.motion));
        }
        if sub.basis.iter().flatten().chain(&sub.range).any(|x| !x.is_finite()) {
            return err(format!("subobject {i}: basis or range is not finite"));
        }
    }
    if !(0.0..=MAX_PLANAR_TOL).contains(&o.planar_tol) {
        return err(format!("planar_tol {} (0 to {MAX_PLANAR_TOL})", o.planar_tol));
    }
    if !(o.epsilon.is_finite() && o.epsilon >= 0.0) {
        return err(format!("epsilon {}", o.epsilon));
    }
    if o.traversal.plane_d_sign.abs() != 1 {
        return err(format!("traversal.plane_d_sign {}", o.traversal.plane_d_sign));
    }
    if o.traversal.on_plane != OnPlane::FacingChild {
        return err("traversal.on_plane is only read by the checker; the builder needs facing_child".into());
    }
    Ok(())
}

/// The most corners a written polygon may have. The format allows 255, but DromEd (NewDark 1.27)
/// crashes on 128 and draws 64 (2026-12-29; nothing between was tried).
pub const MAX_CORNERS: usize = 64;

pub const ERROR_ORDER: [&str; 6] =
    ["NON_FINITE", "DEGENERATE", "TOO_MANY_CORNERS", "NOT_PLANAR", "PLANE_MISMATCH", "NOT_CONVEX"];

pub struct Validation {
    /// The plane used per input polygon (given, or Newell rounded to f32). Zero if rejected.
    pub planes: Vec<[f32; 4]>,
    /// Off-plane distance per input polygon.
    pub dev: Vec<f64>,
    /// Thick-plane half-width per subobject.
    pub eps: Vec<f64>,
    /// Largest side of each subobject's bounding box, what `params.graze` is a share of.
    pub size: Vec<f64>,
    /// (code, polygon ids) in `ERROR_ORDER`, only codes that occurred.
    pub errors: Vec<(&'static str, Vec<u32>)>,
    pub off_plane: Vec<u32>,
    pub max_dev: f64,
}

fn poly_check(pts: &[V3], plane: Option<[f32; 4]>, eps: f64, planar_tol: f64) -> Result<(f64, [f32; 4]), &'static str> {
    let n = pts.len();
    if n < 3 {
        return Err("DEGENERATE");
    }
    if n > MAX_CORNERS {
        return Err("TOO_MANY_CORNERS");
    }
    if pts.iter().flatten().any(|c| !c.is_finite()) || plane.is_some_and(|p| p.iter().any(|c| !c.is_finite())) {
        return Err("NON_FINITE");
    }
    let mut distinct: Vec<&V3> = Vec::new();
    for p in pts {
        if distinct.len() < 3 && !distinct.contains(&p) {
            distinct.push(p);
        }
    }
    if distinct.len() < 3 || (0..n).any(|i| pts[(i + n - 1) % n] == pts[i]) {
        return Err("DEGENERATE");
    }
    let (mut nx, mut ny, mut nz) = (0.0f64, 0.0f64, 0.0f64);
    let (mut cx, mut cy, mut cz) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
        cx += a[0];
        cy += a[1];
        cz += a[2];
    }
    let ln = len(&[nx, ny, nz]);
    let mut diam = 0.0f64;
    for i in 0..n {
        for j in 0..i {
            diam = diam.max(len(&sub(&pts[i], &pts[j])));
        }
    }
    if ln <= 1e-6 * diam * diam {
        return Err("DEGENERATE");
    }
    let un = [nx / ln, ny / ln, nz / ln];
    let c = [cx / n as f64, cy / n as f64, cz / n as f64];
    let own_dev = pts.iter().map(|p| dot(&un, &sub(p, &c)).abs()).fold(0.0, f64::max);
    let pl: [f32; 4] = match plane {
        None => [un[0] as f32, un[1] as f32, un[2] as f32, (-dot(&un, &c)) as f32],
        Some(pl) => {
            let nn = [pl[0] as f64, pl[1] as f64, pl[2] as f64];
            if (len(&nn) - 1.0).abs() > 1e-3 || dot(&nn, &un) <= 0.0 {
                return Err("PLANE_MISMATCH");
            }
            pl
        }
    };
    let pn = [pl[0] as f64, pl[1] as f64, pl[2] as f64];
    let dev = pts.iter().map(|p| (dot(&pn, p) + pl[3] as f64).abs()).fold(0.0, f64::max);
    let tol = eps.max(planar_tol * diam);
    if dev > tol {
        return Err(if plane.is_some() && own_dev <= tol { "PLANE_MISMATCH" } else { "NOT_PLANAR" });
    }
    let ec = eps.max(1e-6 * diam);
    for i in 0..n {
        let a = pts[i];
        let e = sub(&pts[(i + 1) % n], &a);
        let lim = -ec * len(&e);
        for q in pts {
            let w = sub(q, &a);
            let cr = (e[1] * w[2] - e[2] * w[1]) * pn[0] + (e[2] * w[0] - e[0] * w[2]) * pn[1] + (e[0] * w[1] - e[1] * w[0]) * pn[2];
            if cr < lim {
                return Err("NOT_CONVEX");
            }
        }
    }
    Ok((dev, pl))
}

/// Thick-plane half-width per subobject (core.md section 8): the option if set, else
/// max(1e-5 * bounding radius, 4 f32 ulps at the largest coordinate). The option is raised to
/// those 4 ulps too: cut corners are rounded to f32, and with a thinner plane a piece still
/// straddles the plane it was cut by, which then cuts it again without end. With it the largest
/// side of the subobject's bounding box.
fn subobject_eps(m: &Mesh, by_sub: &[Vec<u32>], epsilon: f64) -> (Vec<f64>, Vec<f64>) {
    by_sub
        .iter()
        .map(|polys| {
            let (mut lo, mut hi, mut big, mut any) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], 0.0f64, false);
            for &p in polys {
                for i in m.poly_loop_start[p as usize]..m.poly_loop_start[p as usize + 1] {
                    for k in 0..3 {
                        let x = m.vertices[m.loop_vertex[i as usize] as usize][k] as f64;
                        if x.is_finite() {
                            lo[k] = lo[k].min(x);
                            hi[k] = hi[k].max(x);
                            big = big.max(x.abs());
                            any = true;
                        }
                    }
                }
            }
            let sides = [0, 1, 2].map(|k| (hi[k] - lo[k]).max(0.0));
            let eps = if epsilon > 0.0 {
                epsilon.max(4.8e-7 * big)
            } else if !any {
                0.0
            } else {
                (1e-5 * (0.5 * len(&sides))).max(4.8e-7 * big)
            };
            (eps, sides.into_iter().fold(0.0, f64::max))
        })
        .unzip()
}

pub fn validate(m: &Mesh, by_sub: &[Vec<u32>], o: &Options) -> Validation {
    let p_count = m.poly_flags.len();
    let (eps, size) = subobject_eps(m, by_sub, o.epsilon);
    let mut out = Validation {
        planes: vec![[0.0; 4]; p_count],
        dev: vec![0.0; p_count],
        eps,
        size,
        errors: Vec::new(),
        off_plane: Vec::new(),
        max_dev: 0.0,
    };
    let mut found: Vec<Vec<u32>> = vec![Vec::new(); ERROR_ORDER.len()];
    for (s, polys) in by_sub.iter().enumerate() {
        for &p in polys {
            let (a, b) = (m.poly_loop_start[p as usize] as usize, m.poly_loop_start[p as usize + 1] as usize);
            let pts: Vec<V3> = m.loop_vertex[a..b].iter().map(|&v| m.vertices[v as usize].map(|x| x as f64)).collect();
            match poly_check(&pts, m.poly_planes.map(|pl| pl[p as usize]), out.eps[s], o.planar_tol) {
                Err(code) => found[ERROR_ORDER.iter().position(|&c| c == code).unwrap()].push(p),
                Ok((dev, pl)) => {
                    out.planes[p as usize] = pl;
                    out.dev[p as usize] = dev;
                    if dev > out.eps[s] {
                        out.off_plane.push(p);
                        out.max_dev = out.max_dev.max(dev);
                    }
                }
            }
        }
    }
    out.off_plane.sort_unstable();
    for (code, mut polys) in ERROR_ORDER.into_iter().zip(found) {
        if !polys.is_empty() {
            polys.sort_unstable();
            out.errors.push((code, polys));
        }
    }
    out
}
