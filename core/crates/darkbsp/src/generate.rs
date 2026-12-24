//! Seeded model generators for stress tests and the benchmark (core.md section 7). Every
//! polygon is translucent and has its own vertices; one subobject.

use crate::model_json::OwnedMesh;
use crate::strategy::Rng;

/// Uniform in [-1, 1).
fn signed(rng: &mut Rng) -> f64 {
    2.0 * rng.unit() - 1.0
}

fn unit3(rng: &mut Rng) -> [f64; 3] {
    loop {
        let v = [signed(rng), signed(rng), signed(rng)];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 0.1 && l <= 1.0 {
            return v.map(|x| x / l);
        }
    }
}

fn point(c: [f64; 3], terms: &[(f64, [f64; 3])]) -> [f32; 3] {
    [0, 1, 2].map(|k| (c[k] + terms.iter().map(|(s, v)| s * v[k]).sum::<f64>()) as f32)
}

/// `n` random triangles in a cube of side 2, each up to about 0.8 across.
pub fn soup(n: usize, seed: u64) -> OwnedMesh {
    let mut rng = Rng(seed);
    let polys: Vec<Vec<[f32; 3]>> = (0..n)
        .map(|_| {
            let c = [signed(&mut rng), signed(&mut rng), signed(&mut rng)];
            (0..3).map(|_| point(c, &[(0.4, [signed(&mut rng), signed(&mut rng), signed(&mut rng)])])).collect()
        })
        .collect();
    OwnedMesh::from_polygons(&polys, &[])
}

/// `n` square cards of side 1 with random orientation, centres in a cube of side 1.4: a dense
/// foliage cluster in which most cards cross several others.
pub fn cards(n: usize, seed: u64) -> OwnedMesh {
    let mut rng = Rng(seed);
    let polys: Vec<Vec<[f32; 3]>> = (0..n)
        .map(|_| {
            let c = [0.7 * signed(&mut rng), 0.7 * signed(&mut rng), 0.7 * signed(&mut rng)];
            let (u, w) = (unit3(&mut rng), unit3(&mut rng));
            // v: a unit vector at a right angle to u
            let d = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
            let v = [0, 1, 2].map(|k| w[k] - d * u[k]);
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
            let v = v.map(|x| x / l);
            [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].iter().map(|&(a, b)| point(c, &[(a, u), (b, v)])).collect()
        })
        .collect();
    OwnedMesh::from_polygons(&polys, &[])
}

/// `n` upright panes around the z axis, each turned 30 degrees out of the circle so that it
/// passes in front of the next one: an overlap cycle that no single list can order.
pub fn ring(n: usize) -> OwnedMesh {
    let polys: Vec<Vec<[f32; 3]>> = (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            let (c, t) = ([a.cos(), a.sin(), 0.0], a + std::f64::consts::FRAC_PI_2 + std::f64::consts::FRAC_PI_6);
            let (d, up) = ([t.cos(), t.sin(), 0.0], [0.0, 0.0, 1.0]);
            [(-0.6, -0.5), (0.6, -0.5), (0.6, 0.5), (-0.6, 0.5)].iter().map(|&(x, z)| point(c, &[(x, d), (z, up)])).collect()
        })
        .collect();
    OwnedMesh::from_polygons(&polys, &[])
}
