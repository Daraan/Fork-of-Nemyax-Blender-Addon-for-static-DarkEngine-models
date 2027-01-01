//! Loader for session A's test models (`tests/models/*.json`, schema `dark-bin-test-model/1`)
//! and an owned mesh for tests, the CLI and the benchmark. Mapping as in core.md 3.4.

use serde_json::Value;

use crate::{FLAG_TRANSLUCENT, Mesh, Subobject};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OwnedMesh {
    pub vertices: Vec<[f32; 3]>,
    pub poly_loop_start: Vec<u32>,
    pub loop_vertex: Vec<u32>,
    pub poly_flags: Vec<u8>,
    pub poly_subobject: Vec<u32>,
    pub subobjects: Vec<Subobject>,
    pub poly_planes: Option<Vec<[f32; 4]>>,
    pub split_planes: Vec<[f32; 4]>,
    pub split_subobject: Vec<u32>,
}

impl OwnedMesh {
    pub fn as_mesh(&self) -> Mesh<'_> {
        Mesh {
            vertices: &self.vertices,
            poly_loop_start: &self.poly_loop_start,
            loop_vertex: &self.loop_vertex,
            poly_flags: &self.poly_flags,
            poly_subobject: &self.poly_subobject,
            subobjects: &self.subobjects,
            poly_planes: self.poly_planes.as_deref(),
            split_planes: &self.split_planes,
            split_subobject: &self.split_subobject,
        }
    }

    /// One subobject from corner lists; every polygon gets its own vertices.
    pub fn from_polygons(polys: &[Vec<[f32; 3]>], flags: &[u8]) -> OwnedMesh {
        let mut m = OwnedMesh { poly_loop_start: vec![0], ..Default::default() };
        for (i, p) in polys.iter().enumerate() {
            for c in p {
                m.loop_vertex.push(m.vertices.len() as u32);
                m.vertices.push(*c);
            }
            m.poly_loop_start.push(m.loop_vertex.len() as u32);
            m.poly_flags.push(flags.get(i).copied().unwrap_or(FLAG_TRANSLUCENT));
            m.poly_subobject.push(0);
        }
        m.subobjects.push(Subobject::fixed(-1, [0.0, 0.0, 0.0, 1.0], [0.0; 3]));
        m
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<OwnedMesh, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        OwnedMesh::from_json_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_json_str(text: &str) -> Result<OwnedMesh, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let f = |x: &Value| x.as_f64().map(|x| x as f32).ok_or("number expected");
        let mats = v["materials"].as_array().ok_or("materials missing")?;
        let subs = v["subobjects"].as_array().ok_or("subobjects missing")?;
        let mut m = OwnedMesh { poly_loop_start: vec![0], ..Default::default() };
        for (s, sub) in subs.iter().enumerate() {
            let base = m.vertices.len() as u32;
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for p in sub["vertices"].as_array().ok_or("vertices missing")? {
                let c = [f(&p[0])?, f(&p[1])?, f(&p[2])?];
                for k in 0..3 {
                    lo[k] = lo[k].min(c[k]);
                    hi[k] = hi[k].max(c[k]);
                }
                m.vertices.push(c);
            }
            for p in sub["polygons"].as_array().ok_or("polygons missing")? {
                for i in p["v"].as_array().ok_or("polygon without v")? {
                    m.loop_vertex.push(base + i.as_u64().ok_or("vertex index expected")? as u32);
                }
                m.poly_loop_start.push(m.loop_vertex.len() as u32);
                let mat = p["mat"].as_u64().unwrap_or(0) as usize;
                let transparent = mats.get(mat).and_then(|x| x["transparent"].as_bool()).unwrap_or(false);
                m.poly_flags.push(if transparent { FLAG_TRANSLUCENT } else { 0 });
                m.poly_subobject.push(s as u32);
            }
            let has = lo[0] <= hi[0];
            let centre = if has { [0, 1, 2].map(|k| (lo[k] + hi[k]) / 2.0) } else { [0.0; 3] };
            let r = if has { 0.5 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt() } else { 0.0 };
            let (mat, motion) = (&sub["matrix"], &sub["motion"]);
            let mut basis = [[0.0f32; 3]; 3];
            for (i, row) in basis.iter_mut().enumerate() {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = f(&mat[i][j])?;
                }
            }
            m.subobjects.push(Subobject {
                parent: sub["parent"].as_i64().map(|p| p as i32).unwrap_or(-1),
                sphere: [centre[0], centre[1], centre[2], r],
                anchor: [f(&mat[0][3])?, f(&mat[1][3])?, f(&mat[2][3])?],
                basis,
                motion: match motion["type"].as_str() {
                    Some("rotate") => 1,
                    Some("slide") => 2,
                    _ => 0,
                },
                range: [motion["min"].as_f64().unwrap_or(0.0) as f32, motion["max"].as_f64().unwrap_or(0.0) as f32],
            });
        }
        Ok(m)
    }
}
