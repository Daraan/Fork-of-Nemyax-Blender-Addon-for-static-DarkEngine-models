//! Python binding (core.md 3.2): little-endian bytes in, bytes out, options and report as
//! JSON. The package `darkbsp` (core/python) wraps this in dataclasses and memoryviews.
//!
//! The ordering self-check runs here, not inside `darkbsp::build`, so that the builder and
//! the checker (`order_check`) never depend on each other.

use darkbsp::{EyeFrontFirst, FLAG_TRANSLUCENT, ListOrder, Mesh, Options, Output, StrategyName, Subobject};
use order_check::{Model, NO_POLY, Traversal, certify};
use serde_json::{Value, json};

fn err(msg: String) -> String {
    format!("darkbsp: {msg}")
}

fn words<const N: usize>(name: &str, b: &[u8]) -> Result<Vec<[[u8; 4]; N]>, String> {
    if b.len() % (4 * N) != 0 {
        return Err(err(format!("{name}: {} bytes is not a multiple of {}", b.len(), 4 * N)));
    }
    Ok(b.chunks_exact(4 * N).map(|c| std::array::from_fn(|i| [c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]])).collect())
}

fn floats<const N: usize>(name: &str, b: &[u8]) -> Result<Vec<[f32; N]>, String> {
    Ok(words::<N>(name, b)?.into_iter().map(|w| w.map(f32::from_le_bytes)).collect())
}

fn ints(name: &str, b: &[u8]) -> Result<Vec<u32>, String> {
    Ok(words::<1>(name, b)?.into_iter().map(|w| u32::from_le_bytes(w[0])).collect())
}

/// Runs the static certificate on a built result and writes its verdict into the report.
fn self_check(mesh: &Mesh, o: &Options, out: &mut Output) {
    let t0 = std::time::Instant::now();
    let vertices: Vec<[f32; 3]> = mesh.vertices.iter().chain(&out.new_vertices).copied().collect();
    let poly_plane: Vec<[f32; 4]> = out.poly_source.iter().map(|&s| out.input_planes[s as usize]).collect();
    let translucent: Vec<bool> = out.poly_source.iter().map(|&s| mesh.poly_flags[s as usize] & FLAG_TRANSLUCENT != 0).collect();
    let t = &o.traversal;
    let v = certify(
        &Model {
            vertices: &vertices,
            poly_loop_start: &out.poly_loop_start,
            loop_vertex: &out.loop_vertex,
            poly_plane: &poly_plane,
            poly_translucent: &translucent,
            node_type: &out.node_type,
            node_a: &out.node_a,
            node_b: &out.node_b,
            node_plane: &out.node_plane,
            node_list_start: &out.node_list_start,
            node_list: &out.node_list,
            node_before: &out.node_before,
            subobj_node: &out.subobj_node,
        },
        &Traversal {
            plane_d_sign: t.plane_d_sign,
            eye_front_first_behind: t.eye_front_first == EyeFrontFirst::Behind,
            list_reverse: t.list_order == ListOrder::Reverse,
            zbuffer_opaque: t.zbuffer_opaque(o.mode),
            epsilon: o.epsilon,
        },
    );
    let r = &mut out.report;
    r["self_check"] = json!({ "relative_to": t.name, "hard": v.hard_total, "epsilon_band": v.band, "structure": v.structure });
    r["timing_ms"]["check"] = json!(t0.elapsed().as_secs_f64() * 1000.0);
    if !v.ok() {
        // input polygon ids of the listed violations, so the wrapper can select the faces
        let mut polys: Vec<u32> = v.hard.iter().flat_map(|&(i, j)| [i, j]).filter(|&q| q != NO_POLY).map(|q| out.poly_source[q as usize]).collect();
        polys.sort_unstable();
        polys.dedup();
        let msg = format!("{} ordering violation(s), {} structure error(s) under traversal {}", v.hard_total, v.structure.len(), t.name);
        r["errors"].as_array_mut().unwrap().push(json!({ "code": "SELF_CHECK_FAILED", "polys": polys, "msg": msg }));
        r["ok"] = Value::Bool(false);
    }
    if v.band > 0 {
        let msg = format!("{} pair(s) are ordered only up to the warp of their faces", v.band);
        r["warnings"].as_array_mut().unwrap().push(json!({ "code": "EPSILON_BAND", "polys": [], "msg": msg }));
    }
}

/// The whole call without Python: parse, build, self-check. Errors become ValueError.
#[allow(clippy::too_many_arguments)]
fn run(vertices: &[u8], poly_loop_start: &[u8], loop_vertex: &[u8], poly_flags: &[u8], poly_subobject: &[u8],
       subobj_parent: &[u8], subobj_sphere: &[u8], subobj_anchor: &[u8], poly_planes: Option<&[u8]>, options_json: &str)
       -> Result<Output, String> {
    let o: Options = serde_json::from_str(options_json).map_err(|e| err(format!("options: {e}")))?;
    let vertices = floats::<3>("vertices", vertices)?;
    let (poly_loop_start, loop_vertex) = (ints("poly_loop_start", poly_loop_start)?, ints("loop_vertex", loop_vertex)?);
    let poly_subobject = ints("poly_subobject", poly_subobject)?;
    let (parent, sphere, anchor) = (ints("subobj_parent", subobj_parent)?, floats::<4>("subobj_sphere", subobj_sphere)?, floats::<3>("subobj_anchor", subobj_anchor)?);
    if sphere.len() != parent.len() || anchor.len() != parent.len() {
        return Err(err("subobj_sphere and subobj_anchor need one entry per subobject".into()));
    }
    let subobjects: Vec<Subobject> = (0..parent.len()).map(|s| Subobject { parent: parent[s] as i32, sphere: sphere[s], anchor: anchor[s] }).collect();
    let planes = poly_planes.map(|b| floats::<4>("poly_planes", b)).transpose()?;
    let mesh = Mesh {
        vertices: &vertices,
        poly_loop_start: &poly_loop_start,
        loop_vertex: &loop_vertex,
        poly_flags,
        poly_subobject: &poly_subobject,
        subobjects: &subobjects,
        poly_planes: planes.as_deref(),
    };
    let mut out = darkbsp::build(&mesh, &o).map_err(|e| e.to_string())?;
    // strategy "none" asks for no ordering, so there is nothing to certify
    if o.self_check && o.strategy != StrategyName::None && out.report["built"] == true {
        self_check(&mesh, &o, &mut out);
    }
    Ok(out)
}

fn le<T: Copy, const W: usize>(items: &[T], f: impl Fn(T) -> [u8; W]) -> Vec<u8> {
    items.iter().flat_map(|&x| f(x)).collect()
}

#[pyo3::pymodule]
mod _native {
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict};

    use super::le;

    #[pyfunction]
    fn version() -> &'static str {
        darkbsp::VERSION
    }

    /// build(vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent,
    ///       subobj_sphere, subobj_anchor, poly_planes, options_json, /) -> dict[str, bytes | str]
    #[pyfunction]
    #[pyo3(signature = (vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent, subobj_sphere, subobj_anchor, poly_planes, options_json, /))]
    #[allow(clippy::too_many_arguments)]
    fn build<'py>(py: Python<'py>, vertices: &[u8], poly_loop_start: &[u8], loop_vertex: &[u8], poly_flags: &[u8],
                  poly_subobject: &[u8], subobj_parent: &[u8], subobj_sphere: &[u8], subobj_anchor: &[u8],
                  poly_planes: Option<&[u8]>, options_json: &str) -> PyResult<Bound<'py, PyDict>> {
        let out = py
            .detach(|| super::run(vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent, subobj_sphere, subobj_anchor, poly_planes, options_json))
            .map_err(PyValueError::new_err)?;
        let d = PyDict::new(py);
        let put = |k: &str, b: Vec<u8>| d.set_item(k, PyBytes::new(py, &b));
        let f = |x: f32| x.to_le_bytes();
        let u = |x: u32| x.to_le_bytes();
        let i = |x: i32| x.to_le_bytes();
        put("new_vertices", le(out.new_vertices.as_flattened(), f))?;
        put("new_vert_src", le(out.new_vert_src.as_flattened(), u))?;
        put("new_vert_t", le(&out.new_vert_t, f))?;
        put("new_vert_subobject", le(&out.new_vert_subobject, u))?;
        put("poly_loop_start", le(&out.poly_loop_start, u))?;
        put("loop_vertex", le(&out.loop_vertex, u))?;
        put("loop_corner", le(&out.loop_corner, u))?;
        put("poly_source", le(&out.poly_source, u))?;
        put("poly_offset", le(&out.poly_offset, u))?;
        put("corner_src", le(out.corner_src.as_flattened(), u))?;
        put("corner_t", le(&out.corner_t, f))?;
        put("node_type", out.node_type.clone())?;
        put("node_offset", le(&out.node_offset, u))?;
        put("node_a", le(&out.node_a, i))?;
        put("node_b", le(&out.node_b, i))?;
        put("node_plane", le(out.node_plane.as_flattened(), f))?;
        put("node_plane_poly", le(&out.node_plane_poly, i))?;
        put("node_sphere", le(out.node_sphere.as_flattened(), f))?;
        put("node_list_start", le(&out.node_list_start, u))?;
        put("node_list", le(&out.node_list, u))?;
        put("node_before", le(&out.node_before, u))?;
        put("subobj_node", le(&out.subobj_node, u))?;
        d.set_item("report", out.report.to_string())?;
        Ok(d)
    }
}
