//! Python binding (core.md 3.2): little-endian bytes in, bytes out, options and report as
//! JSON. The package `darkbsp` (core/python) wraps this in dataclasses and memoryviews.
//!
//! The ordering self-check runs here, not inside `darkbsp::build`, so that the builder and
//! the checker (`order_check`) never depend on each other.

mod mtl;

use std::sync::Arc;

use darkbsp::control::Control;
use darkbsp::{EyeFrontFirst, FLAG_TRANSLUCENT, ListOrder, Mesh, Options, Output, StrategyName, Subobject};
use order_check::{Model, NO_POLY, Traversal, certify, certify_flat};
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
    let (subobj_parent, subobj_matrix) = mesh.placement();
    let model = Model {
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
        subobj_parent: &subobj_parent,
        subobj_matrix: &subobj_matrix,
    };
    let traversal = Traversal {
        plane_d_sign: t.plane_d_sign,
        eye_front_first_behind: t.eye_front_first == EyeFrontFirst::Behind,
        list_reverse: t.list_order == ListOrder::Reverse,
        zbuffer_opaque: t.zbuffer_opaque(o.mode),
        epsilon: o.epsilon,
        warp_band: o.warp_band(),
        graze: out.report["graze"].as_f64().unwrap_or(0.0),
    };
    let v = certify(&model, &traversal);
    // The grazing limit is an allowance too (core.md 8.1): a second pass without it names the
    // pairs that only it lets through. The warp band below is measured from that pass, so that
    // a pair which both excuse is counted there.
    let strict = Traversal { graze: 0.0, ..traversal.clone() };
    let exact = (traversal.graze > 0.0).then(|| certify(&model, &strict));
    let (mut grazed_pairs, mut grazed_polys) = (0, Vec::new());
    if let Some(exact) = &exact {
        grazed_pairs = exact.wrong_total.saturating_sub(v.wrong_total);
        grazed_polys = exact.wrong_polys.iter().filter(|q| v.wrong_polys.binary_search(q).is_err()).map(|&q| out.poly_source[q as usize]).collect();
        grazed_polys.sort_unstable();
        grazed_polys.dedup();
    }
    // The band is an allowance, not a proof (core.md 8.1). With warp_band 1 a face that reaches
    // less than the band across a warped face's plane got no order against the faces beyond
    // it. With 0 only a warped face has a band, as wide as its own warp: it is ordered as if it
    // were flat on its plane. The second pass, with no allowance, names the pairs that can be
    // drawn wrong.
    let base = exact.as_ref().unwrap_or(&v);
    let (mut band_pairs, mut band_polys) = (0, Vec::new());
    if base.band > 0 {
        let flat = certify_flat(&model, &strict);
        band_pairs = flat.wrong_total.saturating_sub(base.wrong_total);
        band_polys = flat.wrong_polys.iter().filter(|q| base.wrong_polys.binary_search(q).is_err()).map(|&q| out.poly_source[q as usize]).collect();
        band_polys.sort_unstable();
        band_polys.dedup();
    }
    // A violation between two subobjects (a child against its parent's faces or against
    // another child, joints at rest) is a warning: such a file was written before without a
    // word, and a child that runs through a face has no right order at all. `hard` keeps its
    // meaning: violations inside a subobject.
    let within = v.hard_total - v.cross_total;
    let sub = |q: u32| mesh.poly_subobject[out.poly_source[q as usize] as usize];
    let across = |&(i, j): &(u32, u32)| j != NO_POLY && sub(i) != sub(j);
    // input polygon ids of the listed violations, so the wrapper can select the faces
    let sources = |want_across: bool| {
        let mut polys: Vec<u32> = v.hard.iter().filter(|p| across(p) == want_across).flat_map(|&(i, j)| [i, j]).filter(|&q| q != NO_POLY).map(|q| out.poly_source[q as usize]).collect();
        polys.sort_unstable();
        polys.dedup();
        polys
    };
    let (inside, between) = (sources(false), sources(true));
    let r = &mut out.report;
    r["self_check"] = json!({ "relative_to": t.name, "hard": within, "cross_subobject": v.cross_total, "epsilon_band": base.band, "structure": v.structure });
    r["timing_ms"]["check"] = json!(t0.elapsed().as_secs_f64() * 1000.0);
    // Under the relaxed cut rule a wrong pair is part of the deal, never an error. The count is
    // reported even if it is 0: without the entry a caller cannot tell "none" from "unknown".
    let relaxed = r["cut_rule"] == 1.0;
    if relaxed {
        let mut polys: Vec<u32> = v.wrong_polys.iter().map(|&q| out.poly_source[q as usize]).collect();
        polys.sort_unstable();
        polys.dedup();
        let q = out.poly_source.len();
        let msg = format!("{} of {} pairs of written faces may be drawn in the wrong order, seen from some side (a face was cut only where it really crosses another)", v.wrong_total, q * q.saturating_sub(1) / 2);
        r["warnings"].as_array_mut().unwrap().push(json!({ "code": "ORDER_RELAXED", "pairs": v.wrong_total, "polys": polys, "msg": msg }));
    }
    // The strategy `visible` promises no exact order either. Its own number is what is seen.
    let visible = !r["visible"].is_null();
    if visible {
        let mut polys: Vec<u32> = v.wrong_polys.iter().map(|&q| out.poly_source[q as usize]).collect();
        polys.sort_unstable();
        polys.dedup();
        let msg = format!("{} cut(s); about {:.1} % of the model's pixels show the wrong face, {:.1} % in the worst of {} views (estimated)", r["counts"]["cuts"],
                          r["visible"]["wrong"].as_f64().unwrap_or(0.0), r["visible"]["worst"].as_f64().unwrap_or(0.0), darkbsp::visible::RATED);
        r["warnings"].as_array_mut().unwrap().push(json!({ "code": "ORDER_VISIBLE", "pairs": v.wrong_total, "polys": polys, "msg": msg }));
    }
    if (within > 0 && !relaxed && !visible) || !v.structure.is_empty() {
        let msg = format!("{within} ordering violation(s), {} structure error(s) under traversal {}", v.structure.len(), t.name);
        r["errors"].as_array_mut().unwrap().push(json!({ "code": "SELF_CHECK_FAILED", "polys": inside, "msg": msg }));
        r["ok"] = Value::Bool(false);
    }
    if v.cross_total > 0 {
        let msg = format!("{} pair(s) of faces in two subobjects are drawn in an order that is wrong from some side (joints at rest, traversal {})", v.cross_total, t.name);
        r["warnings"].as_array_mut().unwrap().push(json!({ "code": "SUBOBJECT_ORDER", "polys": between, "msg": msg }));
    }
    if grazed_pairs > 0 {
        let msg = format!("{grazed_pairs} pair(s) of faces may be drawn in the wrong order, seen from some side: a face that reaches only a little across a plane was not cut (params.graze {})", traversal.graze);
        r["warnings"].as_array_mut().unwrap().push(json!({ "code": "ORDER_GRAZED", "pairs": grazed_pairs, "polys": grazed_polys, "msg": msg }));
    }
    if base.band > 0 {
        // each wording is true for its rule only
        let own_warp_only = o.warp_band() == 0.0;
        let msg = match (band_pairs > 0, own_warp_only) {
            (true, false) => format!("{band_pairs} pair(s) of faces may be drawn in the wrong order, seen from some side: warped faces were kept, and the order is right only up to their warp"),
            (false, false) => format!("{} pair(s) are ordered only up to the warp of their faces", base.band),
            (true, true) => format!("{band_pairs} pair(s) of faces may be drawn in the wrong order, seen from some side: one face of each pair is warped, and a warped face is ordered as if it were flat on its plane"),
            (false, true) => format!("{} warped face(s) or fragment(s) are ordered as if they were flat on their plane", base.band),
        };
        r["warnings"].as_array_mut().unwrap().push(json!({ "code": "EPSILON_BAND", "polys": band_polys, "msg": msg }));
    }
}

/// The whole call without Python: parse, build, self-check. Errors become ValueError.
#[allow(clippy::too_many_arguments)]
fn run(vertices: &[u8], poly_loop_start: &[u8], loop_vertex: &[u8], poly_flags: &[u8], poly_subobject: &[u8],
       subobj_parent: &[u8], subobj_sphere: &[u8], subobj_anchor: &[u8], poly_planes: Option<&[u8]>,
       joints: [Option<&[u8]>; 3], split: [Option<&[u8]>; 2], options_json: &str, control: Arc<Control>)
       -> Result<Output, String> {
    let o: Options = serde_json::from_str(options_json).map_err(|e| err(format!("options: {e}")))?;
    let vertices = floats::<3>("vertices", vertices)?;
    let (poly_loop_start, loop_vertex) = (ints("poly_loop_start", poly_loop_start)?, ints("loop_vertex", loop_vertex)?);
    let poly_subobject = ints("poly_subobject", poly_subobject)?;
    let (parent, sphere, anchor) = (ints("subobj_parent", subobj_parent)?, floats::<4>("subobj_sphere", subobj_sphere)?, floats::<3>("subobj_anchor", subobj_anchor)?);
    if sphere.len() != parent.len() || anchor.len() != parent.len() {
        return Err(err("subobj_sphere and subobj_anchor need one entry per subobject".into()));
    }
    let mut subobjects: Vec<Subobject> = (0..parent.len()).map(|s| Subobject::fixed(parent[s] as i32, sphere[s], anchor[s])).collect();
    // subobj_basis, subobj_motion, subobj_range: all three or none
    if let [Some(basis), Some(motion), Some(range)] = joints {
        let (basis, range) = (floats::<9>("subobj_basis", basis)?, floats::<2>("subobj_range", range)?);
        if basis.len() != parent.len() || motion.len() != parent.len() || range.len() != parent.len() {
            return Err(err("subobj_basis, subobj_motion and subobj_range need one entry per subobject".into()));
        }
        for (s, sub) in subobjects.iter_mut().enumerate() {
            let b = basis[s];
            (sub.basis, sub.motion, sub.range) = ([[b[0], b[1], b[2]], [b[3], b[4], b[5]], [b[6], b[7], b[8]]], motion[s], range[s]);
        }
    } else if joints.iter().any(Option::is_some) {
        return Err(err("subobj_basis, subobj_motion and subobj_range come together".into()));
    }
    let planes = poly_planes.map(|b| floats::<4>("poly_planes", b)).transpose()?;
    let [split_planes, split_subobject] = split;
    let split_planes = split_planes.map(|b| floats::<4>("split_planes", b)).transpose()?.unwrap_or_default();
    let split_subobject = split_subobject.map(|b| ints("split_subobject", b)).transpose()?.unwrap_or_default();
    let mesh = Mesh {
        vertices: &vertices,
        poly_loop_start: &poly_loop_start,
        loop_vertex: &loop_vertex,
        poly_flags,
        poly_subobject: &poly_subobject,
        subobjects: &subobjects,
        poly_planes: planes.as_deref(),
        split_planes: &split_planes,
        split_subobject: &split_subobject,
    };
    let mut out = darkbsp::build_with(&mesh, &o, control).map_err(|e| e.to_string())?;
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
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Relaxed;
    use std::thread::JoinHandle;

    use darkbsp::Output;
    use darkbsp::control::{Cancelled, Control};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict};

    use super::le;

    #[pymodule_export]
    use super::mtl::module as mtl;

    #[pyfunction]
    fn version() -> &'static str {
        darkbsp::VERSION
    }

    /// build(vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent,
    ///       subobj_sphere, subobj_anchor, poly_planes, subobj_basis, subobj_motion, subobj_range,
    ///       split_planes, split_subobject, options_json, /) -> dict[str, bytes | str]
    #[pyfunction]
    #[pyo3(signature = (vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent, subobj_sphere, subobj_anchor, poly_planes, subobj_basis, subobj_motion, subobj_range, split_planes, split_subobject, options_json, /))]
    #[allow(clippy::too_many_arguments)]
    fn build<'py>(py: Python<'py>, vertices: &[u8], poly_loop_start: &[u8], loop_vertex: &[u8], poly_flags: &[u8],
                  poly_subobject: &[u8], subobj_parent: &[u8], subobj_sphere: &[u8], subobj_anchor: &[u8],
                  poly_planes: Option<&[u8]>, subobj_basis: Option<&[u8]>, subobj_motion: Option<&[u8]>, subobj_range: Option<&[u8]>,
                  split_planes: Option<&[u8]>, split_subobject: Option<&[u8]>, options_json: &str) -> PyResult<Bound<'py, PyDict>> {
        let out = py
            .detach(|| super::run(vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent, subobj_sphere, subobj_anchor, poly_planes, [subobj_basis, subobj_motion, subobj_range], [split_planes, split_subobject], options_json, Default::default()))
            .map_err(PyValueError::new_err)?;
        to_dict(py, out)
    }

    /// A build on a thread of its own. That thread never runs Python: Blender does not support
    /// Python threads beside its own code.
    #[pyclass]
    struct Job {
        control: Arc<Control>,
        thread: Option<JoinHandle<Result<Output, String>>>,
    }

    #[pymethods]
    impl Job {
        /// Share of the search's work limit used so far, 0 to 1.
        fn share(&self) -> f64 {
            self.control.share.load(Relaxed) as f64 / 1000.0
        }
        fn done(&self) -> bool {
            self.thread.as_ref().is_none_or(|t| t.is_finished())
        }
        fn cancel(&self) {
            self.control.cancel.store(true, Relaxed);
        }
        /// Waits for the build; what `build` returns. Once only. RuntimeError if cancelled.
        fn result<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let thread = self.thread.take().ok_or_else(|| PyRuntimeError::new_err("darkbsp: the result was taken already"))?;
            match py.detach(|| thread.join()) {
                Ok(out) => to_dict(py, out.map_err(PyValueError::new_err)?),
                Err(payload) if payload.is::<Cancelled>() => Err(PyRuntimeError::new_err("darkbsp: cancelled")),
                Err(_) => Err(PyRuntimeError::new_err("darkbsp: the build panicked, see the console")),
            }
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            self.cancel(); // nobody can take the result any more
        }
    }

    /// Like `build`, but returns a `Job` at once.
    #[pyfunction]
    #[pyo3(signature = (vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject, subobj_parent, subobj_sphere, subobj_anchor, poly_planes, subobj_basis, subobj_motion, subobj_range, split_planes, split_subobject, options_json, /))]
    #[allow(clippy::too_many_arguments)]
    fn start(vertices: Vec<u8>, poly_loop_start: Vec<u8>, loop_vertex: Vec<u8>, poly_flags: Vec<u8>, poly_subobject: Vec<u8>,
             subobj_parent: Vec<u8>, subobj_sphere: Vec<u8>, subobj_anchor: Vec<u8>, poly_planes: Option<Vec<u8>>,
             subobj_basis: Option<Vec<u8>>, subobj_motion: Option<Vec<u8>>, subobj_range: Option<Vec<u8>>,
             split_planes: Option<Vec<u8>>, split_subobject: Option<Vec<u8>>, options_json: String) -> Job {
        let control = Arc::new(Control::default());
        let inner = control.clone();
        let thread = std::thread::spawn(move || {
            super::run(&vertices, &poly_loop_start, &loop_vertex, &poly_flags, &poly_subobject, &subobj_parent, &subobj_sphere, &subobj_anchor,
                       poly_planes.as_deref(), [subobj_basis.as_deref(), subobj_motion.as_deref(), subobj_range.as_deref()],
                       [split_planes.as_deref(), split_subobject.as_deref()], &options_json, inner)
        });
        Job { control, thread: Some(thread) }
    }

    fn to_dict(py: Python<'_>, out: Output) -> PyResult<Bound<'_, PyDict>> {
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
