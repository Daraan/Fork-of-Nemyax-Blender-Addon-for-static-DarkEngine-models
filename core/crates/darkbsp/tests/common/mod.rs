//! Helpers shared by the integration tests: run a build and check it with `order_check`.
#![allow(dead_code)]

use darkbsp::model_json::OwnedMesh;
use darkbsp::{FLAG_TRANSLUCENT, Mode, Options, Output, StrategyName, build};
use order_check::{Model, RasterVerdict, Traversal as CheckTraversal, Verdict, certify, raster};

pub fn model(name: &str) -> OwnedMesh {
    let path = format!("{}/../../../tests/models/{name}.json", env!("CARGO_MANIFEST_DIR"));
    OwnedMesh::load(path).expect("test model")
}

pub fn opts(mode: Mode, strategy: StrategyName) -> Options {
    Options::new(mode, strategy)
}

pub fn run(m: &OwnedMesh, o: &Options) -> Output {
    build(&m.as_mesh(), o).expect("well-formed input")
}

pub fn count(out: &Output, key: &str) -> u64 {
    out.report["counts"][key].as_u64().unwrap_or_else(|| panic!("counts.{key} in {}", out.report))
}

pub fn check(m: &OwnedMesh, out: &Output, o: &Options) -> Verdict {
    checked(m, out, o, certify)
}

/// The raster check: 48 eye points, 40 x 40 rays each.
pub fn rays(m: &OwnedMesh, out: &Output, o: &Options) -> RasterVerdict {
    checked(m, out, o, |model, t| raster(model, t, 48, 40))
}

/// Runs a checker on the built result as the file would hold it.
fn checked<R>(m: &OwnedMesh, out: &Output, o: &Options, f: impl FnOnce(&Model, &CheckTraversal) -> R) -> R {
    assert_eq!(out.report["built"], true, "{}", out.report);
    let vertices: Vec<[f32; 3]> = m.vertices.iter().chain(&out.new_vertices).copied().collect();
    let poly_plane: Vec<[f32; 4]> = out.poly_source.iter().map(|&s| out.input_planes[s as usize]).collect();
    let translucent: Vec<bool> =
        out.poly_source.iter().map(|&s| m.poly_flags[s as usize] & FLAG_TRANSLUCENT != 0).collect();
    let t = &o.traversal;
    f(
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
        &CheckTraversal {
            plane_d_sign: t.plane_d_sign,
            eye_front_first_behind: t.eye_front_first == darkbsp::EyeFrontFirst::Behind,
            list_reverse: t.list_order == darkbsp::ListOrder::Reverse,
            zbuffer_opaque: t.zbuffer_opaque(o.mode),
            epsilon: o.epsilon,
        },
    )
}

pub fn assert_clean(m: &OwnedMesh, out: &Output, o: &Options) {
    let v = check(m, out, o);
    assert!(v.ok(), "{} hard, first {:?}, structure {:?}", v.hard_total, &v.hard[..v.hard.len().min(5)], v.structure);
}
