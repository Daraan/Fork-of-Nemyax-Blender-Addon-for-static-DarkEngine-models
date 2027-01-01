//! Split planes set by hand (`Mesh::split_planes`): a node that has to split takes one before the
//! planes the builder would find itself. A cut-free plane of a face still beats a hand plane that
//! cuts.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, Options, Output, StrategyName, Subobject, build};

type Face = Vec<[f32; 3]>;

const S: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Two quads 2 x 2 that run through each other on a vertical line at (x, 0): every face plane
/// cuts the other quad.
fn cross(x: f32) -> Vec<Face> {
    vec![
        vec![[x - 1.0, 0.0, -1.0], [x + 1.0, 0.0, -1.0], [x + 1.0, 0.0, 1.0], [x - 1.0, 0.0, 1.0]],
        vec![[x, -1.0, -1.0], [x, 1.0, -1.0], [x, 1.0, 1.0], [x, -1.0, 1.0]],
    ]
}

/// The plane through (x, 0, z) at 45 degrees to both quads of `cross(x)`: it cuts both.
fn diagonal(x: f32) -> [f32; 4] {
    [S, S, 0.0, -S * x]
}

fn mesh(faces: &[Face], planes: &[[f32; 4]]) -> OwnedMesh {
    let mut m = OwnedMesh::from_polygons(faces, &[]);
    m.split_planes = planes.to_vec();
    m.split_subobject = vec![0; planes.len()];
    m
}

fn greedy() -> Options {
    opts(Mode::Full, StrategyName::Greedy)
}

/// (given, used) of the report.
fn planes(out: &Output) -> (u64, u64) {
    let r = &out.report["split_planes"];
    (r["given"].as_u64().unwrap_or_else(|| panic!("{}", out.report)), r["used"].as_u64().unwrap())
}

/// (plane, is a hand or free plane) per split node, in node order.
fn splits(out: &Output) -> Vec<([f32; 4], bool)> {
    (0..out.node_type.len())
        .filter(|&i| out.node_type[i] == 1 && out.node_plane[i] != [0.0; 4])
        .map(|i| (out.node_plane[i], out.node_plane_poly[i] == -1))
        .collect()
}

/// The output without the report (it holds times).
fn arrays(mut out: Output) -> Output {
    out.report = Default::default();
    out
}

/// A floor in z = 0 and a wall in y = 0 two units beside it: each crosses the other's plane and
/// they do not touch, so every face plane cuts one of them.
fn apart() -> Vec<Face> {
    vec![
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        vec![[3.0, 0.0, -1.0], [5.0, 0.0, -1.0], [5.0, 0.0, 1.0], [3.0, 0.0, 1.0]],
    ]
}

#[test]
fn a_hand_plane_between_two_faces_replaces_a_cut() {
    let o = greedy();
    let plain = run(&mesh(&apart(), &[]), &o);
    assert_eq!((count(&plain, "cuts"), plain.report.get("split_planes")), (1, None));

    let m = mesh(&apart(), &[[1.0, 0.0, 0.0, -2.0]]);
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), count(&out, "polys_out"), planes(&out)), (0, 2, (1, 1)));
    assert_eq!(splits(&out), vec![([1.0, 0.0, 0.0, -2.0], true)]);
    assert_eq!(out.report["split_planes"]["cuts"], 0);
    assert_clean(&m, &out, &o);
}

#[test]
fn a_hand_plane_is_taken_before_a_cheaper_face_plane_that_cuts_too() {
    let plain = run(&mesh(&cross(0.0), &[]), &greedy());
    assert_eq!(count(&plain, "cuts"), 1);
    let m = mesh(&cross(0.0), &[diagonal(0.0)]);
    for s in [StrategyName::Greedy, StrategyName::Lookahead, StrategyName::Restarts, StrategyName::Auto] {
        let o = opts(Mode::Full, s);
        let out = run(&m, &o);
        assert_eq!((count(&out, "cuts"), planes(&out)), (2, (1, 1)), "{s:?}");
        assert_eq!(splits(&out), vec![(diagonal(0.0), true)], "{s:?}");
        assert_eq!(out.report["split_planes"]["cuts"], 2, "{s:?}");
        assert_clean(&m, &out, &o);
    }
}

#[test]
fn a_face_plane_that_cuts_nothing_beats_a_hand_plane_that_cuts() {
    // two crosses and between them a wall, whose plane cuts nothing
    let mut faces = [cross(-5.0), cross(5.0)].concat();
    faces.push(vec![[0.0, -3.0, -3.0], [0.0, 3.0, -3.0], [0.0, 3.0, 3.0], [0.0, -3.0, 3.0]]);
    let m = mesh(&faces, &[diagonal(-5.0)]);
    let o = greedy();
    let out = run(&m, &o);
    let s = splits(&out);
    assert!(!s[0].1, "the root takes the wall's plane, not the hand plane that cuts: {s:?}");
    // further down, where every plane cuts, the hand plane is taken
    assert!(s.iter().any(|&(pl, free)| free && pl == diagonal(-5.0)), "{s:?}");
    assert_eq!(planes(&out), (1, 1));
    assert_clean(&m, &out, &o);
}

#[test]
fn a_hand_plane_that_cuts_nothing_beats_a_face_plane_that_cuts_nothing() {
    let mut faces = [cross(-5.0), cross(5.0)].concat();
    faces.push(vec![[0.0, -3.0, -3.0], [0.0, 3.0, -3.0], [0.0, 3.0, 3.0], [0.0, -3.0, 3.0]]);
    let m = mesh(&faces, &[[1.0, 0.0, 0.0, -2.0]]);
    let o = greedy();
    let out = run(&m, &o);
    assert_eq!(splits(&out)[0], ([1.0, 0.0, 0.0, -2.0], true));
    assert_eq!(planes(&out), (1, 1));
    assert_clean(&m, &out, &o);
}

#[test]
fn a_plane_that_divides_nothing_changes_nothing() {
    let o = greedy();
    let plain = run(&mesh(&cross(0.0), &[]), &o);
    let out = run(&mesh(&cross(0.0), &[[1.0, 0.0, 0.0, -100.0]]), &o);
    assert_eq!(planes(&out), (1, 0));
    assert_eq!(arrays(out), arrays(plain));
}

#[test]
fn faces_that_need_no_split_get_none() {
    // two parallel quads with a plane between them: one list is right already
    let faces = vec![
        vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        vec![[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [1.0, 1.0, 2.0], [-1.0, 1.0, 2.0]],
    ];
    let out = run(&mesh(&faces, &[[0.0, 0.0, 1.0, -1.0]]), &greedy());
    assert_eq!((count(&out, "split_nodes"), planes(&out)), (0, (1, 0)));
}

#[test]
fn a_plane_that_clips_one_face_is_used_once() {
    // x = -0.9 cuts only the quad along x; its right part still runs through the other quad
    let m = mesh(&cross(0.0), &[[1.0, 0.0, 0.0, 0.9]]);
    for s in [StrategyName::Greedy, StrategyName::Lookahead, StrategyName::Auto] {
        let o = opts(Mode::Full, s);
        let out = run(&m, &o);
        assert_eq!((count(&out, "cuts"), count(&out, "split_nodes"), planes(&out)), (2, 2, (1, 1)), "{s:?}");
        assert_clean(&m, &out, &o);
    }
}

#[test]
fn the_relaxed_cut_rule_takes_a_hand_plane_only_if_it_cuts_nothing() {
    let mut o = greedy();
    o.params.insert("cut_rule".into(), 1.0);
    let plain = run(&mesh(&cross(0.0), &[]), &o);
    let out = run(&mesh(&cross(0.0), &[diagonal(0.0)]), &o);
    assert_eq!(planes(&out), (1, 0));
    assert_eq!(arrays(out), arrays(plain));
    let out = run(&mesh(&[cross(-5.0), cross(5.0)].concat(), &[[1.0, 0.0, 0.0, 0.0]]), &o);
    assert_eq!(planes(&out), (1, 1));
}

#[test]
fn a_hand_plane_counts_only_in_its_own_subobject() {
    let mut m = OwnedMesh::from_polygons(&[cross(0.0), cross(0.0)].concat(), &[]);
    m.poly_subobject = vec![0, 0, 1, 1];
    // away from both quads of the root, so that no face plane of the root runs through it
    m.subobjects.push(Subobject::fixed(0, [0.0, 0.0, 0.0, 2.0], [10.0, 10.0, 0.0]));
    (m.split_planes, m.split_subobject) = (vec![diagonal(0.0)], vec![1]);
    let o = greedy();
    let out = run(&m, &o);
    // the split nodes on the hand plane, all in the child's block of the node table
    let on_it: Vec<usize> = (0..out.node_type.len()).filter(|&i| out.node_type[i] == 1 && out.node_plane[i] == diagonal(0.0)).collect();
    assert!(on_it.len() == 1 && on_it[0] > out.subobj_node[1] as usize, "{on_it:?}");
    // one cut by the root's face plane, two by the child's hand plane
    assert_eq!((planes(&out), count(&out, "cuts")), ((1, 1), 3));
    assert_clean(&m, &out, &o);
}

#[test]
fn a_plane_through_a_moving_part_is_not_taken() {
    // the plane x = 2 between the two faces would cut through the part that sits there
    let mut faces = apart();
    let part = [[1.5, -0.2, -0.2], [2.5, -0.2, -0.2], [2.5, 0.2, -0.2], [1.5, 0.2, -0.2]];
    faces.push(part.to_vec());
    let mut m = OwnedMesh::from_polygons(&faces, &[]);
    m.poly_subobject = vec![0, 0, 1];
    m.subobjects.push(Subobject::fixed(0, [2.0, 0.0, -0.2, 1.0], [0.0; 3]));
    (m.split_planes, m.split_subobject) = (vec![[1.0, 0.0, 0.0, -2.0]], vec![0]);
    let out = run(&m, &greedy());
    assert_eq!(planes(&out), (1, 0));
}

#[test]
fn the_same_plane_twice_counts_once() {
    let d = diagonal(0.0);
    let out = run(&mesh(&cross(0.0), &[d, d.map(|x| -x), d]), &greedy());
    assert_eq!((planes(&out), count(&out, "split_nodes")), ((1, 1), 1));
}

#[test]
fn draw_orders_without_the_tree_search_ignore_hand_planes() {
    for s in [StrategyName::None, StrategyName::BaselineOld, StrategyName::BaselineQbsp] {
        let o = opts(Mode::Full, s);
        let plain = run(&mesh(&cross(0.0), &[]), &o);
        let out = run(&mesh(&cross(0.0), &[diagonal(0.0)]), &o);
        assert_eq!(planes(&out), (1, 0), "{s:?}");
        assert_eq!(arrays(out), arrays(plain), "{s:?}");
    }
}

#[test]
fn hand_planes_count_against_the_search_work_limit() {
    let o = opts(Mode::Full, StrategyName::Lookahead);
    let work = |out: &Output| out.report["search"]["work"].as_u64().unwrap();
    let plain = run(&mesh(&cross(0.0), &[]), &o);
    // planes far from everything: no other tree, but rating them takes time like rating faces
    let far: Vec<[f32; 4]> = (0..20).map(|k| [1.0, 0.0, 0.0, -100.0 - k as f32]).collect();
    let out = run(&mesh(&cross(0.0), &far), &o);
    assert!(work(&out) >= 5 * work(&plain) && work(&plain) > 0, "{} against {}", work(&out), work(&plain));
    assert_eq!(arrays(out), arrays(plain));
}

#[test]
fn the_report_names_the_planes_without_effect() {
    let d = diagonal(0.0);
    let far = [1.0, 0.0, 0.0, -100.0];
    let idle = |planes: &[[f32; 4]]| run(&mesh(&cross(0.0), planes), &greedy()).report["split_planes"]["idle"].clone();
    // one index into split_planes per distinct plane that is in no split node
    assert_eq!(idle(&[far, d, far.map(|x| -x)]), serde_json::json!([0]));
    assert_eq!(idle(&[d]), serde_json::json!([]));
    assert_eq!(idle(&[d, far, [0.0, 0.0, 1.0, -50.0]]), serde_json::json!([1, 2]));
}

#[test]
fn malformed_planes_are_refused() {
    let bad = |edit: &dyn Fn(&mut OwnedMesh)| {
        let mut m = mesh(&cross(0.0), &[diagonal(0.0)]);
        edit(&mut m);
        build(&m.as_mesh(), &greedy()).expect_err("refused").0
    };
    assert!(bad(&|m| m.split_subobject = vec![]).contains("split_subobject"));
    assert!(bad(&|m| m.split_subobject = vec![1]).contains("split_subobject"));
    assert!(bad(&|m| m.split_planes[0] = [f32::NAN, 0.0, 0.0, 0.0]).contains("split_planes"));
    assert!(bad(&|m| m.split_planes[0] = [0.0; 4]).contains("split_planes"));
}
