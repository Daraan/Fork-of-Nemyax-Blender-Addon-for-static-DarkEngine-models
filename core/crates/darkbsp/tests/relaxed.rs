//! `params.cut_rule = 1` (core.md 5.3, "Relaxed cut rule"): a face is cut only where it really
//! crosses another one. The fallback for models whose correct tree does not fit the format.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, Options, Output, StrategyName, generate};

type Quad = [[f32; 3]; 4];

fn quads(faces: &[Quad]) -> OwnedMesh {
    OwnedMesh::from_polygons(&faces.iter().map(|f| f.to_vec()).collect::<Vec<_>>(), &[])
}

/// z = 0, facing +z, x from `x0` to `x1`, y from -1 to 1.
fn floor(x0: f32, x1: f32) -> Quad {
    [[x0, -1.0, 0.0], [x1, -1.0, 0.0], [x1, 1.0, 0.0], [x0, 1.0, 0.0]]
}

/// x = 0, facing +x, y from `y0` to `y1`, z from `z0` to `z1`.
fn wall(y0: f32, y1: f32, z0: f32, z1: f32) -> Quad {
    [[0.0, y0, z0], [0.0, y1, z0], [0.0, y1, z1], [0.0, y0, z1]]
}

fn relaxed(s: StrategyName, min_part: f64) -> Options {
    let mut o = opts(Mode::Full, s);
    o.time_budget_ms = 120_000;
    o.params.insert("cut_rule".into(), 1.0);
    o.params.insert("min_part".into(), min_part);
    o
}

fn simple(name: &str) -> OwnedMesh {
    OwnedMesh::load(format!("{}/../../../bench/models/{name}.json", env!("CARGO_MANIFEST_DIR"))).expect("bench model")
}

/// The output without the report (it holds times).
fn arrays(mut out: Output) -> Output {
    out.report = Default::default();
    out
}

#[test]
fn rule_0_is_the_default_and_min_part_alone_changes_nothing() {
    let m = model("foliage_cluster");
    let plain = opts(Mode::Full, StrategyName::Greedy);
    let mut zero = plain.clone();
    zero.params.insert("cut_rule".into(), 0.0);
    zero.params.insert("min_part".into(), 0.4);
    assert_eq!(run(&m, &plain).report["cut_rule"].as_f64(), Some(0.0));
    assert_eq!(run(&m, &zero).report["cut_rule"].as_f64(), Some(0.0));
    assert_eq!(arrays(run(&m, &zero)), arrays(run(&m, &plain)));
}

#[test]
fn faces_that_only_cross_each_others_plane_stay_whole() {
    // floor and wall straddle each other's plane two units apart
    let m = quads(&[floor(-1.0, 1.0), wall(2.0, 4.0, -3.0, 1.0)]);
    assert_eq!(count(&run(&m, &opts(Mode::Full, StrategyName::Greedy)), "cuts"), 1);
    for s in [StrategyName::Greedy, StrategyName::Lookahead, StrategyName::Restarts, StrategyName::Auto] {
        let o = relaxed(s, 0.0);
        let out = run(&m, &o);
        assert_eq!((count(&out, "cuts"), count(&out, "split_nodes"), out.report["ok"].as_bool()), (0, 1, Some(true)), "{s:?}");
        // the wall goes to the side of its centre and pokes out above the floor
        assert_eq!(check(&m, &out, &o).wrong_total, 1, "{s:?}");
    }
}

#[test]
fn faces_that_really_cross_are_cut_as_before() {
    let m = model("crossing_planes");
    let o = relaxed(StrategyName::Greedy, 0.0);
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), check(&m, &out, &o).wrong_total), (1, 0));
    assert_eq!(arrays(out), arrays(run(&m, &opts(Mode::Full, StrategyName::Greedy))));
}

#[test]
fn every_crossing_is_cut_where_many_faces_share_a_plane() {
    // a grid of crossed cards: each row lies in one plane, and so does each column. The plane of a
    // row comes from its first card, which the cards that stand in the other places do not touch.
    let mut faces = Vec::new();
    for (x, y) in (0..16).map(|i| ((i / 4) as f32, (i % 4) as f32)) {
        faces.push([[x - 0.4, y, 0.0], [x + 0.4, y, 0.0], [x + 0.4, y, 1.0], [x - 0.4, y, 1.0]]);
        faces.push([[x, y - 0.4, 0.0], [x, y + 0.4, 0.0], [x, y + 0.4, 1.0], [x, y - 0.4, 1.0]]);
    }
    let m = quads(&faces);
    for s in [StrategyName::Greedy, StrategyName::Lookahead] {
        let o = relaxed(s, 0.0);
        let out = run(&m, &o);
        assert_eq!((count(&out, "cuts"), check(&m, &out, &o).wrong_total), (16, 0), "{s:?}");
    }
}

#[test]
fn min_part_leaves_a_face_whole_if_a_cut_would_only_nip_a_corner_off() {
    // each reaches 3 % of its length past the other
    let m = quads(&[floor(-0.03, 0.97), wall(-1.0, 1.0, -0.03, 0.97)]);
    for (min_part, cuts, wrong) in [(0.0, 1, 0), (0.02, 1, 0), (0.05, 0, 1)] {
        let o = relaxed(StrategyName::Greedy, min_part);
        let out = run(&m, &o);
        assert_eq!((count(&out, "cuts"), check(&m, &out, &o).wrong_total), (cuts, wrong), "min_part {min_part}");
        assert_eq!(out.report["internal"]["cuts_touching"].as_u64(), Some(cuts), "min_part {min_part}");
    }
}

#[test]
fn every_wrong_ray_belongs_to_a_counted_pair() {
    // small enough for the checker to list every pair (`wrong.len() == wrong_total` below)
    let mut models = vec![("shrub".to_string(), simple("shrub")), ("mixed".into(), model("mixed"))];
    models.extend((1..=4).map(|seed| (format!("cards {seed}"), generate::cards(12, seed))));
    models.extend((1..=4).map(|seed| (format!("soup {seed}"), generate::soup(20, seed))));
    let mut seen = 0;
    for (name, m) in &models {
        for min_part in [0.0, 0.05] {
            let o = relaxed(StrategyName::Greedy, min_part);
            let out = run(m, &o);
            let (v, r) = (check(m, &out, &o), rays(m, &out, &o));
            assert!(v.structure.is_empty() && v.wrong.len() == v.wrong_total, "{name}: {v:?}");
            let missed: Vec<_> = r.pairs.iter().filter(|p| !v.wrong.contains(p) && !v.wrong.contains(&(p.1, p.0))).collect();
            assert!(missed.is_empty(), "{name} {min_part}: {missed:?} of {}", r.pairs.len());
            println!("{name} {min_part}: {} wrong pairs, {} of them seen by the rays", v.wrong_total, r.pairs.len());
            seen += r.pairs.len();
        }
    }
    assert!(seen > 0, "no model shows a wrong ray: the test proves nothing");
}

#[test]
fn the_rule_saves_bytes_where_leaves_do_not_touch() {
    let m = model("foliage_cluster");
    let bytes = |o: &Options| run(&m, o).report["budgets"]["pgon_bytes"].as_u64().unwrap();
    let (full, rule, part) = (bytes(&opts(Mode::Full, StrategyName::Greedy)), bytes(&relaxed(StrategyName::Greedy, 0.0)), bytes(&relaxed(StrategyName::Greedy, 0.05)));
    assert!(part < rule && rule < full, "{full} {rule} {part}");
}

#[test]
fn the_report_names_the_rule_that_was_used_also_when_the_build_fails() {
    let m = model("foliage_cluster");
    let rule = |o: &Options| run(&m, o).report["cut_rule"].as_f64();
    let mut o = relaxed(StrategyName::Auto, 0.05);
    o.time_budget_ms = 0;
    assert_eq!(rule(&o), Some(1.0));
    o.pgon_limit = 2000;
    let out = run(&m, &o);
    assert_eq!((out.report["errors"][0]["code"].as_str(), out.report["cut_rule"].as_f64()), (Some("PGON_BUDGET"), Some(1.0)));
    // not built at all: a bow-tie face
    let bad = quads(&[[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
    let out = run(&bad, &relaxed(StrategyName::Greedy, 0.0));
    assert_eq!((out.report["built"].as_bool(), out.report["cut_rule"].as_f64()), (Some(false), Some(1.0)));
    // strategies that do not have the rule say so
    for s in [StrategyName::None, StrategyName::BaselineOld, StrategyName::BaselineQbsp] {
        assert_eq!(rule(&relaxed(s, 0.0)), Some(0.0), "{s:?}");
        assert_eq!(arrays(run(&m, &relaxed(s, 0.0))), arrays(run(&m, &opts(Mode::Full, s))), "{s:?}");
    }
}

#[test]
fn the_report_says_if_the_input_alone_is_over_the_limit() {
    let m = model("foliage_cluster"); // 1850 bytes before any cut
    let flag = |limit: u32| {
        let mut o = relaxed(StrategyName::Greedy, 0.0);
        o.pgon_limit = limit;
        let r = run(&m, &o).report;
        (r["errors"].as_array().unwrap().len(), r["budgets"]["over_before_cuts"].as_bool())
    };
    assert_eq!((flag(1849), flag(1850), flag(65535)), ((1, Some(true)), (1, Some(false)), (0, Some(false))));
}

#[test]
fn child_subobjects_keep_their_order_under_the_rule() {
    // the leaves and their panels are ordered as before: nothing in the parent is left whole
    let m = simple("twin_doors");
    let o = relaxed(StrategyName::Greedy, 0.05);
    let out = run(&m, &o);
    assert_eq!((check(&m, &out, &o).wrong_total, rays(&m, &out, &o).error_pixels), (0, 0));
}

/// The input faces of a result that is one list, in draw order.
fn drawn(out: &Output) -> Vec<u32> {
    assert_eq!((count(out, "cuts"), count(out, "split_nodes")), (0, 0), "one list expected");
    out.node_list.iter().map(|&q| out.poly_source[q as usize]).collect()
}

/// Two faces that lie across each other's plane without touching, each with its centre in
/// front of the other: no plane splits them, and no order is right from every side.
fn stuck_pair() -> [Vec<[f32; 3]>; 2] {
    [vec![[0.0, -0.5, 0.0], [0.0, 2.0, 0.0], [0.0, 2.0, 1.0], [0.0, -0.5, 1.0]], vec![[-0.5, 0.0, 2.0], [-0.5, 0.0, 3.0], [2.0, 0.0, 3.0], [2.0, 0.0, 2.0]]]
}

#[test]
fn of_faces_that_no_order_fits_the_outer_one_is_drawn_later() {
    let [a, b] = stuck_pair();
    // behind a (which faces +x), in front of b (which faces +y): a is the outer one
    let back = vec![[-3.0, 1.0, 0.0], [-3.0, 2.0, 0.0], [-3.0, 2.0, 1.0], [-3.0, 1.0, 1.0]];
    let o = relaxed(StrategyName::Greedy, 0.0);
    let order = |faces: &[Vec<[f32; 3]>]| drawn(&run(&OwnedMesh::from_polygons(faces, &[]), &o));
    assert_eq!(order(&[a.clone(), b.clone(), back.clone()]).last(), Some(&0));
    assert_eq!(order(&[b.clone(), a.clone(), back]).last(), Some(&1));
    // nothing behind either: input order
    assert_eq!(order(&[a.clone(), b.clone()]), [0, 1]);
    assert_eq!(order(&[b, a]), [0, 1]);
}

#[test]
fn a_decal_stays_above_its_wall_where_no_order_fits() {
    // the decal lies a rounding error behind the wall it is on, so that fewer faces are behind it
    let [wall, across] = stuck_pair();
    let decal: Vec<[f32; 3]> = [[0.0, 0.2], [1.5, 0.2], [1.5, 0.8], [0.0, 0.8]].map(|[y, z]| [-1e-7, y - 0.4, z]).to_vec();
    let order = drawn(&run(&OwnedMesh::from_polygons(&[wall, across, decal], &[]), &relaxed(StrategyName::Greedy, 0.0)));
    let at = |f: u32| order.iter().position(|&x| x == f).unwrap();
    assert!(at(0) < at(2), "{order:?}");
}
