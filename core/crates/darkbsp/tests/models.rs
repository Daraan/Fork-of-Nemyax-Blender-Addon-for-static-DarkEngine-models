//! Expectation tests on session A's models (`tests/models/*.json`) and on small hand-made
//! ones. Every built tree is checked by the independent certificate (`order_check`).

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{FLAG_TRANSLUCENT, Mode, Options, Output, StrategyName, build};

fn area(pts: &[[f64; 3]]) -> f64 {
    let mut n = [0.0f64; 3];
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}

fn out_pts(m: &OwnedMesh, out: &Output, q: usize) -> Vec<[f64; 3]> {
    let (a, b) = (out.poly_loop_start[q] as usize, out.poly_loop_start[q + 1] as usize);
    out.loop_vertex[a..b]
        .iter()
        .map(|&v| {
            let p = if (v as usize) < m.vertices.len() { m.vertices[v as usize] } else { out.new_vertices[v as usize - m.vertices.len()] };
            p.map(|x| x as f64)
        })
        .collect()
}

const A_MODELS: [(&str, u64); 10] = [
    ("cube_opaque", 222), ("nested_glass_boxes", 444), ("crossing_planes", 74), ("cyclic_quads", 111),
    ("foliage_cluster", 1850), ("subobjects", 1554), ("mixed", 629), ("big_under", 65527),
    ("big_over_total", 65564), ("big_over_offset", 65601),
];

#[test]
fn none_reproduces_the_fixture_byte_totals() {
    for (name, bytes) in A_MODELS {
        let out = run(&model(name), &opts(Mode::Full, StrategyName::None));
        assert_eq!(out.report["budgets"]["pgon_bytes"], bytes, "{name}");
        assert_eq!(out.report["budgets"]["fits"], bytes <= 65535, "{name}");
        assert_eq!(out.report["ok"], bytes <= 65535, "{name}");
    }
}

#[test]
fn uncut_crossing_planes_in_one_list_fail_the_certificate() {
    let (m, o) = (model("crossing_planes"), opts(Mode::Full, StrategyName::None));
    assert!(check(&m, &run(&m, &o), &o).hard_total > 0);
}

#[test]
fn cube_needs_no_cut_and_no_split() {
    let (m, o) = (model("cube_opaque"), opts(Mode::Full, StrategyName::Greedy));
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), count(&out, "split_nodes"), count(&out, "polys_out")), (0, 0, 6));
    assert_clean(&m, &out, &o);
}

#[test]
fn nested_glass_boxes_need_no_cut() {
    let (m, o) = (model("nested_glass_boxes"), opts(Mode::Full, StrategyName::Greedy));
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), count(&out, "polys_out")), (0, 12));
    assert_clean(&m, &out, &o);
}

#[test]
fn crossing_planes_need_exactly_one_cut() {
    let (m, o) = (model("crossing_planes"), opts(Mode::Full, StrategyName::Greedy));
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), count(&out, "polys_out"), count(&out, "split_nodes")), (1, 3, 1));
    assert_eq!(out.new_vertices.len(), 2);
    assert_clean(&m, &out, &o);
}

#[test]
fn greedy_is_clean_and_beats_the_old_exporter_on_every_model_that_needs_cuts() {
    // (model, polygons the old exporter's "bsp" mode writes; tests/fixtures/README.md)
    for (name, old) in [("cyclic_quads", 6), ("foliage_cluster", 374), ("mixed", 27), ("nested_glass_boxes", 24)] {
        let (m, o) = (model(name), opts(Mode::Full, StrategyName::Greedy));
        let out = run(&m, &o);
        assert_clean(&m, &out, &o);
        assert!(count(&out, "polys_out") < old, "{name}: {} polygons, old exporter {old}", count(&out, "polys_out"));
        assert_eq!(out.report["ok"], true, "{name}: {}", out.report);
    }
}

#[test]
fn subobject_model_keeps_its_hierarchy_and_is_clean() {
    let (m, o) = (model("subobjects"), opts(Mode::Full, StrategyName::Greedy));
    let out = run(&m, &o);
    assert_clean(&m, &out, &o);
    assert_eq!(out.subobj_node.len(), m.subobjects.len());
    // every child is called from its own place in the parent's tree; no fork chain is left
    assert_eq!((count(&out, "fork_nodes"), count(&out, "call_nodes")), (0, 6));
    // grouped by subobject in index order
    let subs: Vec<u32> = out.poly_source.iter().map(|&s| m.poly_subobject[s as usize]).collect();
    assert!(subs.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn partial_mode_never_cuts_an_opaque_polygon() {
    let (m, o) = (model("mixed"), opts(Mode::Partial, StrategyName::Greedy));
    let out = run(&m, &o);
    assert_clean(&m, &out, &o);
    for (p, &flags) in m.poly_flags.iter().enumerate() {
        if flags & FLAG_TRANSLUCENT == 0 {
            assert_eq!(out.poly_source.iter().filter(|&&s| s as usize == p).count(), 1, "opaque polygon {p}");
        }
    }
    let full = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    assert!(count(&out, "polys_out") <= count(&full, "polys_out"));
}

#[test]
fn the_other_own_list_models_are_clean_too() {
    for own in [darkbsp::OwnLists::BeforeOnly, darkbsp::OwnLists::Untrusted] {
        for name in ["foliage_cluster", "mixed", "cyclic_quads"] {
            let mut o = opts(Mode::Full, StrategyName::Greedy);
            o.traversal.own_lists = own;
            let m = model(name);
            let out = run(&m, &o);
            assert_clean(&m, &out, &o);
            if own == darkbsp::OwnLists::Untrusted {
                for i in 0..out.node_type.len() {
                    let n = out.node_list_start[i + 1] - out.node_list_start[i];
                    assert!(out.node_type[i] != 1 || out.node_plane_poly[i] < 0 || n == 0, "{name}: split node {i} has a list");
                }
            }
        }
    }
}

#[test]
fn traversal_variants_are_applied_at_emission() {
    let m = model("foliage_cluster");
    for (sign, first, order) in [(-1, darkbsp::EyeFrontFirst::Behind, darkbsp::ListOrder::Forward),
                                 (1, darkbsp::EyeFrontFirst::Front, darkbsp::ListOrder::Forward),
                                 (1, darkbsp::EyeFrontFirst::Behind, darkbsp::ListOrder::Reverse)] {
        let mut o = opts(Mode::Full, StrategyName::Greedy);
        o.traversal.plane_d_sign = sign;
        o.traversal.eye_front_first = first;
        o.traversal.list_order = order;
        let out = run(&m, &o);
        assert_clean(&m, &out, &o);
        // the same file read under H0 must be wrong: the variant really changed the output
        assert!(!check(&m, &out, &opts(Mode::Full, StrategyName::Greedy)).ok());
    }
}

#[test]
fn double_sided_faces_cause_no_cut_between_their_two_sides() {
    // crossing planes, each quad duplicated with the opposite winding
    let x = [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0f32]];
    let y = [[0.0, -2.0, -2.0], [0.0, 2.0, -2.0], [0.0, 2.0, 2.0], [0.0, -2.0, 2.0f32]];
    let rev = |q: &[[f32; 3]; 4]| q.iter().rev().copied().collect::<Vec<_>>();
    let m = OwnedMesh::from_polygons(&[x.to_vec(), rev(&x), y.to_vec(), rev(&y)], &[]);
    let o = opts(Mode::Full, StrategyName::Greedy);
    let out = run(&m, &o);
    assert_clean(&m, &out, &o);
    // one plane cuts the two sides of the other quad: 2 cuts, and they share their 2 new vertices
    assert_eq!((count(&out, "cuts"), count(&out, "polys_out"), out.new_vertices.len()), (2, 6, 2));

    // a lone double-sided quad needs nothing at all
    let m = OwnedMesh::from_polygons(&[x.to_vec(), rev(&x)], &[]);
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), count(&out, "split_nodes"), count(&out, "conflict_edges")), (0, 0, 0));
    assert_clean(&m, &out, &o);
}

#[test]
fn fragments_cover_their_source_and_corners_derive_their_vertices() {
    let (m, o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Greedy));
    let out = run(&m, &o);
    let p_in = m.poly_flags.len();
    let mut got = vec![0.0f64; p_in];
    for q in 0..out.poly_source.len() {
        got[out.poly_source[q] as usize] += area(&out_pts(&m, &out, q));
    }
    for p in 0..p_in {
        let (a, b) = (m.poly_loop_start[p] as usize, m.poly_loop_start[p + 1] as usize);
        let src: Vec<[f64; 3]> = m.loop_vertex[a..b].iter().map(|&v| m.vertices[v as usize].map(|x| x as f64)).collect();
        assert!((got[p] - area(&src)).abs() < 1e-4 * area(&src), "polygon {p}: area {} vs {}", got[p], area(&src));
    }
    // positions as a per-corner attribute: the derivation table must reproduce every corner
    let l_in = m.loop_vertex.len();
    let mut attr: Vec<[f64; 3]> = m.loop_vertex.iter().map(|&v| m.vertices[v as usize].map(|x| x as f64)).collect();
    for (k, src) in out.corner_src.iter().enumerate() {
        let (a, b, t) = (attr[src[0] as usize], attr[src[1] as usize], out.corner_t[k] as f64);
        assert!((src[0] as usize) < l_in + k && (src[1] as usize) < l_in + k, "corner {k} is not in topological order");
        attr.push([0, 1, 2].map(|i| a[i] + t * (b[i] - a[i])));
    }
    for q in 0..out.poly_source.len() {
        let pts = out_pts(&m, &out, q);
        let (a, _) = (out.poly_loop_start[q] as usize, 0);
        for (i, p) in pts.iter().enumerate() {
            let c = attr[out.loop_corner[a + i] as usize];
            assert!((0..3).all(|k| (c[k] - p[k]).abs() < 1e-4), "polygon {q} corner {i}: {c:?} vs {p:?}");
        }
    }
    assert!(out.poly_loop_start.windows(2).all(|w| w[1] - w[0] >= 3));
}

#[test]
fn a_piece_with_65_corners_is_written_as_two() {
    // two cards in one plane go through a 64-sided disc beside a corner: one cut of the disc is
    // cheaper than cutting both cards, and it leaves pieces of 3 and 65 corners
    let disc: Vec<[f32; 3]> = (0..64).map(|k| (k as f32 * std::f32::consts::TAU / 64.0).sin_cos()).map(|(s, c)| [c, s, 0.0]).collect();
    let card = |y0: f32, y1: f32| vec![[0.9975, y0, -1.0], [0.9975, y1, -1.0], [0.9975, y1, 1.0], [0.9975, y0, 1.0]];
    let m = OwnedMesh::from_polygons(&[disc.clone(), card(-1.0, 0.0), card(0.0, 1.0)], &[]);
    for list_order in [darkbsp::ListOrder::Forward, darkbsp::ListOrder::Reverse] {
        let mut o = opts(Mode::Full, StrategyName::Greedy);
        o.traversal.list_order = list_order;
        let out = run(&m, &o);
        assert_eq!(out.report["ok"], true, "{}", out.report["errors"]);
        assert_eq!(count(&out, "cuts"), 1);
        let mut corners: Vec<usize> = (0..out.poly_source.len()).filter(|&q| out.poly_source[q] == 0).map(|q| out_pts(&m, &out, q).len()).collect();
        corners.sort_unstable();
        assert_eq!(corners, [3, 33, 34]);
        let whole: f64 = (0..out.poly_source.len()).filter(|&q| out.poly_source[q] == 0).map(|q| area(&out_pts(&m, &out, q))).sum();
        let disc: Vec<[f64; 3]> = disc.iter().map(|p| p.map(|x| x as f64)).collect();
        assert!((whole - area(&disc)).abs() < 1e-5, "{whole}");
        let bytes: u64 = (0..out.poly_source.len()).map(|q| 13 + 6 * out_pts(&m, &out, q).len() as u64).sum();
        assert_eq!(out.report["budgets"]["pgon_bytes"], bytes);
        assert_clean(&m, &out, &o);
    }
}

#[test]
fn the_same_input_gives_the_same_output() {
    let (m, o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Greedy));
    let (mut a, mut b) = (run(&m, &o), run(&m, &o));
    a.report = serde_json::Value::Null;
    b.report = serde_json::Value::Null;
    assert_eq!(a, b);
}

#[test]
fn swapping_the_children_of_a_built_split_node_breaks_the_certificate() {
    let (m, o) = (model("crossing_planes"), opts(Mode::Full, StrategyName::Greedy));
    let mut out = run(&m, &o);
    let i = out.node_type.iter().position(|&t| t == 1).expect("a split node");
    let (a, b) = (out.node_a[i], out.node_b[i]);
    out.node_a[i] = b;
    out.node_b[i] = a;
    assert!(!check(&m, &out, &o).ok());
}

#[test]
fn malformed_input_is_an_error_and_bad_geometry_is_reported() {
    let mut m = model("cube_opaque");
    m.loop_vertex[0] = 999;
    assert!(build(&m.as_mesh(), &opts(Mode::Full, StrategyName::Greedy)).is_err());

    let bent = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.2], [0.0, 1.0, 0.0f32]];
    let m = OwnedMesh::from_polygons(&[bent], &[]);
    let out = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    assert_eq!(out.report["built"], false);
    assert_eq!(out.report["errors"][0]["code"], "NOT_PLANAR");
    assert!(out.node_type.is_empty() && out.poly_source.is_empty());
}

#[test]
fn big_model_builds_within_the_budget_and_in_reasonable_time() {
    let (m, o) = (model("big_under"), opts(Mode::Full, StrategyName::Greedy));
    let t = std::time::Instant::now();
    let out = run(&m, &o);
    assert_eq!(out.report["ok"], true, "{}", out.report["errors"]);
    assert_clean(&m, &out, &o);
    assert!(t.elapsed().as_secs() < 60, "took {:?}", t.elapsed());
}

// ---- the other strategies (core.md 5.3) ----

const CUT_MODELS: [&str; 6] = ["crossing_planes", "cyclic_quads", "foliage_cluster", "mixed", "nested_glass_boxes", "subobjects"];

fn pgon_bytes(out: &Output) -> u64 {
    out.report["budgets"]["pgon_bytes"].as_u64().unwrap()
}

fn has_warning(out: &Output, code: &str) -> bool {
    out.report["warnings"].as_array().unwrap().iter().any(|w| w["code"] == code)
}

fn same_arrays(mut a: Output, mut b: Output) -> bool {
    a.report = serde_json::Value::Null;
    b.report = serde_json::Value::Null;
    a == b
}

#[test]
fn every_tree_strategy_runs_under_its_own_name_and_is_clean() {
    for (strategy, used) in [(StrategyName::Lookahead, "lookahead"), (StrategyName::Restarts, "restarts"),
                             (StrategyName::BaselineQbsp, "baseline_qbsp"), (StrategyName::Auto, "auto")] {
        for name in CUT_MODELS {
            let (m, mut o) = (model(name), opts(Mode::Full, strategy));
            o.params.insert("restarts".into(), 8.0);
            let out = run(&m, &o);
            // auto names the build it kept
            let got = out.report["strategy_used"].as_str().unwrap();
            assert!(got == used || used == "auto" && (got == "greedy" || got == "lookahead"), "{name}: {got}");
            assert!(!has_warning(&out, "STRATEGY_FALLBACK"), "{name} {used}");
            // the baseline does not order child subobjects (core.md 5.4)
            if strategy == StrategyName::BaselineQbsp { assert_clean_within(&m, &out, &o) } else { assert_clean(&m, &out, &o) }
            assert_eq!(out.report["ok"], true, "{name} {used}: {}", out.report["errors"]);
        }
    }
}

#[test]
fn lookahead_with_no_work_is_plain_greedy_and_says_so() {
    let (m, mut o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Lookahead));
    o.work_limit = 0;
    let l = run(&m, &o);
    assert_eq!(l.report["strategy_used"], "lookahead");
    assert!(has_warning(&l, "WORK_LIMIT_REACHED"), "{}", l.report["warnings"]);
    assert!(same_arrays(l, run(&m, &opts(Mode::Full, StrategyName::Greedy))));
}

#[test]
fn lookahead_within_its_work_limit_beats_greedy_and_has_no_warning() {
    let (m, o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Lookahead));
    let (g, l) = (run(&m, &opts(Mode::Full, StrategyName::Greedy)), run(&m, &o));
    assert!(!has_warning(&l, "WORK_LIMIT_REACHED") && !has_warning(&l, "TIME_LIMIT_REACHED"));
    assert!(pgon_bytes(&l) < pgon_bytes(&g), "lookahead {} greedy {}", pgon_bytes(&l), pgon_bytes(&g));
}

#[test]
fn a_model_that_needs_no_split_never_reaches_the_work_limit() {
    let (m, mut o) = (model("nested_glass_boxes"), opts(Mode::Full, StrategyName::Lookahead));
    o.work_limit = 0;
    assert!(!has_warning(&run(&m, &o), "WORK_LIMIT_REACHED"));
}

#[test]
fn greedy_never_reports_a_reached_limit() {
    let (m, mut o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Greedy));
    o.work_limit = 0;
    let out = run(&m, &o);
    assert!(!has_warning(&out, "WORK_LIMIT_REACHED") && !has_warning(&out, "TIME_LIMIT_REACHED"));
}

#[test]
fn lookahead_never_writes_more_polygon_bytes_than_greedy_on_the_models() {
    for name in CUT_MODELS {
        let (m, mut o) = (model(name), opts(Mode::Full, StrategyName::Lookahead));
        o.time_budget_ms = 120_000;
        let (g, l) = (run(&m, &opts(Mode::Full, StrategyName::Greedy)), run(&m, &o));
        assert!(pgon_bytes(&l) <= pgon_bytes(&g), "{name}: lookahead {} greedy {}", pgon_bytes(&l), pgon_bytes(&g));
    }
}

#[test]
fn restarts_are_never_worse_than_greedy() {
    for name in CUT_MODELS {
        let (m, mut o) = (model(name), opts(Mode::Full, StrategyName::Restarts));
        o.params.insert("restarts".into(), 16.0);
        o.time_budget_ms = 120_000;
        let (g, r) = (run(&m, &opts(Mode::Full, StrategyName::Greedy)), run(&m, &o));
        assert!(pgon_bytes(&r) <= pgon_bytes(&g), "{name}: restarts {} greedy {}", pgon_bytes(&r), pgon_bytes(&g));
    }
}

#[test]
fn restarts_with_a_fixed_seed_do_not_depend_on_the_thread_count() {
    let (m, mut o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Restarts));
    o.params.insert("restarts".into(), 12.0);
    o.time_budget_ms = 120_000;
    o.seed = 7;
    o.threads = 1;
    let a = run(&m, &o);
    o.threads = 4;
    let b = run(&m, &o);
    assert_eq!(a.report["restarts_done"], 12);
    assert_eq!(b.report["restarts_done"], 12);
    assert!(same_arrays(a, b));
}

#[test]
fn restarts_without_a_time_limit_run_every_restart() {
    let (m, mut o) = (model("foliage_cluster"), opts(Mode::Full, StrategyName::Restarts));
    o.params.insert("restarts".into(), 6.0);
    let (a, b) = (run(&m, &o), run(&m, &o));
    assert_eq!(a.report["restarts_done"], 6);
    assert!(same_arrays(a, b));
}

#[test]
fn greedy_never_writes_more_polygon_bytes_than_the_classic_bsp() {
    for name in CUT_MODELS {
        let m = model(name);
        let (g, q) = (run(&m, &opts(Mode::Full, StrategyName::Greedy)), run(&m, &opts(Mode::Full, StrategyName::BaselineQbsp)));
        assert!(pgon_bytes(&g) <= pgon_bytes(&q), "{name}: greedy {} qbsp {}", pgon_bytes(&g), pgon_bytes(&q));
    }
}

#[test]
fn the_classic_bsp_splits_where_greedy_stops() {
    // nested boxes have no conflict cycle: greedy writes one list, the classic BSP a tree
    let (m, o) = (model("nested_glass_boxes"), opts(Mode::Full, StrategyName::BaselineQbsp));
    let out = run(&m, &o);
    assert!(count(&out, "split_nodes") > 0);
    assert_clean(&m, &out, &o);
}

#[test]
fn the_old_exporter_port_cuts_like_the_old_exporter_and_writes_one_flat_list() {
    // old exporter: 12 -> 24 polygons on the nested boxes, with no need (tests/fixtures/README.md)
    let (m, o) = (model("nested_glass_boxes"), opts(Mode::Full, StrategyName::BaselineOld));
    let out = run(&m, &o);
    assert_eq!(out.report["strategy_used"], "baseline_old");
    assert_eq!((count(&out, "polys_out"), count(&out, "split_nodes")), (24, 0));
    // every face is still covered and nothing is lost
    let mut src: Vec<u32> = out.poly_source.clone();
    src.sort();
    src.dedup();
    assert_eq!(src.len(), 12);
    // a cube needs nothing even there
    let out = run(&model("cube_opaque"), &o);
    assert_eq!((count(&out, "polys_out"), count(&out, "cuts")), (6, 0));
}

#[test]
fn auto_keeps_the_better_of_greedy_and_lookahead() {
    let m = model("foliage_cluster");
    let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    let mut o = opts(Mode::Full, StrategyName::Auto);
    // the model fits either way: the search's smaller tree is kept all the same, here one that no
    // search by cut bytes alone finds
    let auto = run(&m, &o);
    let l = run(&m, &opts(Mode::Full, StrategyName::Lookahead));
    assert_eq!((&auto.report["strategy_used"], &auto.report["restarts_done"]), (&serde_json::json!("lookahead"), &serde_json::json!(0)), "{}", auto.report);
    assert_eq!(auto.report["score"], "needed");
    assert!(pgon_bytes(&auto) < pgon_bytes(&l) && pgon_bytes(&l) < pgon_bytes(&greedy));
    assert_clean(&m, &auto, &o);

    // no work for a search: the best of the three greedy builds is the answer, here the one with
    // `Score::Needed` (250 cuts; `Expected` needs 290 and greedy itself 293)
    o.work_limit = 0;
    let start = run(&m, &o);
    assert_eq!((&start.report["strategy_used"], &start.report["score"]), (&serde_json::json!("greedy"), &serde_json::json!("needed")));
    assert_eq!((count(&start, "cuts"), count(&greedy, "cuts")), (250, 293));
    assert_eq!(start.report["search"]["work"], 0);
    assert_clean(&m, &start, &o);

    // over the limit before any cut: no search can help, so none is run
    (o.work_limit, o.pgon_limit) = (darkbsp::DEFAULT_WORK_LIMIT, 100);
    assert_eq!(run(&m, &o).report["strategy_used"], "greedy");
}

#[test]
fn auto_is_never_worse_than_greedy_on_the_models() {
    for name in CUT_MODELS {
        let m = model(name);
        let (g, a) = (run(&m, &opts(Mode::Full, StrategyName::Greedy)), run(&m, &opts(Mode::Full, StrategyName::Auto)));
        let size = |o: &Output| o.report["budgets"]["pgon_bytes"].as_u64().unwrap() + o.report["budgets"]["node_bytes"].as_u64().unwrap();
        assert!(size(&a) <= size(&g), "{name}: auto {} greedy {}", size(&a), size(&g));
    }
}

#[test]
fn auto_reports_a_search_that_hit_the_work_limit_and_stays_deterministic() {
    let m = model("foliage_cluster");
    let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    let mut o = opts(Mode::Full, StrategyName::Auto);
    let full = run(&m, &o);
    assert!(!has_warning(&full, "WORK_LIMIT_REACHED"), "{}", full.report["warnings"]);
    // about a third of the whole search: the full-depth rollouts by the first score, which find
    // the best tree, stop inside it
    o.work_limit = full.report["search"]["work"].as_u64().unwrap() / 3;
    let out = run(&m, &o);
    assert!(has_warning(&out, "WORK_LIMIT_REACHED"), "{}", out.report["warnings"]);
    assert_eq!(out.report["search"]["work_limit_reached"], true);
    assert!(pgon_bytes(&out) <= pgon_bytes(&greedy));
    assert!(pgon_bytes(&out) != pgon_bytes(&full), "the limit changed nothing: {}", pgon_bytes(&out));
    assert!(same_arrays(out, run(&m, &o)));
}

#[test]
fn auto_reports_a_search_that_ran_out_of_time() {
    let m = model("foliage_cluster");
    let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    let mut o = opts(Mode::Full, StrategyName::Auto);
    o.time_budget_ms = 1;
    let out = run(&m, &o);
    assert!(has_warning(&out, "TIME_LIMIT_REACHED"), "{}", out.report["warnings"]);
    assert_eq!(out.report["search"]["time_limit_reached"], true);
    assert!(pgon_bytes(&out) <= pgon_bytes(&greedy));
}

/// `params.search_reach`: a greedy tree far over a budget is not searched (the add-on would
/// relax the order anyway); one within reach is.
#[test]
fn auto_does_not_search_a_tree_far_over_a_budget() {
    let m = model("foliage_cluster");
    let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    let mut o = opts(Mode::Full, StrategyName::Auto);
    o.params.insert("search_reach".into(), 1.5);
    o.pgon_limit = (pgon_bytes(&greedy) / 2) as u32;  // greedy is 2 times over
    let far = run(&m, &o);
    assert_eq!(far.report["search"]["out_of_reach"], true);
    assert_eq!(far.report["search"]["work"], 0);
    assert_eq!(far.report["strategy_used"], "greedy");
    o.pgon_limit = (pgon_bytes(&greedy) * 9 / 10) as u32;  // 1.1 times over: searched
    let near = run(&m, &o);
    assert_eq!(near.report["search"]["out_of_reach"], false);
    assert!(pgon_bytes(&near) < pgon_bytes(&greedy));
}

/// The Python package sends its own default, so the two must agree.
#[test]
fn the_python_default_work_limit_is_the_core_default() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/darkbsp/_types.py");
    let text = std::fs::read_to_string(path).unwrap();
    let line = text.lines().find(|l| l.starts_with("DEFAULT_WORK_LIMIT")).expect("DEFAULT_WORK_LIMIT in _types.py");
    let value: u64 = line.split('=').nth(1).unwrap().split('#').next().unwrap().trim().replace('_', "").parse().unwrap();
    assert_eq!(value, darkbsp::DEFAULT_WORK_LIMIT);
}

/// The work limit, not the machine's speed, ends the search: the same bytes with every core
/// of the machine busy as without.
#[test]
fn auto_gives_the_same_tree_on_a_busy_machine() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let m = model("foliage_cluster");
    let mut o = opts(Mode::Full, StrategyName::Auto);
    // the search stops inside the tree, so a time-bound search would differ
    o.work_limit = run(&m, &o).report["search"]["work"].as_u64().unwrap() * 2 / 3;
    let quiet = run(&m, &o);
    assert!(has_warning(&quiet, "WORK_LIMIT_REACHED"));
    let stop = AtomicBool::new(false);
    let busy = std::thread::scope(|s| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get()) * 2;
        for _ in 0..n {
            s.spawn(|| { let mut x = 0u64; while !stop.load(Ordering::Relaxed) { x = x.wrapping_mul(31).wrapping_add(1); std::hint::black_box(x); } });
        }
        let out = run(&m, &o);
        stop.store(true, Ordering::Relaxed);
        out
    });
    assert!(same_arrays(quiet, busy));
}

#[test]
fn the_report_gives_a_lower_bound_on_the_cuts_any_tree_needs() {
    let bound = |m: &OwnedMesh| run(m, &opts(Mode::Full, StrategyName::Greedy)).report["internal"]["min_cuts"].as_u64().unwrap();
    assert_eq!(bound(&model("crossing_planes")), 1);
    assert_eq!(bound(&model("nested_glass_boxes")), 0);
    // two double-sided quads that cross: four touching pairs, but one cut plane serves both
    // sides of a quad's partner, so two cuts are enough and two are needed
    let x = [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0], [-2.0, 0.0, 2.0f32]];
    let y = [[0.0, -2.0, -2.0], [0.0, 2.0, -2.0], [0.0, 2.0, 2.0], [0.0, -2.0, 2.0f32]];
    let rev = |q: &[[f32; 3]; 4]| q.iter().rev().copied().collect::<Vec<_>>();
    assert_eq!(bound(&OwnedMesh::from_polygons(&[x.to_vec(), rev(&x), y.to_vec(), rev(&y)], &[])), 2);
    // no strategy gets below it
    for name in CUT_MODELS {
        let m = model(name);
        for s in [StrategyName::Greedy, StrategyName::Lookahead] {
            let mut o = opts(Mode::Full, s);
            o.time_budget_ms = 120_000;
            let out = run(&m, &o);
            assert!(count(&out, "cuts") >= out.report["internal"]["min_cuts"].as_u64().unwrap(), "{name}");
        }
    }
}

// ---- free separating planes (opt-in, params.free_planes) ----

fn free(strategy: StrategyName) -> Options {
    let mut o = opts(Mode::Full, strategy);
    o.params.insert("free_planes".into(), 1.0);
    o
}

#[test]
fn a_free_plane_separates_two_faces_that_only_cross_each_others_planes() {
    // a lies in z = 0, b stands in y = 0 beside it: each straddles the other's plane, they do not touch
    let a = vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0f32]];
    let b = vec![[3.0, 0.0, -1.0], [5.0, 0.0, -1.0], [5.0, 0.0, 1.0], [3.0, 0.0, 1.0f32]];
    let m = OwnedMesh::from_polygons(&[a, b], &[]);
    let o = opts(Mode::Full, StrategyName::Greedy);
    let with_face_planes = run(&m, &o);
    assert_eq!((count(&with_face_planes, "cuts"), count(&with_face_planes, "split_nodes")), (1, 1));
    assert!(with_face_planes.node_plane_poly.iter().zip(&with_face_planes.node_type).all(|(&p, &t)| t != 1 || p >= 0));

    let o = free(StrategyName::Greedy);
    let out = run(&m, &o);
    assert_eq!((count(&out, "cuts"), count(&out, "split_nodes"), count(&out, "polys_out")), (0, 1, 2));
    let i = out.node_type.iter().position(|&t| t == 1).unwrap();
    assert!(out.node_plane_poly[i] == -1 && out.node_plane[i] != [0.0; 4]);
    assert_clean(&m, &out, &o);
}

#[test]
fn free_planes_keep_every_model_correct_and_cut_no_more() {
    for name in CUT_MODELS {
        let m = model(name);
        for s in [StrategyName::Greedy, StrategyName::Lookahead] {
            let (mut o, mut p) = (free(s), opts(Mode::Full, s));
            (o.time_budget_ms, p.time_budget_ms) = (120_000, 120_000);
            let plain = run(&m, &p);
            let out = run(&m, &o);
            assert_clean(&m, &out, &o);
            assert_eq!(out.report["ok"], true, "{name}: {}", out.report["errors"]);
            assert!(count(&out, "cuts") <= count(&plain, "cuts"), "{name} {s:?}: {} cuts, {} without free planes", count(&out, "cuts"), count(&plain, "cuts"));
        }
    }
}

// ---- slivers and T-junctions (core.md section 8) ----

/// A floor quad in z = 0, and a card standing in the plane y = `y` that cuts it in two.
/// The card comes first, so on a tie its plane is the one chosen and the floor is cut.
fn card_and_floor(y: f32) -> Vec<Vec<[f32; 3]>> {
    vec![
        vec![[0.5, y, -1.0], [1.5, y, -1.0], [1.5, y, 1.0], [0.5, y, 1.0]],
        vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]],
    ]
}

fn warning_polys(out: &Output, code: &str) -> Option<Vec<u64>> {
    let w = out.report["warnings"].as_array().unwrap().iter().find(|w| w["code"] == code)?;
    Some(w["polys"].as_array().unwrap().iter().map(|p| p.as_u64().unwrap()).collect())
}

#[test]
fn a_fragment_far_smaller_than_its_face_is_counted_as_a_sliver() {
    let o = opts(Mode::Full, StrategyName::Greedy);
    let out = run(&OwnedMesh::from_polygons(&card_and_floor(0.01), &[]), &o);
    assert_eq!((count(&out, "cuts"), count(&out, "slivers")), (1, 1));
    assert_eq!(warning_polys(&out, "SLIVER"), Some(vec![1]));

    let out = run(&OwnedMesh::from_polygons(&card_and_floor(1.0), &[]), &o);
    assert_eq!((count(&out, "cuts"), count(&out, "slivers")), (1, 0));
    assert_eq!(warning_polys(&out, "SLIVER"), None);
}

#[test]
fn a_cut_that_ends_on_an_edge_of_an_uncut_neighbour_is_counted_as_a_t_junction() {
    // an opaque wall stands on the floor's edge x = 2; in partial mode it is never cut
    let mut polys = card_and_floor(1.0);
    polys.push(vec![[2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 2.0, 2.0], [2.0, 0.0, 2.0]]);
    let m = OwnedMesh::from_polygons(&polys, &[FLAG_TRANSLUCENT, FLAG_TRANSLUCENT, 0]);
    let out = run(&m, &opts(Mode::Partial, StrategyName::Greedy));
    assert_eq!((count(&out, "cuts"), count(&out, "t_junctions")), (1, 1));
    assert_eq!(warning_polys(&out, "T_JUNCTION"), Some(vec![2]));

    // without the wall the same cut ends on no other polygon's edge
    let out = run(&OwnedMesh::from_polygons(&card_and_floor(1.0), &[]), &opts(Mode::Full, StrategyName::Greedy));
    assert_eq!((count(&out, "cuts"), count(&out, "t_junctions")), (1, 0), "{}", out.report["counts"]);
    assert_eq!(warning_polys(&out, "T_JUNCTION"), None);
}

// ---- the grazing limit (params.graze, core.md 8.1) ----

fn grazing(strategy: StrategyName, graze: f64) -> Options {
    let mut o = opts(Mode::Full, strategy);
    o.params.insert("graze".into(), graze);
    o
}

#[test]
fn a_decal_just_in_front_of_a_wall_stays_ordered_under_the_grazing_limit() {
    let quad = |lo: f32, hi: f32, z: f32| vec![[lo, lo, z], [hi, lo, z], [hi, hi, z], [lo, hi, z]];
    // 0.0005 of the size in front of the wall, under both input orders: it does not cross the
    // wall's plane, so its side stays exact
    let (wall, decal) = (quad(0.0, 10.0, 0.0), quad(4.0, 6.0, 0.005));
    for (polys, want) in [([wall.clone(), decal.clone()], [0, 1]), ([decal, wall], [1, 0])] {
        let m = OwnedMesh::from_polygons(&polys, &[]);
        for s in [StrategyName::Greedy, StrategyName::Auto] {
            let o = grazing(s, 0.02);
            let out = run(&m, &o);
            assert_eq!(count(&out, "cuts"), 0);
            assert_eq!(out.node_list.iter().map(|&q| out.poly_source[q as usize]).collect::<Vec<_>>(), want);
            assert_clean(&m, &out, &o);
        }
    }
}

#[test]
fn a_face_that_reaches_only_a_little_through_a_plane_is_not_cut() {
    // a floor, and a card in x = 5, 6 wide, that reaches `reach` through it; the model is 10
    // across. The pieces are as large as squares with 1.7 % and 7.7 % of that
    let floor_and_card = |reach: f32| OwnedMesh::from_polygons(&[
        vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]],
        vec![[5.0, 2.0, -reach], [5.0, 8.0, -reach], [5.0, 8.0, 3.0], [5.0, 2.0, 3.0]],
    ], &[]);
    for (reach, exact, grazed) in [(0.005, 1, 0), (0.1, 1, 1)] {
        let m = floor_and_card(reach);
        for (graze, cuts) in [(0.0, exact), (0.02, grazed)] {
            let o = grazing(StrategyName::Greedy, graze);
            let out = run(&m, &o);
            assert_eq!((count(&out, "cuts"), out.report["graze"].as_f64()), (cuts, Some(graze)), "reach {reach}");
            assert_clean(&m, &out, &o);
            // judged without the allowance, the uncut sliver is what is wrong
            let mut exact = out.clone();
            exact.report["graze"] = 0.0.into();
            assert_eq!(check(&m, &exact, &o).ok(), cuts == 1, "reach {reach}, graze {graze}");
        }
    }
}

#[test]
fn the_grazing_limit_is_clamped_and_off_for_the_baselines() {
    for (given, used) in [(0.5, 0.1), (-1.0, 0.0), (f64::NAN, 0.0), (0.01, 0.01)] {
        assert_eq!(grazing(StrategyName::Greedy, given).graze(), used, "{given}");
    }
    let out = run(&model("foliage_cluster"), &grazing(StrategyName::BaselineQbsp, 0.01));
    assert_eq!(out.report["graze"], 0.0);
}

// ---- auto's second search (params.portfolio) ----

fn portfolio(threads: u32) -> Options {
    let mut o = opts(Mode::Full, StrategyName::Auto);
    o.params.insert("portfolio".into(), 1.0);
    o.threads = threads;
    o
}

#[test]
fn a_portfolio_gives_the_same_tree_with_one_and_four_threads() {
    let m = model("foliage_cluster");
    let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    for work_limit in [darkbsp::DEFAULT_WORK_LIMIT, 300_000] {
        let (mut one, mut four) = (portfolio(1), portfolio(4));
        (one.work_limit, four.work_limit) = (work_limit, work_limit);
        let (a, b) = (run(&m, &one), run(&m, &four));
        for key in ["score", "strategy_used", "search"] {
            assert_eq!(a.report[key], b.report[key], "{key}, limit {work_limit}");
        }
        assert_eq!(has_warning(&a, "WORK_LIMIT_REACHED"), work_limit == 300_000);
        assert_clean(&m, &a, &one);
        assert!(pgon_bytes(&a) <= pgon_bytes(&greedy));
        assert!(same_arrays(a, b), "limit {work_limit}");
    }
    // an explicit width holds for all five searches: with 1 they rate far fewer planes
    let work = |o: &Options| run(&m, o).report["search"]["work"].as_u64().unwrap();
    let mut narrow = portfolio(4);
    narrow.params.insert("lookahead_width".into(), 1.0);
    assert!(work(&narrow) < work(&portfolio(4)) / 2, "{} {}", work(&narrow), work(&portfolio(4)));
}

#[test]
fn cancel_ends_a_portfolio_build_soon_and_its_share_never_runs_backwards() {
    use std::sync::atomic::Ordering::Relaxed;
    let m = darkbsp::generate::cards(60, 1);
    let mut o = portfolio(4);
    o.params.insert("progress".into(), 1.0);
    let control = std::sync::Arc::new(darkbsp::control::Control::default());
    let inner = control.clone();
    let build = std::thread::spawn(move || darkbsp::build_with(&m.as_mesh(), &o, inner));
    // wait until the search threads are well at work: 1 % of the five work limits
    let mut last = 0;
    while last < 10 {
        assert!(!build.is_finished(), "the build ended before it could be cancelled");
        std::thread::sleep(std::time::Duration::from_millis(2));
        let share = control.share.load(Relaxed);
        assert!(share >= last, "share {last} -> {share}");
        last = share;
    }
    control.cancel.store(true, Relaxed);
    let t = std::time::Instant::now();
    let payload = build.join().expect_err("a cancelled build must not return");
    assert!(payload.is::<darkbsp::control::Cancelled>());
    assert!(t.elapsed().as_secs() < 30, "took {:?}", t.elapsed());
}
