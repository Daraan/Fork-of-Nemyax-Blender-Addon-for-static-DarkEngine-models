//! Stress tests on seeded random models (`darkbsp::generate`): whatever the input, the tree
//! strategies must build without a panic and pass the independent certificate.

mod common;

use common::*;
use darkbsp::generate;
use darkbsp::{Mode, StrategyName};

fn internal(out: &darkbsp::Output, key: &str) -> u64 {
    out.report["internal"][key].as_u64().unwrap()
}

#[test]
fn the_generators_are_seeded() {
    assert_eq!(generate::soup(40, 3).vertices, generate::soup(40, 3).vertices);
    assert_ne!(generate::soup(40, 3).vertices, generate::soup(40, 4).vertices);
    assert_eq!(generate::cards(10, 1).poly_flags.len(), 10);
    assert_eq!(generate::ring(8).poly_flags.len(), 8);
}

#[test]
fn two_crossing_faces_that_cannot_be_cut_end_the_build_and_not_the_process() {
    // both outlines go round twice, so each crosses the other's plane four times
    let twice = |q: [[f32; 3]; 4]| [q, q].concat();
    let a = twice([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]);
    let b = twice([[0.0, -1.0, -1.0], [0.0, 1.0, -1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0]]);
    let m = darkbsp::model_json::OwnedMesh::from_polygons(&[a, b], &[]);
    for s in [StrategyName::Greedy, StrategyName::Lookahead, StrategyName::Restarts] {
        let out = run(&m, &opts(Mode::Full, s));
        assert_eq!((internal(&out, "unresolved"), internal(&out, "uncuttable")), (1, 1), "{s:?}");
    }
}

#[test]
fn random_triangle_soups_always_get_a_clean_tree() {
    for seed in 0..25 {
        let (m, o) = (generate::soup(60, seed), opts(Mode::Full, StrategyName::Greedy));
        let out = run(&m, &o);
        assert_eq!(out.report["built"], true, "seed {seed}: {}", out.report["errors"]);
        assert_clean(&m, &out, &o);
        assert_eq!((internal(&out, "unresolved"), internal(&out, "uncuttable")), (0, 0), "seed {seed}");
        assert!(count(&out, "cuts") >= internal(&out, "min_cuts"), "seed {seed}");
    }
}

#[test]
fn random_foliage_cards_always_get_a_clean_tree_with_every_strategy() {
    for seed in 0..8 {
        let m = generate::cards(30, seed);
        for s in [StrategyName::Greedy, StrategyName::Lookahead, StrategyName::Restarts, StrategyName::BaselineQbsp] {
            let mut o = opts(Mode::Full, s);
            o.params.insert("restarts".into(), 4.0);
            o.params.insert("free_planes".into(), (seed % 2) as f64);
            let out = run(&m, &o);
            assert_clean(&m, &out, &o);
            assert_eq!((internal(&out, "unresolved"), internal(&out, "uncuttable")), (0, 0), "seed {seed} {s:?}");
        }
    }
}

#[test]
fn a_ring_of_panes_that_overlap_in_a_cycle_needs_a_cut_and_gets_a_clean_tree() {
    let (m, o) = (generate::ring(12), opts(Mode::Full, StrategyName::Greedy));
    let none = run(&m, &opts(Mode::Full, StrategyName::None));
    assert!(!check(&m, &none, &o).ok(), "the ring must not be orderable as one list");
    let out = run(&m, &o);
    assert!(count(&out, "cuts") > 0);
    assert_clean(&m, &out, &o);
}

#[test]
fn a_thousand_random_triangles_build_in_reasonable_time() {
    let (m, o) = (generate::soup(1000, 1), opts(Mode::Full, StrategyName::Greedy));
    let t = std::time::Instant::now();
    let out = run(&m, &o);
    assert_eq!(out.report["built"], true);
    assert_clean(&m, &out, &o);
    assert!(t.elapsed().as_secs() < 120, "took {:?}", t.elapsed());
}

// ---- the raster check against the certificate (core.md 6.3) ----

#[test]
fn a_tree_the_certificate_accepts_shows_no_error_to_the_rays() {
    let mut cases = vec![("soup", generate::soup(60, 5)), ("cards", generate::cards(20, 2)), ("ring", generate::ring(12))];
    // features has a child subobject: the rays follow the call. (subobjects is not here: its
    // knob sticks through its door, which no order can draw right.)
    for name in ["crossing_planes", "cyclic_quads", "foliage_cluster", "mixed", "nested_glass_boxes", "features"] {
        cases.push((name, model(name)));
    }
    for (name, m) in &cases {
        for (s, free) in [(StrategyName::Greedy, 0.0), (StrategyName::Greedy, 1.0), (StrategyName::Lookahead, 0.0), (StrategyName::BaselineQbsp, 0.0)] {
            let mut o = opts(Mode::Full, s);
            o.params.insert("free_planes".into(), free);
            let out = run(m, &o);
            assert_clean(m, &out, &o);
            let r = rays(m, &out, &o);
            assert!(r.views > 0, "{name}");
            assert_eq!((r.error_pixels, r.pairs.len()), (0, 0), "{name} {s:?} free {free}: {} bad views, pairs {:?}", r.bad_views, &r.pairs[..r.pairs.len().min(5)]);
        }
    }
}

#[test]
fn the_rays_see_what_the_certificate_rejects() {
    // one unsorted list, and the old exporter's flat list
    for (name, s) in [("crossing_planes", StrategyName::None), ("foliage_cluster", StrategyName::None), ("foliage_cluster", StrategyName::BaselineOld)] {
        let (m, o) = (model(name), opts(Mode::Full, s));
        let out = run(&m, &o);
        assert!(!check(&m, &out, &o).ok(), "{name}");
        assert!(rays(&m, &out, &o).error_pixels > 0, "{name} {s:?}");
    }
}

#[test]
fn the_rays_agree_with_partial_mode_under_the_z_buffer_model_only() {
    let (m, o) = (model("mixed"), opts(Mode::Partial, StrategyName::Greedy));
    let out = run(&m, &o);
    assert_eq!(rays(&m, &out, &o).error_pixels, 0);
    // read as a painter, the unordered opaque polygons of the same file are wrong
    let mut painter = o.clone();
    painter.traversal.depth = darkbsp::Depth::Painter;
    assert!(rays(&m, &out, &painter).error_pixels > 0);
}

#[test]
fn auto_takes_lookahead_when_greedy_is_over_the_polygon_budget_and_fits_with_it() {
    let m = generate::cards(60, 1);
    let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    assert_eq!(greedy.report["budgets"]["fits"], false, "the model must be one that greedy cannot fit");
    let mut o = opts(Mode::Full, StrategyName::Auto);
    // lookahead needs about 3 s here; the cap must not decide the result
    o.time_budget_ms = 120_000;
    let out = run(&m, &o);
    assert_eq!(out.report["strategy_used"], "lookahead");
    assert_eq!(out.report["ok"], true, "{}", out.report["errors"]);
    assert_clean(&m, &out, &o);
}

#[test]
fn random_models_with_a_grazing_limit_pass_the_widened_check() {
    for seed in 0..6 {
        for m in [generate::soup(60, seed), generate::cards(30, seed)] {
            for (s, graze) in [(StrategyName::Greedy, 0.002), (StrategyName::Greedy, 0.1), (StrategyName::Lookahead, 0.02), (StrategyName::Auto, 0.02)] {
                let mut o = opts(Mode::Full, s);
                o.params.insert("graze".into(), graze);
                o.params.insert("free_planes".into(), (seed % 2) as f64);
                let out = run(&m, &o);
                assert_clean(&m, &out, &o);
                assert_eq!((internal(&out, "unresolved"), internal(&out, "uncuttable")), (0, 0), "seed {seed} {s:?} {graze}");
            }
        }
    }
}

#[test]
fn auto_is_never_worse_than_greedy_on_random_models_with_or_without_a_portfolio() {
    // the order `auto` picks by: fits, then faces left unordered, then bytes
    let key = |out: &darkbsp::Output| {
        let b = &out.report["budgets"];
        (out.report["ok"] == false, internal(out, "unresolved") + internal(out, "uncuttable"), b["pgon_bytes"].as_u64().unwrap() + b["node_bytes"].as_u64().unwrap())
    };
    for seed in 0..6 {
        let m = generate::cards(20, seed);
        let greedy = run(&m, &opts(Mode::Full, StrategyName::Greedy));
        for portfolio in [0.0, 1.0] {
            let mut o = opts(Mode::Full, StrategyName::Auto);
            o.params.insert("portfolio".into(), portfolio);
            let out = run(&m, &o);
            assert!(key(&out) <= key(&greedy), "seed {seed}, portfolio {portfolio}: {:?} {:?}", key(&out), key(&greedy));
            assert_clean(&m, &out, &o);
        }
    }
}
