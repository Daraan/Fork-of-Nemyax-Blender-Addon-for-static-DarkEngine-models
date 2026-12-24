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
