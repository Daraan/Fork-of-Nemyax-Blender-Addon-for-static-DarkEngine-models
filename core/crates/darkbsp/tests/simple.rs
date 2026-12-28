//! The simple benchmark models (`bench/models`): clean objects for which a perfect result can
//! be reasoned out. The expected cut counts are the claims of `bench/models/README.md`.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, StrategyName};

fn simple(name: &str) -> OwnedMesh {
    OwnedMesh::load(format!("{}/../../../bench/models/{name}.json", env!("CARGO_MANIFEST_DIR"))).expect("bench model")
}

/// (model, cuts a perfect tree needs in full mode, in partial mode)
const CLAIMS: [(&str, u64, u64); 9] = [
    ("window", 0, 0), ("glass_table", 0, 0), ("lantern", 2, 2), ("banners", 2, 2),
    ("potted_plant", 4, 4), ("twin_doors", 4, 4), ("tree_tiers", 8, 6), ("fence", 10, 10), ("chandelier", 12, 12),
];

fn cuts(name: &str, mode: Mode, s: StrategyName) -> (u64, u64) {
    cuts_with(name, mode, s, false)
}

fn cuts_with(name: &str, mode: Mode, s: StrategyName, free_planes: bool) -> (u64, u64) {
    let (m, mut o) = (simple(name), opts(mode, s));
    o.time_budget_ms = 120_000;
    o.params.insert("free_planes".into(), free_planes as u8 as f64);
    let out = run(&m, &o);
    assert_eq!(out.report["ok"], true, "{name}: {}", out.report["errors"]);
    assert_clean(&m, &out, &o);
    assert_eq!(rays(&m, &out, &o).error_pixels, 0, "{name} {mode:?} {s:?}");
    (count(&out, "cuts"), out.report["internal"]["min_cuts"].as_u64().unwrap())
}

#[test]
fn the_lower_bound_never_exceeds_the_cuts_of_a_correct_tree() {
    for (name, _, _) in CLAIMS.iter().chain(&[("shrub", 22, 22), ("bottles_in_crate", 0, 0)]) {
        for mode in [Mode::Full, Mode::Partial] {
            for s in [StrategyName::Greedy, StrategyName::Lookahead] {
                let (cuts, bound) = cuts(name, mode, s);
                assert!(bound <= cuts, "{name} {mode:?} {s:?}: bound {bound}, but a correct tree has {cuts} cuts");
            }
        }
    }
}

#[test]
fn greedy_reaches_the_reasoned_minimum_on_every_simple_model() {
    for (name, full, partial) in CLAIMS {
        assert_eq!((cuts(name, Mode::Full, StrategyName::Greedy).0, cuts(name, Mode::Partial, StrategyName::Greedy).0), (full, partial), "{name}");
    }
}

#[test]
fn separate_bottles_need_no_cut_once_free_planes_are_allowed() {
    // no face plane passes between the bottles without cutting one, so face planes alone
    // leave cuts; a plane that is no face's plane does it
    assert_eq!(cuts_with("bottles_in_crate", Mode::Full, StrategyName::Greedy, true).0, 0);
    assert!(cuts("bottles_in_crate", Mode::Full, StrategyName::Greedy).0 > 0);
    assert_eq!(cuts("bottles_in_crate", Mode::Partial, StrategyName::Greedy).0, 0);
}

#[test]
fn a_free_plane_is_written_without_negative_zeros() {
    // the writer de-duplicates normals byte-wise: (-0, 1, -0) next to a face's (0, 1, 0)
    // would cost an extra normal entry
    let (m, mut o) = (simple("bottles_in_crate"), opts(Mode::Full, StrategyName::Greedy));
    o.params.insert("free_planes".into(), 1.0);
    let out = run(&m, &o);
    let free: Vec<[f32; 4]> = (0..out.node_type.len()).filter(|&i| out.node_type[i] == 1 && out.node_plane_poly[i] < 0 && out.node_plane[i] != [0.0; 4]).map(|i| out.node_plane[i]).collect();
    assert!(!free.is_empty());
    assert!(free.iter().flatten().all(|x| x.to_bits() != (-0.0f32).to_bits()), "{free:?}");
}

#[test]
fn the_shrub_needs_two_cuts_per_crossing_and_lookahead_finds_them() {
    assert_eq!(cuts("shrub", Mode::Full, StrategyName::Lookahead).0, 22);
    assert!(cuts("shrub", Mode::Full, StrategyName::Greedy).0 >= 22);
}
