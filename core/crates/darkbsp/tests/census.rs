//! The measure-only counters of `params.census` (core.md 7.3): they must not change a tree,
//! and what they count must be consistent with the tree they were counted on.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, Options, Output, StrategyName, generate};

fn census(m: &OwnedMesh, s: StrategyName) -> (Output, Options) {
    let mut o = opts(Mode::Full, s);
    o.time_budget_ms = 120_000;
    o.params.insert("census".into(), 1.0);
    (run(m, &o), o)
}

fn n(out: &Output, key: &str) -> u64 {
    out.report["internal"]["census"][key].as_u64().unwrap_or_else(|| panic!("census.{key} in {}", out.report["internal"]))
}

fn cases() -> Vec<(String, OwnedMesh)> {
    let mut all: Vec<(String, OwnedMesh)> = ["crossing_planes", "cyclic_quads", "foliage_cluster", "mixed", "subobjects"].iter().map(|n| (n.to_string(), model(n))).collect();
    all.push(("cards".into(), generate::cards(25, 3)));
    all.push(("soup".into(), generate::soup(60, 5)));
    all
}

#[test]
fn the_census_is_off_by_default_and_changes_no_tree() {
    let m = model("foliage_cluster");
    let plain = run(&m, &opts(Mode::Full, StrategyName::Greedy));
    assert!(plain.report["internal"]["census"].is_null(), "{}", plain.report["internal"]);
    let (counted, _) = census(&m, StrategyName::Greedy);
    assert!(counted.report["internal"]["census"].is_object());
    assert_eq!((&plain.poly_source, &plain.loop_vertex, &plain.node_type, &plain.node_list, &plain.node_plane), (&counted.poly_source, &counted.loop_vertex, &counted.node_type, &counted.node_list, &counted.node_plane));
}

#[test]
fn the_counters_agree_with_the_tree_they_were_counted_on() {
    for (name, m) in cases() {
        let (out, _) = census(&m, StrategyName::Greedy);
        assert_eq!(n(&out, "cuts"), count(&out, "cuts"), "{name}");
        assert_eq!(n(&out, "split_nodes"), count(&out, "split_nodes"), "{name}");
        assert!(n(&out, "cutting_nodes") <= n(&out, "split_nodes"), "{name}");
        assert!(n(&out, "whole_strict") <= n(&out, "whole_loose") && n(&out, "whole_loose") <= n(&out, "cuts"), "{name}");
        assert!(n(&out, "cuts_other_group") <= n(&out, "cuts"), "{name}");
        for family in ["offset", "fixed"] {
            let f = &out.report["internal"]["census"][family];
            let get = |k: &str| f[k].as_u64().unwrap();
            assert!(get("zero_nodes") <= get("cheaper_nodes") && get("cheaper_nodes") <= n(&out, "cutting_nodes"), "{name} {family}");
            assert!(get("saved_untouching") <= get("cuts_saved") && get("cuts_saved") <= n(&out, "cuts"), "{name} {family}");
            assert!(get("saved_untouching") + out.report["internal"]["cuts_touching"].as_u64().unwrap() <= n(&out, "cuts"), "{name} {family}");
        }
    }
}

#[test]
fn the_cover_bound_is_between_the_old_bound_and_the_cuts_of_every_correct_tree() {
    for (name, m) in cases() {
        for s in [StrategyName::Greedy, StrategyName::Lookahead] {
            let (out, o) = census(&m, s);
            assert_clean(&m, &out, &o);
            let (lower, upper) = (n(&out, "cover_lower"), n(&out, "cover_upper"));
            assert!(out.report["internal"]["min_cuts"].as_u64().unwrap() <= lower && lower <= upper, "{name}: {}", out.report["internal"]);
            assert!(lower <= count(&out, "cuts"), "{name} {s:?}: bound {lower}, but a correct tree has {} cuts", count(&out, "cuts"));
        }
    }
}

#[test]
fn three_double_sided_cards_on_one_axis_need_four_cuts_and_the_cover_bound_says_so() {
    // upright cards through the z axis at 0, 60 and 120 degrees, each with both sides: every
    // side meets the four sides of the other two cards on the axis. The old bound says 2.
    let mut polys = Vec::new();
    for k in 0..3 {
        let a = std::f32::consts::PI * k as f32 / 3.0;
        let (c, s) = (a.cos(), a.sin());
        let q = vec![[-c, -s, -1.0], [c, s, -1.0], [c, s, 1.0], [-c, -s, 1.0]];
        polys.push(q.iter().rev().copied().collect());
        polys.push(q);
    }
    let m = OwnedMesh::from_polygons(&polys, &[]);
    let (out, o) = census(&m, StrategyName::Greedy);
    assert_clean(&m, &out, &o);
    assert_eq!((n(&out, "cover_lower"), n(&out, "cover_upper"), count(&out, "cuts")), (4, 4, 4), "{}", out.report["internal"]);
}

#[test]
fn lookahead_logs_the_planes_it_rated_and_greedy_logs_none() {
    let m = model("foliage_cluster");
    let rows = |s| census(&m, s).0.report["internal"]["census"]["picks"].as_array().unwrap().clone();
    assert!(rows(StrategyName::Greedy).is_empty());
    let rated = rows(StrategyName::Lookahead);
    assert!(rated.len() > 20, "{}", rated.len());
    // per node at least two rows, exactly one of them chosen and one greedy's
    let (chosen, greedy): (u64, u64) = rated.iter().fold((0, 0), |(c, g), r| (c + r[7].as_u64().unwrap(), g + r[1].as_u64().unwrap()));
    assert!(chosen == greedy && chosen >= 1 && rated.len() as u64 >= 2 * chosen, "{chosen} {greedy} {}", rated.len());
}
