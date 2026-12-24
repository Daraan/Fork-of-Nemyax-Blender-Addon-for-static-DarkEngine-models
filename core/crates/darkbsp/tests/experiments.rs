//! The opt-in experiments of core.md 7.3: `params.keep_whole` (a face that crosses a split
//! plane stays whole where no pair is drawn wrongly for it) and `params.sweep_planes` (planes
//! that cut nothing along the normals of the node's faces and 13 fixed directions). Every
//! tree must pass the certificate and the ray check, which knows nothing of either rule.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, Options, Output, StrategyName, generate};

fn built(m: &OwnedMesh, s: StrategyName, params: &[&str]) -> (Output, Options) {
    let mut o = opts(Mode::Full, s);
    o.time_budget_ms = 120_000;
    for p in params {
        o.params.insert(p.to_string(), 1.0);
    }
    (run(m, &o), o)
}

/// Builds with the parameters, checks the tree both ways and returns its cuts.
fn cuts(name: &str, m: &OwnedMesh, s: StrategyName, params: &[&str]) -> u64 {
    let (out, o) = built(m, s, params);
    assert_eq!(out.report["ok"], true, "{name} {s:?} {params:?}: {}", out.report["errors"]);
    assert_clean(m, &out, &o);
    assert_eq!(rays(m, &out, &o).error_pixels, 0, "{name} {s:?} {params:?}");
    count(&out, "cuts")
}

fn simple(name: &str) -> OwnedMesh {
    OwnedMesh::load(format!("{}/../../../bench/models/{name}.json", env!("CARGO_MANIFEST_DIR"))).expect("bench model")
}

fn clusters() -> Vec<(String, OwnedMesh)> {
    let mut all = vec![("foliage_cluster".to_string(), model("foliage_cluster")), ("mixed".into(), model("mixed")), ("shrub".into(), simple("shrub"))];
    for seed in 1..=3 {
        all.push((format!("cards {seed}"), generate::cards(25, seed)));
        all.push((format!("soup {seed}"), generate::soup(80, seed)));
    }
    all
}

#[test]
fn both_experiments_are_off_by_default() {
    let m = model("foliage_cluster");
    let (plain, o) = built(&m, StrategyName::Greedy, &[]);
    assert_eq!(plain.report["internal"]["kept_whole"], 0);
    // every face of an ordinary tree lies on its own child's side
    assert_eq!(check(&m, &plain, &o).overhang, 0);
    let mut zero = o.clone();
    zero.params.insert("keep_whole".into(), 0.0);
    zero.params.insert("sweep_planes".into(), 0.0);
    assert_eq!((&run(&m, &zero).node_list, &run(&m, &zero).loop_vertex), (&plain.node_list, &plain.loop_vertex));
}

#[test]
fn faces_kept_whole_pass_both_checks_and_save_cuts() {
    for s in [StrategyName::Greedy, StrategyName::Lookahead] {
        let (mut before, mut after) = (0, 0);
        for (name, m) in clusters() {
            let (plain, kept) = (cuts(&name, &m, s, &[]), cuts(&name, &m, s, &["keep_whole"]));
            println!("{s:?} {name}: {plain} -> {kept}");
            before += plain;
            after += kept;
        }
        assert!(after < before, "{s:?}: {before} -> {after}");
    }
    // a face really is left across a plane, and the certificate sees it
    let m = model("foliage_cluster");
    let (out, o) = built(&m, StrategyName::Greedy, &["keep_whole"]);
    assert!(out.report["internal"]["kept_whole"].as_u64().unwrap() > 0);
    assert!(check(&m, &out, &o).overhang > 0);
}

#[test]
fn sweep_planes_pass_both_checks_and_save_cuts() {
    for s in [StrategyName::Greedy, StrategyName::Lookahead] {
        let (mut before, mut after) = (0, 0);
        for (name, m) in clusters() {
            let (plain, swept) = (cuts(&name, &m, s, &[]), cuts(&name, &m, s, &["sweep_planes"]));
            println!("{s:?} {name}: {plain} -> {swept}");
            before += plain;
            after += swept;
        }
        assert!(after < before, "{s:?}: {before} -> {after}");
    }
    // separate bottles: no face plane passes between them, a swept plane does
    let m = simple("bottles_in_crate");
    assert_eq!(cuts("bottles", &m, StrategyName::Greedy, &["sweep_planes"]), 0);
    let (out, _) = built(&m, StrategyName::Greedy, &["sweep_planes"]);
    let free: Vec<[f32; 4]> = (0..out.node_type.len()).filter(|&i| out.node_type[i] == 1 && out.node_plane_poly[i] < 0 && out.node_plane[i] != [0.0; 4]).map(|i| out.node_plane[i]).collect();
    assert!(!free.is_empty() && free.iter().flatten().all(|x| x.to_bits() != (-0.0f32).to_bits()), "{free:?}");
}

#[test]
fn both_experiments_together_pass_both_checks_and_respect_the_lower_bound() {
    for (name, m) in clusters() {
        for s in [StrategyName::Greedy, StrategyName::Lookahead] {
            let n = cuts(&name, &m, s, &["keep_whole", "sweep_planes", "free_planes", "census"]);
            let (out, _) = built(&m, s, &["keep_whole", "sweep_planes", "free_planes", "census"]);
            let bound = out.report["internal"]["census"]["cover_lower"].as_u64().unwrap();
            assert!(bound <= n, "{name} {s:?}: bound {bound}, cuts {n}");
        }
    }
}
