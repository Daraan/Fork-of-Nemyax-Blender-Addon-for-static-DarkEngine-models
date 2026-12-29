//! Timing and an output digest per model and setting, to check that a speed-up keeps the output.
//!
//!     cargo run --release --example perf -- [--work N] [--only a,b] [--param k=v] MODEL.json ... > now.txt
//!
//! One line per model and setting: digest, milliseconds, polygon bytes, cuts, search work. The
//! digest covers every output array and the report without its timings, so two runs that print
//! the same digests built the same file. Compare the lines without the milliseconds.

use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, Options, Output, OwnLists, StrategyName, build};

fn digest(out: &Output) -> u64 {
    let mut report = out.report.clone();
    report.as_object_mut().map(|r| r.remove("timing_ms"));
    if let Some(c) = report["internal"].get_mut("census").and_then(|c| c.as_object_mut()) {
        c.remove("seconds");
    }
    let mut h = DefaultHasher::new();
    format!("{:?}", Output { report: serde_json::Value::Null, ..out.clone() }).hash(&mut h);
    report.to_string().hash(&mut h);
    h.finish()
}

fn main() {
    let (mut work, mut only, mut models) = (darkbsp::DEFAULT_WORK_LIMIT, Vec::<String>::new(), Vec::new());
    let mut extra: Vec<(String, f64)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--work" => work = args.next().expect("value").parse().expect("work units"),
            "--only" => only = args.next().expect("value").split(',').map(String::from).collect(),
            // overrides a parameter in every setting
            "--param" => {
                let kv = args.next().expect("name=value");
                let (k, v) = kv.split_once('=').expect("name=value");
                extra.push((k.to_string(), v.parse().expect("number")));
            }
            p => models.push(p.to_string()),
        }
    }
    // the add-on's export settings (addon/dark_bin/bsp_adapter.py), and variants of them
    let addon = [("free_planes", 1.0), ("sweep_planes", 1.0), ("search_reach", 1.5)];
    let settings: Vec<(&str, Mode, StrategyName, Vec<(&str, f64)>, OwnLists)> = vec![
        ("greedy", Mode::Full, StrategyName::Greedy, addon.to_vec(), OwnLists::BeforeChildrenAfter),
        ("auto", Mode::Full, StrategyName::Auto, addon.to_vec(), OwnLists::BeforeChildrenAfter),
        ("auto_partial", Mode::Partial, StrategyName::Auto, addon.to_vec(), OwnLists::BeforeChildrenAfter),
        ("relaxed", Mode::Full, StrategyName::Auto, [&addon[..], &[("cut_rule", 1.0), ("min_part", 0.05)]].concat(), OwnLists::BeforeChildrenAfter),
        ("graze", Mode::Full, StrategyName::Auto, [&addon[..], &[("graze", 0.01)]].concat(), OwnLists::BeforeChildrenAfter),
        ("portfolio", Mode::Full, StrategyName::Auto, [&addon[..], &[("portfolio", 1.0)]].concat(), OwnLists::BeforeChildrenAfter),
        ("lookahead", Mode::Full, StrategyName::Lookahead, addon.to_vec(), OwnLists::BeforeChildrenAfter),
        ("restarts", Mode::Full, StrategyName::Restarts, vec![("restarts", 8.0)], OwnLists::BeforeChildrenAfter),
        ("sweep2", Mode::Full, StrategyName::Greedy, vec![("sweep_planes", 2.0)], OwnLists::BeforeChildrenAfter),
        ("before_only", Mode::Full, StrategyName::Greedy, addon.to_vec(), OwnLists::BeforeOnly),
        ("untrusted", Mode::Full, StrategyName::Greedy, addon.to_vec(), OwnLists::Untrusted),
        ("qbsp", Mode::Full, StrategyName::BaselineQbsp, Vec::new(), OwnLists::BeforeChildrenAfter),
        ("census", Mode::Full, StrategyName::Greedy, vec![("census", 1.0)], OwnLists::BeforeChildrenAfter),
    ];
    for path in &models {
        let mesh = OwnedMesh::load(path).unwrap_or_else(|e| panic!("{e}"));
        let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().to_string();
        for (label, mode, strategy, params, own_lists) in &settings {
            if !only.is_empty() && !only.iter().any(|o| o == label) {
                continue;
            }
            let mut o = Options::new(*mode, *strategy);
            o.work_limit = work;
            o.traversal.own_lists = *own_lists;
            o.params = params.iter().map(|&(k, v)| (k.to_string(), v)).chain(extra.iter().cloned()).collect::<BTreeMap<_, _>>();
            let t = std::time::Instant::now();
            let out = build(&mesh.as_mesh(), &o).expect("well-formed model");
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let r = &out.report;
            // census: seconds in conflict graphs, the rest of the node analysis, picks, partitions
            let seconds = r["internal"].get("census").map(|c| format!("  seconds {}", c["seconds"])).unwrap_or_default();
            let t = &r["timing_ms"];
            let phases = ["validate", "build", "emit"].map(|k| format!("{:.0}", t[k].as_f64().unwrap_or(0.0))).join("/");
            println!("{name:24} {label:13} {:016x} {:>9.0} ms  pgon {:>6}  cuts {:>5}  work {}  validate/build/emit {phases}{seconds}",
                digest(&out), ms, r["budgets"]["pgon_bytes"], r["counts"]["cuts"], r["search"]["work"]);
        }
    }
}
