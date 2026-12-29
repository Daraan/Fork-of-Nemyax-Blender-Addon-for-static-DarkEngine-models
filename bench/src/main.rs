//! Benchmark (core.md section 7): model x strategy x mode, each result checked by the
//! independent certificate.
//!
//!     cargo run --release -- [--strategies a,b] [--modes full,partial] [--out DIR] MODEL.json|DIR|gen:soup:N:SEED|gen:cards:N:SEED|gen:ring:N ...
//!
//! Models are session A's test models or IR dumps (`tests/fixtures/ir/*.json.gz`, unpacked).
//! Writes `results.jsonl` and `summary.md` to --out (default `bench/out`, git-ignored) and
//! prints the summary. Every "0 violations" is relative to the traversal model (H0).

use std::fmt::Write as _;
use std::path::PathBuf;

use darkbsp::model_json::OwnedMesh;
use darkbsp::{FLAG_TRANSLUCENT, Mode, Options, Output, StrategyName, build};
use order_check::{Model, Traversal, certify, raster, raster_inside};
use serde_json::{Value, json};

/// Certificate (hard, band, structure), raster check (rays with a wrong order) and the pairs of
/// written faces that may be drawn in the wrong order. `ray_errors` and `top_errors` are seen
/// from outside the model, `inside_errors` from inside its bounding box.
fn check(m: &OwnedMesh, out: &Output, o: &Options) -> Value {
    let vertices: Vec<[f32; 3]> = m.vertices.iter().chain(&out.new_vertices).copied().collect();
    let poly_plane: Vec<[f32; 4]> = out.poly_source.iter().map(|&s| out.input_planes[s as usize]).collect();
    let translucent: Vec<bool> = out.poly_source.iter().map(|&s| m.poly_flags[s as usize] & FLAG_TRANSLUCENT != 0).collect();
    let t = &o.traversal;
    let (subobj_parent, subobj_matrix) = m.as_mesh().placement();
    let model = Model {
            vertices: &vertices, poly_loop_start: &out.poly_loop_start, loop_vertex: &out.loop_vertex,
            poly_plane: &poly_plane, poly_translucent: &translucent, node_type: &out.node_type,
            node_a: &out.node_a, node_b: &out.node_b, node_plane: &out.node_plane,
            node_list_start: &out.node_list_start, node_list: &out.node_list,
            node_before: &out.node_before, subobj_node: &out.subobj_node,
            subobj_parent: &subobj_parent, subobj_matrix: &subobj_matrix,
        };
    let traversal = Traversal {
            plane_d_sign: t.plane_d_sign,
            eye_front_first_behind: t.eye_front_first == darkbsp::EyeFrontFirst::Behind,
            list_reverse: t.list_order == darkbsp::ListOrder::Reverse,
            zbuffer_opaque: t.zbuffer_opaque(o.mode),
            epsilon: o.epsilon,
            warp_band: o.warp_band(),
            graze: out.report["graze"].as_f64().unwrap_or(0.0),
        };
    let v = certify(&model, &traversal);
    let (r, inner) = (raster(&model, &traversal, 48, 40), raster_inside(&model, &traversal, 48, 40));
    json!({ "hard": v.hard_total, "band": v.band, "structure": v.structure.len(), "ray_errors": r.error_pixels, "top_errors": r.top_errors,
            "inside_errors": inner.error_pixels, "wrong_pairs": v.wrong_total })
}

fn main() {
    let mut strategies = vec!["none".to_string(), "greedy".to_string()];
    let mut modes = vec!["full".to_string(), "partial".to_string()];
    let mut out_dir = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/out"));
    let mut models: Vec<PathBuf> = Vec::new();
    let (mut params, mut seed, mut time_ms) = (std::collections::BTreeMap::new(), 0u64, 0u64);
    let mut work = darkbsp::DEFAULT_WORK_LIMIT;
    let mut args = std::env::args().skip(1);
    let list = |s: Option<String>| s.expect("value").split(',').map(String::from).collect::<Vec<_>>();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--strategies" => strategies = list(args.next()),
            "--modes" => modes = list(args.next()),
            "--out" => out_dir = args.next().expect("value").into(),
            "--seed" => seed = args.next().expect("value").parse().expect("seed"),
            "--time" => time_ms = args.next().expect("value").parse().expect("milliseconds"),
            "--work" => work = args.next().expect("value").parse().expect("work units"),
            "--param" => {
                let kv = args.next().expect("value");
                let (k, v) = kv.split_once('=').expect("--param name=value");
                params.insert(k.to_string(), v.parse::<f64>().expect("number"));
            }
            p => {
                let p = PathBuf::from(p);
                if p.is_dir() {
                    let mut found: Vec<PathBuf> = std::fs::read_dir(&p).expect("model directory").filter_map(|e| Some(e.ok()?.path()))
                        .filter(|f| f.extension().is_some_and(|x| x == "json")).collect();
                    found.sort();
                    models.extend(found);
                } else {
                    models.push(p);
                }
            }
        }
    }
    if models.is_empty() {
        eprintln!("usage: bench [--strategies a,b] [--modes full,partial] [--seed N] [--work N] [--time MS] [--param name=value]... [--out DIR] MODEL.json|DIR|gen:soup:N:SEED|gen:cards:N:SEED|gen:ring:N ...");
        std::process::exit(2);
    }
    let mut jsonl = String::new();
    let mut md = String::from(
        "| model | mode | strategy | faces in | faces out | cuts | new verts | pgon bytes | node bytes | splits | depth | hard | band | ok | ms | cuts touching | pairs straddling each other | of those touching | cuts needed at least | ray errors | wrong pairs |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for path in &models {
        // "gen:soup:N:SEED", "gen:cards:N:SEED" and "gen:ring:N" are generated, not read
        let spec = path.to_string_lossy().to_string();
        let part: Vec<&str> = spec.split(':').collect();
        let num = |i: usize| part.get(i).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
        let (name, mesh) = match (part[0], part.get(1).copied()) {
            ("gen", Some("soup")) => (spec.replace(':', "_"), darkbsp::generate::soup(num(2) as usize, num(3))),
            ("gen", Some("cards")) => (spec.replace(':', "_"), darkbsp::generate::cards(num(2) as usize, num(3))),
            ("gen", Some("ring")) => (spec.replace(':', "_"), darkbsp::generate::ring(num(2) as usize)),
            _ => match OwnedMesh::load(path) {
                Ok(m) => (path.file_stem().unwrap().to_string_lossy().replace(".none", ""), m),
                Err(e) => {
                    eprintln!("skip {e}");
                    continue;
                }
            },
        };
        for mode in &modes {
            for strategy in &strategies {
                let mode_v: Mode = serde_json::from_value(json!(mode)).unwrap_or_else(|_| panic!("unknown mode {mode}"));
                let strat_v: StrategyName = serde_json::from_value(json!(strategy)).unwrap_or_else(|_| panic!("unknown strategy {strategy}"));
                let mut o = Options::new(mode_v, strat_v);
                (o.seed, o.time_budget_ms, o.work_limit, o.params) = (seed, time_ms, work, params.clone());
                let t = std::time::Instant::now();
                let out = build(&mesh.as_mesh(), &o).expect("well-formed model");
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                let r = &out.report;
                let checked = if r["built"] == true { check(&mesh, &out, &o) } else {
                    json!({ "hard": -1, "band": -1, "structure": -1, "ray_errors": -1, "top_errors": -1, "inside_errors": -1, "wrong_pairs": -1 })
                };
                let [hard, band, structure, ray_errors, wrong_pairs] = ["hard", "band", "structure", "ray_errors", "wrong_pairs"].map(|k| checked[k].as_i64().unwrap());
                let (c, b) = (&r["counts"], &r["budgets"]);
                let codes: Vec<&str> = r["errors"].as_array().unwrap().iter().filter_map(|e| e["code"].as_str()).collect();
                // under the relaxed cut rule wrong pairs are expected and counted, not a failure
                let ok = if r["ok"] == true && (hard == 0 || r["cut_rule"] == 1.0) && structure == 0 { "yes".to_string() } else { format!("NO {}", codes.join(",")) };
                writeln!(md, "| {name} | {mode} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {hard} | {band} | {ok} | {ms:.0} | {} | {} | {} | {} | {ray_errors} | {wrong_pairs} |",
                    strategy, c["polys_in"], c["polys_out"], c["cuts"], c["verts_new"],
                    b["pgon_bytes"], b["node_bytes"], c["split_nodes"], c["depth_max"],
                    r["internal"]["cuts_touching"], r["internal"]["mutual_pairs"], r["internal"]["mutual_touching"], r["internal"]["min_cuts"]).unwrap();
                let row: Value = json!({ "model": name, "mode": mode, "strategy": strategy, "traversal": r["traversal"],
                    "counts": c, "budgets": b, "internal": r["internal"], "errors": codes,
                    "warnings": r["warnings"].as_array().unwrap().iter().filter_map(|w| w["code"].as_str()).collect::<Vec<_>>(),
                    "strategy_used": r["strategy_used"], "restarts_done": r["restarts_done"], "seed": seed, "time_budget_ms": time_ms, "work_limit": work, "params": params,
                    "check": checked, "ms": ms });
                writeln!(jsonl, "{row}").unwrap();
            }
        }
    }
    std::fs::create_dir_all(&out_dir).expect("output directory");
    std::fs::write(out_dir.join("results.jsonl"), jsonl).expect("results.jsonl");
    std::fs::write(out_dir.join("summary.md"), &md).expect("summary.md");
    print!("{md}");
}
