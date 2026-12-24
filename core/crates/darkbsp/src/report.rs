//! The build pipeline and the report (core.md 3.3). Report shape and code order are the same
//! as the pure-Python stub's.

use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::geom::{Geo, Poly, PolyId};
use crate::strategy::{BaselineOld, BaselineQbsp, Env, Greedy, Lookahead, NoSort, Restarts, Stats, Strategy, Tree};
use crate::{Depth, FLAG_TRANSLUCENT, FLAG_UNTEXTURED, InputError, MAX_TIME_BUDGET_MS, Mesh, Mode, Options, Output, OwnLists, StrategyName, VERSION, emit, validate};

fn entry(code: &str, polys: &[u32], msg: String) -> Value {
    json!({ "code": code, "polys": polys, "msg": msg })
}

fn param(o: &Options, name: &str, default: f64) -> f64 {
    o.params.get(name).copied().unwrap_or(default)
}

/// The search of `restarts` and of `auto` (core.md 5.3). Tuned by `params`: `restarts`,
/// `top_k`, `temperature`.
fn restarts(o: &Options, deadline: Instant) -> Restarts {
    Restarts {
        count: param(o, "restarts", 64.0).max(1.0) as usize,
        top_k: param(o, "top_k", 4.0).max(1.0) as usize,
        temperature: param(o, "temperature", 40.0).max(1e-9),
        seed: o.seed,
        threads: o.threads as usize,
        deadline,
    }
}

/// `auto` starts as greedy; `run` adds the search if the result is over a budget.
fn pick(o: &Options, deadline: Instant) -> Box<dyn Strategy> {
    match o.strategy {
        StrategyName::None => Box::new(NoSort),
        StrategyName::Greedy | StrategyName::Auto => Box::new(Greedy),
        StrategyName::Lookahead => {
            Box::new(Lookahead { width: param(o, "lookahead_width", 8.0).max(1.0) as usize, depth: param(o, "lookahead_depth", 1e9).max(0.0) as usize })
        }
        StrategyName::Restarts => Box::new(restarts(o, deadline)),
        StrategyName::BaselineOld => Box::new(BaselineOld),
        StrategyName::BaselineQbsp => Box::new(BaselineQbsp),
    }
}

/// One complete build with one strategy.
struct Built {
    geo: Geo,
    stats: Stats,
    sub_cuts: Vec<u64>,
    e: emit::Emitted,
    t_build: f64,
    t_emit: f64,
}

pub fn run(m: &Mesh, o: &Options) -> Result<Output, InputError> {
    let t0 = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
    let (p_count, s_count, v_count) = (m.poly_flags.len(), m.subobjects.len(), m.vertices.len());
    let corners = |p: usize| (m.poly_loop_start[p + 1] - m.poly_loop_start[p]) as u64;
    let rec_size = |p: usize| 13 + if m.poly_flags[p] & FLAG_UNTEXTURED != 0 { 4 } else { 6 } * corners(p);

    let deadline = t0 + Duration::from_millis(o.time_budget_ms.min(MAX_TIME_BUDGET_MS));
    let strategy = pick(o, deadline);
    let (mut warnings, mut errors): (Vec<Value>, Vec<Value>) = (Vec::new(), Vec::new());
    let want = if o.mode == Mode::Partial { Depth::ZbufferOpaque } else { Depth::Painter };
    if o.traversal.depth != Depth::Auto && o.traversal.depth != want {
        warnings.push(entry("DEPTH_MODE_MISMATCH", &[], format!("mode {:?} is checked as {:?}", o.mode, o.traversal.depth)));
    }
    if o.time_budget_ms > MAX_TIME_BUDGET_MS {
        warnings.push(entry("TIME_BUDGET_CLAMPED", &[], format!("time_budget_ms {} clamped to {MAX_TIME_BUDGET_MS}", o.time_budget_ms)));
    }

    let mut by_sub: Vec<Vec<u32>> = vec![Vec::new(); s_count];
    for p in 0..p_count {
        by_sub[m.poly_subobject[p] as usize].push(p as u32);
    }
    let val = validate::validate(m, &by_sub, o);
    for (code, polys) in &val.errors {
        errors.push(entry(code, polys, format!("{} polygon(s)", polys.len())));
    }
    if o.mode == Mode::Partial && o.traversal.own_lists == OwnLists::Untrusted {
        errors.push(entry("MODE_UNSUPPORTED", &[], "partial mode needs split-node lists; own_lists is 'untrusted'".into()));
    }
    if !val.off_plane.is_empty() {
        warnings.push(entry("OFF_PLANE", &val.off_plane, format!("{} warped face(s) kept, worst {:.4}", val.off_plane.len(), val.max_dev)));
    }
    let t_validate = ms(t0);
    let input_bytes: u64 = (0..p_count).map(rec_size).sum();
    let mode = serde_json::to_value(o.mode).unwrap();
    let base = |ok: bool, built: bool, budgets: Value, counts: Value, per_sub: Value, timing: Value, internal: Value, warnings: Vec<Value>, errors: Vec<Value>| {
        json!({
            "ok": ok, "built": built, "backend": "native", "version": VERSION, "mode": mode,
            "strategy_used": strategy.name(), "seed": o.seed, "restarts_done": 0,
            "traversal": o.traversal, "budgets": budgets, "counts": counts, "per_subobject": per_sub,
            "timing_ms": timing, "self_check": Value::Null, "internal": internal,
            "warnings": warnings, "errors": errors,
        })
    };
    let counts = |polys_out: u64, cuts: u64, verts_new: u64, nodes: [u64; 4], depth: (u64, f64), stats: &Stats| {
        json!({
            "polys_in": p_count, "polys_out": polys_out, "cuts": cuts, "verts_new": verts_new,
            "split_nodes": nodes[0], "fork_nodes": nodes[1], "raw_nodes": nodes[2], "call_nodes": nodes[3],
            "depth_max": depth.0, "depth_mean": depth.1,
            "conflict_edges": stats.conflict_edges, "cyclic_sccs": stats.cyclic_sccs,
            "slivers": 0, "t_junctions": 0, "max_off_plane": val.max_dev,
        })
    };
    if !errors.is_empty() {
        // no build, every array empty (core.md 3.3)
        let budgets = json!({ "pgon_bytes": input_bytes, "pgon_limit": o.pgon_limit, "node_bytes": 0,
            "node_limit": o.node_limit, "verts": v_count, "vert_limit": 65535, "fits": false });
        let report = base(false, false, budgets, counts(0, 0, 0, [0; 4], (0, 0.0), &Stats::default()), json!([]),
                          json!({ "validate": t_validate, "total": ms(t0) }), Value::Null, warnings, errors);
        return Ok(Output { report, ..Default::default() });
    }

    let attempt = |strategy: &dyn Strategy| -> Built {
        let mut loop_id = 0u32;
        let polys: Vec<Poly> = (0..p_count)
            .map(|p| {
                let (a, b) = (m.poly_loop_start[p] as usize, m.poly_loop_start[p + 1] as usize);
                let poly = Poly { verts: m.loop_vertex[a..b].to_vec(), corners: (loop_id..loop_id + (b - a) as u32).collect(), src: p as u32 };
                loop_id += (b - a) as u32;
                poly
            })
            .collect();
        let mut geo = Geo::new(
            m.vertices.iter().map(|v| v.map(|x| x as f64)).collect(),
            val.planes.iter().map(|pl| pl.map(|x| x as f64)).collect(),
            val.dev.clone(),
            polys,
        );
        let t1 = Instant::now();
        let mut stats = Stats::default();
        let (mut trees, mut opaque, mut sub_cuts): (Vec<Tree>, Vec<Vec<PolyId>>, Vec<u64>) = (Vec::new(), Vec::new(), Vec::new());
        for (s, polys) in by_sub.iter().enumerate() {
            // partial mode: opaque polygons are drawn first, unordered and uncut; the tree
            // covers the translucent ones only
            let ordered = |p: &&u32| o.mode == Mode::Full || m.poly_flags[**p as usize] & FLAG_TRANSLUCENT != 0;
            let set: Vec<PolyId> = polys.iter().filter(ordered).copied().collect();
            opaque.push(polys.iter().filter(|p| !ordered(p)).copied().collect());
            let cuts_before = geo.cuts;
            let mut env = Env { geo: &mut geo, flags: m.poly_flags, eps: val.eps[s], subobject: s as u32, own_lists: o.traversal.own_lists,
                                free_planes: param(o, "free_planes", 0.0) >= 1.0, stats: &mut stats };
            trees.push(strategy.build(set, &mut env));
            sub_cuts.push((geo.cuts - cuts_before) as u64);
        }
        let t_build = ms(t1);
        let t2 = Instant::now();
        let e = emit::emit(m, &o.traversal, &geo, &val.planes, &trees, &opaque);
        Built { geo, stats, sub_cuts, e, t_build, t_emit: ms(t2) }
    };
    let over = |b: &Built| b.e.pgon_bytes.saturating_sub(o.pgon_limit as u64) + b.e.node_bytes.saturating_sub(o.node_limit as u64);
    let mut built = attempt(&*strategy);
    let (mut used, mut restarts_done) = (strategy.name(), built.stats.restarts_done);
    // auto: search only if greedy is over a budget that the input itself fits
    if o.strategy == StrategyName::Auto && over(&built) > 0 && input_bytes <= o.pgon_limit as u64 && o.time_budget_ms > 0 {
        let searched = attempt(&restarts(o, deadline));
        restarts_done = searched.stats.restarts_done;
        if (over(&searched), searched.e.pgon_bytes) < (over(&built), built.e.pgon_bytes) {
            (built, used) = (searched, "restarts");
        }
    }
    let Built { geo, stats, sub_cuts, e, t_build, t_emit } = built;
    let mut out = e.out;
    let polys_out = out.poly_source.len() as u64;
    let verts = (v_count + out.new_vertices.len()) as u64;
    let n_type = |t: u8| out.node_type.iter().filter(|&&x| x == t).count() as u64;
    let forks = (0..out.node_type.len()).filter(|&i| out.node_type[i] == 1 && out.node_plane[i] == [0.0; 4]).count() as u64;

    if !e.too_many_corners.is_empty() {
        errors.push(entry("TOO_MANY_CORNERS", &e.too_many_corners, "a fragment has more than 255 corners".into()));
    }
    if e.pgon_bytes > o.pgon_limit as u64 {
        let before = if input_bytes > o.pgon_limit as u64 { ", over before any cut" } else { "" };
        errors.push(entry("PGON_BUDGET", &[], format!("{}/{} bytes{before}", e.pgon_bytes, o.pgon_limit)));
    }
    if e.node_bytes > o.node_limit as u64 {
        errors.push(entry("NODE_BUDGET", &[], format!("{}/{} bytes", e.node_bytes, o.node_limit)));
    }
    if polys_out > 65535 {
        errors.push(entry("TOO_MANY_POLYS", &[], format!("{polys_out} polygons")));
    }
    if verts > 65535 {
        errors.push(entry("TOO_MANY_VERTS", &[], format!("{verts} vertices")));
    }
    let ok = errors.is_empty();
    let budgets = json!({ "pgon_bytes": e.pgon_bytes, "pgon_limit": o.pgon_limit, "node_bytes": e.node_bytes,
        "node_limit": o.node_limit, "verts": verts, "vert_limit": 65535, "fits": ok });
    let depth_max = e.sub_depth.iter().copied().max().unwrap_or(0);
    let depth_mean = if e.leaves > 0 { e.leaf_depth_sum as f64 / e.leaves as f64 } else { 0.0 };
    let per_sub: Vec<Value> = (0..s_count)
        .map(|s| {
            json!({
                "budgets": { "pgon_bytes": e.sub_pgon[s], "node_bytes": e.sub_node[s] },
                "counts": { "polys_in": by_sub[s].len(), "polys_out": e.sub_polys[s], "cuts": sub_cuts[s],
                            "split_nodes": e.sub_splits[s], "depth_max": e.sub_depth[s] },
            })
        })
        .collect();
    out.report = base(
        ok,
        true,
        budgets,
        counts(polys_out, geo.cuts as u64, out.new_vertices.len() as u64, [n_type(1) - forks, forks, n_type(0), n_type(2)], (depth_max, depth_mean), &stats),
        Value::Array(per_sub),
        json!({ "validate": t_validate, "build": t_build, "emit": t_emit, "total": ms(t0) }),
        json!({ "uncuttable": geo.uncuttable, "unresolved": stats.unresolved, "cuts_touching": stats.cuts_touching,
                "mutual_pairs": stats.mutual_pairs, "mutual_touching": stats.mutual_touching, "min_cuts": stats.min_cuts }),
        warnings,
        errors,
    );
    out.report["strategy_used"] = json!(used);
    out.report["restarts_done"] = json!(restarts_done);
    Ok(out)
}
