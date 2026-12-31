//! The build pipeline and the report (core.md 3.3). Report shape and code order are the same
//! as the pure-Python stub's.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::geom::{Geo, Poly, PolyId, V3, dot, len, sub};
use crate::strategy::{BaselineOld, BaselineQbsp, Env, Greedy, Lookahead, NoSort, Progress, Restarts, Score, Stats, Strategy, Tree};
use crate::hidden::Hidden;
use crate::visible::{Cover, Settings, Visible};
use crate::{Depth, FLAG_TRANSLUCENT, FLAG_UNTEXTURED, InputError, MAX_TIME_BUDGET_MS, Mesh, Mode, Options, Output, OwnLists, StrategyName, VERSION, child, control, emit, validate};

fn entry(code: &str, polys: &[u32], msg: String) -> Value {
    json!({ "code": code, "polys": polys, "msg": msg })
}

/// A warning about child subobjects: the entry also names them.
fn sub_entry(code: &str, subs: &[u32], polys: &[u32], msg: &str) -> Value {
    json!({ "code": code, "polys": polys, "subobjects": subs, "msg": format!("subobject(s) {subs:?}: {msg}") })
}

/// A basis this far from a rotation (largest entry of B * B^T - 1) gets a warning.
const BASIS_TOL: f64 = 1e-3;

fn param(o: &Options, name: &str, default: f64) -> f64 {
    o.params.get(name).copied().unwrap_or(default)
}

/// The search of `restarts` (core.md 5.3). Tuned by `params`: `restarts`, `top_k`,
/// `temperature`.
fn restarts(o: &Options, deadline: Option<Instant>) -> Restarts {
    Restarts {
        count: param(o, "restarts", 64.0).max(1.0) as usize,
        top_k: param(o, "top_k", 4.0).max(1.0) as usize,
        temperature: param(o, "temperature", 40.0).max(1e-9),
        seed: o.seed,
        threads: o.threads as usize,
        deadline,
    }
}

/// `lookahead`, and the search of `auto` (core.md 5.3). Tuned by `params`: `lookahead_width`,
/// `lookahead_depth`.
fn lookahead(o: &Options, deadline: Option<Instant>) -> Lookahead {
    Lookahead { width: param(o, "lookahead_width", 8.0).max(1.0) as usize, depth: param(o, "lookahead_depth", 1e9).max(0.0) as usize, score: Score::Bytes, counts: false,
                work_limit: o.work_limit, deadline, progress: None, reported: 0.into() }
}

/// `auto` starts as greedy; `run` adds greedy with two more scores and the search, and keeps
/// the best result.
fn pick<'a>(o: &Options, deadline: Option<Instant>, visible: &'a Visible<'a>) -> Box<dyn Strategy + 'a> {
    match o.strategy {
        StrategyName::Visible => Box::new(visible),
        StrategyName::None => Box::new(NoSort),
        StrategyName::Greedy | StrategyName::Auto => Box::new(Greedy(Score::Bytes)),
        StrategyName::Lookahead => Box::new(lookahead(o, deadline)),
        StrategyName::Restarts => Box::new(restarts(o, deadline)),
        StrategyName::BaselineOld => Box::new(BaselineOld),
        StrategyName::BaselineQbsp => Box::new(BaselineQbsp),
    }
}

/// A fragment below this share of its face's area counts as a sliver (core.md section 8).
const SLIVER_SHARE: f64 = 0.01;

/// What the cuts left behind (core.md section 8), each as (count, input polygons):
/// fragments far smaller than their face, and new vertices that lie inside an edge of a
/// polygon which has no corner there (T-vertices).
fn defects(m: &Mesh, out: &Output, eps: &[f64]) -> [(u64, Vec<u32>); 2] {
    let v_in = m.vertices.len();
    let pos = |v: u32| -> V3 { if (v as usize) < v_in { m.vertices[v as usize] } else { out.new_vertices[v as usize - v_in] }.map(|x| x as f64) };
    let points = |q: usize| -> Vec<V3> { out.loop_vertex[out.poly_loop_start[q] as usize..out.poly_loop_start[q + 1] as usize].iter().map(|&v| pos(v)).collect() };
    let area = |pts: &[V3]| {
        let mut n = [0.0f64; 3];
        for i in 0..pts.len() {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            for k in 0..3 {
                n[k] += (a[(k + 1) % 3] - b[(k + 1) % 3]) * (a[(k + 2) % 3] + b[(k + 2) % 3]);
            }
        }
        0.5 * len(&n)
    };
    let (mut slivers, mut tees) = ((0, Vec::new()), (0, Vec::new()));
    if out.new_vertices.is_empty() {
        return [slivers, tees];
    }
    let pts: Vec<Vec<V3>> = (0..out.poly_source.len()).map(points).collect();
    let mut whole = vec![0.0f64; m.poly_flags.len()];
    for (q, &s) in out.poly_source.iter().enumerate() {
        whole[s as usize] += area(&pts[q]);
    }
    for (q, &s) in out.poly_source.iter().enumerate() {
        if area(&pts[q]) < SLIVER_SHARE * whole[s as usize] {
            slivers.0 += 1;
            slivers.1.push(s);
        }
    }
    // shortcut: every new vertex against every polygon of its subobject (bounding box first),
    // about a second at 5000 cuts; use a grid if models get larger
    let boxes: Vec<(V3, V3)> = pts.iter().map(|p| p.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), x| ([0, 1, 2].map(|k| lo[k].min(x[k])), [0, 1, 2].map(|k| hi[k].max(x[k]))))).collect();
    for (k, nv) in out.new_vertices.iter().enumerate() {
        let (v, sub_id) = (nv.map(|x| x as f64), out.new_vert_subobject[k]);
        let e = eps[sub_id as usize];
        for (q, p) in pts.iter().enumerate() {
            let (lo, hi) = &boxes[q];
            if m.poly_subobject[out.poly_source[q] as usize] != sub_id || (0..3).any(|k| v[k] < lo[k] - e || v[k] > hi[k] + e) {
                continue;
            }
            for i in 0..p.len() {
                let (ab, av) = (sub(&p[(i + 1) % p.len()], &p[i]), sub(&v, &p[i]));
                let (l, along) = (len(&ab), dot(&av, &ab) / len(&ab));
                // strictly inside the edge, and on its line
                if along > e && along < l - e && dot(&av, &av) - along * along <= e * e {
                    tees.0 += 1;
                    tees.1.push(out.poly_source[q]);
                }
            }
        }
    }
    for list in [&mut slivers.1, &mut tees.1] {
        list.sort();
        list.dedup();
    }
    [slivers, tees]
}

/// Input polygons whose pieces do not add up to them: the area of the pieces, seen along the
/// face's normal, is not the area of the face. Pieces that overlap give too much (seen
/// 2026-12-26 on a warped face: a stretch of its outline went into both pieces of a cut).
/// Allowed: 1e-4 of the area, and the f32 rounding of the cut vertices. The pieces in `geo.dropped` count
/// although they are not written.
fn pieces_mismatch(m: &Mesh, out: &Output, geo: &Geo, planes: &[[f32; 4]]) -> Vec<u32> {
    let pos = |v: u32| if (v as usize) < m.vertices.len() { m.vertices[v as usize] } else { out.new_vertices[v as usize - m.vertices.len()] }.map(|x| x as f64);
    // (area along n, perimeter)
    let measure = |verts: &[u32], n: &[f32; 4]| {
        let (mut area, mut around) = (0.0, 0.0);
        for (i, &v) in verts.iter().enumerate() {
            let (p, q) = (pos(v), pos(verts[(i + 1) % verts.len()]));
            let c = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
            area += 0.5 * (0..3).map(|k| n[k] as f64 * c[k]).sum::<f64>();
            around += (0..3).map(|k| (q[k] - p[k]).powi(2)).sum::<f64>().sqrt();
        }
        (area, around)
    };
    let big = m.vertices.iter().flatten().fold(0.0f64, |b, &x| b.max(x.abs() as f64));
    let mut sum = vec![0.0; planes.len()];
    for (q, &s) in out.poly_source.iter().enumerate() {
        sum[s as usize] += measure(&out.loop_vertex[out.poly_loop_start[q] as usize..out.poly_loop_start[q + 1] as usize], &planes[s as usize]).0;
    }
    for poly in geo.dropped.iter().map(|&p| &geo.polys[p as usize]) {
        sum[poly.src as usize] += measure(&poly.verts, &planes[poly.src as usize]).0;
    }
    (0..planes.len())
        .filter(|&p| {
            let (own, around) = measure(&m.loop_vertex[m.poly_loop_start[p] as usize..m.poly_loop_start[p + 1] as usize], &planes[p]);
            (sum[p] - own).abs() > 1e-4 * own.abs() + 1e-6 * around * big
        })
        .map(|p| p as u32)
        .collect()
}

/// One complete build with one strategy.
struct Built {
    geo: Geo,
    trees: Vec<Tree>,
    stats: Stats,
    sub_cuts: Vec<u64>,
    e: emit::Emitted,
    t_build: f64,
    t_emit: f64,
}

/// `visible`. Tuned by `params`: `visible_views`, `visible_size`, `visible_hole`, `visible_gain`,
/// `visible_planes`, `visible_tries`, `visible_rounds`, `visible_cut_rounds`, `visible_fill`, `visible_both`.
/// `visible_rate` 1: a build with any strategy gets this estimate, in `report["rating"]`.
fn visible_settings(o: &Options) -> Settings {
    let whole = |name: &str, default: f64, max: f64| param(o, name, default).clamp(0.0, max) as usize;
    Settings {
        views: whole("visible_views", 200.0, 4096.0).max(1),
        size: whole("visible_size", 110.0, 1024.0).max(8),
        hole: param(o, "visible_hole", 0.5).clamp(0.05, 1.0),
        gain: param(o, "visible_gain", 10.0).max(0.0),
        planes: whole("visible_planes", 1000.0, 2000.0),
        tries: whole("visible_tries", 4.0, 64.0),
        rounds: whole("visible_rounds", 6.0, 100.0),
        cuts: whole("visible_cut_rounds", 4.0, 20.0),
        both: param(o, "visible_both", 1.0) >= 1.0,
        threads: if o.threads > 0 { o.threads as usize } else { std::thread::available_parallelism().map_or(1, |n| n.get()) },
    }
}

pub fn run(m: &Mesh, o: &Options, cover: Option<&dyn Cover>) -> Result<Output, InputError> {
    let t0 = Instant::now();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
    let (p_count, s_count, v_count) = (m.poly_flags.len(), m.subobjects.len(), m.vertices.len());
    let corners = |p: usize| (m.poly_loop_start[p + 1] - m.poly_loop_start[p]) as u64;
    let rec_size = |p: usize| 13 + if m.poly_flags[p] & FLAG_UNTEXTURED != 0 { 4 } else { 6 } * corners(p);

    // the only wall-clock input; off by default, so the output depends on the input alone
    let deadline = (o.time_budget_ms > 0).then(|| t0 + Duration::from_millis(o.time_budget_ms.min(MAX_TIME_BUDGET_MS)));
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
    // cuts of the strategy `visible` may fill the polygon chunk up to this share
    let fill = o.pgon_limit as f64 * param(o, "visible_fill", 0.99).clamp(0.0, 1.0);
    let room = (fill as u64).saturating_sub((0..p_count).map(rec_size).sum()) as usize;
    let visible = Visible { mesh: m, planes: &val.planes, cover, set: visible_settings(o), node_limit: o.node_limit as usize, room, seen: Default::default() };
    let strategy = pick(o, deadline, &visible);
    for (code, polys) in &val.errors {
        errors.push(entry(code, polys, format!("{} polygon(s)", polys.len())));
    }
    if o.mode == Mode::Partial && o.traversal.own_lists == OwnLists::Untrusted {
        errors.push(entry("MODE_UNSUPPORTED", &[], "partial mode needs split-node lists; own_lists is 'untrusted'".into()));
    }
    if !val.off_plane.is_empty() {
        warnings.push(entry("OFF_PLANE", &val.off_plane, format!("{} warped face(s) kept, worst {:.4}", val.off_plane.len(), val.max_dev)));
    }
    let skewed: Vec<u32> = (0..s_count as u32)
        .filter(|&s| {
            let (sub, b) = (&m.subobjects[s as usize], m.subobjects[s as usize].basis.map(|r| r.map(|x| x as f64)));
            sub.parent >= 0 && (0..3).any(|i| (0..3).any(|j| ((0..3).map(|k| b[i][k] * b[j][k]).sum::<f64>() - (i == j) as u8 as f64).abs() > BASIS_TOL))
        })
        .collect();
    if !skewed.is_empty() {
        warnings.push(sub_entry("SUBOBJECT_BASIS", &skewed, &[], "the basis is not a rotation; it is used as given"));
    }
    let t_validate = ms(t0);
    let input_bytes: u64 = (0..p_count).map(rec_size).sum();
    let over_before_cuts = input_bytes > o.pgon_limit as u64;
    // `none` and the baselines keep their own rules
    let conflict_driven = matches!(o.strategy, StrategyName::Auto | StrategyName::Greedy | StrategyName::Lookahead | StrategyName::Restarts);
    let seen_only = o.strategy == StrategyName::Visible;
    let relaxed = (conflict_driven && param(o, "cut_rule", 0.0) >= 1.0).then(|| param(o, "min_part", 0.0).clamp(0.0, 0.5));
    let plane_warp = o.warp_band();
    let graze = if conflict_driven { o.graze() } else { 0.0 };
    let mode = serde_json::to_value(o.mode).unwrap();
    let base = |ok: bool, built: bool, budgets: Value, counts: Value, per_sub: Value, timing: Value, internal: Value, warnings: Vec<Value>, errors: Vec<Value>| {
        json!({
            "ok": ok, "built": built, "backend": "native", "version": VERSION, "mode": mode,
            "strategy_used": strategy.name(), "seed": o.seed, "restarts_done": 0,
            "cut_rule": if relaxed.is_some() { 1.0 } else { 0.0 }, "warp_band": plane_warp, "graze": graze,
            "traversal": o.traversal, "budgets": budgets, "counts": counts, "per_subobject": per_sub,
            "timing_ms": timing, "self_check": Value::Null, "internal": internal,
            "warnings": warnings, "errors": errors,
        })
    };
    let counts = |polys_out: u64, cuts: u64, verts_new: u64, nodes: [u64; 4], depth: (u64, f64), stats: &Stats, defects: [u64; 2]| {
        json!({
            "polys_in": p_count, "polys_out": polys_out, "cuts": cuts, "verts_new": verts_new,
            "split_nodes": nodes[0], "fork_nodes": nodes[1], "raw_nodes": nodes[2], "call_nodes": nodes[3],
            "depth_max": depth.0, "depth_mean": depth.1,
            "conflict_edges": stats.conflict_edges, "cyclic_sccs": stats.cyclic_sccs,
            "slivers": defects[0], "t_junctions": defects[1], "max_off_plane": val.max_dev,
        })
    };
    if !errors.is_empty() {
        // no build, every array empty (core.md 3.3)
        let budgets = json!({ "pgon_bytes": input_bytes, "pgon_limit": o.pgon_limit, "node_bytes": 0,
            "node_limit": o.node_limit, "verts": v_count, "vert_limit": 65535, "fits": false, "over_before_cuts": over_before_cuts });
        let report = base(false, false, budgets, counts(0, 0, 0, [0; 4], (0, 0.0), &Stats::default(), [0; 2]), json!([]),
                          json!({ "validate": t_validate, "total": ms(t0) }), Value::Null, warnings, errors);
        return Ok(Output { report, ..Default::default() });
    }

    // Hand planes per subobject, each once: both sides of a face, or the faces of one flat
    // helper, give the same plane
    let mut hand: Vec<Vec<[f64; 4]>> = vec![Vec::new(); s_count];
    // (subobject, place in `hand`, index in split_planes) of each of them, for the report
    let mut given_as: Vec<(u32, u32, u32)> = Vec::new();
    for (i, (plane, &s)) in m.split_planes.iter().zip(m.split_subobject).enumerate() {
        let (s, p) = (s as usize, plane.map(|x| x as f64 + 0.0));
        let same = |q: &[f64; 4]| {
            let sign = if dot(&[p[0], p[1], p[2]], &[q[0], q[1], q[2]]) < 0.0 { -1.0 } else { 1.0 };
            (0..3).all(|k| (p[k] - sign * q[k]).abs() <= 1e-5) && (p[3] - sign * q[3]).abs() <= val.eps[s]
        };
        if !hand[s].iter().any(same) {
            given_as.push((s as u32, hand[s].len() as u32, i as u32));
            hand[s].push(p);
        }
    }

    // Child subobjects are ordered inside their parent's tree as volumes (core.md 5.4). Not
    // for `none` and the baselines, which keep the legacy layout; `params.child_order = 0`
    // asks for that layout too.
    let with_children = (conflict_driven || seen_only) && param(o, "child_order", 1.0) >= 1.0;
    let ordered = |p: &&u32| o.mode == Mode::Full || m.poly_flags[**p as usize] & FLAG_TRANSLUCENT != 0;
    let mut vols = if with_children { child::volumes(m, &val.planes) } else { Vec::new() };
    // A moving child whose sweep runs into the parent is ordered as far as the face it meets,
    // or for its rest pose if that cannot be done.
    let child::Blocked { mut at_rest, limited } = if with_children {
        let sets: Vec<Vec<u32>> = by_sub.iter().map(|polys| polys.iter().filter(ordered).copied().collect()).collect();
        child::blocked(m, &mut vols, &val.planes, &sets, &val.eps, &val.dev, plane_warp)
    } else {
        child::Blocked::default()
    };

    let hidden: Vec<Option<Arc<Hidden>>> = (0..s_count).map(|s| (param(o, "hidden", 0.0) >= 1.0).then(|| Arc::new(Hidden::new(m, &by_sub[s], val.eps[s], &val.dev)))).collect();
    // what is surely left out does not count
    let over_before_cuts = over_before_cuts && {
        let pos: Vec<V3> = m.vertices.iter().map(|v| v.map(|x| x as f64)).collect();
        let least = |p: usize| {
            let Some(h) = &hidden[m.poly_subobject[p] as usize] else { return rec_size(p) };
            let verts = m.loop_vertex[m.poly_loop_start[p] as usize..m.poly_loop_start[p + 1] as usize].to_vec();
            let left = h.corners_left(&Poly { verts, corners: Vec::new(), src: p as u32 }, &[0, 1, 2].map(|k| val.planes[p][k] as f64), val.dev[p], &pos) as u64;
            if left == 0 { 0 } else { rec_size(p) * (13 + 6 * left) / (13 + 6 * corners(p)) }
        };
        (0..p_count).map(least).sum::<u64>() > o.pgon_limit as u64
    };

    let attempt = |strategy: &dyn Strategy, at_rest: &[(u32, Vec<u32>)]| -> Built {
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
        geo.plane_warp = plane_warp;
        let t1 = Instant::now();
        let mut stats = Stats::default();
        stats.census.on = param(o, "census", 0.0) >= 1.0;
        let mut kids: Vec<Vec<PolyId>> = vec![Vec::new(); s_count];
        // a child without faces (in its whole subtree) is not ordered: it would conflict with
        // every sibling; emit hangs it on its anchor's leaf
        for (c, vol) in vols.iter().enumerate().filter(|(c, v)| m.subobjects[*c].parent >= 0 && !v.rest.is_empty()) {
            let swept = vol.swept.as_ref().filter(|_| at_rest.iter().all(|r| r.0 != c as u32));
            kids[m.subobjects[c].parent as usize].push(geo.add_child(c as u32, swept.unwrap_or(&vol.rest), vol.dirs.clone()));
        }
        let (mut trees, mut opaque, mut sub_cuts): (Vec<Tree>, Vec<Vec<PolyId>>, Vec<u64>) = (Vec::new(), Vec::new(), Vec::new());
        for (s, polys) in by_sub.iter().enumerate() {
            geo.hidden = hidden[s].clone();
            let (left_out, polys): (Vec<u32>, Vec<u32>) = polys.iter().partition(|&&p| geo.hides(p));
            geo.dropped.extend(left_out);
            // partial mode: opaque polygons are drawn first, unordered and uncut; the tree
            // covers the translucent ones only
            let set: Vec<PolyId> = polys.iter().filter(ordered).copied().chain(kids[s].iter().copied()).collect();
            opaque.push(polys.iter().filter(|p| !ordered(p)).copied().collect());
            let cuts_before = geo.cuts;
            geo.graze = graze * val.size[s];
            let mut env = Env { geo: &mut geo, flags: m.poly_flags, eps: val.eps[s], subobject: s as u32, own_lists: o.traversal.own_lists,
                                free_planes: param(o, "free_planes", 0.0) >= 1.0, sweep_planes: param(o, "sweep_planes", 0.0).clamp(0.0, 2.0) as u8,
                                hand: if conflict_driven || seen_only { &hand[s] } else { &[] }, relaxed, outer: Vec::new(), stats: &mut stats };
            trees.push(strategy.build(set, &mut env));
            sub_cuts.push((geo.cuts - cuts_before) as u64);
        }
        let t_build = ms(t1);
        let t2 = Instant::now();
        let e = emit::emit(m, &o.traversal, &geo, &val.planes, &trees, &opaque);
        Built { geo, trees, stats, sub_cuts, e, t_build, t_emit: ms(t2) }
    };
    let over = |b: &Built| b.e.pgon_bytes.saturating_sub(o.pgon_limit as u64) + b.e.node_bytes.saturating_sub(o.node_limit as u64);
    let mut built = attempt(&*strategy, &at_rest);
    // A swept volume can pass the pairwise test of `child::blocked` and still not be ordered.
    // Then every moving child of that parent is ordered for its rest pose, and the build is redone.
    let stuck_parents: Vec<i32> = built.stats.children_stuck.iter().map(|&c| m.subobjects[c as usize].parent).collect();
    let more: Vec<u32> = (0..s_count as u32)
        .filter(|&c| vols.get(c as usize).is_some_and(|v| v.swept.is_some()) && stuck_parents.contains(&m.subobjects[c as usize].parent) && at_rest.iter().all(|r| r.0 != c))
        .collect();
    if !more.is_empty() {
        at_rest.extend(more.into_iter().map(|c| (c, Vec::new())));
        at_rest.sort();
        visible.seen.lock().unwrap().clear();
        built = attempt(&*strategy, &at_rest);
    }
    let (mut used, restarts_done) = (strategy.name(), built.stats.restarts_done);
    let (mut time_up, mut work_up, mut work) = (built.stats.time_up, built.stats.work_up, built.stats.work);
    // auto: greedy with three scores, then a search (core.md 5.3), and the best tree is kept:
    // fits first (budgets, 65535 polygons and vertices), then fewer faces left unordered, then
    // fewer bytes; the earlier one on a tie, so never worse than greedy. The search is lookahead
    // with `Needed` and then with `Bytes`, each with rollouts 1, 2 and all levels deep, all
    // sharing work_limit; shallow rollouts first: on DTrees they give -10 % and -14 % in 12 and
    // 22 s, the full rollout -27 % in 5 min; deeper partial levels gained nothing (core.md 7.1).
    // No search if the faces alone are over a budget: no tree fits then. Restarts are not part
    // of it: they gained 2-3 % where lookahead gained 14-20 %.
    let key = |b: &Built| {
        let too_many = b.e.out.poly_source.len() > 65535 || v_count + b.e.out.new_vertices.len() > 65535;
        (over(b) > 0 || too_many, over(b),
         b.stats.unresolved + b.geo.uncuttable + b.stats.children_stuck.len(), b.e.pgon_bytes + b.e.node_bytes)
    };
    let mut score = "bytes";
    if o.strategy == StrategyName::Auto {
        for (name, by) in [("expected", Score::Expected), ("needed", Score::Needed)] {
            let other = attempt(&Greedy(by), &at_rest);
            if key(&other) < key(&built) {
                (built, score) = (other, name);
            }
        }
    }
    // params.search_reach r > 0: no search if greedy is over a budget by more than r times it;
    // the add-on sets 1.5, past the best gain measured (-27 %), so a build that relaxed order
    // replaces anyway does not search (DTrees in full mode: 2.6 times the polygon budget)
    let reach = param(o, "search_reach", 0.0);
    let out_of_reach = reach > 0.0
        && (built.e.pgon_bytes as f64 > reach * o.pgon_limit as f64 || built.e.node_bytes as f64 > reach * o.node_limit as f64);
    if o.strategy == StrategyName::Auto && !over_before_cuts && o.work_limit > 0 && !out_of_reach {
        // params.portfolio: five searches of their own, each with the whole work limit
        let portfolio = param(o, "portfolio", 0.0) >= 1.0;
        // progress: a line per 10 % of the work limit; a search that finishes early stays quiet
        let progress = (param(o, "progress", 0.0) >= 1.0).then(|| Arc::new(Progress::new(o.work_limit.saturating_mul(if portfolio { 5 } else { 1 }))));
        let search = |score: Score, width: f64, depth: usize, work_limit: u64| {
            let mut s = lookahead(o, deadline);
            (s.score, s.depth, s.work_limit) = (score, depth, work_limit);
            s.width = param(o, "lookahead_width", width).max(1.0) as usize;
            s.progress = progress.clone();
            s
        };
        if portfolio {
            let all_levels = lookahead(o, deadline).depth;
            let mut counting = search(Score::Expected, 16.0, all_levels, o.work_limit);
            counting.counts = true;
            let searches = [
                ("expected", search(Score::Expected, 16.0, all_levels, o.work_limit)),
                ("expected_counts", counting),
                ("conflicts", search(Score::Conflicts, 16.0, all_levels, o.work_limit)),
                ("bytes", search(Score::Bytes, 8.0, all_levels, o.work_limit)),
                ("needed", search(Score::Needed, 16.0, all_levels, o.work_limit)),
            ];
            let threads = if o.threads > 0 { o.threads as usize } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
            let (next, control) = (AtomicUsize::new(0), control::current());
            let worker = || {
                // cancel and progress work here too; a cancelled search unwinds this thread
                if let Some(c) = control.clone() {
                    control::enter(c);
                }
                let mut done = Vec::new();
                while let Some((name, s)) = searches.get(next.fetch_add(1, Ordering::Relaxed)) {
                    done.push((*name, attempt(s, &at_rest)));
                }
                done
            };
            let mut results: Vec<(&str, Built)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads.min(searches.len()))
                    .map(|_| std::thread::Builder::new().stack_size(512 << 20).spawn_scoped(scope, &worker).expect("spawn search thread"))
                    .collect();
                // the payload of a cancelled thread ends the whole build, with no panic message
                handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|payload| std::panic::resume_unwind(payload))).collect()
            });
            // by list order, not by which thread was first: the same result with any thread count
            results.sort_by_key(|r| searches.iter().position(|s| s.0 == r.0));
            for (name, searched) in results {
                work += searched.stats.work;
                time_up |= searched.stats.time_up;
                work_up |= searched.stats.work_up;
                if key(&searched) < key(&built) {
                    (built, used, score) = (searched, "lookahead", name);
                }
            }
        } else {
            'search: for (name, by) in [("needed", Score::Needed), ("bytes", Score::Bytes)] {
                for depth in [0, 1, usize::MAX] {
                    let searched = attempt(&search(by, 8.0, depth, o.work_limit.saturating_sub(work)), &at_rest);
                    work += searched.stats.work;
                    (time_up, work_up) = (searched.stats.time_up, searched.stats.work_up);
                    if key(&searched) < key(&built) {
                        (built, used, score) = (searched, "lookahead", name);
                    }
                    if time_up || work_up {
                        break 'search;
                    }
                }
            }
        }
    }
    let Built { geo, trees, stats, sub_cuts, e, t_build, t_emit } = built;
    let rating = (param(o, "visible_rate", 0.0) >= 1.0)
        .then(|| trees.iter().enumerate().map(|(s, tree)| visible.rate(s as u32, tree, &geo)).fold((0.0, 0.0), |a: (f64, f64), b| (a.0.max(b.0), a.1.max(b.1))));
    let mut out = e.out;
    let polys_out = out.poly_source.len() as u64;
    let verts = (v_count + out.new_vertices.len()) as u64;
    let n_type = |t: u8| out.node_type.iter().filter(|&&x| x == t).count() as u64;
    let forks = (0..out.node_type.len()).filter(|&i| out.node_type[i] == 1 && out.node_plane[i] == [0.0; 4]).count() as u64;

    let mismatch = pieces_mismatch(m, &out, &geo, &val.planes);
    if !mismatch.is_empty() {
        errors.push(entry("PIECES_MISMATCH", &mismatch, format!("the pieces of {} face(s) do not add up to the face: they overlap or leave a gap (a bug in the core)", mismatch.len())));
    }
    if e.pgon_bytes > o.pgon_limit as u64 {
        let before = if over_before_cuts { ", over before any cut" } else { "" };
        errors.push(entry("PGON_BUDGET", &[], format!("{}/{} bytes{before}", e.pgon_bytes, o.pgon_limit)));
    }
    if e.node_bytes > o.node_limit as u64 {
        errors.push(entry("NODE_BUDGET", &[], format!("{}/{} bytes", e.node_bytes, o.node_limit)));
    }
    if time_up {
        warnings.push(entry("TIME_LIMIT_REACHED", &[], "time_budget_ms cut the search off; the rest of the tree was built with greedy picks, and the result may differ between machines or runs".into()));
    } else if work_up {
        warnings.push(entry("WORK_LIMIT_REACHED", &[], format!("the search stopped at work_limit {}; the rest of the tree was built with greedy picks. A higher limit may give a smaller file", o.work_limit)));
    }
    if !at_rest.is_empty() {
        let (subs, polys): (Vec<u32>, Vec<Vec<u32>>) = at_rest.iter().cloned().unzip();
        let mut polys = polys.concat();
        polys.sort_unstable();
        polys.dedup();
        warnings.push(sub_entry("SUBOBJECT_MOTION", &subs, &polys, "ordered for the rest pose only; the joint's sweep runs into a face of the parent or into another child"));
    }
    let limited: Vec<&(u32, Vec<u32>)> = limited.iter().filter(|l| at_rest.iter().all(|r| r.0 != l.0)).collect();
    if !limited.is_empty() {
        let subs: Vec<u32> = limited.iter().map(|l| l.0).collect();
        let mut polys: Vec<u32> = limited.iter().flat_map(|l| l.1.clone()).collect();
        polys.sort_unstable();
        polys.dedup();
        warnings.push(sub_entry("SUBOBJECT_MOTION", &subs, &polys, "the joint's sweep runs into a face of the parent; ordered for every pose in which the subobject stays on its rest side of that face"));
    }
    if !stats.children_stuck.is_empty() {
        let mut subs = stats.children_stuck.clone();
        subs.sort_unstable();
        subs.dedup();
        warnings.push(sub_entry("SUBOBJECT_UNORDERED", &subs, &[], "no order against the parent's faces or the other children is right from every side"));
    }
    let [slivers, tees] = defects(m, &out, &val.eps);
    if slivers.0 > 0 {
        warnings.push(entry("SLIVER", &slivers.1, format!("{} fragment(s) below {SLIVER_SHARE} of their face's area", slivers.0)));
    }
    if tees.0 > 0 {
        warnings.push(entry("T_JUNCTION", &tees.1, format!("{} cut vertex(es) inside an edge of a polygon that has no corner there", tees.0)));
    }
    if polys_out > 65535 {
        errors.push(entry("TOO_MANY_POLYS", &[], format!("{polys_out} polygons")));
    }
    if verts > 65535 {
        errors.push(entry("TOO_MANY_VERTS", &[], format!("{verts} vertices")));
    }
    let ok = errors.is_empty();
    let budgets = json!({ "pgon_bytes": e.pgon_bytes, "pgon_limit": o.pgon_limit, "node_bytes": e.node_bytes,
        "node_limit": o.node_limit, "verts": verts, "vert_limit": 65535, "fits": ok, "over_before_cuts": over_before_cuts });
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
        counts(polys_out, geo.cuts as u64, out.new_vertices.len() as u64, [n_type(1) - forks, forks, n_type(0), n_type(2)], (depth_max, depth_mean), &stats, [slivers.0, tees.0]),
        Value::Array(per_sub),
        json!({ "validate": t_validate, "build": t_build, "emit": t_emit, "total": ms(t0) }),
        json!({ "uncuttable": geo.uncuttable, "unresolved": stats.unresolved, "cuts_touching": stats.cuts_touching,
                "mutual_pairs": stats.mutual_pairs, "mutual_touching": stats.mutual_touching, "min_cuts": stats.min_cuts }),
        warnings,
        errors,
    );
    if stats.census.on {
        let c = &stats.census;
        let sweep = |s: &crate::census::Sweep| json!({ "cheaper_nodes": s.cheaper_nodes, "zero_nodes": s.zero_nodes, "cuts_saved": s.cuts_saved, "saved_untouching": s.saved_untouching });
        out.report["internal"]["census"] = json!({
            "split_nodes": c.split_nodes, "cutting_nodes": c.cutting_nodes, "cuts": c.cuts,
            "multi_group_nodes": c.multi_group_nodes, "cuts_other_group": c.cuts_other_group,
            "offset": sweep(&c.offset), "fixed": sweep(&c.fixed),
            "cover_lower": c.cover.0, "cover_upper": c.cover.1,
            "picks": c.picks, "seconds": c.seconds,
        });
    }
    if !given_as.is_empty() {
        let used: std::collections::HashSet<(u32, u32)> = stats.hand.iter().map(|h| (h.0, h.1)).collect();
        let idle: Vec<u32> = given_as.iter().filter(|g| !used.contains(&(g.0, g.1))).map(|g| g.2).collect();
        out.report["split_planes"] = json!({ "given": given_as.len(), "used": used.len(), "idle": idle,
            "cuts": stats.hand.iter().map(|h| h.2 as u64).sum::<u64>() });
    }
    if hidden.iter().any(|h| h.is_some()) {
        let mut written = vec![false; p_count];
        out.poly_source.iter().for_each(|&p| written[p as usize] = true);
        out.report["hidden"] = json!({ "solids": hidden.iter().flatten().map(|h| h.solids()).sum::<usize>(), "faces": written.iter().filter(|w| !**w).count() });
    }
    if seen_only {
        let seen = visible.seen.lock().unwrap();
        let list: Vec<Value> = seen.iter().map(|s| json!({ "subobject": s.subobject, "planes": s.planes, "wrong": s.wrong, "worst": s.worst,
            "more_cuts": s.more_cuts, "other": s.other })).collect();
        out.report["visible"] = json!({ "planes": seen.iter().map(|s| s.planes).sum::<usize>(), "views": visible.set.views,
            "wrong": seen.iter().map(|s| s.wrong).fold(0.0, f64::max), "worst": seen.iter().map(|s| s.worst).fold(0.0, f64::max), "per_subobject": list });
    }
    out.report["strategy_used"] = json!(used);
    if let Some((wrong, worst)) = rating {
        out.report["rating"] = json!({ "wrong": wrong, "worst": worst });
    }
    if o.strategy == StrategyName::Auto {
        out.report["score"] = json!(score);
    }
    out.report["restarts_done"] = json!(restarts_done);
    out.report["search"] = json!({ "work": work, "work_limit": o.work_limit, "work_limit_reached": work_up && !time_up, "time_limit_reached": time_up,
        "out_of_reach": out_of_reach && o.strategy == StrategyName::Auto });
    Ok(out)
}
