//! The visible order (`StrategyName::Visible`, core.md 5.6): no cuts, or few within the free bytes, the
//! order that shows the fewest errors, the same bytes every time.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{FLAG_NO_COVER, FLAG_TRANSLUCENT, Mode, Options, Output, StrategyName, Subobject};

type Face = Vec<[f32; 3]>;

fn visible() -> Options {
    let mut o = opts(Mode::Full, StrategyName::Visible);
    // smaller than the default, for a debug build
    o.params.insert("visible_views".into(), 48.0);
    o.params.insert("visible_size".into(), 48.0);
    o.params.insert("visible_fill".into(), 0.0); // no cuts
    o
}

/// `visible`, and the faces that cost most are cut.
fn cutting() -> Options {
    let mut o = visible();
    o.params.remove("visible_fill");
    o
}

/// The output without the report (it holds times).
fn arrays(mut out: Output) -> Output {
    out.report = Default::default();
    out
}

fn quad(c: [f32; 3], u: [f32; 3], v: [f32; 3]) -> Face {
    let p = |a: f32, b: f32| [0, 1, 2].map(|k| c[k] + a * u[k] + b * v[k]);
    vec![p(-1.0, -1.0), p(1.0, -1.0), p(1.0, 1.0), p(-1.0, 1.0)]
}

/// Cards through each other as in a crown, each drawn from both sides.
fn cards(n: usize) -> OwnedMesh {
    let mut seed = 7u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as f32 / 65536.0 * 2.0 - 1.0
    };
    let mut faces: Vec<Face> = Vec::new();
    for _ in 0..n {
        let c = [4.0 * next(), 4.0 * next(), 4.0 * next()];
        let (x, y) = (next(), next());
        let l = (x * x + y * y).sqrt().max(0.1);
        let f = quad(c, [x / l, y / l, 0.0], [0.0, 0.0, 1.0]);
        faces.push(f.iter().rev().copied().collect());
        faces.push(f);
    }
    let mut m = OwnedMesh::from_polygons(&faces, &[]);
    m.poly_flags = vec![FLAG_NO_COVER; faces.len()];
    m
}

/// No cuts, a sound file, and the numbers of the report.
fn sound(m: &OwnedMesh, out: &Output, o: &Options) -> (f64, u64) {
    let v = check(m, out, o);
    assert!(v.structure.is_empty(), "{:?}", v.structure);
    assert_eq!(out.report["ok"], true, "{}", out.report["errors"]);
    assert_eq!((count(out, "cuts"), out.poly_source.len(), out.new_vertices.len()), (0, m.poly_flags.len(), 0));
    let mut all = out.poly_source.clone();
    all.sort_unstable();
    assert!(all.iter().enumerate().all(|(k, &p)| k == p as usize), "every face once");
    (out.report["visible"]["wrong"].as_f64().unwrap(), out.report["visible"]["planes"].as_u64().unwrap())
}

#[test]
fn cards_through_each_other_are_not_cut_and_few_pixels_are_wrong() {
    let (m, o) = (cards(40), visible());
    let out = run(&m, &o);
    let (wrong, planes) = sound(&m, &out, &o);
    assert!(planes > 0 && wrong < 8.0, "{wrong} % wrong, {planes} planes");
    // far better than the order of the input
    let none = opts(Mode::Full, StrategyName::None);
    let (a, b) = (rays(&m, &out, &o), rays(&m, &run(&m, &none), &none));
    assert!(3 * a.top_errors < b.top_errors, "{} rays wrong, unsorted {}", a.top_errors, b.top_errors);
}

#[test]
fn the_number_of_threads_and_the_run_change_nothing() {
    let m = cards(40);
    let with = |threads: u32| {
        let mut o = visible();
        o.threads = threads;
        arrays(run(&m, &o))
    };
    let one = with(1);
    for threads in [1, 2, 3, 7] {
        assert_eq!(with(threads), one, "{threads} threads");
    }
}

#[test]
fn cuts_leave_less_wrong_and_stay_in_the_file() {
    let m = cards(40);
    let whole = run(&m, &visible());
    let before = sound(&m, &whole, &visible()).0;
    let free = 65535 - whole.report["budgets"]["pgon_bytes"].as_u64().unwrap() as u32;
    let mut last = f64::MAX;
    // bytes for a handful of cuts, then as many as are worth it
    for limit in [65535 - free + 400, 65535] {
        let mut o = cutting();
        o.pgon_limit = limit;
        o.params.insert("visible_fill".into(), 1.0);
        let out = run(&m, &o);
        let v = check(&m, &out, &o);
        assert!(v.structure.is_empty(), "{:?}", v.structure);
        assert_eq!(out.report["ok"], true, "{}", out.report["errors"]);
        assert!(count(&out, "cuts") > 0 && out.report["budgets"]["pgon_bytes"].as_u64().unwrap() <= limit as u64);
        let wrong = out.report["visible"]["wrong"].as_f64().unwrap();
        assert!(wrong < before && wrong < last, "{wrong} % wrong, before {before}, with fewer bytes {last}");
        last = wrong;
    }
    assert!(last < 0.5 * before, "{last} of {before}");
}

#[test]
fn of_two_ways_to_cut_the_better_one_is_kept() {
    let with = |both: f64, gain: f64, rounds: f64| {
        let mut o = cutting();
        o.params.extend([("visible_both".into(), both), ("visible_gain".into(), gain), ("visible_cut_rounds".into(), rounds)]);
        o
    };
    let wrong = |out: &Output| out.report["visible"]["wrong"].as_f64().unwrap();
    let mut kept = [0, 0];
    for n in [12, 13, 28, 30, 35, 40] {
        let m = cards(n);
        let (few, more) = (run(&m, &with(0.0, 10.0, 4.0)), run(&m, &with(0.0, 2.0, 12.0)));
        let (both, second) = (run(&m, &with(1.0, 10.0, 4.0)), wrong(&more) < wrong(&few));
        kept[second as usize] += 1;
        assert_eq!(wrong(&both), wrong(&few).min(wrong(&more)), "{n} cards");
        assert_eq!(both.report["visible"]["per_subobject"][0]["more_cuts"], second);
        // nothing of the other one stays behind
        assert_eq!(arrays(both), arrays(if second { more } else { few }), "{n} cards");
    }
    assert!(kept[0] > 0 && kept[1] > 0, "both kinds seen: {kept:?}");
}

#[test]
fn the_number_of_threads_changes_nothing_with_cuts() {
    let m = cards(30);
    let with = |threads: u32| {
        let mut o = cutting();
        o.threads = threads;
        arrays(run(&m, &o))
    };
    assert_eq!(with(1), with(3));
}

#[test]
fn crossing_quads_are_cut_and_then_right() {
    for name in ["crossing_planes", "cyclic_quads"] {
        let (m, o) = (model(name), cutting());
        let out = run(&m, &o);
        assert!(rays(&m, &out, &o).top_errors <= rays(&m, &run(&m, &visible()), &visible()).top_errors, "{name}");
    }
    let (m, o) = (model("crossing_planes"), cutting());
    let out = run(&m, &o);
    assert_eq!(count(&out, "cuts"), 1);
    assert_clean(&m, &out, &o);
}

#[test]
fn a_cut_wall_keeps_its_decal_on_top() {
    // a shelf runs through the wall beside the decal, so the wall is cut
    let faces = vec![
        quad([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]),
        quad([0.0, 0.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        quad([0.0, 0.0, -1.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]),
        quad([0.0, 0.0, -1.0], [3.0, 0.0, 0.0], [0.0, -3.0, 0.0]),
    ];
    let m = OwnedMesh::from_polygons(&faces, &[]);
    let o = cutting();
    let out = run(&m, &o);
    assert!(count(&out, "cuts") > 0, "{}", out.report["counts"]);
    assert_clean(&m, &out, &o);
}

#[test]
fn a_model_that_one_list_can_show_right_gets_exactly_that() {
    // boxes in a row: no conflict cycle, so no views and no planes
    for name in ["cube_opaque", "nested_glass_boxes"] {
        let (m, o) = (model(name), visible());
        let out = run(&m, &o);
        assert_eq!(sound(&m, &out, &o), (0.0, 0), "{name}");
        assert_clean(&m, &out, &o);
    }
}

#[test]
fn a_decal_stays_on_its_wall() {
    // a wall in y = 0 seen from -y, two decals on it, and cards in front that make cycles
    let wall = quad([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]);
    let decal = |x: f32| quad([x, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let mut m = cards(12);
    let first = m.poly_flags.len() as u32;
    let mut faces: Vec<Face> = (0..first as usize).map(|p| {
        let (a, b) = (m.poly_loop_start[p] as usize, m.poly_loop_start[p + 1] as usize);
        m.loop_vertex[a..b].iter().map(|&v| m.vertices[v as usize]).collect()
    }).collect();
    faces.extend([wall, decal(0.0), decal(0.5)]);
    m = OwnedMesh::from_polygons(&faces, &[]);
    let o = visible();
    let out = run(&m, &o);
    sound(&m, &out, &o);
    let place = |p: u32| out.poly_source.iter().position(|&q| q == p).unwrap() as u32;
    let (w, a, b) = (place(first), place(first + 1), place(first + 2));
    // one list holds all three, in the order of the input
    let list = (0..out.node_type.len()).map(|n| &out.node_list[out.node_list_start[n] as usize..out.node_list_start[n + 1] as usize]).find(|l| l.contains(&w)).unwrap();
    let at = |q: u32| list.iter().position(|&x| x == q).expect("same list");
    assert!(at(w) < at(a) && at(a) < at(b), "{list:?}");
}

#[test]
fn moving_parts_keep_their_place_in_the_tree() {
    for name in ["features", "subobjects", "mixed"] {
        let (m, o) = (model(name), visible());
        let out = run(&m, &o);
        sound(&m, &out, &o);
        let codes: Vec<&str> = out.report["warnings"].as_array().unwrap().iter().map(|w| w["code"].as_str().unwrap()).collect();
        assert!(!codes.contains(&"SUBOBJECT_UNORDERED"), "{name}: {codes:?}");
    }
}

/// Cards and two parts of one face each, at x = 6 -/+ `off`, 1 wide.
fn two_parts(off: f32) -> OwnedMesh {
    let m = cards(40);
    let own = m.poly_flags.len();
    let mut faces: Vec<Face> = m.poly_loop_start.windows(2).map(|w| m.loop_vertex[w[0] as usize..w[1] as usize].iter().map(|&v| m.vertices[v as usize]).collect()).collect();
    faces.extend([6.0 - off, 6.0 + off].map(|x| quad([x, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5])));
    let mut m = OwnedMesh::from_polygons(&faces, &[]);
    m.poly_flags = vec![FLAG_NO_COVER; faces.len()];
    m.poly_subobject = (0..faces.len()).map(|k| k.saturating_sub(own - 1) as u32).collect();
    let part = Subobject::fixed(0, [0.0, 0.0, 0.0, 1.0], [0.0; 3]);
    m.subobjects.extend([part, part]);
    m
}

#[test]
fn two_parts_that_touch_or_overlap_do_not_stop_the_search() {
    for (name, off, unordered) in [("apart", 1.5, false), ("touching", 0.5, false), ("overlapping", 0.3, true)] {
        let (m, o) = (two_parts(off), visible());
        let out = run(&m, &o);
        let (_, planes) = sound(&m, &out, &o);
        assert!(planes > 1, "{name}: {planes} planes");
        let codes: Vec<&str> = out.report["warnings"].as_array().unwrap().iter().map(|w| w["code"].as_str().unwrap()).collect();
        assert_eq!(codes.contains(&"SUBOBJECT_UNORDERED"), unordered, "{name}: {codes:?}");
    }
}

#[test]
fn a_hand_plane_goes_first_and_cuts_nothing() {
    let mut m = cards(40);
    let plane = [1.0, 0.0, 0.0, -0.3];
    (m.split_planes, m.split_subobject) = (vec![plane], vec![0]);
    let o = visible();
    let out = run(&m, &o);
    sound(&m, &out, &o);
    assert_eq!(out.report["split_planes"]["used"], 1, "{}", out.report["split_planes"]);
    let first = (0..out.node_type.len()).find(|&n| out.node_type[n] == 1 && out.node_plane[n] != [0.0; 4]).unwrap();
    assert_eq!(out.node_plane[first], plane);
}

#[test]
fn few_node_bytes_mean_few_planes() {
    let m = cards(40);
    let mut o = visible();
    let all = sound(&m, &run(&m, &o), &o).1;
    o.node_limit = 4 * m.poly_flags.len() as u32 + 200;
    let few = sound(&m, &run(&m, &o), &o).1;
    assert!(few <= 4 && few < all, "{few} planes of {all}");
}

#[test]
fn partial_mode_orders_the_see_through_faces_only() {
    let mut m = cards(40);
    m.poly_flags.iter_mut().step_by(3).for_each(|f| *f = FLAG_TRANSLUCENT);
    let mut o = visible();
    o.mode = Mode::Partial;
    let out = run(&m, &o);
    sound(&m, &out, &o);
}

#[test]
fn odd_settings_do_no_harm() {
    let m = cards(8);
    for (key, value) in [("visible_views", 0.0), ("visible_size", 0.0), ("visible_hole", 0.0), ("visible_hole", 9.0), ("visible_gain", -1.0),
                         ("visible_planes", 0.0), ("visible_tries", 0.0), ("visible_rounds", 0.0), ("visible_views", f64::NAN)] {
        let mut o = visible();
        o.params.insert(key.into(), value);
        sound(&m, &run(&m, &o), &o);
    }
    // nothing, one face, two faces
    for n in [0, 1, 2] {
        let mut m = cards(1);
        m = OwnedMesh::from_polygons(&vec![vec![m.vertices[0], m.vertices[1], m.vertices[2]]; n], &[]);
        run(&m, &visible());
    }
}

#[test]
fn parts_with_many_layers_do_not_overflow_the_weights() {
    // two parts of many sheets, seen from both sides, behind a card that is seen from its front only
    let sheets = 60;
    let mut faces: Vec<Face> = vec![quad([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0])];
    for start in [0.5f32, 5.0] {
        for k in 0..sheets {
            let f = quad([0.0, start + 0.1 * k as f32, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0]);
            faces.push(f.iter().rev().copied().collect());
            faces.push(f);
        }
    }
    let mut m = OwnedMesh::from_polygons(&faces, &[]);
    m.poly_flags[0] = FLAG_NO_COVER;
    m.poly_subobject = (0..faces.len()).map(|k| if k == 0 { 0 } else { 1 + (k > 2 * sheets) as u32 }).collect();
    let part = Subobject::fixed(0, [0.0, 0.0, 0.0, 8.0], [0.0; 3]);
    m.subobjects.extend([part, part]);
    let mut o = visible();
    o.params.extend([("visible_views".into(), 1500.0), ("visible_size".into(), 12.0)]);
    let out = run(&m, &o);
    sound(&m, &out, &o);
}

#[test]
fn every_strategy_is_rated_by_the_same_measure() {
    let rating = |out: &Output| (out.report["rating"]["wrong"].as_f64().unwrap(), out.report["rating"]["worst"].as_f64().unwrap());
    let rated = |mut o: Options| {
        o.params.insert("visible_rate".into(), 1.0);
        o
    };
    // the order's own estimate, read again from the finished tree: with cuts, and with moving parts
    for (m, o) in [(cards(40), visible()), (cards(28), cutting()), (two_parts(0.0), visible()), (two_parts(-0.5), visible())] {
        let out = run(&m, &rated(o.clone()));
        let own = &out.report["visible"];
        assert_eq!(rating(&out), (own["wrong"].as_f64().unwrap(), own["worst"].as_f64().unwrap()));
        assert_eq!(arrays(out), arrays(run(&m, &o)), "the rating changes nothing");
    }
    // the exact order has nothing wrong, no order at all has a lot
    let m = cards(28);
    let mut o = visible();
    let of = |o: &Options, s: StrategyName| rating(&run(&m, &rated(Options { strategy: s, ..o.clone() })));
    let (exact, plain) = (of(&o, StrategyName::Greedy), of(&o, StrategyName::None));
    assert!(exact.0 < 0.05 && plain.0 > 2.0, "{exact:?} {plain:?}");
    // an allowed overhang lies between them
    o.params.insert("graze".into(), 0.05);
    let loose = of(&o, StrategyName::Greedy);
    assert!(loose.0 > exact.0 && loose.0 < plain.0, "{loose:?}");
    assert!(run(&m, &visible()).report["rating"].is_null());
}
