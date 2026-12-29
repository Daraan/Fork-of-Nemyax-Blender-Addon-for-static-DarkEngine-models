//! Child subobjects against their parent's polygons and against each other (core.md 5.4).
//! The certificate and the rays follow the calls, with every joint at rest.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{Mode, Output, StrategyName, Subobject};

fn greedy() -> darkbsp::Options {
    opts(Mode::Full, StrategyName::Greedy)
}

fn codes(out: &Output) -> Vec<String> {
    out.report["warnings"].as_array().unwrap().iter().map(|w| w["code"].as_str().unwrap().to_string()).collect()
}

fn warned(out: &Output, code: &str) -> Vec<u64> {
    let w = out.report["warnings"].as_array().unwrap().iter().find(|w| w["code"] == code);
    w.map(|w| w["subobjects"].as_array().unwrap().iter().map(|s| s.as_u64().unwrap()).collect()).unwrap_or_default()
}

fn clean(m: &OwnedMesh, out: &Output, o: &darkbsp::Options) {
    assert_clean(m, out, o);
    assert_eq!(rays(m, out, o).error_pixels, 0);
}

/// A square of half-size `r` in the plane `axis` = `at`, facing +axis.
fn square(axis: usize, at: f32, r: f32, centre: [f32; 2]) -> Vec<[f32; 3]> {
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    [[-r, -r], [r, -r], [r, r], [-r, r]]
        .iter()
        .map(|c| {
            let mut p = [0.0; 3];
            (p[axis], p[u], p[v]) = (at, centre[0] + c[0], centre[1] + c[1]);
            p
        })
        .collect()
}

/// A root with `root` polygons and one child per entry of `children`: (its polygons in its
/// own space, its placement).
fn family(root: &[Vec<[f32; 3]>], children: &[(Vec<Vec<[f32; 3]>>, Subobject)]) -> OwnedMesh {
    let all: Vec<Vec<[f32; 3]>> = root.iter().cloned().chain(children.iter().flat_map(|c| c.0.clone())).collect();
    let mut m = OwnedMesh::from_polygons(&all, &[]);
    let mut p = root.len();
    for (c, (polys, sub)) in children.iter().enumerate() {
        for _ in polys {
            m.poly_subobject[p] = c as u32 + 1;
            p += 1;
        }
        m.subobjects.push(*sub);
    }
    m
}

fn at(anchor: [f32; 3]) -> Subobject {
    Subobject::fixed(0, [0.0, 0.0, 0.0, 1.0], anchor)
}

#[test]
fn the_flap_of_the_features_model_is_drawn_between_its_parents_faces() {
    let (m, o) = (model("features"), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    // root: one call node with the flap in the middle of the list, not after everything
    let call = (0..out.node_type.len()).find(|&i| out.node_type[i] == 2).expect("a call node");
    let listed = (out.node_list_start[call + 1] - out.node_list_start[call]) as usize;
    assert_eq!(listed, 4);
    assert!(out.node_before[call] > 0 && (out.node_before[call] as usize) < listed, "before {}", out.node_before[call]);
    assert_eq!((count(&out, "cuts"), count(&out, "split_nodes")), (0, 0));
    assert_eq!(codes(&out), Vec::<String>::new());
}

#[test]
fn the_legacy_layout_of_the_features_model_fails_the_check() {
    // what greedy wrote before: all parent polygons in one list, then the child. The old
    // exporter's sort still writes that. The lamp hangs above the flap and is drawn before it.
    let (m, o) = (model("features"), opts(Mode::Full, StrategyName::BaselineOld));
    let out = run(&m, &o);
    let call = (0..out.node_type.len()).find(|&i| out.node_type[i] == 2).expect("a call node");
    assert_eq!(out.node_before[call], out.node_list_start[call + 1] - out.node_list_start[call]);
    let v = check(&m, &out, &o);
    assert!(v.cross_total > 0, "{v:?}");
    assert!(rays(&m, &out, &o).error_pixels > 0);
}

#[test]
fn the_subobjects_model_is_clean_at_rest_and_names_the_joints_that_sweep_into_the_base() {
    let (m, o) = (model("subobjects"), greedy());
    let out = run(&m, &o);
    // arm (1) and lever (6) turn through the top of the base; the door (4) slides clear
    assert_eq!(warned(&out, "SUBOBJECT_MOTION"), vec![1, 6]);
    // the knob (5) sticks through a face of the door (4): no order of the two is right
    assert_eq!(warned(&out, "SUBOBJECT_UNORDERED"), vec![5]);
    let v = check(&m, &out, &o);
    let sub = |q: u32| m.poly_subobject[out.poly_source[q as usize] as usize];
    assert!(v.structure.is_empty() && v.hard_total == v.cross_total && v.hard_total == v.hard.len(), "{v:?}");
    assert!(v.hard.iter().all(|&(i, j)| [sub(i), sub(j)] == [4, 5] || [sub(i), sub(j)] == [5, 4]), "{:?}", v.hard);
    assert_eq!(count(&out, "cuts"), 0);
    assert_eq!(count(&out, "fork_nodes"), 0);
}

#[test]
fn child_order_can_be_switched_off_and_then_the_flap_is_drawn_last_again() {
    let (m, mut o) = (model("features"), greedy());
    o.params.insert("child_order".into(), 0.0);
    let out = run(&m, &o);
    let call = (0..out.node_type.len()).find(|&i| out.node_type[i] == 2).expect("a call node");
    assert_eq!(out.node_before[call], 4);
    let v = check(&m, &out, &o);
    // the lamp, which hangs above the flap, is drawn before it
    assert!(v.cross_total > 0 && v.cross_total == v.hard_total, "{v:?}");
}

#[test]
fn none_and_the_baselines_keep_the_legacy_layout() {
    for strategy in [StrategyName::None, StrategyName::BaselineOld, StrategyName::BaselineQbsp] {
        let out = run(&model("subobjects"), &opts(Mode::Full, strategy));
        // base: fork, fork; arm: fork; door: call. Every polygon comes before the children.
        assert_eq!((count(&out, "fork_nodes"), count(&out, "call_nodes")), (3, 1), "{strategy:?}");
        for i in (0..out.node_type.len()).filter(|&i| out.node_type[i] == 2) {
            assert_eq!(out.node_before[i], out.node_list_start[i + 1] - out.node_list_start[i]);
        }
    }
}

#[test]
fn two_children_get_a_plane_between_them_and_a_child_is_never_cut_by_one() {
    // two boxes of one face each, side by side over a floor
    let floor = vec![square(2, 0.0, 4.0, [0.0, 0.0])];
    let card = |x: f32| (vec![square(0, 0.0, 0.5, [0.0, 0.0])], at([x, 0.0, 1.0]));
    let (m, o) = (family(&floor, &[card(-2.0), card(2.0)]), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    assert_eq!((count(&out, "split_nodes"), count(&out, "fork_nodes"), count(&out, "call_nodes"), count(&out, "cuts")), (1, 0, 2, 0));
    // the plane is free: no polygon's plane lies between the two
    let split = (0..out.node_type.len()).find(|&i| out.node_type[i] == 1).unwrap();
    assert_eq!(out.node_plane_poly[split], -1);
    assert!(out.node_plane[split] != [0.0; 4]);
}

#[test]
fn a_child_is_placed_with_its_rotation() {
    // The child is a card in its own plane x = 0. Turned a quarter about z it stands in the
    // parent's plane y = 0, in front of the wall at y = -1 (which faces +y) and behind the
    // glass at y = 1 (which faces +y too): wall, child, glass. Unturned it would cross both.
    let wall = square(1, -1.0, 2.0, [0.0, 0.0]);
    let glass = square(1, 1.0, 2.0, [0.0, 0.0]);
    let turned = Subobject { basis: [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], ..at([0.0; 3]) };
    let child = vec![square(0, 0.0, 1.5, [0.0, 0.0])];
    let (m, o) = (family(&[glass.clone(), wall.clone()], &[(child.clone(), turned)]), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    let call = (0..out.node_type.len()).find(|&i| out.node_type[i] == 2).unwrap();
    assert_eq!((out.node_before[call], count(&out, "cuts"), count(&out, "split_nodes")), (1, 0, 0));
    assert_eq!(out.poly_source[out.node_list[out.node_list_start[call] as usize] as usize], 1, "the wall first");
    // unturned, the child runs through both faces: no order is right, and the report says so
    let out = run(&family(&[glass, wall], &[(child, at([0.0; 3]))]), &o);
    assert_eq!(warned(&out, "SUBOBJECT_UNORDERED"), vec![1]);
}

#[test]
fn a_child_under_a_warped_parent_face_is_ordered_against_it_exactly() {
    // W is a saddle around z = 0 that faces +z, its corners 0.02 off its plane. The child card
    // lies flat at z = -0.01 under the middle of W: inside W's warp of W's plane, but under W's
    // surface everywhere. So it is behind W and must be called before it. That needs
    // warp_band 0: with 1, the default, the warp of W widens W's plane for the child too
    // (core.md 8.1).
    let mut w = square(2, 0.0, 2.0, [0.0, 0.0]);
    for (p, z) in w.iter_mut().zip([0.02, -0.02, 0.02, -0.02]) {
        p[2] = z;
    }
    let child = vec![square(2, 0.0, 0.5, [0.0, 0.0])];
    let (m, mut o) = (family(&[w], &[(child, at([0.0, 0.0, -0.01]))]), greedy());
    o.params.insert("warp_band".into(), 0.0);
    let out = run(&m, &o);
    clean(&m, &out, &o);
    let call = (0..out.node_type.len()).find(|&i| out.node_type[i] == 2).expect("a call node");
    assert_eq!((out.node_before[call], count(&out, "cuts")), (0, 0), "W after the call");
    assert_eq!(warned(&out, "SUBOBJECT_UNORDERED"), Vec::<u64>::new());
}

#[test]
fn a_sliding_child_is_ordered_for_its_whole_way() {
    // A pane at x = 1.5 facing +x. The child card rests at x = 0 and slides along x to 3: it
    // passes the pane's plane beside the pane (the pane is at y > 2), so a plane in between
    // must keep them apart for every pose. At rest alone, "child, pane" in one list would do.
    let pane = square(0, 1.5, 1.0, [3.5, 0.0]);
    let slider = Subobject { motion: 2, range: [0.0, 3.0], ..at([0.0; 3]) };
    let child = vec![square(0, 0.0, 1.0, [0.0, 0.0])];
    let (m, o) = (family(&[pane.clone()], &[(child.clone(), slider)]), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    assert_eq!((count(&out, "split_nodes"), codes(&out)), (1, vec![]));
    // the same child without the joint needs no plane
    let out = run(&family(&[pane.clone()], &[(child.clone(), at([0.0; 3]))]), &o);
    assert_eq!(count(&out, "split_nodes"), 0);
    // sliding through the pane itself cannot be ordered: rest pose, and a warning
    let through = square(0, 1.5, 1.0, [0.0, 0.0]);
    let (m, o) = (family(&[through], &[(child, slider)]), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    assert_eq!((warned(&out, "SUBOBJECT_MOTION"), count(&out, "split_nodes")), (vec![1], 0));
    assert_eq!(out.report["warnings"][0]["polys"], serde_json::json!([0]));
}

#[test]
fn a_turning_child_is_ordered_for_its_whole_swing() {
    // The child card hangs in its plane y = 0 below its hinge (the x axis) and swings up to a
    // quarter turn towards +y. A pane at y = 0.5 facing +y is behind it at rest, but the swing
    // passes the pane's plane below the pane.
    let pane = square(1, 0.5, 0.4, [2.0, 0.0]);
    let child = vec![square(1, 0.0, 0.5, [-1.0, 0.0])];
    let hinge = Subobject { motion: 1, range: [0.0, std::f32::consts::FRAC_PI_2], ..at([0.0; 3]) };
    let (m, o) = (family(&[pane.clone()], &[(child.clone(), hinge)]), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    assert_eq!((count(&out, "split_nodes"), codes(&out)), (1, vec![]));
    let out = run(&family(&[pane], &[(child, at([0.0; 3]))]), &o);
    assert_eq!(count(&out, "split_nodes"), 0);
}

#[test]
fn without_trusted_after_lists_a_child_is_the_last_thing_in_its_list() {
    let (m, mut o) = (model("features"), greedy());
    o.traversal.own_lists = darkbsp::OwnLists::BeforeOnly;
    let out = run(&m, &o);
    clean(&m, &out, &o);
    for i in (0..out.node_type.len()).filter(|&i| out.node_type[i] == 2) {
        assert_eq!(out.node_before[i], out.node_list_start[i + 1] - out.node_list_start[i], "call node {i} has an after-list");
    }
    assert!(count(&out, "split_nodes") > 0);
}

#[test]
fn a_grandchild_counts_as_part_of_its_parent() {
    // The wall stands in y = -1 and faces +y. The child's own face lies in the wall's plane,
    // beside the wall: alone it may be drawn after the wall. Its own child sits behind the
    // wall's plane, so the call has to come before the wall.
    let wall = square(1, -1.0, 2.0, [0.0, 0.0]);
    let child = (vec![square(1, -1.0, 0.5, [0.0, 4.0])], at([0.0; 3]));
    let grandchild = (vec![square(1, 0.0, 0.5, [0.0, 0.0])], at([0.0, -3.0, 0.0]));
    let before = |m: &OwnedMesh| {
        let (o, out) = (greedy(), run(m, &greedy()));
        clean(m, &out, &o);
        let call = (0..out.node_type.len()).find(|&i| out.node_type[i] == 2).unwrap();
        out.node_before[call]
    };
    let mut m = family(&[wall.clone()], &[child.clone(), grandchild]);
    m.subobjects[2].parent = 1;
    assert_eq!(before(&m), 0);
    assert_eq!(before(&family(&[wall], &[child])), 1);
}

/// A box with its six faces looking outward.
fn cuboid(lo: [f32; 3], hi: [f32; 3]) -> Vec<Vec<[f32; 3]>> {
    let mut out = Vec::new();
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for (at, flip) in [(hi[axis], false), (lo[axis], true)] {
            let mut face: Vec<[f32; 3]> = [[lo[u], lo[v]], [hi[u], lo[v]], [hi[u], hi[v]], [lo[u], hi[v]]]
                .iter()
                .map(|c| {
                    let mut p = [0.0; 3];
                    (p[axis], p[u], p[v]) = (at, c[0], c[1]);
                    p
                })
                .collect();
            if flip {
                face.reverse();
            }
            out.push(face);
        }
    }
    out
}

/// The mesh with each listed child turned by an angle about its joint (its own x axis).
fn posed(m: &OwnedMesh, turns: &[(usize, f32)]) -> OwnedMesh {
    let mut m = m.clone();
    for &(c, angle) in turns {
        let (b, (s, co)) = (m.subobjects[c].basis, angle.sin_cos());
        let rx = [[1.0, 0.0, 0.0], [0.0, co, -s], [0.0, s, co]];
        m.subobjects[c].basis = [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| b[i][k] * rx[k][j]).sum()));
    }
    m
}

#[test]
fn a_door_flush_in_its_frame_is_ordered_for_its_swing_and_not_only_shut() {
    // Two posts and a lintel; the leaf fills the opening and turns about its bottom edge. Its
    // top corner grazes the lintel on the way (by 0.0025), so the swing does run into the
    // lintel's bottom face. That must not cost the order against the posts and the lintel for
    // every other angle (DromEd, 2026-12-25: the frame was painted over the open leaf).
    let mut frame = cuboid([-1.2, -0.1, 0.0], [-1.0, 0.1, 2.2]);
    frame.extend(cuboid([1.0, -0.1, 0.0], [1.2, 0.1, 2.2]));
    frame.extend(cuboid([-1.0, -0.1, 2.0], [1.0, 0.1, 2.2]));
    let hinge = Subobject { motion: 1, range: [0.0, std::f32::consts::FRAC_PI_2], ..at([0.0; 3]) };
    let (m, o) = (family(&frame, &[(cuboid([-1.0, -0.1, 0.0], [1.0, 0.1, 2.0]), hinge)]), greedy());
    let out = run(&m, &o);
    for angle in [0.0, 0.3, 0.8, 1.2, 1.5] {
        let open = posed(&m, &[(1, angle)]);
        let v = check(&open, &out, &o);
        assert!(v.hard_total == 0 && v.structure.is_empty(), "leaf at {angle}: {} hard, first {:?}", v.hard_total, v.hard.first());
        assert_eq!(rays(&open, &out, &o).error_pixels, 0, "leaf at {angle}");
    }
    // the report still names the face that limits the swing: the lintel's bottom
    assert_eq!(warned(&out, "SUBOBJECT_MOTION"), vec![1]);
    assert_eq!(out.report["warnings"][0]["polys"], serde_json::json!([17]));
    assert_eq!(count(&out, "cuts"), 0);
}

#[test]
fn the_relaxed_rule_does_not_trade_a_childs_order_for_a_few_bytes() {
    // small flaps among crossing cards: where greedy orders every flap, lookahead must too
    for seed in [9, 20] {
        let mut rng = darkbsp::strategy::Rng(seed);
        let cards = darkbsp::generate::cards(14, seed);
        let root: Vec<Vec<[f32; 3]>> = cards.vertices.chunks(4).map(|c| c.to_vec()).collect();
        let flap = vec![vec![[-0.06, -0.06, -0.018], [0.06, -0.06, 0.018], [0.06, 0.06, 0.018], [-0.06, 0.06, -0.018]]];
        let flaps: Vec<_> = (0..3).map(|_| (flap.clone(), at([0, 1, 2].map(|_| (1.8 * rng.unit() - 0.9) as f32)))).collect();
        let m = family(&root, &flaps);
        for s in [StrategyName::Greedy, StrategyName::Lookahead] {
            let mut o = opts(Mode::Full, s);
            o.time_budget_ms = 120_000;
            o.params.insert("cut_rule".into(), 1.0);
            assert_eq!(warned(&run(&m, &o), "SUBOBJECT_UNORDERED"), Vec::<u64>::new(), "seed {seed} {s:?}");
        }
    }
}

#[test]
fn the_twin_doors_model_is_right_with_its_leaves_open() {
    let path = format!("{}/../../../bench/models/twin_doors.json", env!("CARGO_MANIFEST_DIR"));
    let (m, o) = (OwnedMesh::load(path).expect("bench model"), greedy());
    let out = run(&m, &o);
    for (left, right) in [(0.0, 0.0), (0.4, 0.4), (1.0, 1.0), (1.5, 1.5), (0.0, 1.2), (0.9, 0.3)] {
        let open = posed(&m, &[(1, left), (2, right)]);
        let v = check(&open, &out, &o);
        assert!(v.hard_total == 0 && v.structure.is_empty(), "leaves at {left}, {right}: {} hard, first {:?}", v.hard_total, v.hard.first());
        assert_eq!(rays(&open, &out, &o).error_pixels, 0, "leaves at {left}, {right}");
    }
}

/// foliage_cluster with cubes of a tenth of its width as children at random places in it. The
/// second and every further one swings by up to a quarter turn.
fn cubes_in_foliage(seed: u64, cubes: usize) -> OwnedMesh {
    let mut m = model("foliage_cluster");
    let corner = |pick: fn(f32, f32) -> f32| m.vertices.iter().copied().reduce(|a, b| [0, 1, 2].map(|k| pick(a[k], b[k]))).unwrap();
    let (lo, hi) = (corner(f32::min), corner(f32::max));
    let mut rng = darkbsp::strategy::Rng(seed);
    let h = 0.05 * (hi[0] - lo[0]);
    for c in 1..=cubes {
        for face in cuboid([-h; 3], [h; 3]) {
            m.loop_vertex.extend(m.vertices.len() as u32..m.vertices.len() as u32 + 4);
            m.vertices.extend(face);
            m.poly_loop_start.push(m.loop_vertex.len() as u32);
            m.poly_flags.push(darkbsp::FLAG_TRANSLUCENT);
            m.poly_subobject.push(c as u32);
        }
        let place = at([0, 1, 2].map(|k| lo[k] + rng.unit() as f32 * (hi[k] - lo[k])));
        m.subobjects.push(if c == 1 { place } else { Subobject { motion: 1, range: [0.0, std::f32::consts::FRAC_PI_2], ..place } });
    }
    m
}

/// Builds 60 models and checks that the foliage is in order and that whatever is wrong with a
/// child is announced.
fn foliage_stays_in_order(cubes: usize, o: &darkbsp::Options) {
    let next = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                loop {
                    let seed = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if seed >= 60 {
                        return;
                    }
                    let m = cubes_in_foliage(seed, cubes);
                    let out = run(&m, o);
                    let v = check(&m, &out, o);
                    assert!(v.structure.is_empty() && v.hard_total == v.cross_total, "{cubes} cubes, seed {seed}: {} pairs wrong inside a subobject", v.hard_total - v.cross_total);
                    assert!(v.cross_total == 0 || !warned(&out, "SUBOBJECT_UNORDERED").is_empty(), "{cubes} cubes, seed {seed}: {} across, no warning", v.cross_total);
                }
            });
        }
    });
}

#[test]
fn a_child_anywhere_in_dense_foliage_never_breaks_the_order_of_the_foliage() {
    foliage_stays_in_order(1, &greedy());
}

#[test]
fn several_moving_children_in_dense_foliage_never_break_its_order_either() {
    foliage_stays_in_order(4, &greedy());
    let mut last = greedy();
    last.traversal.own_lists = darkbsp::OwnLists::BeforeOnly;
    foliage_stays_in_order(2, &last);
    let mut search = opts(Mode::Full, StrategyName::Restarts);
    search.params.insert("restarts".into(), 4.0);
    search.threads = 1;
    foliage_stays_in_order(2, &search);
}

#[test]
fn a_child_that_touches_no_face_gets_its_own_region_even_if_faces_must_be_cut_for_it() {
    // Four long cards around a cube, like the blades of a pinwheel. The plane of each runs
    // through the cube, and every plane between the cube and a card cuts another card.
    let card = |z: f32, x: [f32; 2], y: [f32; 2]| vec![[x[0], y[0], z], [x[1], y[0], z], [x[1], y[1], z], [x[0], y[1], z]];
    let cards = [
        card(0.0, [1.0, 2.0], [-3.0, 3.0]),
        card(0.1, [-3.0, 0.9], [1.0, 2.0]),
        card(0.2, [-2.0, -1.0], [-3.0, 0.9]),
        card(0.3, [-0.9, 3.0], [-2.0, -1.0]),
    ];
    let (m, o) = (family(&cards, &[(cuboid([-0.5; 3], [0.5; 3]), at([0.0; 3]))]), greedy());
    let out = run(&m, &o);
    clean(&m, &out, &o);
    assert_eq!(codes(&out).iter().filter(|c| c.starts_with("SUBOBJECT")).count(), 0, "{:?}", codes(&out));
    assert!(count(&out, "cuts") > 0);
    // no fragment belongs to the child
    assert_eq!(out.poly_source.iter().filter(|&&p| m.poly_subobject[p as usize] == 1).count(), 6);
}

#[test]
fn a_part_pushed_a_little_into_its_parent_is_drawn_after_the_face_it_sticks_out_of() {
    // a post, and a box that sticks out of its side at x = -1: no order is right from every side.
    // The face it sticks out of goes first and hides only the box's inner end; the post's other
    // faces come after the box, which is behind them. In either input order of the faces
    for turned in [false, true] {
        let mut post = cuboid([-1.0, -1.0, -4.0], [1.0, 1.0, 4.0]);
        if turned {
            post.reverse();
        }
        let side = post.iter().position(|f| f.iter().all(|v| v[0] == -1.0)).unwrap() as u32;
        let m = family(&post, &[(cuboid([-3.0, -0.5, -0.5], [-0.8, 0.5, 0.5]), at([0.0; 3]))]);
        for o in [greedy(), opts(Mode::Full, StrategyName::Auto)] {
            let out = run(&m, &o);
            assert_eq!(count(&out, "cuts"), 0);
            assert!(codes(&out).contains(&"SUBOBJECT_UNORDERED".into()), "{:?}", codes(&out));
            let call = out.node_type.iter().position(|&t| t == 2).unwrap();
            let (from, to) = (out.node_list_start[call] as usize, out.node_list_start[call + 1] as usize);
            let before = from + out.node_before[call] as usize;
            let faces = |r: std::ops::Range<usize>| out.node_list[r].iter().map(|&q| out.poly_source[q as usize]).collect::<Vec<_>>();
            assert_eq!((faces(from..before), faces(before..to).len()), (vec![side], 5), "turned {turned}");
        }
    }
}

#[test]
fn the_grazing_limit_holds_in_a_child_that_its_basis_enlarges() {
    // a floor 10 across and a card, 6 wide, that reaches 0.09 through it: a square with 7.3 % of the size
    let child = vec![square(2, 0.0, 5.0, [0.0, 0.0]), vec![[0.0, -3.0, -0.09], [0.0, 3.0, -0.09], [0.0, 3.0, 3.0], [0.0, -3.0, 3.0]]];
    let mut o = greedy();
    o.params.insert("graze".into(), 0.075);
    for scale in [0.5, 1.0, 2.0, 4.0] {
        let basis = [[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale]];
        let m = family(&[square(2, -50.0, 90.0, [0.0, 0.0])], &[(child.clone(), Subobject { basis, ..at([0.0; 3]) })]);
        let out = run(&m, &o);
        assert_eq!(count(&out, "cuts"), 0, "scale {scale}");
        assert_clean(&m, &out, &o);
    }
}
