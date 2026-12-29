//! Options and inputs the add-on never sends, which API callers can: they must still give a
//! correct tree, not a crash or a silently wrong order.

mod common;

use common::*;
use darkbsp::model_json::OwnedMesh;
use darkbsp::{FLAG_TRANSLUCENT, Mode, StrategyName, Subobject, generate};

#[test]
fn an_epsilon_thinner_than_f32_corners_is_raised_and_the_build_ends() {
    // Cut corners are rounded to f32. With a plane thinner than that rounding a piece still
    // straddles the plane it was cut by, which cut it again until the stack overflowed.
    let m = generate::soup(60, 0);
    for eps in [1e-9, 1e-12] {
        let mut o = opts(Mode::Full, StrategyName::Greedy);
        o.epsilon = eps;
        let out = run(&m, &o);
        assert_eq!(out.report["internal"]["unresolved"], 0, "eps {eps}");
        assert_clean(&m, &out, &o);
    }
}

#[test]
fn a_nan_warp_band_is_the_default_warp_band() {
    // Two cards warped by 0.01: with NaN every band comparison was false, their planes saw
    // everything as lying on them, and conflicts were dropped without any error.
    let mut m = generate::cards(10, 1);
    for (q, k) in [(0, 2), (1, 0)] {
        let c = m.loop_vertex[m.poly_loop_start[q] as usize + 2] as usize;
        m.vertices[c][k] += 0.01;
    }
    let o = opts(Mode::Full, StrategyName::Greedy);
    let mut nan = o.clone();
    nan.params.insert("warp_band".into(), f64::NAN);
    assert_eq!(nan.warp_band(), o.warp_band());
    let (out, want) = (run(&m, &nan), run(&m, &o));
    assert_eq!((&out.node_list, &out.loop_vertex, count(&out, "cuts")), (&want.node_list, &want.loop_vertex, count(&want, "cuts")));
    assert_clean(&m, &out, &o);
}

/// Six cards at the root and a turning bar as child 1, then `empties` children without faces.
fn bar_and_empties(empties: usize) -> OwnedMesh {
    let mut m = generate::cards(6, 3);
    let (lo, hi) = ([0.0, -0.05, -0.05], [0.3, 0.05, 0.05]);
    let p = |x: usize, y: usize, z: usize| [[lo[0], hi[0]][x], [lo[1], hi[1]][y], [lo[2], hi[2]][z]];
    let faces = [
        [p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)], [p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)],
        [p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)], [p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)],
        [p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)], [p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)],
    ];
    for f in &faces {
        m.loop_vertex.extend(m.vertices.len() as u32..m.vertices.len() as u32 + 4);
        m.vertices.extend(f);
        m.poly_loop_start.push(m.loop_vertex.len() as u32);
        m.poly_flags.push(FLAG_TRANSLUCENT);
        m.poly_subobject.push(1);
    }
    m.subobjects.push(Subobject { motion: 1, range: [0.0, 1.5], ..Subobject::fixed(0, [0.0; 4], [1.5, 1.5, 1.5]) });
    for k in 0..empties {
        m.subobjects.push(Subobject::fixed(0, [0.0; 4], [0.1 * k as f32, 0.0, 0.0]));
    }
    m
}

#[test]
fn children_without_faces_change_nothing_for_their_siblings() {
    // Two empty children used to conflict with each other in a cycle no plane breaks: a false
    // SUBOBJECT_UNORDERED, and the turning bar was ordered for its rest pose only.
    let o = opts(Mode::Full, StrategyName::Greedy);
    let warnings = |m: &OwnedMesh| {
        let out = run(m, &o);
        assert_clean(m, &out, &o);
        (out.report["internal"]["unresolved"].clone(), out.report["warnings"].clone())
    };
    assert_eq!(warnings(&bar_and_empties(2)), warnings(&bar_and_empties(0)));
}

#[test]
fn a_child_without_faces_does_not_move_its_sibling_behind_the_faces_after_it() {
    // floor, child, roof, all facing up: one list with the child in the middle, no split
    let square = |z: f32| vec![[-1.0, -1.0, z], [1.0, -1.0, z], [1.0, 1.0, z], [-1.0, 1.0, z]];
    let mut m = OwnedMesh::from_polygons(&[square(0.0), square(3.0), square(1.0)], &[0; 3]);
    m.poly_subobject[2] = 1;
    m.subobjects.push(Subobject::fixed(0, [0.0; 4], [0.0; 3]));
    let o = opts(Mode::Full, StrategyName::Greedy);
    assert_clean(&m, &run(&m, &o), &o);
    m.subobjects.push(Subobject::fixed(0, [0.0; 4], [0.0; 3]));
    assert_clean(&m, &run(&m, &o), &o);
}
