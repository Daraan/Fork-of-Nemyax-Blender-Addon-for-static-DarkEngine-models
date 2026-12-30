//! Hand-built node tables: the certificate must accept correct orders and catch wrong ones.
use order_check::look::{Look, Mask, look};
use order_check::{Model, NO_POLY, Traversal, certify, certify_flat, raster, raster_inside};

/// Two parallel quads facing +z: A at z = 0, B at z = 1. B is nearer for every eye that sees
/// both, so the only correct static order is A, B.
struct Fixture {
    vertices: Vec<[f32; 3]>,
    poly_loop_start: Vec<u32>,
    loop_vertex: Vec<u32>,
    poly_plane: Vec<[f32; 4]>,
    poly_translucent: Vec<bool>,
    node_type: Vec<u8>,
    node_a: Vec<i32>,
    node_b: Vec<i32>,
    node_plane: Vec<[f32; 4]>,
    node_list_start: Vec<u32>,
    node_list: Vec<u32>,
    node_before: Vec<u32>,
    subobj_node: Vec<u32>,
    subobj_parent: Vec<i32>,
    subobj_matrix: Vec<[f32; 12]>,
}

fn quad(z: f32) -> [[f32; 3]; 4] {
    [[-1.0, -1.0, z], [1.0, -1.0, z], [1.0, 1.0, z], [-1.0, 1.0, z]]
}

impl Fixture {
    fn base() -> Fixture {
        let mut vertices = quad(0.0).to_vec();
        vertices.extend(quad(1.0));
        Fixture {
            vertices,
            poly_loop_start: vec![0, 4, 8],
            loop_vertex: (0..8).collect(),
            poly_plane: vec![[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, -1.0]],
            poly_translucent: vec![true, true],
            node_type: vec![],
            node_a: vec![],
            node_b: vec![],
            node_plane: vec![],
            node_list_start: vec![0],
            node_list: vec![],
            node_before: vec![],
            subobj_node: vec![0],
            subobj_parent: vec![],
            subobj_matrix: vec![],
        }
    }
    fn node(&mut self, ty: u8, a: i32, b: i32, plane: [f32; 4], list: &[u32], before: u32) {
        self.node_type.push(ty);
        self.node_a.push(a);
        self.node_b.push(b);
        self.node_plane.push(plane);
        self.node_list.extend_from_slice(list);
        self.node_list_start.push(self.node_list.len() as u32);
        self.node_before.push(before);
    }
    /// subobj + one raw node with the given list
    fn one_list(list: &[u32]) -> Fixture {
        let mut f = Fixture::base();
        f.node(4, 0, -1, [0.0; 4], &[], 0);
        f.node(0, -1, -1, [0.0; 4], list, list.len() as u32);
        f
    }
    /// subobj + split at z = 0.5 with `behind` and `front` as the polygons of the two children
    fn split(behind: u32, front: u32, d_file: f32) -> Fixture {
        let mut f = Fixture::base();
        f.node(4, 0, -1, [0.0; 4], &[], 0);
        f.node(1, 2, 3, [0.0, 0.0, 1.0, d_file], &[], 0);
        f.node(0, -1, -1, [0.0; 4], &[behind], 1);
        f.node(0, -1, -1, [0.0; 4], &[front], 1);
        f
    }
    fn model(&self) -> Model<'_> {
        Model {
            vertices: &self.vertices,
            poly_loop_start: &self.poly_loop_start,
            loop_vertex: &self.loop_vertex,
            poly_plane: &self.poly_plane,
            poly_translucent: &self.poly_translucent,
            node_type: &self.node_type,
            node_a: &self.node_a,
            node_b: &self.node_b,
            node_plane: &self.node_plane,
            node_list_start: &self.node_list_start,
            node_list: &self.node_list,
            node_before: &self.node_before,
            subobj_node: &self.subobj_node,
            subobj_parent: &self.subobj_parent,
            subobj_matrix: &self.subobj_matrix,
        }
    }
}

#[test]
fn list_far_then_near_is_clean() {
    let v = certify(&Fixture::one_list(&[0, 1]).model(), &Traversal::h0());
    assert_eq!((v.hard.len(), v.structure.len()), (0, 0), "{v:?}");
}

#[test]
fn list_near_then_far_is_a_hard_violation() {
    let v = certify(&Fixture::one_list(&[1, 0]).model(), &Traversal::h0());
    assert_eq!(v.hard, vec![(1, 0)]);
}

#[test]
fn reverse_list_order_flips_the_verdict() {
    let t = Traversal { list_reverse: true, ..Traversal::h0() };
    assert_eq!(certify(&Fixture::one_list(&[1, 0]).model(), &t).hard.len(), 0);
    assert_eq!(certify(&Fixture::one_list(&[0, 1]).model(), &t).hard.len(), 1);
}

#[test]
fn opaque_near_polygon_is_not_order_sensitive_under_zbuffer() {
    let mut f = Fixture::one_list(&[1, 0]);
    f.poly_translucent = vec![true, false]; // B (nearer, drawn first) is opaque
    let t = Traversal { zbuffer_opaque: true, ..Traversal::h0() };
    assert_eq!(certify(&f.model(), &t).hard.len(), 0);
    assert_eq!(certify(&f.model(), &Traversal::h0()).hard.len(), 1);
}

#[test]
fn split_with_each_polygon_on_its_side_is_clean() {
    let v = certify(&Fixture::split(0, 1, -0.5).model(), &Traversal::h0());
    assert_eq!((v.hard.len(), v.structure.len()), (0, 0), "{v:?}");
}

#[test]
fn split_with_swapped_children_is_caught() {
    let v = certify(&Fixture::split(1, 0, -0.5).model(), &Traversal::h0());
    assert_eq!(v.hard.len(), 2, "{v:?}");
}

#[test]
fn flipped_d_sign_is_caught() {
    let t = Traversal { plane_d_sign: -1, ..Traversal::h0() };
    assert!(!certify(&Fixture::split(0, 1, -0.5).model(), &t).hard.is_empty());
    assert!(certify(&Fixture::split(0, 1, 0.5).model(), &t).hard.is_empty());
}

#[test]
fn eye_front_first_front_swaps_the_roles_of_the_children() {
    let t = Traversal { eye_front_first_behind: false, ..Traversal::h0() };
    assert!(certify(&Fixture::split(1, 0, -0.5).model(), &t).hard.is_empty());
    assert!(!certify(&Fixture::split(0, 1, -0.5).model(), &t).hard.is_empty());
}

#[test]
fn before_list_polygon_that_hides_a_child_polygon_is_caught() {
    // split node carries B (the nearer one) in pgons_before, A sits in a child
    let mut f = Fixture::base();
    f.vertices.extend(quad(-1.0)); // C at z = -1, so both children are non-empty
    f.loop_vertex.extend(8..12);
    f.poly_loop_start.push(12);
    f.poly_plane.push([0.0, 0.0, 1.0, 1.0]);
    f.poly_translucent.push(true);
    f.node(4, 0, -1, [0.0; 4], &[], 0);
    f.node(1, 2, 3, [0.0, 0.0, 1.0, 0.5], &[1], 1); // plane z = -0.5, before = [B]
    f.node(0, -1, -1, [0.0; 4], &[2], 1);
    f.node(0, -1, -1, [0.0; 4], &[0], 1);
    let v = certify(&f.model(), &Traversal::h0());
    assert!(v.hard.contains(&(1, 0)), "{v:?}");
}

#[test]
fn fork_node_carries_no_order_and_missing_polygons_are_structure_errors() {
    let mut f = Fixture::base();
    f.node(4, 0, -1, [0.0; 4], &[], 0);
    f.node(1, 0, 0, [0.0; 4], &[0], 1); // fork: zero plane; polygon 1 is in no list
    let v = certify(&f.model(), &Traversal::h0());
    assert_eq!(v.hard.len(), 0);
    assert_eq!(v.structure.len(), 1, "{v:?}");
}

#[test]
fn the_warp_of_a_face_excuses_no_other_face() {
    // warp_band 0 (core.md 8.1). With 1, the default, a face within the warp of another face's
    // plane counts as band.
    //
    // A is warped by +-0.01 around its stored plane z = 0 and drawn first. B is flat at
    // z = -0.01. A has corners 0.02 in front of B's plane and B is 0.01 behind A's plane: A
    // can hide B and is drawn before it. That is a violation, whether B starts at A's corner
    // (1, -1, -0.01) or half a unit away from it.
    for shift in [0.0, 0.5] {
        let mut f = Fixture::one_list(&[0, 1]);
        f.vertices[0][2] = 0.01;
        f.vertices[2][2] = 0.01;
        f.vertices[1][2] = -0.01;
        f.vertices[3][2] = -0.01;
        for (v, x) in f.vertices[4..8].iter_mut().zip([1.0, 3.0, 3.0, 1.0]) {
            (v[0], v[2]) = (x + shift, -0.01);
        }
        f.poly_plane[1] = [0.0, 0.0, 1.0, 0.01];
        let own_warp_only = Traversal { warp_band: 0.0, ..Traversal::h0() };
        let v = certify(&f.model(), &own_warp_only);
        assert_eq!((v.hard.as_slice(), v.band), (&[(0, 1)][..], 0), "shift {shift}: {v:?}");
        let v = certify(&f.model(), &Traversal::h0());
        assert_eq!((v.hard.len(), v.band), (0, 1), "default, shift {shift}: {v:?}");
        // the right order is clean: no band entry is left over
        f.node_list = vec![1, 0];
        let v = certify(&f.model(), &own_warp_only);
        assert_eq!((v.hard.len(), v.band), (0, 0), "shift {shift}: {v:?}");
    }
}

#[test]
fn a_flat_fragment_inherits_the_warp_of_the_polygons_that_share_its_plane() {
    // A was cut in two: A1 (polygon 0) happens to be flat, A2 (polygon 2) carries the warp.
    // Both store A's plane. The builder treats every fragment with the source's band, so the
    // checker must too. A1 lies 0.005 in front of B, all of it within A's warp of B's plane:
    // a warped face within its own warp of a stranger's plane is band, not a hard violation.
    let mut f = Fixture::one_list(&[0, 1, 2]);
    for v in &mut f.vertices[4..8] {
        v[2] = -0.005;
    }
    f.poly_plane[1] = [0.0, 0.0, 1.0, 0.005];
    f.vertices.extend([[5.0, 5.0, 0.01], [6.0, 5.0, -0.01], [6.0, 6.0, 0.01], [5.0, 6.0, -0.01]]);
    f.loop_vertex.extend(8..12);
    f.poly_loop_start.push(12);
    f.poly_plane.push([0.0, 0.0, 1.0, 0.0]);
    f.poly_translucent.push(true);
    let v = certify(&f.model(), &Traversal::h0());
    assert_eq!(v.hard.len(), 0, "{v:?}");
    assert!(v.band >= 1, "{v:?}");
    // The band is no proof. A1 and B are both flat and A1, drawn first, hides B: with no
    // allowance for warp the pair is named.
    let flat = certify_flat(&f.model(), &Traversal::h0());
    assert_eq!((flat.wrong.as_slice(), flat.band), (&[(0, 1)][..], 0), "{flat:?}");
}

#[test]
fn a_fragment_of_a_warped_face_keeps_the_slack_the_builder_gave_the_whole_face() {
    // S is a saddle, warped by 0.03 around its stored plane. Its corners lie at z = -0.02, 0.06,
    // -0.02, 0.02: its outline crosses the plane z = 0 four times, so no cut along that plane
    // exists. The builder puts all of S in front of it, with S's own warp as slack (core.md
    // 8.1). Another plane has cut S into S1 and S2. Each half crosses z = 0 only twice, and
    // each reaches 0.02 behind it. The checker sees the halves only: it must grant them S's
    // warp, or it would refuse what the builder decided for the whole face.
    let mut f = Fixture::base();
    f.vertices = vec![[-1.0, -1.0, -0.02], [0.0, -1.0, 0.02], [0.0, 1.0, 0.0], [-1.0, 1.0, 0.02], [1.0, -1.0, 0.06], [1.0, 1.0, -0.02]];
    f.vertices.extend(quad(-1.0));
    f.loop_vertex = vec![0, 1, 2, 3, 1, 4, 5, 2, 6, 7, 8, 9];
    f.poly_loop_start = vec![0, 4, 8, 12];
    let s = [-0.009999, 0.009999, 0.9999, -0.009999];
    f.poly_plane = vec![s, s, [0.0, 0.0, 1.0, 1.0]];
    f.poly_translucent = vec![true; 3];
    f.node(4, 0, -1, [0.0; 4], &[], 0);
    f.node(1, 2, 3, [0.0, 0.0, 1.0, 0.0], &[], 0);
    f.node(0, -1, -1, [0.0; 4], &[2], 1);
    f.node(0, -1, -1, [0.0; 4], &[0, 1], 2);
    let v = certify(&f.model(), &Traversal::h0());
    assert_eq!((v.hard.len(), v.structure.len()), (0, 0), "{v:?}");
    assert!(v.band >= 2, "{v:?}");
    // with no allowance both halves are on the wrong side of the plane, and that is said
    let flat = certify_flat(&f.model(), &Traversal::h0());
    assert!(flat.hard.contains(&(0, NO_POLY)) && flat.hard.contains(&(1, NO_POLY)), "{flat:?}");
}

// ---- the raster check: rays from many eye points, draw order against real depth order ----

#[test]
fn rays_see_no_error_in_a_correct_list_and_in_a_correct_split() {
    for f in [Fixture::one_list(&[0, 1]), Fixture::split(0, 1, -0.5)] {
        let r = raster(&f.model(), &Traversal::h0(), 64, 32);
        assert_eq!((r.views, r.error_pixels, r.pairs.len()), (64, 0, 0), "{r:?}");
    }
}

#[test]
fn rays_see_the_near_quad_overdrawn_when_it_is_drawn_first() {
    let r = raster(&Fixture::one_list(&[1, 0]).model(), &Traversal::h0(), 64, 32);
    assert!(r.error_pixels > 0 && r.bad_views > 0, "{r:?}");
    // (drawn first although nearer, drawn later)
    assert_eq!(r.pairs, vec![(1, 0)]);
}

/// A .bin lists a face's vertices clockwise seen from its front, the core's result
/// counter-clockwise. The ray check must see the same faces either way.
#[test]
fn rays_do_not_depend_on_the_vertex_order_of_a_polygon() {
    let wrong = Fixture::one_list(&[1, 0]);
    let mut clockwise = Fixture::one_list(&[1, 0]);
    clockwise.loop_vertex = vec![3, 2, 1, 0, 7, 6, 5, 4];
    let (a, b) = (raster(&wrong.model(), &Traversal::h0(), 64, 32), raster(&clockwise.model(), &Traversal::h0(), 64, 32));
    assert!(a.error_pixels > 0);
    assert_eq!((b.error_pixels, b.bad_views, &b.pairs), (a.error_pixels, a.bad_views, &a.pairs));
    let mut right = Fixture::one_list(&[0, 1]);
    right.loop_vertex = vec![3, 2, 1, 0, 7, 6, 5, 4];
    assert_eq!(raster(&right.model(), &Traversal::h0(), 64, 32).error_pixels, 0);
}

#[test]
fn rays_catch_swapped_children_and_follow_the_traversal_model() {
    assert!(raster(&Fixture::split(1, 0, -0.5).model(), &Traversal::h0(), 64, 32).error_pixels > 0);
    let front_first = Traversal { eye_front_first_behind: false, ..Traversal::h0() };
    assert_eq!(raster(&Fixture::split(1, 0, -0.5).model(), &front_first, 64, 32).error_pixels, 0);
    let reverse = Traversal { list_reverse: true, ..Traversal::h0() };
    assert_eq!(raster(&Fixture::one_list(&[1, 0]).model(), &reverse, 64, 32).error_pixels, 0);
}

#[test]
fn rays_ignore_an_opaque_near_polygon_under_the_z_buffer_model() {
    let mut f = Fixture::one_list(&[1, 0]);
    f.poly_translucent = vec![true, false];
    let t = Traversal { zbuffer_opaque: true, ..Traversal::h0() };
    assert_eq!(raster(&f.model(), &t, 64, 32).error_pixels, 0);
}

const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
/// (x, y, z) -> (x, -z, y): a quarter turn about x.
const TURN_X: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];

fn matrix(b: [f32; 9], t: [f32; 3]) -> [f32; 12] {
    [b[0], b[1], b[2], t[0], b[3], b[4], b[5], t[1], b[6], b[7], b[8], t[2]]
}

/// Polygon 0 (z = 0, facing +z) is the root's. Polygon 1 is a child subobject's: the same quad
/// at local z = 0, placed by `child`. The root calls the child with polygon 0 in the before-list
/// (`parent_first`) or in the after-list.
fn with_child(child: [f32; 12], parent_first: bool) -> Fixture {
    let mut f = Fixture::base();
    for v in &mut f.vertices[4..] {
        v[2] = 0.0;
    }
    f.poly_plane[1] = [0.0, 0.0, 1.0, 0.0];
    f.node(4, 0, -1, [0.0; 4], &[], 0);
    f.node(2, 2, -1, [0.0; 4], &[0], parent_first as u32);
    f.node(4, 1, -1, [0.0; 4], &[], 0);
    f.node(0, -1, -1, [0.0; 4], &[1], 1);
    f.subobj_node = vec![0, 2];
    f.subobj_parent = vec![-1, 0];
    f.subobj_matrix = vec![IDENTITY, child];
    f
}

#[test]
fn a_child_in_front_of_a_parent_face_must_be_called_after_it() {
    let above = matrix([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    let v = certify(&with_child(above, true).model(), &Traversal::h0());
    assert!(v.ok(), "{v:?}");
    let v = certify(&with_child(above, false).model(), &Traversal::h0());
    assert_eq!((v.hard.clone(), v.cross_total), (vec![(1, 0)], 1), "{v:?}");
}

#[test]
fn a_child_behind_a_parent_face_must_be_called_before_it() {
    let below = matrix([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
    let v = certify(&with_child(below, true).model(), &Traversal::h0());
    assert_eq!((v.hard.clone(), v.cross_total), (vec![(0, 1)], 1), "{v:?}");
    assert!(certify(&with_child(below, false).model(), &Traversal::h0()).ok());
    // the rays see the same
    assert!(raster(&with_child(below, true).model(), &Traversal::h0(), 32, 24).error_pixels > 0);
    assert_eq!(raster(&with_child(below, false).model(), &Traversal::h0(), 32, 24).error_pixels, 0);
}

#[test]
fn the_child_is_placed_with_its_rotation_too() {
    // turned, the child stands in y = 3 across the parent face's plane and faces it
    let stands = matrix(TURN_X, [0.0, 3.0, 0.0]);
    assert_eq!(certify(&with_child(stands, true).model(), &Traversal::h0()).hard, vec![(0, 1)]);
    assert!(certify(&with_child(stands, false).model(), &Traversal::h0()).ok());
    // not turned, it lies in the parent face's plane and no order is wrong
    let flat = matrix([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 3.0, 0.0]);
    assert!(certify(&with_child(flat, true).model(), &Traversal::h0()).ok());
}

#[test]
fn without_subobject_matrices_calls_are_not_followed() {
    let below = matrix([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
    let mut f = with_child(below, true);
    (f.subobj_parent, f.subobj_matrix) = (vec![], vec![]);
    assert!(certify(&f.model(), &Traversal::h0()).ok());
}

/// Two child subobjects, one polygon each (the base quads at z = 0 and z = 1), under a fork
/// or under a split node with the plane z = 0.5 whose children call them.
fn two_children(fork: bool) -> Fixture {
    let mut f = Fixture::base();
    f.node(4, 0, -1, [0.0; 4], &[], 0);
    if fork {
        f.node(1, 2, 4, [0.0; 4], &[], 0);
    } else {
        f.node(1, 6, 7, [0.0, 0.0, 1.0, -0.5], &[], 0);
    }
    f.node(4, 1, -1, [0.0; 4], &[], 0);
    f.node(0, -1, -1, [0.0; 4], &[0], 1);
    f.node(4, 2, -1, [0.0; 4], &[], 0);
    f.node(0, -1, -1, [0.0; 4], &[1], 1);
    if !fork {
        f.node(2, 2, -1, [0.0; 4], &[], 0);
        f.node(2, 4, -1, [0.0; 4], &[], 0);
    }
    f.subobj_node = vec![0, 2, 4];
    f.subobj_parent = vec![-1, 0, 0];
    f.subobj_matrix = vec![IDENTITY; 3];
    f
}

#[test]
fn a_fork_gives_its_children_no_order_and_a_split_plane_between_them_does() {
    let v = certify(&two_children(true).model(), &Traversal::h0());
    assert_eq!((v.hard.clone(), v.cross_total, v.structure.len()), (vec![(1, 0)], 1, 0), "{v:?}");
    let v = certify(&two_children(false).model(), &Traversal::h0());
    assert!(v.ok(), "{v:?}");
    assert_eq!(raster(&two_children(false).model(), &Traversal::h0(), 32, 24).error_pixels, 0);
}

// ---- pairs that may be drawn in the wrong order (what a relaxed build reports) ----

/// subobj + split with the plane z = 0.5: polygon 0 under `node_behind`, 1 under `node_front`.
fn across(first: [[f32; 3]; 4], first_plane: [f32; 4], second: [[f32; 3]; 4], second_plane: [f32; 4]) -> Fixture {
    let mut f = Fixture::split(0, 1, -0.5);
    f.vertices = first.iter().chain(&second).copied().collect();
    f.poly_plane = vec![first_plane, second_plane];
    f
}

/// Stands in the plane x = 0 facing +x, from z = lo to z = hi, at y = -1..1.
fn wall(lo: f32, hi: f32) -> [[f32; 3]; 4] {
    [[0.0, -1.0, lo], [0.0, 1.0, lo], [0.0, 1.0, hi], [0.0, -1.0, hi]]
}

const WALL: [f32; 4] = [1.0, 0.0, 0.0, 0.0];

#[test]
fn a_face_across_the_split_plane_is_a_wrong_pair_only_with_a_face_it_can_hide() {
    // the wall belongs to the far side but reaches up to z = 2, past the lid at z = 1: from
    // above, the wall is drawn first and hides the part of the lid behind it (x < 0)
    let v = certify(&across(wall(-3.0, 2.0), WALL, quad(1.0), [0.0, 0.0, 1.0, -1.0]).model(), &Traversal::h0());
    assert_eq!((v.hard.clone(), v.wrong.clone(), v.wrong_total), (vec![(0, NO_POLY)], vec![(0, 1)], 1), "{v:?}");
    assert_eq!(v.wrong_polys, vec![0, 1]);
    // a lid wholly on the wall's front side cannot be hidden by it; the wall still pokes out
    let beside = quad(1.0).map(|p| [p[0] + 1.5, p[1], p[2]]);
    let v = certify(&across(wall(-3.0, 2.0), WALL, beside, [0.0, 0.0, 1.0, -1.0]).model(), &Traversal::h0());
    assert_eq!((v.hard_total, v.wrong_total, v.wrong_polys.len()), (1, 0, 0), "{v:?}");
}

#[test]
fn an_eye_that_would_see_the_wrong_order_must_be_on_the_side_that_draws_it() {
    // the wall reaches to z = 0.8, the lid lies at z = 1 above it: an eye above z = 0.5 draws the
    // wall first, but it sees the lid's front only from above z = 1, where no ray meets the wall
    // before the lid. The wall's front could be hidden by the lid, and that order is right.
    let v = certify(&across(wall(-3.0, 0.8), WALL, quad(1.0), [0.0, 0.0, 1.0, -1.0]).model(), &Traversal::h0());
    assert_eq!((v.hard_total, v.wrong_total), (1, 0), "{v:?}");
    // the lid turned over: seen from below, from between z = 0.5 and z = 1, the wall hides it
    let v = certify(&across(wall(-3.0, 0.8), WALL, quad(1.0), [0.0, 0.0, -1.0, 1.0]).model(), &Traversal::h0());
    assert_eq!((v.hard_total, v.wrong_total), (1, 1), "{v:?}");
}

#[test]
fn wrong_pairs_in_lists_and_forks_are_counted_once_and_a_clean_tree_has_none() {
    let v = certify(&Fixture::one_list(&[1, 0]).model(), &Traversal::h0());
    assert_eq!((v.wrong.clone(), v.wrong_total, v.wrong_polys.clone()), (vec![(1, 0)], 1, vec![0, 1]));
    let v = certify(&two_children(true).model(), &Traversal::h0());
    assert_eq!(v.wrong_total, 1, "{v:?}");
    for f in [Fixture::one_list(&[0, 1]), Fixture::split(0, 1, -0.5), two_children(false)] {
        assert_eq!(certify(&f.model(), &Traversal::h0()).wrong_total, 0);
    }
    // depth-tested opaque faces cannot be drawn wrong
    let mut f = across(wall(-3.0, 2.0), WALL, quad(1.0), [0.0, 0.0, 1.0, -1.0]);
    f.poly_translucent = vec![false, true];
    assert_eq!(certify(&f.model(), &Traversal { zbuffer_opaque: true, ..Traversal::h0() }).wrong_total, 0);
}

/// Three quads facing +z at z = 0, 1 and 2, in one list. The third is wide enough to be in
/// front of the others from almost everywhere.
fn three_quads(list: &[u32]) -> Fixture {
    let mut f = Fixture::one_list(list);
    f.vertices.extend(quad(2.0).map(|p| [8.0 * p[0], 8.0 * p[1], p[2]]));
    f.loop_vertex.extend(8..12);
    f.poly_loop_start.push(12);
    f.poly_plane.push([0.0, 0.0, 1.0, -2.0]);
    f.poly_translucent.push(true);
    f
}

#[test]
fn the_ray_check_tells_a_wrong_face_on_top_from_a_wrong_one_below_it() {
    let h0 = Traversal::h0();
    // farthest, middle, nearest: right
    let r = raster(&three_quads(&[0, 1, 2]).model(), &h0, 64, 32);
    assert_eq!((r.error_pixels, r.top_errors), (0, 0));
    // the two farther ones swapped: wrong only through the nearest face
    let r = raster(&three_quads(&[1, 0, 2]).model(), &h0, 64, 32);
    assert!(r.top_errors < r.error_pixels / 4, "{} of {}", r.top_errors, r.error_pixels);
    // the nearest one drawn first
    let r = raster(&three_quads(&[2, 0, 1]).model(), &h0, 64, 32);
    assert!(r.top_errors > r.error_pixels / 2 && r.error_pixels > 0, "{} of {}", r.top_errors, r.error_pixels);
}

#[test]
fn the_ray_check_can_look_from_inside_the_model() {
    let h0 = Traversal::h0();
    let r = raster_inside(&three_quads(&[0, 1, 2]).model(), &h0, 64, 32);
    assert_eq!((r.views, r.error_pixels), (64, 0));
    // the topmost quad drawn first: every eye inside is below it and sees its back, which is
    // culled, so only the view from outside is wrong
    let wrong = three_quads(&[2, 0, 1]);
    assert_eq!(raster_inside(&wrong.model(), &h0, 64, 32).error_pixels, 0);
    assert!(raster(&wrong.model(), &h0, 64, 32).error_pixels > 0);
    // the lower two swapped: wrong from between the upper two
    assert!(raster_inside(&three_quads(&[1, 0, 2]).model(), &h0, 64, 32).error_pixels > 0);
}

#[test]
fn the_grazing_limit_lets_a_face_reach_across_a_plane_with_a_small_piece() {
    // split plane z = 0.5; B, in front, is tilted and reaches 0.01 behind it: a strip 0.0166 x 2,
    // as large as a square with 9.1 % of the model's size of 2.
    let mut f = Fixture::split(0, 1, -0.5);
    for (v, (x, z)) in f.vertices[4..8].iter_mut().zip([(-1.0, 0.49), (1.0, 2.0), (1.0, 2.0), (-1.0, 0.49)]) {
        (v[0], v[2]) = (x, z);
    }
    let l = (0.755f32 * 0.755 + 1.0).sqrt();
    f.poly_plane[1] = [-0.755 / l, 0.0, 1.0 / l, -1.245 / l];
    for (graze, hard) in [(0.0, 1), (0.09, 1), (0.092, 0)] {
        let v = certify(&f.model(), &Traversal { graze, ..Traversal::h0() });
        // what the limit excuses is no epsilon band: that is for warp
        assert_eq!((v.hard.len(), v.band, v.structure.len()), (hard, 0, 0), "graze {graze}: {v:?}");
    }
}

/// The mean share of wrong pixels in the views that see something.
fn looked(list: &[u32], masks: &[Option<Mask>]) -> (f64, f64) {
    let f = Fixture::one_list(list);
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]].repeat(2);
    let views = look(&f.model(), &Traversal::h0(), &Look { uv: &uv, material: &[0, 1], masks }, 64, 2);
    let seen: Vec<_> = views.iter().map(|v| &v.0).filter(|v| v.covered > 0.0).collect();
    let mean = |f: fn(&order_check::look::View) -> f64| seen.iter().map(|v| f(v)).sum::<f64>() / seen.len() as f64;
    (mean(|v| v.wrong), mean(|v| v.material))
}

#[test]
fn look_counts_the_pixels_that_show_the_farther_face() {
    assert_eq!(looked(&[0, 1], &[]), (0.0, 0.0));
    let (wrong, material) = looked(&[1, 0], &[]);
    assert!(wrong > 1.0, "{wrong}");
    assert_eq!(wrong, material, "the two have different materials");
}

#[test]
fn look_sees_through_the_holes_of_a_texture() {
    // the near face is empty: the far one is right wherever it is drawn
    let empty = || Some(Mask { w: 1, h: 1, alpha: vec![0] });
    assert_eq!(looked(&[1, 0], &[None, empty()]).0, 0.0);
    // the left half of the near face is empty
    let (all, half) = (looked(&[1, 0], &[]).0, looked(&[1, 0], &[None, Some(Mask { w: 2, h: 1, alpha: vec![0, 255] })]).0);
    assert!(half > 0.2 * all && half < 0.8 * all, "{half} of {all}");
}
