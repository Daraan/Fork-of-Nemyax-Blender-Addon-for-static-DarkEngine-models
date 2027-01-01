//! The visible order (core.md 5.6): a tree that needs few cuts or none, with the order that shows the
//! fewest errors.
//!
//! The model is looked at from many directions. For each pixel the faces under it say which one
//! should cover which. Two things are then chosen so that few of these pixels come out wrong: the
//! order inside each list, and a few split planes. A face goes to the side of a plane on which its
//! centre is. The result is not right from every side, so this is a mode of its own: the exact
//! strategies stay as they are.
//!
//! Faces that run through each other cannot be right uncut. While polygon bytes are left, the ones
//! that cost most are cut (`Visible::cut`).
//!
//! Where an order exists that is right from every side it is kept: only faces on a conflict cycle
//! (conflict.rs) are ordered by what is seen.
//!
//! The same input gives the same result on any PC: no time limit, no `sin` or `cos` (they differ
//! between systems), integer weights, and threads only share out work whose order is fixed.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::census::fixed_directions;
use crate::conflict::Graph;
use crate::geom::{Geo, PolyId, V3, dist, dot, len, sub};
use crate::strategy::{Env, Strategy, Tree};
use crate::{FLAG_NO_COVER, FLAG_TRANSLUCENT, FLAG_UNTEXTURED, Mesh, control};

/// The share of a face that is solid at a point, for measurements with the real texture. The
/// export does not have it: there a face with holes counts as `Settings::hole` everywhere.
pub trait Cover: Sync {
    fn at(&self, poly: u32, p: &V3) -> f64;
}

/// The settings of the search, from `Options::params` (`visible_*`).
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Directions the model is learned from, and pixels along each side of a picture.
    pub views: usize,
    pub size: usize,
    /// How much of a face with holes, or of a see-through one, counts as solid.
    pub hole: f64,
    /// A plane must save at least this share of the model's pixels, in millionths of a view.
    pub gain: f64,
    pub planes: usize,
    /// Planes per node that are rated with a new order on both sides, the best ones by a quick rating.
    pub tries: usize,
    /// Rounds in which single faces may move to another place in the tree.
    pub rounds: usize,
    /// Rounds in which the faces that cost most are cut. 0: no cuts.
    pub cuts: usize,
    /// Also build with more cuts (a fifth of `gain`, three times the rounds) and keep the better one.
    pub both: bool,
    pub threads: usize,
}

pub struct Visible<'a> {
    pub mesh: &'a Mesh<'a>,
    /// The plane of each input polygon.
    pub planes: &'a [[f32; 4]],
    pub cover: Option<&'a dyn Cover>,
    pub set: Settings,
    /// Bytes the node chunk may have.
    pub node_limit: usize,
    /// Polygon bytes that cuts may add in the whole model.
    pub room: usize,
    /// Per subobject: the planes used and the estimated errors, for the report.
    pub seen: std::sync::Mutex<Vec<Seen>>,
}

/// What a subobject looks like from directions that were not learned from.
#[derive(Clone, Copy, Debug, Default)]
pub struct Seen {
    pub subobject: u32,
    pub planes: usize,
    /// Expected wrong pixels in % of the subobject's picture: the mean of all views, the worst view.
    pub wrong: f64,
    pub worst: f64,
    /// Kept: the build with more cuts. And what the other one had wrong, if there were two.
    pub more_cuts: bool,
    pub other: Option<f64>,
}

/// Cosine and sine of the golden angle: a turn that spreads directions evenly.
const TURN: (f64, f64) = (-0.7373688780783197, 0.6754902942615238);
/// A weight of 1 is a millionth of the model's pixels in one view.
const UNIT: f64 = 1e6;
/// Two faces closer than this share of the model's size are not compared: at a shared edge or where
/// two faces cross, their order does not show.
const NEAR: f64 = 0.001;
/// No cut leaves a piece smaller than this share of its face.
const SLIVER: f64 = 0.05;
/// A gap over this share of the model's size counts double: a face from the far side of a crown.
const FAR: f64 = 0.075;

/// Views that rate a finished build. They cost little, and with 24 the estimate was clearly too low (wagon_m 0.36 %,
/// with 96 0.56 %, measured 0.70 %).
pub const RATED: usize = 96;

/// More faces than this are not searched: they take over five times the bytes a file has, and the search needs memory
/// for every pair of faces.
const MOST: usize = 14_000;
/// Bytes that the threads may take together for tables of all pairs of faces.
const TABLES: usize = 1 << 30;

/// As many of `threads` as have room for a table of `n` x `n` numbers each. The result does not depend on it.
fn with_room(threads: usize, n: usize) -> usize {
    threads.min(TABLES / (4 * n * n).max(1)).max(1)
}

#[derive(Clone, Copy)]
struct Eye {
    at: V3,
    look: V3,
    /// Half the picture's width at distance 1.
    zoom: f64,
}

fn unit(a: &V3) -> V3 {
    let l = len(a);
    a.map(|x| x / l)
}

fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The eye points: more than half from around the model at several heights and distances, the rest
/// from all over a sphere, from close by and from inside its box. `z_up` false (a child, whose own
/// axes say nothing about up): all of them from the sphere or close by. `first`: turns the whole
/// set, so that another value gives other directions.
fn eyes(lo: &V3, hi: &V3, n: usize, z_up: bool, first: usize) -> Vec<Eye> {
    let c = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let side = sub(hi, lo);
    let size = len(&side).max(1e-9);
    let (mut out, mut t) = (Vec::with_capacity(n), (1.0, 0.0));
    let step = |t: (f64, f64)| {
        let (x, y) = (t.0 * TURN.0 - t.1 * TURN.1, t.0 * TURN.1 + t.1 * TURN.0);
        let l = (x * x + y * y).sqrt();
        (x / l, y / l)
    };
    for _ in 0..first {
        t = step(t);
    }
    for i in 0..n {
        t = step(t);
        let k = i + first;
        // five of eight around, one from the sphere, one close by, one inside
        let kind = if z_up { [0, 0, 1, 0, 2, 0, 3, 0][k % 8] } else { [1, 1, 2, 1][k % 4] };
        let turn = k / 8;
        out.push(match kind {
            0 => {
                let j = (k % 8) / 2 + turn;
                let far = [1.6, 0.62, 1.0][j % 3] * size;
                let z = lo[2] + side[2] * [0.5, 0.25, 0.08, 0.7, 0.35][(j + turn) % 5];
                Eye { at: [c[0] + far * t.0, c[1] + far * t.1, z], look: c, zoom: [0.36, 0.75, 0.55][j % 3] }
            }
            1 => {
                let m = n.div_ceil(8).max(2) * if z_up { 1 } else { 6 };
                let j = if z_up { turn } else { k };
                let z = 1.0 - (2 * (j % m) + 1) as f64 / m as f64;
                let ring = (1.0 - z * z).sqrt();
                Eye { at: [c[0] + 1.2 * size * ring * t.0, c[1] + 1.2 * size * ring * t.1, c[2] + 1.2 * size * z], look: c, zoom: 0.5 }
            }
            2 => {
                // just outside the box
                let z = [0.0, 0.3, -0.3, 0.6][turn % 4];
                let at = [c[0] + 0.62 * side[0].max(0.3 * size) * t.0, c[1] + 0.62 * side[1].max(0.3 * size) * t.1, c[2] + z * side[2]];
                Eye { at, look: c, zoom: 0.8 }
            }
            _ => {
                // inside, low, looking up a little: under a crown, in a room
                let r = [0.15, 0.3, 0.42][turn % 3];
                let at = [c[0] + r * side[0] * t.0, c[1] + r * side[1] * t.1, lo[2] + side[2] * [0.12, 0.3, 0.2, 0.5][turn % 4]];
                Eye { at, look: [c[0] - 0.2 * side[0] * t.0, c[1] - 0.2 * side[1] * t.1, c[2] + 0.1 * side[2]], zoom: 1.0 }
            }
        });
    }
    out
}

/// A face as the pictures show it.
struct Face {
    /// Place in the set that is ordered; `NONE`: a solid face that the game settles by depth
    /// (mode partial). It hides what is behind it and is never in the wrong order.
    item: u32,
    pts: Vec<V3>,
    plane: [f64; 4],
    /// Input polygon, and how much of it is solid.
    poly: u32,
    solid: f64,
    holes: bool,
}
const NONE: u32 = u32::MAX;

struct Frag {
    pix: u32,
    depth: f32,
    face: u32,
    solid: f32,
}

/// The faces under each pixel from one eye point, front to back.
fn picture(faces: &[Face], eye: &Eye, size: usize, near: f64, cover: Option<&dyn Cover>) -> Vec<Frag> {
    let f = unit(&sub(&eye.look, &eye.at));
    let r = unit(&cross(&f, &if f[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] }));
    let u = cross(&r, &f);
    let half = size as f64 / 2.0;
    let mut out: Vec<Frag> = Vec::new();
    for (id, face) in faces.iter().enumerate() {
        let n = [face.plane[0], face.plane[1], face.plane[2]];
        let away = dist(&face.plane, &eye.at);
        if away <= 0.0 {
            continue;
        }
        // the corners seen from the eye, clipped where they come too close to it
        let seen: Vec<V3> = face.pts.iter().map(|p| sub(p, &eye.at)).map(|p| [dot(&p, &r), dot(&p, &u), dot(&p, &f)]).collect();
        let mut poly: Vec<(f64, f64)> = Vec::with_capacity(seen.len() + 1);
        for i in 0..seen.len() {
            let (a, b) = (seen[i], seen[(i + 1) % seen.len()]);
            let mut put = |p: &V3| poly.push(((p[0] / p[2] / eye.zoom + 1.0) * half, (1.0 - p[1] / p[2] / eye.zoom) * half));
            if a[2] >= near {
                put(&a);
            }
            if (a[2] >= near) != (b[2] >= near) {
                let t = (near - a[2]) / (b[2] - a[2]);
                put(&[a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), near]);
            }
        }
        if poly.len() < 3 {
            continue;
        }
        let (y0, y1) = poly.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), p| (l.min(p.1), h.max(p.1)));
        let rows = (y0 - 0.5).ceil().max(0.0) as usize..((y1 - 0.5).ceil().max(0.0) as usize).min(size);
        for y in rows {
            let cy = y as f64 + 0.5;
            let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                if (a.1 <= cy) != (b.1 <= cy) {
                    let x = a.0 + (cy - a.1) / (b.1 - a.1) * (b.0 - a.0);
                    (x0, x1) = (x0.min(x), x1.max(x));
                }
            }
            for x in (x0 - 0.5).ceil().max(0.0) as usize..((x1 - 0.5).ceil().max(0.0) as usize).min(size) {
                let (sx, sy) = (eye.zoom * ((x as f64 + 0.5) / half - 1.0), eye.zoom * (1.0 - cy / half));
                let ray = [0, 1, 2].map(|k| f[k] + sx * r[k] + sy * u[k]);
                let depth = away / -dot(&n, &ray);
                if !(depth > 0.0 && depth.is_finite()) {
                    continue; // a warped face seen edge-on
                }
                let solid = match cover {
                    Some(c) if face.holes => c.at(face.poly, &[0, 1, 2].map(|k| eye.at[k] + depth * ray[k])),
                    _ => face.solid,
                };
                if solid > 0.0 {
                    out.push(Frag { pix: (y * size + x) as u32, depth: depth as f32, face: id as u32, solid: solid as f32 });
                }
            }
        }
    }
    out.sort_unstable_by(|a, b| a.pix.cmp(&b.pix).then(a.depth.total_cmp(&b.depth)).then(a.face.cmp(&b.face)));
    out
}

/// The pixels of a picture, each as its faces from front to back.
fn pixels(frags: &[Frag]) -> impl Iterator<Item = &[Frag]> {
    frags.chunk_by(|a, b| a.pix == b.pix)
}

/// Whether two faces lie in one plane and face the same way, as a sign on a wall does.
fn same_plane(a: &Face, b: &Face, tol: f64) -> bool {
    dot(&[a.plane[0], a.plane[1], a.plane[2]], &[b.plane[0], b.plane[1], b.plane[2]]) > 0.999 && b.pts.iter().all(|p| dist(&a.plane, p).abs() <= tol)
}

/// In view `view`, `front` has to be drawn after `back`: `weight` millionths of the model's pixels
/// are wrong otherwise.
#[derive(Clone, Copy)]
struct Pair {
    view: u32,
    front: u32,
    back: u32,
    weight: i32,
}

/// The same rule from all views: `front` has to be drawn after `back`.
struct Rule {
    front: u32,
    back: u32,
    /// The weight of all views together, and where the single ones are in `Search::shown`.
    weight: i64,
    from: u32,
    to: u32,
}

/// The pairs of all views by faces: the rules, and per rule its views with their weights.
fn rules(items: usize, seen: Vec<Vec<Pair>>) -> (Vec<Rule>, Vec<(u32, i32)>) {
    let mut of: Vec<Vec<Pair>> = vec![Vec::new(); items];
    seen.iter().flatten().for_each(|p| of[p.front as usize].push(*p));
    let (mut out, mut shown) = (Vec::new(), Vec::with_capacity(seen.iter().map(Vec::len).sum()));
    for mut list in of {
        list.sort_by_key(|p| p.back);
        for same in list.chunk_by(|a, b| a.back == b.back) {
            let from = shown.len() as u32;
            shown.extend(same.iter().map(|p| (p.view, p.weight)));
            out.push(Rule { front: same[0].front, back: same[0].back, weight: same.iter().map(|p| p.weight as i64).sum(), from, to: shown.len() as u32 });
        }
    }
    (out, shown)
}

/// What one view asks for.
fn pairs(faces: &[Face], items: usize, view: u32, frags: &[Frag], size: f64) -> Vec<Pair> {
    let mut sum = vec![0.0f32; items * items];
    let mut touched: Vec<u32> = Vec::new();
    let mut covered = 0usize;
    for px in pixels(frags) {
        covered += 1;
        // the chance that this pixel is still open: every face in front has a hole here
        let mut open = 1.0f32;
        for (i, a) in px.iter().enumerate() {
            let fa = &faces[a.face as usize];
            if fa.item == NONE {
                break;
            }
            for b in &px[i + 1..] {
                let fb = &faces[b.face as usize];
                if fb.item == NONE {
                    break;
                }
                if fa.item == fb.item {
                    continue;
                }
                let gap = (b.depth - a.depth) as f64;
                let (front, back, kind) = if gap > NEAR * size {
                    (fa.item, fb.item, if fa.holes != fb.holes { 3.0 } else if gap >= FAR * size { 2.0 } else { 1.0 })
                } else if same_plane(fa, fb, NEAR * size) {
                    // one on the other: the later one in the input is on top
                    (fa.item.max(fb.item), fa.item.min(fb.item), 3.0)
                } else {
                    continue;
                };
                let at = front as usize * items + back as usize;
                if sum[at] == 0.0 {
                    touched.push(at as u32);
                }
                sum[at] += open * a.solid * b.solid * kind;
            }
            open *= 1.0 - a.solid;
            if open < 0.02 {
                break;
            }
        }
    }
    touched.sort_unstable();
    let scale = UNIT / covered.max(1) as f64;
    touched.iter().map(|&at| Pair { view, front: at / items as u32, back: at % items as u32, weight: (sum[at as usize] as f64 * scale).round() as i32 }).filter(|p| p.weight > 0).collect()
}

/// `f(0) .. f(n - 1)` on several threads, in this order.
fn spread<R: Send>(n: usize, threads: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    control::check();
    if threads < 2 || n < 2 {
        return (0..n).map(|i| {
            control::check();
            f(i)
        }).collect();
    }
    let (next, control) = (AtomicUsize::new(0), control::current());
    let worker = || {
        if let Some(c) = control.clone() {
            control::enter(c);
        }
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                return done;
            }
            control::check();
            done.push((i, f(i)));
        }
    };
    let mut all: Vec<(usize, R)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads.min(n)).map(|_| s.spawn(&worker)).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// Everything that does not change while the tree is built.
struct Search {
    set: Settings,
    eyes: Vec<Eye>,
    rules: Vec<Rule>,
    shown: Vec<(u32, i32)>,
    /// Per item: its centre, and for a child all its points (a child must not lie across a plane).
    centre: Vec<V3>,
    hull: Vec<Option<Vec<V3>>>,
    /// Per item: its own plane, and that plane's id in the kernel. None for a child.
    plane: Vec<Option<([f64; 4], u32)>>,
    /// The exact rule: `before[i]` has j if i must be drawn before j.
    before: Vec<Vec<u32>>,
    hand: Vec<[f64; 4]>,
    /// How far a child may reach over a plane: two that touch are apart.
    eps: f64,
}

/// A plane to split at: its numbers, its id in the kernel if it is a face's, its place in `Env::hand`.
#[derive(Clone, Copy)]
struct Plane {
    at: [f64; 4],
    id: Option<u32>,
    hand: Option<u32>,
}

struct Leaf {
    items: Vec<u32>,
    /// The rules between its items, as places in `Search::rules`.
    rules: Vec<u32>,
    wrong: i64,
    /// The best split: how much less is wrong, the plane, both sides.
    split: Option<(i64, Plane, Box<[Leaf; 2]>)>,
}

/// A node while the tree is still changing.
enum Node {
    Leaf(Leaf),
    Split(Plane, usize, usize),
}

impl Search {
    /// The weight of a rule in the views whose eye is on side `at` of a plane. `eye`: the side per view.
    fn from_side(&self, r: &Rule, eye: &[bool], at: bool) -> i64 {
        self.shown[r.from as usize..r.to as usize].iter().map(|&(v, w)| w as i64 * (eye[v as usize] == at) as i64).sum()
    }

    /// The order of `items` with the least wrong weight found: single faces move while it helps.
    fn arrange(&self, items: &[u32], rules: &[u32]) -> (Vec<u32>, i64) {
        let n = items.len();
        let mut at = vec![NONE; self.centre.len()];
        items.iter().enumerate().for_each(|(k, &i)| at[i as usize] = k as u32);
        // after[f][g]: what it costs to draw f after g, less what it costs to draw f before g
        let mut after = vec![0i32; n * n];
        let mut add = |first: u32, second: u32, w: i32| {
            // `second` before `first` is wrong by w
            let (a, b) = (at[first as usize] as usize, at[second as usize] as usize);
            // parts with many layers can add up to more than fits
            after[a * n + b] = after[a * n + b].saturating_add(w);
            after[b * n + a] = after[b * n + a].saturating_sub(w);
        };
        for &r in rules {
            let r = &self.rules[r as usize];
            add(r.back, r.front, r.weight.min(i32::MAX as i64) as i32);
        }
        // the exact rule decides where nothing was seen
        for &i in items {
            for &j in self.before[i as usize].iter().filter(|&&j| at[j as usize] != NONE) {
                add(i, j, 1);
            }
        }
        // the list, and where each face is in it
        let (mut list, mut place): (Vec<u32>, Vec<u32>) = ((0..n as u32).collect(), (0..n as u32).collect());
        // a face stays at its best place until one that it has a weight with moves
        let (mut look, mut row) = (vec![true; n], vec![0i32; n]);
        for _ in 0..40 {
            let mut moved = false;
            for f in 0..n {
                if !std::mem::take(&mut look[f]) {
                    continue;
                }
                // a copy: the table is larger than the cache, and the walk below reads the row in the order of the list
                row.copy_from_slice(&after[f * n..][..n]);
                let from = place[f] as usize;
                // the cost of f behind the first `to` of the list. f itself counts 0, so it is never the best place.
                // No branches: this loop takes most of the time, and which way they go is hard to foresee
                let (mut cost, mut best, mut to) = (0i64, 0i64, 0usize);
                let mut walk = |part: std::ops::Range<usize>| {
                    let first = part.start + 1;
                    for (i, &g) in list[part].iter().enumerate() {
                        cost += row[g as usize] as i64;
                        let less = cost < best;
                        best = if less { cost } else { best };
                        to = if less { first + i } else { to };
                    }
                    cost
                };
                let here = walk(0..from);
                walk(from..n);
                if best < here {
                    // the others between the two places make room
                    let to = if to > from { to - 1 } else { to };
                    let between = if to > from {
                        list[from..=to].rotate_left(1);
                        from..to + 1
                    } else {
                        list[to..=from].rotate_right(1);
                        to..from + 1
                    };
                    between.for_each(|k| place[list[k] as usize] = k as u32);
                    look.iter_mut().zip(&row).for_each(|(l, w)| *l |= *w != 0);
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        let order: Vec<u32> = list.iter().map(|&k| items[k as usize]).collect();
        let wrong = self.wrong(&order, rules);
        (order, wrong)
    }

    /// The weight that one list draws in the wrong order.
    fn wrong(&self, order: &[u32], rules: &[u32]) -> i64 {
        let mut rank = vec![0u32; self.centre.len()];
        order.iter().enumerate().for_each(|(k, &i)| rank[i as usize] = k as u32);
        rules.iter().map(|&r| &self.rules[r as usize]).filter(|r| rank[r.front as usize] < rank[r.back as usize]).map(|r| r.weight).sum()
    }

    /// Per item: in front of the plane? None if a child lies across it.
    fn sides(&self, items: &[u32], plane: &[f64; 4]) -> Option<Vec<bool>> {
        let mut side = vec![false; self.centre.len()];
        for &i in items {
            let i = i as usize;
            side[i] = dist(plane, &self.centre[i]) > 0.0;
            if let Some(hull) = &self.hull[i]
                && hull.iter().any(|p| if side[i] { dist(plane, p) < -self.eps } else { dist(plane, p) > self.eps })
            {
                return None;
            }
        }
        Some(side)
    }

    /// Planes worth a look at a node: across the model in fixed directions, and the planes of its faces,
    /// first of those that are wrong most.
    fn candidates(&self, leaf: &Leaf) -> Vec<Plane> {
        let mut out: Vec<Plane> = Vec::new();
        let steps = if leaf.items.len() > 200 { 9 } else { 5 };
        for d in fixed_directions() {
            let mut along: Vec<f64> = leaf.items.iter().map(|&i| dot(&d, &self.centre[i as usize])).collect();
            along.sort_unstable_by(f64::total_cmp);
            for k in 0..steps {
                let x = along.len() as f64 * (0.1 + 0.8 * k as f64 / (steps - 1) as f64);
                let i = (x as usize).clamp(1, along.len() - 1);
                // between two centres, so that rounding does not decide a side
                let at = [d[0], d[1], d[2], -0.5 * (along[i - 1] + along[i])].map(|x| (x as f32) as f64 + 0.0);
                out.push(Plane { at, id: None, hand: None });
            }
        }
        let mut rank = vec![0u32; self.centre.len()];
        leaf.items.iter().enumerate().for_each(|(k, &i)| rank[i as usize] = k as u32);
        let mut bad = vec![0i64; self.centre.len()];
        for r in leaf.rules.iter().map(|&r| &self.rules[r as usize]) {
            if rank[r.front as usize] < rank[r.back as usize] {
                bad[r.front as usize] += r.weight;
                bad[r.back as usize] += r.weight;
            }
        }
        let mut faces: Vec<u32> = leaf.items.iter().copied().filter(|&i| self.plane[i as usize].is_some()).collect();
        faces.sort_by_key(|&i| (std::cmp::Reverse(bad[i as usize]), i));
        let (worst, rest) = faces.split_at(faces.len().min(32));
        for &i in worst.iter().chain(rest.iter().step_by(rest.len().div_ceil(32).max(1))) {
            let (at, id) = self.plane[i as usize].unwrap();
            out.push(Plane { at, id: Some(id), hand: None });
        }
        out
    }

    /// Finds the best split of a leaf.
    fn rate(&self, mut leaf: Leaf) -> Leaf {
        let children = leaf.items.iter().filter(|&&i| self.hull[i as usize].is_some()).count();
        // two children cannot share a list (emit.rs)
        if leaf.items.len() < 2 || (leaf.wrong == 0 && children < 2) {
            return leaf;
        }
        let mut rank = vec![0u32; self.centre.len()];
        leaf.items.iter().enumerate().for_each(|(k, &i)| rank[i as usize] = k as u32);
        // the rules, and what each has wrong now
        let rows: Vec<(&Rule, i64)> = leaf.rules.iter().map(|&r| &self.rules[r as usize]).map(|r| (r, if rank[r.front as usize] < rank[r.back as usize] { r.weight } else { 0 })).collect();
        let shown: usize = rows.iter().map(|(r, _)| (r.to - r.from) as usize).sum();
        // wrong across the plane, plus what the present order has wrong on each side
        let quick = |plane: &Plane| -> Option<i64> {
            let side = self.sides(&leaf.items, &plane.at)?;
            let front = leaf.items.iter().filter(|&&i| side[i as usize]).count();
            if front == 0 || front == leaf.items.len() {
                return None;
            }
            let eye: Vec<bool> = self.eyes.iter().map(|e| dist(&plane.at, &e.at) >= 0.0).collect();
            let mut sum = 0i64;
            for &(r, now) in &rows {
                let (a, b) = (side[r.front as usize], side[r.back as usize]);
                sum += if a == b { now } else { self.from_side(r, &eye, !a) };
            }
            Some(sum)
        };
        // starting threads costs more than a small node does
        let threads = |work: usize| if work > 400_000 { self.set.threads } else { 1 };
        let best = |planes: Vec<Plane>, tries: usize| -> Option<(i64, Plane, Box<[Leaf; 2]>)> {
            let rated = spread(planes.len(), threads(planes.len() * shown), |k| quick(&planes[k]));
            let mut order: Vec<(i64, usize)> = rated.into_iter().enumerate().filter_map(|(k, r)| r.map(|r| (r, k))).collect();
            order.sort_unstable();
            order.truncate(tries.max(1));
            let halves = spread(order.len(), with_room(threads(order.len() * (4 * leaf.items.len() * leaf.items.len() + shown)), leaf.items.len()), |k| self.halve(&leaf, &planes[order[k].1]));
            let (k, (wrong, sides)) = halves.into_iter().enumerate().min_by_key(|(k, h)| (h.0, *k))?;
            Some((leaf.wrong - wrong, planes[order[k].1], sides))
        };
        // a plane set by hand goes first wherever it divides the faces of a node that has errors
        let hand: Vec<Plane> = self.hand.iter().enumerate().map(|(k, &at)| Plane { at, id: None, hand: Some(k as u32) }).collect();
        leaf.split = best(hand, usize::MAX).map(|mut s| {
            s.0 = i64::MAX;
            s
        }).or_else(|| {
            let planes = self.candidates(&leaf);
            if children > 1 {
                let apart = |p: &Plane| self.sides(&leaf.items, &p.at).is_some_and(|s| {
                    let kids = leaf.items.iter().filter(|&&i| self.hull[i as usize].is_some());
                    let front = kids.filter(|&&i| s[i as usize]).count();
                    front > 0 && front < children
                });
                let mut parting = planes.clone();
                parting.extend(self.between(&leaf.items));
                parting.retain(apart);
                if let Some(mut s) = best(parting, self.set.tries) {
                    s.0 = i64::MAX;
                    return Some(s);
                }
                // children through each other: no plane parts them, but the faces still need theirs
            }
            best(planes, self.set.tries).filter(|s| s.0 as f64 >= self.set.gain * self.eyes.len() as f64)
        });
        leaf
    }

    /// Planes halfway between the children of a node, along the fixed directions.
    fn between(&self, items: &[u32]) -> Vec<Plane> {
        let mut out = Vec::new();
        for d in fixed_directions() {
            let mut spans: Vec<(f64, f64)> = items.iter().filter_map(|&i| self.hull[i as usize].as_ref())
                .map(|h| h.iter().map(|p| dot(&d, p)).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, u), x| (l.min(x), u.max(x)))).collect();
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut top = f64::NEG_INFINITY;
            for (lo, hi) in spans {
                if top.is_finite() && lo >= top - self.eps {
                    out.push(Plane { at: [d[0], d[1], d[2], -0.5 * (lo + top)].map(|x| (x as f32) as f64 + 0.0), id: None, hand: None });
                }
                top = top.max(hi);
            }
        }
        out
    }

    /// Both sides of a leaf at a plane, each newly ordered, and all that is then wrong.
    fn halve(&self, leaf: &Leaf, plane: &Plane) -> (i64, Box<[Leaf; 2]>) {
        let side = self.sides(&leaf.items, &plane.at).expect("rated before");
        let eye: Vec<bool> = self.eyes.iter().map(|e| dist(&plane.at, &e.at) >= 0.0).collect();
        let (mut wrong, mut parts) = (0i64, [Vec::new(), Vec::new()]);
        for &k in &leaf.rules {
            let r = &self.rules[k as usize];
            let (a, b) = (side[r.front as usize], side[r.back as usize]);
            if a == b {
                parts[a as usize].push(k);
            } else {
                wrong += self.from_side(r, &eye, !a);
            }
        }
        let halves = [false, true].map(|s| {
            let items: Vec<u32> = leaf.items.iter().copied().filter(|&i| side[i as usize] == s).collect();
            let rules = std::mem::take(&mut parts[s as usize]);
            let (items, wrong) = self.arrange(&items, &rules);
            Leaf { items, rules, wrong, split: None }
        });
        (wrong + halves[0].wrong + halves[1].wrong, Box::new(halves))
    }

    /// Splits leaves, the one that gains most first, until nothing gains enough.
    fn grow(&self, items: Vec<u32>, planes: usize) -> Vec<Node> {
        let all: Vec<u32> = (0..self.rules.len() as u32).collect();
        let (items, wrong) = self.arrange(&items, &all);
        let mut nodes = vec![Node::Leaf(self.rate(Leaf { items, rules: all, wrong, split: None }))];
        for _ in 0..planes {
            let gain = |n: &Node| match n {
                Node::Leaf(l) => l.split.as_ref().map(|s| s.0),
                _ => None,
            };
            let Some((_, k)) = nodes.iter().enumerate().filter_map(|(k, n)| gain(n).map(|g| (g, k))).max_by_key(|&(g, k)| (g, std::cmp::Reverse(k))) else { break };
            let at = nodes.len();
            let Node::Leaf(Leaf { split: Some((_, plane, sides)), .. }) = std::mem::replace(&mut nodes[k], Node::Split(Plane { at: [0.0; 4], id: None, hand: None }, at, at + 1)) else { unreachable!() };
            nodes[k] = Node::Split(plane, at, at + 1);
            for side in *sides {
                nodes.push(Node::Leaf(self.rate(side)));
            }
        }
        nodes
    }

    /// Lets every face look for a better place in the whole tree, in any list at any position, and
    /// moves it there. Lists change their faces, planes stay.
    fn settle(&self, nodes: &mut [Node]) {
        let n = self.centre.len();
        // per leaf the way down: (node, side)
        let mut paths: Vec<(usize, Vec<(usize, bool)>)> = Vec::new();
        let mut stack = vec![(0usize, Vec::new())];
        while let Some((k, path)) = stack.pop() {
            match &nodes[k] {
                Node::Leaf(_) => paths.push((k, path)),
                Node::Split(_, neg, pos) => {
                    for (kid, s) in [(*neg, false), (*pos, true)] {
                        let mut p = path.clone();
                        p.push((k, s));
                        stack.push((kid, p));
                    }
                }
            }
        }
        if paths.len() < 2 {
            return;
        }
        paths.sort();
        let eye: Vec<Vec<bool>> = nodes.iter().map(|node| match node {
            Node::Split(plane, ..) => self.eyes.iter().map(|e| dist(&plane.at, &e.at) >= 0.0).collect(),
            _ => Vec::new(),
        }).collect();
        let count = paths.len();
        let mut lists: Vec<Vec<u32>> = paths.iter().map(|(k, _)| match &nodes[*k] {
            Node::Leaf(l) => l.items.clone(),
            _ => unreachable!(),
        }).collect();
        let (mut leaf_of, mut rank) = (vec![0usize; n], vec![0u32; n]);
        for (l, list) in lists.iter().enumerate() {
            for (r, &i) in list.iter().enumerate() {
                (leaf_of[i as usize], rank[i as usize]) = (l, r as u32);
            }
        }
        // per face its rules: the other face, whether the face itself is in front
        let mut of: Vec<Vec<(u32, bool, &Rule)>> = vec![Vec::new(); n];
        for r in &self.rules {
            of[r.front as usize].push((r.back, true, r));
            of[r.back as usize].push((r.front, false, r));
        }
        // a face stays at its best place until one that it has a rule with moves
        let mut look: Vec<bool> = (0..n).map(|i| self.hull[i].is_none() && !of[i].is_empty()).collect();
        let (mut across, mut start, mut step) = (vec![[0i64; 2]; nodes.len()], vec![0i64; count], vec![0i64; n]);
        for _ in 0..self.set.rounds {
            let mut moved = false;
            for i in 0..n {
                if !std::mem::take(&mut look[i]) {
                    continue;
                }
                control::check();
                // per split node and side: wrong if the face goes to that side, against the faces on the other
                across.fill([0; 2]);
                // per leaf: wrong against its faces if the face comes first there; per face: what coming after it changes
                start.fill(0);
                step.fill(0);
                for &(other, front, r) in &of[i] {
                    let (home, w) = (leaf_of[other as usize], r.weight);
                    for &(node, there) in &paths[home].1 {
                        // the face in front has to be on the eye's side
                        across[node][!there as usize] += self.from_side(r, &eye[node], there == front);
                    }
                    // in one leaf: wrong while in front it comes before the other, or behind it after
                    if front {
                        start[home] += w;
                    }
                    step[other as usize] += if front { -w } else { w };
                }
                let (mut best, mut here) = ((i64::MAX, 0usize, 0u32), i64::MAX);
                for (l, list) in lists.iter().enumerate() {
                    let mut now = start[l] + paths[l].1.iter().map(|&(node, side)| across[node][side as usize]).sum::<i64>();
                    if now < best.0 {
                        best = (now, l, 0);
                    }
                    for (r, &other) in list.iter().enumerate() {
                        if other as usize == i {
                            here = now;
                        }
                        now += step[other as usize];
                        if now < best.0 {
                            best = (now, l, r as u32 + 1);
                        }
                    }
                }
                if best.0 < here {
                    let (l, r) = (best.1, best.2);
                    let old = leaf_of[i];
                    let from = rank[i] as usize;
                    lists[old].remove(from);
                    let to = if l == old && r as usize > from { r as usize - 1 } else { r as usize };
                    lists[l].insert(to, i as u32);
                    leaf_of[i] = l;
                    for l in [old, l] {
                        lists[l].iter().enumerate().for_each(|(r, &i)| rank[i as usize] = r as u32);
                    }
                    of[i].iter().for_each(|x| look[x.0 as usize] = self.hull[x.0 as usize].is_none());
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        for (list, (k, _)) in lists.into_iter().zip(&paths) {
            if let Node::Leaf(l) = &mut nodes[*k] {
                l.items = list;
            }
        }
    }

    /// What the tree still draws wrong: per pair of items its weight, and per item and split node
    /// the weight against faces on the other side.
    fn bad(&self, nodes: &[Node]) -> (BTreeMap<(u32, u32), i64>, BTreeMap<(u32, u32), i64>) {
        let n = self.centre.len();
        let (mut ways, mut rank) = (vec![Vec::new(); n], vec![0u32; n]);
        let mut stack = vec![(0usize, Vec::<(u32, bool)>::new())];
        while let Some((k, way)) = stack.pop() {
            match &nodes[k] {
                Node::Leaf(l) => l.items.iter().enumerate().for_each(|(r, &i)| (ways[i as usize], rank[i as usize]) = (way.clone(), r as u32)),
                Node::Split(_, neg, pos) => for (kid, side) in [(*neg, false), (*pos, true)] {
                    let mut way = way.clone();
                    way.push((k as u32, side));
                    stack.push((kid, way));
                },
            }
        }
        let eye: Vec<Vec<bool>> = nodes.iter().map(|node| match node {
            Node::Split(plane, ..) => self.eyes.iter().map(|e| dist(&plane.at, &e.at) >= 0.0).collect(),
            _ => Vec::new(),
        }).collect();
        let (mut pairs, mut across) = (BTreeMap::new(), BTreeMap::new());
        for r in &self.rules {
            let (a, b) = (r.front, r.back);
            let split = ways[a as usize].iter().zip(&ways[b as usize]).find(|(x, y)| x != y).map(|(x, _)| *x);
            let w = match split {
                Some((node, side)) => self.from_side(r, &eye[node as usize], !side),
                None if rank[a as usize] < rank[b as usize] => r.weight,
                None => 0,
            };
            if w > 0 {
                *pairs.entry((a.min(b), a.max(b))).or_insert(0) += w;
                if let Some((node, _)) = split {
                    *across.entry((a, node)).or_insert(0) += w;
                    *across.entry((b, node)).or_insert(0) += w;
                }
            }
        }
        (pairs, across)
    }

    /// The list in an order that keeps every exact rule which some order can keep: groups of faces
    /// on one cycle stay together in the order found, and the groups follow the rule.
    fn exact(&self, items: &[u32]) -> Vec<u32> {
        let mut at = vec![NONE; self.centre.len()];
        items.iter().enumerate().for_each(|(k, &i)| at[i as usize] = k as u32);
        let succ: Vec<Vec<u32>> = items.iter().map(|&i| self.before[i as usize].iter().map(|&j| at[j as usize]).filter(|&j| j != NONE).collect()).collect();
        let graph = Graph { n: items.len(), cls: Vec::new(), succ, edges: 0 };
        let (_, _, group) = graph.cyclic();
        let count = group.iter().max().map_or(0, |g| *g as usize + 1);
        // a group's place: the mean place of its faces, in 1024ths
        let (mut sum, mut size) = (vec![0u64; count], vec![0u64; count]);
        for (k, &g) in group.iter().enumerate() {
            sum[g as usize] += 1024 * k as u64;
            size[g as usize] += 1;
        }
        let mut links: Vec<Vec<u32>> = vec![Vec::new(); count];
        for (i, s) in graph.succ.iter().enumerate() {
            links[group[i] as usize].extend(s.iter().map(|&j| group[j as usize]).filter(|&g| g != group[i]));
        }
        links.iter_mut().for_each(|l| {
            l.sort_unstable();
            l.dedup();
        });
        let groups = Graph { n: count, cls: Vec::new(), succ: links, edges: 0 };
        let all: Vec<usize> = (0..count).collect();
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); count];
        items.iter().zip(&group).for_each(|(&i, &g)| members[g as usize].push(i));
        groups.topo(&all, |g| sum[g] / size[g]).into_iter().flat_map(|g| std::mem::take(&mut members[g])).collect()
    }
}

/// The expected share of wrong pixels in one view, in %: `rank` is the draw order from there.
fn wrong_share(faces: &[Face], frags: &[Frag], rank: &[u32], size: f64) -> f64 {
    let (mut wrong, mut covered) = (0.0f64, 0usize);
    for px in pixels(frags) {
        covered += 1;
        let mut open = 1.0f64;
        for (i, a) in px.iter().enumerate() {
            let fa = &faces[a.face as usize];
            if fa.item == NONE {
                break;
            }
            // right if no face behind it that is drawn later has something solid here
            let mut right = 1.0f64;
            for b in &px[i + 1..] {
                let fb = &faces[b.face as usize];
                if fb.item == NONE {
                    break;
                }
                if fa.item != fb.item && (b.depth - a.depth) as f64 > NEAR * size && rank[fb.item as usize] > rank[fa.item as usize] {
                    right *= 1.0 - b.solid as f64;
                }
            }
            wrong += open * a.solid as f64 * (1.0 - right);
            open *= 1.0 - a.solid as f64;
            if open < 0.02 {
                break;
            }
        }
    }
    100.0 * wrong / covered.max(1) as f64
}

impl Visible<'_> {
    /// The faces of subobject `s` and of everything attached to it, in the space of `s`, joints at rest.
    fn faces(&self, s: u32, set: &[PolyId], geo: &Geo) -> Vec<Face> {
        let m = self.mesh;
        // per input face its place in the set; if it was cut, one per piece
        let mut item: Vec<Vec<u32>> = vec![Vec::new(); m.poly_flags.len()];
        let mut kid = vec![NONE; m.subobjects.len()];
        for (k, &p) in set.iter().enumerate() {
            let poly = &geo.polys[p as usize];
            match geo.child(poly) {
                Some(c) => kid[c.sub as usize] = k as u32,
                None => item[poly.src as usize].push(k as u32),
            }
        }
        let mut out = Vec::new();
        for p in 0..m.poly_flags.len() {
            let own = m.poly_subobject[p];
            // up to s; the child of s on the way is the item
            let (mut at, mut top) = (own, NONE);
            let corners = &m.loop_vertex[m.poly_loop_start[p] as usize..m.poly_loop_start[p + 1] as usize];
            let mut pts: Vec<V3> = corners.iter().map(|&v| m.vertices[v as usize].map(|x| x as f64)).collect();
            let mut n = [0, 1, 2].map(|k| self.planes[p][k] as f64);
            while at != s && m.subobjects[at as usize].parent >= 0 {
                let sub = &m.subobjects[at as usize];
                let turn = |v: &V3| [0, 1, 2].map(|i| (0..3).map(|j| sub.basis[i][j] as f64 * v[j]).sum::<f64>());
                pts.iter_mut().for_each(|q| {
                    let t = turn(q);
                    *q = [0, 1, 2].map(|i| t[i] + sub.anchor[i] as f64);
                });
                n = turn(&n);
                (top, at) = (at, sub.parent as u32);
            }
            if at != s || geo.dropped.contains(&(p as u32)) {
                continue;
            }
            let id = if top == NONE { item[p].first().copied().unwrap_or(NONE) } else { kid[top as usize] };
            let flags = m.poly_flags[p];
            let (holes, clear) = (flags & FLAG_NO_COVER != 0, flags & FLAG_TRANSLUCENT != 0);
            if id == NONE && (holes || clear || top != NONE) {
                continue;
            }
            let plane = if own == s { self.planes[p].map(|x| x as f64) } else {
                let mid = [0, 1, 2].map(|k| pts.iter().map(|q| q[k]).sum::<f64>() / pts.len() as f64);
                [n[0], n[1], n[2], -dot(&n, &mid)]
            };
            let solid = if holes || clear { self.set.hole } else { 1.0 };
            let mut put = |item: u32, pts: Vec<V3>| out.push(Face { item, pts, plane, poly: p as u32, solid, holes: holes || clear });
            if top == NONE && item[p].len() > 1 {
                for &k in &item[p] {
                    put(k, geo.polys[set[k as usize] as usize].verts.iter().map(|&v| geo.pos[v as usize]).collect());
                }
            } else {
                put(id, pts);
            }
        }
        out
    }
}

/// The box around some faces; None without any.
fn bounds(faces: &[Face]) -> Option<(V3, V3)> {
    let all = faces.iter().flat_map(|f| &f.pts);
    let (lo, hi) = all.fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(l, h), p| ([0, 1, 2].map(|k| l[k].min(p[k])), [0, 1, 2].map(|k| h[k].max(p[k]))));
    (lo[0] <= hi[0]).then_some((lo, hi))
}

/// The members of a tree in the order in which it is drawn for `eye`; without one, just all of them.
fn drawn(tree: &Tree, geo: &Geo, eye: Option<&V3>) -> Vec<PolyId> {
    enum Step<'a> {
        Tree(&'a Tree),
        Faces(&'a [PolyId]),
    }
    let kid = |p: &PolyId| geo.child(&geo.polys[*p as usize]).map(|c| c.sub);
    // no recursion: a tree can be deeper than the stack of a thread
    let (mut out, mut stack) = (Vec::new(), vec![Step::Tree(tree)]);
    while let Some(step) = stack.pop() {
        match step {
            Step::Faces(list) => out.extend(list),
            Step::Tree(Tree::List(list)) => {
                let from = out.len();
                out.extend(list);
                // emit.rs draws several children of one list after its faces
                if list.iter().filter(|p| kid(p).is_some()).count() > 1 {
                    out[from..].sort_by_key(kid);
                }
            }
            Step::Tree(Tree::Split { plane, neg, pos, before, after }) => {
                out.extend(before);
                let front = eye.is_none_or(|e| dist(&geo.planes[*plane as usize], e) >= 0.0);
                let (first, second) = if front { (neg, pos) } else { (pos, neg) };
                stack.extend([Step::Faces(after), Step::Tree(second), Step::Tree(first)]);
            }
        }
    }
    out
}

impl Visible<'_> {
    /// The wrong pixels in %, mean of the views and worst view. `rank`: per item its place in the draw order from an eye.
    fn rate_views(&self, faces: &[Face], views: &[Eye], size: f64, rank: impl Fn(&Eye) -> Vec<u32> + Sync) -> (f64, f64) {
        let shares = spread(views.len(), self.set.threads, |v| {
            wrong_share(faces, &picture(faces, &views[v], self.set.size, 1e-3 * size, self.cover), &rank(&views[v]), size)
        });
        (shares.iter().sum::<f64>() / shares.len() as f64, shares.iter().copied().fold(0.0, f64::max))
    }

    /// The same estimate for the finished tree of subobject `s`, whatever strategy built it.
    pub fn rate(&self, s: u32, tree: &Tree, geo: &Geo) -> (f64, f64) {
        let set = drawn(tree, geo, None);
        let faces = self.faces(s, &set, geo);
        let Some((lo, hi)) = bounds(&faces) else { return (0.0, 0.0) };
        let mut item = vec![NONE; geo.polys.len()];
        set.iter().enumerate().for_each(|(k, &p)| item[p as usize] = k as u32);
        let size = len(&sub(&hi, &lo));
        self.rate_views(&faces, &eyes(&lo, &hi, RATED, self.mesh.subobjects[s as usize].parent < 0, 1009), size, |eye| {
            let mut rank = vec![0u32; set.len()];
            drawn(tree, geo, Some(&eye.at)).iter().enumerate().for_each(|(k, &p)| rank[item[p as usize] as usize] = k as u32);
            rank
        })
    }
}

/// One finished search: what `build` needs of it.
struct Learned {
    faces: Vec<Face>,
    search: Search,
    nodes: Vec<Node>,
    cycles: usize,
    children: usize,
    edges: usize,
    lo: V3,
    hi: V3,
    size: f64,
    z_up: bool,
}

impl Visible<'_> {
    /// Looks at the faces of `set` and finds their order and planes. None: nothing to look at.
    fn learn(&self, set: &[PolyId], env: &mut Env<'_>) -> Option<Learned> {
        let s = env.subobject;
        let faces = self.faces(s, set, env.geo);
        let (lo, hi) = bounds(&faces)?;
        let size = len(&sub(&hi, &lo));
        let (n, z_up) = (set.len(), self.mesh.subobjects[s as usize].parent < 0);

        // the exact rule, and coplanar faces that overlap in the order of the input
        let (geo, eps, child): (&Geo, f64, Vec<bool>) = (env.geo, env.eps, Graph::children(env.geo, set));
        // a few rows of the table at a time, on all threads
        let cls = spread(n.div_ceil(32), self.set.threads, |k| {
            let rows = 32 * k..n.min(32 * k + 32);
            let mut part = vec![0u8; rows.len() * n];
            rows.zip(part.chunks_mut(n)).for_each(|(a, row)| Graph::classify(geo, set, &child, eps, a, row));
            part
        }).concat();
        let graph = Graph::from_cls(cls, &child, false);
        let mut before = graph.succ.clone();
        for i in 0..n {
            for j in i + 1..n {
                if graph.cls[i * n + j] == 0 && graph.cls[j * n + i] == 0 && on_top(env.geo, set[i], set[j], env.eps) {
                    before[i].push(j as u32);
                }
            }
        }
        let points = |p: PolyId| geo.points(&geo.polys[p as usize]);
        let centre = |p: PolyId| {
            let v = &geo.polys[p as usize].verts;
            [0, 1, 2].map(|k| v.iter().map(|&v| points(p)[v as usize][k]).sum::<f64>() / v.len().max(1) as f64)
        };
        let hulls: Vec<Option<Vec<V3>>> = set.iter().map(|&p| geo.child(&geo.polys[p as usize]).map(|_| geo.polys[p as usize].verts.iter().map(|&v| points(p)[v as usize]).collect())).collect();
        let mut search = Search {
            set: self.set,
            eyes: eyes(&lo, &hi, self.set.views, z_up, 0),
            rules: Vec::new(),
            shown: Vec::new(),
            centre: set.iter().map(|&p| centre(p)).collect(),
            plane: set.iter().zip(&hulls).map(|(&p, h)| h.is_none().then(|| (geo.planes[geo.polys[p as usize].src as usize], geo.polys[p as usize].src))).collect(),
            before,
            hand: env.hand.to_vec(),
            hull: hulls,
            eps: env.eps,
        };
        // a set whose rule has no cycle needs neither views nor planes: one list is right from every side
        let rule = Graph { n, cls: Vec::new(), succ: search.before.clone(), edges: 0 };
        let (_, cycles, _) = rule.cyclic();
        let children = search.hull.iter().flatten().count();
        let nodes = if cycles == 0 && children < 2 {
            vec![Node::Leaf(Leaf { items: (0..n as u32).collect(), rules: Vec::new(), wrong: 0, split: None })]
        } else {
            let near = 1e-3 * size;
            let seen = spread(search.eyes.len(), with_room(self.set.threads, n), |v| pairs(&faces, n, v as u32, &picture(&faces, &search.eyes[v], self.set.size, near, self.cover), size));
            (search.rules, search.shown) = rules(n, seen);
            // first guess for the list: outer faces last
            let mid = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
            let out = |i: u32| search.plane[i as usize].map_or(0.0, |(pl, _)| dot(&[pl[0], pl[1], pl[2]], &sub(&search.centre[i as usize], &mid)));
            let mut items: Vec<u32> = (0..n as u32).collect();
            items.sort_by(|&a, &b| out(a).total_cmp(&out(b)).then(a.cmp(&b)));
            let total = self.mesh.poly_flags.len() + env.geo.cuts;
            let share = self.node_limit.saturating_sub(4 * total) * n / total.max(n);
            let mut nodes = search.grow(items, self.set.planes.min(share / 50));
            search.settle(&mut nodes);
            nodes
        };
        Some(Learned { faces, search, nodes, cycles, children, edges: graph.edges, lo, hi, size, z_up })
    }

    /// Cuts the faces that cost most, for about `share` bytes and never over `room`: by the plane of a face that runs through
    /// them, or by a split plane they lie across. No order can be right there. Each face once.
    /// Returns the new set and the bytes used; None if no cut is worth it.
    fn cut(&self, l: &Learned, set: &[PolyId], env: &mut Env<'_>, share: usize, room: usize) -> Option<(Vec<PolyId>, usize)> {
        let (pairs, across) = l.search.bad(&l.nodes);
        // a card and its back share one plane: one cut by it settles both
        let mut known = BTreeMap::new();
        let same: Vec<u32> = l.search.plane.iter().enumerate().map(|(i, p)| match p {
            Some((pl, _)) => {
                let sign = if pl.iter().find(|x| **x != 0.0).is_some_and(|x| *x < 0.0) { -1.0 } else { 1.0 };
                *known.entry(pl.map(|x| (sign * x + 0.0).to_bits())).or_insert(i as u32)
            }
            None => i as u32,
        }).collect();
        let whole = |i: u32| l.search.hull[i as usize].is_none();
        let poly = |geo: &'_ Geo, i: u32| geo.polys[set[i as usize] as usize].clone();
        // (face, false, first face of the plane) or (face, true, split node): the weight a cut there settles
        let mut gain: BTreeMap<(u32, bool, u32), i64> = BTreeMap::new();
        for (&(a, b), &w) in pairs.iter().filter(|((a, b), _)| whole(*a) && whole(*b)) {
            if env.geo.touches(&poly(env.geo, a), &poly(env.geo, b), env.eps) {
                *gain.entry((a, false, same[b as usize])).or_insert(0) += w;
                *gain.entry((b, false, same[a as usize])).or_insert(0) += w;
            }
        }
        across.iter().filter(|((i, _), _)| whole(*i)).for_each(|(&(i, node), &w)| {
            gain.insert((i, true, node), w);
        });
        let least = (self.set.gain * l.search.eyes.len() as f64) as i64;
        let mut order: Vec<(i64, (u32, bool, u32))> = gain.into_iter().filter(|g| g.1 > least).map(|(k, w)| (-w, k)).collect();
        order.sort_unstable();
        let mut pieces: BTreeMap<u32, (PolyId, PolyId)> = BTreeMap::new();
        let (mut settled, mut added, mut used) = (BTreeSet::new(), BTreeMap::new(), 0);
        for (_, (i, split, by)) in order {
            if used >= share {
                break;
            }
            if pieces.contains_key(&i) || !split && settled.contains(&(by, same[i as usize])) {
                continue;
            }
            let face = poly(env.geo, i);
            let plane = if !split { l.search.plane[by as usize].unwrap().1 } else {
                let Node::Split(p, ..) = &l.nodes[by as usize] else { unreachable!() };
                p.id.unwrap_or_else(|| *added.entry(by).or_insert_with(|| env.geo.add_plane(p.at)))
            };
            let Some(plan) = env.geo.plan(plane, &face, env.eps) else { continue };
            let untextured = env.flags[face.src as usize] & FLAG_UNTEXTURED != 0;
            let bytes = 13 + if untextured { 4 } else { 6 } * (plan.front + plan.back - face.verts.len());
            if used + bytes > room || env.geo.minor_share(plane, &face) < SLIVER {
                continue;
            }
            if let Some(two) = env.geo.cut(plane, set[i as usize], env.eps, env.subobject) {
                pieces.insert(i, two);
                used += bytes;
                if !split {
                    settled.insert((same[i as usize], by));
                }
            }
        }
        // the pieces take the place of their face: decals keep their order
        let next = set.iter().enumerate().flat_map(|(i, &p)| pieces.get(&(i as u32)).map_or(vec![p], |&(a, b)| vec![a, b])).collect();
        (!pieces.is_empty()).then_some((next, used))
    }
}

/// A finished build of one subobject: the faces and their pieces, the nodes, the order of each list.
struct Built {
    set: Vec<PolyId>,
    learned: Learned,
    lists: Vec<Vec<u32>>,
    seen: Seen,
}

impl Visible<'_> {
    /// Learns the order of `set`, cuts, and rates the result. None: nothing to look at.
    fn attempt(&self, mut set: Vec<PolyId>, env: &mut Env<'_>) -> Option<Built> {
        let s = env.subobject;
        let mut now = self.learn(&set, env)?;
        // the faces that cost most are cut while bytes are left, a few at a time: each cut changes
        // what the others are worth. A round that does not help is undone, the next one cuts more.
        let weight = |l: &Learned| l.search.bad(&l.nodes).0.values().sum::<i64>();
        let mut wrong = weight(&now);
        // by faces alone: with the child volumes the shares of all subobjects would add up to more than there is
        let faces = set.iter().filter(|&&p| env.geo.child(&env.geo.polys[p as usize]).is_none()).count();
        let mut room = self.room * faces / self.mesh.poly_flags.len().max(1);
        for round in 0..self.set.cuts {
            let mark = env.geo.mark();
            let Some((next, used)) = self.cut(&now, &set, env, room.div_ceil(self.set.cuts - round), room).filter(|_| wrong > 0 && room > 0) else {
                env.geo.rollback(mark);
                break;
            };
            let better = self.learn(&next, env).map(|l| (weight(&l), l)).filter(|x| x.0 < wrong);
            let Some((less, learned)) = better else {
                env.geo.rollback(mark);
                continue; // the next round has a larger share of the bytes
            };
            (set, now, wrong, room) = (next, learned, less, room.saturating_sub(used));
        }
        let n = set.len();
        let Learned { faces, search, nodes, cycles, children, lo, hi, size, z_up, .. } = &now;
        let (size, geo): (f64, &Geo) = (*size, env.geo);

        // from directions of its own: what is still wrong
        let lists: Vec<Vec<u32>> = nodes.iter().map(|node| match node {
            Node::Leaf(l) => {
                let mut list = search.exact(&l.items);
                // several children in one list: emit.rs draws them after its faces, in this order
                let kid = |i: u32| geo.child(&geo.polys[set[i as usize] as usize]).map(|c| c.sub);
                if list.iter().filter(|&&i| kid(i).is_some()).count() > 1 {
                    list.sort_by_key(|&i| kid(i));
                }
                list
            }
            _ => Vec::new(),
        }).collect();
        let mut report = Seen { subobject: s, planes: nodes.iter().filter(|n| matches!(n, Node::Split(..))).count(), ..Default::default() };
        if *cycles > 0 || *children > 1 {
            (report.wrong, report.worst) = self.rate_views(faces, &eyes(lo, hi, RATED, *z_up, 1009), size, |eye| {
                let (mut rank, mut next, mut stack) = (vec![0u32; n], 0, vec![0usize]);
                while let Some(k) = stack.pop() {
                    match &nodes[k] {
                        Node::Split(pl, neg, pos) => stack.extend(if dist(&pl.at, &eye.at) >= 0.0 { [*pos, *neg] } else { [*neg, *pos] }),
                        Node::Leaf(_) => for &i in &lists[k] {
                            rank[i as usize] = next;
                            next += 1;
                        },
                    }
                }
                rank
            });
        }
        Some(Built { set, learned: now, lists, seen: report })
    }
}

impl Strategy for Visible<'_> {
    fn name(&self) -> &'static str {
        "visible"
    }

    fn build(&self, set: Vec<PolyId>, env: &mut Env<'_>) -> Tree {
        let s = env.subobject;
        if set.len() < 2 {
            return Tree::List(set);
        }
        if set.len() > MOST {
            // not searched, but the report must still say what this list has wrong
            let tree = Tree::List(set);
            let (wrong, worst) = self.rate(s, &tree, env.geo);
            self.seen.lock().unwrap().push(Seen { subobject: s, wrong, worst, ..Default::default() });
            return tree;
        }
        // how much cutting is best differs from model to model: with much of it more faces are right, but
        // the search has more to order. So both ways are built, side by side, and the better one is kept. The estimate
        // comes from views that neither build learned from. (With room for cuts a set is small enough for the memory of two.)
        let more = Visible {
            set: Settings { gain: self.set.gain / 5.0, cuts: 3 * self.set.cuts, ..self.set },
            seen: Default::default(),
            ..*self
        };
        let ways = if self.set.both && self.set.cuts > 0 && self.room > 0 { vec![self, &more] } else { vec![self] };
        let start: &Geo = env.geo;
        let (flags, eps, own_lists, hand) = (env.flags, env.eps, env.own_lists, env.hand);
        let mut done = spread(ways.len(), self.set.threads, |k| {
            let (mut geo, mut stats) = (start.clone(), Default::default());
            let mut env = Env { geo: &mut geo, flags, eps, subobject: s, own_lists, free_planes: false, sweep_planes: 0, hand, relaxed: None, outer: Vec::new(), stats: &mut stats };
            let built = ways[k].attempt(set.clone(), &mut env)?;
            Some((built, geo))
        }).into_iter().flatten();
        let Some((mut built, mut geo)) = done.next() else { return Tree::List(set) };
        if let Some((mut second, cut)) = done.next().filter(|_| built.seen.wrong > 0.0) {
            if second.seen.wrong < built.seen.wrong {
                (second.seen.more_cuts, second.seen.other) = (true, Some(built.seen.wrong));
                (built, geo) = (second, cut);
            } else {
                built.seen.other = Some(second.seen.wrong);
            }
        }
        *env.geo = geo;
        let Built { set, learned: Learned { search, nodes, cycles, edges, .. }, lists, seen } = built;
        self.seen.lock().unwrap().push(seen);
        env.stats.conflict_edges += edges;
        env.stats.cyclic_sccs += cycles;
        let geo: &Geo = env.geo;
        env.stats.children_stuck.extend(nodes.iter().filter_map(|n| match n {
            Node::Leaf(l) => Some(l.items.iter().filter(|&&i| search.hull[i as usize].is_some()).map(|&i| geo.child(&geo.polys[set[i as usize] as usize]).unwrap().sub).collect::<Vec<u32>>()),
            _ => None,
        }).filter(|kids| kids.len() > 1).flatten());
        let stats = &mut *env.stats;
        tree(&nodes, 0, &mut lists.into_iter().map(Some).collect::<Vec<_>>(), &set, env.geo, &mut |hand| stats.hand.push((s, hand, 0)))
    }
}

/// The finished nodes as the tree that emit.rs writes.
fn tree(nodes: &[Node], k: usize, lists: &mut [Option<Vec<u32>>], set: &[PolyId], geo: &mut Geo, hand: &mut dyn FnMut(u32)) -> Tree {
    match &nodes[k] {
        Node::Leaf(_) => Tree::List(lists[k].take().unwrap().into_iter().map(|i| set[i as usize]).collect()),
        Node::Split(p, neg, pos) => {
            if let Some(h) = p.hand {
                hand(h);
            }
            let plane = p.id.unwrap_or_else(|| geo.add_plane(p.at));
            let (a, b) = (tree(nodes, *neg, lists, set, geo, hand), tree(nodes, *pos, lists, set, geo, hand));
            Tree::Split { plane, neg: Box::new(a), pos: Box::new(b), before: Vec::new(), after: Vec::new() }
        }
    }
}

/// Whether two faces in one plane face the same way and overlap by more than `eps`.
fn on_top(geo: &Geo, a: PolyId, b: PolyId, eps: f64) -> bool {
    let (pa, pb) = (&geo.polys[a as usize], &geo.polys[b as usize]);
    if geo.child(pa).is_some() || geo.child(pb).is_some() {
        return false;
    }
    let normal = |p: &crate::geom::Poly| {
        let pl = geo.planes[p.src as usize];
        [pl[0], pl[1], pl[2]]
    };
    let (na, nb) = (normal(pa), normal(pb));
    if dot(&na, &nb) <= 0.0 {
        return false;
    }
    let pts = |p: &crate::geom::Poly| -> Vec<V3> { p.verts.iter().map(|&v| geo.pos[v as usize]).collect() };
    let (qa, qb) = (pts(pa), pts(pb));
    // apart if one edge has the whole other face outside
    let apart = |p: &[V3], q: &[V3], n: &V3| (0..p.len()).any(|i| {
        let edge = sub(&p[(i + 1) % p.len()], &p[i]);
        let inward = unit(&cross(n, &edge));
        q.iter().all(|x| dot(&inward, &sub(x, &p[i])) <= eps)
    });
    !apart(&qa, &qb, &na) && !apart(&qb, &qa, &nb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_faces_get_fewer_threads_not_more_memory() {
        assert_eq!((with_room(16, 0), with_room(16, 2000), with_room(16, MOST), with_room(1, MOST)), (16, 16, 1, 1));
        assert!((1..MOST).step_by(500).all(|n| with_room(64, n) == 1 || with_room(64, n) * 4 * n * n <= TABLES));
    }
}
