//! BSP ordering for Dark Engine `.bin` models (docs/design/core.md). Pure Rust: no Python,
//! no Blender. The Python binding lives in the `darkbsp-py` crate.
//!
//! `build` takes a whole model and returns the node chunk as a table, the polygon list in
//! file order with split fragments, new vertices and a report. It does not run the ordering
//! certificate; the callers do (`order_check`), so that the checker stays independent.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub mod census;
mod child;
mod conflict;
pub mod control;
mod cover;
mod emit;
pub mod generate;
pub mod geom;
pub mod hidden;
pub mod model_json;
mod report;
pub mod strategy;
mod validate;
pub mod visible;

pub const FLAG_TRANSLUCENT: u8 = 1;
pub const FLAG_UNTEXTURED: u8 = 2;
/// The face hides nothing behind it: its texture has holes (`params.hidden`, hidden.rs).
pub const FLAG_NO_COVER: u8 = 4;
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const MAX_TIME_BUDGET_MS: u64 = 120_000;
pub const MAX_PLANAR_TOL: f64 = 0.1;
/// Default of `params.warp_band` (core.md 8.1). 1: the warp of a face widens its plane for
/// other faces too. 0: it does not.
pub const DEFAULT_WARP_BAND: f64 = 1.0;

/// A whole model as flat arrays (core.md 3.2).
pub struct Mesh<'a> {
    /// Subobject-local coordinates, exactly the f32 values written to the file.
    pub vertices: &'a [[f32; 3]],
    /// First loop of each polygon, plus the loop count at the end.
    pub poly_loop_start: &'a [u32],
    /// Vertex index per corner; counter-clockwise = front.
    pub loop_vertex: &'a [u32],
    pub poly_flags: &'a [u8],
    pub poly_subobject: &'a [u32],
    pub subobjects: &'a [Subobject],
    /// (nx, ny, nz, d) with n.p + d = 0: the values the writer stores. None: Newell planes.
    pub poly_planes: Option<&'a [[f32; 4]]>,
    /// Split planes set by hand (a face of a material with a BSP split setting), each
    /// (nx, ny, nz, d) with n.p + d = 0 in the space of its subobject. A tree node that has
    /// to split takes one before the planes the builder finds (strategy.rs, `Node::prefer_hand`).
    pub split_planes: &'a [[f32; 4]],
    /// The subobject of each of them.
    pub split_subobject: &'a [u32],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Subobject {
    /// -1 = root; a parent comes before its children
    pub parent: i32,
    /// centre + radius, copied into every node of the subobject
    pub sphere: [f32; 4],
    /// joint origin in the parent's space; where the child attaches in the parent's tree
    pub anchor: [f32; 3],
    /// With `anchor` the map into the parent's space at rest, row-major:
    /// p_parent = basis * p + anchor. Not used for a root.
    pub basis: [[f32; 3]; 3],
    /// The joint: 0 none, 1 rotate about the subobject's x axis, 2 slide along it.
    pub motion: u8,
    /// The joint's min and max as written to the file: radians for rotate, model units for slide.
    pub range: [f32; 2],
}

impl Subobject {
    /// A subobject that is not turned against its parent and does not move.
    pub fn fixed(parent: i32, sphere: [f32; 4], anchor: [f32; 3]) -> Subobject {
        Subobject { parent, sphere, anchor, basis: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], motion: 0, range: [0.0; 2] }
    }
}

impl Mesh<'_> {
    /// Per subobject its parent and the rows [b0 b1 b2 t] of its map into the parent's space:
    /// what `order_check::Model` takes as `subobj_parent` and `subobj_matrix`.
    pub fn placement(&self) -> (Vec<i32>, Vec<[f32; 12]>) {
        let row = |s: &Subobject| {
            let (b, t) = (s.basis, s.anchor);
            [b[0][0], b[0][1], b[0][2], t[0], b[1][0], b[1][1], b[1][2], t[1], b[2][0], b[2][1], b[2][2], t[2]]
        };
        (self.subobjects.iter().map(|s| s.parent).collect(), self.subobjects.iter().map(row).collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Full,
    Partial,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrategyName {
    #[default]
    Auto,
    None,
    Greedy,
    Lookahead,
    Restarts,
    BaselineOld,
    BaselineQbsp,
    /// Cuts nothing; the order that shows the fewest errors (visible.rs).
    Visible,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EyeFrontFirst {
    #[default]
    Behind,
    Front,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListOrder {
    #[default]
    Forward,
    Reverse,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OwnLists {
    #[default]
    BeforeChildrenAfter,
    BeforeOnly,
    Untrusted,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnPlane {
    #[default]
    FacingChild,
    NodeBefore,
    NodeAfter,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmptyChild {
    #[default]
    #[serde(rename = "raw0")]
    Raw0,
    #[serde(rename = "offset0")]
    Offset0,
    #[serde(rename = "offsetFFFF")]
    OffsetFfff,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Depth {
    #[default]
    Auto,
    Painter,
    ZbufferOpaque,
}

/// The engine traversal model (core.md section 2). Defaults are preset H0, all unverified.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Traversal {
    pub name: String,
    pub plane_d_sign: i32,
    pub eye_front_first: EyeFrontFirst,
    pub list_order: ListOrder,
    pub own_lists: OwnLists,
    pub on_plane: OnPlane,
    pub empty_child: EmptyChild,
    pub backface_cull: bool,
    pub depth: Depth,
}

impl Default for Traversal {
    fn default() -> Self {
        Traversal {
            name: "H0".into(),
            plane_d_sign: 1,
            eye_front_first: EyeFrontFirst::Behind,
            list_order: ListOrder::Forward,
            own_lists: OwnLists::BeforeChildrenAfter,
            on_plane: OnPlane::FacingChild,
            empty_child: EmptyChild::Raw0,
            backface_cull: true,
            depth: Depth::Auto,
        }
    }
}

impl Traversal {
    /// Whether the checker should count only pairs with a translucent nearer polygon.
    pub fn zbuffer_opaque(&self, mode: Mode) -> bool {
        match self.depth {
            Depth::Auto => mode == Mode::Partial,
            Depth::Painter => false,
            Depth::ZbufferOpaque => true,
        }
    }
}

/// Lookahead work limit (`Options::work_limit`), units of `Stats::work`: the small models finish
/// their whole search under it; dtrees_3b_lod (5000 faces) searches about 12 s for -10 % bytes.
pub const DEFAULT_WORK_LIMIT: u64 = 250_000_000;
fn d_work() -> u64 { DEFAULT_WORK_LIMIT }
fn d_tol() -> f64 { 0.01 }
fn d_limit() -> u32 { 65535 }
fn d_true() -> bool { true }

/// Build options (core.md 3.2). `mode` has no default here: `DEFAULT_MODE` in the Python
/// package is the only default, and the CLI and the benchmark always pass a mode.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Options {
    pub mode: Mode,
    #[serde(default)]
    pub strategy: StrategyName,
    #[serde(default)]
    pub seed: u64,
    /// Wall-clock cap on the search, 0 = off. When it cuts the search off, the result may
    /// differ between machines or runs (warning TIME_LIMIT_REACHED).
    #[serde(default)]
    pub time_budget_ms: u64,
    /// Lookahead work limit, counted, so the result is the same on any machine; 0 = no search
    /// in `auto` (the best of its three greedy builds). Warning WORK_LIMIT_REACHED when the
    /// search stops at it.
    #[serde(default = "d_work")]
    pub work_limit: u64,
    #[serde(default)]
    pub threads: u32,
    #[serde(default)]
    pub epsilon: f64,
    #[serde(default = "d_tol")]
    pub planar_tol: f64,
    #[serde(default = "d_limit")]
    pub pgon_limit: u32,
    #[serde(default = "d_limit")]
    pub node_limit: u32,
    #[serde(default = "d_true")]
    pub self_check: bool,
    #[serde(default)]
    pub traversal: Traversal,
    #[serde(default)]
    pub params: BTreeMap<String, f64>,
}

impl Options {
    pub fn new(mode: Mode, strategy: StrategyName) -> Options {
        Options {
            mode,
            strategy,
            seed: 0,
            time_budget_ms: 0,
            work_limit: d_work(),
            threads: 0,
            epsilon: 0.0,
            planar_tol: d_tol(),
            pgon_limit: d_limit(),
            node_limit: d_limit(),
            self_check: true,
            traversal: Traversal::default(),
            params: BTreeMap::new(),
        }
    }

    /// `params.warp_band`, 0 to 1 (core.md 8.1). Builder and checker must use the same value.
    pub fn warp_band(&self) -> f64 {
        let w = self.params.get("warp_band").copied().unwrap_or(DEFAULT_WARP_BAND);
        if w.is_nan() { DEFAULT_WARP_BAND } else { w.clamp(0.0, 1.0) } // clamp lets NaN through
    }

    /// `params.graze`, 0 to 0.1, 0 = off (core.md 8.1): the side of a square, as a share of the
    /// largest side of the subobject's bounding box. Builder and checker must use the same value.
    pub fn graze(&self) -> f64 {
        let g = self.params.get("graze").copied().unwrap_or(0.0);
        if g > 0.0 { g.min(0.1) } else { 0.0 } // NaN is off too
    }
}

/// The arrays of core.md 3.3. All are empty when `report["built"]` is false.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Output {
    pub new_vertices: Vec<[f32; 3]>,
    pub new_vert_src: Vec<[u32; 2]>,
    pub new_vert_t: Vec<f32>,
    pub new_vert_subobject: Vec<u32>,
    pub poly_loop_start: Vec<u32>,
    pub loop_vertex: Vec<u32>,
    pub loop_corner: Vec<u32>,
    pub poly_source: Vec<u32>,
    pub poly_offset: Vec<u32>,
    pub corner_src: Vec<[u32; 2]>,
    pub corner_t: Vec<f32>,
    pub node_type: Vec<u8>,
    pub node_offset: Vec<u32>,
    pub node_a: Vec<i32>,
    pub node_b: Vec<i32>,
    pub node_plane: Vec<[f32; 4]>,
    pub node_plane_poly: Vec<i32>,
    pub node_sphere: Vec<[f32; 4]>,
    pub node_list_start: Vec<u32>,
    pub node_list: Vec<u32>,
    pub node_before: Vec<u32>,
    pub subobj_node: Vec<u32>,
    /// The plane used for each input polygon (given, or Newell). Not part of the Python
    /// Result; the checker needs it as the stored plane of every fragment.
    pub input_planes: Vec<[f32; 4]>,
    pub report: serde_json::Value,
}

/// Malformed input: wrong lengths, an index out of range, an option outside its range.
#[derive(Clone, Debug, PartialEq)]
pub struct InputError(pub String);

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "darkbsp: {}", self.0)
    }
}

impl std::error::Error for InputError {}

/// validate -> planes -> per subobject: strategy -> emit -> report.
/// Geometry problems and exceeded budgets are reported in `Output::report`, not as errors.
pub fn build(mesh: &Mesh, options: &Options) -> Result<Output, InputError> {
    build_with(mesh, options, Default::default())
}

/// `build` that another thread can watch and stop. Cancelled: it unwinds with
/// `control::Cancelled`.
pub fn build_with(mesh: &Mesh, options: &Options, control: std::sync::Arc<control::Control>) -> Result<Output, InputError> {
    build_covered(mesh, options, control, None)
}

/// `build_with` for measurements of the strategy `visible`: it learns with the real holes of the textures.
pub fn build_covered(mesh: &Mesh, options: &Options, control: std::sync::Arc<control::Control>, cover: Option<&dyn visible::Cover>) -> Result<Output, InputError> {
    validate::check_input(mesh, options)?;
    // deep trees recurse deeply: run on a thread with a large stack
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size(512 << 20)
            .spawn_scoped(s, || {
                control::enter(control);
                report::run(mesh, options, cover)
            })
            .expect("spawn build thread")
            .join()
            .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
    })
}
