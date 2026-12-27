//! Viewer2: shows Dark Engine .bin models painted in file order, like View.exe and the engine.
//! Keys follow Looking Glass's View.exe where that makes sense. Use: docs/dev/viewer2.md.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use macroquad::miniquad::{self, BlendFactor, BlendState, BlendValue, Equation};
use macroquad::prelude::*;
use std::f32::consts::{PI, TAU};
use std::io::Write;
use std::path::{Path, PathBuf};
use viewer2::mtl::Mtl;
use viewer2::{Model, SubObject};

const USAGE: &str = "\
viewer2 [options] MODEL.bin [MORE.bin ...]

View:
  --heading DEG  --pitch DEG  --bank DEG   turn the model (start: heading 67.5)
  --zoom F                                 1 = 90 degrees wide
  --move X,Y,Z                             move the model, in model radii (x away, y left, z up)
  --mode textured|solid|sub|material|wire  what the polygons show
  --info 0..4                              overlay: 1 parts and joints, 2 vhots, 3 normals, 4 bounds
  --joints off|file|fixed                  swing the joints
  --joint-pos T                            hold the joints at T (0..1) of their range in the file
  --light HEADING,PITCH  --diffuse F  --fullbright
  --reverse                                paint in reversed order
  --depth                                  use a depth buffer (the engine has none inside a model)
  --no-cull                                also paint polygons that face away
  --opaque                                 do not blend translucent materials
  --back R,G,B                             background, 0..255
  --size WxH                               window size
Textures:
  --texture NAME=FILE                      use FILE for the material NAME (repeatable)
  --no-dialog                              never ask for a missing texture
NewDark 1.29 material files (optional, not checked against the game):
  --hwtl                                   read NAME.mtl beside each texture and draw its shader maps
                                           (in the window: key n, at any time)
  --channel final|normal|specular|gloss|glow|height   show one input of that shading
  --mtl-green up|down                      which way green points in a normal map (up)
Output (the program ends afterwards):
  --shot OUT.png                           one picture of the first model
  --turntable OUT.gif|OUT.mp4              the model turning once (mp4 needs ffmpeg)
  --frames N                               frames of the turntable (48)
  --ui                                     with tabs, warnings and status line, as in the window
  --panel  --keys                          with the texture list (needs --ui), the key list
Windows:
  --background                             open behind the other windows and leave the keyboard where it is
                                           (--shot and --turntable always do)
  --swing DEG                              turn left and right by DEG and back, not a full circle
";

const KEYS: &str = "\
arrows, i k j l   turn (or drag the mouse)     u o   bank
w s  a d  q e     move closer, sideways, up     z Z + -  zoom (or the wheel)
c                 reset the view               f1    this list
m                 textured / solid by polygon / by part / by material / wireframe
` or r            reverse the painting order   0     depth buffer on / off
g                 paint back faces too         space blend translucent materials
x                 joints: off / range in the file / fixed range     X  hold them
y                 overlay: parts and joints / vhots / normals / bounds
1 2               light harder / softer        3 4  5 6  light heading, pitch
7                 light on / full bright       b v   background
n  f2  f3         NewDark material files (.mtl): maps on / off, next channel, green up / down
t                 texture list: click a row to choose a file, right click for the automatic one
h or tab          next model                   ctrl+o  open     ctrl+w  close
p                 screenshot beside the model  esc   quit
Drop .bin files on the window to open them.";

const MODES: [&str; 5] = ["textured", "solid", "sub", "material", "wire"];
const INFO: [&str; 5] = ["", "parts and joints", "vhots", "corner normals", "bounds"];
const JOINTS: [&str; 3] = ["off", "file", "fixed"];
const CHANNELS: [&str; 6] = ["final", "normal", "specular", "gloss", "glow", "height"];
/// NewDark takes the first of these that exists (modders_notes); jpg is ours.
const EXTENSIONS: [&str; 8] = ["dds", "png", "tga", "bmp", "pcx", "gif", "jpg", "jpeg"];
const BAR: f32 = 24.0;
const PANEL: f32 = 420.0;

struct Slot {
    file: Option<PathBuf>,
    texture: Option<Texture2D>,
    note: String,
}

/// A texture's NewDark material file and its maps.
struct Shading {
    file: PathBuf,
    mtl: Mtl,
    normal: Option<Texture2D>,
    specular: Option<Texture2D>,
    notes: Vec<String>,
}

/// The optional NewDark 1.29 shading (--hwtl): one program without and one with a depth test.
struct Hwtl {
    paint: Material,
    depth: Material,
    flat: Texture2D,
    white: Texture2D,
}

struct Tab {
    path: PathBuf,
    model: Model,
    slots: Vec<Slot>, // one per material record
    shading: Vec<Option<Shading>>, // one per material record, with --hwtl
    radius: f32,
}

struct View {
    heading: f32,
    pitch: f32,
    bank: f32,
    offset: Vec3,
    zoom: f32,
    mode: usize,
    info: usize,
    joints: usize,
    phase: f32,
    hold: Option<f32>,
    light: (f32, f32),
    diffuse: f32,
    fullbright: bool,
    reverse: bool,
    depth: bool,
    cull: bool,
    blend: bool,
    back: Color,
    panel: bool,
    help: bool,
    maps: bool,
    channel: usize,
    green_up: bool,
}

impl Default for View {
    fn default() -> View {
        View {
            heading: 67.5f32.to_radians(), pitch: 0.0, bank: 0.0, offset: Vec3::ZERO, zoom: 1.0, mode: 0, info: 0,
            joints: 0, phase: -PI / 2.0, hold: None, light: (135f32.to_radians(), 45f32.to_radians()), diffuse: 0.5,
            fullbright: false, reverse: false, depth: false, cull: true, blend: true,
            back: Color::from_rgba(187, 205, 203, 255), panel: false, help: false, maps: false, channel: 0, green_up: true,
        }
    }
}

#[derive(Default)]
struct Job {
    files: Vec<PathBuf>,
    textures: Vec<(String, PathBuf)>,
    dialog: bool,
    ui: bool,
    hwtl: bool,
    shot: Option<PathBuf>,
    turntable: Option<PathBuf>,
    frames: usize,
    swing: Option<f32>,
}

fn stem(name: &str) -> String {
    Path::new(name).file_stem().unwrap_or_default().to_string_lossy().to_lowercase()
}

/// The texture file for a material name: txt16, txt, then the model's own folder; by NewDark's extension order.
fn find_texture(dir: &Path, name: &str) -> Option<PathBuf> {
    folders(dir).iter().find_map(|folder| find_in(folder, name, &EXTENSIONS))
}

fn folders(dir: &Path) -> [PathBuf; 3] {
    [dir.join("txt16"), dir.join("txt"), dir.to_path_buf()]
}

/// The file in `folder` with this base name and the first of `extensions` that exists.
fn find_in(folder: &Path, name: &str, extensions: &[&str]) -> Option<PathBuf> {
    let want = stem(name);
    let best = std::fs::read_dir(folder).ok()?.flatten().map(|e| e.path()).filter(|p| stem(&p.to_string_lossy()) == want)
        .filter_map(|p| {
            let ext = p.extension()?.to_string_lossy().to_lowercase();
            Some((extensions.iter().position(|&e| e == ext)?, p))
        })
        .min();
    best.map(|(_, path)| path)
}

fn read_image(path: &Path) -> Result<image::RgbaImage, String> {
    let e = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    match path.extension().unwrap_or_default().to_string_lossy().to_lowercase().as_str() {
        "dds" => {
            let dds = image_dds::ddsfile::Dds::read(std::fs::File::open(path).map_err(|x| e(&x))?).map_err(|x| e(&x))?;
            image_dds::image_from_dds(&dds, 0).map_err(|x| e(&x))
        }
        "pcx" => {
            let mut r = pcx::Reader::from_file(path).map_err(|x| e(&x))?;
            let (w, h) = (r.width() as usize, r.height() as usize);
            let mut rgba = vec![255u8; w * h * 4];
            if r.is_paletted() {
                let mut index = vec![0u8; w * h];
                for row in index.chunks_mut(w) {
                    r.next_row_paletted(row).map_err(|x| e(&x))?;
                }
                let mut palette = [0u8; 768];
                r.read_palette(&mut palette).map_err(|x| e(&x))?;
                for (px, &i) in rgba.chunks_mut(4).zip(&index) {
                    px[..3].copy_from_slice(&palette[3 * i as usize..3 * i as usize + 3]);
                }
            } else {
                let mut row = vec![0u8; w * 3];
                for y in 0..h {
                    r.next_row_rgb(&mut row).map_err(|x| e(&x))?;
                    for x in 0..w {
                        rgba[4 * (y * w + x)..][..3].copy_from_slice(&row[3 * x..3 * x + 3]);
                    }
                }
            }
            image::RgbaImage::from_raw(w as u32, h as u32, rgba).ok_or_else(|| e(&"empty picture"))
        }
        _ => Ok(image::open(path).map_err(|x| e(&x))?.to_rgba8()),
    }
}

fn texture_from(img: &image::RgbaImage) -> Texture2D {
    let t = Texture2D::from_rgba8(img.width() as u16, img.height() as u16, img.as_raw());
    // model UVs tile
    unsafe { get_internal_gl() }.quad_context.texture_set_wrap(t.raw_miniquad_id(), miniquad::TextureWrap::Repeat, miniquad::TextureWrap::Repeat);
    t
}

impl Slot {
    fn load(file: Option<PathBuf>) -> Slot {
        let Some(path) = file else { return Slot { file: None, texture: None, note: "no file found".into() } };
        match read_image(&path) {
            Ok(img) if img.width() > 0 && img.width() <= 16384 && img.height() > 0 && img.height() <= 16384 => {
                Slot { note: format!("{}x{}", img.width(), img.height()), texture: Some(texture_from(&img)), file: Some(path) }
            }
            Ok(_) => Slot { file: Some(path), texture: None, note: "picture size not usable".into() },
            Err(e) => Slot { file: Some(path), texture: None, note: format!("cannot read: {e}") },
        }
    }
}

fn pick_texture(name: &str, near: &Path) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(format!("Texture for \"{name}\" (Cancel: placeholder)"))
        .set_directory(near)
        .add_filter("Textures", &EXTENSIONS)
        .pick_file()
}

impl Tab {
    fn open(path: &Path, job: &Job) -> Result<Tab, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let model = Model::read(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let mut slots: Vec<Slot> = model.materials.iter().map(|m| {
            if m.kind != 0 {
                return Slot { file: None, texture: None, note: "colour".into() };
            }
            let given = job.textures.iter().find(|(n, _)| stem(n) == stem(&m.name)).map(|(_, f)| f.clone());
            Slot::load(given.or_else(|| find_texture(&dir, &m.name)))
        }).collect();
        // like View.exe: ask for what was not found. One Cancel ends the questions.
        let mut ask = job.dialog;
        for i in 0..slots.len() {
            if ask && model.materials[i].kind == 0 && slots[i].file.is_none() {
                match pick_texture(&model.materials[i].name, &dir) {
                    Some(file) => {
                        // the other missing ones may lie in the same folder
                        let folder = file.parent().map(Path::to_path_buf);
                        slots[i] = Slot::load(Some(file));
                        for j in i + 1..slots.len() {
                            if model.materials[j].kind == 0 && slots[j].file.is_none() {
                                if let Some(f) = folder.as_deref().and_then(|d| find_texture(d, &model.materials[j].name)) {
                                    slots[j] = Slot::load(Some(f));
                                }
                            }
                        }
                    }
                    None => ask = false,
                }
            }
        }
        let radius = if model.radius.is_finite() && model.radius > 1e-6 { model.radius } else {
            model.verts.iter().map(|v| v.length()).filter(|l| l.is_finite()).fold(1e-3, f32::max)
        };
        let mut tab = Tab { path: path.to_path_buf(), model, slots, shading: Vec::new(), radius };
        if job.hwtl {
            tab.load_shading();
        }
        tab.report();
        Ok(tab)
    }

    /// Reads NAME.mtl for every texture and loads the maps it names. Maps are looked up by base name in
    /// the material file's folder and the model's texture folders: a path in the file is not followed.
    fn load_shading(&mut self) {
        let dir = self.path.parent().unwrap_or(Path::new(".")).to_path_buf();
        self.shading = self.model.materials.iter().zip(&self.slots).map(|(mat, slot)| {
            if mat.kind != 0 {
                return None;
            }
            let beside = slot.file.as_ref().and_then(|f| find_in(f.parent()?, &mat.name, &["mtl"]));
            let file = beside.or_else(|| folders(&dir).iter().find_map(|f| find_in(f, &mat.name, &["mtl"])))?;
            let home = file.parent()?.to_path_buf();
            let text = std::fs::read(&file).ok().filter(|t| t.len() < 1 << 20)?;
            let mut include = |name: &str| {
                let other = std::fs::read(home.join(Path::new(name).file_name()?)).ok().filter(|t| t.len() < 1 << 20)?;
                Some(String::from_utf8_lossy(&other).into_owned())
            };
            let mtl = Mtl::parse(&String::from_utf8_lossy(&text), &mut include);
            let mut notes = mtl.notes.clone();
            let mut map = |name: &Option<String>, what: &str| {
                let name = name.as_ref()?;
                let last = name.rsplit(['/', '\\']).next().unwrap_or(name);
                let found = find_in(&home, last, &EXTENSIONS).or_else(|| find_texture(&dir, last));
                match found.as_deref().map(read_image) {
                    Some(Ok(img)) if img.width() > 0 && img.width() <= 16384 && img.height() <= 16384 => Some(texture_from(&img)),
                    Some(Ok(_)) => None,
                    Some(Err(e)) => {
                        notes.push(format!("{what} map: {e}"));
                        None
                    }
                    None => {
                        notes.push(format!("{what} map {name}: no file found"));
                        None
                    }
                }
            };
            let (normal, specular) = (map(&mtl.normal_map, "normal"), map(&mtl.specular_map, "specular"));
            Some(Shading { file, mtl, normal, specular, notes })
        }).collect();
    }

    fn report(&self) {
        let m = &self.model;
        println!("{}: v{} polygons={} vertices={} parts={} materials={} polygon_bytes={} node_bytes={} radius={}",
            self.path.display(), m.version, m.polys.len(), m.verts.len(), m.subs.len(), m.materials.len(), m.pgon_bytes, m.node_bytes, m.radius);
        for (mat, slot) in m.materials.iter().zip(&self.slots) {
            println!("  texture {} -> {} ({})", mat.name, slot.file.as_ref().map_or("-".into(), |f| f.display().to_string()), slot.note);
        }
        for (mat, sh) in self.model.materials.iter().zip(&self.shading).filter_map(|(m, s)| Some((m, s.as_ref()?))) {
            let m = &sh.mtl;
            println!("  material {} -> {}{}", mat.name, sh.file.display(), if m.shader { "" } else { " (no shader lines: drawn as usual)" });
            println!("    normal {} (map {}), height {:?}, specular {:?}, gloss {:?} (exponent up to {:.0}), illumination {:?}, diffuse {:?}, tile {:?}",
                m.normal, if sh.normal.is_some() { "loaded" } else { "none" }, m.height, m.specular, m.gloss, Mtl::exponent(m.gloss[0]),
                m.illumination, m.diffuse, m.tile_factor);
            println!("    specular map {}", if sh.specular.is_some() { "loaded" } else { "none" });
            for n in &sh.notes {
                println!("    note: {n}");
            }
        }
        for w in self.warnings() {
            println!("  warning: {w}");
        }
    }

    fn warnings(&self) -> Vec<String> {
        let mut out = self.model.warnings.clone();
        for (mat, slot) in self.model.materials.iter().zip(&self.slots) {
            if mat.kind == 0 && slot.texture.is_none() {
                out.push(format!("texture {}: {}", mat.name, slot.note));
            }
        }
        let known: Vec<u16> = self.model.materials.iter().map(|m| m.slot as u16).collect();
        let lost = self.model.polys.iter().filter(|p| p.kind & 7 == 3 && !known.contains(&p.data)).count();
        if lost > 0 {
            out.push(format!("{lost} textured polygons name a slot without a material record (View.exe crashes on them)"));
        }
        out
    }

    fn name(&self) -> String {
        self.path.file_name().unwrap_or_default().to_string_lossy().into_owned()
    }
}

fn joint_value(view: &View, radius: f32, s: &SubObject) -> f32 {
    let t = view.hold.unwrap_or((view.phase.sin() + 1.0) / 2.0);
    match (view.joints, s.kind) {
        (1, _) => s.min + (s.max - s.min) * t,
        (2, 1) => (2.0 * t - 1.0) * PI / 3.0, // View.exe's fixed range: 60 degrees each way
        (2, _) => -0.4 * radius * (1.0 - t),
        _ => 0.0,
    }
}

fn hue(i: usize) -> Color {
    macroquad::color::hsl_to_rgb((i as f32 * 0.618_034).fract(), 0.65, 0.35 + 0.3 * (i as f32 * 0.37).fract())
}

fn part_kind(s: &SubObject) -> String {
    match s.kind {
        0 => "fixed".into(),
        1 => format!("rotates {:.0}..{:.0} deg, joint {}", s.min.to_degrees(), s.max.to_degrees(), s.joint),
        2 => format!("slides {:.2}..{:.2}, joint {}", s.min, s.max, s.joint),
        k => format!("type {k}?"),
    }
}

/// Paints the model and returns labels for the overlay as (screen x, screen y, text, colour).
fn draw_model(tab: &Tab, view: &View, checker: &Texture2D, hwtl: Option<&Hwtl>, area: (f32, f32)) -> Vec<(f32, f32, String, Color)> {
    let (m, r) = (&tab.model, tab.radius);
    let eye = vec3(-1.5 * r, 0.0, 0.0);
    let aspect = area.0 / area.1;
    let camera = Camera3D {
        position: eye,
        target: Vec3::ZERO,
        up: Vec3::Z,
        fovy: 2.0 * (1.0 / (view.zoom * aspect)).atan(),
        aspect: Some(aspect),
        z_near: 0.01 * r,
        z_far: 200.0 * r,
        ..Default::default()
    };
    set_camera(&camera);
    let mut gl = unsafe { get_internal_gl() };
    gl.quad_gl.depth_test(view.depth);

    let turn = Mat4::from_translation(view.offset * r) * Mat4::from_rotation_z(view.heading) * Mat4::from_rotation_y(view.pitch) * Mat4::from_rotation_x(view.bank);
    let mut world: Vec<Mat4> = m.pose(|s| joint_value(view, r, s)).iter().map(|&x| turn * x).collect();
    if world.is_empty() {
        world.push(turn);
    }
    let eyes: Vec<Vec3> = world.iter().map(|x| x.inverse().transform_point3(eye)).collect();
    let mut order = m.draw_order(&eyes, view.cull);
    if view.reverse {
        order.reverse();
    }

    let sun = vec3(view.light.1.cos() * view.light.0.cos(), view.light.1.cos() * view.light.0.sin(), view.light.1.sin());
    let (ambient, diffuse) = if view.fullbright { (1.0, 0.0) } else { (1.0 - view.diffuse, view.diffuse) };
    let mut mesh = Mesh { vertices: Vec::new(), indices: Vec::new(), texture: None };
    let mut current: Option<usize> = None; // slot index + 1; 0 = placeholder
    // the NewDark shading of a batch's texture, if it is on and the texture has shader lines
    let shading = |batch: Option<usize>| {
        let i = batch.filter(|&i| i > 0 && view.maps)? - 1;
        Some((hwtl?, tab.shading.get(i)?.as_ref().filter(|s| s.mtl.shader)?, &m.materials[i]))
    };
    let emit = |mesh: &Mesh, batch: Option<usize>| {
        if mesh.indices.is_empty() {
            return;
        }
        let Some((h, sh, mat)) = shading(batch) else { return draw_mesh(mesh) };
        let (program, t) = (if view.depth { &h.depth } else { &h.paint }, &sh.mtl);
        // tile_factor: "negative means fewer tiles"
        let tile = t.tile_factor.map(|f| if f < 0.0 { -1.0 / f } else if f == 0.0 { 1.0 } else { f });
        program.set_uniform("Eye", eye);
        program.set_uniform("Sun", sun);
        program.set_uniform("Light", vec4(ambient, diffuse, if sh.normal.is_some() { t.normal } else { 0.0 }, if view.green_up { -1.0 } else { 1.0 }));
        program.set_uniform("Spec", vec4(t.specular[0], t.specular[1], t.specular[2], mat.illum));
        program.set_uniform("GlossIllum", vec4(t.gloss[0], t.gloss[1], t.illumination[0], t.illumination[1]));
        program.set_uniform("Height", vec4(if sh.normal.is_some() { t.height[0] } else { 0.0 }, t.height[1], t.force_opaque as u8 as f32, view.channel as f32));
        program.set_uniform("Diffuse", vec4(t.diffuse[0], t.diffuse[1], tile[0], tile[1]));
        program.set_texture("NormalMap", sh.normal.clone().unwrap_or(h.flat.clone()));
        program.set_texture("SpecMap", sh.specular.clone().unwrap_or(h.white.clone()));
        gl_use_material(program);
        draw_mesh(mesh);
        // a program's textures are read when the batch is sent, so send it before the next one sets its own
        unsafe { get_internal_gl() }.flush();
        gl_use_default_material();
    };
    let mut normals = Vec::new();
    for &(p, s) in &order {
        let (poly, x) = (&m.polys[p], &world[s]);
        let n = poly.verts.len();
        if n < 3 {
            continue;
        }
        let mat = m.materials.iter().position(|mt| mt.slot as u16 == poly.data);
        let textured = poly.kind & 7 == 3;
        let flat = match view.mode {
            1 | 4 => Some(hue(poly.offset)),
            2 => Some(hue(s)),
            3 => Some(hue(poly.data as usize)),
            _ => None,
        };
        // which texture this polygon needs; None = plain colour
        let want = match (flat.is_some(), textured, mat) {
            (true, ..) | (_, false, _) => None,
            (_, _, Some(i)) if tab.slots[i].texture.is_some() => Some(i + 1),
            _ => Some(0),
        };
        if want != current || mesh.vertices.len() + n > 9000 || mesh.indices.len() + 3 * n > 4800 {
            emit(&mesh, current);
            mesh.vertices.clear();
            mesh.indices.clear();
            mesh.texture = want.map(|i| if i == 0 { checker.clone() } else { tab.slots[i - 1].texture.clone().unwrap() });
            current = want;
        }
        let material = mat.map(|i| &m.materials[i]);
        let base = match (flat, material) {
            (Some(c), _) => c,
            (None, Some(mt)) if !textured && mt.kind == 1 => Color::from_hex(mt.argb & 0xFFFFFF),
            (None, None) if !textured => GRAY,
            _ => WHITE,
        };
        let alpha = match material {
            Some(mt) if flat.is_none() && view.blend && mt.trans > 0.0 && mt.trans < 1.0 => mt.trans,
            _ => 1.0,
        };
        let lit = flat.is_none() && poly.kind & 0x18 != 0;
        let glow = material.map_or(0.0, |mt| mt.illum);
        let first = mesh.vertices.len() as u16;
        let shaded = shading(want).is_some();
        for c in 0..n {
            let at = x.transform_point3(m.verts[poly.verts[c]]);
            let normal = poly.lights.get(c).and_then(|&l| m.lights.get(l)).map(|&l| x.transform_vector3(l).normalize_or_zero());
            let bright = match normal {
                Some(nm) if lit => (ambient + diffuse * nm.dot(sun).max(0.0)).max(glow).min(1.0),
                _ => 1.0,
            };
            let uv = poly.uvs.get(c).and_then(|&u| m.uvs.get(u)).copied().unwrap_or([0.0; 2]);
            let mut vertex = macroquad::models::Vertex::new2(at, vec2(uv[0], uv[1]), Color::new(base.r * bright, base.g * bright, base.b * bright, alpha));
            if shaded {
                // the program lights each pixel itself: it gets the plain colour, the corner normal and "lit"
                vertex.color = Color::new(base.r, base.g, base.b, alpha).into();
                vertex.normal = normal.unwrap_or(Vec3::ZERO).extend(lit as u8 as f32);
            }
            mesh.vertices.push(vertex);
            if let (3, Some(nm)) = (view.info, normal) {
                normals.push((at, at + nm * 0.05 * r));
            }
        }
        if view.mode == 4 {
            for c in 0..n {
                let (a, b) = (mesh.vertices[first as usize + c].position, mesh.vertices[first as usize + (c + 1) % n].position);
                draw_line_3d(a, b, base);
            }
            mesh.vertices.truncate(first as usize);
        } else {
            // a fan from the first stored corner, like the engine's library
            for c in 1..n as u16 - 1 {
                mesh.indices.extend([first, first + c, first + c + 1]);
            }
        }
    }
    emit(&mesh, current);

    // overlay: always on top
    gl.flush();
    gl.quad_gl.depth_test(false);
    let mut labels = Vec::new();
    let to_screen = |p: Vec3| {
        let c = camera.matrix() * p.extend(1.0);
        (c.w > 0.0).then(|| ((c.x / c.w + 1.0) / 2.0 * area.0, (1.0 - c.y / c.w) / 2.0 * area.1))
    };
    let mut label = |p: Vec3, text: String, colour: Color| {
        if let Some((x, y)) = to_screen(p) {
            labels.push((x, y, text, colour));
        }
    };
    match view.info {
        1 => {
            for (s, sub) in m.subs.iter().enumerate() {
                let (x, o) = (&world[s], world[s].transform_point3(Vec3::ZERO));
                let len = if sub.kind == 0 { 0.1 } else { 0.35 } * r;
                // the joint axis is the part's own x
                draw_line_3d(o - x.transform_vector3(Vec3::X) * if sub.kind == 0 { 0.0 } else { len }, o + x.transform_vector3(Vec3::X) * len, RED);
                draw_line_3d(o, o + x.transform_vector3(Vec3::Y) * 0.1 * r, GREEN);
                draw_line_3d(o, o + x.transform_vector3(Vec3::Z) * 0.1 * r, BLUE);
                label(o, format!("{s} {} ({})", sub.name, part_kind(sub)), hue(s));
            }
        }
        2 => {
            for (s, sub) in m.subs.iter().enumerate() {
                for (id, at) in m.vhots.iter().skip(sub.vhots.0).take(sub.vhots.1) {
                    let p = world[s].transform_point3(*at);
                    draw_cube_wires(p, Vec3::splat(0.1 * r), RED);
                    label(p, format!("vhot {id}"), RED);
                }
            }
        }
        3 => normals.iter().for_each(|&(a, b)| draw_line_3d(a, b, PURPLE)),
        4 => {
            let [lo, hi] = m.bbox;
            let corner = |i: usize| turn.transform_point3(vec3(if i & 1 == 0 { lo.x } else { hi.x }, if i & 2 == 0 { lo.y } else { hi.y }, if i & 4 == 0 { lo.z } else { hi.z }));
            for i in 0..8 {
                for bit in [1, 2, 4] {
                    if i & bit == 0 {
                        draw_line_3d(corner(i), corner(i | bit), PURPLE);
                    }
                }
            }
            draw_sphere_wires(turn.transform_point3(Vec3::ZERO), r, None, DARKGREEN);
        }
        _ => {}
    }
    gl.flush();
    set_default_camera();
    labels
}

thread_local! {
    /// A monospace font of the system: sharper than the built-in bitmap one. None: built-in.
    static FONT: Option<Font> = ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Monaco.ttf"]
        .iter().find_map(|f| load_ttf_font_from_bytes(&std::fs::read(f).ok()?).ok());
}

fn label(s: &str, x: f32, y: f32, size: f32, color: Color) {
    FONT.with(|f| draw_text_ex(s, x, y, TextParams { font: f.as_ref(), font_size: size as u16, color, ..Default::default() }));
}

fn width(s: &str, size: f32) -> f32 {
    FONT.with(|f| measure_text(s, f.as_ref(), size as u16, 1.0).width)
}

/// `s` broken at spaces into lines that fit `room` pixels.
fn wrap(s: &str, room: f32, size: f32) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in s.split(' ') {
        let last = lines.last_mut().unwrap();
        if !last.is_empty() && width(&format!("{last} {word}"), size) > room {
            lines.push(word.to_string());
        } else {
            if !last.is_empty() {
                last.push(' ');
            }
            last.push_str(word);
        }
    }
    lines
}

/// Text on the picture, wrapped at the window edge. Returns the y after it.
fn text(s: &str, x: f32, mut y: f32, colour: Color, edge: f32) -> f32 {
    for line in wrap(s, edge - x - 8.0, 16.0) {
        // a dark copy behind keeps it readable on any background
        label(&line, x + 1.0, y + 1.0, 16.0, Color::new(0.0, 0.0, 0.0, 0.6));
        label(&line, x, y, 16.0, colour);
        y += 20.0;
    }
    y
}

// GLSL 1.20: the oldest desktop version with dFdx / dFdy built in
const HWTL_VERTEX: &str = "#version 120
attribute vec3 position; attribute vec2 texcoord; attribute vec4 color0; attribute vec4 normal;
uniform mat4 Model; uniform mat4 Projection;
varying vec3 P; varying vec3 N; varying vec2 uv; varying vec4 tint; varying float lit;
void main() {
    vec4 w = Model * vec4(position, 1.0);
    P = w.xyz; N = normal.xyz; lit = normal.w; uv = texcoord; tint = color0 / 255.0;
    gl_Position = Projection * w;
}";

/// hwtl_variant.txt gives the formulas for strength, gloss exponent and highlight. Not in any document, so
/// our choice: the tangent directions (from the picture's own derivatives), one parallax step, glow added to
/// the light, and the viewer's one sun as the light.
const HWTL_FRAGMENT: &str = "#version 120
varying vec3 P; varying vec3 N; varying vec2 uv; varying vec4 tint; varying float lit;
uniform sampler2D Texture; uniform sampler2D NormalMap; uniform sampler2D SpecMap;
uniform vec3 Eye; uniform vec3 Sun;
uniform vec4 Light;      // ambient, diffuse, normal map strength, green sign
uniform vec4 Spec;       // intensity, factor, metal, glow of the .bin material
uniform vec4 GlossIllum; // gloss intensity, factor, illumination intensity, factor
uniform vec4 Height;     // scale, centre, force_opaque, channel to show
uniform vec4 Diffuse;    // intensity, factor, tile u, tile v
void main() {
    vec3 n0 = normalize(N + vec3(0.0, 0.0, 1e-6)), V = normalize(Eye - P);
    vec2 st = uv * Diffuse.zw;
    // tangent directions: how the texture lies on the surface, from neighbouring pixels
    vec3 dp1 = dFdx(P), dp2 = dFdy(P); vec2 du1 = dFdx(st), du2 = dFdy(st);
    vec3 a = cross(dp2, n0), b = cross(n0, dp1);
    vec3 T = a * du1.x + b * du2.x, B = a * du1.y + b * du2.y;
    float scale = max(dot(T, T), dot(B, B));
    vec3 n = n0; float h = 0.0;
    if (scale > 0.0) {
        T *= inversesqrt(scale); B *= inversesqrt(scale);
        h = texture2D(NormalMap, st).a;
        // one step along the view: 1.0 of height is one unit of the model
        float per_unit = length(du1) / max(length(dp1), 1e-9);
        st += vec2(dot(V, T), dot(V, B)) * (h - Height.y) * Height.x * per_unit / max(abs(dot(V, n0)), 0.3);
        vec3 m = texture2D(NormalMap, st).xyz * 2.0 - 1.0;
        m = normalize(mix(vec3(0.0, 0.0, 1.0), m, Light.z));
        n = normalize(T * m.x + B * m.y * Light.w + n0 * m.z);
    }
    vec4 tex = texture2D(Texture, st); vec4 s = texture2D(SpecMap, st);
    float alpha = mix(tex.a * tint.a, 1.0, Height.z);
    vec3 albedo = Diffuse.x * mix(vec3(1.0), tex.rgb, Diffuse.y) * tint.rgb;
    float strength = Spec.x * mix(1.0, s.r, Spec.y);
    float gloss = GlossIllum.x * mix(1.0, s.g, GlossIllum.y);
    float glow = GlossIllum.z * mix(1.0, s.a, GlossIllum.w);
    float e = 2.0 / pow(clamp(1.0 - gloss, 0.01, 1.0), 4.0) - 2.0;
    float nl = max(dot(n, Sun), 0.0);
    float highlight = strength * (e + 8.0) / 25.1327 * pow(max(dot(n, normalize(Sun + V)), 0.0001), e) * nl * Light.y;
    float light = mix(1.0, max(min(Light.x + Light.y * nl, 1.0), Spec.w), lit);
    vec3 colour = albedo * (light + glow) + mix(vec3(1.0), albedo, Spec.z) * highlight * lit;
    int channel = int(Height.w + 0.5);
    if (channel == 1) colour = n * 0.5 + 0.5;
    if (channel == 2) colour = vec3(strength);
    if (channel == 3) colour = vec3(gloss);
    if (channel == 4) colour = vec3(glow);
    if (channel == 5) colour = vec3(h);
    gl_FragColor = vec4(colour, alpha);
}";

fn load_hwtl() -> Option<Hwtl> {
    let program = |depth: bool| {
        let uniforms = ["Light", "Spec", "GlossIllum", "Height", "Diffuse"].iter().map(|n| UniformDesc::new(n, UniformType::Float4))
            .chain(["Eye", "Sun"].iter().map(|n| UniformDesc::new(n, UniformType::Float3))).collect();
        let blend = BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::OneMinusValue(BlendValue::SourceAlpha));
        let pipeline_params = PipelineParams {
            color_blend: Some(blend),
            depth_test: if depth { Comparison::LessOrEqual } else { Comparison::Always },
            depth_write: depth,
            ..Default::default()
        };
        load_material(
            ShaderSource::Glsl { vertex: HWTL_VERTEX, fragment: HWTL_FRAGMENT },
            MaterialParams { uniforms, textures: vec!["NormalMap".into(), "SpecMap".into()], pipeline_params },
        )
    };
    match (program(false), program(true)) {
        (Ok(paint), Ok(depth)) => Some(Hwtl {
            paint,
            depth,
            flat: texture_from(&image::RgbaImage::from_pixel(1, 1, image::Rgba([128, 128, 255, 255]))),
            white: texture_from(&image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))),
        }),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("error: --hwtl: this graphics driver rejects the shading program, drawing as usual: {e}");
            None
        }
    }
}

fn parse_args() -> Result<(Job, View), String> {
    let (mut job, mut view) = (Job { dialog: true, frames: 48, ..Default::default() }, View::default());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or(format!("{a} needs a value"));
        let number = |s: String| s.parse::<f32>().map_err(|_| format!("{a}: {s} is not a number"));
        let numbers = |s: String, n: usize| {
            let v: Vec<f32> = s.split([',', 'x']).filter_map(|p| p.trim().parse().ok()).collect();
            if v.len() == n { Ok(v) } else { Err(format!("{a}: {s} must be {n} numbers with commas")) }
        };
        let choice = |s: String, names: &[&str]| names.iter().position(|&n| n == s).ok_or(format!("{a}: {s} is not one of {}", names.join(", ")));
        match a.as_str() {
            "-h" | "--help" | "/?" => return Err(String::new()),
            "--heading" => view.heading = number(value()?)?.to_radians(),
            "--pitch" => view.pitch = number(value()?)?.to_radians(),
            "--bank" => view.bank = number(value()?)?.to_radians(),
            "--zoom" => view.zoom = number(value()?)?.max(0.01),
            "--move" => view.offset = Vec3::from_slice(&numbers(value()?, 3)?),
            "--mode" => view.mode = choice(value()?, &MODES)?,
            "--info" => view.info = (number(value()?)? as usize).min(INFO.len() - 1),
            "--joints" => view.joints = choice(value()?, &JOINTS)?,
            "--joint-pos" => {
                view.hold = Some(number(value()?)?);
                view.joints = view.joints.max(1);
            }
            "--light" => {
                let v = numbers(value()?, 2)?;
                view.light = (v[0].to_radians(), v[1].to_radians());
            }
            "--diffuse" => view.diffuse = number(value()?)?.clamp(0.0, 1.0),
            "--fullbright" => view.fullbright = true,
            "--reverse" => view.reverse = true,
            "--depth" => view.depth = true,
            "--no-cull" => view.cull = false,
            "--opaque" => view.blend = false,
            "--back" => {
                let v = numbers(value()?, 3)?;
                view.back = Color::from_rgba(v[0] as u8, v[1] as u8, v[2] as u8, 255);
            }
            "--size" => drop(numbers(value()?, 2)?), // read by window_conf
            "--texture" => {
                let v = value()?;
                let (name, file) = v.split_once('=').ok_or(format!("--texture {v}: write NAME=FILE"))?;
                job.textures.push((name.into(), file.into()));
            }
            "--hwtl" => {
                job.hwtl = true;
                view.maps = true;
            }
            "--channel" => view.channel = choice(value()?, &CHANNELS)?,
            "--mtl-green" => view.green_up = choice(value()?, &["up", "down"])? == 0,
            "--no-dialog" => job.dialog = false,
            "--background" => {}
            "--ui" => job.ui = true,
            "--panel" => view.panel = true,
            "--keys" => view.help = true,
            "--shot" => job.shot = Some(value()?.into()),
            "--turntable" => job.turntable = Some(value()?.into()),
            "--frames" => job.frames = (number(value()?)? as usize).clamp(2, 2000),
            "--swing" => job.swing = Some(number(value()?)?.to_radians()),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => job.files.push(a.into()),
        }
    }
    if job.shot.is_some() || job.turntable.is_some() {
        job.dialog = false;
        if job.files.is_empty() {
            return Err("--shot and --turntable need a model".into());
        }
    }
    Ok((job, view))
}

/// The window that had the keyboard before ours opened; 0 if we may keep it.
static BEFORE: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
#[cfg(windows)]
unsafe extern "system" {
    fn AttachConsole(process: u32) -> i32;
    fn GetForegroundWindow() -> isize;
    fn SetForegroundWindow(window: isize) -> i32;
    fn GetActiveWindow() -> isize;
    fn SetWindowPos(window: isize, after: isize, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
}

fn window_conf() -> Conf {
    let args: Vec<String> = std::env::args().collect();
    // a script run must not take the keyboard from whoever is typing
    #[cfg(windows)]
    if args.iter().any(|a| ["--shot", "--turntable", "--background"].contains(&a.as_str())) {
        BEFORE.store(unsafe { GetForegroundWindow() }, std::sync::atomic::Ordering::Relaxed);
    }
    let size = args.iter().position(|a| a == "--size").and_then(|i| args.get(i + 1))
        .and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    let (window_width, window_height) = size.unwrap_or((1100, 800));
    Conf { window_title: "Viewer2".into(), window_width, window_height, ..Default::default() }
}

/// The frame as top-down RGBA.
fn grab() -> image::RgbaImage {
    let shot = get_screen_data();
    let mut img = image::RgbaImage::from_raw(shot.width as u32, shot.height as u32, shot.bytes).unwrap();
    image::imageops::flip_vertical_in_place(&mut img);
    img.pixels_mut().for_each(|p| p[3] = 255);
    img
}

fn write_turntable(path: &Path, frames: Vec<image::RgbaImage>) -> Result<(), String> {
    let e = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("gif")) {
        let mut gif = image::codecs::gif::GifEncoder::new_with_speed(std::fs::File::create(path).map_err(|x| e(&x))?, 10);
        gif.set_repeat(image::codecs::gif::Repeat::Infinite).map_err(|x| e(&x))?;
        let delay = image::Delay::from_numer_denom_ms(40, 1);
        return gif.encode_frames(frames.into_iter().map(|f| image::Frame::from_parts(f, 0, 0, delay))).map_err(|x| e(&x));
    }
    // any other format: ffmpeg decides by the file name
    let (w, h) = frames[0].dimensions();
    let mut ffmpeg = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-r", "25", "-i", "-"])
        .args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"])
        .arg(path)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .map_err(|x| format!("cannot start ffmpeg ({x}); a .gif needs no ffmpeg"))?;
    let mut pipe = ffmpeg.stdin.take().unwrap();
    for f in &frames {
        pipe.write_all(f.as_raw()).map_err(|x| e(&x))?;
    }
    drop(pipe);
    if ffmpeg.wait().map_err(|x| e(&x))?.success() { Ok(()) } else { Err(e(&"ffmpeg failed")) }
}

fn finish(result: Result<(), String>, what: &Path) -> ! {
    match result {
        Ok(()) => {
            println!("wrote {}", what.display());
            std::process::exit(0)
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1)
        }
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    // a windowed program has no console of its own: use the caller's, so that messages show
    #[cfg(windows)]
    {
        unsafe { AttachConsole(u32::MAX) };
        let before = BEFORE.load(std::sync::atomic::Ordering::Relaxed);
        if before != 0 {
            // behind all other windows (1 = bottom; flags: keep size and place, do not activate), keyboard back
            unsafe { SetWindowPos(GetActiveWindow(), 1, 0, 0, 0, 0, 0x13) };
            unsafe { SetForegroundWindow(before) };
        }
    }
    let (mut job, mut view) = match parse_args() {
        Ok(x) => x,
        Err(e) if e.is_empty() => {
            println!("{USAGE}\nKeys:\n{KEYS}");
            std::process::exit(0)
        }
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            std::process::exit(2)
        }
    };
    let start = View::default();
    let checker = texture_from(&image::RgbaImage::from_fn(16, 16, |x, y| {
        if (x / 4 + y / 4) % 2 == 0 { image::Rgba([230, 40, 200, 255]) } else { image::Rgba([40, 40, 40, 255]) }
    }));
    checker.set_filter(FilterMode::Nearest);
    let mut hwtl = if job.hwtl { load_hwtl() } else { None };
    let mut tried_hwtl = job.hwtl;
    if job.hwtl && hwtl.is_none() {
        view.maps = false;
    }

    let mut tabs: Vec<Tab> = Vec::new();
    let mut messages: Vec<String> = Vec::new();
    let mut active = 0;
    let batch = job.shot.is_some() || job.turntable.is_some();
    for f in &job.files {
        match Tab::open(f, &job) {
            Ok(t) => tabs.push(t),
            Err(e) => {
                eprintln!("error: {e}");
                if batch {
                    std::process::exit(1);
                }
                messages.push(e);
            }
        }
    }
    let mut frame = 0usize;
    let mut frames = Vec::new();
    let heading0 = view.heading;
    let mut shots = 0;

    loop {
        let dt = get_frame_time().min(0.1);
        let (sw, sh) = (screen_width(), screen_height());
        let ctrl = is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl);
        let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        let pressed = |k| is_key_pressed(k);
        // the button for the NewDark maps, at the right end of the tab bar
        let maps_label = if view.maps { "NewDark maps: on" } else { "NewDark maps: off" };
        let maps_width = width(maps_label, 16.0) + 20.0;
        let maps_hover = !batch && mouse_position().1 < BAR && mouse_position().0 >= sw - maps_width - 4.0;
        let down = |k| is_key_down(k) && !ctrl;

        if batch {
            // a turntable frame: one step of the circle, joints in step so that the loop closes
            if job.turntable.is_some() {
                let t = frame as f32 / job.frames as f32;
                view.heading = heading0 + job.swing.map_or(TAU * t, |s| s * (TAU * t).sin());
                view.phase = TAU * t - PI / 2.0;
            }
        } else {
            let mut open: Vec<PathBuf> = get_dropped_files().into_iter().filter_map(|f| f.path).collect();
            if ctrl && pressed(KeyCode::O) {
                open.extend(rfd::FileDialog::new().add_filter("Dark Engine model", &["bin"]).pick_files().unwrap_or_default());
            }
            for f in open {
                match Tab::open(&f, &job) {
                    Ok(t) => {
                        tabs.push(t);
                        active = tabs.len() - 1;
                    }
                    Err(e) => messages.push(e),
                }
            }
            if ctrl && pressed(KeyCode::W) && active < tabs.len() {
                tabs.remove(active);
                active = active.min(tabs.len().saturating_sub(1));
            }
            if (pressed(KeyCode::H) || pressed(KeyCode::Tab)) && !tabs.is_empty() {
                active = (active + 1) % tabs.len();
            }

            let turn = 225f32.to_radians() * dt;
            view.heading += turn * ((down(KeyCode::J) || down(KeyCode::Left)) as i32 - (down(KeyCode::L) || down(KeyCode::Right)) as i32) as f32;
            view.pitch += turn * ((down(KeyCode::I) || down(KeyCode::Up)) as i32 - (down(KeyCode::K) || down(KeyCode::Down)) as i32) as f32;
            view.bank += turn * (down(KeyCode::O) as i32 - down(KeyCode::U) as i32) as f32;
            view.offset += 4.0 * dt * vec3(
                (down(KeyCode::S) as i32 - down(KeyCode::W) as i32) as f32, // w brings it closer, as in View.exe
                (down(KeyCode::A) as i32 - down(KeyCode::D) as i32) as f32,
                (down(KeyCode::Q) as i32 - down(KeyCode::E) as i32) as f32,
            );
            let (mx, my) = mouse_position();
            let in_view = my > BAR && !(view.panel && mx > sw - PANEL.min(sw * 0.55));
            if in_view && is_mouse_button_down(MouseButton::Left) && !is_mouse_button_pressed(MouseButton::Left) {
                let d = mouse_delta_position();
                view.heading -= d.x * 2.0;
                view.pitch -= d.y * 2.0;
            } else {
                mouse_delta_position(); // keep the delta fresh
            }
            let wheel = mouse_wheel().1;
            if wheel != 0.0 && in_view {
                view.zoom *= if wheel > 0.0 { 1.1 } else { 1.0 / 1.1 };
            }
            if pressed(KeyCode::Equal) || pressed(KeyCode::KpAdd) || (pressed(KeyCode::Z) && !shift) {
                view.zoom *= 1.414;
            }
            if pressed(KeyCode::Minus) || pressed(KeyCode::KpSubtract) || (pressed(KeyCode::Z) && shift) {
                view.zoom *= 0.707;
            }
            if pressed(KeyCode::C) {
                view = View { mode: view.mode, info: view.info, joints: view.joints, panel: view.panel, help: view.help, maps: view.maps, channel: view.channel, green_up: view.green_up, ..View::default() };
            }
            if pressed(KeyCode::M) {
                view.mode = (view.mode + 1) % MODES.len();
            }
            if pressed(KeyCode::Y) {
                view.info = (view.info + 1) % INFO.len();
            }
            if pressed(KeyCode::X) {
                if shift {
                    view.hold = if view.hold.is_some() { None } else { Some((view.phase.sin() + 1.0) / 2.0) };
                } else {
                    view.joints = (view.joints + 1) % JOINTS.len();
                    view.phase = start.phase;
                    view.hold = None;
                }
            }
            if pressed(KeyCode::GraveAccent) || pressed(KeyCode::R) {
                view.reverse = !view.reverse;
            }
            if pressed(KeyCode::Key0) {
                view.depth = !view.depth;
            }
            if pressed(KeyCode::G) {
                view.cull = !view.cull;
            }
            if pressed(KeyCode::Space) {
                view.blend = !view.blend;
            }
            if pressed(KeyCode::Key1) || pressed(KeyCode::Key2) {
                view.diffuse = (view.diffuse + if pressed(KeyCode::Key1) { 0.1 } else { -0.1 }).rem_euclid(1.1).min(1.0);
            }
            let step = 22.5f32.to_radians();
            view.light.0 += step * (pressed(KeyCode::Key3) as i32 - pressed(KeyCode::Key4) as i32) as f32;
            view.light.1 += step * (pressed(KeyCode::Key5) as i32 - pressed(KeyCode::Key6) as i32) as f32;
            if pressed(KeyCode::Key7) {
                view.fullbright = !view.fullbright;
            }
            if pressed(KeyCode::B) || pressed(KeyCode::V) {
                let list = [start.back, Color::from_rgba(30, 30, 34, 255), BLACK, WHITE, Color::from_rgba(40, 70, 120, 255), Color::from_rgba(255, 0, 255, 255)];
                let at = list.iter().position(|&c| c == view.back).unwrap_or(0);
                view.back = list[(at + if pressed(KeyCode::B) { 1 } else { list.len() - 1 }) % list.len()];
            }
            if pressed(KeyCode::N) || (maps_hover && is_mouse_button_pressed(MouseButton::Left)) {
                if hwtl.is_none() && !tried_hwtl {
                    // first use in a running window: build the program, read the material files
                    tried_hwtl = true;
                    hwtl = load_hwtl();
                    match &hwtl {
                        Some(_) => {
                            job.hwtl = true; // models opened from now on read theirs too
                            tabs.iter_mut().for_each(Tab::load_shading);
                            tabs.iter().for_each(Tab::report);
                        }
                        None => messages.push("NewDark maps: the graphics driver rejects the shading program".into()),
                    }
                }
                view.maps = hwtl.is_some() && !view.maps;
            }
            if pressed(KeyCode::F2) {
                view.channel = (view.channel + 1) % CHANNELS.len();
            }
            if pressed(KeyCode::F3) {
                view.green_up = !view.green_up;
            }
            if pressed(KeyCode::T) {
                view.panel = !view.panel;
            }
            if pressed(KeyCode::F1) {
                view.help = !view.help;
            }
            if pressed(KeyCode::Escape) {
                break;
            }
            if view.joints > 0 && view.hold.is_none() {
                view.phase += dt * PI; // one swing there and back in 2 s
            }
        }

        clear_background(view.back);
        let mut labels = Vec::new();
        if let Some(tab) = tabs.get(active) {
            labels = draw_model(tab, &view, &checker, hwtl.as_ref(), (sw, sh));
        }

        for (x, y, s, c) in &labels {
            label(s, *x + 6.0, *y - 6.0, 16.0, *c);
        }

        let chrome = !batch || job.ui;
        // tabs
        if chrome {
            draw_rectangle(0.0, 0.0, sw, BAR, Color::from_rgba(40, 40, 46, 255));
        }
        let mut x = 4.0;
        let clicked = is_mouse_button_pressed(MouseButton::Left);
        let (mx, my) = mouse_position();
        let mut close = None;
        for (i, tab) in tabs.iter().enumerate().filter(|_| chrome) {
            let w = width(&tab.name(), 16.0) + 34.0;
            let over = tab.model.over_limit;
            draw_rectangle(x, 2.0, w, BAR - 2.0, if i == active { Color::from_rgba(90, 90, 110, 255) } else { Color::from_rgba(60, 60, 68, 255) });
            label(&tab.name(), x + 6.0, 17.0, 16.0, if over { ORANGE } else { WHITE });
            label("x", x + w - 16.0, 17.0, 16.0, LIGHTGRAY);
            if clicked && my < BAR && mx >= x && mx < x + w && !maps_hover {
                if mx > x + w - 20.0 { close = Some(i) } else { active = i }
            }
            x += w + 3.0;
        }
        if chrome {
            label("ctrl+o: open   t: textures   f1: keys", x + 10.0, 17.0, 16.0, GRAY);
            let fill = if view.maps { Color::from_rgba(40, 120, 80, 255) } else if maps_hover { Color::from_rgba(90, 90, 110, 255) } else { Color::from_rgba(60, 60, 68, 255) };
            draw_rectangle(sw - maps_width - 4.0, 2.0, maps_width, BAR - 4.0, fill);
            label(maps_label, sw - maps_width + 6.0, 17.0, 16.0, WHITE);
        }
        if let Some(i) = close {
            tabs.remove(i);
            active = active.min(tabs.len().saturating_sub(1));
        }

        let mut y = BAR + 20.0;
        // the texture list takes the right side; text stays left of it
        let panel = PANEL.min(sw * 0.55);
        let edge = if view.panel && chrome { sw - panel } else { sw };
        let dark = view.back.r + view.back.g + view.back.b < 1.5;
        if let Some(tab) = tabs.get_mut(active).filter(|_| chrome) {
            // warnings: the size limit first and loud
            for w in tab.warnings().iter().take(8) {
                let loud = w.starts_with("TOO LARGE");
                if loud {
                    let rows = wrap(w, edge - 16.0, 16.0).len() as f32;
                    draw_rectangle(0.0, y - 16.0, edge, 20.0 * rows + 4.0, Color::from_rgba(190, 20, 20, 255));
                }
                y = text(w, 8.0, y, if loud { WHITE } else if dark { ORANGE } else { Color::from_rgba(150, 30, 0, 255) }, edge);
            }
            if view.info == 1 {
                for (s, sub) in tab.model.subs.iter().enumerate() {
                    let value = joint_value(&view, tab.radius, sub);
                    let now = match sub.kind { 1 => format!(", now {:.0} deg", value.to_degrees()), 2 => format!(", now {value:.2}"), _ => String::new() };
                    let parent = sub.parent.map_or("root".into(), |p| format!("child of {p}"));
                    y = text(&format!("{s} {}: {parent}, {}{now}", sub.name, part_kind(sub)), 8.0, y, hue(s), edge);
                }
            }
            let m = &tab.model;
            let state = format!(
                "{}: {} polygons, {} vertices, {} parts, polygon chunk {} of 65536 bytes | {}{}{}{}{} | joints {}{}{}",
                m.name, m.polys.len(), m.verts.len(), m.subs.len(), m.pgon_bytes, MODES[view.mode],
                if view.reverse { ", REVERSED ORDER" } else { "" }, if view.depth { ", DEPTH BUFFER" } else { "" },
                if view.cull { "" } else { ", back faces shown" }, if view.blend { "" } else { ", opaque" },
                JOINTS[view.joints], if view.hold.is_some() { " (held)" } else { "" },
                if view.info > 0 { format!(" | overlay: {}", INFO[view.info]) } else { String::new() },
            );
            let state = match &hwtl {
                Some(_) if view.maps => format!("{state} | NewDark maps on, channel {}, green {} (not checked against the game)", CHANNELS[view.channel], if view.green_up { "up" } else { "down" }),
                Some(_) => format!("{state} | NewDark maps off"),
                None => state,
            };
            // upwards from the bottom edge, as many lines as it needs
            let rows = wrap(&state, edge - 16.0, 16.0).len() as f32;
            text(&state, 8.0, sh - 20.0 * rows + 10.0, if dark { SKYBLUE } else { Color::from_rgba(20, 30, 120, 255) }, edge);

            if view.panel {
                let px = sw - panel;
                draw_rectangle(px, BAR, panel, sh - BAR, Color::new(0.1, 0.1, 0.12, 0.88));
                label("click: choose a file   right click: automatic", px + 8.0, BAR + 20.0, 16.0, LIGHTGRAY);
                let dir = tab.path.parent().unwrap_or(Path::new(".")).to_path_buf();
                let mut reload = false;
                for i in 0..tab.slots.len() {
                    let top = BAR + 30.0 + 44.0 * i as f32;
                    let (mat, slot) = (&tab.model.materials[i], &tab.slots[i]);
                    let hover = mx > px && my >= top && my < top + 44.0;
                    if hover {
                        draw_rectangle(px, top, panel, 44.0, Color::new(1.0, 1.0, 1.0, 0.08));
                    }
                    match &slot.texture {
                        Some(t) => draw_texture_ex(t, px + 6.0, top + 4.0, WHITE, DrawTextureParams { dest_size: Some(vec2(36.0, 36.0)), ..Default::default() }),
                        None => draw_rectangle(px + 6.0, top + 4.0, 36.0, 36.0, if mat.kind == 1 { Color::from_hex(mat.argb & 0xFFFFFF) } else { MAGENTA }),
                    }
                    let opacity = if mat.trans > 0.0 && mat.trans < 1.0 { format!(", opacity {:.2}", mat.trans) } else { String::new() };
                    label(&format!("slot {} {}{opacity}", mat.slot, mat.name), px + 50.0, top + 18.0, 16.0, WHITE);
                    let file = slot.file.as_ref().map_or(String::new(), |f| format!("{} ", f.file_name().unwrap_or_default().to_string_lossy()));
                    label(&format!("{file}({})", slot.note), px + 50.0, top + 36.0, 13.0, if slot.texture.is_some() || mat.kind == 1 { LIGHTGRAY } else { ORANGE });
                    if hover && clicked {
                        if let Some(f) = pick_texture(&mat.name, &dir) {
                            tab.slots[i] = Slot::load(Some(f));
                            reload = true;
                        }
                    } else if hover && is_mouse_button_pressed(MouseButton::Right) {
                        tab.slots[i] = Slot::load(find_texture(&dir, &mat.name));
                        reload = true;
                    }
                }
                if reload && hwtl.is_some() {
                    tab.load_shading(); // the material file lies beside the texture
                }
            }
        }
        for msg in messages.iter().rev().take(4) {
            y = text(msg, 8.0, y, RED, edge);
        }
        if view.help || (tabs.is_empty() && !batch) {
            let lines: Vec<&str> = KEYS.lines().collect();
            let widest = lines.iter().map(|l| width(l, 16.0)).fold(1.0, f32::max);
            let size = (16.0 * ((sw - 60.0) / widest).min((sh - 120.0) / (22.0 * lines.len() as f32))).clamp(9.0, 16.0).floor();
            let (row, wide) = (size * 1.35, widest * size / 16.0 + 28.0);
            let (left, top) = ((sw - wide) / 2.0, (sh - row * lines.len() as f32) / 2.0);
            draw_rectangle(left, top - 50.0, wide, row * lines.len() as f32 + 66.0, Color::new(0.1, 0.1, 0.12, 0.92));
            label(if tabs.is_empty() { "Viewer2: drop a .bin here, or press ctrl+o" } else { "Viewer2 keys" }, left + 14.0, top - 22.0, size + 4.0, WHITE);
            for (i, line) in lines.iter().enumerate() {
                label(line, left + 14.0, top + 10.0 + row * i as f32, size, LIGHTGRAY);
            }
        }

        if pressed(KeyCode::P) && !batch {
            if let Some(tab) = tabs.get(active) {
                let name = |n: usize| tab.path.with_file_name(format!("{}_view{n:03}.png", stem(&tab.name())));
                // never over a picture of an earlier run
                while name(shots + 1).exists() {
                    shots += 1;
                }
                let out = name(shots + 1);
                messages.push(match grab().save(&out) {
                    Ok(()) => format!("saved {}", out.display()),
                    Err(e) => format!("{}: {e}", out.display()),
                });
            }
        }
        if batch {
            frame += 1;
            if let Some(out) = &job.shot {
                // the first frames of a new window can be empty
                if frame == 3 {
                    finish(grab().save(out).map_err(|e| format!("{}: {e}", out.display())), out);
                }
            } else if let Some(out) = &job.turntable {
                if frame > 2 {
                    frames.push(grab());
                }
                if frame == job.frames {
                    // the two skipped ones, now that the window is ready
                    frame = 0;
                    if frames.len() >= job.frames {
                        let mut all = frames.split_off(job.frames - 2);
                        all.append(&mut frames);
                        finish(write_turntable(out, all), out);
                    }
                }
            }
        }

        next_frame().await
    }
}
