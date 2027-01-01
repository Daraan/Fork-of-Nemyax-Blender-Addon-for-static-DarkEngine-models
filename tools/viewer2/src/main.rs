//! Viewer2: shows Dark Engine .bin models painted in file order, like View.exe and the engine.
//! Keys follow Looking Glass's View.exe where that makes sense. Use: docs/dev/viewer2.md.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod builder;
mod drag;

use macroquad::miniquad::{BlendFactor, BlendState, BlendValue, Equation};
use macroquad::prelude::*;
use std::f32::consts::{PI, TAU};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use viewer2::matdoc::{self, Side};
use viewer2::mtl::Mtl;
use viewer2::{Model, SubObject, LIMIT, NAME_MAX};

const USAGE: &str = "\
viewer2 [options] MODEL.bin [MORE.bin ...]

View:
  --heading DEG  --pitch DEG  --bank DEG   turn the model (start: heading 67.5)
  --zoom F                                 1 = 90 degrees wide
  --move X,Y,Z                             move the model, in model radii (x away, y left, z up)
  --mode textured|solid|sub|material|wire|joint  what the polygons show
  --highlight part=N|joint=N|slot=N        outline sub-object N, all that move with joint N, or all polygons of
                                           material slot N, and dim the rest
  --info 0..4                              overlay: 1 parts and joints, 2 vhots, 3 normals, 4 bounds
  --joints off|file|fixed                  swing the joints
  --joint-pos T                            hold the joints at T (0..1) of their range in the file
  --light HEADING,PITCH  --diffuse F  --fullbright
  --reverse                                paint in reversed order
  --depth                                  use a depth buffer, as the game does for an ordinary object
  --no-cull                                also paint polygons that face away
  --opaque                                 do not blend translucent materials
  --back R,G,B                             background, 0..255
  --size WxH                               window size
Textures:
  --texture NAME=FILE                      use FILE for the material NAME (repeatable)
  --no-dialog                              never ask for a missing texture
NewDark 1.29 material files (optional, not checked against the game):
  --hwtl                                   NewDark rendering: draw the materials of NAME.mtl beside each texture
                                           (in the window: key n, at any time)
  --channel final|normal|specular|gloss|glow|height|reflection   show one input of that shading
  --env FILE                               the surroundings for reflections: a cube map (dds) or a picture
                                           (else the only picture in tex/envmaps above the model, else a plain sky)
  --mtl-green up|down                      which way green points in a normal map (up)
  --builder NAME                           the material builder for the texture NAME, with NewDark rendering
                                           (for pictures with --ui)
Output (the program ends afterwards):
  --shot OUT.png                           one picture of the first model
  --turntable OUT.gif|OUT.mp4              the model turning once (mp4 needs ffmpeg)
  --frames N                               frames of the turntable (48)
  -V, --version                            print the version and the commit it was built from
  --ui                                     with tabs, side panel and hint line, as in the window
  --edit                                   edit mode: rename textures, change .mtl numbers and maps (key F6)
  --level minimal|normal|detail            how much the window shows (normal; needs --ui)
  --panel  --keys                          with the texture list open (needs --ui), the key list
Windows:
  --background                             open behind the other windows and leave the keyboard where it is
                                           (--shot and --turntable always do); only on Windows
  --swing DEG                              turn left and right by DEG and back, not a full circle
  --tilt DEG                               also nod up and down by DEG during the turn (shows top and underside)
  --tumble N                               also turn N full times over the second axis (pitch)
  --fps N                                  speed of the turntable (15)
                                           OUT without .gif / .mp4 = a folder of PNG frames, for
                                           tools/docs_media/encode_clip.py (mp4 by Blender, no ffmpeg)
";

const KEYS: &str = "\
View
arrows, i j k l   turn, or drag with the mouse
u o               bank
w s  a d  q e     move closer and away, sideways, up and down
+ -  z Z          zoom, or turn the wheel
c                 reset the view
b v               background colour
p                 screenshot beside the model
What is shown
m                 textured, colour per polygon, part, material, wireframe, colour per joint
y                 overlay: parts and joints, vhots, normals, bounds
x                 joints: off, range in the file, fixed test range
X                 hold the joints, or let go
` or r            reverse the painting order
0                 depth buffer on or off
g                 paint back faces too
space             blend translucent materials
Light
1 2               ambient light less, more
3 4               light heading
5 6               light pitch
7                 full bright on or off
NewDark materials (.mtl)
n                 NewDark rendering on or off
F2                show the next input of the rendering alone
F3                green in a normal map points up or down
Panel and files
F4                side panel on or off
F7                advanced: more numbers and settings in the panel
t                 texture list
F6                edit mode: rename textures, change .mtl numbers and maps
ctrl+s            save the changes, after a question
F5                read the shown model, its textures and .mtl files again
ctrl+o            open; or drop .bin files on the window
ctrl+w            close the shown model
h, tab            next model
F1                this list
esc               close this list, dismiss errors, close the builder, then quit
Texture list by mouse
click             choose another file
shift+click       keep the highlight
right-click       back to the automatic file
edit              the material builder, on the .mtl line (ctrl+z there: undo)
arrow             the .mtl in your own editor
drop              a picture onto a texture or a map, a .mtl onto its texture";

const MODES: [&str; 6] = ["textured", "solid", "sub", "material", "wire", "joint"];
const INFO: [&str; 5] = ["", "parts and joints", "vhots", "corner normals", "bounds"];
const JOINTS: [&str; 3] = ["off", "file", "fixed"];
const CHANNELS: [&str; 7] = ["final", "normal", "specular", "gloss", "glow", "height", "reflection"];
/// NewDark takes the first of these that exists (modders_notes); jpg is ours.
/// What b and v cycle through.
const BACKGROUNDS: [(&str, Color); 6] = [
    ("sage", rgb(187, 205, 203)), ("dark", rgb(30, 30, 34)), ("black", BLACK), ("white", WHITE), ("blue", rgb(40, 70, 120)), ("magenta", rgb(255, 0, 255)),
];
const EXTENSIONS: [&str; 8] = ["dds", "png", "tga", "bmp", "pcx", "gif", "jpg", "jpeg"];
const LEVELS: [&str; 3] = ["minimal", "normal", "detail"];
const VERSION: &str = concat!("viewer2 ", env!("CARGO_PKG_VERSION"), " (", env!("VIEWER2_COMMIT"), ")");
/// A .mtl file or include of this size is not read.
const MTL_LIMIT: usize = 1 << 20;
const TOO_BIG: &str = "not read, 1 MB or more";
/// The numbers edit mode can change, with their ranges, in the order of `field`.
const FIELDS: [(&str, f32, f32); 16] = [
    ("normal", 0.0, 1.0), ("specular", 0.0, 1.0), ("specular factor", 0.0, 1.0), ("metal", 0.0, 1.0), ("gloss", 0.0, 1.0),
    ("gloss factor", 0.0, 1.0), ("illumination", 0.0, 1.0), ("illum. factor", 0.0, 1.0), ("diffuse", 0.0, 2.0),
    ("diffuse factor", 0.0, 1.0), ("height scale", -1.0, 1.0), ("height centre", 0.0, 1.0),
    ("reflection", 0.0, 1.0), ("refl. factor", 0.0, 1.0), ("incidence", 0.0, 1.0), ("refl. blur", 0.0, 1.0),
];
const BAR: f32 = 24.0;
const HINT: f32 = 22.0;

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0)
}
// on PANEL_BG all of these are above 4.5:1
const INK: Color = rgb(236, 236, 240);
const DIM: Color = rgb(174, 174, 186);
const WARN: Color = rgb(255, 170, 60);
const ACCENT: Color = rgb(120, 205, 255);
const PANEL_BG: Color = rgb(30, 30, 34);
const BAR_BG: Color = rgb(40, 40, 46);
const CHIP: Color = rgb(64, 64, 74);
const CHIP_ON: Color = rgb(90, 90, 110);
const RED_FILL: Color = rgb(175, 20, 20);
const WARM_FILL: Color = rgb(150, 80, 0);
const GREEN_FILL: Color = rgb(30, 110, 70);

/// Moves boxes up or down until none covers another, keeping them between `ceiling` and `floor` where they fit.
fn stack(boxes: &mut [Rect], ceiling: f32, floor: f32) {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[a].y.total_cmp(&boxes[b].y));
    for n in 0..order.len() {
        let mine = boxes[order[n]];
        // the first free place going down, else going up
        let free = |down: bool| {
            let mut r = mine;
            while let Some(o) = order[..n].iter().map(|&i| boxes[i]).find(|o| r.x < o.right() && o.x < r.right() && r.y < o.bottom() && o.y < r.bottom()) {
                r.y = if down { o.bottom() + 1.0 } else { o.y - r.h - 1.0 };
            }
            r
        };
        let below = free(true);
        boxes[order[n]] = if below.bottom() <= floor { below } else { Some(free(false)).filter(|r| r.y >= ceiling).unwrap_or(below) };
    }
}

/// Side panel sections; the first three are open unless closed by hand.
const MODEL: usize = 0;
const VIEW: usize = 1;
const WARNINGS: usize = 2;
const PARTS: usize = 3;
const TEXTURES: usize = 4;

struct Slot {
    file: Option<PathBuf>,
    texture: Option<Texture2D>,
    note: String,
    replaced: bool, // by hand, for this session
    soft: bool,     // the picture has half-transparent pixels, not only holes
    holes: bool,    // it has pixels that do not show
    solid: Option<Texture2D>, // a DXT1 picture with holes: the same without them
}

/// A texture's NewDark material file and its maps. Its new text is `base` with the side panel's numbers and maps.
#[derive(Clone)]
struct Shading {
    file: PathBuf,
    text: Option<String>, // as on disk, "" for a file not there yet; None: cannot be edited
    base: String,         // the text as on disk, or as the builder left it
    exists: bool,
    disk: Mtl,  // as the file says
    saved: Mtl, // as `base` says
    mtl: Mtl,
    shown: Option<Mtl>, // the builder's "other renderers": drawn instead of `mtl`
    dirty: bool,        // saving would change the file
    maps: [Option<(Texture2D, PathBuf)>; 3], // as MAPS
    bring: Vec<(PathBuf, Vec<u8>, PathBuf)>, // pictures from elsewhere that saving puts beside the file; and from where
    relief: bool, // the normal map carries a height in its alpha
    notes: Vec<String>,
}

fn field(m: &mut Mtl, k: usize) -> &mut f32 {
    match k {
        0 => &mut m.normal,
        1..=3 => &mut m.specular[k - 1],
        4 | 5 => &mut m.gloss[k - 4],
        6 | 7 => &mut m.illumination[k - 6],
        8 | 9 => &mut m.diffuse[k - 8],
        10 | 11 => &mut m.height[k - 10],
        _ => &mut m.environment[k - 12],
    }
}

/// The map of row `k` of `MAPS`, as the .mtl names it.
fn named_map(m: &mut Mtl, k: usize) -> &mut Option<String> {
    match k {
        0 => &mut m.normal_map,
        1 => &mut m.specular_map,
        _ => &mut m.environment_map,
    }
}

/// The name of that map as it is drawn: a reflection can also come from an older `env_map` line.
fn map_name(m: &Mtl, k: usize) -> Option<String> {
    [&m.normal_map, &m.specular_map, &m.reflection().2.cloned()][k].clone()
}

fn number(v: f32) -> String {
    format!("{}", (v * 1000.0).round() / 1000.0)
}

/// What `text`, the content of `file`, says; includes are read from its folder.
fn read_mtl(file: &Path, text: &str, hwtl: bool) -> Mtl {
    let home = file.parent().unwrap_or(Path::new("."));
    let mut big = Vec::new();
    let mut mtl = Mtl::parse_for(text, &mut |name| {
        let other = std::fs::read(include_beside(home, name)).ok()?;
        if other.len() >= MTL_LIMIT {
            big.push(format!("include {name}: {TOO_BIG}"));
            return None;
        }
        Some(String::from_utf8_lossy(&other).into_owned())
    }, hwtl);
    mtl.notes.extend(big);
    mtl
}

/// The file an `include` line names. A path in the name is not followed.
fn include_beside(home: &Path, name: &str) -> PathBuf {
    any_case(home, name.rsplit(['/', '\\', ':']).next().unwrap_or(name))
}

/// The folder a new map name gets: as the file writes it already, else as the add-on does.
fn map_folder(sh: &Shading) -> String {
    let home = sh.file.parent().unwrap_or(Path::new("."));
    [&sh.mtl.normal_map, &sh.mtl.specular_map].into_iter().flatten().find_map(|m| Some(m.rsplit_once(['/', '\\'])?.0.to_string()))
        .unwrap_or_else(|| if file_name(home).eq_ignore_ascii_case("txt") { "obj/txt" } else { "obj/txt16" }.into())
}

impl Shading {
    /// The file alone; the maps are loaded separately.
    fn read(file: PathBuf) -> Shading {
        let (mtl, text, extra) = match std::fs::read(&file) {
            Ok(data) if data.len() < MTL_LIMIT => {
                let mtl = read_mtl(&file, &String::from_utf8_lossy(&data), true);
                // writing back keeps the bytes only of a file that is UTF-8
                let text = String::from_utf8(data).ok();
                let extra = text.is_none().then(|| "not UTF-8: cannot be edited".to_string());
                (mtl, text, extra)
            }
            Ok(_) => (Mtl::default(), None, Some(TOO_BIG.to_string())),
            Err(e) => (Mtl::default(), None, Some(format!("cannot read: {e}"))),
        };
        let notes = mtl.notes.iter().cloned().chain(extra).collect();
        let base = text.clone().unwrap_or_default();
        Shading { file, text, base, exists: true, disk: mtl.clone(), saved: mtl.clone(), mtl, shown: None, dirty: false, maps: [None, None, None], bring: Vec::new(), relief: false, notes }
    }

    /// A material file that only saving will create.
    fn new(file: PathBuf) -> Shading {
        let (mtl, saved, disk) = (Mtl::default(), Mtl::default(), Mtl::default());
        Shading { file, text: Some(String::new()), base: String::new(), exists: false, disk, saved, mtl, shown: None, dirty: false, maps: [None, None, None], bring: Vec::new(), relief: false, notes: Vec::new() }
    }

    /// The text that saving writes.
    fn out(&self) -> String {
        self.mtl.update(&self.base, &self.saved)
    }

    /// What the model is drawn with.
    fn drawn(&self) -> &Mtl {
        self.shown.as_ref().unwrap_or(&self.mtl)
    }

    fn changes(&self) -> Vec<String> {
        let (disk, out) = (self.text.as_deref().unwrap_or_default(), self.out());
        // more than numbers and map names, so the builder's doing: line by line
        if self.mtl.update(disk, &self.disk) != out {
            return matdoc::diff(disk, &out);
        }
        let (mut now, mut was) = (self.mtl.clone(), self.disk.clone());
        let numbers = FIELDS.iter().enumerate().map(|(k, f)| (f.0, *field(&mut was, k), *field(&mut now, k)));
        let numbers = numbers.filter(|(_, was, now)| was != now).map(|(name, was, now)| format!("{name} {} -> {}", number(was), number(now)));
        let leaf = |m: &Option<String>| m.as_deref().map_or("none".to_string(), |m| m.rsplit(['/', '\\']).next().unwrap_or(m).to_string());
        let (mut m, mut old) = (self.mtl.clone(), self.disk.clone());
        let mut maps: Vec<String> = Vec::new();
        for (k, name) in MAPS.iter().enumerate() {
            let (was, now) = (named_map(&mut old, k), named_map(&mut m, k));
            if was != now {
                maps.push(format!("{name} map {} -> {}", leaf(was), leaf(now)));
            }
        }
        maps.into_iter().chain(numbers).collect()
    }

    fn touch(&mut self) {
        self.dirty = self.text.as_ref().is_some_and(|t| self.out() != *t);
    }
}

/// A map's texture, and whether its alpha is more than opaque.
fn load_map(file: &Path) -> Result<(Texture2D, bool), String> {
    let img = read_image(file)?;
    if img.width() == 0 || img.width() > 16384 || img.height() > 16384 {
        return Err(format!("{}x{} is too large", img.width(), img.height()));
    }
    Ok((model_texture(&img, &smaller_copies(file, &img, false)), img.pixels().any(|p| p[3] != 255)))
}

/// A picture for reflections: a cube map is its six sides (X+ X- Y+ Y- Z+ Z-) below each other, as `image_dds`
/// gives them. Made smaller to 256 pixels a side, the game's own size (`env_size`): blurring samples it.
fn load_env(file: &Path) -> Result<Texture2D, String> {
    let img = read_image(file)?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err("empty picture".into());
    }
    // a cube map is six squares high
    if w > 16384 || (h > 16384 && h != 6 * w) {
        return Err(format!("{w}x{h} is too large"));
    }
    let to = if h == 6 * w { 256 } else { 1024 * w / w.max(h) }.clamp(1, w);
    Ok(texture_from(&if to < w { image::imageops::thumbnail(&img, to, (h as u64 * to as u64 / w as u64).max(1) as u32) } else { img }))
}

fn is_cube(t: &Texture2D) -> bool {
    t.height() == 6.0 * t.width()
}

/// The stand-in for the place the object stands in: a cube map with a plain sky and floor.
fn plain_sky() -> Texture2D {
    texture_from(&image::RgbaImage::from_fn(64, 384, |x, y| {
        let (s, t) = ((x as f32 + 0.5) / 32.0 - 1.0, ((y % 64) as f32 + 0.5) / 32.0 - 1.0);
        let up = match y / 64 { 2 => 1.0, 3 => -1.0, _ => -t } / (1.0 + s * s + t * t).sqrt();
        let (near, far) = if up > 0.0 { ([205.0, 214.0, 220.0], [85.0, 125.0, 175.0]) } else { ([120.0, 108.0, 95.0], [60.0, 54.0, 48.0f32]) };
        let c = |k: usize| (near[k] + (far[k] - near[k]) * up.abs()) as u8;
        image::Rgba([c(0), c(1), c(2), 255])
    }))
}

/// tex/envmaps beside the model or up to three folders above. The name is only NewDark's example, not a rule.
fn env_folder(dir: &Path) -> Option<PathBuf> {
    let dir = std::path::absolute(if dir.as_os_str().is_empty() { Path::new(".") } else { dir }).ok()?;
    dir.ancestors().take(4).map(|a| any_case(&any_case(a, "tex"), "envmaps")).find(|p| p.is_dir())
}

/// The picture in `folder` if there is just one, else how many there are.
fn only_picture(folder: &Path) -> Result<PathBuf, usize> {
    let mut names: Vec<String> = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|f| f.path())
        .filter(|f| f.is_file() && EXTENSIONS.contains(&extension(f).as_str())).map(|f| stem(&f.to_string_lossy())).collect();
    names.sort();
    names.dedup(); // one name with two extensions is one picture
    match names.as_slice() {
        [one] => find_in(folder, &format!("{one}.dds"), &EXTENSIONS).ok_or(0),
        _ => Err(names.len()),
    }
}

/// NAME.mtl in `folder` for a material name. The name comes from the .bin: a path in it is not followed.
fn mtl_beside(folder: &Path, name: &str) -> Option<PathBuf> {
    let leaf = name.rsplit(['/', '\\', ':']).next().filter(|l| !l.is_empty() && *l != "." && *l != "..")?;
    Some(folder.join(leaf).with_extension("mtl"))
}

/// One file that saving writes.
struct Pending {
    path: PathBuf,
    bytes: Vec<u8>,
    expect: Option<Vec<u8>>, // what must still be there
    slot: Option<usize>,     // None: the model
    copy: bool,              // a map that comes with the slot's .mtl
}

/// `path` + suffix, then suffix1, suffix2...: the first that does not exist.
fn free_name(path: &Path, suffix: &str) -> PathBuf {
    let with = |n: usize| PathBuf::from(format!("{}{suffix}{}", path.display(), if n == 0 { String::new() } else { n.to_string() }));
    (0..).map(with).find(|p| !p.exists()).unwrap()
}

/// Writes through a temporary file beside the target; an existing target is copied to .bak first.
fn apply(w: &Pending) -> Result<(), String> {
    let e = |x: std::io::Error| format!("{}: {x}", w.path.display());
    if let Some(expect) = &w.expect {
        if &std::fs::read(&w.path).map_err(e)? != expect {
            return Err(format!("{}: changed on disk since it was read; not written", w.path.display()));
        }
    }
    let new_file = |path: &Path, bytes: &[u8]| std::fs::File::create_new(path).and_then(|mut f| {
        f.write_all(bytes)?;
        f.sync_all()
    });
    if w.path.exists() {
        new_file(&free_name(&w.path, ".bak"), &std::fs::read(&w.path).map_err(e)?).map_err(e)?;
    }
    let temp = free_name(&w.path, ".tmp");
    // a virus scanner or indexer briefly holding the target makes Windows deny the rename; read-only stays denied
    let rename = || {
        for ms in [100, 200, 400, 800] {
            match std::fs::rename(&temp, &w.path) {
                Err(x) if x.kind() == std::io::ErrorKind::PermissionDenied => std::thread::sleep(std::time::Duration::from_millis(ms)),
                done => return done,
            }
        }
        std::fs::rename(&temp, &w.path)
    };
    new_file(&temp, &w.bytes).and_then(|()| rename()).map_err(|x| {
        let _ = std::fs::remove_file(&temp);
        e(x)
    })
}

/// The optional NewDark 1.29 shading (--hwtl): one program without and one with a depth test.
struct Hwtl {
    paint: Material,
    depth: Material,
    flat: Texture2D,
    white: Texture2D,
    sky: Texture2D,
}

/// What is highlighted: one sub-object, or every part that moves with a joint id.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Pick {
    Part(usize),
    Joint(i32),
    /// the polygons of a material, by its slot number
    Slot(u16),
}

impl Pick {
    fn parse(s: &str) -> Option<Pick> {
        match s.split_once('=')? {
            ("part", n) => n.parse().ok().map(Pick::Part),
            ("joint", n) => n.parse().ok().map(Pick::Joint),
            ("slot", n) => n.parse().ok().map(Pick::Slot),
            _ => None,
        }
    }

    /// Whether a polygon of sub-object `s` with this slot number belongs to it. A fixed part has no joint.
    fn holds(self, s: usize, sub: Option<&SubObject>, slot: u16) -> bool {
        match self {
            Pick::Part(p) => p == s,
            Pick::Joint(j) => sub.is_some_and(|sub| sub.kind != 0 && sub.joint == j),
            Pick::Slot(n) => n == slot,
        }
    }

    fn text(self, model: &Model) -> String {
        match self {
            Pick::Part(p) => format!("part {p}"),
            Pick::Joint(j) => format!("joint {j} ({})", dromed_joint(j)),
            Pick::Slot(n) => format!("slot {n}{}", model.materials.iter().find(|m| m.slot as u16 == n).map_or(String::new(), |m| format!(", {}", m.name))),
        }
    }
}

/// The colour of a part in the mode: by joint id (fixed parts grey), else by part.
fn part_colour(model: &Model, s: usize, mode: usize) -> Color {
    match model.subs.get(s) {
        _ if mode != 5 => hue(s),
        Some(sub) if sub.kind != 0 => hue(sub.joint as usize),
        _ => GRAY,
    }
}

struct Tab {
    path: PathBuf,
    model: Model,
    data: Vec<u8>, // the file's bytes, with the renames of edit mode
    disk: Vec<u8>, // the file's bytes as read or last saved
    slots: Vec<Slot>, // one per material record
    shading: Vec<Option<Shading>>, // one per material record, with --hwtl
    over: Vec<[Option<PathBuf>; 4]>, // chosen by hand: .mtl, then as MAPS
    around: Option<(Texture2D, PathBuf)>, // the surroundings for reflections; None: the built-in sky
    around_chosen: bool, // by hand or --env, not found
    around_several: bool, // more than one could be meant, so none was taken
    around_error: Option<String>,
    expanded: Vec<bool>, // texture rows showing their material
    radius: f32,
    /// what the view turns around: the middle of the bounding box if that is not the origin
    pivot: Vec3,
    pick: Option<Pick>, // highlighted until clicked again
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
    panel: bool, // --panel: open the texture list at start
    level: usize,
    help: bool,
    maps: bool,
    edit: bool,
    channel: usize,
    green_up: bool,
}

impl View {
    /// Turns what is seen, whatever side faces the viewer: `side` around the model's own upright axis, `tip` towards
    /// the viewer's top or bottom.
    fn drag(&mut self, side: f32, tip: f32) {
        let m = Mat3::from_rotation_y(tip) * self.turned() * Mat3::from_rotation_z(side);
        self.pitch = (-m.x_axis.z).clamp(-1.0, 1.0).asin();
        // looking along the axis, heading and bank turn the same way: all of it is heading
        (self.heading, self.bank) = if m.x_axis.z.abs() > 0.99999 {
            ((-m.y_axis.x).atan2(m.y_axis.y), 0.0)
        } else {
            (m.x_axis.y.atan2(m.x_axis.x), m.y_axis.z.atan2(m.z_axis.z))
        };
    }

    fn turned(&self) -> Mat3 {
        Mat3::from_rotation_z(self.heading) * Mat3::from_rotation_y(self.pitch) * Mat3::from_rotation_x(self.bank)
    }
}

impl Default for View {
    fn default() -> View {
        View {
            heading: 67.5f32.to_radians(), pitch: 0.0, bank: 0.0, offset: Vec3::ZERO, zoom: 1.0, mode: 0, info: 0,
            joints: 0, phase: -PI / 2.0, hold: None, light: (135f32.to_radians(), 45f32.to_radians()), diffuse: 0.5,
            fullbright: false, reverse: false, depth: false, cull: true, blend: true,
            back: BACKGROUNDS[0].1, panel: false, level: 1, help: false, maps: false, edit: false, channel: 0, green_up: true,
        }
    }
}

#[derive(Default)]
struct Job {
    files: Vec<PathBuf>,
    textures: Vec<(String, PathBuf)>,
    env: Option<PathBuf>,
    dialog: bool,
    ui: bool,
    hwtl: bool,
    materials: bool, // read the .mtl files; not for a plain picture
    shot: Option<PathBuf>,
    turntable: Option<PathBuf>,
    frames: usize,
    swing: Option<f32>,
    tilt: f32,
    tumble: f32,
    fps: f32,
    pick: Option<Pick>,
    builder: Option<String>, // the texture whose material builder is open at the start
}

fn stem(name: &str) -> String {
    // names in the game's files may hold a Windows path
    let last = name.rsplit(['/', '\\']).next().unwrap_or(name);
    Path::new(last).file_stem().unwrap_or_default().to_string_lossy().to_lowercase()
}

/// The texture file for a material name: txt16, txt, then the model's own folder; by NewDark's extension order.
fn find_texture(dir: &Path, name: &str) -> Option<PathBuf> {
    folders(dir).iter().find_map(|folder| find_in(folder, name, &EXTENSIONS))
}

fn folders(dir: &Path) -> [PathBuf; 3] {
    [any_case(dir, "txt16"), any_case(dir, "txt"), dir.to_path_buf()]
}

/// `name` in `folder` as the disk spells it: game files come from Windows, where `TXT16` is `txt16`.
fn any_case(folder: &Path, name: &str) -> PathBuf {
    let exact = folder.join(name);
    if cfg!(windows) || exact.exists() {
        return exact;
    }
    let spelled = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path());
    spelled.filter(|p| file_name(p).eq_ignore_ascii_case(name)).min().unwrap_or(exact)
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
            if w > 16384 || h > 16384 {
                return Err(e(&"picture size not usable")); // before the header's size takes memory
            }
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
                    px[3] = if i == 0 { 0 } else { 255 }; // a hole in the game, as in a gif; not in a png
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
        "gif" => {
            // not through `image`: it gives no palette numbers, and 0 is a hole in the game
            let mut options = gif::DecodeOptions::new();
            options.set_color_output(gif::ColorOutput::Indexed);
            let mut r = options.read_info(std::io::BufReader::new(std::fs::File::open(path).map_err(|x| e(&x))?)).map_err(|x| e(&x))?;
            let (w, h) = (r.width() as u32, r.height() as u32);
            if w > 16384 || h > 16384 {
                return Err(e(&"picture size not usable"));
            }
            let all = r.global_palette().map(<[u8]>::to_vec);
            let frame = r.read_next_frame().map_err(|x| e(&x))?.ok_or_else(|| e(&"empty picture"))?;
            let palette = frame.palette.as_ref().or(all.as_ref()).ok_or_else(|| e(&"no palette"))?;
            let mut img = image::RgbaImage::new(w, h);
            for (k, &i) in frame.buffer.iter().enumerate() {
                let (x, y) = (frame.left as u32 + k as u32 % frame.width as u32, frame.top as u32 + k as u32 / frame.width as u32);
                if let (Some(px), Some(c)) = (img.get_pixel_mut_checked(x, y), palette.get(3 * i as usize..3 * i as usize + 3)) {
                    *px = image::Rgba([c[0], c[1], c[2], if i == 0 || frame.transparent == Some(i) { 0 } else { 255 }]);
                }
            }
            Ok(img)
        }
        _ => Ok(image::open(path).map_err(|x| e(&x))?.to_rgba8()),
    }
}

/// The smaller copies of a picture for distance, without the picture itself. A .dds brings its own; for other
/// pictures the game makes them. A DXT .dds without any stays without (NewDark's modders_notes.txt).
fn smaller_copies(path: &Path, picture: &image::RgbaImage, cut: bool) -> Vec<image::RgbaImage> {
    if extension(path) == "dds" {
        let Some(dds) = std::fs::File::open(path).ok().and_then(|f| image_dds::ddsfile::Dds::read(f).ok()) else { return Vec::new() };
        let levels = dds.get_num_mipmap_levels().min(16);
        if levels > 1 {
            let (w, h) = picture.dimensions();
            return (1..levels)
                .map_while(|n| image_dds::image_from_dds(&dds, n).ok().filter(|m| m.dimensions() == ((w >> n).max(1), (h >> n).max(1))))
                .collect();
        }
        if image_dds::dds_image_format(&dds).is_ok_and(|f| format!("{f:?}").starts_with("BC")) {
            return Vec::new(); // BC1 to BC7: the compressed ones
        }
    }
    viewer2::mip_chain(picture, cut)
}

/// A texture of a model, with its smaller copies, sampled as the game is set up (trilinear, 16x anisotropic).
fn model_texture(picture: &image::RgbaImage, copies: &[image::RgbaImage]) -> Texture2D {
    let t = texture_from(picture);
    add_copies(&t, copies);
    t
}

/// Straight to OpenGL: miniquad 0.4.11 gives every level it uploads the size of the first.
#[allow(irrefutable_let_patterns)] // on Apple there is a second kind of id
fn add_copies(t: &Texture2D, copies: &[image::RgbaImage]) {
    use miniquad::gl::*;
    const BINDING_2D: u32 = 0x8069;
    const MAX_ANISOTROPY: u32 = 0x84FE; // EXT_texture_filter_anisotropic
    let ctx = unsafe { get_internal_gl() }.quad_context;
    let miniquad::RawId::OpenGl(id) = (unsafe { ctx.texture_raw_id(t.raw_miniquad_id()) }) else { return };
    unsafe {
        let mut bound = 0;
        glGetIntegerv(BINDING_2D, &mut bound);
        glBindTexture(GL_TEXTURE_2D, id);
        for (n, copy) in copies.iter().enumerate() {
            let (w, h) = (copy.width() as i32, copy.height() as i32);
            // the unsized GL_RGBA, as miniquad made the first level: with another the driver ignores them all
            glTexImage2D(GL_TEXTURE_2D, n as i32 + 1, GL_RGBA as i32, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, copy.as_raw().as_ptr().cast());
        }
        // also with none: else a filter that wants copies reads the texture as black
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, copies.len() as i32);
        glTexParameterf(GL_TEXTURE_2D, MAX_ANISOTROPY, 16.0);
        glBindTexture(GL_TEXTURE_2D, bound as u32);
    }
}

fn texture_from(img: &image::RgbaImage) -> Texture2D {
    let t = Texture2D::from_rgba8(img.width() as u16, img.height() as u16, img.as_raw());
    // model UVs tile
    unsafe { get_internal_gl() }.quad_context.texture_set_wrap(t.raw_miniquad_id(), miniquad::TextureWrap::Repeat, miniquad::TextureWrap::Repeat);
    t
}

fn is_dxt1(path: &Path) -> bool {
    let mut head = [0; 88];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && head.starts_with(b"DDS ") && head.ends_with(b"DXT1")
}

impl Slot {
    fn load(file: Option<PathBuf>) -> Slot {
        let Some(path) = file else { return Slot { file: None, texture: None, note: "no file found".into(), replaced: false, soft: false, holes: false, solid: None } };
        match read_image(&path) {
            Ok(mut img) if img.width() > 0 && img.width() <= 16384 && img.height() > 0 && img.height() <= 16384 => {
                let mut copies = smaller_copies(&path, &img, true);
                let mut slot = Slot {
                    note: format!("{}x{}", img.width(), img.height()), texture: Some(model_texture(&img, &copies)), replaced: false, solid: None,
                    soft: img.pixels().any(|p| (1..255).contains(&p[3])), holes: img.pixels().any(|p| p[3] < 255),
                    file: None,
                };
                if slot.holes && is_dxt1(&path) {
                    img.pixels_mut().for_each(|p| p[3] = 255);
                    copies.iter_mut().flat_map(|c| c.pixels_mut()).for_each(|p| p[3] = 255);
                    slot.solid = Some(model_texture(&img, &copies));
                    slot.note += ", DXT1: holes only with force_alpha_key";
                }
                Slot { file: Some(path), ..slot }
            }
            Ok(_) => Slot { file: Some(path), texture: None, note: "picture size not usable".into(), replaced: false, soft: false, holes: false, solid: None },
            Err(e) => Slot { file: Some(path), texture: None, note: format!("cannot read: {e}"), replaced: false, soft: false, holes: false, solid: None },
        }
    }
}

/// A file dialog for these extensions. Linux compares them with the file name letter by letter.
/// `wanted`, the file it looks for or "", is filled in; a path in the name is not followed.
fn file_dialog(what: &str, extensions: &[&str], wanted: &str) -> rfd::FileDialog {
    let upper = extensions.iter().map(|e| e.to_uppercase()).filter(|_| cfg!(target_os = "linux"));
    let all: Vec<String> = extensions.iter().map(|e| e.to_string()).chain(upper).collect();
    let dialog = rfd::FileDialog::new().add_filter(what, &all);
    match wanted.rsplit(['/', '\\']).next() {
        Some(name) if !name.is_empty() => dialog.set_file_name(name),
        _ => dialog,
    }
}

fn pick_picture(title: String, wanted: &str, near: &Path) -> Option<PathBuf> {
    let file = file_dialog("Pictures", &EXTENSIONS, wanted).set_title(title).set_directory(near).pick_file()?;
    if let (Some(folder), Ok(mut chosen)) = (file.parent(), CHOSEN.lock()) {
        if !chosen.iter().any(|c| c == folder) {
            chosen.push(folder.to_path_buf());
        }
    }
    Some(file)
}

/// The folders pictures were chosen from in this run. A model opened later looks there before it asks:
/// each dialog takes Windows 0.2 to 0.5 s to show (docs/dev/viewer2.md, "Speed").
static CHOSEN: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

fn find_chosen(name: &str) -> Option<PathBuf> {
    CHOSEN.lock().ok()?.iter().find_map(|folder| find_texture(folder, name))
}

impl Tab {
    fn open(path: &Path, job: &Job) -> Result<Tab, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let model = Model::read(&data).map_err(|e| format!("{}: {e}", path.display()))?;
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let mut slots: Vec<Slot> = model.materials.iter().map(|m| {
            if m.kind != 0 {
                return Slot { file: None, texture: None, note: "colour".into(), replaced: false, soft: false, holes: false, solid: None };
            }
            let given = job.textures.iter().find(|(n, _)| stem(n) == stem(&m.name)).map(|(_, f)| f.clone());
            Slot::load(given.or_else(|| find_texture(&dir, &m.name)).or_else(|| find_chosen(&m.name)))
        }).collect();
        // like View.exe: ask for what was not found. Cancel leaves this one texture out, the next is asked for.
        for i in 0..slots.len() {
            if job.dialog && model.materials[i].kind == 0 && slots[i].file.is_none() {
                let name = &model.materials[i].name;
                match pick_picture(format!("{}: texture \"{name}\" not found (Cancel: placeholder)", file_name(path)), name, &dir) {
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
                    None => {}
                }
            }
        }
        let radius = if model.radius.is_finite() && model.radius > 1e-6 { model.radius } else {
            model.verts.iter().map(|v| v.length()).filter(|l| l.is_finite()).fold(1e-3, f32::max)
        };
        let n = slots.len();
        let middle = (model.bbox[0] + model.bbox[1]) / 2.0;
        // under 1% of the radius is rounding: such a model turns around its origin, as in View.exe
        let pivot = if middle.is_finite() && middle.length() > 0.01 * radius { middle } else { Vec3::ZERO };
        let mut tab = Tab {
            path: path.to_path_buf(), model, disk: data.clone(), data, slots, shading: Vec::new(),
            over: vec![Default::default(); n], expanded: vec![false; n], radius, pivot, pick: None,
            around: None, around_chosen: false, around_several: false, around_error: None,
        };
        if job.materials {
            tab.set_around(job.env.clone());
        }
        tab.load_shading(); // always: the game reads its alpha lines without HWTL too
        tab.report(job.materials);
        Ok(tab)
    }

    /// Reads NAME.mtl for every texture and loads the maps it names. Maps are looked up by base name in
    /// the material file's folder and the model's texture folders: a path in the file is not followed.
    fn load_shading(&mut self) {
        self.shading.resize_with(self.slots.len(), || None);
        for i in 0..self.slots.len() {
            self.load_slot(i);
        }
    }

    /// What slot `i`'s `.mtl` forces: `force_alpha_key`, `force_full_alpha`. Both: the second wins (seen in the game).
    fn forced(&self, i: usize) -> (bool, bool) {
        self.shading.get(i).and_then(Option::as_ref).map_or((false, false), |s| (s.drawn().force_alpha_key, s.drawn().force_full_alpha))
    }

    /// Slot `i`'s `.mtl` turns the smaller copies for distance off.
    fn no_mipmap(&self, i: usize) -> bool {
        self.shading.get(i).and_then(Option::as_ref).is_some_and(|s| s.drawn().no_mipmap)
    }

    /// Slot `i`'s picture blends, so it hides what is drawn after it.
    fn soft(&self, i: usize) -> bool {
        let (key, full) = self.forced(i);
        if full { self.slots[i].holes } else { !key && self.slots[i].soft }
    }

    /// Slot `i`'s picture as the game draws it.
    fn picture(&self, i: usize) -> Option<&Texture2D> {
        self.slots[i].solid.as_ref().filter(|_| self.forced(i) == (false, false)).or(self.slots[i].texture.as_ref())
    }

    /// The surroundings for reflections: `file` (if it cannot be read, they stay as they are), or the automatic ones.
    fn set_around(&mut self, file: Option<PathBuf>) {
        let chosen = file.is_some();
        self.around_error = None;
        if !chosen {
            (self.around, self.around_chosen) = (None, false);
        }
        let found = file.map_or_else(|| self.path.parent().and_then(env_folder).map_or(Err(0), |f| only_picture(&f)), Ok);
        self.around_several = found.as_ref().is_err_and(|n| *n > 1);
        let Ok(f) = found else { return };
        match load_env(&f) {
            Ok(t) => (self.around, self.around_chosen) = (Some((t, f)), chosen),
            Err(e) => self.around_error = Some(format!("surroundings {}: {}", file_name(&f), e.trim_start_matches(&format!("{}: ", f.display())))),
        }
    }

    /// Slot `i` takes the surroundings, not the picture its .mtl names: as the game does with a map of the mission.
    fn takes_around(&self, i: usize) -> bool {
        let sh = self.shading[i].as_ref();
        self.over[i][3].is_none() && sh.is_some_and(|s| s.maps[2].is_none() || (s.drawn().mission_env && self.around.is_some()))
    }

    fn reflects(&self) -> bool {
        self.shading.iter().flatten().any(|s| s.drawn().reflection().0[0] != 0.0)
    }

    /// Slot `i` again; a material with unsaved changes stays as it is.
    fn load_slot(&mut self, i: usize) {
        if i >= self.shading.len() || self.shading[i].as_ref().is_some_and(|s| s.dirty) {
            return;
        }
        let dir = self.path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let (mat, over) = (&self.model.materials[i], &self.over[i]);
        let beside = self.slots[i].file.as_ref().and_then(|f| find_in(f.parent()?, &mat.name, &["mtl"]));
        let file = over[0].clone().or(beside).or_else(|| folders(&dir).iter().find_map(|f| find_in(f, &mat.name, &["mtl"])));
        let new = file.filter(|_| mat.kind == 0).map(|file| {
            // the same file with unsaved changes in another slot: one state for all, or saving loses them
            if let Some(other) = self.shading.iter().flatten().find(|s| s.dirty && s.file == file) {
                return other.clone();
            }
            let mut sh = Shading::read(file);
            self.load_maps(i, &mut sh);
            sh
        });
        self.shading[i] = new;
    }

    /// The picture a `.mtl` names: one that saving will bring, else by its base name beside the `.mtl`, in the texture
    /// folders and, if `around`, in tex/envmaps. A path in the name is not followed.
    fn find_picture(&self, sh: &Shading, name: &str, around: bool) -> Option<PathBuf> {
        let last = name.rsplit(['/', '\\']).next()?;
        let home = sh.file.parent().unwrap_or(Path::new("."));
        let dir = self.path.parent().unwrap_or(Path::new("."));
        let want = stem(last);
        sh.bring.iter().find(|b| stem(&file_name(&b.0)) == want).map(|b| b.2.clone())
            .or_else(|| find_in(home, last, &EXTENSIONS)).or_else(|| find_texture(dir, last))
            .or_else(|| find_in(&env_folder(dir).filter(|_| around)?, last, &EXTENSIONS))
    }

    /// The maps of what is drawn, and what is wrong with them.
    fn load_maps(&self, i: usize, sh: &mut Shading) {
        (sh.maps, sh.relief) = ([None, None, None], false);
        let m = sh.drawn().clone();
        for (k, what) in MAPS.into_iter().enumerate() {
            let name = map_name(&m, k);
            let found = self.over[i][k + 1].clone().or_else(|| self.find_picture(sh, name.as_ref()?, k == 2));
            match found.as_ref().map(|f| if k == 2 { load_env(f).map(|t| (t, false)) } else { load_map(f) }) {
                Some(Ok((texture, relief))) => {
                    if k == 0 {
                        sh.relief = relief;
                    }
                    if k == 2 && m.shader && !is_cube(&texture) {
                        sh.notes.push("reflection map: no cube map, the game needs one here".into());
                    }
                    sh.maps[k] = found.map(|f| (texture, f));
                }
                Some(Err(e)) => sh.notes.push(format!("{what} map: {e}")),
                None => sh.notes.extend(name.map(|name| format!("{what} map {name}: no file found"))),
            }
        }
    }

    /// The builder's new text for slot `i`'s material.
    fn rewrite(&mut self, i: usize, text: String) {
        let Some(mut sh) = self.shading[i].take() else { return };
        let maps = |m: &Mtl| [0, 1, 2].map(|k| map_name(m, k));
        let read = |sh: &Shading| [Some(maps(&sh.mtl)), sh.shown.as_ref().map(maps)];
        let was = read(&sh);
        sh.base = text;
        sh.mtl = read_mtl(&sh.file, &sh.base, true);
        sh.saved = sh.mtl.clone();
        if sh.shown.is_some() {
            sh.shown = Some(read_mtl(&sh.file, &sh.base, false));
        }
        // another map named: a picture chosen for this session must not hide it
        for (was, now) in was.iter().zip(read(&sh)) {
            let Some((was, now)) = was.as_ref().zip(now) else { continue };
            for (k, _) in was.iter().zip(&now).enumerate().filter(|(_, (a, b))| a != b) {
                for (j, over) in self.over.iter_mut().enumerate() {
                    if j == i || self.shading[j].as_ref().is_some_and(|s| s.file == sh.file) {
                        over[k + 1] = None;
                    }
                }
            }
        }
        sh.notes = sh.mtl.notes.clone();
        self.load_maps(i, &mut sh);
        sh.touch();
        self.shading[i] = Some(sh);
        self.share(i);
    }

    /// Draws slot `i`'s material as the other renderers read it, or as HWTL does.
    fn preview(&mut self, i: usize, other: bool) {
        let Some(mut sh) = self.shading[i].take() else { return };
        if sh.shown.is_some() != other {
            sh.shown = other.then(|| read_mtl(&sh.file, &sh.out(), false));
            sh.notes = sh.mtl.notes.clone();
            self.load_maps(i, &mut sh);
            self.shading[i] = Some(sh);
            self.share(i);
        } else {
            self.shading[i] = Some(sh);
        }
    }

    /// Textures that share the file change together.
    fn share(&mut self, i: usize) {
        let Some(me) = self.shading[i].clone() else { return };
        for (j, other) in self.shading.iter_mut().enumerate() {
            if j != i && other.as_ref().is_some_and(|s| s.file == me.file) {
                *other = Some(me.clone());
            }
        }
    }

    /// Another picture for slot `i`, for this session.
    fn set_texture(&mut self, i: usize, file: Option<PathBuf>, replaced: bool) {
        self.slots[i] = Slot::load(file);
        self.slots[i].replaced = replaced;
        self.load_slot(i);
    }

    /// The automatic material file (and maps) again; unsaved changes of it are gone.
    fn auto_material(&mut self, i: usize) {
        let file = self.shading.get(i).and_then(Option::as_ref).map(|s| s.file.clone());
        self.over[i] = Default::default();
        let again: Vec<usize> = (0..self.shading.len()).filter(|&j| j == i || self.shading[j].as_ref().map(|s| &s.file) == file.as_ref()).collect();
        // all of them first: a slot loaded while another still holds the changes would take them over
        again.iter().for_each(|&j| self.shading[j] = None);
        again.iter().for_each(|&j| self.load_slot(j));
    }

    /// Slot `i`'s material file; one that only saving will create, if it has none.
    fn mtl_for(&mut self, i: usize) -> Result<&mut Shading, String> {
        if self.shading[i].is_none() {
            // beside the model's own texture, if it has one: a picture chosen by hand may lie anywhere
            let name = &self.model.materials[i].name;
            let own = find_texture(self.path.parent().unwrap_or(Path::new(".")), name).or_else(|| self.slots[i].file.clone());
            let folder = own.as_deref().and_then(Path::parent).ok_or("No texture file to put a .mtl beside")?;
            let file = mtl_beside(folder, name).ok_or("This material's name is no file name")?;
            // a file that another texture has changes to already
            let other = self.shading.iter().flatten().find(|s| s.file == file).cloned();
            self.shading[i] = Some(other.unwrap_or_else(|| Shading::new(file)));
        }
        let sh = self.shading[i].as_mut().unwrap();
        if sh.text.is_none() {
            return Err(format!("{} cannot be edited", sh.file.display()));
        }
        Ok(sh)
    }

    /// The same for the side panel's numbers and maps, which write `shader` lines.
    fn material(&mut self, i: usize) -> Result<&mut Shading, String> {
        let sh = self.mtl_for(i)?;
        if sh.mtl.old_layers() {
            return Err(format!("{} uses the older material layers: NewDark cannot mix them with shader lines", file_name(&sh.file)));
        }
        Ok(sh)
    }

    /// Changes number `k` (see `FIELDS`) of slot `i`'s material by `delta`.
    fn step(&mut self, i: usize, k: usize, delta: f32) -> Result<(), String> {
        let sh = self.material(i)?;
        let (_, low, high) = FIELDS[k];
        let v = field(&mut sh.mtl, k);
        // a value the file has outside the range stays reachable
        *v = ((*v + delta) * 1000.0).round().clamp(low.min(*v) * 1000.0, high.max(*v) * 1000.0) / 1000.0;
        sh.mtl.shader = true;
        sh.touch();
        let (file, mtl) = (sh.file.clone(), sh.mtl.clone());
        // textures that share the file change together
        for other in self.shading.iter_mut().flatten().filter(|s| s.file == file && s.text.is_some()) {
            other.mtl = mtl.clone();
            other.touch();
        }
        Ok(())
    }

    /// Another map for slot `i`'s material: for this session, or (`write`) as a change of the .mtl.
    fn set_map(&mut self, i: usize, k: usize, file: PathBuf, write: bool) -> Result<(), String> {
        if !write {
            self.over[i][k + 1] = Some(file);
            self.load_slot(i);
            return Ok(());
        }
        let (texture, relief) = if k == 2 { (load_env(&file)?, false) } else { load_map(&file)? };
        if k == 2 && !is_cube(&texture) {
            return Err(format!("{}: the game needs a cube map here. For another picture, use Surroundings below", file_name(&file)));
        }
        self.name_map(i, k, &file)?;
        let mtl = self.shading[i].as_ref().map(|s| s.file.clone());
        for sh in self.shading.iter_mut().flatten().filter(|s| Some(&s.file) == mtl.as_ref()) {
            sh.maps[k] = Some((texture.clone(), file.clone()));
            if k == 0 {
                sh.relief = relief;
            }
        }
        Ok(())
    }

    /// Takes a picture for a line of slot `i`'s material and returns the name to write; saving puts a copy beside the
    /// .mtl. `kept`: the text without the name that this picture replaces.
    fn bring_picture(&mut self, i: usize, cube: bool, file: &Path, kept: &str) -> Result<String, String> {
        let sh = self.shading[i].as_ref().ok_or("No material")?;
        let path = sh.file.clone();
        let home = path.parent().unwrap_or(Path::new("."));
        let (leaf, ext) = (file_name(file), extension(file));
        let name = file.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let rank = |e: &str| EXTENSIONS.iter().position(|x| *x == e);
        if !["dds", "png", "tga", "bmp", "pcx", "gif"].contains(&ext.as_str()) {
            return Err(format!("{leaf}: NewDark cannot read this format. Use png, dds or tga"));
        }
        if cube && ext != "dds" {
            return Err(format!("{leaf}: the game reads a cube map only from a dds"));
        }
        if name.contains(|c: char| c.is_whitespace() || c == ';' || c == '"') {
            return Err(format!("{leaf}: a .mtl cannot name a file with spaces, ; or \""));
        }
        if let Some(other) = find_in(home, &leaf, &EXTENSIONS).filter(|f| rank(&extension(f)) < rank(&ext)) {
            return Err(format!("NewDark would take {} instead of {leaf}: rename one of them", file_name(&other)));
        }
        // the game finds a picture in tex/envmaps where it is
        if env_folder(self.path.parent().unwrap_or(Path::new("."))).as_deref() == file.parent() && self.find_picture(sh, &name, true).as_deref() == Some(file) {
            return Ok(format!("tex/envmaps/{name}"));
        }
        let beside = any_case(home, &leaf);
        let bytes = std::fs::read(file).map_err(|e| format!("{leaf}: {e}"))?;
        let bring = match std::fs::read(&beside) {
            Ok(there) if there == bytes => None,
            Ok(_) => return Err(format!("Another {leaf} lies beside the .mtl already: rename yours first")),
            Err(_) => Some((beside, bytes.clone(), file.to_path_buf())),
        };
        // the same against the pictures that saving will put there, except the one this replaces
        for s in self.shading.iter().flatten() {
            let text = if s.file == path { kept.to_string() } else { s.out() };
            for (there, there_bytes, _) in &s.bring {
                let same_name = there.parent() == Some(home) && there.file_stem().is_some_and(|s| s.eq_ignore_ascii_case(&name));
                let same = file_name(there).eq_ignore_ascii_case(&leaf) && *there_bytes == bytes;
                if same_name && !same && matdoc::names(&text, &name) {
                    return Err(format!("Saving already puts another {} beside the .mtl: rename yours first", file_name(there)));
                }
            }
        }
        let folder = map_folder(sh);
        for sh in self.shading.iter_mut().flatten().filter(|s| s.file == path) {
            sh.bring.retain(|b| b.0.file_stem().is_none_or(|s| !s.eq_ignore_ascii_case(&name)));
            sh.bring.extend(bring.clone());
        }
        Ok(format!("{folder}/{name}"))
    }

    /// Writes the map's name into the material, for every slot that shares it.
    fn name_map(&mut self, i: usize, k: usize, file: &Path) -> Result<(), String> {
        let sh = self.material(i)?;
        let (path, mut mtl) = (sh.file.clone(), sh.mtl.clone());
        let mut without = mtl.clone();
        *named_map(&mut without, k) = Some("-".into());
        let kept = without.update(&sh.out(), &mtl);
        let name = self.bring_picture(i, k == 2, file, &kept)?;
        // a first map does nothing at strength 0 (the specular one also at factor 0)
        let first = named_map(&mut mtl, k).replace(name).is_none();
        for v in match k { 0 => std::slice::from_mut(&mut mtl.normal), 1 => &mut mtl.specular[..2], _ => &mut mtl.environment[..1] } {
            if first && *v == 0.0 {
                *v = 1.0;
            }
        }
        mtl.shader = true;
        for (j, sh) in self.shading.iter_mut().enumerate().filter_map(|(j, s)| Some((j, s.as_mut()?))) {
            if sh.file == path && sh.text.is_some() {
                self.over[j][k + 1] = None;
                sh.mtl = mtl.clone();
                sh.notes.retain(|n| !n.starts_with(&format!("{} map", MAPS[k])));
                sh.touch();
            }
        }
        Ok(())
    }

    fn renamed(&self, i: usize) -> bool {
        let at = self.model.mat_off + 26 * i;
        self.data.get(at..at + 16) != self.disk.get(at..at + 16)
    }

    /// Renames material `i` in the in-memory copy of the file. The caller looks the texture up again.
    fn rename(&mut self, i: usize, name: &str) -> Result<(), String> {
        if self.shading.get(i).and_then(Option::as_ref).is_some_and(|s| s.dirty) {
            return Err("save or right-click away the .mtl changes of this texture first".into());
        }
        let data = Model::rename_material(&self.data, i, name)?;
        self.model = Model::read(&data)?;
        self.data = data;
        self.over[i] = Default::default();
        if let Some(sh) = self.shading.get_mut(i) {
            *sh = None;
        }
        Ok(())
    }

    /// The files again from disk; what was chosen by hand for this session stays.
    fn reload(&self, job: &Job) -> Result<Tab, String> {
        let mut tab = Tab::open(&self.path, &Job { dialog: false, textures: job.textures.clone(), env: job.env.clone(), materials: job.materials, ..Default::default() })?;
        tab.pick = self.pick;
        if let Some((_, f)) = self.around.as_ref().filter(|_| self.around_chosen) {
            tab.set_around(Some(f.clone()));
        }
        for i in 0..tab.slots.len() {
            let name = &tab.model.materials[i].name;
            let Some(j) = self.model.materials.iter().position(|m| m.name == *name) else { continue };
            (tab.over[i], tab.expanded[i]) = (self.over[j].clone(), self.expanded[j]);
            let old = &self.slots[j];
            // a choice by hand, or one from the question at start
            if old.replaced || (tab.slots[i].file.is_none() && old.file.is_some()) {
                tab.slots[i] = Slot::load(old.file.clone());
                tab.slots[i].replaced = old.replaced;
            }
            tab.load_slot(i);
        }
        Ok(tab)
    }

    /// What was changed and not saved, one line each.
    fn changes(&self) -> Vec<String> {
        let mut seen: Vec<&Path> = Vec::new();
        let mut list = self.renames();
        for sh in self.shading.iter().flatten().filter(|s| s.dirty) {
            if !seen.contains(&sh.file.as_path()) {
                seen.push(&sh.file);
                list.extend(sh.changes().into_iter().map(|c| format!("{}: {c}", file_name(&sh.file))));
            }
        }
        list
    }

    fn renames(&self) -> Vec<String> {
        let name = |data: &[u8], i: usize| {
            let at = self.model.mat_off + 26 * i;
            String::from_utf8_lossy(data.get(at..at + 16).unwrap_or_default()).trim_end_matches('\0').to_string()
        };
        (0..self.model.materials.len()).filter(|&i| self.renamed(i)).map(|i| format!("{} -> {}", name(&self.disk, i), name(&self.data, i))).collect()
    }

    fn dirty(&self) -> bool {
        self.data != self.disk || self.shading.iter().flatten().any(|s| s.dirty)
    }

    /// What saving writes, the model (if changed) to `bin_to`.
    fn save_plan(&self, bin_to: &Path) -> Vec<Pending> {
        let mut plan = Vec::new();
        if self.data != self.disk {
            let expect = (bin_to == self.path).then(|| self.disk.clone());
            plan.push(Pending { path: bin_to.to_path_buf(), bytes: self.data.clone(), expect, slot: None, copy: false });
        }
        for (i, sh) in self.shading.iter().enumerate().filter_map(|(i, s)| Some((i, s.as_ref()?))) {
            if let (true, Some(text)) = (sh.dirty && !plan.iter().any(|w| w.path == sh.file), &sh.text) {
                let out = sh.out();
                // a picture that no line names any more stays where it is
                for (path, bytes, _) in sh.bring.iter().filter(|b| matdoc::names(&out, &stem(&file_name(&b.0)))) {
                    if !plan.iter().any(|w| w.path.as_os_str().eq_ignore_ascii_case(path)) {
                        plan.push(Pending { path: path.clone(), bytes: bytes.clone(), expect: None, slot: Some(i), copy: true });
                    }
                }
                let expect = sh.exists.then(|| text.clone().into_bytes());
                plan.push(Pending { path: sh.file.clone(), bytes: out.into_bytes(), expect, slot: Some(i), copy: false });
            }
        }
        plan
    }

    /// Writes the plan; stops at the first error, and what is not written stays unsaved.
    fn save(&mut self, bin_to: &Path) -> Result<(), String> {
        for w in self.save_plan(bin_to) {
            apply(&w)?;
            println!("wrote {}", w.path.display());
            match w.slot {
                None => (self.path, self.disk) = (w.path, w.bytes),
                Some(_) if w.copy => {}
                Some(_) => {
                    let text = String::from_utf8_lossy(&w.bytes).into_owned();
                    for sh in self.shading.iter_mut().flatten().filter(|s| s.file == w.path) {
                        (sh.text, sh.base, sh.exists, sh.dirty) = (Some(text.clone()), text.clone(), true, false);
                        (sh.disk, sh.saved) = (sh.mtl.clone(), sh.mtl.clone());
                        sh.bring = Vec::new();
                    }
                }
            }
        }
        Ok(())
    }

    fn report(&self, materials: bool) {
        let m = &self.model;
        println!("{}: v{} polygons={} vertices={} parts={} materials={} polygon_bytes={} node_bytes={} radius={}",
            self.path.display(), m.version, m.polys.len(), m.verts.len(), m.subs.len(), m.materials.len(), m.pgon_bytes, m.node_bytes, m.radius);
        for (mat, slot) in m.materials.iter().zip(&self.slots) {
            println!("  texture {} -> {} ({})", mat.name, slot.file.as_ref().map_or("-".into(), |f| f.display().to_string()), slot.note);
        }
        for (i, (mat, sh)) in self.model.materials.iter().zip(&self.shading).enumerate().filter_map(|(i, (m, s))| Some((i, (m, s.as_ref().filter(|_| materials)?)))) {
            let m = &sh.mtl;
            println!("  material {} -> {}{}", mat.name, sh.file.display(), if m.draws() { "" } else { " (no shader lines: drawn as usual)" });
            println!("    normal {} (map {}), height {:?}, specular {:?}, gloss {:?} (exponent up to {:.0}), illumination {:?}, diffuse {:?}, tile {:?}",
                m.normal, if sh.maps[0].is_some() { "loaded" } else { "none" }, m.height, m.specular, m.gloss, Mtl::exponent(m.gloss[0]),
                m.illumination, m.diffuse, m.tile_factor);
            println!("    specular map {}", if sh.maps[1].is_some() { "loaded" } else { "none" });
            if m.reflection().0[0] != 0.0 {
                let own = sh.maps[2].as_ref().filter(|_| !self.takes_around(i)).or(self.around.as_ref());
                println!("    reflection {:?} of {}", m.reflection().0, own.map_or("the built-in sky (stand-in)".into(), |(_, f)| f.display().to_string()));
            }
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
        out.extend(self.around_error.clone());
        for (mat, slot) in self.model.materials.iter().zip(&self.slots) {
            if mat.kind == 0 && slot.texture.is_none() {
                out.push(format!("texture {}: {}", mat.name, slot.note));
            }
        }
        for sh in self.shading.iter().flatten() {
            for n in sh.notes.iter().filter(|n| n.ends_with(TOO_BIG)) {
                out.push(format!("{}: {n}", sh.file.file_name().unwrap_or_default().to_string_lossy()));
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

/// DromEd's "Joint 1" drives joint 0 of the file, and "Joint 6" is its last (seen in DromEd, NewDark 1.27).
fn dromed_joint(joint: i32) -> String {
    if (0..6).contains(&joint) { format!("DromEd: Joint {}", joint + 1) } else { "not in DromEd".into() }
}

fn part_kind(s: &SubObject) -> String {
    match s.kind {
        0 => "fixed".into(),
        1 => format!("rotates {:.0}..{:.0} deg, joint {}, {}", s.min.to_degrees(), s.max.to_degrees(), s.joint, dromed_joint(s.joint)),
        2 => format!("slides {:.2}..{:.2}, joint {}, {}", s.min, s.max, s.joint, dromed_joint(s.joint)),
        k => format!("type {k}?"),
    }
}

/// Paints the model and returns labels for the overlay as (screen x, screen y, text, colour).
fn draw_model(tab: &Tab, view: &View, checker: &Texture2D, holes: Option<&Material>, hwtl: Option<&Hwtl>, area: (f32, f32), pick: Option<Pick>) -> Vec<(f32, f32, String, Color)> {
    let (m, r) = (&tab.model, tab.radius);
    // set here, not at loading: a .mtl can be edited while the window is open
    let ctx = unsafe { get_internal_gl() }.quad_context;
    for (i, slot) in tab.slots.iter().enumerate() {
        let copies = if tab.no_mipmap(i) { miniquad::MipmapFilterMode::None } else { miniquad::MipmapFilterMode::Linear };
        // the normal and specular map too; not the third, a cube map for reflections
        let maps = tab.shading.get(i).and_then(Option::as_ref).into_iter().flat_map(|s| s.maps[..2].iter().flatten().map(|m| &m.0));
        for t in [&slot.texture, &slot.solid].into_iter().flatten().chain(maps) {
            ctx.texture_set_min_filter(t.raw_miniquad_id(), FilterMode::Linear, copies);
        }
    }
    let eye = vec3(-1.5 * r, 0.0, 0.0);
    let aspect = area.0 / area.1;
    let camera = Camera3D {
        position: eye,
        target: Vec3::ZERO,
        up: Vec3::Z,
        // 90 degrees wide, but in a window wider than the default 1100x800 the height stays, or top and bottom are cut
        fovy: 2.0 * ((1.0 / aspect).max(8.0 / 11.0) / view.zoom).atan(),
        aspect: Some(aspect),
        z_near: 0.01 * r,
        z_far: 200.0 * r,
        // left of the side panel; None keeps the whole window as it was
        viewport: (area.0 < screen_width()).then(|| (0, 0, area.0 as i32, area.1 as i32)),
        ..Default::default()
    };
    set_camera(&camera);
    let mut gl = unsafe { get_internal_gl() };
    gl.quad_gl.depth_test(view.depth);

    let turn = Mat4::from_translation(view.offset * r) * Mat4::from_rotation_z(view.heading) * Mat4::from_rotation_y(view.pitch) * Mat4::from_rotation_x(view.bank) * Mat4::from_translation(-tab.pivot);
    let mut world: Vec<Mat4> = m.pose(|s| joint_value(view, r, s)).iter().map(|&x| turn * x).collect();
    if world.is_empty() {
        world.push(turn);
    }
    let eyes: Vec<Vec3> = world.iter().map(|x| x.inverse().transform_point3(eye)).collect();
    let mut order = m.draw_order(&eyes, view.cull);
    if view.reverse {
        order.reverse();
    }
    if view.depth && view.mode == 0 {
        // a see-through face ends the waiting of those it covers on the screen, by their bounding rectangles
        let faces: Vec<_> = order.iter().map(|&(p, s)| {
            let poly = &m.polys[p];
            let slot = m.materials.iter().position(|mt| mt.slot as u16 == poly.data);
            let soft = poly.kind & 7 == 3 && slot.is_some_and(|i| tab.soft(i));
            let glass = slot.is_some_and(|i| m.materials[i].trans > 0.0 && m.materials[i].trans < 1.0);
            let area = (soft || glass).then(|| {
                let corners: Vec<Vec3> = poly.verts.iter().map(|&v| world[s].transform_point3(m.verts[v])).collect();
                let hidden = viewer2::fan(&corners, view.cull.then_some(eye)).is_empty();
                (!hidden).then(|| corners.iter().fold((Vec2::INFINITY, Vec2::NEG_INFINITY), |(low, high), &c| {
                    let (c, near) = (c - eye, camera.z_near);
                    // a corner beside or behind the camera has no place on the screen: the face counts as covering all
                    if c.x < near { (Vec2::NEG_INFINITY, Vec2::INFINITY) } else { (low.min(c.yz() / c.x), high.max(c.yz() / c.x)) }
                }))
            }).flatten();
            ((p, s), soft && area.is_some(), area)
        }).collect();
        let covers = |a: Option<(Vec2, Vec2)>, b: Option<(Vec2, Vec2)>| a.zip(b).is_some_and(|(a, b)| a.0.cmplt(b.1).all() && b.0.cmplt(a.1).all());
        order = viewer2::held_back(&faces, |f| f.1, |f, h| covers(f.2, h.2)).iter().map(|f| f.0).collect();
    }

    let sun = vec3(view.light.1.cos() * view.light.0.cos(), view.light.1.cos() * view.light.0.sin(), view.light.1.sin());
    let (ambient, diffuse) = if view.fullbright { (1.0, 0.0) } else { (1.0 - view.diffuse, view.diffuse) };
    let mut mesh = Mesh { vertices: Vec::new(), indices: Vec::new(), texture: None };
    let mut current: Option<usize> = None; // slot index + 1; 0 = placeholder
    // the NewDark shading of a batch's texture, if it is on and the texture has shader lines
    let shading = |batch: Option<usize>| {
        let i = batch.filter(|&i| i > 0 && view.maps)? - 1;
        Some((hwtl?, tab.shading.get(i)?.as_ref().filter(|s| s.drawn().draws())?, i))
    };
    let emit = |mesh: &Mesh, batch: Option<usize>| {
        if mesh.indices.is_empty() {
            return;
        }
        let Some((h, sh, i)) = shading(batch) else {
            // a half-transparent picture hides what comes after it even in its holes
            if let (true, Some(program), false) = (view.depth, holes, batch.is_some_and(|i| i > 0 && tab.soft(i - 1))) {
                gl_use_material(program);
            }
            draw_mesh(mesh);
            return gl_use_default_material();
        };
        let mat = &m.materials[i];
        let (program, t) = (if view.depth { &h.depth } else { &h.paint }, sh.drawn());
        let tile = t.tiles();
        program.set_uniform("Eye", eye);
        program.set_uniform("Sun", sun);
        program.set_uniform("Light", vec4(ambient, diffuse, if sh.maps[0].is_some() { t.normal } else { 0.0 }, if view.green_up { -1.0 } else { 1.0 }));
        program.set_uniform("Spec", vec4(t.specular[0], t.specular[1], t.specular[2], mat.illum));
        program.set_uniform("GlossIllum", vec4(t.gloss[0], t.gloss[1], t.illumination[0], t.illumination[1]));
        program.set_uniform("Height", vec4(if sh.maps[0].is_some() && sh.relief { t.height[0] } else { 0.0 }, t.height[1], t.force_opaque as u8 as f32, view.channel as f32));
        program.set_uniform("Diffuse", vec4(t.diffuse[0], t.diffuse[1], tile[0], tile[1]));
        let map = |k: usize, none: &Texture2D| sh.maps[k].as_ref().map_or_else(|| none.clone(), |m| m.0.clone());
        program.set_texture("NormalMap", map(0, &h.flat));
        program.set_texture("SpecMap", map(1, &h.white));
        let env = sh.maps[2].as_ref().filter(|_| !tab.takes_around(i)).or(tab.around.as_ref()).map_or(&h.sky, |e| &e.0);
        let (numbers, scale, _) = t.reflection();
        program.set_uniform("Env", Vec4::from_array(numbers));
        program.set_uniform("Around", vec4(if is_cube(env) { env.width() } else { 0.0 }, scale, (t.env_map.is_some() && !t.shader) as u8 as f32, (view.depth && !tab.soft(i)) as u8 as f32));
        program.set_texture("EnvMap", env.clone());
        gl_use_material(program);
        draw_mesh(mesh);
        // a program's textures are read when the batch is sent, so send it before the next one sets its own
        unsafe { get_internal_gl() }.flush();
        gl_use_default_material();
    };
    let mut normals = Vec::new();
    let mut outline = Vec::new(); // edges of the highlighted parts, drawn over everything
    for &(p, s) in &order {
        let (poly, x) = (&m.polys[p], &world[s]);
        let n = poly.verts.len();
        let corners: Vec<Vec3> = poly.verts.iter().map(|&v| x.transform_point3(m.verts[v])).collect();
        // wireframe hides by the stored plane only, as View.exe does (np_cull)
        let fan = viewer2::fan(&corners, (view.cull && view.mode != 4).then_some(eye));
        if fan.is_empty() {
            continue;
        }
        let mat = m.materials.iter().position(|mt| mt.slot as u16 == poly.data);
        let textured = poly.kind & 7 == 3;
        let flat = match view.mode {
            1 | 4 => Some(hue(poly.offset)),
            2 => Some(hue(s)),
            3 => Some(hue(poly.data as usize)),
            5 => Some(part_colour(m, s, view.mode)),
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
            mesh.texture = want.map(|i| if i == 0 { checker.clone() } else { tab.picture(i - 1).cloned().unwrap() });
            current = want;
        }
        let material = mat.map(|i| &m.materials[i]);
        let base = match (flat, material) {
            (Some(c), _) => c,
            (None, Some(mt)) if !textured && mt.kind == 1 => Color::from_hex(mt.argb & 0xFFFFFF),
            (None, None) if !textured => GRAY,
            _ => WHITE,
        };
        let marked = pick.map(|p| p.holds(s, m.subs.get(s), poly.data));
        let base = if marked == Some(false) { Color::new(base.r * 0.3, base.g * 0.3, base.b * 0.3, base.a) } else { base };
        if marked == Some(true) {
            for c in 0..n {
                outline.push((corners[c], corners[(c + 1) % n]));
            }
        }
        let alpha = match material {
            Some(mt) if flat.is_none() && view.blend && mt.trans > 0.0 && mt.trans < 1.0 => mt.trans,
            _ => 1.0,
        };
        let lit = flat.is_none() && poly.kind & 0x18 != 0;
        let glow = material.map_or(0.0, |mt| mt.illum);
        let first = mesh.vertices.len() as u16;
        let shaded = shading(want).is_some();
        for c in 0..n {
            let at = corners[c];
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
            mesh.indices.extend(fan.iter().flatten().map(|&c| first + c as u16));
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
    outline.iter().for_each(|&(a, b)| draw_line_3d(a, b, YELLOW));
    match view.info {
        1 => {
            for (s, sub) in m.subs.iter().enumerate() {
                let (x, o) = (&world[s], world[s].transform_point3(Vec3::ZERO));
                let len = if sub.kind == 0 { 0.1 } else { 0.35 } * r;
                // the joint axis is the part's own x
                draw_line_3d(o - x.transform_vector3(Vec3::X) * if sub.kind == 0 { 0.0 } else { len }, o + x.transform_vector3(Vec3::X) * len, RED);
                draw_line_3d(o, o + x.transform_vector3(Vec3::Y) * 0.1 * r, GREEN);
                draw_line_3d(o, o + x.transform_vector3(Vec3::Z) * 0.1 * r, BLUE);
                label(o, format!("{s} {} ({})", sub.name, part_kind(sub)), part_colour(m, s, view.mode));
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
    static FONT: Option<Font> = [
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",        // Debian, Ubuntu
        "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf", // Fedora
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",                    // Arch
        "/System/Library/Fonts/Monaco.ttf",
    ]
        .iter().find_map(|f| load_ttf_font_from_bytes(&std::fs::read(f).ok()?).ok());
}

fn label(s: &str, x: f32, y: f32, size: f32, color: Color) {
    FONT.with(|f| draw_text_ex(s, x, y, TextParams { font: f.as_ref(), font_size: size as u16, color, ..Default::default() }));
}

fn width(s: &str, size: f32) -> f32 {
    FONT.with(|f| measure_text(s, f.as_ref(), size as u16, 1.0).width)
}

/// `s` broken at spaces into lines that fit `room` pixels; a longer word is broken where it must be.
fn wrap(s: &str, room: f32, size: f32) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in s.split(' ') {
        let last = lines.last_mut().unwrap();
        if word.is_empty() && last.trim().is_empty() {
            last.push(' '); // spaces at the start indent
        } else if !last.is_empty() && width(&format!("{last} {word}"), size) > room {
            lines.push(word.to_string());
        } else {
            if !last.is_empty() {
                last.push(' ');
            }
            last.push_str(word);
        }
        loop {
            let last = lines.last_mut().unwrap();
            if width(last, size) <= room || last.chars().count() < 2 {
                break;
            }
            let mut cut = last.char_indices().last().unwrap().0;
            while width(&last[..cut], size) > room && last[..cut].chars().count() > 1 {
                cut -= last[..cut].chars().last().unwrap().len_utf8();
            }
            let rest = last.split_off(cut);
            lines.push(rest);
        }
    }
    lines
}

/// `s`, or its start and end around "…" if it is wider than `room`.
fn fit(s: &str, room: f32, size: f32) -> String {
    if width(s, size) <= room {
        return s.to_string();
    }
    let c: Vec<char> = s.chars().collect();
    (0..c.len()).rev().map(|k| c[..k.div_ceil(2)].iter().chain(&['…']).chain(&c[c.len() - k / 2..]).collect::<String>())
        .find(|t| width(t, size) <= room).unwrap_or_default()
}

/// One frame's mouse, the keys its buttons ask for in the next one, and the side panel being filled.
struct Ui {
    mouse: Vec2,
    left: bool,
    right: bool,
    hint: Option<String>,
    keys: Vec<KeyCode>,
    x: f32,
    w: f32,
    y: f32,
    top: f32,
    bottom: f32,
    shift: bool,
    rows: Vec<(Place, Rect)>, // where the texture rows and their maps are, for dropped files
    in_field: bool,           // the click was in the rename field
    typable: bool,            // a stepper's value can be clicked to type it: the stepper then returns 2
    hovered: Option<Pick>,    // the mouse is on a row of PARTS or TEXTURES
    clicked: Option<Pick>,
}

/// What a click in the texture section asks for; `true` = back to the automatic one.
enum Act {
    Texture(usize, bool),
    Material(usize, bool),
    Map(usize, usize, bool),
    Expand(usize),
    Rename(usize),
    Step(usize, usize, f32),
    Discard,
    /// the .mtl in the user's own editor
    Edit(usize),
    /// the material builder
    Build(usize),
    /// the surroundings for reflections
    Around(bool),
}

fn indented(lines: Vec<String>) -> Vec<String> {
    lines.into_iter().map(|l| format!("    {l}")).collect()
}

/// A box in the middle that waits for an answer. Returns the button clicked.
fn ask(ui: &mut Ui, lines: &[String], buttons: &[String]) -> Option<usize> {
    let (sw, sh) = (screen_width(), screen_height());
    let w = 520.0f32.min(sw - 8.0);
    let mut lines: Vec<String> = lines.iter().flat_map(|l| wrap(l, w - 24.0, 15.0)).collect();
    // the buttons must stay in the window
    let room = (((sh - 24.0 - 25.0 * buttons.len() as f32) / 20.0) as usize).max(2);
    if lines.len() > room {
        let more = lines.len() - room + 1;
        lines.truncate(room - 1);
        lines.push(format!("... and {more} more lines"));
    }
    let h = 20.0 * lines.len() as f32 + 25.0 * buttons.len() as f32 + 24.0;
    let (left, top) = ((sw - w) / 2.0, ((sh - h) / 2.0).max(0.0));
    draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.0, 0.0, 0.0, 0.4));
    draw_rectangle(left, top, w, h, PANEL_BG);
    for (n, line) in lines.iter().enumerate() {
        label(line, left + 12.0, top + 24.0 + 20.0 * n as f32, 15.0, INK);
    }
    let mut hit = None;
    for (n, b) in buttons.iter().enumerate() {
        let y = top + 20.0 * lines.len() as f32 + 18.0 + 25.0 * n as f32;
        if ui.chip(left + 12.0, y, &fit(b, w - 40.0, 15.0), CHIP, Some("Esc cancels.")).0 {
            hit = Some(n);
        }
    }
    hit
}

enum Modal {
    Save,
    Close(usize),
    Quit,
    /// the automatic .mtl again for this material
    Auto(usize),
    /// F5 with unsaved changes
    Reload,
}

/// F5. Returns the message to show; a file that cannot be read leaves the tab as it is.
fn reload(tab: &mut Tab, job: &Job) -> (String, Option<f64>) {
    match tab.reload(job) {
        Ok(new) => {
            *tab = new;
            (format!("Reloaded {}", tab.name()), Some(get_time() + 3.0))
        }
        Err(e) => (format!("Not reloaded: {e}"), None),
    }
}

/// Closes the material builder. A file it would only have made is forgotten if nothing was put in it.
fn close_builder(tabs: &mut [Tab], builder: &mut Option<builder::Builder>) {
    let Some(b) = builder.take() else { return };
    let Some(tab) = tabs.iter_mut().find(|t| b.is_for(t)) else { return };
    tab.preview(b.slot, false);
    let file = tab.shading[b.slot].as_ref().filter(|s| !s.exists && !s.dirty).map(|s| s.file.clone());
    if let Some(file) = file {
        tab.shading.iter_mut().filter(|s| s.as_ref().is_some_and(|s| s.file == file)).for_each(|s| *s = None);
    }
}

fn close_tab(tabs: &mut Vec<Tab>, active: &mut usize, modal: &mut Option<Modal>, i: usize) {
    if tabs[i].dirty() {
        *modal = Some(Modal::Close(i));
    } else {
        tabs.remove(i);
        *active = (*active - (i < *active) as usize).min(tabs.len().saturating_sub(1));
    }
}

impl Ui {
    fn over(&self, x: f32, y: f32, w: f32, h: f32) -> bool {
        Rect::new(x, y, w, h).contains(self.mouse)
    }

    /// A filled button. Returns (clicked, width).
    fn chip(&mut self, x: f32, y: f32, s: &str, fill: Color, hint: Option<&'static str>) -> (bool, f32) {
        let w = width(s, 15.0) + 14.0;
        let hit = self.button(x, y, w, fill, hint);
        label(s, x + 7.0, y + 15.0, 15.0, WHITE);
        (hit, w)
    }

    /// The chip that leaves the viewer: an arrow up and to the right, drawn, as the font has none.
    fn arrow(&mut self, x: f32, y: f32, hint: &'static str) -> bool {
        let hit = self.button(x, y, 22.0, CHIP, Some(hint));
        for (x1, y1, x2, y2) in [(6.0, 15.0, 15.0, 6.0), (8.0, 5.5, 16.0, 5.5), (15.5, 5.0, 15.5, 13.0)] {
            draw_line(x + x1, y + y1, x + x2, y + y2, 1.8, WHITE);
        }
        hit
    }

    fn button(&mut self, x: f32, y: f32, w: f32, fill: Color, hint: Option<&'static str>) -> bool {
        let hover = self.over(x, y, w, 20.0);
        draw_rectangle(x, y, w, 20.0, fill);
        if hover && hint.is_some() {
            draw_rectangle(x, y, w, 20.0, Color::new(1.0, 1.0, 1.0, 0.12));
            self.hint = hint.map(Into::into);
        }
        hover && self.left
    }

    /// The mouse on the panel rectangle of this size at the running y, if it is not scrolled away.
    fn hot(&self, x: f32, w: f32, h: f32) -> bool {
        self.mouse.y >= self.top && self.mouse.y < self.bottom && self.over(x, self.y, w, h)
    }

    /// Files can be dropped here: from `start` to the running y, as far as it is not scrolled away.
    fn place(&mut self, what: Place, start: f32) {
        let top = start.max(self.top);
        self.rows.push((what, Rect::new(self.x, top, self.w, (self.y.min(self.bottom) - top).max(0.0))));
    }

    fn shown(&self, h: f32) -> bool {
        self.y + h > self.top && self.y < self.bottom
    }

    /// A highlighted row if the mouse is on it. Returns whether it is.
    fn hover(&mut self, h: f32, hint: &str) -> bool {
        let hover = self.hot(self.x, self.w, h);
        if hover {
            draw_rectangle(self.x, self.y, self.w, h, Color::new(1.0, 1.0, 1.0, 0.09));
            self.hint = Some(hint.into());
        }
        hover
    }

    /// Text at `indent`, wrapped to the panel.
    fn row(&mut self, s: &str, indent: f32, size: f32, colour: Color) {
        for line in wrap(s, self.w - indent - 8.0, size) {
            if self.shown(size + 5.0) {
                label(&line, self.x + indent, self.y + size, size, colour);
            }
            self.y += size + 5.0;
        }
    }

    /// A section header; returns true if it was clicked.
    fn section(&mut self, title: &str, key: &str, open: bool) -> bool {
        self.y += 4.0;
        let hover = self.hot(self.x, self.w, 22.0);
        draw_rectangle(self.x, self.y, self.w, 22.0, if hover { CHIP_ON } else { BAR_BG });
        let text = format!("{} {title}", if open { "v" } else { ">" });
        label(&text, self.x + 8.0, self.y + 16.0, 15.0, ACCENT);
        if !key.is_empty() {
            label(&format!("({key})"), self.x + self.w - 8.0 - width(&format!("({key})"), 15.0), self.y + 16.0, 15.0, DIM);
        }
        if hover {
            self.hint = Some("Click to open or close this section.".into());
        }
        self.y += 26.0;
        hover && self.left
    }

    /// A check box row; true if clicked.
    fn toggle(&mut self, text: &str, key: &str, on: bool, hint: &'static str) -> bool {
        let hover = self.hover(21.0, hint);
        let text = fit(&format!("[{}] {text}", if on { "x" } else { " " }), self.w - 12.0, 15.0);
        label(&text, self.x + 8.0, self.y + 15.0, 15.0, if on { ACCENT } else { INK });
        self.key(key, &text, self.w - 6.0);
        self.y += 21.0;
        hover && self.left
    }

    /// `(key)` after a name in this row, if it ends before `end`.
    fn key(&self, key: &str, after: &str, end: f32) {
        let (x, text) = (8.0 + width(after, 15.0) + 8.0, format!("({key})"));
        if !key.is_empty() && x + width(&text, 15.0) <= end {
            label(&text, self.x + x, self.y + 15.0, 15.0, DIM);
        }
    }

    /// `name  < value >`; -1 or 1 if stepped. Two rows if one is too narrow.
    /// `widest`: the longest value this one takes, so that < > stay where they are.
    fn stepper(&mut self, name: &str, key: &str, value: &str, widest: &str, hint: &'static str) -> i32 {
        let group = width(value, 15.0).max(width(widest, 15.0)) + 44.0;
        // with the " *" of a changed number, or the row would move when it appears
        if width(&format!("{} *", name.trim_end_matches(" *")), 15.0) + group + 18.0 > self.w {
            label(name, self.x + 8.0, self.y + 15.0, 15.0, INK);
            self.key(key, name, self.w - 6.0);
            self.y += 21.0;
        } else {
            label(name, self.x + 8.0, self.y + 15.0, 15.0, INK);
            self.key(key, name, self.w - group - 12.0);
        }
        let x = (self.x + self.w - group - 6.0).max(self.x);
        let hover = self.hot(x, group, 20.0);
        let back = hover && self.mouse.x < x + 22.0;
        let value_at = self.typable && hover && !back && self.mouse.x < x + group - 20.0;
        draw_rectangle(x, self.y, group, 20.0, CHIP);
        if hover {
            let (at, w) = if back { (x, 22.0) } else if value_at { (x + 22.0, group - 42.0) } else if self.typable { (x + group - 20.0, 20.0) } else { (x + 22.0, group - 22.0) };
            draw_rectangle(at, self.y, w, 20.0, CHIP_ON);
            self.hint = Some(hint.into());
        }
        label("<", x + 7.0, self.y + 15.0, 15.0, INK);
        label(value, x + 22.0, self.y + 15.0, 15.0, ACCENT);
        label(">", x + group - 15.0, self.y + 15.0, 15.0, INK);
        self.y += 23.0;
        match (hover && self.left, back) {
            (false, _) => 0,
            (true, false) if value_at => 2,
            (true, true) => -1,
            (true, false) => 1,
        }
    }
}

struct Sections {
    open: [Option<bool>; 5],
    reveal: Option<usize>, // scroll this one to the top
    scroll: f32,
    textures_seen: bool, // in the last frame's panel
}

impl Sections {
    fn is_open(&self, i: usize, level: usize) -> bool {
        self.open[i].unwrap_or(i <= WARNINGS || level == 2)
    }

    fn show(&mut self, i: usize, view: &mut View) {
        view.level = view.level.max(1);
        self.open[i] = Some(true);
        self.reveal = Some(i);
    }

    /// Draws the header and returns whether the content follows.
    fn header(&mut self, ui: &mut Ui, i: usize, title: &str, level: usize, target: &mut Option<f32>) -> bool {
        if self.reveal == Some(i) {
            *target = Some(ui.y + self.scroll - ui.top);
        }
        let open = self.is_open(i, level);
        if ui.section(title, if i == TEXTURES { "t" } else { "" }, open) {
            self.open[i] = Some(!open);
        }
        open
    }
}

fn part_motion(view: &View, radius: f32, s: &SubObject) -> String {
    let value = joint_value(view, radius, s);
    // the range that is in use: the file's, or the test one
    let at = |t| joint_value(&View { joints: view.joints.max(1), hold: Some(t), ..*view }, radius, s);
    let (min, max, test) = (at(0.0), at(1.0), if view.joints == 2 { " (test range)" } else { "" });
    match s.kind {
        0 => "does not move".into(),
        1 => format!("{}, turns {:.0} to {:.0}°, now\u{a0}{:.0}°{test}", dromed_joint(s.joint), min.to_degrees(), max.to_degrees(), value.to_degrees()),
        2 => format!("{}, slides {min:.2} to {max:.2}, now\u{a0}{value:.2}{test}", dromed_joint(s.joint)),
        k => format!("type {k}?"),
    }
}

/// A row of PARTS: index, name, joint id and motion. The row picks the part, `joint N` all parts with that id.
fn part_row(ui: &mut Ui, tab: &Tab, view: &View, s: usize) {
    let sub = &tab.model.subs[s];
    // bounded: a broken file may name a parent in a circle
    let depth = std::iter::successors(sub.parent, |&p| tab.model.subs.get(p)?.parent).take(4).count();
    let indent = 8.0 + 10.0 * depth as f32;
    let motion = part_motion(view, tab.radius, sub);
    let height = 20.0 + 18.0 * wrap(&motion, ui.w - indent - 23.0, 13.0).len() as f32;
    let joint = (sub.kind != 0).then(|| format!("joint {}", sub.joint));
    let chip = joint.as_ref().map_or(0.0, |j| width(j, 15.0) + 14.0);
    let x = ui.x + ui.w - chip - 6.0;
    let on_joint = joint.is_some() && ui.hot(x, chip, 20.0);
    let top = ui.y;
    if tab.pick == Some(Pick::Part(s)) {
        draw_rectangle(ui.x, top, ui.w, height, CHIP_ON);
    }
    if on_joint {
        ui.hovered = Some(Pick::Joint(sub.joint));
        ui.hint = Some("All parts that move with this joint id of the file; DromEd counts from 1. Click to keep them highlighted, again to stop.".into());
    } else if ui.hover(height, "Highlights this part. Click to keep it highlighted, again to stop.") {
        ui.hovered = Some(Pick::Part(s));
    }
    if ui.left {
        ui.clicked = ui.hovered.filter(|_| ui.hot(ui.x, ui.w, height)).or(ui.clicked);
    }
    if ui.shown(20.0) {
        draw_rectangle(ui.x + indent, top + 5.0, 9.0, 9.0, part_colour(&tab.model, s, view.mode));
        label(&fit(&format!("{s} {}", sub.name), ui.w - indent - 25.0 - chip, 15.0), ui.x + indent + 15.0, top + 15.0, 15.0, INK);
        if let Some(j) = &joint {
            let picked = tab.pick == Some(Pick::Joint(sub.joint));
            draw_rectangle(x, top, chip, 19.0, if picked { CHIP_ON } else { CHIP });
            label(j, x + 7.0, top + 15.0, 15.0, if picked || on_joint { ACCENT } else { INK });
        }
    }
    ui.y += 20.0;
    ui.row(&motion, indent + 15.0, 13.0, DIM);
    ui.y = top + height + 2.0;
}

/// The side panel. Returns what a click in the texture section asks for.
fn side_panel(ui: &mut Ui, tab: &Tab, view: &mut View, sections: &mut Sections, rename: Option<&(usize, String)>) -> Option<Act> {
    let m = &tab.model;
    let level = view.level;
    let mut act = None;
    let mut target = None;
    draw_rectangle(ui.x, ui.top, ui.w, ui.bottom - ui.top, PANEL_BG);
    ui.y = ui.top - sections.scroll;
    // the changes and their buttons stay at the bottom, whatever is scrolled
    let end = ui.bottom;
    let footer = view.edit || tab.dirty();
    if footer {
        ui.bottom -= 54.0;
    }

    if sections.header(ui, MODEL, "MODEL", level, &mut target) {
        ui.row(&tab.name(), 8.0, 16.0, INK);
        let plural = |n: usize, what: &str| format!("{n} {what}{}", if n == 1 { "" } else { "s" });
        ui.row(&format!("{}, {}", plural(m.polys.len(), "polygon"), plural(m.subs.len(), "part")), 8.0, 15.0, INK);
        let far = m.polys.iter().map(|p| p.offset).chain(m.nodes.iter().map(|n| n.offset)).max().unwrap_or(0);
        let (top, used) = (ui.y, (far * 100).div_ceil(LIMIT));
        if ui.hot(ui.x, ui.w, 20.0) {
            ui.hint = Some("The game reaches polygons and nodes only up to byte 65535 of their chunk.".into());
        }
        ui.y = top;
        ui.row(&format!("Engine limit: {used}% used"), 8.0, 15.0, if m.over_limit { WARN } else { INK });
        if level == 2 {
            for s in [
                format!("name in file: {}", m.name),
                format!("{} vertices, {}", m.verts.len(), plural(m.materials.len(), "material")),
                format!("polygon chunk: {} bytes", m.pgon_bytes),
                format!("node chunk: {} bytes", m.node_bytes),
                format!("format version {}, radius {:.2}", m.version, m.radius),
            ] {
                ui.row(&s, 8.0, 13.0, DIM);
            }
            ui.row(VERSION, 8.0, 13.0, DIM);
        }
    }

    if sections.header(ui, VIEW, "VIEW", level, &mut target) {
        let shows = ["Textured", "Colour per polygon", "Colour per part", "Colour per material", "Wireframe", "Colour per joint"];
        match ui.stepper("Show", "m", shows[view.mode], "Colour per material", "What the polygons show (key m).") {
            1 => ui.keys.push(KeyCode::M),
            -1 => view.mode = (view.mode + MODES.len() - 1) % MODES.len(),
            _ => {}
        }
        for (text, name, on, key, hint) in [
            ("Reverse paint order", "r", view.reverse, KeyCode::R, "Paints back to front reversed. If the picture changes, order matters in this view."),
            ("Depth buffer", "0", view.depth, KeyCode::Key0, "On = how the game draws an ordinary object: glass and soft-edged pictures hide what comes after them. Off = one with Transparency (alpha) set: in file order."),
            ("Show back faces", "g", !view.cull, KeyCode::G, "Also paints polygons that face away (key g)."),
            ("See-through glass", "space", view.blend, KeyCode::Space, "Blends translucent materials (key space)."),
        ] {
            if ui.toggle(text, name, on, hint) {
                ui.keys.push(key);
            }
        }
        let step = ui.stepper("Joints", "x", ["Off", "Model's range", "Test range"][view.joints], "Model's range", "Off, the range stored in the model, or a fixed test range (key x).");
        if step == 1 {
            ui.keys.push(KeyCode::X);
        } else if step == -1 {
            view.joints = (view.joints + JOINTS.len() - 1) % JOINTS.len();
            (view.phase, view.hold) = (View::default().phase, None);
        }
        if ui.toggle("Hold", "X", view.joints > 0 && view.hold.is_some(), "Stops the joints where they are (key X).") && view.joints > 0 {
            view.hold = if view.hold.is_some() { None } else { Some((view.phase.sin() + 1.0) / 2.0) };
        }
        let overlays = ["None", "Parts and joints", "Vhots", "Normals", "Bounds"];
        match ui.stepper("Overlay", "y", overlays[view.info], "Parts and joints", "Extra lines and names drawn over the model (key y).") {
            1 => ui.keys.push(KeyCode::Y),
            -1 => view.info = (view.info + INFO.len() - 1) % INFO.len(),
            _ => {}
        }
        if ui.toggle("NewDark rendering", "n", view.maps, "Draws the .mtl materials: bumps, highlights, glow and reflections. Not checked against the game.") {
            ui.keys.push(KeyCode::N);
        }
        if level == 2 {
            if ui.toggle("Full bright", "7", view.fullbright, "No shading: every polygon at full brightness (key 7).") {
                ui.keys.push(KeyCode::Key7);
            }
            let degrees = |a: f32| format!("{:.0}°", (a.to_degrees() * 10.0).round() / 10.0);
            for (name, key, value, down, up, hint) in [
                ("Light heading", "3 4", degrees(view.light.0), KeyCode::Key4, KeyCode::Key3, "Where the light comes from, around the model (keys 3 4)."),
                ("Light pitch", "5 6", degrees(view.light.1), KeyCode::Key6, KeyCode::Key5, "How high the light stands (keys 5 6)."),
                ("Ambient light", "1 2", format!("{:.1}", 1.0 - view.diffuse), KeyCode::Key1, KeyCode::Key2, "How bright the sides turned away from the light are: 0 dark, 1 as bright as the rest (keys 1 2)."),
                ("Background", "b v", BACKGROUNDS.iter().find(|b| b.1 == view.back).map_or("custom", |b| b.0).to_string(), KeyCode::V, KeyCode::B, "The colour behind the model (keys b v)."),
            ] {
                match ui.stepper(name, key, &value, "magenta", hint) {
                    1 => ui.keys.push(up),
                    -1 => ui.keys.push(down),
                    _ => {}
                }
            }
            if view.maps {
                match ui.stepper("Channel", "F2", CHANNELS[view.channel], "specular", "Shows one input of the NewDark shading (key f2).") {
                    1 => ui.keys.push(KeyCode::F2),
                    -1 => view.channel = (view.channel + CHANNELS.len() - 1) % CHANNELS.len(),
                    _ => {}
                }
                if ui.toggle("Green points up", "F3", view.green_up, "Which way green points in a normal map (key f3).") {
                    ui.keys.push(KeyCode::F3);
                }
            }
        }
        ui.y += 3.0;
        let (x, hit) = (ui.x + 8.0, ui.hot(ui.x, ui.w, 20.0));
        if ui.shown(20.0) && ui.chip(x, ui.y, "Reset view (c)", CHIP, Some("Turns, moves, zoom and paint settings back to the start (key c).")).0 && hit {
            ui.keys.push(KeyCode::C);
        }
        ui.y += 23.0;
    }

    let warnings = tab.warnings();
    if !warnings.is_empty() && sections.header(ui, WARNINGS, &format!("WARNINGS ({})", warnings.len()), level, &mut target) {
        for w in &warnings {
            let missing = m.materials.iter().zip(&tab.slots).position(|(mat, slot)| {
                mat.kind == 0 && slot.texture.is_none() && *w == format!("texture {}: {}", mat.name, slot.note)
            });
            let height = wrap(w, ui.w - 16.0, 15.0).len() as f32 * 20.0;
            if let Some(i) = missing {
                if ui.hover(height, "Click to choose a file for this texture.") {
                    ui.hovered = Some(Pick::Slot(m.materials[i].slot as u16));
                    if ui.left {
                        act = Some(Act::Texture(i, false));
                    }
                }
            }
            ui.row(w, 8.0, 15.0, WARN);
            ui.y += 4.0;
        }
    }

    if sections.header(ui, PARTS, &format!("PARTS ({})", m.subs.len()), level, &mut target) {
        for s in 0..m.subs.len() {
            part_row(ui, tab, view, s);
        }
    }

    let textures = ui.y;
    if sections.header(ui, TEXTURES, &format!("TEXTURES ({})", tab.slots.len()), level, &mut target) {
        for i in 0..tab.slots.len() {
            let start = ui.y;
            texture_row(ui, tab, view, i, rename, &mut act);
            ui.place((i, None), start);
            ui.y += 6.0;
        }
        if tab.reflects() || tab.around_chosen {
            let start = ui.y;
            let text = match &tab.around {
                Some((_, f)) => format!("Surroundings: {} ({})", file_name(f), if tab.around_chosen { "chosen" } else { "found in envmaps" }),
                None if tab.around_several => "Surroundings: plain sky (several pictures in envmaps: click to choose)".into(),
                None => "Surroundings: plain sky (stand-in)".into(),
            };
            if let Some((t, _)) = tab.around.as_ref().filter(|_| ui.shown(24.0)) {
                small_picture(t, ui.x + 8.0, start + 1.0);
            }
            pick_line(ui, &text, if tab.around.is_some() { 36.0 } else { 8.0 }, INK, "What reflections show if the .mtl names no picture. Click: a cube map (dds) or a picture. Right-click: the automatic one.", &mut act, Act::Around);
            ui.y = ui.y.max(start + 25.0);
            ui.place(AROUND, start);
        }
        ui.row("Drop a picture onto a texture or a map, a .mtl onto its texture. Right-click: search again", 8.0, 13.0, DIM);
    }

    // the header alone, at the edge, is not "seen": a row has to show
    sections.textures_seen = textures < ui.bottom - 70.0 && ui.y > ui.top + 40.0;
    let content = ui.y + sections.scroll - ui.top + 8.0;
    sections.scroll = target.unwrap_or(sections.scroll).clamp(0.0, (content - (ui.bottom - ui.top)).max(0.0));
    sections.reveal = None;

    if footer {
        self::footer(ui, tab, end, &mut act);
    }
    act
}

/// The changes and their buttons at the bottom of a panel, from `ui.bottom` to `end`.
fn footer(ui: &mut Ui, tab: &Tab, end: f32, act: &mut Option<Act>) {
    let (y, changes) = (ui.bottom, tab.changes());
    draw_rectangle(ui.x, y, ui.w, end - y, BAR_BG);
    draw_line(ui.x, y, ui.x + ui.w, y, 2.0, if tab.dirty() { WARN } else { CHIP });
    let (text, colour) = match changes.len() {
        _ if !tab.dirty() => ("No changes yet".to_string(), DIM),
        1 => ("1 change, not written yet".to_string(), WARN),
        n => (format!("{n} changes, not written yet"), WARN),
    };
    label(&fit(&text, ui.w - 14.0, 15.0), ui.x + 8.0, y + 19.0, 15.0, colour);
    if tab.dirty() {
        // the buttons are at the end of the panel, which the caller's part ends before
        let bottom = std::mem::replace(&mut ui.bottom, end);
        let (save, w) = ui.chip(ui.x + 8.0, y + 28.0, "Save… (ctrl+s)", GREEN_FILL, Some("Lists the changes and asks before it writes."));
        if save {
            ui.keys.push(KeyCode::S);
        }
        if ui.chip(ui.x + 14.0 + w, y + 28.0, "Discard…", CHIP, Some("Lists the changes and asks before it drops them.")).0 {
            *act = Some(Act::Discard);
        }
        ui.bottom = bottom;
    } else {
        label("Save…  Discard…", ui.x + 15.0, y + 43.0, 15.0, DIM);
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// A line that a click or right click turns into `act(true if right)`.
fn pick_line(ui: &mut Ui, s: &str, indent: f32, colour: Color, hint: &'static str, act: &mut Option<Act>, what: impl Fn(bool) -> Act) {
    let height = wrap(s, ui.w - indent - 8.0, 13.0).len() as f32 * 18.0;
    if ui.hover(height, hint) && (ui.left || ui.right) {
        *act = Some(what(ui.right));
    }
    ui.row(s, indent, 13.0, colour);
}

/// A map's picture beside its line; of a cube map one side (Z+).
fn small_picture(t: &Texture2D, x: f32, y: f32) {
    let source = is_cube(t).then(|| Rect::new(0.0, 4.0 * t.width(), t.width(), t.width()));
    draw_texture_ex(t, x, y, WHITE, DrawTextureParams { dest_size: Some(vec2(22.0, 22.0)), source, ..Default::default() });
}

fn texture_row(ui: &mut Ui, tab: &Tab, view: &View, i: usize, rename: Option<&(usize, String)>, act: &mut Option<Act>) {
    let (mat, slot) = (&tab.model.materials[i], &tab.slots[i]);
    let missing = mat.kind == 0 && slot.texture.is_none();
    let first = match (&slot.file, &slot.texture) {
        (Some(f), Some(_)) => format!("{}, {}", file_name(f), slot.note.replace('x', "×")),
        _ if mat.kind != 0 => format!("{}: colour", mat.name),
        (None, _) => format!("{}: not found. Click to choose.", mat.name),
        _ => format!("{}: {}. Click to choose.", mat.name, slot.note),
    };
    let first = format!("{first}{}", if slot.replaced { " (replaced)" } else { "" });
    let mut lines = vec![(first, 15.0, if missing { WARN } else { INK })];
    if mat.trans > 0.0 && mat.trans < 1.0 {
        lines.push((format!("opacity {:.2}", mat.trans), 13.0, DIM));
    }
    let renamed = tab.renamed(i);
    if view.level == 2 || view.edit || renamed {
        let mark = if renamed { " *" } else { "" };
        lines.push((format!("slot {}, material {}{mark}", mat.slot, mat.name), 13.0, if renamed { WARN } else { DIM }));
    }
    let height = lines.iter().map(|(s, size, _)| wrap(s, ui.w - 58.0, *size).len() as f32 * (size + 5.0)).sum::<f32>().max(40.0) + 4.0;
    let about = "Click: another picture. Shift+click: keep the highlight. Right-click: search again.";
    // the whole path of the file in use
    let about = match &slot.file {
        Some(f) => format!("{}  {about}", std::path::absolute(f).unwrap_or_else(|_| f.clone()).display()),
        None => about.into(),
    };
    // not the numbers below: they are tuned by eye, on the undimmed model
    let pick = Pick::Slot(mat.slot as u16);
    if tab.pick == Some(pick) {
        draw_rectangle(ui.x, ui.y, ui.w, height, CHIP_ON);
    }
    if ui.hover(height, &about) {
        ui.hovered = Some(pick);
        if ui.left && ui.shift {
            ui.clicked = Some(pick);
        } else if ui.left || ui.right {
            *act = Some(Act::Texture(i, ui.right));
        }
    }
    let top = ui.y;
    if ui.shown(height) {
        match &slot.texture {
            Some(t) => draw_texture_ex(t, ui.x + 8.0, top + 3.0, WHITE, DrawTextureParams { dest_size: Some(vec2(36.0, 36.0)), ..Default::default() }),
            None => draw_rectangle(ui.x + 8.0, top + 3.0, 36.0, 36.0, if mat.kind == 1 { Color::from_hex(mat.argb & 0xFFFFFF) } else { MAGENTA }),
        }
    }
    for (s, size, colour) in &lines {
        ui.row(s, 50.0, *size, *colour);
    }
    ui.y = top + height;

    if view.edit {
        if let Some((_, typed)) = rename.filter(|r| r.0 == i) {
            let (x, w) = (ui.x + 50.0, ui.w - 56.0);
            ui.in_field |= ui.left && ui.hot(x, w, 22.0);
            draw_rectangle(x, ui.y, w, 22.0, BLACK);
            draw_rectangle_lines(x, ui.y, w, 22.0, 2.0, ACCENT);
            label(&fit(&format!("{typed}_"), w - 8.0, 15.0), x + 4.0, ui.y + 16.0, 15.0, INK);
            ui.y += 24.0;
            if typed.len() >= NAME_MAX {
                ui.row(&format!("{NAME_MAX} characters at most, extension included: no room for more."), 50.0, 13.0, WARN);
            }
            ui.row(&format!("Enter: rename. Esc: cancel. {}/{NAME_MAX}", typed.len()), 50.0, 13.0, DIM);
        } else {
            let hit = ui.hot(ui.x + 50.0, ui.w - 50.0, 20.0);
            if ui.shown(20.0) && ui.chip(ui.x + 50.0, ui.y, "Rename…", CHIP, Some("A new name for this material, at most 16 characters with the extension.")).0 && hit {
                *act = Some(Act::Rename(i));
            }
            ui.y += 23.0;
        }
    }

    let sh = tab.shading.get(i).and_then(Option::as_ref);
    // without a .mtl the line is only of use to somebody who works with them
    if mat.kind != 0 || (sh.is_none() && (slot.file.is_none() || (!view.maps && !view.edit && view.level < 2))) {
        return;
    }
    let open = tab.expanded[i] || view.level == 2;
    let replaced = |k: usize| if tab.over[i][k].is_some() { " (replaced)" } else { "" };
    let name = sh.map_or("no .mtl".to_string(), |s| {
        let mark = if s.dirty { " *" } else { "" };
        let new = if s.exists { "" } else { " (new)" };
        format!("{}{mark}{new}{}{}", file_name(&s.file), replaced(0), if s.mtl.draws() { "" } else { " (no shader lines)" })
    });
    // the marker opens and closes the row, the name picks another file
    if ui.hot(ui.x, 24.0, 18.0) {
        ui.hint = Some("Show or hide the material.".into());
        if ui.left {
            *act = Some(Act::Expand(i));
        }
    }
    if ui.shown(18.0) {
        label(if open { "v" } else { ">" }, ui.x + 10.0, ui.y + 13.0, 15.0, ACCENT);
    }
    let (x, w) = (ui.x, ui.w);
    let top = ui.y;
    let file = sh.is_some_and(|s| s.exists);
    // the builder, and right of it the way to the user's own editor for a file that is there
    let build = x + w - 6.0 - if file { 25.0 } else { 0.0 } - (width("edit", 15.0) + 14.0);
    let hit = ui.hot(build, x + w - build, 20.0);
    if ui.shown(20.0) && ui.chip(build, top, "edit", CHIP, Some("The material builder: every line a .mtl can have, shown on the model.")).0 && hit {
        *act = Some(Act::Build(i));
    }
    if file {
        let at = x + w - 28.0;
        let hit = ui.hot(at, 22.0, 20.0);
        if ui.shown(20.0) && ui.arrow(at, top, "Opens the .mtl in your own editor for these files. F5 reads it again afterwards.") && hit {
            *act = Some(Act::Edit(i));
        }
    }
    (ui.x, ui.w) = (x + 24.0, build - x - 28.0);
    pick_line(ui, &name, 0.0, INK, "Click: another .mtl for this session. Right-click: the automatic one.", act, |auto| Act::Material(i, auto));
    (ui.x, ui.w) = (x, w);
    ui.y = ui.y.max(top + 23.0);
    if !open {
        return;
    }
    let mtl = sh.map(|s| &s.mtl);
    let old_layers = mtl.is_some_and(Mtl::old_layers);
    let editable = view.edit && sh.is_none_or(|s| s.text.is_some()) && slot.file.is_some() && !old_layers;
    if sh.is_some() || editable {
        let map = |k: usize| sh.and_then(|s| s.maps[k].as_ref());
        for (k, (what, named)) in MAPS.into_iter().zip([mtl.and_then(|m| m.normal_map.as_ref()), mtl.and_then(|m| m.specular_map.as_ref()), mtl.and_then(|m| m.reflection().2)]).enumerate() {
            let around = k == 2 && tab.takes_around(i) && mtl.is_some_and(|m| m.reflection().0[0] != 0.0);
            let (text, colour) = match (map(k), named) {
                (Some((_, f)), _) if around => (format!("{what} map: {}, but Surroundings go first here", file_name(f)), INK),
                (Some((_, f)), _) => (format!("{what} map: {}{}", file_name(f), replaced(k + 1)), INK),
                (None, Some(n)) => (format!("{what} map {n}: not found"), WARN),
                (None, None) if around => (format!("{what} map: surroundings"), DIM),
                (None, None) => (format!("{what} map: none"), DIM),
            };
            let top = ui.y;
            if let Some((t, _)) = map(k).filter(|_| ui.shown(24.0)) {
                small_picture(t, ui.x + 24.0, top + 1.0);
            }
            pick_line(ui, &text, 52.0, colour, if view.edit { "Click: another picture, written into the .mtl by Save. Right-click: the .mtl as it is on disk." } else { "Click: another picture for this session (edit mode writes it into the .mtl). Right-click: the automatic one." }, act, |auto| Act::Map(i, k, auto));
            ui.y = ui.y.max(top + 25.0);
            ui.place((i, Some(k)), top);
        }
    }
    if editable {
        // the builder has these too: here only with Adv
        if view.level == 2 {
            if !view.maps {
                ui.row("NewDark rendering (n) is off: the model does not show these values", 24.0, 13.0, DIM);
            }
            let (mut now, mut was) = (mtl.cloned().unwrap_or_default(), sh.map_or_else(Mtl::default, |s| s.saved.clone()));
            // in line with the maps above
            (ui.x, ui.w) = (x + 16.0, w - 16.0);
            for (k, (name, ..)) in FIELDS.iter().enumerate() {
                let (v, old) = (*field(&mut now, k), *field(&mut was, k));
                let step = ui.stepper(&format!("{name}{}", if v != old { " *" } else { "" }), "", &number(v), "-0.00", "Click < or >: 0.05, with Shift 0.01. Shown at once, written by Save.");
                if step != 0 {
                    *act = Some(Act::Step(i, k, step as f32 * if ui.shift { 0.01 } else { 0.05 }));
                }
            }
            (ui.x, ui.w) = (x, w);
        }
    } else if let Some(m) = mtl {
        let d = Mtl::default();
        let list = |v: &[f32]| v.iter().map(|&v| number(v)).collect::<Vec<_>>().join(" ");
        for (key, new, usual) in [
            ("normal", std::slice::from_ref(&m.normal), std::slice::from_ref(&d.normal)), ("specular", &m.specular[..], &d.specular[..]),
            ("gloss", &m.gloss, &d.gloss), ("illumination", &m.illumination, &d.illumination), ("diffuse", &m.diffuse, &d.diffuse),
            ("height", &m.height, &d.height), ("reflection", &m.reflection().0, &d.environment), ("tile", &m.tile_factor, &d.tile_factor),
        ] {
            if new != usual {
                let exponent = match Mtl::exponent(m.gloss[0]) {
                    _ if key != "gloss" => String::new(),
                    e if e > 10_000.0 => " (exponent over 10000)".into(),
                    e => format!(" (exponent {e:.0})"),
                };
                ui.row(&format!("{key} {}{exponent}", list(new)), 24.0, 13.0, INK);
            }
        }
        if m.force_opaque {
            ui.row("force_opaque", 24.0, 13.0, INK);
        }
        if view.edit && old_layers {
            ui.row("older material layers: change them with edit, above", 24.0, 13.0, DIM);
        }
    }
    for note in sh.iter().flat_map(|s| &s.notes) {
        ui.row(note, 24.0, 13.0, DIM);
    }
}

const OPEN: &str = "Open a .bin model (ctrl+o).";

/// The key list as a table of two columns, scrolled to line `top`. Returns `top` as far as there are lines.
fn key_list(top: f32) -> f32 {
    let (sw, sh) = (screen_width(), screen_height());
    let (w, keys, row) = (660.0f32.min(sw - 8.0), 150.0, 20.0);
    let mut lines: Vec<(&str, String)> = Vec::new(); // a heading has no text beside it
    for l in KEYS.lines() {
        match l.split_once("  ").map(|_| l.split_at(18)) {
            Some((key, text)) => {
                for (n, part) in wrap(text, w - keys - 36.0, 15.0).into_iter().enumerate() {
                    lines.push((if n == 0 { key.trim_end() } else { "" }, part));
                }
            }
            None => lines.push((l, String::new())),
        }
    }
    let shown = (((sh - 24.0 - 74.0) / row) as usize).clamp(1, lines.len());
    let top = top.clamp(0.0, (lines.len() - shown) as f32);
    let h = shown as f32 * row + 74.0;
    let (x, y) = (((sw - w) / 2.0).floor(), ((sh - h) / 2.0).max(0.0).floor());
    draw_rectangle(0.0, 0.0, sw, sh, Color::new(0.0, 0.0, 0.0, 0.4));
    draw_rectangle(x, y, w, h, PANEL_BG);
    label("Viewer2 keys", x + 14.0, y + 26.0, 19.0, WHITE);
    for (n, (key, text)) in lines.iter().skip(top as usize).take(shown).enumerate() {
        let y = y + 40.0 + row * n as f32;
        if text.is_empty() {
            draw_rectangle(x, y, w, row, BAR_BG);
        }
        label(key, x + 14.0, y + 15.0, 15.0, if text.is_empty() { ACCENT } else { WHITE });
        label(text, x + 14.0 + keys, y + 15.0, 15.0, INK);
    }
    let more = lines.len() - shown - top as usize;
    let end = if shown < lines.len() { format!("Wheel scrolls ({more} more below). Click closes.") } else { "Click or esc closes.".into() };
    label(&fit(&end, w - 28.0, 13.0), x + 14.0, y + h - 12.0, 13.0, DIM);
    if shown < lines.len() {
        let (track, all) = (shown as f32 * row, lines.len() as f32);
        draw_rectangle(x + w - 8.0, y + 40.0, 6.0, track, BAR_BG);
        draw_rectangle(x + w - 8.0, y + 40.0 + track * top / all, 6.0, track * shown as f32 / all, CHIP_ON);
    }
    top
}

/// Tabs on the left, buttons on the right. Returns the tab whose `x` was clicked.
fn top_bar(ui: &mut Ui, tabs: &[Tab], active: &mut usize, view: &View) -> Option<usize> {
    let sw = screen_width();
    draw_rectangle(0.0, 0.0, sw, BAR, BAR_BG);
    // (text, key, hint, what a click presses); the keys are written where the tabs keep enough room
    let on = |on: bool, name: &str| format!("[{}] {name}", if on { "x" } else { " " });
    let mut buttons = vec![
        (on(view.edit, "Edit"), "F6", "Edit mode: rename textures and change .mtl files (f6). Adv shows the numbers here.", KeyCode::F6),
        (on(view.level > 0, "Panel"), "F4", "Shows or hides the side panel (f4).", KeyCode::F4),
        (on(view.level == 2, "Adv"), "F7", "Advanced: more numbers and settings in the panel (f7).", KeyCode::F7),
        ("Keys".into(), "F1", "All keys (f1).", KeyCode::F1),
    ];
    if sw >= 700.0 {
        buttons.insert(0, ("Open".into(), "ctrl+o", OPEN, KeyCode::O)); // in a narrow window the + of the tabs is enough
    }
    // the panel has its own, at the bottom
    if view.level == 0 && tabs.get(*active).is_some_and(Tab::dirty) {
        buttons.insert(0, ("Save…".into(), "ctrl+s", "Unsaved changes: choose what to write (ctrl+s).", KeyCode::S));
    }
    let buttons: Vec<_> = buttons.into_iter()
        .map(|(name, key, hint, code)| (if sw >= 1000.0 || code == KeyCode::F1 { format!("{name} ({key})") } else { name }, hint, code)).collect();
    let mut right = sw - buttons.iter().map(|b| width(&b.0, 15.0) + 17.0).sum::<f32>() - 1.0;
    let room = right - 8.0 - 26.0; // the + after the last tab
    for (name, hint, key) in buttons {
        let (hit, w) = ui.chip(right, 2.0, &name, CHIP, Some(hint));
        if hit {
            ui.keys.push(key);
        }
        right += w + 3.0;
    }

    let names: Vec<String> = tabs.iter().map(|t| format!("{}{}", t.name(), if t.dirty() { "*" } else { "" })).collect();
    let mut widths: Vec<f32> = names.iter().map(|n| (width(n, 15.0) + 34.0).min(200.0)).collect();
    let all = widths.iter().map(|w| w + 3.0).sum::<f32>() <= room;
    let room = if all { room } else { room - 76.0 }; // for the "N more" chip
    widths.iter_mut().for_each(|w| *w = w.min(room - 3.0).max(30.0));
    // the first tab shown: as far left as leaves the active one visible
    let mut first = 0;
    while first < *active && widths[first..=*active].iter().map(|w| w + 3.0).sum::<f32>() > room {
        first += 1;
    }
    let (mut x, mut shown, mut close) = (4.0, 0, None);
    for (i, tab) in tabs.iter().enumerate().skip(first) {
        let w = widths[i];
        if shown > 0 && x + w > room + 4.0 {
            break;
        }
        shown += 1;
        draw_rectangle(x, 2.0, w, BAR - 2.0, if i == *active { CHIP_ON } else { CHIP });
        label(&fit(&names[i], w - 30.0, 15.0), x + 6.0, 17.0, 15.0, if tab.model.over_limit { WARN } else { INK });
        label("x", x + w - 16.0, 17.0, 15.0, INK);
        if ui.over(x, 0.0, w, BAR) && ui.left {
            if ui.mouse.x > x + w - 20.0 { close = Some(i) } else { *active = i }
        }
        x += w + 3.0;
    }
    if shown < tabs.len() {
        let next = (first + shown) % tabs.len();
        let (hit, w) = ui.chip(x, 2.0, &format!("{} more", tabs.len() - shown), CHIP, Some("More models: click for the next hidden one (h or tab)."));
        if hit {
            *active = next;
        }
        x += w + 3.0;
    }
    if ui.chip(x, 2.0, "+", CHIP, Some(OPEN)).0 {
        ui.keys.push(KeyCode::O);
    }
    close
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
uniform sampler2D Texture; uniform sampler2D NormalMap; uniform sampler2D SpecMap; uniform sampler2D EnvMap;
uniform vec3 Eye; uniform vec3 Sun;
uniform vec4 Light;      // ambient, diffuse, normal map strength, green sign
uniform vec4 Spec;       // intensity, factor, metal, glow of the .bin material
uniform vec4 GlossIllum; // gloss intensity, factor, illumination intensity, factor
uniform vec4 Height;     // scale, centre, force_opaque, channel to show
uniform vec4 Diffuse;    // intensity, factor, tile u, tile v
uniform vec4 Env;        // reflection intensity, factor, incidence, blur
uniform vec4 Around;     // pixels of a cube map's side (0: a 2D picture), scale of a 2D picture, 1: the older env_map, 1: a pixel of the texture is there or not
vec3 around(vec3 r, vec3 face) {
    if (Around.x == 0.0) {
        // seen in DromEd (NewDark 1.27): along the axis the face looks to most, wherever the eye is. u goes with the
        // smaller of the normal's x and z, v against the smaller of the other one and y
        vec3 a = abs(face);
        bool x = a.x < a.z - 0.001;
        float u = x ? r.x : r.z, v = (x ? a.z : a.x) < a.y ? (x ? r.z : r.x) : r.y;
        return texture2D(EnvMap, vec2(u, -v) * 0.5 * Around.y + 0.5).rgb;
    }
    // Direct3D's sides as seen in DromEd (NewDark 1.27): X+ toward -y, Y+ up, Z+ toward +x
    vec3 d = vec3(-r.y, r.z, r.x), a = abs(d);
    float side; vec2 p;
    if (a.x >= a.y && a.x >= a.z) { side = d.x > 0.0 ? 0.0 : 1.0; p = vec2(d.x > 0.0 ? -d.z : d.z, -d.y) / a.x; }
    else if (a.y >= a.z) { side = d.y > 0.0 ? 2.0 : 3.0; p = vec2(d.x, d.y > 0.0 ? d.z : -d.z) / a.y; }
    else { side = d.z > 0.0 ? 4.0 : 5.0; p = vec2(d.z > 0.0 ? d.x : -d.x, -d.y) / a.z; }
    p = clamp(p * 0.5 + 0.5, 0.5 / Around.x, 1.0 - 0.5 / Around.x); // not into the next side
    return texture2D(EnvMap, vec2(p.x, (side + p.y) / 6.0)).rgb;
}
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
        m = normalize(mix(vec3(0.0, 0.0, 1.0), normalize(m), Light.z));
        n = normalize(T * m.x + B * m.y * Light.w + n0 * m.z);
    }
    vec4 tex = texture2D(Texture, st); vec4 s = texture2D(SpecMap, st);
    float alpha = mix(tex.a * tint.a, 1.0, Height.z);
    if (Around.w > 0.0 && Height.z == 0.0) { if (tex.a < 0.5) discard; alpha = tint.a; }
    vec3 albedo = Diffuse.x * mix(vec3(1.0), tex.rgb, Diffuse.y) * tint.rgb;
    float strength = Spec.x * mix(1.0, s.r, Spec.y);
    float gloss = GlossIllum.x * mix(1.0, s.g, GlossIllum.y);
    float glow = GlossIllum.z * mix(1.0, s.a, GlossIllum.w);
    float e = 2.0 / pow(clamp(1.0 - gloss, 0.01, 1.0), 4.0) - 2.0;
    float nl = max(dot(n, Sun), 0.0);
    float highlight = strength * (e + 8.0) / 25.1327 * pow(max(dot(n, normalize(Sun + V)), 0.0001), e) * nl * Light.y;
    float light = mix(1.0, max(min(Light.x + Light.y * nl, 1.0), Spec.w), lit);
    vec3 colour = albedo * (light + glow) + mix(vec3(1.0), albedo, Spec.z) * highlight * lit;
    float mirror = Env.x * mix(1.0, s.b, Env.y) * mix(1.0, 1.0 - clamp(dot(n, V), 0.0, 1.0), Env.z);
    vec3 seen = vec3(0.0);
    if (mirror > 0.0) {
        // env_map: one direction per face, not smooth (seen in DromEd, NewDark 1.27)
        vec3 face = cross(dp1, dp2);
        face = dot(face, face) > 0.0 ? normalize(face) : n;
        vec3 r = reflect(-V, Around.z > 0.0 ? face : n);
        float soft = Env.w * clamp(1.0 - gloss, 0.0, 1.0);
        if (soft < 0.004) seen = around(r, face);
        else {
            // the mean of a cone around the mirrored direction
            vec3 a1 = normalize(cross(r, abs(r.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))), a2 = cross(r, a1);
            for (int k = 0; k < 32; k++) {
                float f = float(k) + 0.5, turn = f * 2.39996;
                seen += around(r + (a1 * cos(turn) + a2 * sin(turn)) * soft * sqrt(f / 32.0), face) / 32.0;
            }
        }
    }
    vec3 reflected = seen * mirror * mix(vec3(1.0), albedo, Spec.z) * tint.r; // tint: grey where --highlight dims
    colour += reflected;
    int channel = int(Height.w + 0.5);
    if (channel == 1) colour = n * 0.5 + 0.5;
    if (channel == 2) colour = vec3(strength);
    if (channel == 3) colour = vec3(gloss);
    if (channel == 4) colour = vec3(glow);
    if (channel == 5) colour = vec3(h);
    if (channel == 6) colour = reflected;
    gl_FragColor = vec4(colour, alpha);
}";

/// The usual drawing with a depth buffer for pictures with plain holes: a pixel is there or not, so order does not matter.
fn load_holes() -> Option<Material> {
    let program = ShaderSource::Glsl {
        vertex: "#version 100
attribute vec3 position; attribute vec2 texcoord; attribute vec4 color0;
uniform mat4 Model; uniform mat4 Projection;
varying lowp vec4 tint; varying highp vec2 uv;
void main() { gl_Position = Projection * Model * vec4(position, 1.0); tint = color0 / 255.0; uv = texcoord; }",
        fragment: "#version 100
precision mediump float;
varying lowp vec4 tint; varying highp vec2 uv;
uniform sampler2D Texture;
void main() { vec4 t = texture2D(Texture, uv); if (t.a < 0.5) discard; gl_FragColor = tint * vec4(t.rgb, 1.0); }",
    };
    let pipeline_params = PipelineParams { color_blend: Some(alpha_blend()), depth_test: Comparison::LessOrEqual, depth_write: true, ..Default::default() };
    load_material(program, MaterialParams { pipeline_params, ..Default::default() }).inspect_err(|e| eprintln!("error: holes hide what is behind them in depth buffer mode: {e}")).ok()
}

fn alpha_blend() -> BlendState {
    BlendState::new(Equation::Add, BlendFactor::Value(BlendValue::SourceAlpha), BlendFactor::OneMinusValue(BlendValue::SourceAlpha))
}

fn load_hwtl() -> Option<Hwtl> {
    let program = |depth: bool| {
        let uniforms = ["Light", "Spec", "GlossIllum", "Height", "Diffuse", "Env", "Around"].iter().map(|n| UniformDesc::new(n, UniformType::Float4))
            .chain(["Eye", "Sun"].iter().map(|n| UniformDesc::new(n, UniformType::Float3))).collect();
        let pipeline_params = PipelineParams {
            color_blend: Some(alpha_blend()),
            depth_test: if depth { Comparison::LessOrEqual } else { Comparison::Always },
            depth_write: depth,
            ..Default::default()
        };
        load_material(
            ShaderSource::Glsl { vertex: HWTL_VERTEX, fragment: HWTL_FRAGMENT },
            MaterialParams { uniforms, textures: vec!["NormalMap".into(), "SpecMap".into(), "EnvMap".into()], pipeline_params },
        )
    };
    match (program(false), program(true)) {
        (Ok(paint), Ok(depth)) => Some(Hwtl {
            paint,
            depth,
            flat: texture_from(&image::RgbaImage::from_pixel(1, 1, image::Rgba([128, 128, 255, 255]))),
            white: texture_from(&image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))),
            sky: plain_sky(),
        }),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("error: --hwtl: this graphics driver rejects the shading program, drawing as usual: {e}");
            None
        }
    }
}

fn parse_args() -> Result<(Job, View), String> {
    let (mut job, mut view) = (Job { dialog: true, frames: 48, fps: 15.0, ..Default::default() }, View::default());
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
            "-V" | "--version" => {
                println!("{VERSION}");
                std::process::exit(0)
            }
            "--edit" => view.edit = true,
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
            "--highlight" => {
                let v = value()?;
                job.pick = Some(Pick::parse(&v).ok_or(format!("--highlight {v}: write part=N, joint=N or slot=N"))?);
            }
            "--channel" => view.channel = choice(value()?, &CHANNELS)?,
            "--env" => job.env = Some(value()?.into()),
            "--builder" => {
                job.builder = Some(value()?);
                (job.hwtl, view.maps) = (true, true);
            }
            "--mtl-green" => view.green_up = choice(value()?, &["up", "down"])? == 0,
            "--no-dialog" => job.dialog = false,
            "--background" => {}
            "--ui" => job.ui = true,
            "--panel" => view.panel = true,
            "--level" => view.level = choice(value()?, &LEVELS)?,
            "--keys" => view.help = true,
            "--shot" => job.shot = Some(value()?.into()),
            "--turntable" => job.turntable = Some(value()?.into()),
            "--frames" => job.frames = (number(value()?)? as usize).clamp(2, 2000),
            "--swing" => job.swing = Some(number(value()?)?.to_radians()),
            "--tilt" => job.tilt = number(value()?)?.to_radians(),
            "--tumble" => job.tumble = number(value()?)?.round(),
            "--fps" => job.fps = number(value()?)?.clamp(1.0, 60.0),
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            // in full: a file dialog on Linux does not know our working folder
            _ => job.files.push(std::path::absolute(&a).unwrap_or(a.into())),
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

#[cfg(windows)]
#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(window: isize, verb: *const u16, file: *const u16, options: *const u16, folder: *const u16, show: i32) -> isize;
}

/// The window that had the keyboard before ours opened; 0 if we may keep it.
#[cfg(windows)]
static BEFORE: std::sync::atomic::AtomicIsize = std::sync::atomic::AtomicIsize::new(0);
#[cfg(windows)]
unsafe extern "system" {
    fn AttachConsole(process: u32) -> i32;
    fn VkKeyScanW(character: u16) -> i16;
    fn MapVirtualKeyW(code: u32, map: u32) -> u32;
    fn GetForegroundWindow() -> isize;
    fn SetForegroundWindow(window: isize) -> i32;
    fn GetActiveWindow() -> isize;
    fn GetWindowRect(window: isize, rect: *mut [i32; 4]) -> i32;
    fn MonitorFromWindow(window: isize, flags: u32) -> isize;
    fn GetMonitorInfoW(monitor: isize, info: *mut [i32; 10]) -> i32;
    fn SetWindowPos(window: isize, after: isize, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
}
/// The character the key lists print for a key, if the keyboard layout decides where it sits.
#[cfg(windows)]
fn printed(key: KeyCode) -> Option<char> {
    let letters = b"abcdefghijklmnopqrstuvwxyz";
    match key {
        KeyCode::Equal => Some('+'),
        KeyCode::Minus => Some('-'),
        k if (KeyCode::A as u16..=KeyCode::Z as u16).contains(&(k as u16)) => Some(letters[(k as u16 - KeyCode::A as u16) as usize] as char),
        _ => None,
    }
}

/// The name macroquad gives the key at a Windows scancode: the one a US keyboard has there.
#[cfg(windows)]
fn at_scancode(code: u32) -> Option<KeyCode> {
    use KeyCode::*;
    let row = |first: u32, keys: &[KeyCode]| code.checked_sub(first).and_then(|i| keys.get(i as usize).copied());
    row(0x0C, &[Minus, Equal])
        .or_else(|| row(0x10, &[Q, W, E, R, T, Y, U, I, O, P, LeftBracket, RightBracket]))
        .or_else(|| row(0x1E, &[A, S, D, F, G, H, J, K, L, Semicolon, Apostrophe, GraveAccent]))
        .or_else(|| row(0x2B, &[Backslash, Z, X, C, V, B, N, M, Comma, Period, Slash]))
}

/// The key to ask macroquad about for the one printed as `key`. It reports keys by place,
/// so on a German keyboard the key printed y arrives as `Z`.
fn labelled(key: KeyCode) -> KeyCode {
    #[cfg(windows)]
    if let Some(c) = printed(key) {
        // the low byte is the virtual key; -1 means the layout has no such character
        let found = unsafe { VkKeyScanW(c as u16) };
        if found != -1 {
            return at_scancode(unsafe { MapVirtualKeyW(found as u32 & 0xFF, 0) }).unwrap_or(key);
        }
    }
    // shortcut: elsewhere keys are taken as they come (X11 already follows the layout, macOS does not)
    key
}

/// Adds what was typed to a texture name, as far as the .bin has room for it.
fn type_name(name: &mut String, typed: &[char]) {
    for &c in typed.iter().filter(|c| !c.is_control()) {
        if name.len() + c.len_utf8() <= NAME_MAX {
            name.push(c);
        }
    }
}

/// Opens a .mtl with the program the user has for such files; Windows asks for one if there is none.
fn open_in_editor(file: &Path) {
    let file = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
    #[cfg(windows)]
    // on its own thread: Windows may take a while, or show the question
    std::thread::spawn(move || {
        use std::os::windows::ffi::OsStrExt;
        let wide = |s: &std::ffi::OsStr| s.encode_wide().chain([0]).collect::<Vec<u16>>();
        let (file, choose) = (wide(file.as_os_str()), wide("openas".as_ref()));
        // no verb: what a double click does; 31: no program for this kind of file; 1: show normally
        unsafe {
            if ShellExecuteW(0, std::ptr::null(), file.as_ptr(), std::ptr::null(), std::ptr::null(), 1) == 31 {
                ShellExecuteW(0, choose.as_ptr(), file.as_ptr(), std::ptr::null(), std::ptr::null(), 1);
            }
        }
    });
    #[cfg(not(windows))]
    if let Err(e) = std::process::Command::new(if cfg!(target_os = "macos") { "open" } else { "xdg-open" }).arg(&file).spawn() {
        eprintln!("error: cannot open {}: {e}", file.display());
    }
}

/// Windows opens the window anywhere, also partly under the taskbar: moves it, and makes it smaller unless its size
/// was asked for, so that all of it can be seen.
#[cfg(windows)]
fn keep_on_screen(window: isize, resize: bool) {
    let (mut r, mut info) = ([0i32; 4], [40i32, 0, 0, 0, 0, 0, 0, 0, 0, 0]); // size of the struct; monitor; work area; flags
    // 2: the nearest monitor; 0x14: keep the order of the windows, do not activate
    unsafe {
        if GetWindowRect(window, &mut r) != 0 && GetMonitorInfoW(MonitorFromWindow(window, 2), &mut info) != 0 {
            let [x, y, w, h] = inside(r, [info[5], info[6], info[7], info[8]], resize);
            SetWindowPos(window, 0, x, y, w, h, 0x14);
        }
    }
}

/// Left, top, width, height of window `r` moved into `area` (both left, top, right, bottom).
#[cfg(windows)]
fn inside(r: [i32; 4], area: [i32; 4], resize: bool) -> [i32; 4] {
    let mut out = [0; 4];
    for k in 0..2 {
        let (size, room) = (r[k + 2] - r[k], area[k + 2] - area[k]);
        out[k + 2] = if resize { size.min(room) } else { size };
        out[k] = r[k].min(area[k + 2] - out[k + 2]).max(area[k]);
    }
    out
}

/// A place in the texture list: the material, and which of its maps (None: its picture or .mtl).
type Place = (usize, Option<usize>);
const MAPS: [&str; 3] = ["normal", "specular", "reflection"];
/// The row of the surroundings, which belong to no material.
const AROUND: Place = (usize::MAX, None);

/// Where a dropped picture or .mtl goes.
fn drop_target(tab: &Tab, rows: &[(Place, Rect)], at: Option<Vec2>, file: &Path, mtl: bool) -> Option<Place> {
    let usable = |i: &usize| tab.model.materials[*i].kind == 0;
    // the maps' lines come before the row they are in
    let under = at.and_then(|p| rows.iter().find(|r| r.1.contains(p))).map(|r| r.0).filter(|p| if *p == AROUND { !mtl } else { usable(&p.0) });
    let named = || (0..tab.slots.len()).filter(usable).find(|&i| stem(&tab.model.materials[i].name) == stem(&file_name(file)));
    let only = || {
        let mut lacking = (0..tab.slots.len()).filter(usable).filter(|&i| {
            if mtl { tab.shading.get(i).is_none_or(Option::is_none) } else { tab.slots[i].texture.is_none() }
        });
        lacking.next().filter(|_| lacking.next().is_none())
    };
    under.map(|(i, map)| (i, map.filter(|_| !mtl))).or_else(|| named().or_else(only).map(|i| (i, None)))
}

/// A picture or a .mtl: it goes to a texture row, anything else is opened as a model.
fn for_a_row(f: &Path) -> bool {
    let ext = extension(f);
    ext == "mtl" || EXTENSIONS.contains(&ext.as_str())
}

fn extension(f: &Path) -> String {
    f.extension().unwrap_or_default().to_string_lossy().to_lowercase()
}

/// The command line; for `--help` or a mistake in it the program ends here.
fn arguments() -> (Job, View) {
    match parse_args() {
        Ok(x) => x,
        Err(e) if e.is_empty() => {
            println!("{USAGE}\nKeys:\n{KEYS}");
            std::process::exit(0)
        }
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            std::process::exit(2)
        }
    }
}

/// VIEWER2_TIMES is set: print where the time goes (docs/dev/viewer2.md, "Speed").
fn timed() -> bool {
    std::env::var_os("VIEWER2_TIMES").is_some()
}

/// Milliseconds since the program's first line, for the start's steps.
fn mark(what: &str) {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let ms = START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0;
    if timed() {
        eprintln!("time {ms:7.1} ms: {what}");
    }
}

fn window_conf() -> macroquad::conf::Conf {
    mark("start");
    // a windowed program has no console of its own: use the caller's, so that messages show
    #[cfg(windows)]
    unsafe { AttachConsole(u32::MAX) };
    // before there is a window: --help, --version and wrong options need none, and it takes most of a second
    arguments();
    let args: Vec<String> = std::env::args().collect();
    // a script run must not take the keyboard from whoever is typing
    #[cfg(windows)]
    if args.iter().any(|a| ["--shot", "--turntable", "--background"].contains(&a.as_str())) {
        BEFORE.store(unsafe { GetForegroundWindow() }, std::sync::atomic::Ordering::Relaxed);
    }
    let size = args.iter().position(|a| a == "--size").and_then(|i| args.get(i + 1))
        .and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    let (window_width, window_height) = size.unwrap_or((1100, 800));
    // Windows: a frame only when something happens, see the end of the loop in main. Elsewhere this was never tried.
    // For measuring (VIEWER2_TIMES) every frame is drawn, as fast as it goes
    let platform = miniquad::conf::Platform { blocking_event_loop: cfg!(windows) && !timed(), swap_interval: timed().then_some(0), ..Default::default() };
    let miniquad_conf = Conf { window_title: "Viewer2".into(), window_width, window_height, platform, ..Default::default() };
    // what ends the wait. Given a `Conf` alone, macroquad 0.4.16 leaves all of these off
    let update_on = macroquad::conf::UpdateTrigger {
        key_down: true, mouse_down: true, mouse_up: true, mouse_motion: true, mouse_wheel: true, ..Default::default()
    };
    macroquad::conf::Conf { miniquad_conf, update_on: Some(update_on), ..Default::default() }
}

/// The frame as top-down RGBA.
fn grab() -> image::RgbaImage {
    let shot = get_screen_data();
    let mut img = image::RgbaImage::from_raw(shot.width as u32, shot.height as u32, shot.bytes).unwrap();
    image::imageops::flip_vertical_in_place(&mut img);
    img.pixels_mut().for_each(|p| p[3] = 255);
    img
}

fn write_turntable(path: &Path, frames: Vec<image::RgbaImage>, fps: f32) -> Result<(), String> {
    let e = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    if path.extension().is_none() {
        // numbered pictures: another tool makes the video
        std::fs::create_dir_all(path).map_err(|x| e(&x))?;
        for (i, f) in frames.iter().enumerate() {
            f.save(path.join(format!("frame_{:04}.png", i + 1))).map_err(|x| e(&x))?;
        }
        return Ok(());
    }
    if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("gif")) {
        let mut gif = image::codecs::gif::GifEncoder::new_with_speed(std::fs::File::create(path).map_err(|x| e(&x))?, 10);
        gif.set_repeat(image::codecs::gif::Repeat::Infinite).map_err(|x| e(&x))?;
        let delay = image::Delay::from_numer_denom_ms((1000.0 / fps) as u32, 1);
        return gif.encode_frames(frames.into_iter().map(|f| image::Frame::from_parts(f, 0, 0, delay))).map_err(|x| e(&x));
    }
    // any other format: ffmpeg decides by the file name
    let (w, h) = frames[0].dimensions();
    let mut ffmpeg = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"])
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
    #[cfg(windows)]
    let mut window = unsafe { GetActiveWindow() };
    #[cfg(windows)]
    {
        let before = BEFORE.load(std::sync::atomic::Ordering::Relaxed);
        if before != 0 {
            // behind all other windows (1 = bottom; flags: keep size and place, do not activate), keyboard back
            unsafe { SetWindowPos(GetActiveWindow(), 1, 0, 0, 0, 0, 0x13) };
            unsafe { SetForegroundWindow(before) };
        }
        drag::listen(window);
    }
    mark("window open");
    let (mut job, mut view) = arguments();
    let start = View::default();
    let checker = texture_from(&image::RgbaImage::from_fn(16, 16, |x, y| {
        if (x / 4 + y / 4) % 2 == 0 { image::Rgba([230, 40, 200, 255]) } else { image::Rgba([40, 40, 40, 255]) }
    }));
    checker.set_filter(FilterMode::Nearest);
    let holes = load_holes();
    let mut hwtl = if job.hwtl { load_hwtl() } else { None };
    let mut tried_hwtl = job.hwtl;
    if job.hwtl && hwtl.is_none() {
        view.maps = false;
    }

    let mut tabs: Vec<Tab> = Vec::new();
    // text and, for a note, when it goes away; errors stay until dismissed
    let mut messages: Vec<(String, Option<f64>)> = Vec::new();
    let cannot_open = |f: &Path, e: &str| {
        let reason = e.strip_prefix(&format!("{}: ", f.display())).unwrap_or(e);
        (format!("Could not open {}: {reason}", f.file_name().unwrap_or_default().to_string_lossy()), None)
    };
    let mut active = 0;
    let batch = job.shot.is_some() || job.turntable.is_some();
    #[cfg(windows)]
    let resize = !std::env::args().any(|a| a == "--size");
    #[cfg(windows)]
    if !batch && window != 0 {
        keep_on_screen(window, resize);
    }
    job.materials = !batch || job.ui || job.hwtl;
    for f in &job.files {
        match Tab::open(f, &job) {
            Ok(t) => tabs.push(t),
            Err(e) => {
                eprintln!("error: {e}");
                if batch {
                    std::process::exit(1);
                }
                messages.push(cannot_open(f, &e));
            }
        }
    }
    mark("models read");
    let mut frame = 0usize;
    let mut frames = Vec::new();
    let (heading0, pitch0) = (view.heading, view.pitch);
    let mut shots = 0;
    let mut sections = Sections { open: [None; 5], reveal: None, scroll: 0.0, textures_seen: false };
    if view.panel || view.edit {
        sections.show(TEXTURES, &mut view);
    }
    let mut queued: Vec<KeyCode> = Vec::new(); // what last frame's buttons asked for
    let mut rows: Vec<(Place, Rect)> = Vec::new(); // last frame's texture rows
    let mut modal: Option<Modal> = None;
    let mut rename: Option<(usize, String)> = None;
    let mut builder: Option<builder::Builder> = None;
    if let (Some(name), Some(tab)) = (&job.builder, tabs.first()) {
        match tab.model.materials.iter().position(|m| m.kind == 0 && stem(&m.name) == stem(name)) {
            Some(i) => builder = Some(builder::Builder::new(tab, i)),
            None => {
                eprintln!("error: --builder {name}: the model has no texture of this name");
                if batch {
                    std::process::exit(1);
                }
            }
        }
    }
    if !batch {
        prevent_quit(); // the title bar's close button asks too
    }
    let (mut dragging, mut upside_down) = (false, false);
    let mut help_top = 0.0f32; // the first line shown of the key list
    let mut level_before = 1; // the panel's level when it was hidden
    let mut hovered: Option<Pick> = None; // last frame's PARTS or TEXTURES row under the mouse
    if job.pick.is_some() {
        tabs.iter_mut().for_each(|t| t.pick = job.pick);
        if !view.panel && !view.edit {
            sections.show(if matches!(job.pick, Some(Pick::Slot(_))) { TEXTURES } else { PARTS }, &mut view);
        }
    }

    // frames still to draw without anything happening; 0 after a frame: the window waits (Windows), see the loop's end
    let mut awake = 0u32;
    // VIEWER2_TIMES: seconds of 120 frames before the model, in the model, after it and in all
    let (timed, mut spent, mut counted) = (timed(), [0.0f64; 4], 0);

    loop {
        let began = std::time::Instant::now();
        // the time since the last frame says nothing after a wait
        let dt = if awake == 0 { 1.0 / 60.0 } else { get_frame_time().min(0.1) };
        let (sw, sh) = (screen_width(), screen_height());
        let ctrl = is_key_down(KeyCode::LeftControl) || is_key_down(KeyCode::RightControl);
        let shift = is_key_down(KeyCode::LeftShift) || is_key_down(KeyCode::RightShift);
        let keys = std::mem::take(&mut queued);
        // a question or a field takes the keyboard
        let busy = modal.is_some() || rename.is_some() || builder.as_ref().is_some_and(builder::Builder::typing);
        let pressed = |k| !busy && (is_key_pressed(labelled(k)) || keys.contains(&k));
        let down = |k| !busy && is_key_down(labelled(k)) && !ctrl;
        let mut typed = Vec::new();
        while let Some(c) = get_char_pressed() {
            typed.push(c);
        }
        // the builder needs room, the model beside it too
        let panel_width = match &builder {
            Some(_) => (sw * 0.48).clamp(360.0, 520.0).min(sw - 240.0).max(260.0).floor(),
            None => (if sw < 900.0 { 260.0f32 } else { 300.0 }).min(sw * 0.45).floor(),
        };
        let chrome = !batch || job.ui;
        let docked = chrome && (view.level > 0 || builder.is_some()) && !tabs.is_empty();
        let area = (if docked { sw - panel_width } else { sw }, sh);
        messages.retain(|m| m.1.is_none_or(|until| get_time() < until));

        if batch {
            // a turntable frame: one step of the circle, joints in step so that the loop closes
            if job.turntable.is_some() {
                // the first two frames of a new window can be empty: they are drawn but not kept
                let t = frame.saturating_sub(2) as f32 / job.frames as f32;
                view.heading = heading0 + job.swing.map_or(TAU * t, |s| s * (TAU * t).sin());
                // whole turns and a full sine: the last frame leads back into the first
                view.pitch = pitch0 + job.tilt * (TAU * t).sin() + job.tumble * TAU * t;
                view.phase = TAU * t - PI / 2.0;
            }
        } else {
            #[cfg(windows)]
            if window == 0 {
                window = unsafe { GetActiveWindow() };
                drag::listen(window);
                if window != 0 {
                    keep_on_screen(window, resize);
                }
            }
            if let Some((i, name)) = &mut rename {
                type_name(name, &typed);
                if is_key_pressed(KeyCode::Backspace) {
                    name.pop();
                }
                if is_key_pressed(KeyCode::Escape) {
                    rename = None;
                } else if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
                    let (i, name) = (*i, name.clone());
                    if let Some(tab) = tabs.get_mut(active) {
                        match tab.rename(i, &name) {
                            Ok(()) => {
                                let dir = tab.path.parent().unwrap_or(Path::new(".")).to_path_buf();
                                let file = (tab.model.materials[i].kind == 0).then(|| find_texture(&dir, &name)).flatten();
                                if tab.model.materials[i].kind == 0 {
                                    tab.set_texture(i, file, false);
                                }
                                rename = None;
                            }
                            Err(e) => messages.push((format!("Not renamed: {e}"), None)),
                        }
                    }
                }
            } else if modal.is_some() && is_key_pressed(KeyCode::Escape) {
                modal = None;
            } else if let Some((b, tab)) = builder.as_mut().zip(tabs.get_mut(active)).filter(|(b, t)| b.typing() && b.is_for(t)) {
                messages.extend(b.keyboard(&typed, tab).map(|e| (e, Some(get_time() + 5.0))));
            }
            if is_quit_requested() {
                if !tabs.iter().any(Tab::dirty) {
                    break;
                }
                (modal, rename) = (Some(Modal::Quit), None);
            }

            let mut open: Vec<PathBuf> = Vec::new();
            for (f, at) in drag::dropped() {
                if f.is_dir() {
                    messages.push((format!("{} is a folder: drop .bin files", file_name(&f)), Some(get_time() + 5.0)));
                    continue;
                }
                let mtl = extension(&f) == "mtl";
                rename = None;
                if !for_a_row(&f) {
                    open.push(f);
                    continue;
                }
                let Some(tab) = tabs.get_mut(active).filter(|_| modal.is_none()) else { continue };
                // not the builder of a tab that was left a moment ago: it closes below
                if let Some(b) = builder.as_mut().filter(|b| b.is_for(tab)) {
                    messages.extend(b.dropped(tab, at, &f).map(|e| (e, Some(get_time() + 5.0))));
                    continue;
                }
                match drop_target(tab, &rows, at, &f, mtl) {
                    Some(AROUND) => {
                        tab.set_around(Some(f));
                        messages.extend(tab.around_error.take().map(|e| (e, None)));
                    }
                    Some((i, None)) if !mtl => tab.set_texture(i, Some(f), true),
                    Some((i, map)) if (map.is_none() || !view.edit) && tab.shading.get(i).and_then(Option::as_ref).is_some_and(|s| s.dirty) => {
                        messages.push(("This material has unsaved changes: save them or right-click it first".into(), Some(get_time() + 5.0)));
                    }
                    Some((i, map)) => {
                        if let Some(k) = map {
                            if let Err(e) = tab.set_map(i, k, f, view.edit) {
                                messages.push((e, None));
                                continue;
                            }
                        } else {
                            tab.over[i][0] = Some(f);
                            tab.load_slot(i);
                        }
                        tab.expanded[i] = true;
                        if !view.maps && !queued.contains(&KeyCode::N) {
                            queued.push(KeyCode::N); // else there is nothing to see
                        }
                    }
                    None => {
                        let what = if mtl { ".mtl" } else { "picture" };
                        messages.push((format!("Drop the {what} onto a texture row"), Some(get_time() + 5.0)));
                    }
                }
            }
            if let Some((files, at)) = drag::hovering().filter(|_| modal.is_none() && builder.is_none()) {
                let picture = files.iter().any(|f| for_a_row(f));
                if picture && tabs.get(active).is_some_and(|t| !t.slots.is_empty()) {
                    // no wheel while something is dragged: the list comes into view, and scrolls at the panel's ends
                    if rows.iter().all(|r| r.1.h <= 0.0) {
                        sections.show(TEXTURES, &mut view);
                    } else if docked && at.x >= area.0 {
                        sections.scroll += 400.0 * dt * ((at.y > sh - HINT - 40.0) as i32 - (at.y < BAR + 40.0) as i32) as f32;
                    }
                }
            }
            if !busy && ((ctrl && is_key_pressed(labelled(KeyCode::O))) || keys.contains(&KeyCode::O)) {
                open.extend(file_dialog("Dark Engine model", &["bin"], "").pick_files().unwrap_or_default());
            }
            if !busy && ((ctrl && is_key_pressed(labelled(KeyCode::S))) || keys.contains(&KeyCode::S)) && tabs.get(active).is_some_and(Tab::dirty) {
                modal = Some(Modal::Save);
            }
            if modal.is_some() {
                open.clear();
            }
            for f in open {
                match Tab::open(&f, &job) {
                    Ok(t) => {
                        tabs.push(t);
                        active = tabs.len() - 1;
                    }
                    Err(e) => messages.push(cannot_open(&f, &e)),
                }
            }
            if pressed(KeyCode::F5) && active < tabs.len() {
                if tabs[active].dirty() {
                    modal = Some(Modal::Reload);
                } else {
                    messages.push(reload(&mut tabs[active], &job));
                    builder.iter_mut().for_each(builder::Builder::forget);
                }
            }
            if ctrl && pressed(KeyCode::W) && active < tabs.len() {
                let shown = active;
                close_tab(&mut tabs, &mut active, &mut modal, shown);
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
            let in_view = !busy && my > BAR && mx < area.0;
            if is_mouse_button_pressed(MouseButton::Left) {
                dragging = in_view;
                upside_down = view.turned().z_axis.z < 0.0; // kept while dragging, or it would shake at the pole
            }
            if dragging && is_mouse_button_down(MouseButton::Left) && !is_mouse_button_pressed(MouseButton::Left) {
                let d = mouse_delta_position();
                view.drag(if upside_down { d.x } else { -d.x } * 2.0, d.y * 2.0);
            } else {
                mouse_delta_position(); // keep the delta fresh
            }
            let wheel = drag::wheel();
            if view.help {
                let page = pressed(KeyCode::PageDown) as i32 - pressed(KeyCode::PageUp) as i32;
                help_top += 10.0 * page as f32 - 3.0 * wheel; // clamped when the list is drawn
            } else if wheel != 0.0 && in_view {
                view.zoom *= 1.1f32.powf(wheel);
            } else if wheel != 0.0 && docked && modal.is_none() && mx >= area.0 {
                match &mut builder {
                    Some(b) => b.wheel(my, wheel),
                    None => sections.scroll -= 48.0 * wheel, // clamped when the panel is drawn
                }
            }
            if pressed(KeyCode::Equal) || pressed(KeyCode::KpAdd) || (pressed(KeyCode::Z) && !shift && !ctrl) {
                view.zoom *= 1.414;
            }
            if pressed(KeyCode::Minus) || pressed(KeyCode::KpSubtract) || (pressed(KeyCode::Z) && shift) {
                view.zoom *= 0.707;
            }
            if pressed(KeyCode::C) {
                view = View { mode: view.mode, info: view.info, joints: view.joints, level: view.level, edit: view.edit, help: view.help, maps: view.maps, channel: view.channel, green_up: view.green_up, ..View::default() };
            }
            if pressed(KeyCode::M) {
                view.mode = (view.mode + 1) % MODES.len();
            }
            if pressed(KeyCode::Y) {
                view.info = (view.info + 1) % INFO.len();
            }
            if pressed(KeyCode::X) {
                if shift {
                    if view.joints > 0 {
                        view.hold = if view.hold.is_some() { None } else { Some((view.phase.sin() + 1.0) / 2.0) };
                    }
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
                view.diffuse = (view.diffuse + if pressed(KeyCode::Key1) { 0.1 } else { -0.1 }).clamp(0.0, 1.0);
            }
            let step = 22.5f32.to_radians();
            view.light.0 += step * (pressed(KeyCode::Key3) as i32 - pressed(KeyCode::Key4) as i32) as f32;
            view.light.1 += step * (pressed(KeyCode::Key5) as i32 - pressed(KeyCode::Key6) as i32) as f32;
            if pressed(KeyCode::Key7) {
                view.fullbright = !view.fullbright;
            }
            if pressed(KeyCode::B) || pressed(KeyCode::V) {
                let at = BACKGROUNDS.iter().position(|b| b.1 == view.back).unwrap_or(0);
                view.back = BACKGROUNDS[(at + if pressed(KeyCode::B) { 1 } else { BACKGROUNDS.len() - 1 }) % BACKGROUNDS.len()].1;
            }
            if pressed(KeyCode::N) {
                if hwtl.is_none() && !tried_hwtl {
                    // first use in a running window: build the program
                    tried_hwtl = true;
                    hwtl = load_hwtl();
                    if hwtl.is_none() {
                        messages.push(("NewDark rendering: the graphics driver rejects the shading program".into(), None));
                    }
                }
                view.maps = hwtl.is_some() && !view.maps;
                if view.maps && !tabs.is_empty() && tabs.iter().all(|t| t.shading.iter().all(Option::is_none)) {
                    messages.push(("No .mtl files found for these textures".into(), Some(get_time() + 5.0)));
                }
            }
            if pressed(KeyCode::F2) {
                view.channel = (view.channel + 1) % CHANNELS.len();
            }
            if pressed(KeyCode::F3) {
                view.green_up = !view.green_up;
            }
            if ctrl && pressed(KeyCode::Z) {
                if let Some((b, tab)) = builder.as_mut().zip(tabs.get_mut(active)).filter(|(b, t)| b.is_for(t)) {
                    b.undo(tab);
                }
            }
            // these show the usual panel again
            let mut leave = builder.is_some() && (pressed(KeyCode::T) || pressed(KeyCode::F4) || pressed(KeyCode::F6));
            if pressed(KeyCode::T) {
                if view.level > 0 && sections.is_open(TEXTURES, view.level) && sections.textures_seen {
                    sections.open[TEXTURES] = Some(false);
                } else {
                    sections.show(TEXTURES, &mut view);
                }
            }
            if pressed(KeyCode::F6) {
                view.edit = !view.edit;
                if view.edit {
                    sections.show(TEXTURES, &mut view);
                }
            }
            if pressed(KeyCode::F4) && !leave {
                // on and off, coming back as it was
                (view.level, level_before) = if view.level > 0 { (0, view.level) } else { (level_before, level_before) };
            }
            if pressed(KeyCode::F7) {
                view.level = if view.level == 2 { 1 } else { 2 };
            }
            if pressed(KeyCode::F1) {
                (view.help, help_top) = (!view.help, 0.0);
            }
            if pressed(KeyCode::Escape) {
                if view.help {
                    view.help = false;
                } else if messages.iter().any(|m| m.1.is_none()) {
                    messages.retain(|m| m.1.is_some());
                } else if builder.is_some() {
                    leave = true;
                } else if !tabs.iter().any(Tab::dirty) {
                    break;
                } else {
                    modal = Some(Modal::Quit);
                }
            }
            if view.joints > 0 && view.hold.is_none() {
                view.phase += dt * PI; // one swing there and back in 2 s
            }
            if leave {
                close_builder(&mut tabs, &mut builder);
            }
        }
        // the builder is for one texture of the shown model
        if builder.as_ref().is_some_and(|b| tabs.get(active).is_none_or(|t| !b.is_for(t))) {
            close_builder(&mut tabs, &mut builder);
        }
        if let Some((b, tab)) = builder.as_mut().zip(tabs.get_mut(active)) {
            if let Err(e) = b.prepare(tab) {
                messages.push((e, Some(get_time() + 8.0)));
                close_builder(&mut tabs, &mut builder);
            }
        }

        // the keys above may have changed what is shown
        let docked = chrome && (view.level > 0 || builder.is_some()) && !tabs.is_empty();
        let area = (if docked { sw - panel_width } else { sw }, sh);
        clear_background(view.back);
        let mut labels = Vec::new();
        let before_model = std::time::Instant::now();
        if let Some(tab) = tabs.get(active) {
            labels = draw_model(tab, &view, &checker, holes.as_ref(), hwtl.as_ref(), area, hovered.or(tab.pick));
        }
        let after_model = std::time::Instant::now();

        // names on the model, each kept inside the model's area
        let hints = view.level > 0 || builder.is_some();
        let (ceiling, floor) = if chrome { (BAR, if hints { sh - HINT } else { sh }) } else { (0.0, sh) };
        let mut names = Vec::new();
        for (x, y, s, c) in &labels {
            // one that fits on neither side of its point loses the details, so it can stay there
            let room = (area.0 - x - 6.0).max(x - 6.0) - 22.0;
            let s = s.split_once(" (").filter(|_| width(s, 15.0) > room).map_or(s.as_str(), |(name, _)| name);
            let s = fit(s, area.0 - 22.0, 15.0);
            let w = width(&s, 15.0) + 22.0;
            let left = if x + 6.0 + w > area.0 { x - 6.0 - w } else { x + 6.0 };
            let (left, top) = (left.min(area.0 - w).max(0.0), (y - 24.0).min(floor - 20.0).max(ceiling));
            names.push((Rect::new(left, top, w, 19.0), s, *c));
        }
        let mut boxes: Vec<Rect> = names.iter().map(|n| n.0).collect();
        stack(&mut boxes, ceiling, floor);
        for (r, (_, s, c)) in boxes.iter().zip(&names) {
            draw_rectangle(r.x, r.y, r.w, r.h, Color::new(0.08, 0.08, 0.1, 0.8));
            draw_rectangle(r.x + 5.0, r.y + 6.0, 8.0, 8.0, *c);
            label(s, r.x + 17.0, r.y + 14.0, 15.0, INK);
        }

        let live = !batch;
        let mut ui = Ui {
            mouse: if live { mouse_position().into() } else { vec2(-1.0, -1.0) },
            left: live && is_mouse_button_pressed(MouseButton::Left),
            right: live && is_mouse_button_pressed(MouseButton::Right),
            hint: None,
            keys: Vec::new(),
            x: area.0,
            w: panel_width,
            y: 0.0,
            top: BAR,
            bottom: sh - HINT,
            shift,
            rows: Vec::new(),
            in_field: false,
            typable: false,
            hovered: None,
            clicked: None,
        };
        // while a question is up, only its own buttons get the mouse
        let real = (ui.mouse, ui.left);
        if modal.is_some() {
            (ui.mouse, ui.left, ui.right) = (vec2(-1.0, -1.0), false, false);
        }
        // a click while the key list is up only closes it
        if view.help && (ui.left || ui.right) {
            (view.help, ui.left, ui.right) = (false, false, false);
        }

        let mut y = BAR + 6.0; // under the chips and messages drawn so far
        let mut unpick = false;
        if chrome {
            if let Some(tab) = tabs.get(active) {
                let warnings = tab.warnings().len();
                let mut right = area.0;
                if view.level == 0 && warnings > 0 {
                    let text = format!("! {warnings} warning{}", if warnings == 1 { "" } else { "s" });
                    right -= width(&text, 15.0) + 20.0;
                    if ui.chip(right, y, &text, WARM_FILL, Some("Opens the panel with the warnings.")).0 {
                        sections.show(WARNINGS, &mut view);
                    }
                }
                // one chip for each setting that is not the usual one; a click sets it back
                let reset = Some("Click to set this back.");
                let mut x = 6.0;
                let mut badge = |ui: &mut Ui, text: &str, fill: Color| {
                    let w = width(text, 15.0) + 14.0;
                    if x > 6.0 && x + w > right - 4.0 {
                        (x, y) = (6.0, y + 24.0);
                    }
                    let hit = ui.chip(x, y, text, fill, reset).0;
                    x += w + 5.0;
                    hit
                };
                if view.edit && badge(&mut ui, "EDIT MODE", RED_FILL) {
                    view.edit = false;
                }
                if view.reverse && badge(&mut ui, "REVERSED ORDER", WARM_FILL) {
                    view.reverse = false;
                }
                if view.depth && badge(&mut ui, "DEPTH BUFFER", WARM_FILL) {
                    view.depth = false;
                }
                if !view.cull && badge(&mut ui, "BACK FACES", WARM_FILL) {
                    view.cull = true;
                }
                if !view.blend && badge(&mut ui, "NOT BLENDED", WARM_FILL) {
                    view.blend = true;
                }
                if view.joints > 0 && view.hold.is_some() && badge(&mut ui, "JOINTS HELD", WARM_FILL) {
                    view.hold = None;
                }
                if tab.pick.is_some_and(|p| badge(&mut ui, &format!("HIGHLIGHT: {}", p.text(&tab.model)), WARM_FILL)) {
                    unpick = true;
                }
                if view.maps && badge(&mut ui, "NEWDARK RENDERING (unchecked)", GREEN_FILL) {
                    view.maps = false;
                }
                if view.maps && view.channel > 0 && badge(&mut ui, &format!("CHANNEL: {}", CHANNELS[view.channel]), GREEN_FILL) {
                    view.channel = 0;
                }
                if x > 6.0 || right < area.0 {
                    y += 26.0;
                }
                let banner = if tab.model.cut {
                    Some("FILE CUT OFF: parts of this model are missing. Export or copy it again.")
                } else {
                    tab.model.over_limit.then_some("TOO LARGE: the game cannot draw all of this model. Reduce polygons.")
                };
                if let Some(banner) = banner {
                    for line in wrap(banner, area.0 - 30.0, 15.0) {
                        ui.chip(6.0, y, &line, RED_FILL, None);
                        y += 20.0;
                    }
                    y += 6.0;
                }
                // by part, as they are drawn
                if view.info == 2 && tab.model.subs.iter().all(|s| tab.model.vhots.iter().skip(s.vhots.0).take(s.vhots.1).next().is_none()) {
                    ui.chip(6.0, y, "This model has no vhots", BAR_BG, None);
                    y += 26.0;
                }
            }
            // only the newest error, so that they do not cover the model
            let errors = messages.iter().filter(|m| m.1.is_none()).count();
            let newest = messages.iter().rposition(|m| m.1.is_none());
            let mut dismissed = false;
            for (i, (msg, until)) in messages.iter().enumerate().rev().filter(|(i, m)| m.1.is_some() || Some(*i) == newest).take(4) {
                let error = until.is_none();
                let msg = if Some(i) == newest && errors > 1 { format!("{msg} (and {} more)", errors - 1) } else { msg.clone() };
                let room = area.0 - if error { 50.0 } else { 26.0 };
                let lines = wrap(&msg, room, 15.0);
                let w = lines.iter().map(|l| width(l, 15.0)).fold(0.0, f32::max) + if error { 38.0 } else { 14.0 };
                let h = 20.0 * lines.len() as f32 + 4.0;
                draw_rectangle(6.0, y, w, h, Color::new(0.08, 0.08, 0.1, 0.92));
                for (n, line) in lines.iter().enumerate() {
                    label(line, 13.0, y + 17.0 + 20.0 * n as f32, 15.0, if error { rgb(255, 120, 110) } else { INK });
                }
                if error && ui.chip(w - 18.0, y + 2.0, "x", CHIP, Some("Dismiss all error messages (esc).")).0 {
                    dismissed = true;
                }
                y += h + 4.0;
            }
            if dismissed {
                messages.retain(|m| m.1.is_some());
            }
        }

        let mut act = None;
        let mut leave = false;
        if let Some((b, tab)) = builder.as_mut().zip(tabs.get_mut(active)).filter(|_| docked) {
            (act, leave) = b.panel(&mut ui, tab, &view, &mut messages);
        } else if let Some(tab) = tabs.get(active).filter(|_| docked) {
            let (scroll, bottom) = (sections.scroll, ui.bottom);
            act = side_panel(&mut ui, tab, &mut view, &mut sections, rename.as_ref());
            if sections.scroll != scroll {
                // scrolled past an end, or to a section: again at the right place, or the panel jumps for one frame
                let clicks = (ui.left, ui.right);
                (ui.left, ui.right, ui.bottom, ui.hint, ui.hovered) = (false, false, bottom, None, None);
                ui.rows.clear();
                side_panel(&mut ui, tab, &mut view, &mut sections, rename.as_ref());
                (ui.left, ui.right) = clicks;
            }
        }
        if leave {
            close_builder(&mut tabs, &mut builder);
        }
        rows = std::mem::take(&mut ui.rows);
        hovered = ui.hovered;
        if let Some(tab) = tabs.get_mut(active) {
            if let Some(p) = ui.clicked {
                tab.pick = (tab.pick != Some(p)).then_some(p);
            }
            if unpick {
                tab.pick = None;
            }
        }
        if ui.left && !ui.in_field {
            rename = None;
        }
        if let (Some(act), Some(tab)) = (act, tabs.get_mut(active)) {
            let dir = tab.path.parent().unwrap_or(Path::new(".")).to_path_buf();
            let busy_material = |tab: &Tab, i: usize| tab.shading.get(i).and_then(Option::as_ref).is_some_and(|s| s.dirty);
            let unsaved = "This material has unsaved changes: save them or right-click it first";
            match act {
                Act::Texture(i, search) => {
                    let name = &tab.model.materials[i].name;
                    let file = if search { Some(find_texture(&dir, name)) } else { pick_picture(format!("Texture \"{name}\""), name, &dir).map(Some) };
                    if let Some(f) = file {
                        tab.set_texture(i, f, !search);
                    }
                }
                Act::Material(i, true) | Act::Map(i, _, true) if busy_material(tab, i) => modal = Some(Modal::Auto(i)),
                Act::Material(i, true) | Act::Map(i, _, true) => tab.auto_material(i),
                Act::Material(i, false) | Act::Map(i, _, false) if busy_material(tab, i) && !(view.edit && matches!(act, Act::Map(..))) => {
                    messages.push((unsaved.into(), Some(get_time() + 5.0)));
                }
                Act::Material(i, false) => {
                    let near = tab.slots[i].file.as_ref().and_then(|f| f.parent()).unwrap_or(&dir);
                    let name = &tab.model.materials[i].name;
                    let wanted = format!("{}.mtl", stem(name));
                    if let Some(f) = file_dialog("Material", &["mtl"], &wanted).set_title(format!("Material file for \"{name}\"")).set_directory(near).pick_file() {
                        tab.over[i][0] = Some(f);
                        tab.load_slot(i);
                        tab.expanded[i] = true;
                    }
                }
                Act::Map(i, k, false) => {
                    let near = env_folder(&dir).filter(|_| k == 2).unwrap_or(dir);
                    let wanted = tab.shading[i].as_ref().and_then(|s| map_name(s.drawn(), k)).unwrap_or_default();
                    let title = format!("The {} map of \"{}\"", MAPS[k], tab.model.materials[i].name);
                    if let Some(f) = pick_picture(title, &wanted, &near) {
                        if let Err(e) = tab.set_map(i, k, f, view.edit) {
                            messages.push((e, None));
                        }
                    }
                }
                Act::Edit(i) => {
                    if let Some(sh) = &tab.shading[i] {
                        open_in_editor(&sh.file);
                    }
                }
                Act::Build(i) => match tab.mtl_for(i).map(drop) {
                    Ok(()) => {
                        builder = Some(builder::Builder::new(tab, i));
                        rename = None;
                        if !view.maps {
                            queued.push(KeyCode::N); // the model is the preview
                        }
                    }
                    Err(e) => messages.push((e, Some(get_time() + 5.0))),
                },
                Act::Around(true) => tab.set_around(None),
                Act::Around(false) => {
                    let near = env_folder(&dir).unwrap_or(dir);
                    if let Some(f) = pick_picture("Surroundings for reflections".into(), "", &near) {
                        tab.set_around(Some(f));
                        messages.extend(tab.around_error.take().map(|e| (e, None)));
                    }
                }
                Act::Discard => modal = Some(Modal::Reload),
                Act::Expand(i) => tab.expanded[i] = !tab.expanded[i],
                Act::Rename(i) => rename = Some((i, tab.model.materials[i].name.clone())),
                Act::Step(i, k, delta) => {
                    if let Err(e) = tab.step(i, k, delta) {
                        messages.push((e, None));
                    }
                }
            }
        }

        if chrome && tabs.is_empty() {
            let (w, left) = (280.0f32.min(sw), (sw - 280.0f32.min(sw)) / 2.0);
            let top = (sh / 2.0 - 60.0).max(y).min(sh - HINT - 116.0); // below the messages if there is room
            draw_rectangle(left, top, w, 116.0, PANEL_BG);
            let centred = |s: &str, y: f32, size: f32, colour: Color| label(s, (sw - width(s, size)) / 2.0, y, size, colour);
            centred("Drop a .bin model here", top + 30.0, 18.0, INK);
            centred("F1 shows all keys", top + 100.0, 14.0, DIM);
            if ui.chip((sw - width("Open…", 15.0) - 14.0) / 2.0, top + 52.0, "Open…", CHIP, Some("Open a .bin model (ctrl+o).")).0 {
                ui.keys.push(KeyCode::O);
            }
        }

        if chrome {
            let shown = active;
            if let Some(i) = top_bar(&mut ui, &tabs, &mut active, &view) {
                close_tab(&mut tabs, &mut active, &mut modal, i);
            }
            if active != shown {
                rename = None;
            }
            if view.level > 0 || builder.is_some() {
                let idle = if view.depth { "Drag to turn, wheel to zoom, F5 reloads. Depth buffer on: as the game draws an ordinary object." }
                    else { "Drag to turn, wheel to zoom, F5 reloads. Polygons paint in file order, without a depth buffer." };
                let mut hint = ui.hint.as_deref().unwrap_or(idle);
                if ui.hint.is_none() && width(hint, 14.0) > sw - 16.0 {
                    hint = "Drag to turn, wheel to zoom, F5 reloads.";
                }
                // a long hint in a narrow window takes more lines, upwards over the model and panel
                let lines = wrap(hint, sw - 16.0, 14.0);
                let top = sh - HINT - 17.0 * (lines.len() - 1) as f32;
                draw_rectangle(0.0, top, sw, sh - top, BAR_BG);
                for (n, line) in lines.iter().enumerate() {
                    label(line, 8.0, top + 15.0 + 17.0 * n as f32, 14.0, INK);
                }
            }
        }
        // what a drop would do here
        if let (Some(b), Some((_, at))) = (&builder, drag::hovering().filter(|_| chrome && modal.is_none())) {
            if let Some((.., r)) = b.row_at(Some(at)) {
                draw_rectangle_lines(r.x, r.y, r.w, r.h, 6.0, ACCENT);
            }
        }
        if let Some((files, at)) = drag::hovering().filter(|_| chrome && modal.is_none() && builder.is_none()) {
            // of several files, the one that is for the side the mouse is on
            let file = files.iter().find(|f| for_a_row(f) == (docked && at.x >= area.0)).unwrap_or(&files[0]);
            let ext = extension(file);
            let mtl = ext == "mtl";
            let model_area = Rect::new(0.0, BAR, area.0, floor - BAR);
            let (place, text) = if ext == "bin" {
                (Some(model_area), "Opens in a new tab".to_string())
            } else if !for_a_row(file) {
                (None, "Drop a .bin, a picture or a .mtl".into())
            } else if let Some(tab) = tabs.get(active) {
                match drop_target(tab, &rows, Some(at), file, mtl) {
                    Some(AROUND) => (rows.iter().find(|r| r.0 == AROUND).map(|r| r.1), "Surroundings for reflections".into()),
                    Some(to) => {
                        let name = &tab.model.materials[to.0].name;
                        let what = to.1.map_or(if mtl { "Material file" } else { "Picture" }.to_string(), |k| format!("The {} map", MAPS[k]));
                        (rows.iter().find(|r| r.0 == to).map(|r| r.1).filter(|r| r.h > 0.0), format!("{what} of {name}"))
                    }
                    None => (None, "Drop it onto a texture row".into()),
                }
            } else {
                (None, "Open a model first".into())
            };
            if let Some(r) = place {
                draw_rectangle(r.x, r.y, r.w, r.h, Color::new(ACCENT.r, ACCENT.g, ACCENT.b, 0.12));
                draw_rectangle_lines(r.x, r.y, r.w, r.h, 6.0, ACCENT); // half of the line is inside
            }
            let w = width(&text, 15.0) + 14.0;
            let (x, y) = ((at.x + 18.0).min(sw - w).max(0.0), (at.y + 22.0).min(sh - 22.0));
            ui.chip(x, y, &text, GREEN_FILL, None);
        }
        if let Some(question) = &modal {
            (ui.mouse, ui.left) = real;
            let names = |all: bool, one: usize| -> String {
                tabs.iter().enumerate().filter(|(i, t)| if all { t.dirty() } else { *i == one }).map(|(_, t)| t.name()).collect::<Vec<_>>().join(", ")
            };
            match *question {
                Modal::Close(i) => match ask(&mut ui, &[format!("Discard changes to {}?", names(false, i))], &["Discard".into(), "Cancel".into()]) {
                    Some(0) => {
                        tabs.remove(i);
                        active = (active - (i < active) as usize).min(tabs.len().saturating_sub(1));
                        modal = None;
                    }
                    Some(_) => modal = None,
                    None => {}
                },
                Modal::Auto(i) => {
                    let tab = &mut tabs[active];
                    let file = tab.shading.get(i).and_then(Option::as_ref).map_or_else(String::new, |s| file_name(&s.file));
                    match ask(&mut ui, &[format!("Discard changes to {file}?")], &["Discard".into(), "Cancel".into()]) {
                        Some(0) => {
                            tab.auto_material(i);
                            modal = None;
                        }
                        Some(_) => modal = None,
                        None => {}
                    }
                }
                Modal::Reload => match ask(&mut ui, &[vec![format!("Discard these changes? {} is read again from disk.", names(false, active))], indented(tabs[active].changes())].concat(), &["Discard".into(), "Cancel".into()]) {
                    Some(0) => {
                        messages.push(reload(&mut tabs[active], &job));
                        builder.iter_mut().for_each(builder::Builder::forget);
                        modal = None;
                    }
                    Some(_) => modal = None,
                    None => {}
                },
                Modal::Quit => match ask(&mut ui, &[format!("Discard changes to {}?", names(true, 0))], &["Discard".into(), "Cancel".into()]) {
                    Some(0) => break,
                    Some(_) => modal = None,
                    None => {}
                },
                Modal::Save => {
                    let tab = &mut tabs[active];
                    let plan = tab.save_plan(&tab.path.clone());
                    let mut lines = vec!["These files will be written:".to_string()];
                    let mut buttons = Vec::new();
                    for w in &plan {
                        let keeps = format!("keeps {}", file_name(&free_name(&w.path, ".bak")));
                        if w.slot.is_none() {
                            lines.push(format!("the model: as a new file, or over {} ({keeps})", file_name(&w.path)));
                            buttons.push("Save model as…".to_string());
                            buttons.push(format!("Overwrite {} ({keeps})", file_name(&w.path)));
                            lines.extend(indented(tab.renames()));
                            continue;
                        }
                        if w.copy {
                            lines.push(format!("Copy {} to {}", file_name(&w.path), w.path.parent().unwrap_or(Path::new(".")).display()));
                            continue;
                        }
                        lines.push(if w.path.exists() { format!("Write {} ({keeps})", w.path.display()) } else { format!("Create {}", w.path.display()) });
                        let numbers = w.slot.and_then(|i| tab.shading[i].as_ref()).map_or_else(Vec::new, Shading::changes);
                        lines.extend(indented(numbers));
                    }
                    let model = !buttons.is_empty();
                    if !model {
                        buttons.push("Write".into());
                    }
                    buttons.push("Cancel".into());
                    if let Some(n) = ask(&mut ui, &lines, &buttons) {
                        let to = if n + 1 == buttons.len() {
                            modal = None;
                            None
                        } else if model && n == 0 {
                            let dir = tab.path.parent().unwrap_or(Path::new("."));
                            let name = format!("{}_edit.bin", tab.path.file_stem().unwrap_or_default().to_string_lossy());
                            file_dialog("Dark Engine model", &["bin"], &name).set_directory(dir).save_file()
                        } else {
                            Some(tab.path.clone())
                        };
                        if let Some(to) = to {
                            match tab.save(&to) {
                                Ok(()) => {
                                    messages.push(("Saved".into(), Some(get_time() + 5.0)));
                                    builder.iter_mut().for_each(builder::Builder::forget);
                                }
                                Err(e) => messages.push((format!("Not saved: {e}"), None)),
                            }
                            modal = None;
                        }
                    }
                }
            }
        }
        if view.help {
            help_top = key_list(help_top);
        }
        queued.extend(ui.keys);

        if pressed(KeyCode::P) && !batch {
            if let Some(tab) = tabs.get(active) {
                let name = |n: usize| tab.path.with_file_name(format!("{}_view{n:03}.png", stem(&tab.name())));
                // never over a picture of an earlier run
                while name(shots + 1).exists() {
                    shots += 1;
                }
                let out = name(shots + 1);
                messages.push(match grab().save(&out) {
                    Ok(()) => (format!("Saved {}", out.file_name().unwrap_or_default().to_string_lossy()), Some(get_time() + 5.0)),
                    Err(e) => (format!("{}: {e}", out.display()), None),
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
                if frames.len() == job.frames {
                    finish(write_turntable(out, std::mem::take(&mut frames), job.fps), out);
                }
            }
        }

        // On Windows a frame is drawn only when something happens to the window (`window_conf`), so an open viewer
        // costs nothing. What moves by itself asks for its next frame here. After anything else three more are
        // drawn: a click shows its result a frame or two later, and a typed letter comes after its key.
        let moves = view.joints > 0 && view.hold.is_none() && tabs.get(active).is_some_and(|t| t.model.subs.iter().any(|s| s.kind != 0));
        let held = !get_keys_down().is_empty() || is_mouse_button_down(MouseButton::Left) || is_mouse_button_down(MouseButton::Right);
        #[cfg(windows)]
        let held = held || window == 0;
        let changing = batch || moves || held || !queued.is_empty() || messages.iter().any(|m| m.1.is_some()) || drag::hovering().is_some();
        awake = if changing || awake == 0 || !miniquad::window::blocking_event_loop() { 3 } else { awake - 1 };
        if awake > 0 {
            miniquad::window::schedule_update();
        }
        if timed {
            if counted == 0 {
                mark("first frame");
            }
            for (sum, time) in spent.iter_mut().zip([before_model - began, after_model - before_model, after_model.elapsed(), std::time::Duration::from_secs_f32(get_frame_time())]) {
                *sum += time.as_secs_f64();
            }
            counted += 1;
            if counted % 120 == 0 {
                let [input, model, panel, all] = spent.map(|s| s / 0.12);
                eprintln!("time per frame: keys and files {input:.2} ms, model {model:.2} ms, panel and texts {panel:.2} ms, all with the graphics card {all:.2} ms");
                spent = [0.0; 4];
            }
        }
        next_frame().await
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_typed_texture_name_stops_at_sixteen() {
        let mut name = String::from("stonewall.png");
        super::type_name(&mut name, &['a', 'b', 'c', 'd']);
        assert_eq!(name, "stonewall.pngabc");
    }

    #[cfg(windows)]
    #[test]
    fn keys_by_place_and_print() {
        use super::*;
        // where German keyboards print z and y
        assert_eq!(at_scancode(0x15), Some(KeyCode::Y));
        assert_eq!(at_scancode(0x2C), Some(KeyCode::Z));
        assert_eq!(at_scancode(0x32), Some(KeyCode::M));
        assert_eq!(printed(KeyCode::Y), Some('y'));
        assert_eq!(printed(KeyCode::F1), None);
    }

    use super::*;

    #[test]
    fn distant_copies_come_from_a_dds_or_are_made() {
        use image_dds::ddsfile::{D3DFormat, Dds, NewD3dParams};
        let dir = std::env::temp_dir().join(format!("viewer2_mips_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let copies = |name: &str, format: D3DFormat, levels: u32| {
            let dds = Dds::new_d3d(NewD3dParams { height: 8, width: 8, depth: None, format, mipmap_levels: Some(levels), caps2: None }).unwrap();
            dds.write(&mut std::fs::File::create(dir.join(name)).unwrap()).unwrap();
            let picture = read_image(&dir.join(name)).unwrap();
            smaller_copies(&dir.join(name), &picture, true).iter().map(|m| m.width()).collect::<Vec<_>>()
        };
        assert_eq!(copies("own.dds", D3DFormat::DXT1, 3), [4, 2], "the file's levels, and no more");
        assert_eq!(copies("bare.dds", D3DFormat::DXT5, 1), [] as [u32; 0], "the game makes none for DXT");
        assert_eq!(copies("plain.dds", D3DFormat::A8R8G8B8, 1), [4, 2, 1], "made, as for a png");
        image::RgbaImage::new(8, 8).save(dir.join("a.png")).unwrap();
        assert_eq!(smaller_copies(&dir.join("a.png"), &image::RgbaImage::new(8, 8), true).len(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn palette_colour_0_is_a_hole_in_pcx_and_gif() {
        let dir = std::env::temp_dir().join(format!("viewer2_holes_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // colours 0 and 1 are the same red: only the number counts
        let (index, palette) = ([0u8, 1, 2, 0], [200u8, 0, 0, 200, 0, 0, 0, 90, 0]);
        let mut full = palette.to_vec();
        full.resize(768, 0);
        let mut w = pcx::WriterPaletted::create_file(dir.join("a.pcx"), (2, 2), (72, 72)).unwrap();
        index.chunks(2).for_each(|row| w.write_row(row).unwrap());
        w.write_palette(&full).unwrap();
        gif::Encoder::new(std::fs::File::create(dir.join("a.gif")).unwrap(), 2, 2, &palette).unwrap()
            .write_frame(&gif::Frame::from_indexed_pixels(2, 2, index.to_vec(), None)).unwrap();
        for name in ["a.pcx", "a.gif"] {
            let img = read_image(&dir.join(name)).unwrap();
            assert_eq!(img.as_raw()[..], [200, 0, 0, 0, 200, 0, 0, 255, 0, 90, 0, 255, 200, 0, 0, 0], "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn highlight_takes_a_part_a_joint_or_a_slot() {
        let doors = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/guide/examples/doors/doors.bin");
        let mut m = Model::read(&std::fs::read(doors).unwrap()).unwrap();
        m.subs[2].joint = 1; // two leaves on one joint
        let of = |p: &str| { let p = Pick::parse(p).unwrap(); m.subs.iter().enumerate().map(|(s, sub)| p.holds(s, Some(sub), 7)).collect::<Vec<_>>() };
        assert_eq!((of("part=2"), of("joint=1"), of("joint=-1")), (vec![false, false, true], vec![false, true, true], vec![false; 3]));
        assert_eq!((of("slot=7"), of("slot=1")), (vec![true; 3], vec![false; 3]));
        assert_eq!([-1, 0, 5, 6].map(dromed_joint), ["not in DromEd", "DromEd: Joint 1", "DromEd: Joint 6", "not in DromEd"]);
        assert!(part_colour(&m, 1, 5) == part_colour(&m, 2, 5) && part_colour(&m, 0, 5) == GRAY);
        assert!(["part", "part=x", "slot=-1", "polygon=1", ""].iter().all(|s| Pick::parse(s).is_none()));
    }

    #[cfg(windows)]
    #[test]
    fn the_window_stays_above_the_taskbar() {
        let area = [0, 0, 1440, 852];
        assert_eq!(inside([200, 200, 1316, 1039], area, true), [200, 13, 1116, 839]);
        assert_eq!(inside([1000, -5, 2600, 1000], area, true), [0, 0, 1440, 852]);
        assert_eq!(inside([1000, 100, 2600, 1100], area, false), [0, 0, 1600, 1000]); // a size asked for stays
        assert_eq!(inside([-1500, 50, -400, 800], [-1920, 0, 0, 1040], true), [-1500, 50, 1100, 750]);
    }

    #[test]
    fn dragging_moves_the_near_side_with_the_mouse() {
        for (heading, pitch, bank) in [(1.2, 0.0, 0.0), (3.1, 0.0, 0.0), (-1.5, 0.4, 2.0), (0.3, PI / 2.0, 0.0), (2.0, -PI / 2.0, 0.7)] {
            let start = View { heading, pitch, bank, ..View::default() };
            // the angles found give the turn asked for
            for (side, tip) in [(0.0, 0.0), (0.2, 0.0), (0.0, -0.3), (0.5, PI / 2.0)] {
                let want = Mat3::from_rotation_y(tip) * start.turned() * Mat3::from_rotation_z(side);
                let mut view = View { ..start };
                view.drag(side, tip);
                assert!(view.turned().abs_diff_eq(want, 0.01), "{heading} {pitch} {bank}: {side} {tip}");
            }
            // the point nearest to the viewer (at -x) goes down when dragged down, from every side
            let near = start.turned().transpose() * -Vec3::X;
            let mut view = View { ..start };
            view.drag(0.0, -0.1);
            assert!((view.turned() * near).z < -0.09, "{heading} {pitch} {bank}");
        }
    }

    #[test]
    fn stacked_labels_do_not_cover_each_other() {
        let mut boxes = [Rect::new(0.0, 80.0, 50.0, 19.0); 4];
        boxes[3].x = 200.0; // far to the side: stays
        stack(&mut boxes, 0.0, 100.0);
        assert_eq!(boxes[3].y, 80.0);
        for (i, a) in boxes.iter().enumerate() {
            assert!(a.y >= 0.0 && a.bottom() <= 100.0 && boxes[i + 1..].iter().all(|b| a.x >= b.right() || b.x >= a.right() || a.y >= b.bottom() || b.y >= a.bottom()), "{boxes:?}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn saving_waits_for_a_short_lock_and_reports_a_lasting_one() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = std::env::temp_dir().join(format!("viewer2_lock_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.bin");
        std::fs::write(&path, b"old").unwrap();
        let save = |bytes: &[u8]| apply(&Pending { path: path.clone(), bytes: bytes.to_vec(), expect: None, slot: None, copy: false });
        // as a virus scanner: reading and writing allowed, replacing not
        let held = std::fs::OpenOptions::new().read(true).share_mode(1 | 2).open(&path).unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(400));
            drop(held);
        });
        save(b"new").unwrap();
        release.join().unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        let mut perm = std::fs::metadata(&path).unwrap().permissions();
        perm.set_readonly(true);
        std::fs::set_permissions(&path, perm.clone()).unwrap();
        assert!(save(b"newer").is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert!(!dir.join("a.bin.tmp").exists());
        for f in std::fs::read_dir(&dir).unwrap().flatten() {
            perm.set_readonly(false);
            std::fs::set_permissions(f.path(), perm.clone()).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A game folder made on Windows, read where the case of a name counts (Windows itself does not care).
    #[test]
    fn names_are_found_in_any_case() {
        let dir = std::env::temp_dir().join(format!("viewer2_case_{}", std::process::id()));
        for folder in ["OBJ/TXT16", "Tex/EnvMaps"] {
            std::fs::create_dir_all(dir.join(folder)).unwrap();
        }
        std::fs::write(dir.join("OBJ/TXT16/IRON.PCX"), b"").unwrap();
        std::fs::write(dir.join("OBJ/TXT16/Base.MTL"), b"").unwrap();
        let obj = dir.join("OBJ");
        for name in ["iron.pcx", "Iron.gif", "obj\\txt16\\iron"] {
            assert!(find_texture(&obj, name).is_some_and(|f| file_name(&f) == "IRON.PCX"), "{name}");
        }
        for name in ["base.mtl", "..\\txt16\\BASE.mtl"] {
            assert!(include_beside(&folders(&obj)[0], name).is_file(), "{name}");
        }
        assert!(env_folder(&obj).is_some());
        assert_eq!(any_case(&obj, "new.mtl"), obj.join("new.mtl"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Rename, change a .mtl, save over and save as, on a copy of the chest; no window needed.
    #[test]
    fn saving_keeps_backups_and_changes_only_what_was_edited() {
        let chest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/guide/examples/chest");
        let dir = std::env::temp_dir().join(format!("viewer2_save_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("txt16")).unwrap();
        for f in std::fs::read_dir(chest.join("txt16")).unwrap().flatten() {
            std::fs::copy(f.path(), dir.join("txt16").join(f.file_name())).unwrap();
        }
        let bin = dir.join("chest.bin");
        std::fs::copy(chest.join("chest.bin"), &bin).unwrap();
        let data = std::fs::read(&bin).unwrap();
        let model = Model::read(&data).unwrap();
        let n = model.materials.len();
        let slots = model.materials.iter()
            .map(|m| Slot { file: Some(dir.join("txt16").join(&m.name)), texture: None, note: String::new(), replaced: false, soft: false, holes: false, solid: None }).collect();
        let at = |name: &str| model.materials.iter().position(|m| m.name == name).unwrap();
        let (oak, iron, rune) = (at("oak.png"), at("iron.png"), at("rune.png"));
        let name_at = model.mat_off + 26 * iron;
        let mut tab = Tab {
            path: bin.clone(), model, disk: data.clone(), data: data.clone(), slots,
            shading: (0..n).map(|_| None).collect(), over: vec![Default::default(); n], expanded: vec![false; n], radius: 1.0, pivot: Vec3::ZERO, pick: None,
            around: None, around_chosen: false, around_several: false, around_error: None,
        };
        let oak_mtl = dir.join("txt16/oak.mtl");
        let oak_text = std::fs::read(&oak_mtl).unwrap();
        tab.shading[oak] = Some(Shading::read(oak_mtl.clone()));
        assert!(!tab.dirty() && tab.save_plan(&bin).is_empty());
        // there and back is no change
        tab.step(oak, 4, -0.05).unwrap();
        tab.step(oak, 4, 0.05).unwrap();
        assert!(!tab.dirty());

        assert!(tab.rename(iron, "oak.png").is_err() && tab.data == data);
        tab.rename(iron, "steel.png").unwrap();
        tab.step(oak, 4, -0.25).unwrap();
        std::fs::remove_file(dir.join("txt16/rune.mtl")).unwrap();
        tab.step(rune, 0, 0.5).unwrap(); // a new one
        assert!(tab.renamed(iron) && !tab.renamed(oak));
        assert_eq!(tab.changes(), ["iron.png -> steel.png", &format!("oak.mtl: {} 1 -> 0.75", FIELDS[4].0), &format!("rune.mtl: {} 0 -> 0.5", FIELDS[0].0)]);
        // a picture dropped on a map's line is for the map, elsewhere in the row for the texture; a .mtl always for the row
        let rows = [((oak, Some(1)), Rect::new(0.0, 20.0, 9.0, 9.0)), ((oak, None), Rect::new(0.0, 0.0, 9.0, 40.0))];
        let to = |y: f32, file: &str| drop_target(&tab, &rows, Some(vec2(1.0, y)), Path::new(file), file.ends_with("mtl"));
        assert_eq!((to(25.0, "a.png"), to(5.0, "a.png"), to(25.0, "a.mtl")), (Some((oak, Some(1))), Some((oak, None)), Some((oak, None))));
        assert_eq!(to(90.0, "rune.png"), Some((rune, None)));
        let plan = tab.save_plan(&bin);
        assert_eq!(plan.iter().map(|w| w.slot.is_none()).collect::<Vec<_>>(), [true, false, false]);
        assert_eq!(std::fs::read(&bin).unwrap(), data, "a plan writes nothing");

        tab.save(&bin).unwrap();
        assert!(!tab.dirty());
        let new = std::fs::read(&bin).unwrap();
        assert!(new.len() == data.len() && new != data);
        assert!((0..data.len()).all(|i| data[i] == new[i] || (name_at..name_at + 16).contains(&i)));
        assert_eq!(std::fs::read(dir.join("chest.bin.bak")).unwrap(), data);
        assert_eq!(std::fs::read(dir.join("txt16/oak.mtl.bak")).unwrap(), oak_text);
        assert_eq!(Shading::read(oak_mtl).mtl.gloss, [0.75, 1.0]);
        assert_eq!(Shading::read(dir.join("txt16/rune.mtl")).mtl.normal, 0.5);
        assert!(!dir.join("txt16/rune.mtl.bak").exists());

        // a second overwrite keeps the first backup
        tab.rename(iron, "brass.png").unwrap();
        tab.save(&bin).unwrap();
        assert_eq!((std::fs::read(dir.join("chest.bin.bak")).unwrap(), std::fs::read(dir.join("chest.bin.bak1")).unwrap()), (data.clone(), new));
        // save as leaves the old file alone and goes on with the new one
        let before = std::fs::read(&bin).unwrap();
        tab.rename(iron, "iron.png").unwrap();
        let other = dir.join("chest_edit.bin");
        tab.save(&other).unwrap();
        assert_eq!((std::fs::read(&bin).unwrap(), std::fs::read(&other).unwrap(), &tab.path), (before, data.clone(), &other));
        // a file changed by someone else is not overwritten
        tab.rename(iron, "tin.png").unwrap();
        std::fs::write(&other, b"someone else's").unwrap();
        assert!(tab.save(&other).is_err() && tab.dirty());
        // a second slot that loads a .mtl with unsaved changes shares them; the automatic one drops them for both
        // (rune.mtl names no maps, so no window is needed)
        tab.step(rune, 0, 0.1).unwrap();
        tab.over[iron][0] = Some(dir.join("txt16/rune.mtl"));
        tab.load_slot(iron);
        let normal = |tab: &Tab, i: usize| { let s = tab.shading[i].as_ref().unwrap(); (s.mtl.normal, s.dirty) };
        assert_eq!((normal(&tab, iron), normal(&tab, rune)), ((0.6, true), (0.6, true)));
        tab.auto_material(rune);
        assert_eq!((normal(&tab, iron), normal(&tab, rune)), ((0.5, false), (0.5, false)));
        assert_eq!(std::fs::read(&other).unwrap(), b"someone else's");
        assert!(std::fs::read_dir(&dir).unwrap().flatten().all(|f| !f.file_name().to_string_lossy().contains(".tmp")));
        // edit mode writes a map's name into the .mtl and brings the picture along
        let far = dir.join("elsewhere");
        std::fs::create_dir_all(&far).unwrap();
        for (name, bytes) in [("glyph.png", "new"), ("oak_n.png", "not the oak_n.png in txt16"), ("a b.png", ""), ("c.jpg", "")] {
            std::fs::write(far.join(name), bytes).unwrap();
        }
        // nor may two pictures of one name wait for the same place
        std::fs::create_dir_all(far.join("b")).unwrap();
        std::fs::write(far.join("b/GLYPH.png"), b"another").unwrap();
        std::fs::write(far.join("b/glyph.dds"), b"another").unwrap();
        for bad in ["oak_n.png", "a b.png", "c.jpg", "gone.png"] {
            assert!(tab.name_map(rune, 0, &far.join(bad)).is_err(), "{bad}");
        }
        (tab.data, tab.disk) = (data.clone(), data.clone());
        tab.path = bin.clone();
        assert!(!tab.dirty());
        tab.name_map(rune, 0, &far.join("glyph.png")).unwrap();
        assert_eq!(tab.changes(), ["rune.mtl: normal map none -> glyph"]);
        assert!(tab.name_map(oak, 0, &far.join("b/GLYPH.png")).is_err() && tab.name_map(rune, 1, &far.join("b/glyph.dds")).is_err());
        tab.name_map(oak, 0, &far.join("glyph.png")).unwrap(); // the same picture twice is one copy
        assert_eq!(tab.save_plan(&bin).iter().map(|w| w.copy).collect::<Vec<_>>(), [true, false, false]);
        tab.shading[oak] = Some(Shading::read(dir.join("txt16/oak.mtl")));
        assert_eq!(tab.save_plan(&bin).iter().map(|w| w.copy).collect::<Vec<_>>(), [true, false]);
        assert!(!dir.join("txt16/glyph.png").exists());
        tab.save(&bin).unwrap();
        assert_eq!(std::fs::read(dir.join("txt16/glyph.png")).unwrap(), b"new");
        let folder = Shading::read(dir.join("txt16/rune.mtl")).mtl.normal_map;
        assert!(folder.as_deref() == Some("obj/txt16/glyph") && !tab.dirty(), "{folder:?}");
        // a material name with a path in it (the .bin is untrusted) stays in the texture folder
        for (name, want) in [("oak.png", Some("oak.mtl")), ("..\\..\\x.png", Some("x.mtl")), ("C:\\a/b.dds", Some("b.mtl")), ("C:x", Some("x.mtl")), ("a/..", None), ("", None)] {
            assert_eq!(mtl_beside(&dir, name), want.map(|w| dir.join(w)), "{name}");
        }
        // the surroundings are found by themselves only if there is no doubt
        let envs = dir.join("tex/envmaps");
        std::fs::create_dir_all(envs.join("2d")).unwrap();
        assert_eq!((env_folder(&dir.join("obj/more")), only_picture(&envs)), (Some(envs.clone()), Err(0)));
        for (name, want) in [("Hall.dds", Ok("Hall.dds")), ("hall.png", Ok("Hall.dds")), ("readme.txt", Ok("Hall.dds")), ("cave.tga", Err(2))] {
            std::fs::write(envs.join(name), b"").unwrap();
            assert_eq!(only_picture(&envs), want.map(|w| envs.join(w)), "{name}");
        }
        // a dropped picture on their row is for them, a .mtl is not
        let rows = [(AROUND, Rect::new(0.0, 0.0, 9.0, 9.0))];
        let to = |file: &str| drop_target(&tab, &rows, Some(vec2(1.0, 1.0)), Path::new(file), file.ends_with("mtl"));
        assert_eq!((to("a.png"), to("rune.mtl")), (Some(AROUND), Some((rune, None))));
        // a cube map is written as a map; anything but a dds, or into a file of old layers, is not
        std::fs::write(far.join("room.dds"), b"cube").unwrap();
        assert!(tab.name_map(rune, 2, &far.join("glyph.png")).is_err());
        tab.name_map(rune, 2, &far.join("room.dds")).unwrap();
        assert_eq!(tab.changes(), ["rune.mtl: reflection map none -> room", "rune.mtl: reflection 0 -> 1"]);
        tab.shading[oak].as_mut().unwrap().mtl = Mtl::parse("env_map 0.3 1 x", &mut |_| None);
        assert!(tab.step(oak, 0, 0.1).is_err());

        // the builder's text and the side panel's numbers are one state and one save
        // (iron.mtl: no window needed once it names no maps)
        let steel = dir.join("txt16/iron.mtl");
        std::fs::write(&steel, "# mine\r\nshader gloss 0.5 0 ; soft\r\n").unwrap();
        (tab.over[iron], tab.shading) = (Default::default(), (0..n).map(|_| None).collect());
        tab.over[iron][0] = Some(steel.clone());
        tab.load_slot(iron);
        tab.step(iron, 4, 0.25).unwrap();
        let out = tab.shading[iron].as_ref().unwrap().out();
        tab.rewrite(iron, matdoc::insert(&out, Side::All, None, &["no_mipmap".into()]).0);
        assert_eq!(tab.changes(), ["iron.mtl: - shader gloss 0.5 0 ; soft", "iron.mtl: + shader gloss 0.75 0 ; soft", "iron.mtl: + no_mipmap"]);
        tab.step(iron, 4, -0.25).unwrap(); // back to what the file has, the builder's line stays
        assert_eq!(tab.changes(), ["iron.mtl: + no_mipmap"]);
        tab.step(iron, 1, 0.5).unwrap();
        let plan = tab.save_plan(&bin);
        assert_eq!(plan.len(), 1);
        tab.save(&bin).unwrap();
        assert!(!tab.dirty());
        assert_eq!(std::fs::read_to_string(&steel).unwrap(), "# mine\r\nshader gloss 0.5 0 ; soft\r\nno_mipmap\r\n.ifdef HWTL\r\nshader specular 0.5 0 0\r\n.endif\r\n");
        // a builder change that is undone is no change; a new file left empty is not made
        let out = tab.shading[iron].as_ref().unwrap().out();
        tab.rewrite(iron, matdoc::insert(&out, Side::All, None, &["force_opaque".into()]).0);
        assert!(tab.dirty());
        tab.rewrite(iron, out);
        assert!(!tab.dirty() && tab.save_plan(&bin).is_empty());
        tab.over[iron][1] = Some(far.join("glyph.png"));
        let named = matdoc::insert(&tab.shading[iron].as_ref().unwrap().out(), Side::All, None, &["shader map normal gone".into()]).0;
        tab.rewrite(iron, named);
        assert!(tab.over[iron][1].is_none());
        // a picture in tex/envmaps is named where it is, one from elsewhere is copied
        std::fs::write(envs.join("sky.dds"), b"sky").unwrap();
        assert_eq!(tab.bring_picture(iron, true, &envs.join("sky.dds"), "").unwrap(), "tex/envmaps/sky");
        assert!(tab.shading[iron].as_ref().unwrap().bring.is_empty());
        std::fs::write(far.join("lamp.dds"), b"lamp").unwrap();
        assert_eq!(tab.bring_picture(iron, true, &far.join("lamp.dds"), "").unwrap(), "obj/txt16/lamp");
        assert_eq!(tab.shading[iron].as_ref().unwrap().bring.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
