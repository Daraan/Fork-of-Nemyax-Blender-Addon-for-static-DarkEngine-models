//! A `.mtl` as the material builder sees it: the table of every parameter of NewDark's material-format.txt and
//! hwtl_variant.txt, the text as lines that keep their bytes, the edits on it and what is wrong with a line.
//! No window. A file is untrusted input: nothing here may panic.

use crate::mtl::Mtl;

/// What one argument of a line is.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Type {
    /// `low`, `high`: how far < > go; `limit`: the documents give this range
    Num { int: bool, low: f32, high: f32, step: f32, limit: bool },
    /// optional 0 or 1; without it the line means 1
    Flag,
    Word(&'static [&'static str]),
    /// one or more of these
    Words(&'static [&'static str]),
    /// an optional `*`
    Star,
    /// a picture's name
    Picture,
    /// a cube map's name
    Cube,
    /// pictures of an animation
    Pictures,
    /// another material file
    Include,
}

#[derive(Clone, Copy, Debug)]
pub struct Arg {
    pub name: &'static str,
    pub kind: Type,
    pub optional: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Group {
    General,
    /// the older material layers
    Layer,
    /// `shader` lines of the HWTL renderer
    Shader,
    /// inside `render_pass { }`
    Pass,
}

#[derive(Debug)]
pub struct Param {
    /// the words that start the line
    pub key: &'static str,
    pub group: Group,
    pub args: &'static [Arg],
    /// the arguments of a new line; `{n}` is the texture's own folder and name
    pub new: &'static str,
    /// what the documents say applies without the line or the argument
    pub default: &'static str,
    pub help: &'static str,
    /// where it applies, what to watch
    pub note: &'static str,
    /// why the add list does not offer it; "" = offered
    pub off: &'static str,
    pub drawn: bool,
    /// more than one such line is meant
    pub many: bool,
}

const fn arg(name: &'static str, kind: Type) -> Arg {
    Arg { name, kind, optional: false }
}
const fn num(name: &'static str, low: f32, high: f32, step: f32) -> Arg {
    arg(name, Type::Num { int: false, low, high, step, limit: false })
}
const fn int(name: &'static str, low: f32, high: f32, step: f32) -> Arg {
    arg(name, Type::Num { int: true, low, high, step, limit: false })
}
/// A number with a range the documents give.
const fn lim(name: &'static str, int: bool, low: f32, high: f32, step: f32) -> Arg {
    arg(name, Type::Num { int, low, high, step, limit: true })
}
const fn word(name: &'static str, words: &'static [&'static str]) -> Arg {
    arg(name, Type::Word(words))
}
const fn opt(a: Arg) -> Arg {
    Arg { name: a.name, kind: a.kind, optional: true }
}
const fn p(key: &'static str, group: Group, args: &'static [Arg], new: &'static str, default: &'static str, help: &'static str) -> Param {
    Param { key, group, args, new, default, help, note: "", off: "", drawn: false, many: false }
}
impl Param {
    const fn on(mut self, note: &'static str) -> Param {
        self.note = note;
        self
    }
    const fn off(mut self, why: &'static str) -> Param {
        self.off = why;
        self
    }
    const fn drawn(mut self) -> Param {
        self.drawn = true;
        self
    }
    const fn many(mut self) -> Param {
        self.many = true;
        self
    }
}

const ON: &[Arg] = &[opt(arg("on", Type::Flag))];
const WAVES: &[&str] = &["SINE", "ABS_SINE", "TRIANGLE", "SQUARE", "SAWTOOTH", "INV_SAWTOOTH", "TURB"];
const BLENDS: &[&str] = &["ZERO", "ONE", "SRC_ALPHA", "INV_SRC_ALPHA", "SRC_COLOR", "INV_SRC_COLOR", "DST_ALPHA", "INV_DST_ALPHA", "DST_COLOR", "INV_DST_COLOR"];
const STRENGTH: Arg = num("intensity", 0.0, 1.0, 0.05);
const FACTOR: Arg = num("tex factor", 0.0, 1.0, 0.05);
const WAVE_FN: Arg = word("function", WAVES);
const BIAS: Arg = num("bias", -10.0, 10.0, 0.05);
const AMPLITUDE: Arg = num("amplitude", -360.0, 360.0, 0.05);
const PHASE: Arg = lim("phase", false, 0.0, 1.0, 0.05);
const FREQUENCY: Arg = int("ms", 0.0, 1_000_000.0, 100.0);
const STEPS: Arg = opt(int("steps", -1000.0, 1000.0, 1.0));
const WAVE: &[Arg] = &[WAVE_FN, BIAS, AMPLITUDE, PHASE, FREQUENCY, STEPS];
const MAX_DIST: Arg = num("max dist", 0.0, 1000.0, 1.0);
const LUT: Arg = arg("lookup", Type::Picture);
const U: Arg = num("u", -100.0, 100.0, 0.05);
const V: Arg = num("v", -100.0, 100.0, 0.05);
const DEGREES: Arg = num("degrees", -360.0, 360.0, 15.0);
const ENVTEX: &[Arg] = &[opt(lim("mode", true, 0.0, 2.0, 1.0))];
const TEXTURE: Arg = arg("picture", Type::Picture);
const FRAMES: Arg = int("max frames", 0.0, 1000.0, 1.0);

const ANIMATED: &str = "Animated textures only. DromEd's Texture Anim Data wins, unless force_ani_settings.";
const NO_MESH: &str = "Not on characters (MESH models).";
const WAVE_HELP: &str = "Wave: function * amplitude + bias; phase shifts it, ms is one period.";

use Group::{General, Layer, Pass, Shader};

/// Every parameter. The builder's controls, its checks and the tests all come from here.
pub static PARAMS: &[Param] = &[
    p("include", General, &[arg("file", Type::Include)], "{n}.inc", "none", "Reads another material file of the same folder here: settings many textures share.").drawn().many(),
    p("tile_factor", General, &[int("u", -16.0, 16.0, 1.0), opt(int("v", -16.0, 16.0, 1.0))], "2", "not described", "The picture holds N tiles of the original: 2 shows it twice as large, -2 repeats it twice.").on("Not on characters. Meant for texture upgrades.").drawn(),
    p("force_opaque", General, ON, "", "not described", "Treat the texture as having no alpha.").drawn(),
    p("force_full_alpha", General, ON, "", "not described", "Blend an alpha keyed (cut out) texture smoothly instead.").drawn(),
    p("force_alpha_key", General, ON, "", "not described", "Treat a texture with smooth alpha as cut out. DXT1 pictures have holes only with this line or force_full_alpha, which wins if both are there.").drawn(),
    p("edge_padding", General, ON, "", "a game option", "Asks for, or refuses (0), padding around cut out edges."),
    p("no_mipmap", General, ON, "", "not described", "Switches mip-mapping (smaller copies for distance) off.").drawn(),
    p("uv_clamp", General, ON, "", "wraps", "The texture does not repeat (base surface only).").on("Objects and characters; no effect on terrain."),
    p("render_material_only", General, ON, "", "not described", "Skips the base surface and draws only the layers.").on("No effect without layers."),
    p("force_local_pal", General, &[], "", "not described", "A palette image keeps its own palette.").on("Palette images (gif, pcx) only."),
    p("legacy_chroma_key", General, ON, "", "not described", "Old colour key transparency. Normally avoid it.").on("Only for an old texture that needs it."),
    p("chroma_key_to_alpha", General, ON, "", "not described", "Turns the colour key into cut out alpha.").on("Only with legacy_chroma_key."),
    p("ani_rate", General, &[int("ms", 0.0, 100_000.0, 10.0)], "250", "250", "Milliseconds per frame of an animated texture.").on(ANIMATED),
    p("ani_frames", General, &[int("frames", 0.0, 1000.0, 1.0)], "0", "0", "Number of frames; 0: as many as there are files.").on("Animated textures only."),
    p("ani_mode", General, &[arg("modes", Type::Words(&["WRAP", "REVERSE", "PINGPONG"]))], "WRAP", "WRAP", "How the frames run. PINGPONG and WRAP exclude each other.").on(ANIMATED),
    p("force_ani_settings", General, ON, "", "not described", "Uses ani_rate and ani_mode even against Texture Anim Data.").on("Animated textures only."),
    p("terrain_scale", General, &[int("width", 1.0, 4096.0, 1.0), opt(int("height", 1.0, 4096.0, 1.0))], "64", "not described", "Size the texture counts as on terrain: a power of two, at most the real size.").off("terrain only: an object does not use it"),
    p("env_map", Layer, &[num("alpha", 0.0, 1.0, 0.05), num("scale", 0.0, 16.0, 0.25), arg("mission first", Type::Star), TEXTURE], "0.3 1 {n}_env", "none",
        "Reflection layer: strength, tiling (1 for a cube map), picture. *: a map of the mission goes first, the picture may be left out.").on(NO_MESH).drawn().many(),
    p("illum_map", Layer, &[num("intensity", 0.0, 1.0, 0.05), TEXTURE], "1 {n}_glow", "none", "Glow layer: the picture is added on top, unlit.").on(NO_MESH).many(),
    p("render_pass", Layer, &[], "", "none", "A free extra layer; at most 6 with env_map and illum_map.").on("Not on characters. Slow on objects with many polygons.").many(),
    p("shader map normal", Shader, &[TEXTURE], "{n}_n", "none", "Normal map: RGB bumps (DirectX, green up), alpha is height.").drawn(),
    p("shader normal", Shader, &[num("strength", 0.0, 1.0, 0.05)], "1", "0", "Strength of the bumps. 0: the normal map does nothing.").drawn(),
    p("shader height", Shader, &[num("scale", -1.0, 1.0, 0.01), num("centre", 0.0, 1.0, 0.05)], "0.05 0.5", "0 0", "Depth from the normal map's alpha: scale 1 = one unit, centre = height of the surface.").drawn(),
    p("shader map specular", Shader, &[TEXTURE], "{n}_s", "none", "R highlight strength, G gloss, B reflection, A glow.").drawn(),
    p("shader specular", Shader, &[STRENGTH, FACTOR, num("metal", 0.0, 1.0, 0.05)], "0.5 0 0", "0 0 0", "Highlights: strength, how much the map's R counts, tint by the colour (metal).").drawn(),
    p("shader gloss", Shader, &[STRENGTH, FACTOR], "0.5 0", "0 0", "How sharp highlights and reflections are; factor: how much the map's G counts.").drawn(),
    p("shader environment", Shader, &[STRENGTH, FACTOR, num("incidence", 0.0, 1.0, 0.05), num("blur", 0.0, 1.0, 0.05)], "0.5 0 0 0", "0 0 0 0",
        "Reflection: strength, how much the map's B counts, stronger at flat angles, blur of dull surfaces.").drawn(),
    p("shader map environment", Shader, &[arg("cube map", Type::Cube)], "{n}_env", "the live surroundings", "A fixed cube map (dds) instead of the surroundings the game draws itself.").drawn(),
    p("shader use_location_envtex", Shader, ENVTEX, "1", "0", "The mission's environment map: 1 before the picture named, 2 that or nothing.").drawn(),
    p("shader illumination", Shader, &[STRENGTH, FACTOR], "1 1", "0 0", "Self light; factor 1: only where the specular map's alpha says so.").drawn(),
    p("shader diffuse", Shader, &[num("intensity", 0.0, 2.0, 0.05), FACTOR], "1 1", "1 1", "Strength of the texture's own colour.").drawn(),
    p("shader water", Shader, &[word("side", &["in", "out"]), int("r", 0.0, 255.0, 5.0), int("g", 0.0, 255.0, 5.0), int("b", 0.0, 255.0, 5.0), num("speed", 0.0, 10_000.0, 50.0),
        num("alpha low", 0.0, 1.0, 0.05), num("alpha high", 0.0, 1.0, 0.05), num("ior", 1.0, 3.0, 0.01)], "out 195 225 255 700 0.5 1 1.33", "not described",
        "Water seen from in or out: colour, speed, two alphas, refraction index.").on("Made for water surfaces; on objects not described.").many(),

    p("texture", Pass, &[TEXTURE], "{n}_fx", "none", "The layer's picture; $TEXTURE is the base texture, $LIGHTMAP the lightmap."),
    p("texture {", Pass, &[arg("pictures", Type::Pictures)], "{n}_fx {n}_fx2 }", "none", "Animation from the pictures listed."),
    p("texture *", Pass, &[FRAMES, TEXTURE], "0 {n}_fx", "none", "Animation from numbered files; max frames 0: all."),
    p("texture *_", Pass, &[FRAMES, TEXTURE], "0 {n}_fx", "none", "Numbered files with an underscore before the number."),
    p("blend", Pass, &[word("source", BLENDS), word("target", BLENDS)], "SRC_ALPHA ONE", "SRC_ALPHA INV_SRC_ALPHA", "How the layer is put over what is there."),
    p("shaded", Pass, ON, "", "not described", "The layer is lit like the base surface.").on("No effect with a cube map."),
    p("alpha", Pass, &[num("alpha", 0.0, 1.0, 0.05)], "0.5", "not described", "Strength of the layer."),
    p("rgb", Pass, &[num("r", 0.0, 1.0, 0.05), num("g", 0.0, 1.0, 0.05), num("b", 0.0, 1.0, 0.05)], "1 1 1", "1 1 1", "Colour of the layer."),
    p("replace_alpha", Pass, ON, "", "multiplied", "The layer's alpha replaces the surface's instead of multiplying it."),
    p("uv_source", Pass, &[word("source", &["TEXTURE", "LIGHTMAP", "ENVIRONMENT", "PROJECTION"])], "ENVIRONMENT", "TEXTURE", "Where the texture coordinates come from."),
    p("uv_clamp", Pass, ON, "", "wraps", "The layer's picture does not repeat."),
    p("use_location_envtex", Pass, ENVTEX, "1", "0", "The mission's environment map: 1 before the picture, 2 that or no layer."),
    p("uv_mod scale", Pass, &[U, V], "1 1", "1 1", "Tiles the picture more (2) or less (0.5) often."),
    p("uv_mod offset", Pass, &[U, V], "0 0", "0 0", "Moves the picture; 1 is one tile."),
    p("uv_mod rotate", Pass, &[DEGREES], "0", "0", "Turns the picture."),
    p("uv_mod pivot", Pass, &[U, V], "0.5 0.5", "0.5 0.5 (cube map 0 0)", "The point the other changes turn around."),
    p("uv_mod scroll", Pass, &[U, V, opt(int("u steps", 0.0, 1000.0, 1.0)), opt(int("v steps", 0.0, 1000.0, 1.0))], "0.1 0", "not described", "Moves on and on, in tiles per second; steps make it jump."),
    p("uv_mod spin", Pass, &[num("degrees/s", -3600.0, 3600.0, 15.0), STEPS], "45", "not described", "Turns on and on."),
    p("uv_mod scale_wave", Pass, WAVE, "SINE 1 0.1 0 1000", "none", WAVE_HELP).many(),
    p("uv_mod uscale_wave", Pass, WAVE, "SINE 1 0.1 0 1000", "none", WAVE_HELP).many(),
    p("uv_mod vscale_wave", Pass, WAVE, "SINE 1 0.1 0 1000", "none", WAVE_HELP).many(),
    p("uv_mod uoffset_wave", Pass, WAVE, "SINE 0 0.1 0 1000", "none", WAVE_HELP),
    p("uv_mod voffset_wave", Pass, WAVE, "SINE 0 0.1 0 1000", "none", WAVE_HELP),
    p("uv_mod rotate_wave", Pass, WAVE, "SINE 0 15 0 1000", "none", "Wave in degrees: the picture rocks."),
    p("rgb func incidence", Pass, &[num("r", 0.0, 1.0, 0.05), num("g", 0.0, 1.0, 0.05), num("b", 0.0, 1.0, 0.05), MAX_DIST, LUT], "1 1 1 10 {n}_lut", "none",
        "Colour by view angle: looked up in a picture (left 0, right 90 degrees; rows: distance)."),
    p("rgb func wave", Pass, WAVE, "SINE 0.5 0.5 0 1000", "none", WAVE_HELP),
    p("alpha func incidence", Pass, &[num("alpha", 0.0, 1.0, 0.05), MAX_DIST, LUT], "0.75 10 {n}_lut", "none", "Strength by view angle, from the blue channel of a lookup picture."),
    p("alpha func wave", Pass, &[WAVE_FN, BIAS, AMPLITUDE, PHASE, FREQUENCY], "SINE 0.5 0.5 0 1000", "none", WAVE_HELP),
    p("ani_rate", Pass, &[int("ms", 0.0, 100_000.0, 10.0)], "250", "250", "Milliseconds per frame of the layer's animation.").on("Animated pictures only."),
    p("ani_mode", Pass, &[arg("modes", Type::Words(&["NORMAL", "REVERSE", "RAND", "PINGPONG"]))], "NORMAL", "NORMAL", "How the layer's frames run.").on("Animated pictures only."),
    p("mipmap_bias", Pass, &[lim("bias", false, -16.0, 16.0, 0.5)], "0", "0", "Sharper or blurrier. Normally leave it out."),
];

pub fn param(key: &str, pass: bool) -> Option<&'static Param> {
    PARAMS.iter().find(|p| p.key == key && (p.group == Pass) == pass)
}

/// Which renderer reads a line: all, only HWTL, only the others; `Never`: inside both HWTL branches.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Side {
    All,
    Hwtl,
    Other,
    Never,
}

impl Side {
    pub fn meets(self, other: Side) -> bool {
        self != Side::Never && other != Side::Never && (self == Side::All || other == Side::All || self == other)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum What {
    /// empty or a comment
    Blank,
    Directive,
    /// only braces
    Brace,
    Code,
}

#[derive(Debug)]
pub struct Line {
    pub what: What,
    /// None: a line the documents do not know
    pub param: Option<&'static Param>,
    /// the arguments, as places in the line
    pub args: Vec<(usize, usize)>,
    pub side: Side,
    /// read with DX6 and config variables not set, as Viewer2 takes them
    pub live: bool,
    /// the other conditions it hangs on; "" none
    pub cond: String,
    /// the open `.ifdef` lines and their branch: lines with the same one can change places
    pub scope: Vec<(usize, bool)>,
    /// the `render_pass` line this one is inside
    pub pass: Option<usize>,
    /// the last line of this entry: a `render_pass` ends with its `}`
    pub last: usize,
}

/// The lines, each with its line end: joined they are the text again, byte for byte.
pub fn split(text: &str) -> Vec<String> {
    text.split_inclusive('\n').map(str::to_string).collect()
}

/// A line's words as byte places. Comment lines have none, `;` starts a comment, braces are words, "..." is one.
pub fn words(line: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let start = line.len() - line.trim_start_matches(|c: char| c == '\u{feff}' || c.is_whitespace()).len();
    if line[start..].starts_with('#') || line[start..].starts_with("//") {
        return out;
    }
    let (mut from, mut quoted) = (None, false);
    for (i, c) in line.char_indices().skip_while(|c| c.0 < start) {
        if c == ';' {
            break;
        }
        let brace = !quoted && (c == '{' || c == '}');
        if (c.is_whitespace() && !quoted) || brace {
            out.extend(from.take().map(|f| (f, i)));
            if brace {
                out.push((i, i + 1));
            }
        } else {
            quoted ^= c == '"';
            from.get_or_insert(i);
        }
    }
    let end = line.find(';').unwrap_or(line.len());
    out.extend(from.map(|f| (f, line[..end].trim_end().len())));
    out
}

/// The word at `at`, without quotes.
pub fn word_at(line: &str, at: (usize, usize)) -> &str {
    line[at.0..at.1].trim_matches('"')
}

pub fn scan(text: &str) -> Vec<Line> {
    let raw = split(text);
    let tokens: Vec<Vec<(usize, usize)>> = raw.iter().map(|l| words(l)).collect();
    // open blocks: the line, the name, whether this branch wants it set
    let mut open: Vec<(usize, String, bool)> = Vec::new();
    let mut deeper = 0; // blocks past a depth no real file has: the lines would cost its square
    let mut out: Vec<Line> = Vec::with_capacity(raw.len());
    let mut pass: Option<(usize, usize)> = None; // header and last line
    for (i, (line, tok)) in raw.iter().zip(&tokens).enumerate() {
        let mut lower: Vec<String> = tok.iter().map(|&t| word_at(line, t).to_ascii_lowercase()).collect();
        let command = lower.first().filter(|w| w.starts_with('.')).cloned();
        match command.as_deref() {
            Some(".ifdef") | Some(".ifndef") if open.len() >= 32 => deeper += 1,
            Some(".else") if deeper > 0 => {}
            Some(".endif") if deeper > 0 => deeper -= 1,
            Some(".ifdef") | Some(".ifndef") => open.push((i, lower.get(1).cloned().unwrap_or_default(), command.as_deref() == Some(".ifdef"))),
            Some(".else") => {
                if let Some(last) = open.last_mut() {
                    last.2 = !last.2;
                }
            }
            Some(".endif") => drop(open.pop()),
            _ => {}
        }
        let (hwtl, other): (Vec<_>, Vec<_>) = open.iter().partition(|o| o.1 == "hwtl");
        let side = match (hwtl.iter().any(|o| o.2), hwtl.iter().any(|o| !o.2)) {
            (true, true) => Side::Never,
            (true, false) => Side::Hwtl,
            (false, true) => Side::Other,
            _ => Side::All,
        };
        let cond = other.iter().map(|o| format!("{}{}", if o.2 { "" } else { "not " }, o.1)).collect::<Vec<_>>().join(", ");
        let live = side != Side::Never && other.iter().all(|o| !o.2);
        let scope = open.iter().map(|o| (o.0, o.2)).collect();
        let braces = lower.iter().all(|w| w == "{" || w == "}");
        let what = if command.is_some() { What::Directive } else if tok.is_empty() { What::Blank } else if braces { What::Brace } else { What::Code };
        let inside = pass.filter(|p| i > p.0 && i <= p.1).map(|p| p.0);
        let (mut found, mut args) = (None, Vec::new());
        if what == What::Code {
            let skip = lower.iter().take_while(|w| *w == "{").count();
            lower.drain(..skip);
            // the longest key that the line starts with
            found = PARAMS.iter().filter(|p| (p.group == Pass) == inside.is_some())
                .filter(|p| p.key.split(' ').enumerate().all(|(k, w)| lower.get(k).is_some_and(|l| l == w)))
                .max_by_key(|p| p.key.len());
            let used = found.map_or(1, |p| p.key.split(' ').count());
            args = tok.iter().skip(skip + used).copied().take_while(|&t| !matches!(&line[t.0..t.1], "{" | "}")).collect();
        }
        let mut last = i;
        if inside.is_none() && found.is_some_and(|p| p.key == "render_pass") {
            args.clear();
            last = block_end(&raw, &tokens, i);
            pass = Some((i, last));
        }
        out.push(Line { what, param: found, args, side, live, cond, scope, pass: inside, last });
    }
    out
}

/// The line with the `}` of the `render_pass` at `at`; `at` if it opens no block, the last line if it does not close.
fn block_end(raw: &[String], tokens: &[Vec<(usize, usize)>], at: usize) -> usize {
    let (mut depth, mut opened) = (0i32, false);
    for (i, (line, tok)) in raw.iter().zip(tokens).enumerate().skip(at) {
        if !opened && i > at && tok.first().is_some_and(|&t| &line[t.0..t.1] != "{") {
            return at;
        }
        for &t in tok {
            match &line[t.0..t.1] {
                "{" => (depth, opened) = (depth + 1, true),
                "}" => depth -= 1,
                _ => {}
            }
        }
        if opened && depth <= 0 {
            return i;
        }
    }
    if opened { raw.len() - 1 } else { at }
}

pub fn is_layer(l: &Line) -> bool {
    l.param.is_some_and(|p| p.group == Layer)
}

/// The words of a line that the arguments of the table take: one entry per table argument (`None`: not given).
pub fn bind(line: &str, l: &Line) -> Vec<Option<usize>> {
    let Some(p) = l.param else { return Vec::new() };
    let mut next = 0;
    p.args.iter().map(|a| {
        let here = l.args.get(next).map(|&t| word_at(line, t));
        let takes = here.is_some() && (a.kind != Type::Star || here == Some("*"));
        takes.then(|| {
            next += 1;
            next - 1
        })
    }).collect()
}

/// Text of a problem and its line; `usize::MAX`: the whole file.
pub type Problem = (usize, String);

const FILE: usize = usize::MAX;

fn short(s: &str) -> String {
    if s.chars().count() > 40 { s.chars().take(40).chain(['…']).collect() } else { s.to_string() }
}

/// Whether the renderer `side` gets both layers and `shader` lines from this file's own lines.
fn mixes(lines: &[Line], side: Side) -> bool {
    let any = |group| lines.iter().any(|l| l.live && l.side.meets(side) && l.param.is_some_and(|p| p.group == group));
    any(Layer) && any(Shader)
}

pub fn mixed(lines: &[Line]) -> bool {
    mixes(lines, Side::Hwtl) || mixes(lines, Side::Other)
}

/// What is wrong, by line. `mtl`: what the HWTL renderer reads, includes followed. `found`: is there a file of
/// this name.
pub fn check(text: &str, lines: &[Line], mtl: &Mtl, found: &mut dyn FnMut(&str, Type) -> bool) -> Vec<Problem> {
    let raw = split(text);
    let mut out: Vec<Problem> = Vec::new();
    let mut open: Vec<(usize, bool)> = Vec::new(); // line, had its .else
    for (i, l) in lines.iter().enumerate() {
        let line = raw[i].as_str();
        let toks = words(line);
        let first = toks.first().map(|&t| word_at(line, t).to_ascii_lowercase()).unwrap_or_default();
        let mut say = |s: String| out.push((i, s));
        match l.what {
            What::Blank | What::Brace => continue,
            What::Directive => {
                match first.as_str() {
                    ".ifdef" | ".ifndef" => {
                        if toks.len() < 2 {
                            say(format!("{first} without a name"));
                        }
                        open.push((i, false));
                    }
                    ".else" => match open.last_mut() {
                        Some(o) if !o.1 => o.1 = true,
                        _ => say(".else without its .ifdef".into()),
                    },
                    ".endif" => {
                        if open.pop().is_none() {
                            say(".endif without its .ifdef".into());
                        }
                    }
                    _ => say(format!("{}: not described", short(&first))),
                }
                continue;
            }
            What::Code => {}
        }
        let Some(p) = l.param else {
            let what = if l.pass.is_some() { "in a render_pass" } else if first == "shader" { "shader line" } else { "line" };
            say(format!("unknown {what}: what the game does with it is not described"));
            continue;
        };
        if p.key == "render_pass" {
            if l.last == i && !toks.iter().any(|&t| &line[t.0..t.1] == "{") {
                say("render_pass without { }".into());
            } else if !lines[i..=l.last].iter().zip(&raw[i..=l.last]).any(|(_, r)| words(r).iter().any(|&t| &r[t.0..t.1] == "}")) {
                say("render_pass: the } is missing".into());
            }
        }
        let bound = bind(line, l);
        let star = p.args.iter().zip(&bound).any(|(a, b)| a.kind == Type::Star && b.is_some());
        let variadic = p.args.iter().any(|a| matches!(a.kind, Type::Words(_) | Type::Pictures));
        let missing: Vec<&str> = p.args.iter().zip(&bound)
            .filter(|(a, b)| b.is_none() && !a.optional && a.kind != Type::Star && !(star && a.kind == Type::Picture)).map(|(a, _)| a.name).collect();
        if !missing.is_empty() {
            say(format!("{}: missing {}", p.key, missing.join(", ")));
        }
        if p.key == "texture {" && l.args.len() == 1 {
            say("an animation needs two pictures or more".into());
        }
        let used = bound.iter().flatten().count();
        if !variadic && l.args.len() > used && p.key != "render_pass" {
            say(format!("{}: {} word(s) too many", p.key, l.args.len() - used));
        }
        for (a, b) in p.args.iter().zip(&bound) {
            let Some(at) = *b else { continue };
            let words_here: Vec<&str> = if matches!(a.kind, Type::Words(_) | Type::Pictures) { l.args[at..].iter().map(|&t| word_at(line, t)).collect() } else { vec![word_at(line, l.args[at])] };
            for w in words_here {
                match a.kind {
                    Type::Num { int, mut low, mut high, limit, .. } => {
                        let turb = a.name == "phase" && l.args.iter().any(|&t| word_at(line, t).eq_ignore_ascii_case("TURB"));
                        if turb {
                            (low, high) = (0.0, 511.0);
                        }
                        match w.parse::<f32>().ok().filter(|v| v.is_finite()) {
                            None => say(format!("{}: {} is not a number", a.name, short(w))),
                            Some(v) if int && v.fract() != 0.0 => say(format!("{}: {} is not a whole number", a.name, short(w))),
                            Some(v) if limit && !(low..=high).contains(&v) => say(format!("{}: {} is outside {low} to {high}", a.name, short(w))),
                            Some(v) if a.name == "steps" && v.abs() < 2.0 => say("steps: at least 2 (or -2)".into()),
                            Some(v) if p.key == "terrain_scale" && !(v >= 1.0 && (v as u32).is_power_of_two()) => say(format!("{}: {} is not a power of two", a.name, short(w))),
                            Some(_) => {}
                        }
                    }
                    Type::Flag if w != "0" && w != "1" => say(format!("{} is not 0 or 1", short(w))),
                    Type::Word(list) | Type::Words(list) if !list.iter().any(|x| x.eq_ignore_ascii_case(w)) => say(format!("{} is not one of {}", short(w), list.join(", "))),
                    Type::Picture | Type::Cube | Type::Pictures | Type::Include if !w.starts_with('$') && !found(w, a.kind) => say(format!("{}: no file of this name found", short(w))),
                    _ => {}
                }
            }
        }
        let has = |w: &str| l.args.iter().any(|&t| word_at(line, t).eq_ignore_ascii_case(w));
        if p.key == "ani_mode" && has("PINGPONG") && has("WRAP") {
            say("PINGPONG and WRAP exclude each other".into());
        }
        if !p.many && l.live {
            let same = |o: &&Line| o.live && o.pass == l.pass && o.side.meets(l.side) && o.param.is_some_and(|q| std::ptr::eq(q, p));
            if let Some((n, _)) = lines[..i].iter().enumerate().find(|(_, o)| same(o)) {
                say(format!("also set on line {}: which one counts is not described", n + 1));
            }
        }
        if p.group == Shader && l.side == Side::Other {
            say("shader lines are for the HWTL renderer: not read here".into());
        }
        if p.group == Layer && l.live && [Side::Hwtl, Side::Other].into_iter().any(|r| l.side.meets(r) && mixes(lines, r)) {
            say("layer and shader lines for one renderer: NewDark does not support that".into());
        }
        if p.key.starts_with("uv_mod") {
            // what the document calls mutually exclusive
            let clash = |k: &str| match p.key {
                "uv_mod scale" => k.ends_with("scale_wave"),
                "uv_mod offset" => k == "uv_mod scroll" || k.ends_with("offset_wave"),
                "uv_mod scroll" => k == "uv_mod offset" || k.ends_with("offset_wave"),
                "uv_mod rotate" => k == "uv_mod spin" || k == "uv_mod rotate_wave",
                "uv_mod spin" => k == "uv_mod rotate" || k == "uv_mod rotate_wave",
                _ => false,
            };
            if let Some(q) = lines.iter().filter(|o| o.pass == l.pass).filter_map(|o| o.param).find(|q| clash(q.key)) {
                say(format!("excludes {}", q.key));
            }
        }
        if l.live && l.side != Side::Other {
            let nothing = match p.key {
                "shader map normal" => (mtl.normal == 0.0).then_some("shader normal"),
                "shader map specular" => (mtl.specular[0] == 0.0 && mtl.illumination[0] == 0.0 && mtl.environment[0] == 0.0).then_some("shader specular, illumination or environment"),
                "shader map environment" => (mtl.environment[0] == 0.0).then_some("shader environment"),
                _ => None,
            };
            if let Some(need) = nothing {
                say(format!("no strength: without {need} this map does nothing"));
            }
        }
        let anywhere = |k: &str| lines.iter().any(|o| o.param.is_some_and(|q| q.key == k));
        if p.key == "chroma_key_to_alpha" && !anywhere("legacy_chroma_key") {
            say("no effect without legacy_chroma_key".into());
        }
        if p.key == "render_material_only" && !lines.iter().any(is_layer) {
            say("no effect without layers".into());
        }
    }
    out.extend(open.iter().map(|o| (o.0, "no .endif for this".into())));
    if mtl.shader && mtl.layers > 0 && !mixes(lines, Side::Hwtl) {
        out.push((FILE, "with the included files: layers and shader lines in one material".into()));
    }
    if [Side::Hwtl, Side::Other].into_iter().any(|r| lines.iter().filter(|l| l.live && l.side.meets(r) && is_layer(l)).count() > 6) {
        out.push((FILE, "more than 6 layers: the most a material can have".into()));
    }
    out
}

fn line_end(text: &str) -> &'static str {
    if text.contains("\r\n") { "\r\n" } else { "\n" }
}

/// Puts `new` (without line ends) before line `at`. A byte order mark stays the file's start.
fn put(lines: &mut Vec<String>, at: usize, new: &[String], end: &str) {
    if at == lines.len() {
        if let Some(last) = lines.last_mut().filter(|l| !l.ends_with('\n')) {
            last.push_str(end);
        }
    }
    let bom = at == 0 && lines.first().is_some_and(|l| l.starts_with('\u{feff}'));
    if bom {
        lines[0].remove(0);
    }
    lines.splice(at..at, new.iter().map(|l| format!("{l}{end}")));
    if bom {
        lines[0].insert(0, '\u{feff}');
    }
}

/// A word as it is written: quotes where it had them or needs them.
fn quoted(word: &str, had: bool) -> String {
    if word != "*" && (had || word.contains(char::is_whitespace)) { format!("\"{word}\"") } else { word.to_string() }
}

/// The arguments of line `i`. A word that stays the same (or the same number) keeps its bytes, as does all else.
pub fn set(text: &str, i: usize, args: &[String]) -> String {
    let mut lines = split(text);
    let parsed = scan(text);
    let Some(l) = parsed.get(i) else { return text.to_string() };
    let line = &mut lines[i];
    let mut end = l.args.last().map(|a| a.1).or_else(|| {
        let key = l.param.map_or(1, |p| p.key.split(' ').count());
        words(line).iter().skip_while(|&&t| &line[t.0..t.1] == "{").nth(key - 1).map(|a| a.1)
    }).unwrap_or(0);
    // from the right, so that the places before stay true
    if args.len() < l.args.len() {
        let from = if args.is_empty() { words(line).iter().take_while(|w| w.0 < l.args[0].0).last().map_or(l.args[0].0, |w| w.1) } else { l.args[args.len() - 1].1 };
        line.replace_range(from..end, "");
        end = from;
    }
    if args.len() > l.args.len() {
        let more: String = args[l.args.len()..].iter().map(|a| format!(" {}", quoted(a, false))).collect();
        line.insert_str(end, &more);
    }
    for (a, &(from, to)) in args.iter().zip(&l.args).rev() {
        let old = &line[from..to];
        let number = |s: &str| s.parse::<f32>().ok();
        if old.trim_matches('"') == a || number(old).is_some() && number(old) == number(a) {
            continue;
        }
        let new = quoted(a, old.starts_with('"'));
        line.replace_range(from..to, &new);
    }
    lines.concat()
}

/// The word a new line of `p` has for table argument `k`; `name` as in `Param::new`.
pub fn start_word(p: &Param, k: usize, name: &str) -> String {
    let line = format!("{} {}", p.key, p.new.replace("{n}", name));
    let l = &scan(&line)[0];
    let given = l.param.filter(|q| std::ptr::eq(*q, p)).and_then(|_| Some(word_at(&line, l.args[bind(&line, l)[k]?]).to_string()));
    given.unwrap_or_else(|| match p.args[k].kind {
        Type::Num { low, high, .. } => 0.0f32.clamp(low, high).to_string(),
        Type::Flag => "1".into(),
        Type::Word(list) | Type::Words(list) => list[0].into(),
        Type::Star => "*".into(),
        _ => name.into(),
    })
}

/// Sets table argument `k` of line `i`, or removes it (`None`). Arguments before it that the line lacks are filled in.
pub fn set_arg(text: &str, i: usize, k: usize, value: Option<&str>, name: &str) -> String {
    let (lines, raw) = (scan(text), split(text));
    let Some((l, p)) = lines.get(i).and_then(|l| Some((l, l.param?))).filter(|(_, p)| k < p.args.len()) else { return text.to_string() };
    let bound = bind(&raw[i], l);
    let mut args: Vec<String> = l.args.iter().map(|&a| word_at(&raw[i], a).to_string()).collect();
    match (bound[k], value) {
        (Some(at), Some(v)) => args[at] = v.into(),
        (Some(at), None) => drop(args.remove(at)),
        (None, Some(v)) => {
            let mut at = 0;
            for (j, b) in bound[..k].iter().enumerate() {
                match b {
                    Some(n) => at = n + 1,
                    None if p.args[j].kind != Type::Star => {
                        args.insert(at, start_word(p, j, name));
                        at += 1;
                    }
                    None => {}
                }
            }
            args.insert(at.min(args.len()), v.into());
        }
        (None, None) => {}
    }
    set(text, i, &args)
}

/// Whether the line's words are all one list of pictures: a word's number then counts the pictures, not the table's
/// arguments.
pub fn listed(p: &Param) -> bool {
    p.args.first().is_some_and(|a| a.kind == Type::Pictures)
}

/// As `set_arg`; of a list of pictures it sets or removes picture `k`.
pub fn set_word(text: &str, i: usize, k: usize, value: Option<&str>, name: &str) -> String {
    let lines = scan(text);
    let Some((l, p)) = lines.get(i).and_then(|l| Some((l, l.param?))) else { return text.to_string() };
    if !listed(p) {
        return set_arg(text, i, k, value, name);
    }
    let line = &split(text)[i];
    let mut words: Vec<String> = l.args.iter().map(|&a| word_at(line, a).to_string()).collect();
    match (words.get_mut(k), value) {
        (Some(w), Some(v)) => *w = v.into(),
        (Some(_), None) => drop(words.remove(k)),
        _ => {}
    }
    set(text, i, &words)
}

/// Without lines `from..=to`.
pub fn remove(text: &str, from: usize, to: usize) -> String {
    let mut lines = split(text);
    if from > to || to >= lines.len() {
        return text.to_string();
    }
    let bom = from == 0 && lines[0].starts_with('\u{feff}');
    lines.drain(from..=to);
    if bom {
        match lines.first_mut() {
            Some(first) => first.insert(0, '\u{feff}'),
            None => lines.push('\u{feff}'.into()),
        }
    }
    lines.concat()
}

/// The lines before which a new one of `side` goes, and what has to go around it.
fn place(lines: &[Line], text: &[String], side: Side) -> (usize, Vec<String>, Vec<String>) {
    let none = (Vec::new(), Vec::new());
    let command = |i: usize| words(&text[i]).first().map(|&t| word_at(&text[i], t).to_ascii_lowercase()).unwrap_or_default();
    if side == Side::All {
        let last = lines.iter().enumerate().filter(|(_, l)| l.what == What::Code && l.pass.is_none() && l.scope.is_empty()).map(|(_, l)| l.last + 1).max();
        let at = last.or_else(|| (0..lines.len()).find(|&i| matches!(command(i).as_str(), ".ifdef" | ".ifndef"))).unwrap_or(lines.len());
        return (at, none.0, none.1);
    }
    // the HWTL blocks that are not inside another one: (wants HWTL set, .else, end)
    let mut blocks = Vec::new();
    let (mut depth, mut here) = (0, None);
    for i in 0..lines.len() {
        match command(i).as_str() {
            c @ (".ifdef" | ".ifndef") => {
                if depth == 0 && words(&text[i]).get(1).is_some_and(|&t| word_at(&text[i], t).eq_ignore_ascii_case("HWTL")) {
                    here = Some((c == ".ifdef", None, lines.len()));
                }
                depth += 1;
            }
            ".else" if depth == 1 => {
                if let Some(h) = &mut here {
                    h.1 = Some(i);
                }
            }
            ".endif" if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    blocks.extend(here.take().map(|(set, other, _)| (set, other, i)));
                }
            }
            _ => {}
        }
    }
    blocks.extend(here); // one that is not closed
    let hwtl = side == Side::Hwtl;
    let branch = blocks.iter().find_map(|&(set, other, end): &(bool, Option<usize>, usize)| {
        if set == hwtl { Some(other.unwrap_or(end)) } else { other.map(|_| end) }
    });
    if let Some(at) = branch {
        return (at, none.0, none.1);
    }
    if let Some(&(_, _, end)) = blocks.iter().find(|b| b.0 && !hwtl) {
        return (end, vec![".else".into()], none.1);
    }
    let mut before = vec![".ifdef HWTL".into()];
    if !hwtl {
        before.push(".else".into());
    }
    (lines.len(), before, vec![".endif".into()])
}

/// Puts `new` at the end of the part `side`, or of the `render_pass` at `pass`. Returns the text and the first line.
pub fn insert(text: &str, side: Side, pass: Option<usize>, new: &[String]) -> (String, usize) {
    let (parsed, mut lines, end) = (scan(text), split(text), line_end(text));
    let (at, before, after) = match pass.and_then(|i| parsed.get(i)) {
        Some(header) => (header.last, Vec::new(), Vec::new()),
        None => place(&parsed, &lines, side),
    };
    let indent = if pass.is_some() { "    " } else { "" };
    let mut all = before.clone();
    all.extend(new.iter().map(|l| format!("{indent}{l}")));
    all.extend(after);
    put(&mut lines, at, &all, end);
    (lines.concat(), at + before.len())
}

/// The layer at `i` changes places with the one above (`up`) or below it in the same branch.
pub fn move_layer(text: &str, i: usize, up: bool) -> Option<String> {
    let parsed = scan(text);
    let me = parsed.get(i).filter(|l| is_layer(l))?;
    let fits = |j: &usize| parsed[*j].pass.is_none() && is_layer(&parsed[*j]) && parsed[*j].scope == me.scope;
    let other = if up { (0..i).rev().find(fits)? } else { (i + 1..parsed.len()).find(fits)? };
    let (a, b) = (i.min(other), i.max(other));
    let mut lines = split(text);
    let end = line_end(text);
    let unended = lines.last().is_some_and(|l| !l.ends_with('\n'));
    if unended {
        lines.last_mut()?.push_str(end);
    }
    let bom = lines.first()?.starts_with('\u{feff}');
    if bom {
        lines[0].remove(0);
    }
    let (a_end, b_end) = (parsed[a].last + 1, parsed[b].last + 1);
    let mut out: Vec<String> = [&lines[..a], &lines[b..b_end], &lines[a_end..b], &lines[a..a_end], &lines[b_end..]].concat();
    if unended {
        let last = out.last_mut()?;
        last.truncate(last.trim_end_matches(['\r', '\n']).len());
    }
    if bom {
        out[0].insert(0, '\u{feff}');
    }
    Some(out.concat())
}

/// `shader` lines into the HWTL part, layers into the part for the other renderers. Lines under other conditions stay.
pub fn split_renderers(text: &str) -> String {
    let (parsed, raw) = (scan(text), split(text));
    let (mut shader, mut layers, mut gone) = (Vec::new(), Vec::new(), Vec::new());
    for (i, l) in parsed.iter().enumerate() {
        let Some(p) = l.param.filter(|_| l.pass.is_none() && l.cond.is_empty()) else { continue };
        let into = match p.group {
            // a line that is never read stays so
            Shader if !matches!(l.side, Side::Hwtl | Side::Never) => &mut shader,
            Layer if !matches!(l.side, Side::Other | Side::Never) => &mut layers,
            _ => continue,
        };
        into.extend(raw[i..=l.last].iter().map(|s| s.trim_start_matches('\u{feff}').trim_end_matches(['\r', '\n']).to_string()));
        gone.push((i, l.last));
    }
    let mut out = text.to_string();
    for &(from, to) in gone.iter().rev() {
        out = remove(&out, from, to);
    }
    for (side, moved) in [(Side::Hwtl, shader), (Side::Other, layers)] {
        if !moved.is_empty() {
            out = insert(&out, side, None, &moved).0;
        }
    }
    out
}

/// `text` with the values of the `shader` lines of `from` (made from Blender's nodes). Its other lines stay, also
/// `shader` lines that `from` lacks.
pub fn follow(text: &str, from: &str) -> String {
    let raw = split(from);
    let mut out = text.to_string();
    for (l, line) in scan(from).iter().zip(&raw) {
        let Some(p) = l.param.filter(|p| p.group == Shader && l.live && l.side != Side::Other) else { continue };
        let mut words: Vec<String> = l.args.iter().map(|&a| word_at(line, a).to_string()).collect();
        let at = scan(&out).iter().rposition(|o| o.live && matches!(o.side, Side::All | Side::Hwtl) && o.param.is_some_and(|q| std::ptr::eq(p, q)));
        out = match at {
            Some(i) => {
                let old: Vec<String> = scan(&out)[i].args.iter().map(|&a| word_at(&split(&out)[i], a).to_string()).collect();
                // nodes have no incidence and no blur: those of the text stay
                if p.key == "shader environment" {
                    words.truncate(2);
                }
                words.extend(old.into_iter().skip(words.len()));
                set(&out, i, &words)
            }
            None => insert(&out, Side::Hwtl, None, &[line.trim().to_string()]).0,
        };
    }
    out
}

/// Whether a line of `text` names a file with this base name.
pub fn names(text: &str, stem: &str) -> bool {
    split(text).iter().any(|line| {
        words(line).iter().any(|&t| {
            let leaf = word_at(line, t).rsplit(['/', '\\']).next().unwrap_or_default();
            leaf.rsplit_once('.').map_or(leaf, |x| x.0).eq_ignore_ascii_case(stem) || leaf.eq_ignore_ascii_case(stem)
        })
    })
}

/// The lines that went and came, for the list of changes.
pub fn diff(old: &str, new: &str) -> Vec<String> {
    let lines = |t: &str| t.lines().map(|l| l.trim_start_matches('\u{feff}').trim().to_string()).collect::<Vec<_>>();
    let (old, new) = (lines(old), lines(new));
    let only = |a: &[String], b: &[String], sign: &str| {
        let mut left = std::collections::HashMap::<&str, usize>::new();
        b.iter().for_each(|l| *left.entry(l).or_default() += 1);
        a.iter().filter(|l| match left.get_mut(l.as_str()) {
            Some(n) if *n > 0 => {
                *n -= 1;
                false
            }
            _ => !l.is_empty(),
        }).map(|l| format!("{sign} {}", short(l))).collect::<Vec<_>>()
    };
    let mut out = only(&old, &new, "-");
    out.extend(only(&new, &old, "+"));
    if out.is_empty() && old != new {
        out.push("lines moved".into());
    }
    out
}

/// A few starting points; `{n}` as in `Param::new`.
pub struct Preset {
    pub name: &'static str,
    pub help: &'static str,
    pub lines: &'static [(Side, &'static str)],
}

pub const PRESETS: &[Preset] = &[
    Preset {
        name: "bumps and highlights",
        help: "HWTL only: a normal map with a soft highlight.",
        lines: &[(Side::Hwtl, "shader map normal {n}_n"), (Side::Hwtl, "shader normal 1"), (Side::Hwtl, "shader specular 0.5 0 0"), (Side::Hwtl, "shader gloss 0.5 0")],
    },
    Preset {
        name: "reflecting metal",
        help: "Both renderers: live reflections with HWTL, the mission's environment map without.",
        lines: &[(Side::Hwtl, "shader specular 0.5 0 0.8"), (Side::Hwtl, "shader gloss 0.6 0"), (Side::Hwtl, "shader environment 0.8 0 0 1"), (Side::Other, "env_map 0.3 1 *")],
    },
    Preset {
        name: "glow",
        help: "Both renderers: glow from the specular map's alpha with HWTL, a glow picture without.",
        lines: &[(Side::Hwtl, "shader map specular {n}_s"), (Side::Hwtl, "shader illumination 1 1"), (Side::Other, "illum_map 1 {n}_glow")],
    },
];

/// The preset's lines; one whose parameter the part already has is left out.
pub fn apply(text: &str, preset: &Preset, name: &str) -> String {
    let mut out = text.to_string();
    for &(side, line) in preset.lines {
        let line = line.replace("{n}", name);
        let found = scan(&line)[0].param;
        let has = scan(&out).iter().any(|l| l.live && l.side.meets(side) && l.param.zip(found).is_some_and(|(a, b)| std::ptr::eq(a, b)));
        if !has {
            out = insert(&out, side, None, &[line]).0;
        }
    }
    out
}

/// The lines a new `p` is made of.
pub fn new_lines(p: &Param, name: &str) -> Vec<String> {
    if p.key == "render_pass" {
        return ["render_pass", "{", &format!("    texture {name}_fx"), "    blend SRC_ALPHA ONE", "}"].map(String::from).to_vec();
    }
    vec![format!("{} {}", p.key, p.new.replace("{n}", name)).trim_end().to_string()]
}

/// A new `p` in the part `side`, or in the `render_pass` at `pass`. Returns the text and the new line.
pub fn add(text: &str, p: &Param, side: Side, pass: Option<usize>, name: &str) -> (String, usize) {
    let (mut out, at) = insert(text, side, pass, &new_lines(p, name));
    // a normal map alone does nothing
    let strength = |l: &Line| l.live && l.side.meets(side) && l.param.is_some_and(|q| q.key == "shader normal");
    if p.key == "shader map normal" && !scan(text).iter().any(strength) {
        out = insert(&out, side, None, &["shader normal 1".into()]).0;
    }
    (out, at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str) -> Mtl {
        Mtl::parse(text, &mut |_| None)
    }

    fn problems(text: &str) -> Vec<Problem> {
        check(text, &scan(text), &read(text), &mut |name, _| !name.contains("gone"))
    }

    #[test]
    fn every_parameter_is_written_read_back_and_passes_its_check() {
        for p in PARAMS {
            let new = new_lines(p, "obj/txt16/a");
            let text = if p.group == Pass {
                let base = "render_pass\n{\n}\n";
                insert(base, Side::All, Some(0), &new).0
            } else {
                insert("", Side::All, None, &new).0
            };
            let lines = scan(&text);
            let i = lines.iter().position(|l| l.param.is_some_and(|q| std::ptr::eq(q, p))).unwrap_or_else(|| panic!("{}: {text:?}", p.key));
            assert!(p.key == "render_pass" || p.args.len() >= lines[i].args.len() || p.args.iter().any(|a| matches!(a.kind, Type::Words(_) | Type::Pictures)), "{}", p.key);
            // what may rightly be said about a line that stands alone
            let alone = ["no strength", "no effect without", "layer and shader"];
            let wrong: Vec<_> = problems(&text).into_iter().filter(|x| !alone.iter().any(|a| x.1.starts_with(a))).collect();
            assert!(wrong.is_empty(), "{}: {text:?} {wrong:?}", p.key);
            assert!(!p.help.is_empty() && !p.default.is_empty() && param(p.key, p.group == Pass).is_some(), "{}", p.key);
            // the same words again change nothing
            let line = &split(&text)[i];
            let same: Vec<String> = lines[i].args.iter().map(|&a| word_at(line, a).to_string()).collect();
            assert_eq!(set(&text, i, &same), text, "{}", p.key);
        }
    }

    const MESSY: &str = "\u{feff}# dark_bin sha256 0123\r\n// c\r\n\r\ninclude common.inc\r\n  Ani_Rate  100 ; fast\r\nwhatever 1 2\r\n.ifdef HWTL\r\n\tshader gloss 1.0 1 ; c\r\n.ifdef $x\r\nshader normal 9\r\n.endif\r\n.else\r\nenv_map 0.3 1 \"tex\\env maps\\a\"\r\nrender_pass\r\n{\r\n  texture { \"a\" \"b\" }\r\n  shaded\r\n}\r\n.endif";

    #[test]
    fn text_keeps_every_byte_and_an_edit_changes_only_its_line() {
        assert_eq!(split(MESSY).concat(), MESSY);
        let lines = scan(MESSY);
        for (i, l) in lines.iter().enumerate() {
            if l.what == What::Code {
                let line = &split(MESSY)[i];
                let same: Vec<String> = l.args.iter().map(|&a| word_at(line, a).to_string()).collect();
                assert_eq!(set(MESSY, i, &same), MESSY, "line {i}");
            }
        }
        // and what it is read as
        let of = |key: &str| lines.iter().find(|l| l.param.is_some_and(|p| p.key == key)).unwrap();
        assert_eq!((of("include").side, of("ani_rate").side, of("shader gloss").side, of("env_map").side), (Side::All, Side::All, Side::Hwtl, Side::Other));
        assert_eq!((of("shader normal").cond.as_str(), of("shader normal").live, of("shaded").pass), ("$x", false, Some(13)));
        assert_eq!((of("render_pass").last, of("texture {").args.len(), lines[5].param.map(|p| p.key)), (17, 2, None));
        let edited = |i: usize, args: &[&str]| {
            let new = set(MESSY, i, &args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
            let changed: Vec<_> = split(&new).into_iter().zip(split(MESSY)).filter(|(a, b)| a != b).collect();
            assert!(changed.len() == 1 && split(&new).len() == split(MESSY).len(), "{changed:?}");
            changed[0].0.clone()
        };
        assert_eq!(edited(4, &["80"]), "  Ani_Rate  80 ; fast\r\n");
        assert_eq!(edited(7, &["0.5", "1"]), "\tshader gloss 0.5 1 ; c\r\n");
        assert_eq!(edited(7, &["1"]), "\tshader gloss 1.0 ; c\r\n");
        assert_eq!(edited(7, &[]), "\tshader gloss ; c\r\n");
        assert_eq!(edited(12, &["0.3", "1", "tex\\b"]), "env_map 0.3 1 \"tex\\b\"\r\n");
        assert_eq!(edited(12, &["0.3", "1", "*", "tex\\env maps\\a"]), "env_map 0.3 1 * \"tex\\env maps\\a\"\r\n");
        // added and removed lines leave the others
        let (added, at) = insert(MESSY, Side::Hwtl, None, &["shader normal 1".into()]);
        assert_eq!((at, added.as_str()), (11, MESSY.replace(".endif\r\n.else", ".endif\r\nshader normal 1\r\n.else").as_str()));
        assert_eq!(remove(&added, at, at), MESSY);
        let all = insert(MESSY, Side::All, None, &["no_mipmap".into()]).0;
        assert_eq!(all, MESSY.replace("whatever 1 2\r\n", "whatever 1 2\r\nno_mipmap\r\n"));
        // the byte order mark stays first
        assert_eq!(insert("\u{feff}.ifdef HWTL\n.endif\n", Side::All, None, &["no_mipmap".into()]).0, "\u{feff}no_mipmap\n.ifdef HWTL\n.endif\n");
        assert_eq!(remove("\u{feff}a\nb\n", 0, 0), "\u{feff}b\n");
    }

    #[test]
    fn one_argument_of_the_table_is_set_removed_or_filled_in() {
        let t = "env_map 0.3 1 a ; c\n";
        assert_eq!(set_arg(t, 0, 2, Some("*"), "n"), "env_map 0.3 1 * a ; c\n");
        assert_eq!(set_arg(&set_arg(t, 0, 2, Some("*"), "n"), 0, 2, None, "n"), t);
        assert_eq!(set_arg(t, 0, 3, Some("b"), "n"), "env_map 0.3 1 b ; c\n");
        assert_eq!(set_arg("shader gloss\n", 0, 1, Some("1"), "n"), "shader gloss 0.5 1\n");
        assert_eq!(set_arg("tile_factor 2\n", 0, 1, Some("4"), "n"), "tile_factor 2 4\n");
        assert_eq!(set_arg("shader map normal\n", 0, 0, Some("x/y"), "n"), "shader map normal x/y\n");
        assert_eq!(set_arg("force_opaque\n", 0, 0, Some("0"), "n"), "force_opaque 0\n");
        let block = "render_pass\n{\n  texture { a }\n  texture {}\n}\n";
        assert_eq!(set(block, 2, &["a".into(), "b".into()]), block.replace("{ a }", "{ a b }"));
        assert_eq!(set(block, 3, &["b".into()]), block.replace("texture {}", "texture { b}"));
        assert_eq!(set_arg("bogus 1\n", 0, 0, Some("2"), "n"), "bogus 1\n");
    }

    #[test]
    fn parts_are_made_where_they_are_missing() {
        let add = |text: &str, side| insert(text, side, None, &["x".into()]).0;
        assert_eq!(add("", Side::Hwtl), ".ifdef HWTL\nx\n.endif\n");
        assert_eq!(add("", Side::Other), ".ifdef HWTL\n.else\nx\n.endif\n");
        assert_eq!(add(".ifdef HWTL\na\n.endif\n", Side::Other), ".ifdef HWTL\na\n.else\nx\n.endif\n");
        assert_eq!(add(".ifndef HWTL\na\n.endif\n", Side::Other), ".ifndef HWTL\na\nx\n.endif\n");
        assert_eq!(add("a", Side::All), "a\nx\n");
        let layers = "env_map 1 1 a\nno_mipmap\nrender_pass\n{\n}\n";
        assert_eq!(move_layer(layers, 2, true).unwrap(), "render_pass\n{\n}\nno_mipmap\nenv_map 1 1 a\n");
        assert_eq!(move_layer(&move_layer(layers, 0, false).unwrap(), 4, true).unwrap(), layers);
        assert_eq!(move_layer(layers, 0, true), None);
    }

    #[test]
    fn a_mix_is_split_into_hwtl_and_other() {
        let text = "# keep\nenv_map 0.3 1 a\nshader environment 0.8 0 0 0\n.ifdef HWTL\nshader gloss 1 0\nillum_map 1 b\n.endif\n";
        assert!(mixed(&scan(text)) && problems(text).iter().any(|p| p.1.starts_with("layer and shader")));
        let new = split_renderers(text);
        assert_eq!(new, "# keep\n.ifdef HWTL\nshader gloss 1 0\nshader environment 0.8 0 0 0\n.else\nenv_map 0.3 1 a\nillum_map 1 b\n.endif\n");
        assert!(!mixed(&scan(&new)));
        let (hwtl, other) = (read(&new), Mtl::parse_for(&new, &mut |_| None, false));
        assert_eq!((hwtl.layers, hwtl.environment[0], other.layers, other.shader), (0, 0.8, 2, false));
    }

    #[test]
    fn problems_are_named_per_line() {
        let text = "ani_mode WRAP PINGPONG\nterrain_scale 100\nshader gloss x 0 9\nshader use_location_envtex 3\nshader map normal gone\nbogus\n.elif\nrender_pass\n{\nblend ONE TWO\nuv_mod spin 1\nuv_mod rotate 1\n";
        let found = problems(text);
        for (line, part) in [(0, "exclude"), (1, "power of two"), (2, "not a number"), (2, "too many"), (3, "outside 0 to 2"), (4, "no file"), (4, "no strength"),
            (5, "unknown line"), (6, "not described"), (7, "} is missing"), (9, "not one of"), (10, "excludes uv_mod rotate")] {
            assert!(found.iter().any(|p| p.0 == line && p.1.contains(part)), "{line} {part}: {found:?}");
        }
        assert!(problems("shader gloss 1 0\nshader gloss 0 0\n")[0].1.contains("line 1"));
        assert!(problems(".ifdef HWTL\nshader gloss 1 0\n.else\nshader gloss 0 0\n.endif\n").iter().all(|p| !p.1.contains("also set")));
    }

    #[test]
    fn presets_and_diff() {
        for p in PRESETS {
            let text = apply("", p, "obj/txt16/a");
            assert!(!mixed(&scan(&text)), "{}", p.name);
            assert_eq!(apply(&text, p, "obj/txt16/a"), text, "{}", p.name);
            let wrong: Vec<_> = problems(&text).into_iter().filter(|x| !x.1.is_empty()).collect();
            assert!(wrong.is_empty(), "{}: {wrong:?}", p.name);
        }
        assert_eq!(diff("a\nb\n", "b\nc\n"), ["- a", "+ c"]);
        assert_eq!(diff("a\nb\n", "b\na\n"), ["lines moved"]);
        assert!(names("x \"dir/Name.PNG\"", "name") && !names("# name\nnames", "name"));
    }

    #[test]
    fn a_picture_of_a_list_and_a_first_normal_map() {
        let block = "render_pass\n{\n  texture { a b }\n}\n";
        assert_eq!(set_word(block, 2, 1, Some("c"), "n"), block.replace("a b", "a c"));
        assert_eq!(set_word(block, 2, 0, None, "n"), block.replace("{ a b }", "{ b }"));
        assert_eq!(set_word(block, 2, 5, Some("c"), "n"), block);
        assert_eq!(set_word("shader gloss 1 0\n", 0, 1, Some("1"), "n"), "shader gloss 1 1\n");
        let map = param("shader map normal", false).unwrap();
        let (one, at) = add("", map, Side::Hwtl, None, "t/a");
        assert_eq!((one.as_str(), at), (".ifdef HWTL\nshader map normal t/a_n\nshader normal 1\n.endif\n", 1));
        assert_eq!(add(".ifdef HWTL\nshader normal 0.5\n.endif\n", map, Side::Hwtl, None, "t/a").0, ".ifdef HWTL\nshader normal 0.5\nshader map normal t/a_n\n.endif\n");
    }

    #[test]
    fn values_from_nodes_leave_the_other_lines() {
        let text = "# mine\n.ifdef HWTL\nshader gloss 0.5 0 ; soft\nshader environment 0.8 0 0.7 0.2\nshader height 0.05 0.5\n.else\nenv_map 1 1 *\n.endif\n";
        let nodes = ".ifdef HWTL\nshader gloss 0.25 1\nshader environment 0.5 1 0 1\nshader normal 1\n.endif\n";
        let new = follow(text, nodes);
        assert_eq!(new, "# mine\n.ifdef HWTL\nshader gloss 0.25 1 ; soft\nshader environment 0.5 1 0.7 0.2\nshader height 0.05 0.5\nshader normal 1\n.else\nenv_map 1 1 *\n.endif\n");
        assert_eq!(follow(&new, nodes), new);
        assert_eq!(follow(text, "force_opaque\n"), text);
    }

    #[test]
    fn hostile_text_does_not_panic() {
        let long = "x ".repeat(5000);
        for text in ["\"", "{", "}", "render_pass {", "render_pass\n{", "texture {", "shader", "shader map", "\u{feff}", ".else\n.endif", ".ifdef\n.ifdef HWTL\n.ifndef HWTL\nshader normal",
            "env_map *", "ani_mode", &".ifdef x\n".repeat(100), "\"é;é\" {é}", "uv_mod", "rgb func", long.as_str()] {
            let lines = scan(text);
            problems(text);
            for i in 0..lines.len() {
                for args in [vec![], vec!["1".to_string(); 12]] {
                    scan(&set(text, i, &args));
                }
                move_layer(text, i, true);
                move_layer(text, i, false);
                insert(text, Side::Other, Some(i), &["x".into()]);
            }
            split_renderers(text);
            follow(text, "shader gloss 1 0\nshader map normal a\n");
            follow("shader gloss 1\n", text);
            for preset in PRESETS {
                apply(text, preset, "a");
            }
        }
    }
}
