//! The material builder: the panel for one texture's .mtl. What it offers comes from the table in `matdoc`; every
//! change is a new text of the file, which the same Save writes as the steppers' changes.

use super::*;
use std::collections::HashMap;
use viewer2::matdoc::{self, Group, Line, Param, Type, What};

/// shortcut: the panel lays out every line in every frame; a longer file is for the user's own editor
const LINES: usize = 2000;
const PARTS_OF: [(Side, &str, &str); 3] = [
    (Side::All, "All", "Read by every renderer."),
    (Side::Hwtl, "HWTL", "Only the new renderer (inside .ifdef HWTL)."),
    (Side::Other, "Without HWTL", "Only the older renderers (.else of .ifdef HWTL)."),
];
/// The channels of the two packed maps: (0 rgb, 1..4 = r g b a), what it means.
const NORMAL_MAP: &[(usize, &str)] = &[(0, "RGB normal"), (4, "A height")];
const SPECULAR_MAP: &[(usize, &str)] = &[(1, "R strength"), (2, "G gloss"), (3, "B reflect"), (4, "A glow")];
const THUMB: f32 = 72.0;

/// The text as read last, so that it is not taken apart in every frame.
struct Seen {
    text: String,
    raw: Vec<String>,
    lines: Vec<Line>,
    problems: Vec<matdoc::Problem>,
    /// the pictures named, and their files: looking them up reads folders
    files: HashMap<String, Option<PathBuf>>,
}

pub struct Builder {
    model: PathBuf,
    pub slot: usize,
    material: String,
    /// None: the first part that has lines
    part: Option<Side>,
    scroll: f32,
    text_scroll: f32,
    follow: Option<usize>, // bring this line of the file into view
    jump: Option<usize>, // bring the settings of this line into view
    before: Vec<String>, // the texts before each change, for undo
    add: Option<Option<usize>>, // the add list: of the part, or of the render_pass at this line
    typing: Option<(usize, usize, String)>, // line, table argument, what is typed
    thumbs: HashMap<PathBuf, Vec<Texture2D>>,
    seen: Option<Seen>,
    /// the file arguments as drawn: line, table argument, place
    rows: Vec<(usize, usize, Rect)>,
    pane_top: f32,
}

/// What a click in the panel asks for.
enum Op {
    Text(String, Option<usize>),
    Pick(usize, usize),
}

/// `s` without what would break a line on screen, and no longer than a line needs.
fn shown(s: &str) -> String {
    s.trim_end().chars().take(200).map(|c| if c.is_control() { ' ' } else { c }).collect()
}

/// Whether the line's words are all one list of pictures: `k` then counts the pictures, not the table's arguments.
fn listed(p: &Param) -> bool {
    p.args.first().is_some_and(|a| a.kind == Type::Pictures)
}

/// What kind of thing word `k` of the line is.
fn kind_of(p: &Param, k: usize) -> Option<Type> {
    if listed(p) { Some(Type::Picture) } else { p.args.get(k).map(|a| a.kind) }
}

/// The text with that word of line `i` set; `None` removes it.
fn write(seen_text: &str, i: usize, k: usize, value: Option<&str>, name: &str) -> String {
    let lines = matdoc::scan(seen_text);
    let Some((l, p)) = lines.get(i).and_then(|l| Some((l, l.param?))) else { return seen_text.to_string() };
    if !listed(p) {
        return matdoc::set_arg(seen_text, i, k, value, name);
    }
    let line = &matdoc::split(seen_text)[i];
    let mut words: Vec<String> = l.args.iter().map(|&a| matdoc::word_at(line, a).to_string()).collect();
    match (words.get_mut(k), value) {
        (Some(w), Some(v)) => *w = v.into(),
        (Some(_), None) => drop(words.remove(k)),
        _ => {}
    }
    matdoc::set(seen_text, i, &words)
}

/// Where line `i` of `old` is in `new`: of equal lines (two render_pass blocks have many) the same one in order.
fn moved(old: &[String], new: &[String], i: usize) -> Option<usize> {
    let same = |r: &&String| old.get(i) == Some(*r);
    let kept = new.iter().filter(same).count() >= old.iter().filter(same).count();
    if new.len() == old.len() && (new.get(i) == old.get(i) || !kept) {
        return Some(i);
    }
    let nth = old.get(..i)?.iter().filter(same).count();
    new.iter().enumerate().filter(|x| same(&x.1)).nth(nth).filter(|_| kept).map(|x| x.0)
}

/// A material's own folder and name, as a new line writes them.
fn own_name(tab: &Tab, slot: usize) -> String {
    let name: String = stem(&tab.model.materials[slot].name).chars().map(|c| if c.is_whitespace() || c == ';' || c == '"' { '_' } else { c }).collect();
    format!("{}/{name}", tab.shading[slot].as_ref().map_or_else(|| "obj/txt16".into(), map_folder))
}

impl Builder {
    pub fn new(tab: &Tab, slot: usize) -> Builder {
        Builder {
            model: tab.path.clone(), slot, material: tab.model.materials[slot].name.clone(), part: None, scroll: 0.0, text_scroll: 0.0,
            follow: None, jump: None, before: Vec::new(), add: None, typing: None, thumbs: HashMap::new(), seen: None, rows: Vec::new(), pane_top: 0.0,
        }
    }

    pub fn is_for(&self, tab: &Tab) -> bool {
        tab.path == self.model && tab.model.materials.get(self.slot).is_some_and(|m| m.name == self.material)
    }

    pub fn typing(&self) -> bool {
        self.typing.is_some()
    }

    /// Before the model is drawn: the material is there, and shows what the chosen part's renderer reads.
    pub fn prepare(&mut self, tab: &mut Tab) -> Result<(), String> {
        let sh = tab.mtl_for(self.slot)?;
        let lines = sh.base.lines().count();
        if lines > LINES {
            return Err(format!("{}: {lines} lines, too long for the builder", file_name(&sh.file)));
        }
        if self.part.is_none() {
            let parsed = matdoc::scan(&sh.out());
            let has = |side| parsed.iter().any(|l| l.what == What::Code && l.side == side);
            self.part = Some([Side::Hwtl, Side::All, Side::Other].into_iter().find(|&s| has(s)).unwrap_or(Side::All));
        }
        tab.preview(self.slot, self.part == Some(Side::Other));
        Ok(())
    }

    /// The files were read again.
    pub fn forget(&mut self) {
        (self.seen, self.typing) = (None, None);
        self.thumbs.clear();
        self.before.clear();
    }

    pub fn undo(&mut self, tab: &mut Tab) {
        if let Some(text) = self.before.pop() {
            tab.rewrite(self.slot, text);
            (self.seen, self.typing) = (None, None);
        }
    }

    fn read(&mut self, tab: &Tab, text: String) {
        if self.seen.as_ref().is_some_and(|s| s.text == text) {
            return;
        }
        let sh = tab.shading[self.slot].as_ref().unwrap();
        let (raw, lines) = (matdoc::split(&text), matdoc::scan(&text));
        let home = sh.file.parent().unwrap_or(Path::new("."));
        let mut files = HashMap::new();
        let problems = matdoc::check(&text, &lines, &sh.mtl, &mut |name, kind| match kind {
            Type::Include => Path::new(name).file_name().is_some_and(|f| home.join(f).is_file()),
            _ => files.entry(name.to_string()).or_insert_with(|| tab.find_picture(sh, name, true)).is_some(),
        });
        self.seen = Some(Seen { text, raw, lines, problems, files });
    }

    /// Typed characters and the keys of the field.
    pub fn keyboard(&mut self, typed: &[char], tab: &mut Tab) -> Option<String> {
        let (_, _, what) = self.typing.as_mut()?;
        what.extend(typed.iter().filter(|c| !c.is_control()).take(200));
        if is_key_pressed(KeyCode::Backspace) {
            what.pop();
        }
        if is_key_pressed(KeyCode::Escape) {
            self.typing = None;
        } else if is_key_pressed(KeyCode::Enter) || is_key_pressed(KeyCode::KpEnter) {
            return self.commit(tab).err();
        }
        None
    }

    fn commit(&mut self, tab: &mut Tab) -> Result<(), String> {
        let Some((i, k, typed)) = self.typing.clone() else { return Ok(()) };
        let Some(seen) = &self.seen else { return Ok(()) };
        let Some(p) = seen.lines.get(i).and_then(|l| l.param) else {
            self.typing = None;
            return Ok(());
        };
        let a = &p.args[if listed(p) { 0 } else { k.min(p.args.len() - 1) }];
        let typed = typed.trim();
        // left as it was: nothing to check, also a value from the file that could not be typed
        let l = &seen.lines[i];
        let at = if listed(p) { Some(k) } else { matdoc::bind(&seen.raw[i], l).get(k).copied().flatten() };
        if typed == at.and_then(|n| l.args.get(n)).map_or("", |&a| matdoc::word_at(&seen.raw[i], a)) {
            self.typing = None;
            return Ok(());
        }
        let value = if typed.is_empty() {
            if !a.optional {
                return Err(format!("{}: a value is needed", a.name));
            }
            None
        } else {
            if let Type::Num { int, .. } = a.kind {
                if !typed.parse::<f32>().is_ok_and(|v| v.is_finite() && (!int || v.fract() == 0.0)) {
                    return Err(format!("{}: {typed} is not a {}number", a.name, if int { "whole " } else { "" }));
                }
            } else if typed.contains(|c: char| c.is_whitespace() || ";\"{}".contains(c)) {
                return Err(format!("{typed}: a .mtl cannot name a file with spaces, ; {{ }} or \""));
            }
            Some(typed)
        };
        let new = write(&seen.text, i, k, value, &own_name(tab, self.slot));
        self.typing = None;
        self.change(tab, new, Some(i));
        Ok(())
    }

    /// What was typed counts when the user clicks elsewhere, also if that click (`old` was the text before it) changed the file.
    fn leave_field(&mut self, tab: &mut Tab, old: &[String], (i, k, typed): (usize, usize, String)) -> Option<String> {
        let text = tab.shading[self.slot].as_ref()?.out();
        let at = moved(old, &matdoc::split(&text), i)?;
        self.read(tab, text);
        let next = self.typing.replace((at, k, typed));
        let error = self.commit(tab).err();
        self.typing = next;
        error
    }

    fn change(&mut self, tab: &mut Tab, new: String, follow: Option<usize>) {
        let old = tab.shading[self.slot].as_ref().map(Shading::out).unwrap_or_default();
        if old == new {
            return;
        }
        self.before.push(old);
        if self.before.len() > 200 {
            self.before.remove(0);
        }
        tab.rewrite(self.slot, new);
        (self.seen, self.follow) = (None, follow);
    }

    /// Another picture for the file argument `k` of line `i`.
    fn pick(&mut self, tab: &mut Tab, i: usize, k: usize, file: &Path) -> Result<(), String> {
        let text = tab.mtl_for(self.slot)?.out();
        let lines = matdoc::scan(&text);
        let kind = lines.get(i).and_then(|l| kind_of(l.param?, k)).ok_or("no such line")?;
        if kind == Type::Include {
            return Err("Type the name of an include file".into());
        }
        let cube = kind == Type::Cube;
        // it must be a picture before saving may copy it anywhere
        let error = |e: String| format!("{}: {e}", file_name(file));
        if cube && !is_cube(&load_env(file).map_err(error)?) {
            return Err(format!("{}: the game needs a cube map here", file_name(file)));
        } else if !cube {
            load_map(file).map_err(error)?;
        }
        let name = own_name(tab, self.slot);
        let written = tab.bring_picture(self.slot, cube, file, &write(&text, i, k, Some("-"), &name))?;
        self.change(tab, write(&text, i, k, Some(&written), &name), Some(i));
        Ok(())
    }

    /// A picture dropped on the panel. Returns what to say.
    pub fn dropped(&mut self, tab: &mut Tab, at: Option<Vec2>, file: &Path) -> Option<String> {
        if extension(file) == "mtl" {
            return Some("Close the builder to give a texture another .mtl".into());
        }
        match self.row_at(at) {
            Some((i, k, _)) => self.pick(tab, i, k, file).err(),
            None => Some("Drop the picture onto a picture row of the builder".into()),
        }
    }

    pub fn row_at(&self, at: Option<Vec2>) -> Option<(usize, usize, Rect)> {
        at.and_then(|p| self.rows.iter().find(|r| r.2.contains(p))).copied()
    }

    pub fn wheel(&mut self, y: f32, notches: f32) {
        let what = if y >= self.pane_top { &mut self.text_scroll } else { &mut self.scroll };
        *what -= 48.0 * notches; // clamped when the panel is drawn
    }

    /// The pictures of a file: whole, red, green, blue, alpha. Of a cube map one side.
    fn thumbs(&mut self, file: &Path) -> &[Texture2D] {
        self.thumbs.entry(file.to_path_buf()).or_insert_with(|| {
            let Ok(img) = read_image(file) else { return Vec::new() };
            let (w, h) = img.dimensions();
            if w == 0 || h == 0 || w > 16384 || (h > 16384 && h != 6 * w) {
                return Vec::new();
            }
            let img = if h == 6 * w { image::imageops::crop_imm(&img, 0, 4 * w, w, w).to_image() } else { img };
            let small = image::imageops::thumbnail(&img, THUMB as u32, THUMB as u32);
            (0..5).map(|c| {
                let mut one = small.clone();
                one.pixels_mut().for_each(|p| p.0 = if c == 0 { [p[0], p[1], p[2], 255] } else { [p[c - 1], p[c - 1], p[c - 1], 255] });
                texture_from(&one)
            }).collect()
        })
    }

    /// The panel. Returns what the footer's buttons ask for, and whether it is to close.
    pub fn panel(&mut self, ui: &mut Ui, tab: &mut Tab, view: &View, messages: &mut Vec<(String, Option<f64>)>) -> (Option<Act>, bool) {
        let (mut act, mut op, mut close, mut undo) = (None, None, false, false);
        let Some(text) = tab.shading.get(self.slot).and_then(Option::as_ref).map(Shading::out) else { return (None, true) };
        self.read(tab, text);
        let seen = self.seen.take().unwrap();
        let part = self.part.unwrap_or(Side::All);
        // a click elsewhere sets what was typed, see the end
        let was_typing = if ui.left { self.typing.take() } else { None };
        self.rows.clear();

        let (top, end) = (ui.top, ui.bottom);
        draw_rectangle(ui.x, top, ui.w, end - top, PANEL_BG);
        let footer_top = end - 54.0;
        let pane = ((footer_top - top) * 0.3).clamp(90.0, 240.0).floor();
        self.pane_top = footer_top - pane;
        let about = PARTS_OF.iter().find(|p| p.0 == part).unwrap().2;
        let mut under = vec![(about.to_string(), DIM)];
        if part == Side::Other {
            under.push(("The model shows what the older renderers read.".into(), ACCENT));
        }
        if !view.maps {
            under.push(("NewDark rendering (n) is off: the model does not show the material.".into(), WARN));
        }
        let under: Vec<_> = under.iter().flat_map(|(s, c)| wrap(s, ui.w - 16.0, 13.0).into_iter().map(|l| (l, *c))).collect();
        let head = 50.0 + 17.0 * under.len() as f32 + 3.0;

        // the settings, scrolled between the header and the file's text
        (ui.top, ui.bottom) = (top + head, self.pane_top);
        ui.y = ui.top - self.scroll;
        ui.typable = true;
        self.settings(ui, tab, &seen, part, &was_typing, &mut op);
        self.jump = None;
        ui.typable = false;
        let content = ui.y + self.scroll - ui.top + 8.0;
        self.scroll = self.scroll.clamp(0.0, (content - (ui.bottom - ui.top)).max(0.0));

        // the header over it
        (ui.top, ui.bottom) = (top, end);
        draw_rectangle(ui.x, top, ui.w, head, BAR_BG);
        let sh = tab.shading[self.slot].as_ref().unwrap();
        let title = format!("BUILDER  {}{}{}", file_name(&sh.file), if sh.dirty { " *" } else { "" }, if sh.exists { "" } else { " (new)" });
        if !self.before.is_empty() && ui.chip(ui.x + ui.w - 122.0, top + 3.0, "undo", CHIP, Some("Takes back the last change (ctrl+z).")).0 {
            undo = true;
        }
        label(&fit(&title, ui.w - 136.0, 15.0), ui.x + 8.0, top + 17.0, 15.0, if sh.dirty { WARN } else { INK });
        if ui.chip(ui.x + ui.w - 70.0, top + 3.0, "close", CHIP, Some("Back to the panel (esc). Changes stay until saved or discarded.")).0 {
            close = true;
        }
        let mut x = ui.x + 8.0;
        for (side, name, hint) in PARTS_OF {
            let n = seen.lines.iter().filter(|l| l.what == What::Code && l.pass.is_none() && (l.side == side || side == Side::All && l.side == Side::Never)).count();
            let (hit, w) = ui.chip(x, top + 26.0, &format!("{name} ({n})"), if side == part { CHIP_ON } else { CHIP }, Some(hint));
            if side == part {
                draw_rectangle(x, top + 44.0, w, 2.0, ACCENT);
            }
            if hit {
                (self.part, self.add, self.scroll) = (Some(side), None, 0.0);
            }
            x += w + 4.0;
        }
        for (n, (line, colour)) in under.iter().enumerate() {
            label(line, ui.x + 8.0, top + 61.0 + 17.0 * n as f32, 13.0, *colour);
        }

        self.file_pane(ui, &seen, part, footer_top);

        ui.bottom = footer_top;
        footer(ui, tab, end, &mut act);
        ui.bottom = end;
        draw_line(ui.x, top, ui.x, end, 2.0, CHIP_ON);

        let left = was_typing.filter(|w| self.typing.as_ref().is_none_or(|t| (t.0, t.1) != (w.0, w.1)));
        let old = left.is_some().then(|| seen.raw.clone());
        self.seen = Some(seen);
        match op {
            Some(Op::Text(new, follow)) => self.change(tab, new, follow),
            Some(Op::Pick(i, k)) => {
                let dir = tab.path.parent().unwrap_or(Path::new(".")).to_path_buf();
                let cube = self.seen.as_ref().and_then(|s| kind_of(s.lines.get(i)?.param?, k)) == Some(Type::Cube);
                let near = env_folder(&dir).filter(|_| cube).unwrap_or(dir);
                if let Some(file) = rfd::FileDialog::new().set_directory(near).add_filter("Pictures", &EXTENSIONS).pick_file() {
                    if let Err(e) = self.pick(tab, i, k, &file) {
                        messages.push((e, None));
                    }
                }
            }
            None => {}
        }
        if undo {
            self.undo(tab); // what is in the field goes with it
        } else if let Some((left, old)) = left.zip(old) {
            messages.extend(self.leave_field(tab, &old, left).map(|e| (e, Some(get_time() + 5.0))));
        }
        (act, close)
    }

    /// The entries of the part, the add list and the starting points.
    fn settings(&mut self, ui: &mut Ui, tab: &Tab, seen: &Seen, part: Side, was_typing: &Option<(usize, usize, String)>, op: &mut Option<Op>) {
        let (x, w) = (ui.x, ui.w);
        if matdoc::mixed(&seen.lines) {
            ui.y += 4.0;
            ui.row("Layers and shader lines meet in one renderer. NewDark does not support that.", 8.0, 13.0, WARN);
            if self.button(ui, 8.0, "Split by renderer", WARM_FILL, "Moves shader lines into .ifdef HWTL and layers into its .else. Other lines stay.") {
                *op = Some(Op::Text(matdoc::split_renderers(&seen.text), None));
                self.part = None; // the lines have left the part that is shown
            }
        }
        let sh = tab.shading[self.slot].as_ref().unwrap();
        for note in sh.notes.iter().filter(|n| n.contains(" map: ")) {
            ui.row(&shown(note), 8.0, 13.0, WARN);
        }
        for p in seen.problems.iter().filter(|p| p.0 == usize::MAX) {
            ui.row(&p.1, 8.0, 13.0, WARN);
        }
        let entries: Vec<usize> = (0..seen.lines.len()).filter(|&i| {
            let l = &seen.lines[i];
            l.what == What::Code && l.pass.is_none() && (l.side == part || part == Side::All && l.side == Side::Never)
        }).collect();
        if entries.is_empty() {
            ui.y += 4.0;
            ui.row("Nothing in this part yet. Add a line, or start from one of the sets below.", 8.0, 13.0, DIM);
        }
        for i in entries {
            self.entry(ui, tab, seen, i, was_typing, op);
            let l = &seen.lines[i];
            if l.param.is_some_and(|p| p.key == "render_pass") {
                (ui.x, ui.w) = (x + 14.0, w - 14.0);
                for j in (i + 1..=l.last).filter(|&j| seen.lines[j].what == What::Code) {
                    self.entry(ui, tab, seen, j, was_typing, op);
                }
                if l.last > i {
                    let open = self.add == Some(Some(i));
                    if self.button(ui, 8.0, if open { "- close the list" } else { "+ add to this layer" }, CHIP, "The parameters a render_pass can have.") {
                        self.add = (!open).then_some(Some(i));
                    }
                    if open {
                        self.add_list(ui, tab, seen, part, Some(i), op);
                    }
                }
                (ui.x, ui.w) = (x, w);
            }
        }
        ui.y += 6.0;
        let open = self.add == Some(None);
        if self.button(ui, 8.0, if open { "- close the list" } else { "+ add a line" }, GREEN_FILL, "Every parameter that fits this part.") {
            self.add = (!open).then_some(None);
        }
        if open {
            self.add_list(ui, tab, seen, part, None, op);
        }
        ui.y += 6.0;
        ui.row("Start from:", 8.0, 13.0, DIM);
        for preset in matdoc::PRESETS {
            if self.button(ui, 8.0, preset.name, CHIP, preset.help) {
                *op = Some(Op::Text(matdoc::apply(&seen.text, preset, &own_name(tab, self.slot)), None));
                if part == Side::All {
                    self.part = Some(Side::Hwtl);
                }
            }
        }
    }

    /// A chip as a row of the scrolled part.
    fn button(&mut self, ui: &mut Ui, indent: f32, text: &str, fill: Color, hint: &'static str) -> bool {
        let hit = ui.hot(ui.x, ui.w, 20.0);
        let clicked = ui.shown(20.0) && ui.chip(ui.x + indent, ui.y, text, fill, Some(hint)).0 && hit;
        ui.y += 24.0;
        clicked
    }

    /// One line of the file: its name, what it does, its arguments and what is wrong.
    fn entry(&mut self, ui: &mut Ui, tab: &Tab, seen: &Seen, i: usize, was_typing: &Option<(usize, usize, String)>, op: &mut Option<Op>) {
        let (l, line) = (&seen.lines[i], seen.raw[i].as_str());
        if self.jump == Some(i) {
            self.scroll += ui.y - ui.top; // clamped when all is drawn
        }
        ui.y += 3.0;
        draw_line(ui.x + 8.0, ui.y, ui.x + ui.w - 6.0, ui.y, 1.0, CHIP);
        ui.y += 4.0;
        // remove, and for layers up and down
        let layer = matdoc::is_layer(l) && l.pass.is_none();
        let mut right = ui.x + ui.w - 6.0;
        let mut chips = vec![("x", "Removes this line from the file.", 0)];
        if layer {
            chips.extend([("v", "Moves this layer below the next one.", 1), ("^", "Moves this layer above the one before.", 2)]);
        }
        for (face, hint, what) in chips {
            right -= width(face, 15.0) + 14.0;
            let hit = ui.hot(right, width(face, 15.0) + 14.0, 20.0);
            if ui.shown(20.0) && ui.chip(right, ui.y, face, CHIP, Some(hint)).0 && hit {
                *op = match what {
                    0 => Some(Op::Text(matdoc::remove(&seen.text, i, l.last), None)),
                    _ => matdoc::move_layer(&seen.text, i, what == 2).map(|t| Op::Text(t, None)),
                };
            }
            right -= 4.0;
        }
        let title = l.param.map_or_else(|| "unknown line".to_string(), |p| p.key.trim_end_matches(" {").to_string());
        if ui.shown(20.0) {
            label(&fit(&title, right - ui.x - 10.0, 15.0), ui.x + 8.0, ui.y + 15.0, 15.0, ACCENT);
        }
        ui.y += 22.0;
        if let Some(p) = l.param {
            let default = if p.key == "render_pass" || p.default == "not described" { String::new() } else { format!(" Without it: {}.", p.default) };
            ui.row(&format!("{}{default}", p.help.replace("{n}", "name")), 8.0, 13.0, DIM);
            if !p.note.is_empty() {
                ui.row(p.note, 8.0, 13.0, DIM);
            }
            if !p.drawn && p.group != Group::Pass {
                ui.row("Viewer2 does not draw this.", 8.0, 13.0, rgb(200, 180, 120));
            }
            if p.key == "env_map" && seen.lines.iter().any(|o| o.live && o.side.meets(l.side) && o.param.is_some_and(|q| q.group == Group::Shader)) {
                ui.row("Viewer2 draws env_map only where there are no shader lines.", 8.0, 13.0, rgb(200, 180, 120));
            }
            self.arguments(ui, tab, seen, i, p, was_typing, op);
        } else {
            ui.row(&shown(line.trim()), 8.0, 13.0, INK);
        }
        if !l.cond.is_empty() {
            ui.row(&shown(&format!("Only with .ifdef: {}", l.cond)), 8.0, 13.0, WARN);
        }
        if l.side == Side::Never {
            ui.row("Never read: inside both branches of HWTL.", 8.0, 13.0, WARN);
        }
        for p in seen.problems.iter().filter(|p| p.0 == i) {
            ui.row(&format!("! {}", p.1), 8.0, 13.0, WARN);
        }
    }

    fn arguments(&mut self, ui: &mut Ui, tab: &Tab, seen: &Seen, i: usize, p: &'static Param, was_typing: &Option<(usize, usize, String)>, op: &mut Option<Op>) {
        let (l, line) = (&seen.lines[i], seen.raw[i].as_str());
        let bound = matdoc::bind(line, l);
        let words: Vec<String> = l.args.iter().map(|&a| matdoc::word_at(line, a).to_string()).collect();
        let name = own_name(tab, self.slot);
        let set = |k: usize, v: Option<&str>| Some(Op::Text(matdoc::set_arg(&seen.text, i, k, v, &name), Some(i)));
        for (k, a) in p.args.iter().enumerate() {
            let word = bound[k].map(|n| words[n].as_str());
            // the field in place of the control; kept while the click is in it
            let typed = self.typing.as_ref().or(was_typing.as_ref()).filter(|t| t.0 == i && t.1 == k && !listed(p)).map(|t| t.2.clone());
            if let Some(typed) = typed {
                self.field(ui, a.name, &typed, was_typing);
                continue;
            }
            match a.kind {
                Type::Num { int, low, high, step, .. } => {
                    let value = word.map_or("not given".to_string(), |w| fit(&shown(w), 80.0, 15.0));
                    let hint = "Click < or >: one step, with Shift a fifth. Click the value to type one.";
                    match ui.stepper(a.name, "", &value, "-0.00", hint) {
                        0 => {}
                        2 => self.typing = Some((i, k, word.unwrap_or_default().to_string())),
                        way => {
                            let old: f32 = word.and_then(|w| w.parse().ok()).filter(|v: &f32| v.is_finite()).unwrap_or_else(|| matdoc::start_word(p, k, &name).parse().unwrap_or(0.0));
                            let step = if ui.shift { step / 5.0 } else { step };
                            let mut new = old + if word.is_some() { way as f32 * step } else { 0.0 };
                            if int {
                                new = if way > 0 { new.ceil() } else { new.floor() };
                            }
                            // a value the file has outside the range stays reachable
                            new = ((new * 1000.0).round() / 1000.0).clamp(low.min(old), high.max(old));
                            *op = set(k, Some(&new.to_string()));
                        }
                    }
                }
                Type::Flag => {
                    let on = word != Some("0");
                    if ui.toggle(a.name, "", on, "The line alone means on; off writes 0.") {
                        *op = set(k, Some(if on { "0" } else { "1" }));
                    }
                }
                Type::Star => {
                    if ui.toggle("map of the mission first (*)", "", word.is_some(), "Writes *: a map the mission defines goes before the picture named.") {
                        *op = set(k, word.is_none().then_some("*"));
                    }
                }
                Type::Word(list) => {
                    let widest = list.iter().copied().max_by_key(|w| w.len()).unwrap_or_default();
                    let at = word.and_then(|w| list.iter().position(|x| x.eq_ignore_ascii_case(w)));
                    let way = ui.stepper(a.name, "", &fit(&shown(word.unwrap_or("not given")), width(widest, 15.0).max(80.0), 15.0), widest, "Click < or >: the next word.");
                    if way != 0 {
                        let next = at.map_or(0, |at| (at as i32 + if way == -1 { -1 } else { 1 }).rem_euclid(list.len() as i32) as usize);
                        *op = set(k, Some(list[next]));
                    }
                }
                Type::Words(list) => {
                    for x in list {
                        let on = words.iter().any(|w| w.eq_ignore_ascii_case(x));
                        if ui.toggle(x, "", on, "One or several of these words.") {
                            let mut new = words.clone();
                            new.retain(|w| !w.eq_ignore_ascii_case(x));
                            if !on {
                                new.push(x.to_string());
                            }
                            *op = Some(Op::Text(matdoc::set(&seen.text, i, &new), Some(i)));
                        }
                    }
                }
                Type::Picture | Type::Cube | Type::Include => self.file_row(ui, tab, seen, i, k, p, a.kind, word, op),
                Type::Pictures => {
                    for (n, w) in words.iter().enumerate() {
                        ui.row(&format!("frame {}", n + 1), 8.0, 13.0, DIM);
                        match self.typing.as_ref().or(was_typing.as_ref()).filter(|t| t.0 == i && t.1 == n) {
                            Some(t) => self.field(ui, "picture", &t.2.clone(), was_typing),
                            None => self.file_row(ui, tab, seen, i, n, p, Type::Picture, Some(w), op),
                        }
                    }
                    let mut new = words.clone();
                    if self.button(ui, 8.0, "+ frame", CHIP, "One more picture at the end.") {
                        new.push(format!("{name}_fx{}", words.len() + 1));
                        *op = Some(Op::Text(matdoc::set(&seen.text, i, &new), Some(i)));
                    }
                    if words.len() > 1 && self.button(ui, 8.0, "- last frame", CHIP, "Removes the last picture.") {
                        new.pop();
                        *op = Some(Op::Text(matdoc::set(&seen.text, i, &new), Some(i)));
                    }
                }
            }
        }
    }

    /// What is being typed, in place of the control.
    fn field(&mut self, ui: &mut Ui, name: &str, typed: &str, was_typing: &Option<(usize, usize, String)>) {
        let (x, w) = (ui.x + 8.0, ui.w - 14.0);
        if ui.left && ui.hot(x, w, 22.0) {
            self.typing = was_typing.clone();
        }
        if ui.shown(22.0) {
            draw_rectangle(x, ui.y, w, 22.0, BLACK);
            draw_rectangle_lines(x, ui.y, w, 22.0, 2.0, ACCENT);
            label(&fit(&shown(&format!("{name}: {typed}_")), w - 8.0, 15.0), x + 4.0, ui.y + 16.0, 15.0, INK);
        }
        ui.y += 24.0;
        ui.row("Enter: set. Esc: cancel.", 8.0, 13.0, DIM);
    }

    /// A file argument: its small picture, the name (click: type) and a button for the dialog. Packed maps show their
    /// channels side by side.
    #[allow(clippy::too_many_arguments)]
    fn file_row(&mut self, ui: &mut Ui, tab: &Tab, seen: &Seen, i: usize, k: usize, p: &Param, kind: Type, word: Option<&str>, op: &mut Option<Op>) {
        let top = ui.y;
        let sh = tab.shading[self.slot].as_ref().unwrap();
        let special = word.is_some_and(|w| w.starts_with('$'));
        let found = word.filter(|_| kind != Type::Include && !special).and_then(|w| seen.files.get(w)?.clone());
        let picture = found.as_ref().map(|f| self.thumbs(f).to_vec()).filter(|t| !t.is_empty());
        let size = |t: &Texture2D, x: f32, y: f32, s: f32| draw_texture_ex(t, x, y, WHITE, DrawTextureParams { dest_size: Some(vec2(s, s)), ..Default::default() });
        let base = tab.slots[self.slot].texture.as_ref().filter(|_| word.is_some_and(|w| w.eq_ignore_ascii_case("$TEXTURE")));
        let pickable = kind != Type::Include;
        let button = if pickable { width("pick", 15.0) + 14.0 } else { 0.0 };
        let left = 52.0;
        if ui.shown(44.0) {
            if let Some(t) = picture.as_ref().map(|p| &p[0]).or(base) {
                size(t, ui.x + 8.0, top, 40.0);
            } else {
                draw_rectangle_lines(ui.x + 8.0, top, 40.0, 40.0, 2.0, CHIP_ON);
                label(if pickable { "?" } else { "inc" }, ui.x + 16.0, top + 25.0, 15.0, DIM);
            }
        }
        // the name: a field on click
        let room = ui.w - left - button - 16.0;
        let over = ui.hot(ui.x + left, room, 22.0);
        if ui.shown(22.0) {
            draw_rectangle(ui.x + left, top, room, 22.0, if over { CHIP_ON } else { CHIP });
            label(&fit(&shown(word.unwrap_or("none")), room - 8.0, 15.0), ui.x + left + 4.0, top + 16.0, 15.0, INK);
        }
        if over {
            ui.hint = Some(format!("{}  Click to type a name. A picture can be dropped here.", word.map_or_else(String::new, shown)));
            if ui.left {
                self.typing = Some((i, k, word.unwrap_or_default().to_string()));
            }
        }
        if pickable {
            let at = ui.x + ui.w - button - 6.0;
            let hit = ui.hot(at, button, 20.0);
            if ui.shown(20.0) && ui.chip(at, top + 1.0, "pick", CHIP, Some("Choose a picture. Saving puts a copy beside the .mtl if it is not there.")).0 && hit {
                *op = Some(Op::Pick(i, k));
            }
        }
        if ui.shown(40.0) {
            let (state, colour) = match &found {
                _ if special => ("given by the game".to_string(), DIM),
                Some(f) => (file_name(f), DIM),
                None if kind == Type::Include || word.is_none() => (String::new(), DIM),
                None => ("no file found".into(), WARN),
            };
            label(&fit(&state, ui.w - left - 8.0, 13.0), ui.x + left, top + 37.0, 13.0, colour);
        }
        ui.y = top + 46.0;
        let channels = match p.key {
            "shader map normal" => NORMAL_MAP,
            "shader map specular" => SPECULAR_MAP,
            _ => &[],
        };
        if !channels.is_empty() {
            let side = ((ui.w - 16.0 - 4.0 * (channels.len() - 1) as f32) / 4.0).min(THUMB).floor();
            if ui.shown(side + 18.0) {
                for (n, (c, meaning)) in channels.iter().enumerate() {
                    let x = ui.x + 8.0 + n as f32 * (side + 4.0);
                    let no_height = *meaning == "A height" && picture.is_some() && !sh.relief;
                    match &picture {
                        Some(t) if !no_height => size(&t[*c], x, ui.y, side),
                        _ => draw_rectangle_lines(x, ui.y, side, side, 2.0, CHIP),
                    }
                    let meaning = if no_height { "A: none" } else { meaning };
                    label(&fit(meaning, side + 4.0, 13.0), x, ui.y + side + 13.0, 13.0, INK);
                }
            }
            ui.y += side + 20.0;
        }
        let area = Rect::new(ui.x, top.max(ui.top), ui.w, (ui.y.min(ui.bottom) - top.max(ui.top)).max(0.0));
        if pickable && area.h > 0.0 {
            self.rows.push((i, k, area));
        }
    }

    /// The parameters that fit, each with what it does.
    fn add_list(&mut self, ui: &mut Ui, tab: &Tab, seen: &Seen, part: Side, pass: Option<usize>, op: &mut Option<Op>) {
        let groups: &[(Group, &str)] = match (pass, part) {
            (Some(_), _) => &[(Group::Pass, "In this layer")],
            (None, Side::Hwtl) => &[(Group::Shader, "HWTL (shader lines)"), (Group::General, "General")],
            (None, Side::Other) => &[(Group::Layer, "Older material layers"), (Group::General, "General")],
            _ => &[(Group::General, "General"), (Group::Layer, "Older material layers"), (Group::Shader, "HWTL (shader lines)")],
        };
        let name = own_name(tab, self.slot);
        let there = |p: &Param| seen.lines.iter().any(|o| {
            o.param.is_some_and(|q| std::ptr::eq(q, p)) && match pass {
                Some(i) => o.pass == Some(i),
                None => o.live && o.side.meets(part),
            }
        });
        let mut left_out = Vec::new();
        for &(group, heading) in groups {
            ui.row(heading, 8.0, 15.0, INK);
            for p in matdoc::PARAMS.iter().filter(|p| p.group == group) {
                if !p.off.is_empty() {
                    left_out.push(format!("{}: {}", p.key, p.off));
                    continue;
                }
                if !p.many && there(p) {
                    continue;
                }
                let help = wrap(p.help, ui.w - 24.0, 13.0).len() as f32 * 18.0;
                let height = 20.0 + help;
                let top = ui.y;
                let over = ui.hover(height, "Click to add this line.");
                if over {
                    ui.hint = Some(format!("{} {}  {}", p.key, p.new.replace("{n}", &name), p.note));
                    if ui.left {
                        let new = matdoc::new_lines(p, &name);
                        let (mut text, at) = matdoc::insert(&seen.text, part, pass, &new);
                        // a normal map alone does nothing
                        if p.key == "shader map normal" && !seen.lines.iter().any(|o| o.live && o.side.meets(part) && o.param.is_some_and(|q| q.key == "shader normal")) {
                            text = matdoc::insert(&text, part, None, &["shader normal 1".into()]).0;
                        }
                        *op = Some(Op::Text(text, Some(at)));
                        self.add = None;
                    }
                }
                let title = p.key.trim_end_matches(" {");
                let more = match p.key {
                    "texture {" => " { list }",
                    "texture *" => " (numbered)",
                    "texture *_" => " (numbered with _)",
                    _ => "",
                };
                ui.row(&format!("+ {}{more}", title.trim_end_matches(" *").trim_end_matches(" *_")), 12.0, 15.0, ACCENT);
                ui.row(p.help, 16.0, 13.0, DIM);
                ui.y = top + height + 3.0;
            }
        }
        for line in left_out {
            ui.row(&format!("not offered, {line}"), 8.0, 13.0, DIM);
        }
    }

    /// The text that Save writes, numbered, with what is wrong under its line.
    fn file_pane(&mut self, ui: &mut Ui, seen: &Seen, part: Side, bottom: f32) {
        let (x, w, top) = (ui.x, ui.w, self.pane_top);
        let row = 17.0;
        // (line, text, colour); problems have no number
        let mut rows: Vec<(Option<usize>, String, Color)> = Vec::new();
        for (i, raw) in seen.raw.iter().enumerate() {
            let l = &seen.lines[i];
            let bad = seen.problems.iter().any(|p| p.0 == i);
            let colour = match l.what {
                _ if bad => WARN,
                What::Blank | What::Directive => DIM,
                _ if l.side == part => INK,
                _ => DIM,
            };
            rows.push((Some(i), shown(raw.trim_start_matches('\u{feff}')), colour));
            for p in seen.problems.iter().filter(|p| p.0 == i) {
                rows.extend(wrap(&format!("! {}", p.1), w - 48.0, 13.0).into_iter().map(|s| (None, s, WARN)));
            }
        }
        draw_rectangle(x, top, w, bottom - top, rgb(20, 20, 24));
        let (inner, height) = (top + 20.0, bottom - top - 20.0);
        if let Some(at) = self.follow.take().and_then(|f| rows.iter().position(|r| r.0 == Some(f))) {
            let at = at as f32 * row;
            self.text_scroll = self.text_scroll.clamp(at - height + 3.0 * row, at - row);
        }
        self.text_scroll = self.text_scroll.clamp(0.0, (rows.len() as f32 * row - height + 4.0).max(0.0));
        let mut jump = None;
        for (n, (line, text, colour)) in rows.iter().enumerate() {
            let y = inner + n as f32 * row - self.text_scroll;
            if y + row <= inner || y >= bottom {
                continue;
            }
            if let Some(i) = line {
                label(&format!("{:>3}", i + 1), x + 4.0, y + 13.0, 13.0, DIM);
                if ui.over(x, y.max(inner), w, row.min(bottom - y)) {
                    let l = &seen.lines[*i];
                    let code = l.what == What::Code;
                    ui.hint = Some(format!("{}: {text}{}", i + 1, if code { "  Click: its settings." } else { "" }));
                    if ui.left && code {
                        self.part = Some(if l.side == Side::Never { Side::All } else { l.side });
                        jump = Some(*i);
                    }
                }
            }
            label(&fit(text, w - 42.0, 13.0), x + 36.0, y + 13.0, 13.0, *colour);
        }
        self.jump = self.jump.or(jump);
        let bad = seen.problems.len();
        draw_rectangle(x, top, w, 20.0, BAR_BG);
        let title = format!("FILE as Save writes it: {}", if bad == 0 { "no problems found".into() } else { format!("{bad} problem{}", if bad == 1 { "" } else { "s" }) });
        label(&fit(&title, w - 14.0, 13.0), x + 8.0, top + 14.0, 13.0, if bad == 0 { ACCENT } else { WARN });
        // cut off what reaches below
        draw_rectangle(x, bottom, w, 4.0, BAR_BG);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_typed_value_follows_its_own_line() {
        let l = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        let old = l("{ alpha } { alpha }");
        assert_eq!(super::moved(&old, &l("{ x alpha } { alpha }"), 4), Some(5)); // a line added above
        assert_eq!(super::moved(&old, &l("{ alpha } { beta }"), 4), Some(4)); // changed in place
        assert_eq!(super::moved(&old, &l("{ alpha } { }"), 4), None); // removed
    }
}
