//! NewDark material files (`name.mtl` beside the texture `name.*`): the lines an object texture can have.
//! Rules: NewDark's material-format.txt and hwtl_variant.txt, summary in docs/research/newdark-hwtl.md.
//! A file is untrusted input: nothing here may panic, and it names no file outside the texture folders.

use crate::matdoc::{self, Side};

/// What a `.mtl` says. Numbers that a line leaves out are 0, as the document says.
#[derive(Debug, Clone, PartialEq)]
pub struct Mtl {
    /// `shader map normal`: RGB normal, A height
    pub normal_map: Option<String>,
    /// `shader map specular`: R strength, G gloss, B reflection, A glow
    pub specular_map: Option<String>,
    /// `shader map environment`: a cube map
    pub environment_map: Option<String>,
    /// the older `env_map` layer: alpha, scale, picture
    pub env_map: Option<(f32, f32, Option<String>)>,
    /// a map of the mission goes before the picture named (`use_location_envtex`, `env_map A S *`)
    pub mission_env: bool,
    /// strength of the normal map; 0 = the map does nothing
    pub normal: f32,
    /// scale (1 = one game unit), centre
    pub height: [f32; 2],
    /// intensity, factor, metal
    pub specular: [f32; 3],
    /// intensity, factor
    pub gloss: [f32; 2],
    /// intensity, factor, incidence, blur
    pub environment: [f32; 4],
    /// intensity, factor
    pub illumination: [f32; 2],
    /// intensity, factor; 1 1 without a line
    pub diffuse: [f32; 2],
    pub tile_factor: [f32; 2],
    pub force_opaque: bool,
    /// a picture with half-transparent pixels counts as cut out
    pub force_alpha_key: bool,
    /// no smaller copies for distance
    pub no_mipmap: bool,
    /// a cut out picture blends
    pub force_full_alpha: bool,
    /// `shader` lines seen: the texture takes the HWTL path
    pub shader: bool,
    /// `render_pass`, `env_map` and `illum_map`: the older material layers
    pub layers: usize,
    /// lines that were read but are not drawn, and problems
    pub notes: Vec<String>,
}

impl Default for Mtl {
    fn default() -> Mtl {
        Mtl {
            normal_map: None, specular_map: None, environment_map: None, env_map: None, mission_env: false, normal: 0.0, height: [0.0; 2], specular: [0.0; 3],
            gloss: [0.0; 2], environment: [0.0; 4], illumination: [0.0; 2], diffuse: [1.0; 2], tile_factor: [1.0; 2],
            force_opaque: false, force_alpha_key: false, force_full_alpha: false, no_mipmap: false, shader: false, layers: 0, notes: Vec::new(),
        }
    }
}

fn numbers<const N: usize>(words: &[&str]) -> [f32; N] {
    std::array::from_fn(|i| words.get(i).and_then(|w| w.parse().ok()).filter(|v: &f32| v.is_finite()).unwrap_or(0.0))
}

impl Mtl {
    /// `include(name)` gives the text of another file in the same folder, if there is one.
    pub fn parse(text: &str, include: &mut dyn FnMut(&str) -> Option<String>) -> Mtl {
        Mtl::parse_for(text, include, true)
    }

    /// `hwtl` false: what the other renderers read: no `HWTL`, no `shader` lines.
    pub fn parse_for(text: &str, include: &mut dyn FnMut(&str) -> Option<String>, hwtl: bool) -> Mtl {
        let mut m = Mtl::default();
        // files in all: without a limit, a file that includes itself many times never ends
        m.read(text, include, hwtl, 0, &mut 16);
        if m.shader && m.layers > 0 {
            m.notes.push("shader lines and material layers in one material: NewDark does not support that".into());
        }
        if m.normal_map.is_some() && m.normal == 0.0 {
            m.notes.push("normal map without `shader normal`: strength 0, the map does nothing".into());
        }
        m
    }

    fn read(&mut self, text: &str, include: &mut dyn FnMut(&str) -> Option<String>, hwtl: bool, depth: usize, budget: &mut usize) {
        let text = text.trim_start_matches('\u{feff}'); // Notepad's byte order mark
        let mut on: Vec<bool> = Vec::new(); // one entry per open .ifdef: is its branch read?
        let mut block = 0; // inside the braces of a render_pass
        for raw in text.lines().take(10_000) {
            // `;` comments are only in the document's examples; the importer accepts them too
            let line = raw.split(';').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
                continue;
            }
            let words: Vec<&str> = line.split_whitespace().collect();
            let key = words[0].to_ascii_lowercase();
            match key.as_str() {
                ".ifdef" | ".ifndef" => {
                    let name = words.get(1).copied().unwrap_or("");
                    // HWTL is the mode we draw; DX6 and config variables are not set
                    let defined = hwtl && name.eq_ignore_ascii_case("HWTL");
                    if !name.eq_ignore_ascii_case("HWTL") && name != "0" && !name.eq_ignore_ascii_case("DX6") {
                        self.notes.push(format!("{line}: taken as not set"));
                    }
                    on.push(defined == (key == ".ifdef"));
                    continue;
                }
                ".else" => {
                    if let Some(last) = on.last_mut() {
                        *last = !*last;
                    }
                    continue;
                }
                ".endif" => {
                    on.pop();
                    continue;
                }
                _ => {}
            }
            if on.contains(&false) {
                continue;
            }
            if block > 0 || line.contains('{') || line.contains('}') {
                block += line.matches('{').count();
                block = block.saturating_sub(line.matches('}').count());
                if key != "render_pass" {
                    continue;
                }
            }
            let rest = &words[1..];
            match key.as_str() {
                "shader" if !hwtl => {}
                "shader" => {
                    self.shader = true;
                    let (what, args) = (rest.first().map(|w| w.to_ascii_lowercase()).unwrap_or_default(), rest.get(1..).unwrap_or(&[]));
                    match what.as_str() {
                        "map" => {
                            let file = args.get(1).map(|f| f.trim_matches('"').to_string());
                            match args.first().map(|w| w.to_ascii_lowercase()).as_deref() {
                                Some("normal") => self.normal_map = file,
                                Some("specular") => self.specular_map = file,
                                Some("environment") => self.environment_map = file,
                                _ => self.notes.push(format!("{line}: unknown map")),
                            }
                        }
                        "normal" => self.normal = numbers::<1>(args)[0],
                        "height" => self.height = numbers(args),
                        "specular" => self.specular = numbers(args),
                        "gloss" => self.gloss = numbers(args),
                        "environment" => self.environment = numbers(args),
                        "illumination" => self.illumination = numbers(args),
                        "diffuse" => self.diffuse = numbers(args),
                        "use_location_envtex" => self.mission_env = args.first() != Some(&"0"),
                        _ => self.notes.push(format!("{line}: not drawn")),
                    }
                }
                "tile_factor" => {
                    let [u, v] = numbers::<2>(rest);
                    self.tile_factor = [u, if rest.len() > 1 { v } else { u }];
                }
                "force_opaque" => self.force_opaque = rest.first() != Some(&"0"),
                "no_mipmap" => self.no_mipmap = rest.first() != Some(&"0"),
                "force_alpha_key" => self.force_alpha_key = rest.first() != Some(&"0"),
                "force_full_alpha" => self.force_full_alpha = rest.first() != Some(&"0"),
                "env_map" => {
                    self.layers += 1;
                    if self.env_map.is_some() {
                        self.notes.push("several env_map lines: only the last one is drawn".into());
                    }
                    let [alpha, scale] = numbers(rest);
                    self.mission_env = rest.get(2) == Some(&"*");
                    let file = rest.get(2 + self.mission_env as usize).map(|f| f.trim_matches('"').to_string());
                    self.env_map = Some((alpha, if scale == 0.0 { 1.0 } else { scale }, file));
                }
                "render_pass" | "illum_map" => {
                    self.layers += 1;
                    self.notes.push(format!("{key}: material layers are read but not drawn"));
                }
                "include" if depth < 4 && *budget > 0 => match rest.first().and_then(|name| include(name.trim_matches('"'))) {
                    Some(more) => {
                        *budget -= 1;
                        self.read(&more, include, hwtl, depth + 1, budget)
                    }
                    None => self.notes.push(format!("{line}: file not found")),
                },
                _ => self.notes.push(format!("{line}: not drawn")),
            }
        }
    }

    /// `text` with its `shader` number and map lines set to this material's values, where they differ from `was`
    /// (what the file gave when it was read, includes followed). A line whose values did not
    /// change keeps its bytes, comments and unknown lines stay, a missing line is added inside the
    /// `.ifdef HWTL` block (a new one, if the file has none). Other lines are not touched.
    pub fn update(&self, text: &str, was: &Mtl) -> String {
        let old = was;
        let values: [(&str, &[f32], &[f32]); 7] = [
            ("normal", std::slice::from_ref(&self.normal), std::slice::from_ref(&old.normal)),
            ("height", &self.height, &old.height),
            ("specular", &self.specular, &old.specular),
            ("gloss", &self.gloss, &old.gloss),
            ("environment", &self.environment, &old.environment),
            ("illumination", &self.illumination, &old.illumination),
            ("diffuse", &self.diffuse, &old.diffuse),
        ];
        let maps = [("map normal", &self.normal_map, &old.normal_map), ("map specular", &self.specular_map, &old.specular_map),
            ("map environment", &self.environment_map, &old.environment_map)];
        let maps = maps.into_iter().filter(|(_, new, was)| new != was).filter_map(|(key, new, _)| Some((key, vec![new.clone()?])));
        let numbers = values.into_iter().filter(|(_, new, was)| new != was)
            .map(|(key, new, _)| (key, new.iter().map(|v| v.to_string()).collect::<Vec<_>>()));
        let (mut out, mut added) = (text.to_string(), Vec::new());
        for (key, value) in maps.chain(numbers) {
            let key = format!("shader {key}");
            // the last one counts when a file sets a value twice
            let line = matdoc::scan(&out).iter().rposition(|l| l.live && matches!(l.side, Side::All | Side::Hwtl) && l.param.is_some_and(|p| p.key == key));
            match line {
                Some(i) => out = matdoc::set(&out, i, &value),
                None => added.push(format!("{key} {}", value.join(" "))),
            }
        }
        if added.is_empty() { out } else { matdoc::insert(&out, Side::Hwtl, None, &added).0 }
    }

    /// Only the older material layers: NewDark cannot mix them with `shader` lines.
    pub fn old_layers(&self) -> bool {
        self.layers > 0 && !self.shader
    }

    /// The reflection's numbers (as `environment`), the scale of a 2D picture, and the picture named.
    pub fn reflection(&self) -> ([f32; 4], f32, Option<&String>) {
        match &self.env_map {
            // one material cannot use both; the shader lines are the ones for this renderer
            Some((alpha, scale, file)) if !self.shader => ([*alpha, 0.0, 0.0, 0.0], *scale, file.as_ref()),
            _ => (self.environment, 1.0, self.environment_map.as_ref()),
        }
    }

    /// The file changes the picture: it has shader lines, or one of the general options we draw.
    pub fn draws(&self) -> bool {
        self.shader || self.env_map.is_some() || self.force_opaque || self.tile_factor != [1.0; 2]
    }

    /// How often the picture repeats where the base texture would lie once. A factor of 4 says that the picture holds
    /// 4 tiles of the original, so a quarter of it is seen; -4 repeats it 4 times (seen in DromEd, NewDark 1.27).
    pub fn tiles(&self) -> [f32; 2] {
        self.tile_factor.map(|f| if f < 0.0 { -f } else if f == 0.0 { 1.0 } else { 1.0 / f.max(1e-3) }) // not infinite: JSON has no such number
    }

    /// The highlight's exponent for a gloss value: hwtl_variant.txt, `s = 2 / (1 - gloss)^4 - 2`.
    pub fn exponent(gloss: f32) -> f32 {
        2.0 / (1.0 - gloss).clamp(0.01, 1.0).powi(4) - 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chest(name: &str) -> Mtl {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/guide/examples/chest/txt16");
        Mtl::parse(&std::fs::read_to_string(dir.join(name)).unwrap(), &mut |_| None)
    }

    #[test]
    fn reads_the_chest_materials() {
        let (oak, iron, rune) = (chest("oak.mtl"), chest("iron.mtl"), chest("rune.mtl"));
        assert!(oak.shader && iron.shader && rune.shader);
        assert!(oak.normal_map.as_deref().unwrap().ends_with("oak_n") && oak.specular_map.as_deref().unwrap().ends_with("oak_s"));
        assert_eq!((oak.specular, oak.gloss), ([0.5, 0.0, 0.0], [1.0, 1.0]));
        assert_eq!((iron.specular, iron.gloss, iron.environment), ([0.5, 0.0, 0.8], [0.6, 0.0], [0.8, 0.0, 0.0, 1.0]));
        assert!(iron.normal > 0.0 && iron.specular_map.is_none());
        assert_eq!((rune.gloss, rune.illumination), ([0.3, 0.0], [1.0, 1.0]));
        assert_eq!(oak.diffuse, [1.0, 1.0]);
    }

    #[test]
    fn preprocessor_layers_and_include() {
        let text = "# c\n// c\n.ifdef HWTL\nshader normal 0.5 ; half\n.else\nshader normal 9\n.endif\n.ifndef HWTL\nshader gloss 1 1\n.endif\n\
                    .ifdef 0\nforce_opaque\n.endif\nrender_pass\n{\n texture \"x\"\n shaded\n}\ntile_factor 2\ninclude more.mtl\ninclude gone.mtl\n";
        let m = Mtl::parse(text, &mut |name| (name == "more.mtl").then(|| "shader illumination 1\ninclude more.mtl".to_string()));
        assert_eq!((m.normal, m.gloss, m.force_opaque, m.layers, m.tile_factor), (0.5, [0.0, 0.0], false, 1, [2.0, 2.0]));
        assert_eq!(m.illumination, [1.0, 0.0]);
        assert!(m.notes.iter().any(|n| n.contains("gone.mtl")) && m.notes.iter().any(|n| n.contains("layers")));
    }

    #[test]
    fn reflections_of_both_generations() {
        let read = |text: &str| Mtl::parse(text, &mut |_| None);
        let old = read("env_map 0.3 2 tex\\envmaps\\hall\n");
        assert_eq!(old.reflection(), ([0.3, 0.0, 0.0, 0.0], 2.0, Some(&"tex\\envmaps\\hall".to_string())));
        assert!(old.draws() && !old.mission_env && old.notes.is_empty());
        let mission = read("env_map 0.5 0 * a/b\n");
        assert_eq!((mission.reflection(), mission.mission_env), (([0.5, 0.0, 0.0, 0.0], 1.0, Some(&"a/b".to_string())), true));
        assert!(read("env_map 0.5 1 *").reflection().2.is_none() && read("env_map").reflection().0 == [0.0; 4]);
        let both = "env_map 0.3 1 x\nshader environment 0.8 1 0.5 0.2\nshader map environment tex/cube\nshader use_location_envtex\n";
        let new = read(both);
        assert_eq!((new.reflection(), new.mission_env), (([0.8, 1.0, 0.5, 0.2], 1.0, Some(&"tex/cube".to_string())), true));
        assert!(new.notes.iter().any(|n| n.contains("does not support")) && !read("shader use_location_envtex 0").mission_env);
        // the usual file for both renderers: this one reads the HWTL half
        assert_eq!(read(".ifdef HWTL\nshader environment 1 0 0 0\n.else\nenv_map 0.3 1 x\n.endif").env_map, None);
        let mut cube = new.clone();
        cube.environment_map = Some("obj/txt16/room".into());
        assert_eq!(cube.update(both, &new), both.replace("tex/cube", "obj/txt16/room"));
    }

    #[test]
    fn update_changes_only_what_changed() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/guide/examples/chest/txt16");
        let text = std::fs::read_to_string(dir.join("iron.mtl")).unwrap();
        let mut m = Mtl::parse(&text, &mut |_| None);
        let was = m.clone();
        assert_eq!(m.update(&text, &was), text);
        m.gloss = [0.25, 1.0];
        m.illumination = [0.5, 0.0];
        let new = m.update(&text, &was);
        let again = Mtl::parse(&new, &mut |_| None);
        assert_eq!((again.gloss, again.illumination, again.specular, &again.normal_map), ([0.25, 1.0], [0.5, 0.0], m.specular, &m.normal_map));
        // the first line carries the add-on's checksum: left alone, so the add-on sees a file edited by hand
        assert_eq!(new.lines().next(), text.lines().next());
        assert_eq!(new.lines().count(), text.lines().count() + 1);
        assert!(new.lines().rev().nth(1).unwrap().starts_with("shader illumination 0.5 0") && new.trim_end().ends_with(".endif"));
        // another map: its line changes, or is added
        let mut maps = was.clone();
        (maps.normal_map, maps.specular_map) = (Some("obj/txt16/new_n".into()), Some("obj/txt16/new_s".into()));
        let new = maps.update(&text, &was).replace("\r\n", "\n");
        assert!(new.contains("\nshader map normal obj/txt16/new_n\nshader normal 1\n") && !new.contains("iron_n"));
        assert!(new.trim_end().ends_with("shader map specular obj/txt16/new_s\n.endif"));
        // a file without a block gets one; a line in a branch NewDark skips is not the one to change
        let plain = Mtl { normal: 1.0, ..Mtl::default() }.update("force_opaque\n.ifndef HWTL\nshader normal 0.3\n.endif\n", &Mtl::default());
        // a value that an include gave is not written into the file that includes it
        let outer = "include base.mtl\n.ifdef HWTL\nshader gloss 0.5 0\n.endif\n";
        let read = Mtl::parse(outer, &mut |_| Some("shader normal 0.3\nshader specular 1 0 0\n".into()));
        let mut edited = read.clone();
        edited.gloss = [0.25, 0.0];
        assert_eq!(edited.update(outer, &read), "include base.mtl\n.ifdef HWTL\nshader gloss 0.25 0\n.endif\n");
        assert_eq!(plain, "force_opaque\n.ifndef HWTL\nshader normal 0.3\n.endif\n.ifdef HWTL\nshader normal 1\n.endif\n");
    }

    #[test]
    fn a_tile_factor_counts_the_tiles_in_the_picture() {
        let tiles = |text: &str| Mtl::parse(text, &mut |_| None).tiles();
        assert_eq!((tiles("tile_factor 4"), tiles("tile_factor -4")), ([0.25; 2], [4.0; 2]));
        assert_eq!((tiles("tile_factor 2 -3"), tiles("tile_factor 0"), tiles("")), ([0.5, 3.0], [1.0; 2], [1.0; 2]));
        assert!(tiles("tile_factor 1e-40")[0].is_finite());
    }

    #[test]
    fn byte_order_mark_include_storm_and_option_values() {
        let m = Mtl::parse("\u{feff}shader diffuse 0.5 0\r\nforce_opaque 0\r\n", &mut |_| None);
        assert_eq!((m.diffuse, m.force_opaque, m.notes.len()), ([0.5, 0.0], false, 0));
        let keyed = Mtl::parse("force_alpha_key\nforce_full_alpha 0", &mut |_| None);
        assert!(keyed.force_alpha_key && !keyed.force_full_alpha && !keyed.draws() && keyed.notes.is_empty());
        assert!(Mtl::parse("force_opaque", &mut |_| None).draws() && Mtl::parse("tile_factor 2", &mut |_| None).draws());
        assert!(!Mtl::parse("no_mipmap", &mut |_| None).draws());
        let parse = |text| Mtl::parse(text, &mut |_| None).no_mipmap;
        assert!(parse("no_mipmap") && parse("no_mipmap 1") && !parse("no_mipmap 0") && !parse("force_opaque"));
        // 30 lines that each include the file again: must end at once
        let storm = "include a.mtl\n".repeat(30);
        let mut reads = 0;
        Mtl::parse(&storm, &mut |_| {
            reads += 1;
            Some(storm.clone())
        });
        assert!(reads <= 16, "{reads}");
    }

    #[test]
    fn exponent_follows_the_document() {
        assert_eq!(Mtl::exponent(0.0), 0.0);
        assert!((Mtl::exponent(0.5) - 30.0).abs() < 1e-3);
    }

    #[test]
    fn hostile_text_does_not_panic() {
        for text in ["shader", "shader map", "shader map normal", ".else\n.endif\n.endif", "}}}}\n{{{{", "tile_factor nan inf", "include", "shader height 1e99 -1e99"] {
            let m = Mtl::parse(text, &mut |_| Some("include x".into()));
            assert!(m.height.iter().chain(&m.tile_factor).all(|v| v.is_finite()));
        }
    }
}
