//! Dark Engine static models (.bin, LGMD v3/v4): reader, joint posing and the draw-order walk.
//! The reader is a port of addon/dark_bin/binreader.py. Layout and node rules: docs/research/format.md.
//! A file is untrusted input: every offset and index is checked, nothing here may panic.

pub use newdark_mtl::{matdoc, mtl};

use macroquad::math::{Mat4, Vec3, vec3};
use std::collections::HashMap;

pub const RAW: u8 = 0;
pub const SPLIT: u8 = 1;
pub const CALL: u8 = 2;
pub const VCALL: u8 = 3;
pub const SUBOBJ: u8 = 4;
/// Bytes of a material record's name field: a texture name with its extension.
pub const NAME_MAX: usize = 16;

/// A polygon or node the engine uses must start at or below this offset in its chunk (u16 references).
pub const LIMIT: usize = 65535;
/// DromEd (NewDark 1.27) draws a polygon with 64 corners and crashes on one with 128; between them nothing was tried.
pub const CORNERS: usize = 64;

/// The triangles of a polygon, as corner numbers: a fan from the first stored corner. With an `eye`, only those that
/// appear clockwise from there: NewDark and View.exe hide the others, besides those whose stored plane faces away.
pub fn fan(corners: &[Vec3], eye: Option<Vec3>) -> Vec<[usize; 3]> {
    (1..corners.len().saturating_sub(1)).map(|c| [0, c, c + 1])
        .filter(|t| {
            let [a, b, c] = t.map(|i| corners[i]);
            eye.is_none_or(|eye| (b - a).cross(c - a).dot(eye - a) <= 0.0)
        })
        .collect()
}

/// The order in which NewDark 1.27 seems to draw an ordinary object: a face that `waits` (half-transparent picture) is
/// drawn when one comes that `ends` the waiting of any held face, or last. The first face of all never waits. Inferred: it
/// fits every case tested, but a second rule does too (docs/dev/viewer2.md, "Checked in DromEd").
pub fn held_back<T: Copy>(order: &[T], waits: impl Fn(T) -> bool, ends: impl Fn(T, T) -> bool) -> Vec<T> {
    let (mut out, mut held) = (Vec::with_capacity(order.len()), Vec::new());
    for &face in order {
        if held.iter().any(|&h| ends(face, h)) {
            out.append(&mut held);
        }
        if waits(face) && !(out.is_empty() && held.is_empty()) { held.push(face) } else { out.push(face) }
    }
    out.append(&mut held);
    out
}

/// The smaller copies of a picture that the game makes for distance (cam_ext.cfg: `mipmap_mode 2`), without the
/// picture itself: half the size each time down to 1x1, each pixel the mean of the four above it. `cut`: the alpha
/// says what is there, so it weighs the colour, and the colour of holes does not bleed into the leaves (the game
/// pads the edges against that, `tex_edge_padding`). A map's alpha is data and weighs nothing.
pub fn mip_chain(picture: &image::RgbaImage, cut: bool) -> Vec<image::RgbaImage> {
    let mut chain: Vec<image::RgbaImage> = Vec::new();
    loop {
        let above = chain.last().unwrap_or(picture);
        let (w, h) = above.dimensions();
        if w == 0 || h == 0 || (w == 1 && h == 1) {
            return chain;
        }
        let half = image::RgbaImage::from_fn((w / 2).max(1), (h / 2).max(1), |x, y| {
            let four = [0, 1, 2, 3].map(|k| above.get_pixel((2 * x + k % 2).min(w - 1), (2 * y + k / 2).min(h - 1)).0.map(u32::from));
            let alpha: u32 = four.iter().map(|p| p[3]).sum();
            let weigh = cut && alpha > 0;
            let total = if weigh { alpha } else { 4 };
            let colour = |c: usize| ((four.iter().map(|p| p[c] * if weigh { p[3] } else { 1 }).sum::<u32>() + total / 2) / total) as u8;
            image::Rgba([colour(0), colour(1), colour(2), ((alpha + 2) / 4) as u8])
        });
        chain.push(half);
    }
}

pub struct SubObject {
    pub name: String,
    /// 0 fixed, 1 rotates about its x axis (radians), 2 slides along it
    pub kind: u8,
    pub joint: i32,
    pub min: f32,
    pub max: f32,
    /// into the parent's space; identity for a root
    pub xform: Mat4,
    pub parent: Option<usize>,
    pub node: Option<usize>,
    pub vhots: (usize, usize),
    /// its range in the normal table: start, count
    pub normals: (usize, usize),
}

pub struct Material {
    pub name: String,
    /// 0 texture, 1 colour
    pub kind: u8,
    pub slot: u8,
    pub argb: u32,
    /// opacity, when the file has it; 0 means "not translucent"
    pub trans: f32,
    pub illum: f32,
}

pub struct Polygon {
    pub offset: usize,
    /// material slot
    pub data: u16,
    pub kind: u8,
    pub normal: Vec3,
    pub d: f32,
    pub verts: Vec<usize>,
    pub lights: Vec<usize>,
    pub uvs: Vec<usize>,
}

pub struct Node {
    pub offset: usize,
    pub kind: u8,
    pub sub: usize,
    pub before: usize,
    pub polys: Vec<usize>,
    /// split: behind child; call: the called node
    pub a: Option<usize>,
    /// split: front child
    pub b: Option<usize>,
    pub plane: [f32; 4],
    /// the part whose normal the split plane uses; its eye decides the side
    pub plane_sub: Option<usize>,
}

#[derive(Default)]
pub struct Model {
    pub name: String,
    pub version: u32,
    pub radius: f32,
    pub bbox: [Vec3; 2],
    pub subs: Vec<SubObject>,
    pub materials: Vec<Material>,
    pub uvs: Vec<[f32; 2]>,
    pub vhots: Vec<(u32, Vec3)>,
    pub verts: Vec<Vec3>,
    /// corner normals, unpacked
    pub lights: Vec<Vec3>,
    pub polys: Vec<Polygon>,
    pub nodes: Vec<Node>,
    /// where the material records start in the file, for `rename_material`
    pub mat_off: usize,
    /// polygons no node lists: the engine never draws them
    pub unreferenced: Vec<usize>,
    pub pgon_bytes: usize,
    pub node_bytes: usize,
    pub over_limit: bool,
    /// the file is shorter than its header says: parts of the model are missing
    pub cut: bool,
    pub warnings: Vec<String>,
}

struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn get<const N: usize>(&self, at: usize) -> Result<[u8; N], String> {
        at.checked_add(N)
            .and_then(|end| self.0.get(at..end))
            .map(|s| s.try_into().unwrap())
            .ok_or_else(|| format!("file ends at byte {}, a field at {at} is missing", self.0.len()))
    }
    fn u8(&self, at: usize) -> Result<u8, String> {
        Ok(self.get::<1>(at)?[0])
    }
    fn u16(&self, at: usize) -> Result<usize, String> {
        Ok(u16::from_le_bytes(self.get(at)?) as usize)
    }
    fn i16(&self, at: usize) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.get(at)?))
    }
    fn u32(&self, at: usize) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.get(at)?))
    }
    fn f32(&self, at: usize) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.get(at)?))
    }
    fn v3(&self, at: usize) -> Result<Vec3, String> {
        Ok(vec3(self.f32(at)?, self.f32(at + 4)?, self.f32(at + 8)?))
    }
    fn u16s(&self, at: usize, n: usize) -> Result<Vec<usize>, String> {
        (0..n).map(|i| self.u16(at + 2 * i)).collect()
    }
    fn text(&self, at: usize, n: usize) -> Result<String, String> {
        let raw = self.0.get(at..at + n).ok_or("file ends inside a name")?;
        let end = raw.iter().position(|&c| c == 0).unwrap_or(n);
        Ok(String::from_utf8_lossy(&raw[..end]).into_owned())
    }
}

impl Model {
    pub fn read(data: &[u8]) -> Result<Model, String> {
        let b = Bytes(data);
        if data.get(..4) != Some(b"LGMD") {
            return Err("not a static model: the file does not start with LGMD".into());
        }
        let version = b.u32(4)?;
        if !(3..=4).contains(&version) {
            return Err(format!("version {version} is not supported (3 and 4 are)"));
        }
        let mut m = Model {
            name: b.text(8, 8)?,
            version,
            radius: b.f32(16)?,
            bbox: [b.v3(36)?, b.v3(24)?],
            ..Default::default()
        };
        let (mats, subobjs) = (b.u8(66)? as usize, b.u8(69)? as usize);
        // subobj, mat, uv, vhot, vert, light, norm, pgon, node
        let mut off = Vec::new();
        for i in 0..9 {
            off.push(b.u32(70 + 4 * i)? as usize);
        }
        m.mat_off = off[1];
        let mod_size = b.u32(106)? as usize;
        // some v4 files end the header after amat_size (BSP.exe); read what fits before the first section
        let v4 = version >= 4 && off[0].min(data.len()) >= 122;
        let (mat_flags, amat_off, amat_size) =
            if v4 { (b.u32(110)?, b.u32(114)? as usize, b.u32(118)? as usize) } else { (0, 0, 0) };
        let need = off.iter().copied().chain([amat_off, mod_size]).max().unwrap_or(0);
        if need > data.len() {
            m.cut = true;
            m.warnings.push(format!(
                "FILE CUT OFF: it has {} bytes but its header points up to byte {need}. Chunks lie outside the file, parts of the model are missing.",
                data.len()
            ));
        }
        // a section ends where the next one (by offset) starts
        let mut starts = off.clone();
        if amat_off > 0 {
            starts.push(amat_off);
        }
        starts.sort();
        let last = *starts.last().unwrap();
        let file_end = if mod_size < data.len() && last < mod_size { mod_size } else { data.len() };
        let end_of = |start: usize| starts.iter().copied().find(|&s| s > start).unwrap_or(file_end).min(data.len());
        let count = |i: usize, size: usize| end_of(off[i]).saturating_sub(off[i]) / size;

        for i in 0..count(4, 12) {
            m.verts.push(b.v3(off[4] + 12 * i)?);
        }
        for i in 0..count(2, 8) {
            m.uvs.push([b.f32(off[2] + 8 * i)?, b.f32(off[2] + 8 * i + 4)?]);
        }
        for i in 0..count(3, 16) {
            m.vhots.push((b.u32(off[3] + 16 * i)?, b.v3(off[3] + 16 * i + 4)?));
        }
        for i in 0..count(5, 8) {
            // three signed 10-bit fields with 8 fraction bits: x at bit 22, y at 12, z at 2
            let packed = b.u32(off[5] + 8 * i + 4)?;
            let part = |shift: u32| (((packed >> shift) as i32) << 22 >> 22) as f32 / 256.0;
            m.lights.push(vec3(part(22), part(12), part(2)));
        }
        let mut normals = Vec::new();
        for i in 0..count(6, 12) {
            normals.push(b.v3(off[6] + 12 * i)?);
        }

        for i in 0..mats {
            let p = off[1] + 26 * i;
            let aux = amat_off + amat_size * i;
            m.materials.push(Material {
                name: b.text(p, 16)?,
                kind: b.u8(p + 16)?,
                slot: b.u8(p + 17)?,
                argb: b.u32(p + 18)?,
                trans: if mat_flags & 1 != 0 && amat_size >= 4 { b.f32(aux)? } else { 0.0 },
                illum: if mat_flags & 2 != 0 && amat_size >= 8 { b.f32(aux + 4)? } else { 0.0 },
            });
        }

        for i in 0..subobjs.min(count(0, 93)) {
            let p = off[0] + 93 * i;
            let mut x = [0.0; 12];
            for (k, v) in x.iter_mut().enumerate() {
                *v = b.f32(p + 21 + 4 * k)?;
            }
            m.subs.push(SubObject {
                name: b.text(p, 8)?,
                kind: b.u8(p + 8)?,
                joint: b.u32(p + 9)? as i32,
                min: b.f32(p + 13)?,
                max: b.f32(p + 17)?,
                // stored column by column, then the translation
                xform: Mat4::from_cols_array(&[x[0], x[1], x[2], 0.0, x[3], x[4], x[5], 0.0, x[6], x[7], x[8], 0.0, x[9], x[10], x[11], 1.0]),
                parent: None,
                node: None,
                vhots: (b.u16(p + 73)?, b.u16(p + 75)?),
                normals: (b.u16(p + 85)?, b.u16(p + 87)?),
            });
            // child is the last child, next leads to the sibling before it
            let _ = (b.i16(p + 69)?, b.i16(p + 71)?);
        }
        for s in 0..m.subs.len() {
            let mut k = b.i16(off[0] + 93 * s + 69)? as isize;
            while k >= 0 && (k as usize) < m.subs.len() && m.subs[k as usize].parent.is_none() && k as usize != s {
                m.subs[k as usize].parent = Some(s);
                k = b.i16(off[0] + 93 * k as usize + 71)? as isize;
            }
        }
        for s in &mut m.subs {
            if s.parent.is_none() {
                s.xform = Mat4::IDENTITY; // a root stores zeros
            }
        }

        // polygons
        let (start, end) = (off[7], end_of(off[7]));
        m.pgon_bytes = end.saturating_sub(start);
        let mut poly_at = HashMap::new();
        let mut pos = start;
        let mut bad = 0;
        while pos + 12 <= end {
            let (kind, num) = (b.u8(pos + 4)?, b.u8(pos + 5)? as usize);
            let textured = kind & 7 == 3;
            let size = 12 + 2 * num * if textured { 3 } else { 2 } + (version >= 4) as usize;
            if pos + size > end {
                m.warnings.push(format!("polygon at byte {} runs past the polygon chunk", pos - start));
                break;
            }
            let p = Polygon {
                offset: pos - start,
                data: b.u16(pos + 2)? as u16,
                kind,
                normal: normals.get(b.u16(pos + 6)?).copied().unwrap_or(Vec3::ZERO),
                d: b.f32(pos + 8)?,
                verts: b.u16s(pos + 12, num)?,
                lights: b.u16s(pos + 12 + 2 * num, num)?,
                uvs: if textured { b.u16s(pos + 12 + 4 * num, num)? } else { Vec::new() },
            };
            pos += size;
            if p.verts.iter().any(|&v| v >= m.verts.len()) {
                bad += 1;
                continue;
            }
            poly_at.insert(p.offset, m.polys.len());
            m.polys.push(p);
        }
        if bad > 0 {
            m.warnings.push(format!("{bad} polygons name a vertex that is not in the file; not drawn"));
        }

        // nodes: first the raw records with offsets, then offsets become indices
        let (start, end) = (off[8], end_of(off[8]));
        m.node_bytes = end.saturating_sub(start);
        let mut raw = Vec::new(); // (node, poly offsets, a offset, b offset)
        let mut pos = start;
        while pos < end {
            let kind = b.u8(pos)?;
            let mut n = Node { offset: pos - start, kind, sub: 0, before: 0, polys: Vec::new(), a: None, b: None, plane: [0.0; 4], plane_sub: None };
            let (mut refs, mut a, mut bb) = (Vec::new(), None, None);
            let size = match kind {
                SUBOBJ => {
                    n.sub = b.u16(pos + 1)?;
                    3
                }
                VCALL => 19,
                RAW | SPLIT | CALL => {
                    let (head, count) = match kind {
                        RAW => {
                            n.before = b.u16(pos + 17)?;
                            (19, n.before)
                        }
                        SPLIT => {
                            n.before = b.u16(pos + 17)?;
                            let index = b.u16(pos + 19)?;
                            n.plane_sub = m.subs.iter().position(|s| (s.normals.0..s.normals.0 + s.normals.1).contains(&index));
                            let normal = normals.get(index).copied().unwrap_or(Vec3::ZERO);
                            n.plane = [normal.x, normal.y, normal.z, b.f32(pos + 21)?];
                            a = Some(b.u16(pos + 25)?);
                            bb = Some(b.u16(pos + 27)?);
                            (31, n.before + b.u16(pos + 29)?)
                        }
                        _ => {
                            n.before = b.u16(pos + 17)?;
                            a = Some(b.u16(pos + 19)?);
                            (23, n.before + b.u16(pos + 21)?)
                        }
                    };
                    if pos + head + 2 * count > end {
                        m.warnings.push(format!("node at byte {} runs past the node chunk", pos - start));
                        break;
                    }
                    refs = b.u16s(pos + head, count)?;
                    head + 2 * count
                }
                _ => {
                    m.warnings.push(format!("unknown node type {kind} at byte {} of the node chunk; the rest is not read", pos - start));
                    break;
                }
            };
            raw.push((n, refs, a, bb));
            pos += size;
        }
        let node_at: HashMap<usize, usize> = raw.iter().enumerate().map(|(i, r)| (r.0.offset, i)).collect();
        let (mut lost_polys, mut lost_nodes) = (0, 0);
        let mut used = vec![false; m.polys.len()];
        for (mut n, refs, a, bb) in raw {
            let before = n.before; // as stored: n.before shrinks while the lost ones are counted
            for (i, r) in refs.iter().enumerate() {
                match poly_at.get(r) {
                    Some(&p) => {
                        used[p] = true;
                        n.polys.push(p);
                    }
                    None => {
                        lost_polys += 1;
                        if i < before {
                            n.before -= 1;
                        }
                    }
                }
            }
            n.before = n.before.min(n.polys.len());
            n.a = a.and_then(|o| node_at.get(&o).copied());
            n.b = bb.and_then(|o| node_at.get(&o).copied());
            lost_nodes += (a.is_some() && n.a.is_none()) as usize + (bb.is_some() && n.b.is_none()) as usize;
            if n.kind == SUBOBJ {
                match m.subs.get_mut(n.sub) {
                    Some(s) => s.node = Some(m.nodes.len()),
                    None => m.warnings.push(format!("a node names sub-object {} that is not in the file", n.sub)),
                }
            }
            m.nodes.push(n);
        }
        if lost_polys > 0 {
            m.warnings.push(format!("{lost_polys} polygon references in nodes point at no polygon"));
        }
        if lost_nodes > 0 {
            m.warnings.push(format!("{lost_nodes} node references point at no node"));
        }
        m.unreferenced = (0..m.polys.len()).filter(|&p| !used[p]).collect();

        let far_polys = m.polys.iter().filter(|p| p.offset > LIMIT).count();
        let far_nodes = m.nodes.iter().filter(|n| n.offset > LIMIT).count();
        m.over_limit = far_polys > 0 || far_nodes > 0;
        if m.over_limit {
            m.warnings.insert(0, format!(
                "TOO LARGE FOR THE DARK ENGINE: {far_polys} polygons and {far_nodes} nodes start after byte {LIMIT} of their chunk \
                 (polygon chunk {} bytes, node chunk {} bytes). The engine cannot reach them.",
                m.pgon_bytes, m.node_bytes
            ));
        }
        let many = m.polys.iter().filter(|p| p.verts.len() > CORNERS).count();
        if many > 0 {
            let most = m.polys.iter().map(|p| p.verts.len()).max().unwrap_or(0);
            m.warnings.push(format!("{many} polygons have more than {CORNERS} corners (up to {most}). DromEd crashed on a polygon with 128: split them"));
        }
        if !m.unreferenced.is_empty() {
            m.warnings.push(format!("{} polygons are in no node: the engine never draws them (shown here, drawn last)", m.unreferenced.len()));
        }
        Ok(m)
    }

    /// The file with material `index` renamed: its 16 name bytes are replaced, every other byte stays.
    /// The name is the texture's file name as the game looks it up (the extension is ignored there).
    pub fn rename_material(data: &[u8], index: usize, name: &str) -> Result<Vec<u8>, String> {
        let m = Model::read(data)?;
        if index >= m.materials.len() {
            return Err(format!("the file has no material {index}"));
        }
        if name.is_empty() || name.len() > NAME_MAX {
            return Err("a texture name has 1 to 16 characters, the extension included".into());
        }
        if !name.bytes().all(|c| c.is_ascii_graphic() && !b"\\/:*?\"<>|".contains(&c)) {
            return Err("a texture name is plain ASCII without spaces and without \\ / : * ? \" < > |".into());
        }
        if m.materials.iter().enumerate().any(|(i, other)| i != index && other.name.eq_ignore_ascii_case(name)) {
            return Err(format!("another material of this model is already called {name}"));
        }
        let at = m.mat_off + 26 * index;
        let mut out = data.to_vec();
        let field = out.get_mut(at..at + 16).ok_or("the material record lies outside the file")?;
        field.fill(0);
        field[..name.len()].copy_from_slice(name.as_bytes());
        Ok(out)
    }

    /// Each sub-object's matrix into model space, with `value(sub)` as its joint value.
    pub fn pose(&self, value: impl Fn(&SubObject) -> f32) -> Vec<Mat4> {
        let own: Vec<Mat4> = self.subs.iter().map(|s| {
            s.xform * match s.kind {
                1 => Mat4::from_rotation_x(value(s)),
                2 => Mat4::from_translation(vec3(value(s), 0.0, 0.0)),
                _ => Mat4::IDENTITY,
            }
        }).collect();
        (0..self.subs.len()).map(|s| {
            let (mut m, mut up) = (own[s], self.subs[s].parent);
            let mut steps = 0; // a parent loop in a broken file must end
            while let Some(p) = up.filter(|_| steps < self.subs.len()) {
                m = own[p] * m;
                up = self.subs[p].parent;
                steps += 1;
            }
            m
        }).collect()
    }

    /// (polygon, sub-object) in the order the engine paints them: far first.
    /// `eye[s]` is the eye in sub-object s's own posed space. `cull` drops polygons whose stored plane faces away.
    pub fn draw_order(&self, eye: &[Vec3], cull: bool) -> Vec<(usize, usize)> {
        let mut walk = Walk { m: self, eye, cull, out: Vec::new(), budget: 64 * self.nodes.len() + 64, depth: 0 };
        if self.subs.is_empty() || eye.len() < self.subs.len() {
            if eye.is_empty() {
                return Vec::new();
            }
            walk.node(Some(0), 0);
        }
        for (s, sub) in self.subs.iter().enumerate() {
            if sub.parent.is_none() && s < eye.len() {
                walk.node(sub.node, s);
            }
        }
        let root = if self.subs.is_empty() { 0 } else { self.subs.iter().position(|s| s.parent.is_none()).unwrap_or(0) };
        if root < eye.len() {
            walk.list(&self.unreferenced, root);
        }
        walk.out
    }
}

struct Walk<'a> {
    m: &'a Model,
    eye: &'a [Vec3],
    cull: bool,
    out: Vec<(usize, usize)>,
    /// node visits left: a broken file can call in circles
    budget: usize,
    /// nested calls: a node that calls itself must not use up the stack
    depth: usize,
}

/// Deeper than any tree the engine can reach (65535 bytes of nodes, 31 per split) nests.
const MAX_DEPTH: usize = 2200;

impl Walk<'_> {
    fn list(&mut self, polys: &[usize], sub: usize) {
        for &p in polys {
            let poly = &self.m.polys[p];
            if !self.cull || poly.normal.dot(self.eye[sub]) + poly.d > 0.0 {
                self.out.push((p, sub));
            }
        }
    }

    fn node(&mut self, at: Option<usize>, sub: usize) {
        let Some(i) = at.filter(|&i| i < self.m.nodes.len() && self.budget > 0 && self.depth < MAX_DEPTH) else { return };
        self.budget -= 1;
        self.depth += 1;
        let n = &self.m.nodes[i];
        match n.kind {
            // the sub-object's own tree is the next node
            SUBOBJ if n.sub < self.eye.len() => self.node(Some(i + 1), n.sub),
            RAW => self.list(&n.polys, sub),
            SPLIT | CALL => {
                self.list(&n.polys[..n.before], sub);
                if n.kind == CALL {
                    self.node(n.a, sub);
                } else {
                    // also for the "dummy" splits that only reach child parts: they store normal number 0
                    // and d = 0, and View.exe orders the children by that plane like by any other.
                    // It works out n.eye once per part, for that part's own normals: a split in a child
                    // part that uses normal 0 is decided by the eye in the root's space.
                    let e = self.eye[n.plane_sub.filter(|&s| s < self.eye.len()).unwrap_or(sub)];
                    let front = n.plane[0] * e.x + n.plane[1] * e.y + n.plane[2] * e.z + n.plane[3] >= 0.0;
                    let (far, near) = if front { (n.a, n.b) } else { (n.b, n.a) };
                    self.node(far, sub);
                    self.node(near, sub);
                }
                self.list(&n.polys[n.before..], sub);
            }
            _ => {} // vcall: another model attached by the game
        }
        self.depth -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn bins() -> Vec<std::path::PathBuf> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut out: Vec<_> = std::fs::read_dir(root.join("tests/fixtures")).unwrap().map(|e| e.unwrap().path()).collect();
        for name in ["chest", "doors", "lantern", "vase"] {
            out.push(root.join(format!("docs/guide/examples/{name}/{name}.bin")));
        }
        out.retain(|p| p.extension().is_some_and(|e| e == "bin"));
        assert!(out.len() > 40);
        out
    }

    fn eyes(m: &Model, eye: Vec3) -> Vec<Vec3> {
        m.pose(|s| s.max).iter().map(|x| x.inverse().transform_point3(eye)).collect()
    }

    #[test]
    fn reads_every_fixture_as_the_header_says() {
        for path in bins() {
            let data = std::fs::read(&path).unwrap();
            let m = Model::read(&data).unwrap_or_else(|e| panic!("{path:?}: {e}"));
            let u16_at = |at| u16::from_le_bytes([data[at], data[at + 1]]) as usize;
            assert_eq!(m.polys.len(), u16_at(60), "{path:?} polygons");
            assert_eq!(m.verts.len(), u16_at(62), "{path:?} vertices");
            assert_eq!(m.subs.len(), data[69] as usize, "{path:?} sub-objects");
            assert!(m.subs.iter().all(|s| s.node.is_some()), "{path:?} sub-object nodes");
            // the stored plane holds the polygon's corners
            for p in &m.polys {
                for &v in &p.verts {
                    assert!((p.normal.dot(m.verts[v]) + p.d).abs() < 0.02 * m.radius.max(1.0), "{path:?} plane");
                }
            }
            // without culling, every polygon is drawn exactly once, from any side
            for eye in [vec3(9.0, 7.0, 5.0), vec3(-9.0, -7.0, -5.0)] {
                let mut drawn: Vec<usize> = m.draw_order(&eyes(&m, eye), false).iter().map(|d| d.0).collect();
                drawn.sort();
                assert_eq!(drawn, (0..m.polys.len()).collect::<Vec<_>>(), "{path:?} draw order");
            }
            assert!(!m.cut, "{path:?} taken for cut off");
            if m.over_limit {
                println!("{path:?}: {}", m.warnings[0]);
            }
        }
    }

    /// The checker (tools/order_check) has its own node walk. Both must paint in the same order.
    /// Files with dummy splits are left out: the checker gives those no order, we follow View.exe.
    #[test]
    fn same_order_as_order_check() {
        let mut compared = 0;
        for path in bins() {
            let m = Model::read(&std::fs::read(&path).unwrap()).unwrap();
            let dummy = |n: &Node| n.kind == SPLIT && n.a.is_some_and(|a| m.nodes[a].kind == SUBOBJ);
            if m.nodes.iter().any(dummy) || !m.unreferenced.is_empty() {
                continue;
            }
            let vertices: Vec<[f32; 3]> = m.verts.iter().map(|v| v.to_array()).collect();
            let (mut loop_start, mut loop_vertex) = (vec![0u32], Vec::new());
            for p in &m.polys {
                loop_vertex.extend(p.verts.iter().map(|&v| v as u32));
                loop_start.push(loop_vertex.len() as u32);
            }
            let poly_plane: Vec<[f32; 4]> = m.polys.iter().map(|p| [p.normal.x, p.normal.y, p.normal.z, p.d]).collect();
            let (mut list_start, mut list) = (vec![0u32], Vec::new());
            for n in &m.nodes {
                list.extend(n.polys.iter().map(|&p| p as u32));
                list_start.push(list.len() as u32);
            }
            let child = |c: Option<usize>| c.map_or(-1, |c| c as i32);
            let matrix: Vec<[f32; 12]> = m.subs.iter().map(|s| {
                let r = |i| s.xform.row(i).to_array();
                [r(0), r(1), r(2)].concat().try_into().unwrap()
            }).collect();
            let theirs = order_check::Model {
                vertices: &vertices,
                poly_loop_start: &loop_start,
                loop_vertex: &loop_vertex,
                poly_plane: &poly_plane,
                poly_translucent: &vec![true; m.polys.len()],
                node_type: &m.nodes.iter().map(|n| n.kind).collect::<Vec<_>>(),
                node_a: &m.nodes.iter().map(|n| if n.kind == SUBOBJ { n.sub as i32 } else { child(n.a) }).collect::<Vec<_>>(),
                node_b: &m.nodes.iter().map(|n| child(n.b)).collect::<Vec<_>>(),
                node_plane: &m.nodes.iter().map(|n| n.plane).collect::<Vec<_>>(),
                node_list_start: &list_start,
                node_list: &list,
                node_before: &m.nodes.iter().map(|n| n.before as u32).collect::<Vec<_>>(),
                subobj_node: &m.subs.iter().map(|s| s.node.unwrap() as u32).collect::<Vec<_>>(),
                subobj_parent: &m.subs.iter().map(|s| child(s.parent)).collect::<Vec<_>>(),
                subobj_matrix: &matrix,
            };
            let rest = m.pose(|_| 0.0);
            for k in 0..24 {
                // spread over the sphere, some eyes close to the model
                let (z, phi) = (1.0 - (2 * k + 1) as f32 / 24.0, k as f32 * 2.399_963);
                let eye = vec3((1.0 - z * z).sqrt() * phi.cos(), (1.0 - z * z).sqrt() * phi.sin(), z) * m.radius * if k % 2 == 0 { 2.5 } else { 0.6 };
                let eyes: Vec<Vec3> = rest.iter().map(|x| x.inverse().transform_point3(eye)).collect();
                let ours: Vec<u32> = m.draw_order(&eyes, false).iter().map(|d| d.0 as u32).collect();
                let want = order_check::draw_order(&theirs, &order_check::Traversal::h0(), eye.to_array().map(f64::from));
                assert_eq!(ours, want, "{path:?} eye {eye}");
            }
            compared += 1;
        }
        assert!(compared > 30, "{compared}");
    }

    #[test]
    fn a_face_shows_only_if_plane_and_corner_order_agree() {
        // the exporter's faces: from the front of the stored plane every triangle shows, from behind none
        let mut triangles = 0;
        for path in bins() {
            let m = Model::read(&std::fs::read(&path).unwrap()).unwrap();
            for p in &m.polys {
                let corners: Vec<Vec3> = p.verts.iter().map(|&v| m.verts[v]).collect();
                let far = p.normal * 10.0 * m.radius;
                let middle = corners.iter().sum::<Vec3>() / corners.len() as f32;
                let area = |t: &[usize; 3]| (corners[t[1]] - corners[t[0]]).cross(corners[t[2]] - corners[t[0]]).length();
                let solid = fan(&corners, None).iter().filter(|t| area(t) > 1e-5 * m.radius * m.radius).count();
                let seen = |eye| fan(&corners, Some(eye)).iter().filter(|t| area(t) > 1e-5 * m.radius * m.radius).count();
                assert_eq!((seen(middle + far), seen(middle - far)), (solid, 0), "{path:?} polygon at {}", p.offset);
                triangles += solid;
            }
        }
        assert!(triangles > 1000, "{triangles}");
        // a folded quad: from the side only the near half
        let roof = [vec3(0.0, -1.0, 1.0), vec3(-1.0, 0.0, 0.0), vec3(0.0, 1.0, 1.0), vec3(1.0, 0.0, 0.0)];
        assert_eq!((fan(&roof, Some(vec3(0.0, 0.0, 9.0))).len(), fan(&roof, Some(vec3(9.0, 0.0, 1.0)))), (2, vec![[0, 2, 3]]));
        assert!(fan(&roof[..2], None).is_empty() && fan(&[], None).is_empty());
    }

    #[test]
    fn smaller_copies_halve_down_to_one_pixel_and_keep_the_colour_of_holes_out() {
        let stripes = image::RgbaImage::from_fn(4, 2, |x, _| image::Rgba(if x % 2 == 0 { [200, 0, 0, 255] } else { [0, 255, 0, 0] }));
        let chain = mip_chain(&stripes, true);
        assert_eq!(chain.iter().map(|m| m.dimensions()).collect::<Vec<_>>(), [(2, 1), (1, 1)]);
        assert!(chain.iter().all(|m| m.pixels().all(|p| p.0 == [200, 0, 0, 128])), "{chain:?}");
        // a map's alpha is data: it does not weigh the colour
        assert_eq!(mip_chain(&stripes, false)[0].get_pixel(0, 0).0, [100, 128, 0, 128]);
        // holes only: their colour stays, filtering at an edge reads it
        assert_eq!(mip_chain(&image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 0])), true)[0].get_pixel(0, 0).0, [10, 20, 30, 0]);
        assert_eq!(mip_chain(&image::RgbaImage::new(5, 1), true).iter().map(|m| m.dimensions()).collect::<Vec<_>>(), [(2, 1), (1, 1)]);
        assert!(mip_chain(&image::RgbaImage::new(1, 1), true).is_empty());
    }

    #[test]
    fn half_transparent_pictures_wait_until_another_covers_them() {
        // the faces of lf_bad and lv_bad (DromEd): three per place on the screen, front one first
        let soft = |f: usize| [3, 6, 7, 9, 10].contains(&f);
        let drawn = |file: &[usize]| held_back(file, soft, |f, h| soft(f) && f / 3 == h / 3);
        let hides = |file: &[usize], front: usize, back: usize| {
            let at = |f| drawn(file).iter().position(|&x| x == f).unwrap();
            at(front) < at(back)
        };
        let lf_bad: Vec<usize> = (0..12).collect();
        let lv_bad = [0, 1, 2, 3, 9, 4, 5, 6, 8, 7, 10, 11];
        assert_eq!([(3, 4), (3, 5), (3, 8), (6, 7), (6, 8), (9, 10), (9, 11)].map(|(f, b)| hides(&lf_bad, f, b)), [false, false, true, true, true, true, true]);
        assert_eq!([(3, 4), (3, 5), (6, 7), (6, 8)].map(|(f, b)| hides(&lv_bad, f, b)), [false, false, true, false]);
        // cv_none, cs_away: the soft face is the first of the file, alone or with another one elsewhere
        assert!(hides(&[3, 5], 3, 5) && hides(&[3, 6, 5], 3, 5));
    }

    #[test]
    fn many_corners_give_a_warning() {
        let mut nodes = vec![SUBOBJ, 0, 0, RAW];
        nodes.extend([0u8; 16]);
        nodes.extend([1u8, 0, 0, 0]);
        let warned = |corners: usize| Model::read(&polygon(&nodes, corners)).unwrap().warnings.iter().any(|w| w.contains("corners"));
        assert!(warned(65) && !warned(64));
    }

    #[test]
    fn renaming_a_material_changes_only_its_name() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/guide/examples/doors/doors.bin");
        let data = std::fs::read(path).unwrap();
        let new = Model::rename_material(&data, 1, "pane_glass16.dds").unwrap();
        let differ: Vec<usize> = (0..data.len()).filter(|&i| data[i] != new[i]).collect();
        let at = Model::read(&data).unwrap().mat_off + 26;
        assert!(new.len() == data.len() && !differ.is_empty() && differ.iter().all(|i| (at..at + 16).contains(i)));
        let m = Model::read(&new).unwrap();
        assert_eq!((m.materials[0].name.as_str(), m.materials[1].name.as_str(), m.materials[1].trans), ("wood.png", "pane_glass16.dds", 0.5));
        assert_eq!(Model::rename_material(&new, 1, "glass.png").unwrap(), data);
        for bad in ["", "seventeen_chars_x", "a b.png", "a/b.png", "wood.png", "WOOD.PNG", "gl\u{e4}s.png"] {
            assert!(Model::rename_material(&data, 1, bad).is_err(), "{bad}");
        }
        assert!(Model::rename_material(&data, 2, "x.png").is_err());
    }

    #[test]
    fn doors_open_a_quarter_turn() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/guide/examples/doors/doors.bin");
        let m = Model::read(&std::fs::read(root).unwrap()).unwrap();
        assert_eq!(m.subs.iter().map(|s| (s.kind, s.joint)).collect::<Vec<_>>(), [(0, -1), (1, 1), (1, 2)]);
        let (shut, open) = (m.pose(|_| 0.0), m.pose(|s| s.max));
        let y = vec3(0.0, 1.0, 0.0);
        let turned = shut[1].transform_vector3(y).dot(open[1].transform_vector3(y));
        assert!(turned.abs() < 1e-3, "{turned}");
        assert_eq!(m.materials[1].name, "glass.png");
        assert_eq!(m.materials[1].trans, 0.5);
    }

    /// One sub-object, `nodes` as its node chunk, one triangle.
    fn tiny(nodes: &[u8]) -> Vec<u8> {
        polygon(nodes, 3)
    }

    /// The same with one polygon of so many corners, on three vertices.
    fn polygon(nodes: &[u8], corners: usize) -> Vec<u8> {
        let mut f = vec![0u8; 122];
        f[..4].copy_from_slice(b"LGMD");
        f[4] = 4;
        f[69] = 1;
        let mut sub = vec![0u8; 93];
        sub[69..73].copy_from_slice(&[255; 4]); // no child, no sibling
        let verts = [[0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].concat().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let mut poly = vec![0u8; 13 + 4 * corners];
        poly[5] = corners as u8;
        for c in 0..corners {
            poly[12 + 2 * c] = (c % 3) as u8;
        }
        // sections in file order; uv, vhot, light, normal and material are empty
        let parts: [(usize, &[u8]); 4] = [(0, &sub), (4, &verts), (7, &poly), (8, nodes)];
        let mut at = [0usize; 9];
        for (i, part) in parts {
            at[i] = f.len();
            f.extend_from_slice(part);
        }
        for i in 0..9 {
            let off = (i..9).find_map(|k| (at[k] > 0).then_some(at[k])).unwrap() as u32;
            f[70 + 4 * i..74 + 4 * i].copy_from_slice(&off.to_le_bytes());
        }
        let size = f.len() as u32;
        f[106..110].copy_from_slice(&size.to_le_bytes());
        f
    }

    #[test]
    fn a_node_that_calls_itself_ends() {
        // sub-object node, a call node whose target is itself, then raw nodes that only raise the visit budget
        let mut nodes = vec![SUBOBJ, 0, 0];
        let call_at = nodes.len() as u16;
        nodes.push(CALL);
        nodes.extend([0u8; 16]);
        nodes.extend([0u8, 0]); // none before
        nodes.extend(call_at.to_le_bytes());
        nodes.extend([0u8, 0]); // none after
        for _ in 0..3000 {
            nodes.push(RAW);
            nodes.extend([0u8; 18]);
        }
        let m = Model::read(&tiny(&nodes)).unwrap();
        assert_eq!((m.nodes.len(), m.nodes[1].a), (3002, Some(1)));
        let _ = m.draw_order(&eyes(&m, vec3(3.0, 2.0, 1.0)), false);
    }

    #[test]
    fn lost_polygons_before_a_call_leave_the_rest_after_it() {
        // a call node: three references before (two of them to no polygon), one after
        let mut nodes = vec![SUBOBJ, 0, 0, CALL];
        nodes.extend([0u8; 16]);
        nodes.extend([3u8, 0, 99, 0, 1, 0]); // 3 before, calls offset 99 (no node), 1 after
        nodes.extend([7u8, 0, 0, 0, 9, 0, 0, 0]); // lost, polygon 0, lost | polygon 0
        let m = Model::read(&tiny(&nodes)).unwrap();
        assert_eq!((m.nodes[1].polys.as_slice(), m.nodes[1].before), (&[0usize, 0][..], 1));
    }

    #[test]
    fn a_cut_off_file_says_so() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/guide/examples/chest/chest.bin");
        let data = std::fs::read(path).unwrap();
        for len in [1000, 3000, 5000, data.len() - 1] {
            let m = Model::read(&data[..len]).unwrap();
            assert!(m.cut && m.warnings[0].starts_with("FILE CUT OFF"), "{len}: {:?}", m.warnings);
        }
    }

    #[test]
    fn broken_files_do_not_panic() {
        for path in bins().iter().step_by(5) {
            let data = std::fs::read(path).unwrap();
            for cut in (0..data.len()).step_by(data.len() / 60 + 1) {
                let _ = Model::read(&data[..cut]);
            }
            // flip bytes all over the file, the header included
            let mut seed = 12345u32;
            for _ in 0..300 {
                let mut bad = data.clone();
                for _ in 0..4 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let at = seed as usize % bad.len();
                    bad[at] = (seed >> 24) as u8;
                }
                if let Ok(m) = Model::read(&bad) {
                    let e = eyes(&m, vec3(3.0, 2.0, 1.0));
                    let _ = m.draw_order(&e, true);
                }
            }
        }
    }
}
