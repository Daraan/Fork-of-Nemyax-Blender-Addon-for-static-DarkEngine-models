//! Command-line front end of the checker.
//!
//! `order_check MODEL.json [--sweep] [--d-sign -1] [--front-first] [--list-reverse]
//!                         [--zbuffer-opaque] [--epsilon X] [--graze X] [--flat] [--rays] [--verbose]`
//!
//! MODEL.json is the file-level node table ("order-check-model/1"; `bin2json.py` writes it from
//! a `.bin`). With its optional list "subobjects" (parent and 3x4 matrix into the parent's
//! space, row-major) the check follows calls into child subobjects, all joints at rest. Without `--sweep` the exit code is 0 if the order is correct under the chosen
//! traversal model and 1 if not. `--graze X` (the builder's `params.graze`) lets a polygon reach
//! X times the largest side of its subobject's bounding box further across a plane. `--rays` adds the raster check (64 eye points, 48 x 48 rays).
//! `--look` instead shows how wrong the file looks (look.rs), as one JSON object; MODEL.json then needs
//! the textures (`bin2json.py --look`). `--size N`: pixels along each side of a picture. `--picture K FILE`
//! writes view K as two u32 per pixel: the polygon that shows, the one that should.
//! `--sweep` prints all eight combinations of plane sign, child order and list order: on a
//! file built by the original tools, the combination with (near) zero violations is the
//! engine's convention.

use order_check::look::{Look, Mask, look};
use order_check::{Model, NO_POLY, Traversal, certify, certify_flat, raster};
use serde_json::Value;

#[derive(Default)]
struct Owned {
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
    uv: Vec<[f32; 2]>,
    material: Vec<u32>,
    masks: Vec<Option<Mask>>,
}

fn floats<const N: usize>(v: &Value, what: &str) -> Result<[f32; N], String> {
    let a = v.as_array().filter(|a| a.len() == N).ok_or(format!("{what}: expected {N} numbers"))?;
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64().ok_or(format!("{what}: not a number"))? as f32;
    }
    Ok(out)
}

fn ints(v: &Value, what: &str) -> Result<Vec<u32>, String> {
    let a = v.as_array().ok_or(format!("{what}: expected a list"))?;
    a.iter().map(|x| x.as_u64().map(|x| x as u32).ok_or(format!("{what}: not an index"))).collect()
}

fn load(path: &str) -> Result<Owned, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    if v["format"] != "order-check-model/1" {
        return Err(format!("{path}: format is not \"order-check-model/1\""));
    }
    let list = |key: &str| v[key].as_array().ok_or(format!("{path}: no list \"{key}\""));
    let mut m = Owned { poly_loop_start: vec![0], node_list_start: vec![0], ..Default::default() };
    for x in list("vertices")? {
        m.vertices.push(floats(x, "vertex")?);
    }
    for p in list("polygons")? {
        m.loop_vertex.extend(ints(&p["verts"], "polygon verts")?);
        m.poly_loop_start.push(m.loop_vertex.len() as u32);
        m.poly_plane.push(floats(&p["plane"], "polygon plane")?);
        m.poly_translucent.push(p["translucent"].as_bool().unwrap_or(true));
        for x in p["uv"].as_array().map(Vec::as_slice).unwrap_or_default() {
            m.uv.push(floats(x, "uv")?);
        }
        m.material.push(p["mat"].as_u64().map_or(u32::MAX, |x| x as u32));
    }
    for n in list("nodes")? {
        let l = if n["list"].is_null() { Vec::new() } else { ints(&n["list"], "node list")? };
        m.node_type.push(n["type"].as_u64().ok_or("node: no type")? as u8);
        m.node_a.push(n["a"].as_i64().unwrap_or(-1) as i32);
        m.node_b.push(n["b"].as_i64().unwrap_or(-1) as i32);
        m.node_plane.push(if n["plane"].is_null() { [0.0; 4] } else { floats(&n["plane"], "node plane")? });
        m.node_before.push(n["before"].as_u64().unwrap_or(l.len() as u64) as u32);
        m.node_list.extend(l);
        m.node_list_start.push(m.node_list.len() as u32);
    }
    m.subobj_node = ints(&v["subobj_node"], "subobj_node")?;
    for x in v["masks"].as_array().map(Vec::as_slice).unwrap_or_default() {
        m.masks.push(match x["file"].as_str() {
            None => None,
            Some(file) => {
                let (w, h) = (x["w"].as_u64().unwrap_or(0) as usize, x["h"].as_u64().unwrap_or(0) as usize);
                let alpha = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
                if w * h == 0 || alpha.len() != w * h {
                    return Err(format!("{file}: not {w} x {h} bytes"));
                }
                Some(Mask { w, h, alpha })
            }
        });
    }
    // optional: where each subobject sits in its parent. Without it calls are not followed.
    for s in v["subobjects"].as_array().map(Vec::as_slice).unwrap_or_default() {
        m.subobj_parent.push(s["parent"].as_i64().unwrap_or(-1) as i32);
        m.subobj_matrix.push(floats(&s["matrix"], "subobject matrix")?);
    }
    Ok(m)
}

fn usage() -> ! {
    eprintln!("usage: order_check MODEL.json [--sweep] [--d-sign -1] [--front-first] [--list-reverse] [--zbuffer-opaque] [--epsilon X] [--graze X] [--flat] [--rays] [--verbose]");
    std::process::exit(2)
}

fn main() {
    let (mut looks, mut size, mut picture) = (false, 200usize, None);
    let (mut path, mut sweep, mut verbose, mut rays, mut flat, mut t) = (None, false, false, false, false, Traversal::h0());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--sweep" => sweep = true,
            "--verbose" => verbose = true,
            "--look" => looks = true,
            "--size" => size = args.next().and_then(|x| x.parse().ok()).filter(|s| (8..=2048).contains(s)).unwrap_or_else(|| usage()),
            "--picture" => picture = args.next().and_then(|x| x.parse::<usize>().ok()).zip(args.next()),
            "--rays" => rays = true,
            // no allowance for warp: what is "band" otherwise counts as a violation
            "--flat" => flat = true,
            "--front-first" => t.eye_front_first_behind = false,
            "--list-reverse" => t.list_reverse = true,
            "--zbuffer-opaque" => t.zbuffer_opaque = true,
            "--d-sign" => t.plane_d_sign = args.next().and_then(|x| x.parse().ok()).filter(|s| [1, -1].contains(s)).unwrap_or_else(|| usage()),
            "--epsilon" => t.epsilon = args.next().and_then(|x| x.parse().ok()).unwrap_or_else(|| usage()),
            "--graze" => t.graze = args.next().and_then(|x| x.parse().ok()).filter(|g| (0.0..=0.1).contains(g)).unwrap_or_else(|| usage()),
            p if !p.starts_with("--") && path.is_none() => path = Some(p.to_string()),
            _ => usage(),
        }
    }
    let m = match load(&path.unwrap_or_else(|| usage())) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("order_check: {e}");
            std::process::exit(2)
        }
    };
    let model = Model {
        vertices: &m.vertices, poly_loop_start: &m.poly_loop_start, loop_vertex: &m.loop_vertex,
        poly_plane: &m.poly_plane, poly_translucent: &m.poly_translucent, node_type: &m.node_type,
        node_a: &m.node_a, node_b: &m.node_b, node_plane: &m.node_plane,
        node_list_start: &m.node_list_start, node_list: &m.node_list,
        node_before: &m.node_before, subobj_node: &m.subobj_node,
        subobj_parent: &m.subobj_parent, subobj_matrix: &m.subobj_matrix,
    };
    if looks {
        if m.uv.len() != m.loop_vertex.len() {
            eprintln!("order_check: --look needs a \"uv\" per corner (bin2json.py --look)");
            std::process::exit(2)
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let views = look(&model, &t, &Look { uv: &m.uv, material: &m.material, masks: &m.masks }, size, threads);
        if let Some((k, file)) = picture {
            let bytes: Vec<u8> = views.get(k).map(|(_, p)| p.shown.iter().zip(&p.right).flat_map(|(a, b)| [a.to_le_bytes(), b.to_le_bytes()].concat()).collect()).unwrap_or_else(|| usage());
            if let Err(e) = std::fs::write(&file, bytes) {
                eprintln!("order_check: {file}: {e}");
                std::process::exit(2)
            }
        }
        let list: Vec<Value> = views.iter().map(|(v, _)| serde_json::json!({ "set": v.set, "covered": v.covered, "wrong": v.wrong, "material": v.material, "patch": v.patch })).collect();
        println!("{}", Value::Array(list));
        return;
    }
    let variants: Vec<Traversal> = if sweep {
        let mut v = Vec::new();
        for sign in [1, -1] {
            for behind in [true, false] {
                for reverse in [false, true] {
                    v.push(Traversal { plane_d_sign: sign, eye_front_first_behind: behind, list_reverse: reverse, ..t.clone() });
                }
            }
        }
        v
    } else {
        vec![t]
    };
    let mut ok = true;
    println!("{} polygons, {} nodes, {} subobjects", m.poly_plane.len(), m.node_type.len(), m.subobj_node.len());
    for t in &variants {
        let v = if flat { certify_flat(&model, t) } else { certify(&model, t) };
        ok &= v.ok();
        let seen = if rays {
            let r = raster(&model, t, 64, 48);
            ok &= r.error_pixels == 0;
            format!("  ray errors {} ({} of {} views)", r.error_pixels, r.bad_views, r.views)
        } else {
            String::new()
        };
        println!(
            "d_sign {:+}  {}  list {}  {} : hard {}  band {}  structure {}  across subobjects {}  wrong pairs {}{seen}",
            t.plane_d_sign,
            if t.eye_front_first_behind { "behind-first" } else { "front-first" },
            if t.list_reverse { "reverse" } else { "forward" },
            if t.zbuffer_opaque { "zbuffer-opaque" } else { "painter" },
            v.hard_total, v.band, v.structure.len(), v.cross_total, v.wrong_total
        );
        if verbose {
            for s in &v.structure {
                println!("    structure: {s}");
            }
            for &(i, j) in v.hard.iter().take(20) {
                if j == NO_POLY {
                    println!("    polygon {i} is on the wrong side of a split plane");
                } else {
                    println!("    polygon {i} is drawn before polygon {j} but can hide it");
                }
            }
        }
    }
    std::process::exit(if sweep || ok { 0 } else { 1 })
}
