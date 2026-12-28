//! `_native.mtl`: NewDark material files for the add-on's material builder. Text in, text or JSON out; the rules are
//! those of Viewer2 (`newdark_mtl`). Python side: core/python/darkbsp/mtl.py.

use newdark_mtl::matdoc::{self, Arg, Group, PARAMS, PRESETS, Side, Type, What};
use newdark_mtl::mtl::Mtl;
use serde_json::{Value, json};

fn group(g: Group) -> &'static str {
    match g {
        Group::General => "general",
        Group::Layer => "layer",
        Group::Shader => "shader",
        Group::Pass => "pass",
    }
}

fn kind(t: Type) -> &'static str {
    match t {
        Type::Num { .. } => "number",
        Type::Flag => "flag",
        Type::Word(_) => "word",
        Type::Words(_) => "words",
        Type::Star => "star",
        Type::Picture => "picture",
        Type::Cube => "cube",
        Type::Pictures => "pictures",
        Type::Include => "include",
    }
}

fn argument(a: &Arg) -> Value {
    let mut v = json!({ "name": a.name, "kind": kind(a.kind), "optional": a.optional });
    match a.kind {
        Type::Num { int, low, high, step, .. } => {
            // through text: 0.05f32 is 0.05, not 0.05000000074505806
            let number = |x: f32| x.to_string().parse::<f64>().unwrap_or_default();
            (v["int"], v["low"], v["high"], v["step"]) = (json!(int), json!(number(low)), json!(number(high)), json!(number(step)));
        }
        Type::Word(list) | Type::Words(list) => v["words"] = json!(list),
        _ => {}
    }
    v
}

pub fn table() -> String {
    let params: Vec<Value> = PARAMS.iter()
        .map(|p| json!({ "key": p.key, "group": group(p.group), "args": p.args.iter().map(argument).collect::<Vec<_>>(), "new": p.new,
                         "default": p.default, "help": p.help, "note": p.note, "off": p.off, "many": p.many }))
        .collect();
    let presets: Vec<Value> = PRESETS.iter().map(|p| json!({ "name": p.name, "help": p.help })).collect();
    json!({ "params": params, "presets": presets }).to_string()
}

fn values(m: &Mtl) -> Value {
    json!({ "normal_map": m.normal_map, "specular_map": m.specular_map, "environment_map": m.environment_map, "env_map": m.env_map,
            "mission_env": m.mission_env, "normal": m.normal, "height": m.height, "specular": m.specular, "gloss": m.gloss,
            "environment": m.environment, "illumination": m.illumination, "diffuse": m.diffuse, "tile_factor": m.tile_factor,
            "force_opaque": m.force_opaque, "shader": m.shader, "layers": m.layers })
}

/// Everything about a text: its lines, what is wrong, and what each renderer reads.
pub fn read(text: &str, include: &mut dyn FnMut(&str) -> Option<String>, found: &mut dyn FnMut(&str, &str) -> bool) -> String {
    let (lines, raw) = (matdoc::scan(text), matdoc::split(text));
    let (hwtl, other) = (Mtl::parse_for(text, include, true), Mtl::parse_for(text, include, false));
    let problems: Vec<Value> = matdoc::check(text, &lines, &hwtl, &mut |name, t| found(name, kind(t))).into_iter()
        .map(|(line, what)| json!([if line == usize::MAX { -1 } else { line as i64 }, what])).collect();
    let out: Vec<Value> = lines.iter().zip(&raw)
        .map(|(l, r)| {
            let what = match l.what {
                What::Blank => "blank",
                What::Directive => "directive",
                What::Brace => "brace",
                What::Code => "code",
            };
            json!({ "text": r.trim_start_matches('\u{feff}').trim_end(), "what": what,
                    "param": l.param.and_then(|p| PARAMS.iter().position(|q| std::ptr::eq(p, q))),
                    "words": l.args.iter().map(|&a| matdoc::word_at(r, a)).collect::<Vec<_>>(), "bound": matdoc::bind(r, l),
                    "side": side_name(l.side), "live": l.live, "cond": l.cond, "pass": l.pass, "last": l.last })
        })
        .collect();
    json!({ "lines": out, "problems": problems, "mixed": matdoc::mixed(&lines), "hwtl": values(&hwtl), "other": values(&other) }).to_string()
}

fn side_name(s: Side) -> &'static str {
    match s {
        Side::All => "ALL",
        Side::Hwtl => "HWTL",
        Side::Other => "OTHER",
        Side::Never => "NEVER",
    }
}

fn side(name: &str) -> Result<Side, String> {
    [Side::All, Side::Hwtl, Side::Other].into_iter().find(|&s| side_name(s) == name).ok_or(format!("no part {name}"))
}

pub fn add(text: &str, param: usize, part: &str, pass: Option<usize>, name: &str) -> Result<(String, usize), String> {
    let p = PARAMS.get(param).ok_or("no such parameter")?;
    Ok(matdoc::add(text, p, side(part)?, pass, name))
}

pub fn start_word(param: usize, k: usize, name: &str) -> Result<String, String> {
    let p = PARAMS.get(param).filter(|p| k < p.args.len()).ok_or("no such argument")?;
    Ok(matdoc::start_word(p, k, name))
}

pub fn preset(text: &str, number: usize, name: &str) -> Result<String, String> {
    Ok(matdoc::apply(text, PRESETS.get(number).ok_or("no such preset")?, name))
}

#[pyo3::pymodule(name = "mtl")]
pub mod module {
    use newdark_mtl::matdoc;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyfunction]
    fn table() -> String {
        super::table()
    }

    /// read(text, include(name) -> str | None, found(name, kind) -> bool) -> JSON
    #[pyfunction]
    fn read(text: &str, include: &Bound<'_, PyAny>, found: &Bound<'_, PyAny>) -> PyResult<String> {
        // the first error of a callback is raised; until then the reading goes on without that file
        let error = std::cell::RefCell::new(None);
        let keep = |e: PyErr| {
            error.borrow_mut().get_or_insert(e);
        };
        let out = super::read(
            text,
            &mut |name| include.call1((name,)).and_then(|r| r.extract::<Option<String>>()).map_err(&keep).ok().flatten(),
            &mut |name, kind| found.call1((name, kind)).and_then(|r| r.extract::<bool>()).map_err(&keep).unwrap_or(false),
        );
        error.take().map_or(Ok(out), Err)
    }

    #[pyfunction]
    fn set_word(text: &str, line: usize, k: usize, value: Option<&str>, name: &str) -> String {
        matdoc::set_word(text, line, k, value, name)
    }

    #[pyfunction]
    fn set_args(text: &str, line: usize, args: Vec<String>) -> String {
        matdoc::set(text, line, &args)
    }

    #[pyfunction]
    fn add(text: &str, param: usize, part: &str, pass_line: Option<usize>, name: &str) -> PyResult<(String, usize)> {
        super::add(text, param, part, pass_line, name).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn remove(text: &str, first: usize, last: usize) -> String {
        matdoc::remove(text, first, last)
    }

    #[pyfunction]
    fn move_layer(text: &str, line: usize, up: bool) -> Option<String> {
        matdoc::move_layer(text, line, up)
    }

    #[pyfunction]
    fn split_renderers(text: &str) -> String {
        matdoc::split_renderers(text)
    }

    #[pyfunction]
    fn preset(text: &str, number: usize, name: &str) -> PyResult<String> {
        super::preset(text, number, name).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn start_word(param: usize, k: usize, name: &str) -> PyResult<String> {
        super::start_word(param, k, name).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn follow(text: &str, from: &str) -> String {
        matdoc::follow(text, from)
    }

    #[pyfunction]
    fn names(text: &str, stem: &str) -> bool {
        matdoc::names(text, stem)
    }
}
