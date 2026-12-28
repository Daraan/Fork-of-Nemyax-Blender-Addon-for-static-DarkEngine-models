"""darkbsp.mtl: the material builder's rules through the native core (core/crates/newdark-mtl, also Viewer2's).

    python tests/wrapper/test_mtl.py        # needs core/build_wheel.sh

The rules have their own tests in Rust. This one covers the way to Python: names, numbers, callbacks, errors.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "core", "python"))
from darkbsp import mtl  # noqa: E402

PARAMS = mtl.TABLE["params"]
KEY = {(p["key"], p["group"] == "pass"): i for i, p in enumerate(PARAMS)}

# the table: every kind has what a control needs, and numbers arrive as written
kinds = {a["kind"] for p in PARAMS for a in p["args"]}
assert kinds == {"number", "flag", "word", "words", "star", "picture", "cube", "pictures", "include"}, kinds
assert all({"int", "low", "high", "step"} <= a.keys() for p in PARAMS for a in p["args"] if a["kind"] == "number")
assert all(a["words"] for p in PARAMS for a in p["args"] if a["kind"] in ("word", "words"))
assert PARAMS[KEY["shader gloss", False]]["args"][0]["step"] == 0.05
assert [p["name"] for p in mtl.TABLE["presets"]] == ["bumps and highlights", "reflecting metal", "glow"]

# each parameter: added, read back, removed again
for (key, inside), number in KEY.items():
    base = "render_pass\n{\n}\n" if inside else "# mine\n"
    text, line = mtl.add(base, number, "ALL", 0 if inside else None, "obj/txt16/a")
    row = mtl.read(text)["lines"][line]
    assert (row["param"], row["pass"]) == (number, 0 if inside else None), (key, row)
    if key != "shader map normal":  # that one brings its strength along
        assert mtl.remove(text, line, row["last"]) == base, key

# the parts, values for both renderers, problems with their line
text = "é # no comment sign first\r\n.ifdef HWTL\r\nshader gloss 0.6 0 ; keep\r\n.else\r\nenv_map 0.3 1 *\r\n.endif\r\n"
seen = mtl.read(text)
assert [x["side"] for x in seen["lines"]] == ["ALL", "HWTL", "HWTL", "OTHER", "OTHER", "ALL"]
assert seen["problems"][0][0] == 0 and "unknown" in seen["problems"][0][1]
assert abs(seen["hwtl"]["gloss"][0] - 0.6) < 1e-6 and seen["hwtl"]["env_map"] is None and not seen["mixed"]
assert seen["other"]["env_map"][2] is None and seen["other"]["mission_env"]
star = seen["lines"][4]
assert star["words"] == ["0.3", "1", "*"] and star["bound"] == [0, 1, 2, None]
assert mtl.set_word(text, 2, 0, "0.25", "a") == text.replace("gloss 0.6", "gloss 0.25")
assert mtl.set_word(text, 4, 2, None, "a") == text.replace(" *", "")

# callbacks: include, found; an error in one is not swallowed
asked = []
seen = mtl.read("include more.inc\nshader map normal x/gone\n", lambda n: "shader normal 0.5\n" if n == "more.inc" else None,
                lambda n, kind: asked.append((n, kind)) or kind == "include")
assert seen["hwtl"]["normal"] == 0.5 and asked == [("more.inc", "include"), ("x/gone", "picture")]
assert seen["problems"] == [[1, "x/gone: no file of this name found"]], seen["problems"]
for bad in (lambda: mtl.read("include a\n", lambda n: 1 / 0), lambda: mtl.add("", 9999, "ALL", None, "a"), lambda: mtl.add("", 0, "x", None, "a"),
            lambda: mtl.preset("", 9, "a"), lambda: mtl.start_word(0, 9, "a")):
    try:
        bad()
    except (ZeroDivisionError, ValueError):
        continue
    raise AssertionError("no error")

# the whole texts: presets, the split, order of layers, lists, names
glow = mtl.preset("", 2, "obj/txt16/rune")
assert "shader illumination 1 1" in glow and "illum_map 1 obj/txt16/rune_glow" in glow and mtl.names(glow, "RUNE_S")
mixed = "env_map 0.3 1 a\nshader gloss 1 0\n"
assert mtl.read(mixed)["mixed"] and not mtl.read(mtl.split_renderers(mixed))["mixed"]
assert mtl.move_layer("env_map 1 1 a\nillum_map 1 b\n", 1, True) == "illum_map 1 b\nenv_map 1 1 a\n"
assert mtl.move_layer("env_map 1 1 a\n", 0, True) is None
assert mtl.follow("shader gloss 1 0 ; c\nenv_map 1 1 *\n", "shader gloss 0.5 0\n") == "shader gloss 0.5 0 ; c\nenv_map 1 1 *\n"
assert mtl.set_args("ani_mode WRAP\n", 0, ["WRAP", "REVERSE"]) == "ani_mode WRAP REVERSE\n"
assert mtl.set_word("x", 99, 0, "1", "a") == "x" and mtl.remove("x", 5, 9) == "x"
print("all checks passed")
