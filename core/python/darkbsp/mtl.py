"""NewDark material files (.mtl): the rules of the material builder, shared with Viewer2 (Rust crate newdark-mtl).

A .mtl is a text. `read` says what its lines mean and what is wrong with them; the other functions take the text and
return it with one edit, and leave every byte alone that the edit does not touch. Lines, arguments and parameters are
numbers: a line's place in the text, an argument's place in `TABLE["params"][n]["args"]`.
Native core only: importing this module raises ImportError without it.
"""

import json

from . import _native

if not hasattr(_native, "mtl"):  # the stub (None), or a core from before the builder
    raise ImportError("darkbsp.mtl needs the native core, version with material files")

from_native = _native.mtl
TABLE = json.loads(from_native.table())
PARTS = ("ALL", "HWTL", "OTHER")

set_word = from_native.set_word  # (text, line, argument, value or None, name) -> text
set_args = from_native.set_args  # (text, line, all words) -> text
add = from_native.add  # (text, parameter, part, line of the render_pass or None, name) -> (text, line)
remove = from_native.remove  # (text, first line, last line) -> text
move_layer = from_native.move_layer  # (text, line, up) -> text, None: nothing to change places with
split_renderers = from_native.split_renderers  # text -> text
preset = from_native.preset  # (text, number in TABLE["presets"], name) -> text
start_word = from_native.start_word  # (parameter, argument, name) -> the word of a new line
follow = from_native.follow  # (text, text made from nodes) -> text with those `shader` values, the rest as it was
names = from_native.names  # (text, file name without extension) -> does a line name this file


def read(text, include=lambda name: None, found=lambda name, kind: True):
    """{"lines", "problems", "mixed", "hwtl", "other"}. include(name) gives the text of a file that the .mtl includes,
    found(name, kind) says whether there is a picture ("picture", "cube", "pictures") or file ("include") of this name.
    A problem is [line, text], line -1: the whole file. "hwtl" and "other": the values each renderer reads."""
    return json.loads(from_native.read(text, include, found))
