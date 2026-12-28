"""EXPERIMENTAL: shows a material's .mtl text in Blender's viewport.

"Show in viewport" adds marked nodes (export_bin.PREVIEW) and a Material Output of its own, which becomes the active one.
The user's nodes and links stay as they are, and switching it off removes ours. The exporters look past them. What a
number means is the same as in material_import.py and Viewer2. Reference: docs/dev/material-files.md.
"""

import json
import os
import struct
import time

import bpy

from . import export_bin, export_run, gifread
from . import material_files as mf
from . import material_import as mi
from . import material_text as mt

MARK, BEFORE = export_bin.PREVIEW, export_bin.BEFORE
ON = "dark_mtl_preview"  # custom property of the material while its preview is on
BUILT, NO_NODES = "built", "no_nodes"  # properties of our output: what the nodes were made for; the material had none
NEXT = 0  # where tick() goes on
VERSION = 1  # of the groups: another add-on version makes new ones
COLOUR, FLOAT = "NodeSocketColor", "NodeSocketFloat"
WHITE = (1.0, 1.0, 1.0, 1.0)
GENERAL = [("Texture", COLOUR, WHITE), ("Texture alpha", FLOAT, 1.0), ("Alpha", FLOAT, 1.0), ("Opaque", FLOAT, 0.0),
           ("Alpha test", FLOAT, 0.0)]
HWTL, LAYERS, BALL = "NewDark HWTL", "NewDark layers", "NewDark mirror ball"
INPUTS = {
    HWTL: GENERAL + [
        ("Diffuse", FLOAT, 1.0), ("Diffuse factor", FLOAT, 1.0),
        ("Normal map", COLOUR, (0.5, 0.5, 1.0, 1.0)), ("Bumps", FLOAT, 0.0), ("Green down", FLOAT, 0.0),
        ("Specular map", COLOUR, WHITE), ("Specular map alpha", FLOAT, 1.0),
        ("Specular", FLOAT, 0.0), ("Specular factor", FLOAT, 0.0), ("Gloss", FLOAT, 0.0), ("Gloss factor", FLOAT, 0.0),
        ("Reflection", FLOAT, 0.0), ("Reflection factor", FLOAT, 0.0), ("Glow", FLOAT, 0.0), ("Glow factor", FLOAT, 0.0)],
    LAYERS: GENERAL + [
        ("Reflection picture", COLOUR, (0.0, 0.0, 0.0, 1.0)), ("Reflection", FLOAT, 0.0), ("Surroundings", FLOAT, 0.0),
        ("Glow picture", COLOUR, (0.0, 0.0, 0.0, 1.0)), ("Glow", FLOAT, 0.0)],
    BALL: [("Scale", FLOAT, 1.0)],
}


# --- the node groups ----------------------------------------------------------------------------

class Nodes:
    """Short calls to build the inside of a group."""

    def __init__(self, tree):
        self.tree, self.x = tree, 0

    def add(self, kind, **values):
        n = self.tree.nodes.new(kind)
        self.x += 180
        n.location = self.x, 0
        for k, v in values.items():
            setattr(n, k, v)
        return n

    def put(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, operation, *values):
        n = self.add("ShaderNodeMath", operation=operation)
        for v, s in zip(values, n.inputs):
            self.put(v, s)
        return n.outputs[0]

    def scaled(self, value, channel, factor):
        """value * lerp(1, channel, factor), as NewDark's texture factors work"""
        return self.math("MULTIPLY", value, self.math("ADD", self.math("SUBTRACT", 1.0, factor), self.math("MULTIPLY", channel, factor)))

    def mix(self, kind, factor, a, b):
        n = self.add("ShaderNodeMix", data_type="RGBA", blend_type=kind)
        for v, s in zip((factor, a, b), (n.inputs[0], n.inputs[6], n.inputs[7])):
            self.put(v, s)
        return n.outputs[2]


def surface(n, given, **values):
    """A Principled BSDF with the texture's alpha, in the group's output."""
    alpha = n.math("MAXIMUM", n.math("MULTIPLY", given["Alpha"], given["Texture alpha"]), given["Opaque"])
    tested = n.math("GREATER_THAN", alpha, 0.5)
    alpha = n.math("ADD", n.math("MULTIPLY", alpha, n.math("SUBTRACT", 1.0, given["Alpha test"])),
                   n.math("MULTIPLY", tested, given["Alpha test"]))
    bsdf = n.add("ShaderNodeBsdfPrincipled")
    for k, v in {**values, "Alpha": alpha}.items():
        n.put(v, bsdf.inputs[k.replace("_", " ")])
    return bsdf.outputs[0]


def hwtl(n, given):
    spec = n.add("ShaderNodeSeparateColor")
    n.put(given["Specular map"], spec.inputs[0])
    r, g, b = spec.outputs[:3]
    colour = n.mix("MIX", given["Diffuse factor"], WHITE, given["Texture"])
    grey = n.add("ShaderNodeCombineColor")
    for s in grey.inputs[:3]:
        n.put(given["Diffuse"], s)
    split, turned = n.add("ShaderNodeSeparateColor"), n.add("ShaderNodeCombineColor")
    n.put(given["Normal map"], split.inputs[0])
    green, down = split.outputs[1], given["Green down"]
    n.put(split.outputs[0], turned.inputs[0])
    n.put(split.outputs[2], turned.inputs[2])
    n.put(n.math("ADD", n.math("MULTIPLY", green, n.math("SUBTRACT", 1.0, down)),
                 n.math("MULTIPLY", n.math("SUBTRACT", 1.0, green), down)), turned.inputs[1])
    bumps = n.add("ShaderNodeNormalMap")
    n.put(given["Bumps"], bumps.inputs["Strength"])
    n.put(turned.outputs[0], bumps.inputs["Color"])
    glow = n.math("MULTIPLY", given["Glow"], n.math("POWER", n.scaled(1.0, given["Specular map alpha"], given["Glow factor"]), mf.GAMMA))
    colour = n.mix("MULTIPLY", 1.0, colour, grey.outputs[0])
    return surface(n, given, Base_Color=colour, Normal=bumps.outputs[0],
                   Roughness=n.math("SUBTRACT", 1.0, n.scaled(given["Gloss"], g, given["Gloss factor"])),
                   Specular_IOR_Level=n.scaled(given["Specular"], r, given["Specular factor"]),
                   Metallic=n.scaled(given["Reflection"], b, given["Reflection factor"]),
                   Emission_Color=colour, Emission_Strength=glow)


def layers(n, given):
    """Reflection and glow are added to the surface, as Viewer2 does. Without a picture: Blender's surroundings."""
    def strong(picture, strength):
        grey = n.add("ShaderNodeCombineColor")
        for s in grey.inputs[:3]:
            n.put(strength, s)
        return n.mix("MULTIPLY", 1.0, given[picture], grey.outputs[0])
    return surface(n, given, Base_Color=given["Texture"], Specular_IOR_Level=0.0,
                   Roughness=n.math("SUBTRACT", 1.0, n.math("MULTIPLY", given["Surroundings"], 0.9)),
                   Metallic=n.math("MULTIPLY", given["Surroundings"], given["Reflection"]),
                   Emission_Color=n.mix("ADD", 1.0, strong("Reflection picture", given["Reflection"]), strong("Glow picture", given["Glow"])),
                   Emission_Strength=1.0)


def ball(n, given):
    """Where a picture of a mirrored ball, seen from the eye, shows what this point reflects. As in Viewer2."""
    coords = n.add("ShaderNodeTexCoord")
    camera = n.add("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="WORLD", convert_to="CAMERA")
    n.put(coords.outputs["Reflection"], camera.inputs[0])
    r = n.add("ShaderNodeSeparateXYZ")
    n.put(camera.outputs[0], r.inputs[0])
    x, y, z = r.outputs[0], r.outputs[1], n.math("SUBTRACT", 1.0, r.outputs[2])  # Blender's camera looks along +Z here
    long = n.math("SQRT", n.math("ADD", n.math("ADD", n.math("MULTIPLY", x, x), n.math("MULTIPLY", y, y)), n.math("MULTIPLY", z, z)))
    by = n.math("DIVIDE", given["Scale"], n.math("MULTIPLY", 2.0, n.math("MAXIMUM", long, 1e-4)))
    out = n.add("ShaderNodeCombineXYZ")
    for v, s in zip((x, y), out.inputs):
        n.put(n.math("MULTIPLY_ADD", v, by, 0.5), s)
    return out.outputs[0]


def group(name):
    """The node group of this name, made if this .blend has none."""
    for tree in bpy.data.node_groups:
        if tree.get(MARK) == VERSION and tree.name.startswith(name) and not tree.library:
            return tree
    tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
    tree[MARK] = VERSION
    for label, kind, default in INPUTS[name]:
        tree.interface.new_socket(label, in_out="INPUT", socket_type=kind).default_value = default
    tree.interface.new_socket("Vector" if name == BALL else "Shader", in_out="OUTPUT",
                              socket_type="NodeSocketVector" if name == BALL else "NodeSocketShader")
    n = Nodes(tree)
    start = n.add("NodeGroupInput")
    out = {HWTL: hwtl, LAYERS: layers, BALL: ball}[name](n, {s.name: s for s in start.outputs if s.name})
    tree.links.new(out, n.add("NodeGroupOutput").inputs[0])
    return tree


# --- pictures -----------------------------------------------------------------------------------

def picture(path, space):
    """An image of this file for our nodes, None: Blender cannot show it. A map's alpha is a value, a texture's cuts out."""
    alpha = "STRAIGHT" if space == "sRGB" else "CHANNEL_PACKED"
    here = os.path.normcase(os.path.realpath(path))
    try:
        if path.lower().endswith(".gif"):
            return mi.gif_image(path, space)
        img = next((i for i in bpy.data.images if i.source == "FILE" and not i.packed_file and not i.library and i.filepath
                    and i.colorspace_settings.name == space and i.alpha_mode == alpha and mf.file_of(i) == here), None)
        if img is None:
            if max(mi.side_lengths(path)) > mf.MAX_SIZE:
                return None
            img = bpy.data.images.load(path)
            img.colorspace_settings.name, img.alpha_mode = space, alpha
        elif not img.is_dirty and img.get(MARK) not in (None, os.path.getmtime(path)):
            img.reload()  # an export has written the map again
        img[MARK] = os.path.getmtime(path)
        return img if img.size[0] else None
    except (OSError, struct.error, RuntimeError, gifread.Broken):
        return None


def wanted(m, text):
    """(group, values of its inputs, {input: (file, colour space)}, tiles, clamp, scale of a mirror ball) from the text."""
    rules, seen = mt.rules(), mt.read(m, text)
    v = seen["other" if text.dark_mtl.part == "OTHER" else "hwtl"]
    side = "OTHER" if text.dark_mtl.part == "OTHER" else "HWTL"
    lines = {}  # parameter: the words of the last line that this renderer reads
    for line in seen["lines"]:
        if line["param"] is not None and line["live"] and line["pass"] is None and line["side"] in ("ALL", side):
            lines[rules.TABLE["params"][line["param"]]["key"]] = line["words"]

    def on(key):
        return key in lines and lines[key][:1] != ["0"]

    def number(word):
        return mi.number(word) or 0.0
    shader = export_bin._surface_shader(m)
    alpha = shader.inputs["Alpha"].default_value if shader and "Alpha" in shader.inputs else number(str(m.get("TRANSP", 1.0)))
    values = {"Opaque": float(v["force_opaque"]), "Alpha test": float(on("force_alpha_key")),
              "Alpha": alpha or 1.0}  # 0 is fully visible in a .bin
    files, scale = {}, 1.0

    def file(socket, word, space):
        path = seen["files"].get(word) or (mt.picture(m, text, word) if word else None)
        if path and os.path.isfile(path):
            files[socket] = path, space
        return socket in files
    if v["shader"]:
        kind = HWTL
        for name, key in (("Diffuse", "diffuse"), ("Specular", "specular"), ("Gloss", "gloss"), ("Reflection", "environment"),
                          ("Glow", "illumination")):
            values[name], values[name + " factor"] = v[key][:2]
        if "shader environment" not in lines:
            values["Reflection"], values["Reflection factor"] = v["specular"][2], 0.0
        green = mi.GREEN.search(text.as_string())
        values["Green down"] = float(bool(green and green[1] == "bottom"))
        values["Bumps"] = v["normal"] if v["normal_map"] and file("Normal map", v["normal_map"], "Non-Color") else 0.0
        if v["specular_map"]:
            file("Specular map", v["specular_map"], "Non-Color")
    else:
        kind = LAYERS
        if v["env_map"]:
            values["Reflection"], scale, word = v["env_map"]
            values["Surroundings"] = float(not (word and file("Reflection picture", word, "sRGB")))
        if len(lines.get("illum_map", ())) == 2:
            strength, word = lines["illum_map"]
            values["Glow"] = number(strength) if file("Glow picture", word, "sRGB") else 0.0
    tiles = [-1.0 / f if f < 0 else f or 1.0 for f in v["tile_factor"]]
    return kind, values, files, tiles, on("uv_clamp"), scale


# --- the nodes in the material ------------------------------------------------------------------

def is_on(m):
    return bool(m.get(ON))


def ours(m):
    return [n for n in m.node_tree.nodes if MARK in n] if m.node_tree else []


def output(m):
    return next((n for n in ours(m) if n.bl_idname == "ShaderNodeOutputMaterial"), None)


def hidden_in(m):
    """Render engines in which an output of the user wins, because it is made for that engine."""
    own = output(m)
    return [name for name, target in (("EEVEE", "EEVEE"), ("Cycles", "CYCLES"))
            if own and m.node_tree.get_output_node(target) != own]


def clear(m):
    """Removes our nodes; the output of before is active again."""
    out = output(m)
    if out is None:
        return
    nodes, no_nodes, shown = m.node_tree.nodes, out.get(NO_NODES), m.node_tree.get_output_node("ALL") == out
    for n in ours(m):
        nodes.remove(n)
    for n in [n for n in nodes if BEFORE in n]:
        del n[BEFORE]
        if shown:  # else the user has chosen another output meanwhile
            n.is_active_output = True
    if no_nodes:
        m.use_nodes = False
    for tree in [t for t in bpy.data.node_groups if t.get(MARK) and not t.users and not t.library]:
        bpy.data.node_groups.remove(tree)


def build(m, kind, files, clamp):
    out = output(m)
    active_now, no_nodes = (m.node_tree.get_output_node("ALL") == out, out.get(NO_NODES, False)) if out else (True, False)
    if out is None:
        no_nodes = not m.use_nodes
        if no_nodes:  # Blender 4.5: the exporters read such a material without nodes, and must go on to
            fresh = m.node_tree is None
            m.use_nodes = True
            if fresh:
                m.node_tree.nodes.clear()
        active = m.node_tree.get_output_node("ALL")
        if active:
            active[BEFORE] = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    for n in ours(m):
        nodes.remove(n)
    base = export_bin._base_image(m, mt.SAME_IMAGE)
    shader = export_bin._surface_shader(m) if base else None
    tex = shader.inputs["Base Color"].links[0].from_node if base else None
    top = min((n.location.y - max(n.height, 300) for n in nodes), default=0) - 200
    frame = nodes.new("NodeFrame")
    frame.label, frame[MARK] = "Preview of the .mtl text (Material > Dark BIN)", True

    def add(kind, x, y, **values):
        n = nodes.new(kind)
        n.parent, n[MARK] = frame, True
        n.location = x, top + y
        for k, v in values.items():
            setattr(n, k, v)
        return n
    place = add("ShaderNodeMapping", -900, 0)
    where = mf.source(tex.inputs["Vector"]) if tex else None
    links.new(where or add("ShaderNodeTexCoord", -1100, 0).outputs["UV"], place.inputs["Vector"])
    shown = add("ShaderNodeGroup", -100, 0, node_tree=group(kind), width=220)
    pictures = {"Texture": base, **{k: picture(*f) for k, f in files.items()}}
    for i, (socket, img) in enumerate(pictures.items()):
        if img is None:
            continue
        n = add("ShaderNodeTexImage", -500, -300 * i, image=img, extension="EXTEND" if clamp else "REPEAT")
        n.name = f"{MARK} {socket}"
        if socket == "Reflection picture":
            mirror = add("ShaderNodeGroup", -720, -300 * i, node_tree=group(BALL))
            mirror.name = f"{MARK} ball"
            links.new(mirror.outputs[0], n.inputs["Vector"])
        else:
            links.new(place.outputs[0], n.inputs["Vector"])
        links.new(n.outputs["Color"], shown.inputs[socket])
        if socket in ("Texture", "Specular map"):
            links.new(n.outputs["Alpha"], shown.inputs[socket + " alpha"])
    place.name, shown.name = f"{MARK} place", f"{MARK} group"
    others = [n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    chosen = m.node_tree.get_output_node("ALL")
    out = add("ShaderNodeOutputMaterial", 200, 0)
    out[NO_NODES] = no_nodes
    for n in (*others, out):  # one of them. An output that the user has made active since stays it
        n.is_active_output = n == (out if active_now else chosen)
    links.new(shown.outputs[0], out.inputs["Surface"])


def put(socket, value):
    """Only a real change: every write makes Blender draw and evaluate again."""
    old = socket.default_value
    if any(abs(a - b) > 1e-6 for a, b in (zip(old, value) if hasattr(old, "__len__") else [(old, value)])):
        socket.default_value = value


def sync(m):
    """Makes the preview show the text; without a text, or switched off, removes it. Writes nothing if nothing changed."""
    if m.library or not m.is_editable:
        return
    text = mt.of(m)
    if not is_on(m) or text is None or mt.rules() is None:
        clear(m)
        if ON in m:
            del m[ON]
        return
    kind, values, files, tiles, clamp, scale = wanted(m, text)
    base = export_bin._base_image(m, mt.SAME_IMAGE)
    needs = json.dumps([VERSION, kind, clamp, base.name if base else "",
                        {k: (*f, os.path.getmtime(f[0])) for k, f in files.items()}])
    out = output(m)
    nodes = m.node_tree.nodes if m.node_tree else {}
    if out is None or out.get(BUILT) != needs or any(f"{MARK} {k}" not in nodes for k in ("place", "group")):
        build(m, kind, files, clamp)
        out, nodes = output(m), m.node_tree.nodes
        out[BUILT] = needs
        if not base:
            shader = export_bin._surface_shader(m)
            colour = shader.inputs.get("Base Color") if shader else None
            nodes[f"{MARK} group"].inputs["Texture"].default_value = colour.default_value if colour else m.diffuse_color
    shown = nodes[f"{MARK} group"].inputs
    for k, v in values.items():
        put(shown[k], v)
    put(nodes[f"{MARK} place"].inputs["Scale"], (*tiles, 1.0))
    if f"{MARK} ball" in nodes:
        put(nodes[f"{MARK} ball"].inputs["Scale"], scale)


def changed(text):
    """After an edit of the text: all previews of it."""
    for m in bpy.data.materials:
        if is_on(m) and mt.of(m) == text:
            sync(m)


def switch(m, on):
    if on:
        m[ON] = True
    elif ON in m:
        del m[ON]
    sync(m)
    screen = bpy.context.screen
    views = [a.spaces.active for a in screen.areas if a.type == "VIEW_3D"] if screen and on else []
    if views and not any(v.shading.type in ("MATERIAL", "RENDERED") for v in views):
        views[0].shading.type = "MATERIAL"  # Solid shows no nodes


def tick():
    """Follows what is typed in the Text Editor, and maps that an export has just written. All other edits call changed()."""
    global NEXT
    if export_run.RUN or bpy.app.is_job_running("RENDER"):
        return 0.5
    end = time.perf_counter() + 0.01  # with very many previews: the others next time
    names = [m.name for m in bpy.data.materials if is_on(m) and not m.library]
    names = names[NEXT % len(names):] + names[:NEXT % len(names)] if names else []
    for name in names:
        NEXT += 1
        try:
            sync(bpy.data.materials[name])
        except Exception as e:  # a timer that raises is gone for the session, and one material must not stop the others
            print(f"[dark_bin] preview of {name}: {type(e).__name__}: {e}")
        if time.perf_counter() > end:
            break
    return 0.5


def register():
    if not bpy.app.background:
        bpy.app.timers.register(tick, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
