"""Moving parts: which axis of a part the .bin turns or slides it on.

    blender -b --factory-startup --python-exit-code 1 --python tests/blender/test_joints.py

The .bin moves a part on the X axis of the part's own frame. The export takes the axis the limit constraint
names (X, Y or Z) and turns the frame, not the geometry. Needs no darkbsp beyond what core/python has.
"""
import math
import os
import sys
import tempfile

import bpy
import mathutils as mu

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "addon"), os.path.join(REPO, "core", "python")]
import dark_bin  # noqa: E402
from dark_bin import binreader, export_bin  # noqa: E402

dark_bin.register()
out = tempfile.mkdtemp(prefix="dark_bin_joints_")
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def quad(name, corners, parent=None, location=(0, 0, 0), turn=(0, 0, 0)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], [list(range(len(corners)))])
    mesh.uv_layers.new()
    mesh.materials.append(bpy.data.materials.get("stone") or bpy.data.materials.new("stone"))
    o = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(o)
    o.parent, o.location, o.rotation_euler = parent, location, turn
    return o


def scene(door="door", turn=(0, 0, 0)):
    """A main object, a door on it with a knob and a vhot."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    main = quad("main", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    leaf = quad(door, [(0, 0, 0), (0, 2, 0), (0, 2, 3), (0, 0, 3)], main, (1, 0.5, 0), turn)
    knob = quad("knob", [(0.1, 1.5, 1.0), (0.1, 1.7, 1.0), (0.1, 1.7, 1.2)], leaf)
    empty = bpy.data.objects.new("vhot1", None)
    bpy.context.scene.collection.objects.link(empty)
    empty.parent, empty.location = leaf, (0.2, 0.4, 0.6)
    bpy.context.view_layer.update()
    return main, leaf, knob, empty


def limit(o, kind="LIMIT_ROTATION", tick="", **values):
    """tick: the axes whose boxes are ticked, such as "z"."""
    c = o.constraints.new(kind)
    c.owner_space = "LOCAL"
    for axis in tick:
        for flag in ((f"use_limit_{axis}",) if kind == "LIMIT_ROTATION" else (f"use_min_{axis}", f"use_max_{axis}")):
            setattr(c, flag, True)
    for key, value in values.items():
        setattr(c, key, value)
    return c


def export(sorting="none"):
    path = os.path.join(out, "model.bin")
    if os.path.exists(path):
        os.remove(path)
    try:
        bpy.ops.export_scene.dark_bin(filepath=path, sorting=sorting, use_origin="World", copy_textures=False,
                                      mtl_files=False)
    except RuntimeError as e:
        print(e)
        return None
    with open(path, "rb") as f:
        return binreader.read_bin(f.read())


def parts(m):
    """{name: {sub, frame (4x4 into the model), verts, vhots (in the model)}} of a read .bin."""
    subs = m["subobjects"]
    names = [s["name"].split(b"\0")[0].decode() for s in subs]
    parent = {}
    for i, s in enumerate(subs):
        child = s["child"]
        while child != -1:
            parent[child] = i
            child = subs[child]["next"]
    frames = {}

    def frame(i):
        if i not in frames:
            x = subs[i]["xform"]
            local = mu.Matrix(((x[0], x[3], x[6], x[9]), (x[1], x[4], x[7], x[10]), (x[2], x[5], x[8], x[11]), (0, 0, 0, 1)))
            frames[i] = frame(parent[i]) @ local if i in parent else mu.Matrix.Identity(4)
        return frames[i]

    return {names[i]: {"sub": s, "frame": frame(i),
                       "verts": [frame(i) @ mu.Vector(v) for v in m["vertices"][s["point_start"]:][:s["point_num"]]],
                       "vhots": [frame(i) @ mu.Vector(v[1:]) for v in m["vhots"][s["vhot_start"]:][:s["vhot_num"]]]}
            for i, s in enumerate(subs)}


def same_points(got, want):
    return all(any((mu.Vector(w) - g).length < 1e-5 for g in got) for w in want)


def world(o):
    return [o.matrix_world @ v.co for v in o.data.vertices]


def x_axis(part):
    return part["frame"].to_3x3().col[0]


def panel(level, word):
    return [m["text"] for m in export_bin.LAST_REPORT["messages"] if m["level"] == level and word in m["text"]]


def check_geometry(p, leaf, knob, empty, what):
    check(same_points(p["door"]["verts"], world(leaf)) and same_points(p["knob"]["verts"], world(knob))
          and same_points(p["door"]["vhots"], [empty.matrix_world.translation]),
          f"{what}: door, knob and vhot are where they are in Blender")


def check_axes():
    for axis, column in (("x", 0), ("y", 1), ("z", 2)):
        for turn in ((0, 0, 0), (0.3, -0.4, 1.1)):
            main, leaf, knob, empty = scene(turn=turn)
            limit(leaf, tick=axis, **{f"min_{axis}": -0.5, f"max_{axis}": 1.5})
            p = parts(export())
            sub, want = p["door"]["sub"], leaf.matrix_world.to_3x3().col[column]
            check(sub["type"] == 1 and abs(sub["min"] + 0.5) < 1e-6 and abs(sub["max"] - 1.5) < 1e-6
                  and (x_axis(p["door"]) - want).length < 1e-5,
                  f"rotation limited on {axis}, part turned {turn}: {sub['type']} {sub['min']:.2f}..{sub['max']:.2f},"
                  f" axis {tuple(round(c, 3) for c in x_axis(p['door']))}")
            check_geometry(p, leaf, knob, empty, f"axis {axis}")
            check(p["knob"]["sub"]["max"] == 0, "the knob without a limit does not move by itself")
    info = panel("INFO", "door")
    check(len(info) == 1 and "Z axis" in info[0] and "-29° to 86°" in info[0], f"the report says how it moves: {info}")

    main, leaf, knob, empty = scene()
    limit(leaf, "LIMIT_LOCATION", tick="y", min_y=0.0, max_y=0.5)
    p = parts(export())
    sub = p["door"]["sub"]
    check(sub["type"] == 2 and sub["max"] == 0.5 and (x_axis(p["door"]) - mu.Vector((0, 1, 0))).length < 1e-5,
          f"location limited on y: a slide along the part's Y ({sub['type']}, {sub['max']})")
    check_geometry(p, leaf, knob, empty, "slide")
    check(any("slides" in t and "Y axis" in t for t in panel("INFO", "door")), "the report says it slides")

    main, leaf, knob, empty = scene(turn=(0.3, -0.4, 1.1))
    limit(leaf, tick="z", min_z=0.0, max_z=1.0)
    p = parts(export("tree"))
    check((x_axis(p["door"]) - leaf.matrix_world.to_3x3().col[2]).length < 1e-5, "with the tree: the same axis")
    check_geometry(p, leaf, knob, empty, "with the tree")


def check_choice():
    main, leaf, *_ = scene()
    limit(leaf, tick="xyz", min_z=0.0, max_z=1.0)  # X and Y locked by ticking them
    p = parts(export())
    check(abs(x_axis(p["door"]).z) > 0.99 and p["door"]["sub"]["max"] == 1.0 and not panel("WARNING", "door"),
          "locked axes do not count: Z moves")

    main, leaf, *_ = scene()
    limit(leaf, tick="xz", min_x=0.0, max_x=0.5, min_z=0.0, max_z=1.0)
    p = parts(export())
    check(abs(x_axis(p["door"]).x) > 0.99 and p["door"]["sub"]["max"] == 0.5
          and any("only X" in t for t in panel("WARNING", "door")),
          f"two axes with a range: X, and a warning {panel('WARNING', 'door')}")

    main, leaf, *_ = scene()
    limit(leaf, min_x=0.0, max_x=1.0)  # as the importer writes it: values, no box ticked
    p = parts(export())
    check(abs(x_axis(p["door"]).x) > 0.99 and p["door"]["sub"]["max"] == 1.0 and not panel("WARNING", "door"),
          "no box ticked: the X values, as before")

    main, leaf, *_ = scene()
    limit(leaf, min_z=0.0, max_z=1.0)  # typed in, box not ticked
    export()
    check(any("never moves" in t for t in panel("WARNING", "door")), f"an unticked range: {panel('WARNING', 'door')}")

    scene(door="@s01door")
    export()
    check(any("never moves" in t for t in panel("WARNING", "@s01door")), "a part with a joint number and no limit")
    scene(door="shelf")
    export()
    check(not panel("WARNING", "shelf") and panel("INFO", "shelf"), "a part that is only grouped: no warning")


def check_round_trip():
    main, leaf, knob, empty = scene()
    limit(leaf, tick="z", min_z=0.0, max_z=1.0)
    first = parts(export())
    path = os.path.join(out, "model.bin")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.dark_bin(filepath=path)
    second = parts(export())
    check(second["door"]["sub"]["max"] == first["door"]["sub"]["max"]
          and (x_axis(second["door"]) - x_axis(first["door"])).length < 1e-5
          and same_points(second["door"]["verts"], first["door"]["verts"])
          and same_points(second["knob"]["verts"], first["knob"]["verts"]), "imported and exported again: the same joint")


for step in (check_axes, check_choice, check_round_trip):
    step()
print(f"{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
