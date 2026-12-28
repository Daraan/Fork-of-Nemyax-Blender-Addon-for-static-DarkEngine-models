"""Export cases shared by capture_fixtures.py and test_regression.py (run inside Blender)."""

import glob
import gzip
import json
import os

import bpy

import load_model

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(REPO, "tests", "models")
FIXTURES_DIR = os.path.join(REPO, "tests", "fixtures")
SORTINGS = ("vgs", "none", "bsp")
# The exporter's UI defaults, except export_filter: "all" because each case empties the scene.
# fix_zero_normals off: the fixtures keep main's -0.0 normal bytes (writer.FIX_ZERO_NORMALS);
# vertex_normals on: they keep main's light normals (the vertex normal, no material shader)
OPTIONS = {"clear": True, "bright": True, "use_origin": "Center", "export_filter": "all",
           "node_texture": True, "fix_zero_normals": False, "vertex_normals": True}

# Cases using the WIP branch features, which the main exporter does not have: their fixtures
# come from this repo's exporter (capture_features.py), not from main_fixed (capture_fixtures.py).
FEATURE_CASES = {"features", "features_off"}
FEATURES_OFF = {"double_sided": False, "bright_faces": False, "custom_props": False}

# Real model: one small tree from DTrees292.blend (leaves + trunk LODs of tree "3b").
DTREES_KEEP = {"3bLeavesLod2", "3bTrunkLod"}


def joint_default(ir):
    """The IR with joint 0 for every child whose name has no number. The fixtures are main's
    output, which writes -1 there; the exporter writes 0 (user, 2026-12-25). Root unchanged."""
    ir = json.loads(json.dumps(ir))
    for s in ir["subobjects"]:
        if s["parent"] is not None and s["joint"] == -1:
            s["joint"] = 0
    return ir


def stored_ir(key):
    with gzip.open(os.path.join(FIXTURES_DIR, "ir", key + ".json.gz"), "rb") as g:
        return json.loads(g.read())


def fixture_bin(key, writer):
    """Expected bytes of fixture `key`: rebuilt by `writer` from the stored IR with joint_default.
    test_regression's plain-Python run checks that the stored IR gives the fixture bytes."""
    return writer.build_bin(joint_default(stored_ir(key)))


def _json(name):
    return os.path.join(MODELS_DIR, name + ".json")


def _dtrees():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(MODELS_DIR, "DTrees292.blend"))
    for o in list(bpy.data.objects):
        if o.name not in DTREES_KEEP:
            bpy.data.objects.remove(o)
    # Two materials have no node tree in 4.5 (main's exporter crashes on that); 5.x converts
    # them on load. Give them the default Principled tree so both versions see the same input.
    for m in bpy.data.materials:
        if m.node_tree is None:
            m.use_nodes = True


def _mixed_vgroups():
    """mixed.json plus vertex groups, so the "vgs" sort has something to sort by.
    Expected order: floor (a_floor), panes (b_glass), cube top (c_top), other cube faces."""
    (obj,) = load_model.build_scene(_json("mixed"))
    for name, verts in [("a_floor", range(0, 16)), ("b_glass", range(24, 32)),
                        ("c_top", range(20, 24))]:
        obj.vertex_groups.new(name=name).add(list(verts), 1.0, "REPLACE")


def _subobjects_joints():
    """subobjects.json with children named the @sNN<name> way (joint ids from the name)."""
    objs = load_model.build_scene(_json("subobjects"))
    for i, o in enumerate(objs[1:], start=1):
        o.name = f"@s{7 - i:02d}{o.name}"  # reversed numbers, so id order != name order


def _subobjects_moved():
    """subobjects.json with the root moved off the world origin (for the origin options)."""
    objs = load_model.build_scene(_json("subobjects"))
    objs[0].location = (1.0, 2.0, 0.5)
    bpy.context.view_layer.update()


def cases():
    """[(name, setup, option overrides)]: setup() builds the scene to export."""
    result = []
    for path in sorted(glob.glob(os.path.join(MODELS_DIR, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        result.append((name, lambda p=path: load_model.build_scene(p), {}))
    result += [
        ("dtrees_3b_lod", _dtrees, {}),
        ("mixed_vgroups", _mixed_vgroups, {}),
        ("subobjects_joints", _subobjects_joints, {}),
        ("subobjects_world", _subobjects_moved, {"use_origin": "World"}),
        ("subobjects_custom", _subobjects_moved, {"use_origin": "Custom"}),
        ("features_off", lambda: load_model.build_scene(_json("features")), FEATURES_OFF),
    ]
    return result


def options(sorting, overrides=None):
    return dict(OPTIONS, sorting=sorting, **(overrides or {}))
