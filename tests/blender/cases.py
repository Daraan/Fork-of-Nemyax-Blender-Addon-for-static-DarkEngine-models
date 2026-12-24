"""Export cases shared by capture_fixtures.py and test_regression.py (run inside Blender)."""

import glob
import os

import bpy

import load_model

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(REPO, "tests", "models")
FIXTURES_DIR = os.path.join(REPO, "tests", "fixtures")
SORTINGS = ("vgs", "none", "bsp")
# The exporter's UI defaults, except export_filter: "all" because each case empties the scene.
OPTIONS = {"clear": True, "bright": True, "use_origin": "Center", "export_filter": "all",
           "node_texture": True}

# Real model: one small tree from DTrees292.blend (leaves + trunk LODs of tree "3b").
DTREES_KEEP = {"3bLeavesLod2", "3bTrunkLod"}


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


def cases():
    """[(name, setup)]: setup() builds the scene to export."""
    result = []
    for path in sorted(glob.glob(os.path.join(MODELS_DIR, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        result.append((name, lambda p=path: load_model.build_scene(p)))
    result.append(("dtrees_3b_lod", _dtrees))
    return result


def options(sorting):
    return dict(OPTIONS, sorting=sorting)
