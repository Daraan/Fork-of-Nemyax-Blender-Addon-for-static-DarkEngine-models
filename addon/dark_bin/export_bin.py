"""Blender side of the exporter: scene -> intermediate model (docs/model_ir.md).

The scene handling, the legacy face sorts ("vgs" by vertex group, "bsp" with bisect_plane) and
every value read from Blender come from main's exporter (io_scene_dark_bin.py 0.5.7), with the
fixes listed in tests/fixtures/README.md. The bytes are written by the bpy-free writer.py.
"""

import math
import os
import re
import time
import traceback

import bmesh
import bpy
import mathutils as mu
import numpy as np

from . import binreader, bsp_adapter, merge_faces, writer

# Joints have to be named @_##Name the second character
re_joint = re.compile(r"@\D*(?P<number>\d+)(?P<name>.*)", re.IGNORECASE)


def name_key(obj):
    """Sort key: @s04bb sorts by bb (after its joint number); a name like @door without a number as it is."""
    joint = re_joint.match(obj.name) if obj.name.startswith("@") else None
    return joint['name'] if joint else obj.name.casefold()


MOTION_NAMES = {0: "none", 1: "rotate", 2: "slide"}
JOINT_PROP = "dark_joint"  # set by the importer (import_bin.JOINT_PROP); wins over the name

# Light normals: the export option "Shading" for all faces, a material may override it
# (Material.dark_shader). They change only the exported light normals, never the Blender mesh.
# GOURAUD and PHONG write the same bytes: nothing in a .bin is known to tell them apart
# (docs/research/viewer.md section 5).
SHADINGS = (
    ("SMOOTH", "Smooth", "Smooth light over all faces, even those Blender shows flat. Edges marked"
                         " sharp stay hard"),
    ("FLAT", "Flat", "Every face lit flat: each corner gets the face normal"),
    ("BLENDER", "From Blender (expert)", "The normals Blender shows: Shade Flat / Smooth, sharp edges,"
                                         " Smooth by Angle, custom normals"),
)
DEFAULT_SHADING = "SMOOTH"
SHADERS = (  # per material
    ("FOLLOW", "Follow export option", "Use the export dialog's Shading"),
    ("FLAT", "Flat", "Every corner of a face gets the face normal"),
    ("GOURAUD", "Gouraud", "Smooth over this and the other smooth faces, even if Blender shows them"
                           " flat; sharp edges stay hard. Same bytes as Phong"),
    ("PHONG", "Phong", "As Gouraud: a .bin is not known to store the difference"),
    ("BLENDER", "From Blender", "The normals Blender shows (the importer sets this, so a model keeps"
                                " the file's light normals)"),
)
DEFAULT_SHADER = "FOLLOW"
FOLLOW = {"SMOOTH": "GOURAUD", "FLAT": "FLAT", "BLENDER": "BLENDER"}  # export option -> shader
LIGHT_LAYER = "dark_ln"  # float vector loop layer: light normal per corner

SPLITS = (  # per material (Material.dark_split): split planes set by hand
    ("NORMAL", "Normal", "Faces like any other"),
    ("KEEP", "BSP split and keep", "Where the tree has to split, it takes the planes of these faces first."
                                   " The faces are exported"),
    ("DROP", "BSP split and drop", "Where the tree has to split, it takes the planes of these faces first."
                                   " The faces are not exported"),
)


SPLIT_KEY = "BSP_SPLIT"  # custom property of a material: "KEEP" or "DROP"; absent: Normal


def _transp100(m):
    """The custom property TRANSP 100 is how BSP.exe marks a cutting plane (other values are an alpha,
    writer.transp_alpha)."""
    try:
        return float(m.get("TRANSP", 0.0)) == 100.0
    except (TypeError, ValueError):
        return False


def split_mode(m):
    """"keep", "drop" or None: the material's setting, else TRANSP 100."""
    value = str(m.get(SPLIT_KEY, "")).upper()
    if value in ("KEEP", "DROP"):
        return value.lower()
    return "drop" if _transp100(m) else None


def split_get(m):
    """Material.dark_split, as an index into SPLITS: what the export does."""
    return (None, "keep", "drop").index(split_mode(m))


def split_set(m, index):
    if index:
        m[SPLIT_KEY] = SPLITS[index][0]
        return
    if SPLIT_KEY in m:
        del m[SPLIT_KEY]
    if _transp100(m):  # else the material would stay at BSP split and drop
        del m["TRANSP"]


def is_helper(o):
    """A mesh object that only gives split planes: the materials of all its faces are split and drop."""
    if o.type != 'MESH' or not o.data.polygons:
        return False
    slots = o.material_slots
    return all(i < len(slots) and slots[i].material and split_mode(slots[i].material) == "drop"
               for i in {p.material_index for p in o.data.polygons})


def lost_faces(objs):
    """[[object, material, faces]]: what BSP split and drop takes from objects that are not helpers."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = []
    for o in objs:
        if is_helper(o) or o.name.lower().startswith("bbox"):
            continue
        ev = o.evaluated_get(depsgraph)
        slots = [s.material and s.material.original for s in ev.material_slots]
        count = {}
        for p in ev.data.polygons:
            m = slots[p.material_index] if p.material_index < len(slots) else None
            if m and split_mode(m) == "drop":
                count[m.name] = count.get(m.name, 0) + 1
        out += [[o.name, name, n] for name, n in sorted(count.items())]
    return out


def dropped_materials(materials):
    """The indices of the split-and-drop materials."""
    return {i for i, m in enumerate(materials) if split_mode(m) == "drop"}


NOT_MESHES = {'FONT': "text", 'CURVE': "curve", 'SURFACE': "surface", 'META': "metaball"}


def left_out(objs, options):
    """Warnings about what looks like a part of the model but is not written."""
    exported = set(objs)
    children = [c for o in objs for c in o.children]
    # one file per model: only what hangs on this model, or every file would name the same
    pool = children if options.get('objects') else list(objects_of(options['export_filter']))
    gone, loose = {}, []
    for o in pool:
        if o.type in NOT_MESHES:
            if o.type != 'CURVE' or o.data.bevel_depth or o.data.extrude or o.data.bevel_object:  # else no shape
                gone[o.name] = NOT_MESHES[o.type]
        elif o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection:
            gone[o.name] = "collection instance"
        elif o.type == 'EMPTY' and o.name.lower().startswith("vhot") and o.parent not in exported:
            loose.append(o.name)
    for o in children:
        if (o.type == 'MESH' and o not in exported and o.data.polygons and not is_helper(o)
                and not o.name.lower().startswith("bbox")):
            gone[o.name] = "hidden or not selected"
    out = []
    if gone:
        out.append("Not exported: " + ", ".join(f"{n} ({why})" for n, why in sorted(gone.items()))
                   + ". Only mesh objects that are chosen are written (Object > Convert > Mesh)")
    if loose:
        out.append(f"{', '.join(sorted(loose))} belongs to no object: a vhot is written only as a child of a mesh"
                   " object (Ctrl P)")
    return out


def helper_warnings(objs, options):
    """A warning about helper objects that belong to this export but are not part of it."""
    exported, left = set(objs), []
    for o in bpy.context.scene.objects:
        if o in exported or not is_helper(o):
            continue
        above, up = [], o.parent
        while up:
            above.append(up)
            up = up.parent
        # its model is exported, or (not in a batch) it belongs to no model
        if exported.intersection(above) or not (options.get('objects') or any(a.type == 'MESH' for a in above)):
            left.append(o.name)
    return [f"Split plane objects not exported (hidden or not selected), so they have no effect:"
            f" {', '.join(sorted(left))}"] if left else []


class Subobject(object):
    def __init__(self,
        name,
        mesh,
        matrix,
        motion_type,
        motion_min,
        motion_max,
        vhots):
        self.name        = name
        self.mesh        = mesh
        self.matrix      = matrix
        self.motion_type = motion_type
        self.min         = motion_min
        self.max         = motion_max
        self.parent      = None
        self.children    = []
        self.index       = 0
        self.joint_id    = -1
        self.next        = None
        self.call        = None
        self.vhots       = vhots
    def get_root(self):
        par = self.parent
        if par:
            return par.get_root()
        return self
    def list_subtree(self):
        result = [self]
        for c in self.children:
            result.extend(c.list_subtree())
        return result
    def set_parent(self, new_par):
        self.parent = new_par
        # EXPERIMENTAL
        # Back to the old method append method. Don't forget to change in Model class
        if (True):
            if new_par.children:
                self.next = new_par.children[-1]
            #new_par.children.insert(0, self) # old
            new_par.children.append(self)
            if len(new_par.children) > 1: # "splits" instead of "call"
                new_par.call = None
            else: # no "splits"
                new_par.call = new_par.children[-1]
        else:
            if new_par.children:
                self.next = new_par.children[0]
            new_par.children.insert(0, self) # old
            if len(new_par.children) > 1: # "splits" instead of "call"
                new_par.call = None
            else: # no "splits"
                new_par.call = new_par.children[0]
        # Reindex entire tree
        flat_tree = self.get_root().list_subtree()
        for s, i in zip(flat_tree, range(len(flat_tree))):
            s.index = i


def strip_wires(bm):
    [bm.verts.remove(v) for v in bm.verts if v.is_wire or not v.link_faces]
    [bm.edges.remove(e) for e in bm.edges if not e.link_faces[:]]
    [bm.faces.remove(f) for f in bm.faces if len(f.edges) < 3]
    for seq in [bm.verts, bm.faces, bm.edges]: seq.index_update()
    for seq in [bm.verts, bm.faces, bm.edges]: seq.ensure_lookup_table()
    return bm


def deep_count(deepList):
    return sum([len(i) for i in deepList])


def find_common_bbox(ms, bms, dropped=()):
    """dropped: material indices whose faces are not exported; vertices only they use do not count."""
    xs = set()
    ys = set()
    zs = set()
    for pair in zip(ms, bms):
        matrix, bm = pair
        coords = [matrix @ v.co for v in bm.verts
                  if not dropped or any(f.material_index not in dropped for f in v.link_faces)]
        [xs.add(c[0]) for c in coords]
        [ys.add(c[1]) for c in coords]
        [zs.add(c[2]) for c in coords]
    return {min:(min(xs),min(ys),min(zs)),max:(max(xs),max(ys),max(zs))}


def find_d(n, vs):
    nx, ny, nz = n
    count = len(vs)
    vx = sum([v[0] for v in vs]) / count
    vy = sum([v[1] for v in vs]) / count
    vz = sum([v[2] for v in vs]) / count
    return -(nx*vx+ny*vy+nz*vz)


def calc_center(pts):
    n = len(pts)
    x = sum([pt[0] for pt in pts]) / n
    y = sum([pt[1] for pt in pts]) / n
    z = sum([pt[2] for pt in pts]) / n
    return mu.Vector((x,y,z))


SRC_LAYER = "dark_src"  # int face layer: index into face_src, only when face_src is tracked


def light_normals(bm, layer, shaders, default):
    """Overwrite the light normals of FLAT and GOURAUD / PHONG faces. shaders: per slot;
    default: for faces without a slot."""
    def shader(f):
        return shaders[f.material_index] if f.material_index < len(shaders) else default
    smooth = {f for f in bm.faces if shader(f) in ("GOURAUD", "PHONG")}
    for f in bm.faces:
        if shader(f) == "FLAT":
            for c in f.loops:
                c[layer] = f.normal
    for v in bm.verts:
        fans = {c.face: [c] for c in v.link_loops if c.face in smooth}  # face -> its fan at v
        for e in v.link_edges:  # join the fans across smooth (not sharp) edges
            fs = [f for f in e.link_faces if f in smooth]
            if e.smooth and len(e.link_faces) == 2 and len(fs) == 2 and fans[fs[0]] is not fans[fs[1]]:
                a, b = fans[fs[0]], fans[fs[1]]
                a += b
                for c in b:
                    fans[c.face] = a
        for fan in {id(f): f for f in fans.values()}.values():
            n = sum((c.face.normal * c.calc_angle() for c in fan), mu.Vector())
            n = n.normalized() if n.length > 1e-12 else fan[0].face.normal
            for c in fan:
                c[layer] = n


def get_mesh(obj, materials, face_src=None, triangulate=(), shading=DEFAULT_SHADING): # and tweak materials
    """shading (SHADINGS): fill LIGHT_LAYER (per-corner light normals); None: main's vertex normals."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(depsgraph)
    mat_slot_lookup = {}  # slots of the evaluated object: modifiers may add materials
    for i, slot in enumerate(ev.material_slots):
        if slot.material and (slot.material.original in materials):
            mat_slot_lookup[i] = materials.index(slot.material.original)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)  # the evaluated mesh, as bm.from_object(obj, depsgraph)
    if shading:  # Blender's corner normals, in mesh loop order (bmesh keeps it)
        layer = bm.loops.layers.float_vector.new(LIGHT_LAYER)
        for c, n in zip((c for f in bm.faces for c in f.loops), me.corner_normals):
            c[layer] = n.vector
    ev.to_mesh_clear()
    if face_src is not None:
        # Remember (object, face index) per face. Face indices are those of the evaluated mesh:
        # equal to the user's faces only without topology-changing modifiers.
        bm.faces.layers.int.verify()  # the unnamed sort layer first, so verify() keeps returning it
        src = bm.faces.layers.int.new(SRC_LAYER)
        for f in bm.faces:
            f[src] = len(face_src)
            face_src.append((obj.name, f.index))
        if triangulate:  # repair on this temporary copy, never on the user's mesh
            bad = [f for f in bm.faces if face_src[f[src]] in triangulate]
            bmesh.ops.triangulate(bm, faces=bad)
            # triangulate already sets each triangle's face normal; this refreshes the vertex
            # normals too, as append_bmesh does for the root (children are not re-normalised)
            bm.normal_update()
    dropped = dropped_materials(materials)
    helpers = [f for f in bm.faces if mat_slot_lookup.get(f.material_index) in dropped] if dropped else []
    if helpers:  # loose from the model: they must not bend its light or vertex normals
        bmesh.ops.split(bm, geom=helpers)
        bm.normal_update()
    if shading:  # after the repair: FLAT uses the triangles' own normals
        shaders = [getattr(s.material.original if s.material else None, "dark_shader", DEFAULT_SHADER)
                   for s in ev.material_slots]
        light_normals(bm, layer, [FOLLOW[shading] if m == "FOLLOW" else m for m in shaders], FOLLOW[shading])

    strip_wires(bm) # goodbye, box tweak hack
    uvs = bm.loops.layers.uv.verify()
    for f in bm.faces:
        orig_mat = f.material_index
        if orig_mat in mat_slot_lookup.keys():
            f.material_index = mat_slot_lookup[orig_mat]
            for c in f.loops:
                c[uvs].uv[1] = 1.0 - c[uvs].uv[1]
        else:  # no material: only in a model without any (extract_ir refuses the others)
            f.material_index = 0
    return bm


def append_bmesh(bm1, bm2, matrix):
    bm2.transform(matrix)
    if matrix.determinant() < 0:  # mirrored (negative scale): keep the faces turned outwards
        bmesh.ops.reverse_faces(bm2, faces=bm2.faces[:])
    uvs = bm1.loops.layers.uv.verify()
    uvs_orig = bm2.loops.layers.uv.verify()
    ord = bm1.faces.layers.int.verify()
    ord_orig = bm2.faces.layers.int.verify()
    src_orig = bm2.faces.layers.int.get(SRC_LAYER)
    src = None
    if src_orig is not None:
        src = bm1.faces.layers.int.get(SRC_LAYER) or bm1.faces.layers.int.new(SRC_LAYER)
    ln_orig = bm2.loops.layers.float_vector.get(LIGHT_LAYER)
    if ln_orig is not None:  # transform() moves vertex normals only: normals by the inverse transpose
        ln = bm1.loops.layers.float_vector.get(LIGHT_LAYER) or bm1.loops.layers.float_vector.new(LIGHT_LAYER)
        n_mtx = matrix.to_3x3().inverted_safe().transposed()
    vs_so_far = len(bm1.verts)
    for v in bm2.verts:
        bm1.verts.new(v.co)
        bm1.verts.index_update()
    for f in bm2.faces:
        try:
            bm1.verts.ensure_lookup_table()
            bm1.faces.ensure_lookup_table()
            nf = bm1.faces.new(
                [bm1.verts[vs_so_far+v.index] for v in f.verts])
            nf[ord] = f[ord_orig]
            if src is not None:
                nf[src] = f[src_orig]
        except ValueError:
            continue
        for i in range(len(f.loops)):
            nf.loops[i][uvs].uv = f.loops[i][uvs_orig].uv
            nf.material_index = f.material_index
            if ln_orig is not None:
                nf.loops[i][ln] = (n_mtx @ f.loops[i][ln_orig]).normalized()
        bm1.faces.index_update()
    bm2.free()
    bm1.normal_update()


def combine_meshes(bms, matrices):
    result = bmesh.new()
    for bm, mtx in zip(bms, matrices):
        append_bmesh(result, bm, mtx)
    return result


JOINT_TYPES = ('LIMIT_ROTATION', 'LIMIT_LOCATION')  # motion types 1 and 2 of a .bin


def joint_constraint(obj):
    """The limit constraint that makes a part move, the last one; None without."""
    found = [c for c in obj.constraints if c.type in JOINT_TYPES]
    return found[-1] if found else None


def ranged_axes(c):
    """The axes (0 X, 1 Y, 2 Z) of a limit constraint that are ticked and have a range."""
    boxes = ("use_limit_",) if c.type == 'LIMIT_ROTATION' else ("use_min_", "use_max_")
    return [i for i, a in enumerate("xyz")
            if any(getattr(c, box + a) for box in boxes) and getattr(c, "min_" + a) != getattr(c, "max_" + a)]


def joint_axis(c):
    """The axis the part moves on. X without a ticked range: the importer writes X values and ticks nothing."""
    return (ranged_axes(c) or [0])[0]


def joint_turn(obj):
    """A .bin moves a part on the X axis of the part's frame. The rotation of that frame that puts the limited
    axis there (its columns: the exported X, Y, Z in the object's own axes); None for X, which needs none."""
    c = joint_constraint(obj)
    a = joint_axis(c) if c else 0
    if not a:
        return None
    return mu.Matrix([[float(row == (a + col) % 3) for col in range(3)] for row in range(3)]).to_4x4()


def turn_mesh(bm, rotation):
    """A part's mesh into its turned frame, the vertex and light normals too: transform() moves the vertices only."""
    bm.transform(rotation)
    for v in bm.verts:
        v.normal = rotation.to_3x3() @ v.normal
    ln = bm.loops.layers.float_vector.get(LIGHT_LAYER)
    for f in bm.faces:
        f.normal_update()
        if ln is not None:
            for loop in f.loops:
                loop[ln] = rotation.to_3x3() @ loop[ln]


def joint_notes(objs):
    """(warnings, sentences) about the moving parts among objs: every child with faces is one."""
    warnings, notes = [], []
    for o in objs:
        if o.parent not in objs or not o.data.polygons or is_helper(o) or o.name.lower().startswith("bbox"):
            continue
        c = joint_constraint(o)
        kind, low, high = get_motion(o)
        if c is None:
            if re_joint.match(o.name):
                warnings.append(f"{o.name} never moves: it has a joint number but no Limit Rotation or Limit Location")
            else:
                notes.append(f"{o.name} is a part of its own without limits: it stays still")
            continue
        axis = "XYZ"[joint_axis(c)]
        if low == high:
            warnings.append(f"{o.name} never moves: its {c.name} has no range on a ticked axis. Tick the axis and set"
                            " Min and Max")
        else:
            span = (f"turns {math.degrees(low):.0f}\u00b0 to {math.degrees(high):.0f}\u00b0" if kind == 1
                    else f"slides {low:.3g} to {high:.3g} units")
            notes.append(f"{o.name} {span} on its {axis} axis")
        others = ["XYZ"[i] for i in ranged_axes(c)[1:]]
        if others:
            warnings.append(f"{o.name}: only {axis} moves, a part has one axis. The limit on {' and '.join(others)} is"
                            " not exported")
    return warnings, notes


def get_motion(obj):
    if not obj:
        mot_type = 0
        min = max = 0.0
    else:
        c = joint_constraint(obj)
        if c:
            mot_type = JOINT_TYPES.index(c.type) + 1
            axis = "xyz"[joint_axis(c)]
            min = getattr(c, "min_" + axis)
            max = getattr(c, "max_" + axis)
        else:
            mot_type = 1
            min = max = 0.0
    return (mot_type,min,max)


def categorize_objs(objs):
    custom_bboxes = [o for o in objs if o.name.lower().startswith("bbox")]
    bbox = None
    if custom_bboxes:
        bo = custom_bboxes[0]
        # all corners: turned or mirrored, the object's first and seventh corner are not min and max
        corners = list(zip(*(bo.matrix_world @ mu.Vector(c) for c in bo.bound_box)))
        bbox = {min: tuple(map(min, corners)), max: tuple(map(max, corners))}
    for b in custom_bboxes:
        objs.remove(b)
        
    root = [o for o in objs if o.data.polygons and not (o.parent in objs)]
    gen2 = [o for o in objs if o.data.polygons and o.parent in root]
    gen3_plus = [o for o in objs if
        o.data.polygons and
        o.parent in objs and
        not (o.parent in root)]
    return (bbox,root,gen2,gen3_plus)


def shift_box(box_data, matrix):
    return {
        min:tuple(matrix @ mu.Vector(box_data[min])),
        max:tuple(matrix @ mu.Vector(box_data[max]))}


def tag_vhots(generations):
    ids = {}
    id_fix = 0
    for gen in generations:
        for l in gen:
            # l is vhot name and position
            for vhn, _ in l:
                # NEW vhot01 shall be the same as vhot01.001 when you copy an object and not 1001
                id_s = re.search(r"\d+", vhn)
                #id_s = "".join(re.findall("\d", vhn))
                if id_s:
                    id = int(id_s[0]) % (2**32-1)
                    if id in ids.values():
                        print("Warning: " + vhn + " with ID", id ,"already used by another VHot. Rename! Giving it ID", id_fix, "instead.")
                        ids[vhn] = id_fix
                    else:
                        ids[vhn] = id
                else:
                    ids[vhn] = id_fix
                while id_fix in ids.values():
                    id_fix += 1
    # This renames the vhot to its number.
    for gen in generations:
        for l in gen:
            for i in range(len(l)):
                if l[i]:
                    name, pos = l[i]
                    l[i] = (ids[name], pos)
    return generations


def prep_vg_based_ordering(objs, bms):
    lookup1 = {}
    for o, oi in zip(objs, range(len(objs))):
        for vg in o.vertex_groups:
            n = vg.name
            lookup1[(oi,vg.index)] = n
    names = list(set(lookup1.values()))
    names.sort()
    lookup2 = dict(zip(names, range(1, len(names) + 1)))
    for bm, bmi in zip(bms, range(len(bms))):
        ord = bm.faces.layers.int.verify()
        dfm = bm.verts.layers.deform.verify()
        for f in bm.faces:
            shared = set(f.verts[0][dfm].keys())
            for v in f.verts[1:]:
                shared &= set(v[dfm].keys())
            if shared:
                a = sorted(shared)[0]
                if (bmi,a) in lookup1:
                    mark = lookup2[lookup1[(bmi,a)]]
                    f[ord] = mark


def prep_subs(all_objs, materials, use_origin, sorting, face_src=None, triangulate=(), shading=DEFAULT_SHADING):
    bbox, root, gen2, gen3_plus = categorize_objs(all_objs)
    root.sort(key=is_helper)  # a helper must not name the model or place its origin
    dropped = dropped_materials(materials)
    # Sort
    # Ordering by their @s__XX name in case of some extreme sub joints are wanted.
    # @s04bb can have child @s03cc. This fixes a index not found error in the gen3 as its not ordered by 03 < 04.
    gen3_plus.sort(key=name_key)
    # Doing for gen2 as well as it would be consistent, root meshes get combined and are sorted by name already.
    gen2.sort(key=name_key)

    root_meshes = [get_mesh(o, materials, face_src, triangulate, shading) for o in root]
    gen2_meshes = [get_mesh(o, materials, face_src, triangulate, shading) for o in gen2]
    gen3_plus_meshes = [get_mesh(o, materials, face_src, triangulate, shading) for o in gen3_plus]
    # parts limited on Y or Z: their frame is turned, the geometry stays where it is (joint_turn)
    turned = {o: t for o in gen2 + gen3_plus if not is_helper(o) for t in [joint_turn(o)] if t}
    for o, bm in zip(gen2 + gen3_plus, gen2_meshes + gen3_plus_meshes):
        if o in turned:
            turn_mesh(bm, turned[o].transposed())

    def placed(o, matrix):
        return matrix @ turned[o] if o in turned else matrix

    def in_part(o, point):
        return turned[o].transposed() @ point if o in turned else point

    if sorting == 'vgs':
        prep_vg_based_ordering(root, root_meshes)
        for a, b in zip(gen2, gen2_meshes):
            prep_vg_based_ordering([a], [b])
            do_groups(b)
        for a, b in zip(gen3_plus, gen3_plus_meshes):
            prep_vg_based_ordering([a], [b])
            do_groups(b)
    # Use object's position in blender as model origin
    if not use_origin == 'Custom':
        root_mesh = combine_meshes(root_meshes, [o.matrix_world for o in root])
    else:
        root_mesh = combine_meshes(root_meshes, [o.matrix_local for o in root])
    if sorting == 'vgs':
        do_groups(root_mesh)
    
    # Use custom or calced bbox
    real_bbox = find_common_bbox(
        [mu.Matrix.Identity(4)] +
        [placed(o, o.matrix_world) for o in gen2] +
        [placed(o, o.matrix_world) for o in gen3_plus],
        [root_mesh] + gen2_meshes + gen3_plus_meshes, dropped)
    if not bbox:
        bbox = real_bbox
    # Origin shift
    if use_origin == 'World':
        origin_shift = mu.Matrix.Identity(4)
    elif use_origin == 'Center':
        origin_shift = mu.Matrix.Translation(
            (mu.Vector(real_bbox[max]) + mu.Vector(real_bbox[min])) * -0.5)
    else: #use_origin == 'Custom'
        origin_shift =  mu.Matrix.Translation(-root[0].matrix_local.translation)
    
    root_mesh.transform(origin_shift)
    bbox = shift_box(bbox, origin_shift)
    
    removed = 0
    if sorting == 'bsp':
        for el in gen2_meshes + gen3_plus_meshes + [root_mesh]:
            helpers = [f for f in el.faces if f.material_index in dropped]
            if helpers:  # the old sort would cut the model with them
                removed += len(helpers)
                bmesh.ops.delete(el, geom=helpers, context='FACES')
                for seq in (el.verts, el.edges, el.faces):  # do_bsp goes by the indices
                    seq.index_update()
                    seq.ensure_lookup_table()
                # rebuilt without the holes the deletion left: bisect orders its new vertices by them
                reorder_faces(el, range(len(el.faces)))
            if el.faces:
                do_bsp(el)
    
    vhots = tag_vhots([
        [[(e.name, origin_shift @ e.matrix_world.translation)
            for e in o.children if e.type == 'EMPTY']
                for o in root],
        [[(e.name, in_part(o, e.matrix_local.translation))
            for e in o.children if e.type == 'EMPTY']
                for o in gen2],
        [[(e.name, in_part(o, e.matrix_local.translation))
            for e in o.children if e.type == 'EMPTY']
                for o in gen3_plus]])
    obj_lookup = {}
    root_sub = Subobject(
        root[0].name, root_mesh, mu.Matrix([[0]*4] * 4), 0, 0.0, 0.0, [])
    for rvh in vhots[0]:
        root_sub.vhots.extend(rvh)
    for g2o, g2m, g2vh in zip(gen2, gen2_meshes, vhots[1]):
        mtx = origin_shift @ g2o.matrix_world
        # its planes go where its parent's faces are: with Object origin not the world (under an Empty)
        if use_origin == 'Custom' and is_helper(g2o):
            p = g2o.parent
            mtx = origin_shift @ p.matrix_local @ p.matrix_world.inverted_safe() @ g2o.matrix_world
        mtx = placed(g2o, mtx)
        m_type, m_min, m_max = get_motion(g2o)
        sub = Subobject(g2o.name, g2m, mtx, m_type, m_min, m_max, g2vh)
        sub.set_parent(root_sub)
        obj_lookup[g2o] = sub
    todo = list(zip(gen3_plus, gen3_plus_meshes, vhots[2]))
    while todo:  # by name, but a parent before its children, whatever they are called
        g3po, g3pm, g3pvh = todo.pop(next(i for i, t in enumerate(todo) if t[0].parent in obj_lookup))
        mtx = g3po.matrix_local
        if g3po.parent in turned:  # relative to the parent's turned frame
            mtx = turned[g3po.parent].transposed() @ mtx
        mtx = placed(g3po, mtx)
        m_type, m_min, m_max = get_motion(g3po)
        sub = Subobject(g3po.name, g3pm, mtx, m_type, m_min, m_max, g3pvh)
        sub.set_parent(obj_lookup[g3po.parent])
        obj_lookup[g3po] = sub
    root_sub.removed = removed  # faces left out before writer.split_off could count them
    return root_sub, bbox


def gather_materials(objs):
    """(materials, names): the materials of the objects' evaluated faces (modifiers included),
    first use over objects (name order), then slot order; and the names of the objects with a
    face that has no material (empty slot, or no slot at all)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ms, missing = {}, []
    for o in objs:
        ev = o.evaluated_get(depsgraph)
        used = sorted({f.material_index for f in ev.to_mesh().polygons})
        ev.to_mesh_clear()
        slots = ev.material_slots
        if any(mi >= len(slots) or not slots[mi].material for mi in used):
            missing.append(o.name)
        for mi in used:
            if mi < len(slots) and slots[mi].material:
                # the original: an evaluated copy can miss a custom property set since the last update
                ms[slots[mi].material.original] = None
    return list(ms), missing


NOTHING = {  # no mesh object for the export filter
    "selected": "Nothing written: no mesh object is selected. Select one, or set Objects to Visible.",
    "visible": "Nothing written: no mesh object is visible.",
    "collection": "Nothing written: the active collection has no mesh object. Click a collection with"
                  " your model in the Outliner, or set Objects to Visible.",
    "all": "Nothing written: the file has no mesh object.",
}


def objects_of(export_filter):
    """The objects of the chosen kind, of every type."""
    if (export_filter == 'visible'):
        raw_objs = bpy.context.visible_objects
    elif (export_filter == 'selected'):
        raw_objs = bpy.context.selected_objects
    elif (export_filter == 'collection'):
        # all_objects will also give objects in child collections
        raw_objs = bpy.context.collection.all_objects
    elif (export_filter == 'all'):
        raw_objs = bpy.data.objects
    else:
        return []
    return raw_objs


def get_objs_toexport(export_filter):
    # Also for draw layout
    raw_objs = objects_of(export_filter)
    # Sort alphabetically. Depending on the filter the order is not constant by default!
    # raw_objs = sorted(raw_objs, key=lambda kv: (kv.name.casefold() if kv.name[0] != "@" else kv.name[1:].casefold())) 
    #raw_objs = sorted(raw_objs, key=lambda kv: (kv.name.casefold() if kv.name[0] != "@" else re.search(r"\d+(.*)", kv.name, flags=re.IGNORECASE)[1]))
    raw_objs = sorted(raw_objs, key=name_key)
    return [o for o in raw_objs if o.type == 'MESH']


def reorder_faces(bm, order):
    bm0 = bm.copy()
    bm.clear()
    uvs = bm.loops.layers.uv.verify()
    uvs_orig = bm0.loops.layers.uv.verify()
    ln_orig = bm0.loops.layers.float_vector.get(LIGHT_LAYER)
    lns = bm.loops.layers.float_vector  # bm.clear() dropped the layer
    ln = ln_orig and (lns.get(LIGHT_LAYER) or lns.new(LIGHT_LAYER))
    for v in bm0.verts:
        bm.verts.new(v.co)
        bm.verts.index_update()
    bm0.faces.ensure_lookup_table()
    bm0.verts.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    for fi in order:
        f = bm0.faces[fi]
        nf = bm.faces.new(
            [bm.verts[v.index] for v in f.verts])
        for i in range(len(f.loops)):
            nf.loops[i][uvs].uv = f.loops[i][uvs_orig].uv
            nf.material_index = f.material_index
            if ln_orig is not None:
                nf.loops[i][ln] = f.loops[i][ln_orig]
        bm.faces.index_update()
    bm.normal_update()
    bm0.free()


def do_groups(bm):
    ord = bm.faces.layers.int.verify()
    lookup = {}
    ordered = []
    for f in bm.faces:
        mark = f[ord]
        if mark in lookup:
            lookup[mark].append(f.index)
        else:
            lookup[mark] = [f.index]
    for k in sorted(lookup):
        if k > 0:
            ordered.extend(lookup[k])
    if 0 in lookup:
        ordered.extend(lookup[0])
    reorder_faces(bm, ordered)


def walk(paths): # incremented indexes in keys, regular in values
    path = (0,) # 0 is used for root (index 0 doesn't occur)
    ps = []
    ns = []
    while paths:
        v = paths[path] + 1
        neg = path + (-v,) # negative for "is behind"
        pos = path + (v,)  # positive for "is in front"
        if neg in paths:
            path = neg
        elif pos in paths:
            path = pos
        else:
            if path[-1] >= 0:
                ps.append(paths.pop(path))
            else:
                ns.append(paths.pop(path))
            path = path[:-1]
    ps.reverse()
    ns.reverse()
    return ps + ns


def do_bsp(bm):
    all_fs = bm.faces[:]
    # Dicts as insertion-ordered sets: BMFace hashes are pointers, so set order (which
    # decides rate() ties and the bisect geom order) would change from run to run.
    todo = [dict.fromkeys(all_fs)]
    paths = dict(zip([f.index for f in all_fs], [(0,)] * len(all_fs)))
    while todo:
        fs = todo.pop(0)
        f, plane_n, plane_xyz = split_plane(fs, bm)
        idx = f.index + 1 # regular indexes in keys, incremented in values
        fs_inner, fs_outer = slash(bm, fs, plane_xyz, plane_n, f, idx, paths)
        if fs_inner:
            todo.append(fs_inner)
        if fs_outer:
            todo.append(fs_outer)
    paths_swapped = dict([(paths[i],i) for i in paths])
    ordered = walk(paths_swapped)
    return reorder_faces(bm, ordered)


def slash(bm, fs, plane_xyz, plane_n, ref_f, idx, paths):
    g = {} # insertion-ordered sets (see do_bsp)
    par = paths[ref_f.index]
    del fs[ref_f]
    g.update(fs)
    for f in fs:
        for e in f.edges:
            g[e] = None
        for v in f.verts:
            g[v] = None
    fs_orig = set(bm.faces)
    bmesh.ops.bisect_plane(
        bm, geom=list(g), dist=0.05, plane_co=plane_xyz, plane_no=plane_n)
    fs.update(dict.fromkeys(f for f in bm.faces if f not in fs_orig))
    for f in fs:
        paths[f.index] = par
    fs_inner = {}
    fs_outer = {}
    for f in fs:
        fi = f.index
        a = plane_n.dot(f.calc_center_median() - plane_xyz)
        if a >= 0: # play with equation
            paths[fi] = paths[fi] + (idx,)
            fs_outer[f] = None
        else:
            paths[fi] = paths[fi] + (-idx,)
            fs_inner[f] = None
    return fs_inner, fs_outer


def split_plane(fs, bm):
    rated = list(fs)
    c = calc_center([f.calc_center_median() for f in fs])
    rated.sort(key=lambda a: rate(a, c))
    best_f = rated[0]
    new_plane_n = best_f.normal
    new_plane_d = find_d(new_plane_n, [v.co for v in best_f.verts])
    plane_xyz = new_plane_n * -new_plane_d
    return best_f, new_plane_n, plane_xyz


def rate(f, c):
    return (-find_d(f.normal, [(v.co - c) for v in f.verts]),-f.calc_area())


###
### Intermediate model
###

IMPORTED = "dark_mtl"  # on materials, nodes and images that material_import.py made from an .mtl
PREVIEW = "dark_mtl_preview_of"  # on nodes of material_preview.py
BEFORE = "dark_mtl_output_before"  # on the user's Material Output that was active before the preview's


def _surface_shader(m):
    """The Principled BSDF (by name, as main), else the shader linked to the material output."""
    if m.node_tree is None:
        return None
    shader = m.node_tree.nodes.get('Principled BSDF')
    if shader is None:
        out = m.node_tree.get_output_node('ALL')
        if out and PREVIEW in out:  # the material builder shows its .mtl there; the user's own output counts
            nodes = m.node_tree.nodes
            out = next((n for n in nodes if BEFORE in n), None) or next((n for n in nodes if n.bl_idname == out.bl_idname and PREVIEW not in n), None)
        links = out.inputs[0].links if out else ()
        shader = links[0].from_node if links else None
    return shader


def _flag(m, key):
    """Custom property switch as the WIP branch reads it (key present); a value of 0 switches
    it off again."""
    return key in m and bool(m[key])


def texture_name(name):
    """Name of a Blender image or material as texture name. Blender numbers copies: wood.gif.001
    still means wood.gif. Only behind an image extension: the number in wood.001 may be meant."""
    return re.sub(r"(\.(gif|pcx|tga|png|dds|bmp|jpg))\.\d+$", r"\1", name, flags=re.IGNORECASE)


def _base_image(m, options):
    """The image that gives the texture name, None: the material name does."""
    shader = _surface_shader(m)
    if not options['node_texture'] or shader is None or not {'Emission Color', 'Base Color'} <= set(shader.inputs.keys()):
        return None
    links = shader.inputs["Base Color"].links
    node = links[0].from_node if links else None
    return node.image if node and node.bl_idname == 'ShaderNodeTexImage' else None


def texture_clashes(materials, options):
    """Warnings about different pictures that get the same texture name, such as the images
    wood.gif and wood.gif.001 from two folders."""
    pictures = {}  # texture name -> {file (or image name, without a file): image name}
    for img in (_base_image(m, options) for m in materials):
        if img:
            path = os.path.normcase(bpy.path.abspath(img.filepath, library=img.library))
            pictures.setdefault(texture_name(img.name), {}).setdefault(path or img.name, img.name)
    return [f"{len(imgs)} different images are written as texture {name}: {', '.join(imgs.values())}."
            " To keep them apart, rename an image, or switch off \"Texture name from image\""
            for name, imgs in pictures.items() if len(imgs) > 1]


def upstream(outs, used=False):
    """All nodes behind these output sockets, whole node groups included. used: without those that change nothing,
    behind a muted link or beside the output of a group."""
    todo, seen = [o.node for o in outs], []
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.append(node)
        todo += [link.from_node for s in node.inputs for link in s.links if not (used and link.is_muted)]
        if getattr(node, "node_tree", None):
            todo += [n for n in node.node_tree.nodes if not used or n.bl_idname == "NodeGroupOutput"]
    return seen


MAX_TEXTURES = 64  # MAX_TEX_PER_OBJ of the old engine: its table per object, filled without a check


def scene_warnings(objs, materials, options):
    """What the game will show wrong although the export works: no UV map, a texture name cut at 16
    characters (writer.encode_names)."""
    out = [f"{o.name} has no UV map: its texture will not show correctly. Unwrap it (Edit Mode > U)"
            for o in objs if not o.data.uv_layers]
    for m in materials:
        img = _base_image(m, options)
        name = texture_name(img.name if img else m.name)
        if len(ascii(name)) - 2 > 16:
            out.append(f"Texture name too long: {name} was cut to {ascii(name)[1:17]}. Rename the"
                       f" {'image' if img else 'material'} to at most 16 characters, extension included")
    return out


def slot_warnings(materials):
    """A warning about more materials than the game has room for. materials: as in the IR; those that give the same
    record share a slot (writer._share_slots)."""
    count = len(writer._share_slots(materials)[1])
    return [f"{count} materials: the old game engine has room for {MAX_TEXTURES} textures per object,"
            " and whether NewDark has more is not tested. Join materials"] if count > MAX_TEXTURES else []


def texture_alpha(image):
    """(any texel with alpha 1 to 254, any the game may show as a hole) of the texture; None if it cannot be read."""
    if image is None or not len(image.pixels):
        return None
    if image.source == 'GENERATED' and not image.is_dirty and not image.packed_file:
        return None  # a placeholder of the import: the game shows another picture
    # colour 0 of a GIF or PCX is a hole in the game (docs/dev/viewer2.md); Blender does not show it. The file
    # counts too: the game finds it whatever extension the name has. An imported GIF has the path <file>.gif.png
    keyed = any(n.lower().endswith((".gif", ".pcx", ".gif.png")) for n in (texture_name(image.name), image.filepath))
    if image.alpha_mode == 'NONE' and image.depth in (16, 32, 64, 128):  # 16: grey with alpha, in Blender 5
        return None  # Blender hides the file's alpha
    if image.channels < 4:
        return False, keyed
    px = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(px)
    a = np.rint(px[3::4] * 255)
    return bool(((a > 0) & (a < 255)).any()), keyed or bool((a < 255).any())


def material_ir(m, options):
    """Name, alpha, emission and flags of a material. Principled values as main read them;
    without a Principled-like shader (no 'Emission Color' input) the NewDark Toolkit custom
    properties TRANSP and ILLUM, as the WIP branch did (option 'custom_props')."""
    name = texture_name(m.name)
    shader = _surface_shader(m)
    shaders = shader.inputs if shader is not None else None
    if shaders is None or 'Emission Color' not in shaders:
        if options.get('custom_props', True):
            alpha, emission = writer.transp_alpha(m.get('TRANSP', 1.0)), float(m.get('ILLUM', 0.0))
        else:  # main crashed here; the Principled defaults
            alpha, emission = 1.0, 0.0
        ir = {"name": name, "alpha": alpha, "emission": emission,
              "transparent": 0.0 < alpha < 1.0}
    else:
        if options['node_texture'] and 'Base Color' in shaders:
            image = _base_image(m, options)
            if image:
                name = texture_name(image.name)
            else:
                print("No image node or image found for", m.name)
        # Blender 4.0+: 'Emission Color' and 'Emission Strength' (2.83: 'Emission', strength 1)
        emission_in = shaders['Emission Color']
        # Use emission node if present else use Value = max(R, G, B) as emission
        if emission_in.is_linked:
            inputNode = emission_in.links[0].from_node
            # Rerouted via ShaderToRGB? (the WIP importer builds Emission -> ShaderToRGB)
            if inputNode.bl_idname == 'ShaderNodeShaderToRGB' and inputNode.inputs['Shader'].links:
                inputNode = inputNode.inputs['Shader'].links[0].from_node
            if 'Strength' in inputNode.inputs:
                emission = inputNode.inputs['Strength'].default_value
            elif 'ILLUM' in m and not options.get('mtl_glow') and any(  # an .mtl made this glow, the .bin has its own
                    n.bl_idname == 'ShaderNodeMix' and n.get(IMPORTED)
                    for n in upstream([emission_in.links[0].from_socket], used=True)):
                emission = float(m['ILLUM'])
            else:  # 4.x: a colour (e.g. a texture) is linked; the strength is its own socket
                emission = shaders['Emission Strength'].default_value
        else:
            emission = max(emission_in.default_value[:-1]) * shaders['Emission Strength'].default_value
        # Alpha = 1 is fully visible, as is alpha = 0! Low values are more transparent.
        alpha = shaders["Alpha"].default_value
        ir = {"name": name, "alpha": alpha, "emission": emission, "transparent": 0.0 < alpha < 1.0}
    # read where faces are sorted or left out by them. A BSP tree may fall back to the order by what is seen.
    if (options.get('bsp_mode') == 'partial' or options.get('bsp_hidden') or options.get('bsp_strategy') == bsp_adapter.VISIBLE
            or options.get('tree') and options.get('bsp_strategy') in bsp_adapter.GRAZE_STRATEGIES):
        alphas = texture_alpha(_base_image(m, options))
        if alphas is None or alphas[0]:
            ir["see_through"] = "texture not readable in Blender" if alphas is None else "soft alpha in the texture"
        if alphas is None or alphas[1]:
            ir["holes"] = True
    if split_mode(m):
        ir["split"] = split_mode(m)
    # WIP branch material switches; the keys are only present when true (docs/model_ir.md)
    if options.get('double_sided', True) and _flag(m, 'DBL'):
        ir["double_sided"] = True
    if options.get('bright_faces', True) and _flag(m, 'bright'):
        ir["bright"] = True
    return ir


def subobject_ir(sub):
    bm = sub.mesh
    bm.verts.index_update()
    uv = bm.loops.layers.uv.active
    ln = bm.loops.layers.float_vector.get(LIGHT_LAYER)
    obj = bpy.data.objects.get(sub.name)
    isjoint = re_joint.match(sub.name)
    if obj is not None and JOINT_PROP in obj:  # the importer's; wins over the name
        joint = int(obj[JOINT_PROP])
    else:  # a moving part without a number in its name: joint 0 (the lowest; parts may share one)
        joint = int(isjoint['number']) if isjoint else (-1 if sub.parent is None else 0)
    return {
        "name": sub.name,
        "parent": sub.parent.index if sub.parent else None,
        "matrix": [list(row) for row in sub.matrix],
        "motion": {"type": MOTION_NAMES[sub.motion_type], "min": sub.min, "max": sub.max},
        "joint": joint,
        "vhots": [{"id": i, "pos": list(p)} for i, p in sub.vhots],
        "vertices": [v.co[:] for v in bm.verts],
        "normals": [v.normal[:] for v in bm.verts],
        "polygons": [{"v": [l.vert.index for l in f.loops],
                      "mat": f.material_index,
                      "uv": [l[uv].uv[:] for l in f.loops],
                      "normal": f.normal[:],
                      **({"ln": [l[ln].normalized()[:] for l in f.loops]} if ln else {})}
                     for f in bm.faces],
    }


def extract_ir(options, face_ids=None, triangulate=()):
    """Build the intermediate model from the scene. Returns (ir, None) or (None, message).

    face_ids: a list to fill with (object name, face index) per IR polygon, in IR order (the
    darkbsp input polygon ids). triangulate: such pairs to triangulate on the temporary copy."""
    # a copy: categorize_objs removes the bbox objects from the list
    objs = list(options.get('objects') or get_objs_toexport(options['export_filter']))
    if not objs:
        return None, NOTHING[options['export_filter']]
    # bbox objects only give the box (categorize_objs): no material or UV map needed
    parts = [o for o in objs if not o.name.lower().startswith("bbox")]
    if not any(o.data.polygons for o in parts):
        return None, "Nothing written: the objects to export have no faces."
    materials, no_material = gather_materials(parts)
    if no_material:  # never by the raw slot number: that is another material; none at all: no texture to show
        return None, ("Faces of " + ", ".join(no_material) + " have no material (empty material"
                      " slot, or no slot). Assign a material to them. Nothing written.")
    # categorize_objs skips objects without faces, so their children would lose their parent
    # (KeyError in prep_subs, IndexError for the root). The importer makes such objects for
    # subobjects without polygons, e.g. a pivot that only carries other parts.
    empty = sorted({o.parent.name for o in objs if o.parent in objs and not o.parent.data.polygons})
    if empty:
        return None, (", ".join(empty) + " has no faces but carries other parts. A part without faces"
                      " cannot be exported yet: give it a face, or parent its children to another part."
                      " Nothing written.")
    dropped = dropped_materials(materials)
    if len(dropped) == len(materials):
        return None, ("Nothing written: every face has BSP split and drop (materials: "
                      f"{', '.join(m.name for m in materials)}), so nothing is left to export.")
    lost = lost_faces([o for o in parts if o.data.polygons]) if dropped else []
    moving, LAST_REPORT["notes"] = joint_notes(objs)
    written = [m for i, m in enumerate(materials) if i not in dropped]
    LAST_REPORT["textures"] = texture_clashes(written, options) + scene_warnings(
        [o for o in parts if o.data.polygons and not is_helper(o)], written, options) + helper_warnings(objs, options
        ) + left_out(parts, options) + moving
    LAST_REPORT["materials"] = written
    face_src = [] if face_ids is not None else None
    root_sub, bbox = prep_subs(
        objs,
        materials,
        options['use_origin'],
        options['sorting'],
        face_src, triangulate, None if options.get('vertex_normals') else options.get('shading', DEFAULT_SHADING))
    subs = root_sub.list_subtree()
    if face_ids is not None:
        for s in subs:
            src = s.mesh.faces.layers.int[SRC_LAYER]
            face_ids += [face_src[f[src]] for f in s.mesh.faces]
    ir = {
        "schema": "dark-bin-ir/1",
        "use_trans": bool(options['clear']),
        "use_illum": bool(options['bright']),
        "bbox": {"min": list(bbox[min]), "max": list(bbox[max])},
        "materials": [material_ir(m, options) for m in materials],
        "subobjects": [subobject_ir(s) for s in subs],
    }
    if options.get('bsp_hidden'):
        ir["leave_out_hidden"] = True
    ir["subobjects"][0]["matrix"] = [[float(i == j) for j in range(4)] for i in range(4)]
    for s in subs:
        s.mesh.free()
    try:  # before the tree and the double-sided copies: these faces are not part of the model
        ir, ids = writer.split_off(ir, face_ids)
    except writer.SplitError as e:
        return None, str(e)
    if face_ids is not None:
        face_ids[:] = ids
    LAST_REPORT["textures"] += slot_warnings(ir["materials"])
    if "split" in ir:
        ir["split"]["dropped"] += root_sub.removed
        if lost:
            ir["split"]["lost"] = lost
    if options.get('fix_zero_normals', writer.FIX_ZERO_NORMALS):
        ir = writer.fix_zero_normals(ir)
    # before any BSP build, so the tree contains the copies; face_ids follow the copies
    ir, ids = writer.double_sided(ir, face_ids)
    if face_ids is not None:
        face_ids[:] = ids
    return ir, None


# DromEd accepts model file names of at most this many characters, extension not counted
# (user, 2026-12-24). Longer names are written anyway, with a warning.
MAX_NAME_LEN = 15


def name_warning(file_path):
    """Warning text if the file name (without extension) is too long for DromEd, else None."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    if len(name) > MAX_NAME_LEN:
        return (f"file name \"{name}\" has {len(name)} characters; DromEd accepts at most "
                f"{MAX_NAME_LEN} (extension not counted)")
    return None


# Report of the last export, for the operator and the "Dark BIN" panel: "lines" (the technical
# record, also in the console), "items" (code, polygon ids) to select, "face_ids" (object name, face
# index) per polygon id, "textures" (texture_clashes and scene_warnings), "result" (level, the one
# sentence for the status bar), "messages" (plain text per problem, for the panel), "stats".
LAST_REPORT = {"lines": [], "items": [], "face_ids": [], "relaxed": None, "textures": [], "result": None,
               "messages": [], "stats": None, "materials": [], "notes": []}
LIMIT = 65535  # polygon bytes and node bytes of a .bin, each
DETAILS = " Details: sidebar (N) > Dark BIN"  # after the status bar sentence
STEPS = []  # what the running (or last) tree export has done so far, a line per tree build
CURRENT = {"name": ""}  # the file that is being exported, for the progress display
WRITTEN = []  # the files of the running (or last) export, to name them if it is cancelled


def _set_report(report, data=None, face_ids=()):
    summary = binreader.summary(binreader.read_bin(data)) if data else None
    LAST_REPORT.update(
        lines=bsp_adapter.report_lines(report, summary) + ["warning: " + t for t in LAST_REPORT["textures"]]
        + ["info: " + t for t in LAST_REPORT["notes"]],
        items=[(e.get("code", "?"), list(e.get("polys", [])))
               for kind in ("errors", "warnings") for e in report.get(kind, []) if e.get("polys")],
        face_ids=list(face_ids),
        messages=bsp_adapter.messages(report) + [{"level": level, "text": t, "polys": []} for level, texts in
                                                 (("WARNING", LAST_REPORT["textures"]), ("INFO", LAST_REPORT["notes"]))
                                                 for t in texts])
    if summary:
        LAST_REPORT["stats"] = {"faces": summary["polygons"], "cuts": report.get("counts", {}).get("cuts", 0),
                                "share": max(summary["polygon_bytes"], summary["node_bytes"] or 0) / LIMIT}


def done_sentence(file_path):
    """The status bar line of a written file."""
    st, n = LAST_REPORT["stats"], sum(m["level"] != "INFO" for m in LAST_REPORT["messages"])
    pct = st["share"] * 100
    return (f"Exported {os.path.basename(file_path)}: {st['faces']} face{'s' * (st['faces'] != 1)},"
            f" {st['cuts']} cut{'s' * (st['cuts'] != 1)},"
            f" {max(1, round(pct)) if pct else 0} % of the size limit"
            + (f", {n} warning{'s' * (n > 1)}" if n else "") + ".")


def do_export(file_path, options):
    """export_steps at once."""
    WRITTEN.clear()
    return bsp_adapter.drive(export_steps(file_path, options))


def export_steps(file_path, options):
    """Steps for bsp_adapter.drive; they use bpy, so only on Blender's main thread. Returns (message, result).
    Fills LAST_REPORT: result and messages for the window, lines for the console."""
    reset_report()
    STEPS.clear()
    CURRENT["name"] = options.get('label') or os.path.basename(file_path)
    start = time.perf_counter()
    try:
        msg, result = ((yield from _tree_steps(file_path, options)) if options['sorting'] == 'tree'
                       else _export_plain(file_path, options))
    except OSError as e:  # the file cannot be written (read-only, open in another program, no folder)
        msg, result = (f"Cannot write {os.path.basename(file_path)}: {e.strerror or e}. Nothing written.",
                       {'CANCELLED'})
    if result == {'FINISHED'}:
        WRITTEN.append(os.path.basename(file_path))
        long_name = name_warning(file_path)
        if long_name:  # written anyway; every sort mode
            LAST_REPORT["lines"].append("warning: " + long_name)
            LAST_REPORT["messages"].append({"level": "WARNING", "text": long_name[0].upper() + long_name[1:],
                                            "polys": []})
        from . import textures  # it needs material_files, which needs this module
        said = textures.copy(file_path, LAST_REPORT["materials"], options) if options.get('copy_textures') else []
        # after the copy: it looks at the files the game will find
        said += [("WARNING", t) for t in textures.file_warnings(file_path, LAST_REPORT["materials"], options)]
        for level, text in said:
            LAST_REPORT["lines"].append(f"{level.lower()}: {text}")
            LAST_REPORT["messages"].append({"level": level, "text": text, "polys": []})
        if options.get('mtl_files'):
            from . import material_text
            for level, text in material_text.write_beside(file_path, LAST_REPORT["materials"], options):
                LAST_REPORT["lines"].append(f"{level.lower()}: {text}")
                LAST_REPORT["messages"].append({"level": level, "text": text, "polys": []})
        LAST_REPORT["lines"].append(f"total time: {time.perf_counter() - start:.1f} s")
        msg = done_sentence(file_path)
        warned = any(m["level"] != "INFO" for m in LAST_REPORT["messages"])  # not the file name's words
        LAST_REPORT["result"] = ("WARNING" if warned else "INFO", msg)
    else:
        LAST_REPORT["result"] = ("ERROR", msg)
    return msg, result


def split_models(objs):
    """([(top object, its objects)], bbox objects of no model): one entry per parented hierarchy among objs."""
    inside, groups, loose = set(objs), {}, []
    for o in objs:
        top, up = o, o.parent
        while up:  # through what is not exported too: an empty between two parts does not split a model
            top, up = up if up in inside else top, up.parent
        if top.name.lower().startswith("bbox"):
            loose.append(top.name)
        else:
            groups.setdefault(top, []).append(o)
    for top in [top for top, parts in groups.items() if all(map(is_helper, parts))]:
        del groups[top]
        loose.append(top.name)
    return list(groups.items()), loose


DEVICES = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)", re.IGNORECASE)  # no file names in Windows


def model_file_names(tops):
    """The .bin name of each model: from its top object, safe characters, at most MAX_NAME_LEN, no two alike."""
    used, out = set(), []
    for o in tops:
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", o.name)[:MAX_NAME_LEN]
        if DEVICES.fullmatch(stem):
            stem = "_" + stem
        name, n = stem, 1
        while name.lower() in used or DEVICES.fullmatch(name):  # "com" numbered is "com2", a device
            n += 1
            name = stem[:MAX_NAME_LEN - len(str(n))] + str(n)
        used.add(name.lower())
        out.append(name + ".bin")
    return out


def do_batch(directory, options):
    """batch_steps at once."""
    return bsp_adapter.drive(batch_steps(directory, options))


def batch_steps(directory, options):
    """Steps for bsp_adapter.drive. Returns (message, result). One .bin per model into directory; a model that
    fails does not stop the others."""
    reset_report()
    WRITTEN.clear()
    groups, loose = split_models(get_objs_toexport(options['export_filter']))
    if not groups:
        msg = NOTHING[options['export_filter']]
        LAST_REPORT["result"] = ("ERROR", msg)
        return msg, {'CANCELLED'}
    lines, messages, face_ids, failed, replaced, warned = [], [], [], [], 0, False
    names = model_file_names([top for top, _ in groups])
    for number, ((top, parts), name) in enumerate(zip(groups, names), 1):
        path = os.path.join(directory, name)
        existed = os.path.exists(path)
        reset_report()
        try:
            if not any(o.data.polygons for o in parts):
                msg, result = "it has no faces. Nothing written.", {'CANCELLED'}
            else:
                msg, result = yield from export_steps(
                    path, dict(options, objects=parts, label=f"{name} ({number} of {len(groups)})"))
        except Exception as e:  # a bug or odd data in one model must not stop the others
            traceback.print_exc()
            msg, result = f"{type(e).__name__}: {e}. Nothing written.", {'CANCELLED'}
        of = f" (object {top.name})" if name != top.name + ".bin" else ""
        if result == {'FINISHED'}:
            level = LAST_REPORT["result"][0]
            replaced += existed
            msg = msg.replace(f"Exported {name}", f"Exported {name}{of}", 1) + (" Replaced the old file." * existed)
        else:
            level = "ERROR"
            failed.append(name)
            msg = f"{name}{of} failed: {msg}"
        warned |= level != "INFO"
        offset = len(face_ids)
        face_ids += LAST_REPORT["face_ids"]
        messages.append({"level": level, "text": msg, "polys": []})
        messages += [dict(m, polys=[p + offset for p in m["polys"]]) for m in LAST_REPORT["messages"]]
        lines += [f"--- {msg}"] + LAST_REPORT["lines"]
    done = len(groups) - len(failed)
    msg = f"Batch export: {done} of {len(groups)} model{'s' * (len(groups) != 1)} written to {directory}"
    if failed:
        msg += f". Failed: {', '.join(failed)}"
    if replaced:
        msg += f". {replaced} old file{'s' * (replaced > 1)} replaced"
    if loose:
        msg += f". Left out, as they belong to no model: {', '.join(loose)}"
        if any(o and is_helper(o) for o in map(bpy.data.objects.get, loose)):
            msg += " (parent a split plane object to the model it should cut: Ctrl P)"
    msg += "."
    reset_report()
    LAST_REPORT.update(lines=lines, messages=messages, face_ids=face_ids,
                       result=("ERROR" if not done else "WARNING" if warned or loose else "INFO", msg))
    return msg, {'FINISHED'} if done else {'CANCELLED'}


def reset_report():
    LAST_REPORT.update(lines=[], items=[], face_ids=[], relaxed=None, textures=[], result=None, messages=[],
                       stats=None, materials=[], notes=[])


def retry(op, *args):
    """A rename or replace that survives a short lock: a virus scanner or indexer that has a just
    written file open makes Windows deny it. A lasting refusal (read-only) raises after 1.5 s."""
    for delay in (0.1, 0.2, 0.4, 0.8):
        try:
            return op(*args)
        except PermissionError:
            time.sleep(delay)
    return op(*args)


def write_file(file_path, data):
    """The whole file or nothing: written beside the target, then put in its place. A write that fails
    leaves an old file as it was."""
    target = os.path.realpath(file_path)  # through a link, not over it
    tmp = target + ".dark_bin_tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        retry(os.replace, tmp, target)
    finally:
        if os.path.isfile(tmp):
            os.remove(tmp)


def _export_plain(file_path, options):
    ir, msg = extract_ir(options)
    if ir is None:
        return (msg, {'CANCELLED'})
    try:
        bin_bytes = writer.build_bin(ir)
    except writer.BinLimitError as e:
        _set_report({})
        return (f"Model too big ({e}). Nothing written. Reduce the faces (Decimate, lower Subdivision"
                " level), split the model, or use Draw order: Automatic (BSP tree).", {'CANCELLED'})
    write_file(file_path, bin_bytes)
    _set_report({}, bin_bytes)
    dropped = (ir.get("split") or {}).get("dropped", 0)
    if dropped or any(m.get("split") for m in ir["materials"]):
        faces = f"{dropped} face{'s' * (dropped != 1)} with BSP split and drop"
        LAST_REPORT["lines"].append("split planes: no effect with this Draw order"
                                    + (f"; {faces} not exported" if dropped else ""))
        text = "Split planes have no effect with this Draw order."
        if dropped:
            text += f" {faces} {'was' if dropped == 1 else 'were'} not exported."
        LAST_REPORT["messages"].append({"level": "INFO", "text": text, "polys": []})
    lost = bsp_adapter.split_lost(ir.get("split"))
    if lost:
        LAST_REPORT["lines"].append("warning: " + lost)
        LAST_REPORT["messages"].append({"level": "WARNING", "text": lost, "polys": []})
    return ("", {'FINISHED'})


def _tree_steps(file_path, options):
    """Steps for bsp_adapter.drive. Sort with the darkbsp core (bsp_adapter), repair bad faces if allowed, write the tree."""
    if bsp_adapter.load() is None:
        LAST_REPORT["lines"] = ["backend: darkbsp missing (extension built without the core)"]
        return ("darkbsp is missing: this build has no BSP core. Export cancelled.", {'CANCELLED'})
    ir_options = dict(options, sorting='none', tree=True)  # the tree replaces every legacy sort
    args = (None if options['bsp_mode'] == 'default' else options['bsp_mode'],
            options['bsp_strategy'], options.get('bsp_work_limit'), options['bsp_traversal'],
            options['bsp_planar_tol'], options['bsp_free_planes'], options['bsp_sweep_planes'],
            bsp_adapter.WARP_BANDS[options.get('bsp_warp', 'SMALL')],
            options.get('bsp_portfolio', False), options.get('bsp_graze', 0.0))  # graze: a share, not percent
    face_ids = []
    ir, msg = extract_ir(ir_options, face_ids)
    if ir is None:
        return (msg, {'CANCELLED'})
    def say(step):  # one tree build, announced in the terminal (Blender's system console)
        STEPS.append(step)
        print(f"[dark_bin] BSP tree: {step}", flush=True)

    def build(step):
        say(step)
        return (yield from bsp_adapter.build_steps(ir, *args, progress=True))
    most = bsp_adapter.most_builds(options['bsp_strategy'], options.get('bsp_graze', 0.0),
                                   options.get('bsp_work_limit'), options.get('bsp_portfolio', False))
    res, report = yield from build(f"build 1 of up to {most}")
    bad = bsp_adapter.repairable_polys(report)
    repaired = None
    if bad and options['bsp_repair']:
        tri = {face_ids[i] for i in bad}
        face_ids = []
        ir, msg = extract_ir(ir_options, face_ids, tri)
        res, report = yield from build(f"again, {len(tri)} bad face(s) triangulated")
        repaired = {
            "code": "REPAIRED", "polys": [i for i, f in enumerate(face_ids) if f in tri],
            "msg": f"triangulated {len(tri)} non-planar / non-convex / many-edged face(s) on a temporary copy"}
    level = options.get('bsp_merge', merge_faces.LEVELS[0])
    fold = (merge_faces.Fold(options.get('bsp_fold_angle', merge_faces.FOLD_ANGLE))
            if level == "FOLDED" else None)
    cand = yield from bsp_adapter.fit_steps(ir, *args, built=(res, report), fold=fold, say=say)
    if level != merge_faces.LEVELS[0]:
        (ir, cand, _), _ = yield from merge_faces.better_steps(ir, cand, args, fold, say)
    res, report, bin_bytes, err, tried = cand
    if repaired and repaired not in report.get("warnings", ()):
        report.setdefault("warnings", []).append(repaired)
    note, confirmed = "", False
    if tried:
        rule = ("cut rule: crossing only, min part "
                + " and ".join(f"{s['min_part'] * 100:g} %" for s in tried))
        confirmed = float(report.get("cut_rule", 0.0)) == tried[-1]["cut_rule"]
        note = (f" Relaxed order tried too ({rule})." if confirmed else
                f" Relaxed order requested too ({rule}), but this core did not confirm it.")
    elif report.get("budgets", {}).get("over_before_cuts"):
        note = (" The faces alone are over the polygon limit before any cut, so no cut rule can"
                " help (relaxed order not tried): use fewer or merged faces.")
    if not report.get("ok"):
        _set_report(report, face_ids=face_ids)
        first = (report.get("errors") or [{"code": "NOT_OK", "msg": ""}])[0]
        msg = bsp_adapter.failure(first, report, options['bsp_repair'])
        if tried and confirmed:
            msg += " A relaxed drawing order did not fit either."
    elif err is not None:
        report.setdefault("errors", []).append({"code": "WRITER", "polys": [], "msg": str(err)})
        _set_report(report, face_ids=face_ids)
        msg = (f"Model too big ({err}). Nothing written. Reduce the faces (Decimate, lower Subdivision level)"
               " or split the model." if isinstance(err, writer.BudgetError) else
               f"The .bin could not be written ({err}). Nothing written.")
        if tried and confirmed:
            msg += " A relaxed drawing order did not fit either."
    else:
        write_file(file_path, bin_bytes)
        _set_report(report, bin_bytes, face_ids)
        LAST_REPORT["relaxed"] = bsp_adapter.relaxed_line(report)
        if LAST_REPORT["relaxed"]:
            LAST_REPORT["lines"].append(("info: " if bsp_adapter.relaxed_clean(report) else "warning: ")
                                        + LAST_REPORT["relaxed"])
            # the panel hides "warning: " lines and shows messages; without ORDER_RELAXED none says it
            if not any(w.get("code") == "ORDER_RELAXED" for w in report.get("warnings", [])):
                LAST_REPORT["messages"].append({"level": "WARNING", "polys": [],
                                                "text": bsp_adapter.relaxed_plain(report)})
        return ("", {'FINISHED'})
    if note:
        LAST_REPORT["lines"].append(note.strip())
    return (msg, {'CANCELLED'})
