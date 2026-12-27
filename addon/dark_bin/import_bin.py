"""Blender side of the importer: .bin -> IR (bin_to_ir.py) -> objects, materials, images.

The file is read and converted completely before anything is created, so a damaged file leaves the
scene as it was. Light normals become custom normals (or the faces stay flat), and the BSP cuts
are undone by unsplit.py.
"""

import glob
import math
import os
import re
import struct

import bmesh
import bpy
import mathutils as mu

from . import bin_to_ir, binreader, export_bin, gifread, material_import, unsplit

FLAT_ANGLE = 0.01  # radians, "Merge flat faces"
UV_EPS = 1e-3
JOINT_PROP = "dark_joint"
LIGHT_LAYER = "dark_light"
OPTIONS = {'use_collections': True, 'fancy_txtrepl': True, 'support_3ds_export': False,
           'undo_cuts': True, 'custom_normals': True, 'merge_flat': False, 'dbl_pairs': False,
           'material_files': True}


class ImportFailed(Exception):
    """Message for the user; nothing was created."""


def load_ir(file_path, options, lines):
    """Read and convert the file. No bpy data is touched."""
    try:
        with open(file_path, "rb") as f:
            data = f.read()
    except OSError as e:
        raise ImportFailed(f"Cannot read the file: {e.strerror}") from e
    if data[:4] == b"LGMM":
        raise ImportFailed("This is an AI mesh (LGMM). Only static models can be imported")
    if data[:4] != b"LGMD":
        raise ImportFailed("This is not a Dark Engine model (.bin)")
    try:
        m = binreader.read_bin(data)
        polygons, orphans = bin_to_ir.subobject_polygons(m)
        lines.append(f"{len(m['polygons'])} faces, {len(m['subobjects'])} object(s) in the file")
        if orphans:
            lines.append(f"{orphans} face(s) left out: no node draws them")
        polygons = [[m["polygons"][i] for i in idx] for idx in polygons]
        if options['undo_cuts']:
            polygons, stats = unsplit.undo_cuts(m)
            real = any(n["type"] == binreader.NODE_SPLIT and any(m["normals"][n["norm"]])
                       for n in m["nodes"])
            if stats["rule"] != "none":
                lines.append(f"BSP cuts undone: {stats['before'] - stats['after']}, faces now {stats['after']}")
            if stats["kept"]:
                lines.append(f"{stats['kept']} edge(s) kept: they look like cuts, but also like the model's own")
            if stats["rule"] == "loose":
                lines.append("The file is from another tool: cuts were found by straight edges only")
            elif stats["rule"] == "none" and real and not options['merge_flat']:
                lines.append("No BSP cuts found, nothing to undo")
        ir = bin_to_ir.to_ir(m, polygons)
    except struct.error as e:
        raise ImportFailed("The file is damaged: it ends too early or an offset is wrong") from e
    except (binreader.BinFormatError, IndexError) as e:
        raise ImportFailed(f"The file is damaged or not supported: {e}") from e
    if options['dbl_pairs']:
        n = bin_to_ir.pairs_to_double_sided(ir)
        lines.append(f"Double-sided faces: {n} back face(s) replaced by the material property DBL")
    bare = sum("untextured" in p for s in ir["subobjects"] for p in s["polygons"])
    if bare:
        lines.append(f"{bare} face(s) have a colour, no texture. An export writes them as textured")
    return ir


# --- images and materials --------------------------------------------------------------------

def _check_name(img, name, lines):
    if name not in (img.name, export_bin.texture_name(img.name)):
        lines.append(f"Texture {name}: the name is taken by another image. This one is called"
                     f" {img.name}, and an export writes that name")


def _placeholder(name, kind, lines):
    for img in bpy.data.images:
        if name in (img.name, export_bin.texture_name(img.name)) and img.source == 'GENERATED':
            return img
    img = bpy.data.images.new(name, 1024, 1024)
    img.generated_type = kind
    _check_name(img, name, lines)
    return img


def find_texture(dir_path, img_name):
    """The file in a txt / txt16 folder beside the model with this base name, any extension.
    A GIF (we read it ourselves) only without a picture that Blender reads, a PCX only if there is nothing else."""
    base = os.path.splitext(img_name)[0].lower()
    found = []
    for folder in reversed(material_import.folders(dir_path)):  # txt first
        found += [f for f in glob.glob(os.path.join(glob.escape(folder), "*.???"))
                  if os.path.splitext(os.path.basename(f))[0].lower() == base and not f.lower().endswith(".mtl")]
    return min(found, default=None, key=lambda f: (os.path.splitext(f)[1].lower() not in bpy.path.extensions_image,
                                                 not f.lower().endswith(".gif")))


def load_img(file_path, img_name, options, lines):
    """The image of a texture name. It keeps the name from the file, because the exporter writes
    the image's name as the texture name."""
    low = img_name.lower()
    if options['fancy_txtrepl'] and low.startswith('replace') and low[7:8].isdigit():
        img = _placeholder(img_name, 'COLOR_GRID', lines)
        try:  # just visual, to tell the textures apart; the names differ between Blender versions
            img.colorspace_settings.name = {'1': 'Filmic Log', '2': 'Linear Rec.709'}.get(
                os.path.splitext(low)[0][-1], img.colorspace_settings.name)
        except TypeError:
            pass
        return img
    path = find_texture(os.path.dirname(file_path), img_name)
    if path is None:
        lines.append(f"Texture {img_name}: no file in txt or txt16, placeholder used")
        return _placeholder(img_name, 'UV_GRID', lines)
    for img in bpy.data.images:
        if export_bin.IMPORTED not in img and img_name in (img.name, export_bin.texture_name(img.name)) and bpy.path.abspath(img.filepath) == path:
            return img
    why = ""
    try:
        if path.lower().endswith(".gif"):
            img = material_import.gif_image(path)
            lines.append(material_import.gif_note(path))
        else:
            img = bpy.data.images.load(path)
            if not img.size[0]:  # no error for a file that is no picture
                bpy.data.images.remove(img)
                img = None
    except gifread.Broken as e:
        img, why = None, f" (broken GIF: {e})"
    except (OSError, RuntimeError):
        img = None
    if img is None:
        lines.append(f"Texture {img_name}: Blender cannot read {path}{why}, placeholder used")
        return _placeholder(img_name, 'BLANK', lines)
    old = bpy.data.images.get(img_name)
    if old and old.source == 'GENERATED' and not old.is_dirty:  # placeholder of an earlier import
        old.user_remap(img)
        bpy.data.images.remove(old)
    img.name = img_name
    _check_name(img, img_name, lines)
    return img


def create_texture(img):
    # Optional: textures are not needed anymore but good to manage images.
    name = "TEX for " + img.name.lower()
    if name not in bpy.data.textures:
        tex = bpy.data.textures.new(name=name, type='IMAGE')
        tex.image = img
        tex.use_fake_user = True


def _principled(mat):
    return next((n for n in mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)


def _fits(mat, want):
    """An existing material that the exporter would write with the values of the file."""
    if mat.name != want["name"] and mat.name.rpartition(".")[0] != want["name"]:
        return False
    if mat.node_tree is None or _principled(mat) is None:
        return False
    base = _principled(mat).inputs["Base Color"]
    if "color" in want:
        if base.is_linked or any(abs(a - b) > 1e-3 for a, b in zip(base.default_value, want["color"])):
            return False
    elif not (base.is_linked and getattr(base.links[0].from_node, "image", None)):
        return False
    have = export_bin.material_ir(mat, {'node_texture': "color" not in want})
    return (("color" in want or have["name"] == want["name"])
            and all(bool(have.get(k)) == bool(want.get(k)) for k in ("bright", "double_sided"))
            and abs(have["alpha"] - want["alpha"]) < 1e-4
            and abs(min(1.0, have["emission"]) - want["emission"]) < 1e-4)  # as the exporter writes it


def make_material(want, file_path, options, lines):
    # custom normals: the file's light normals are the mesh's; From Blender exports them again
    shader = "BLENDER" if options['custom_normals'] else "FOLLOW"
    fits = [m for m in bpy.data.materials if _fits(m, want) and getattr(m, "dark_shader", shader) == shader]
    mtl = None
    if options['material_files'] and "color" not in want:
        mtl = material_import.load(os.path.dirname(file_path), want["name"], find_texture(os.path.dirname(file_path), want["name"]), lines)
    # one that an .mtl was applied to shows maps that this file does not have
    for mat in [m for m in fits if export_bin.IMPORTED not in m] if mtl is None else ():
        if "color" not in want:
            tex = _principled(mat).inputs["Base Color"].links[0].from_node
            if tex.image.source == 'GENERATED':  # the texture file may be there by now
                tex.image = load_img(file_path, want["name"], options, lines)
                if tex.image.source != 'GENERATED':
                    tex.label = ""
        return mat
    mat = bpy.data.materials.new(want["name"])
    mat.dark_shader = shader
    renamed = f"Material {want['name']} exists with other values. New one: {mat.name}"
    if mat.name != want["name"] and mtl is None:
        lines.append(renamed)
    if mat.node_tree is None:  # Blender < 5.0
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    inputs = _principled(mat).inputs
    for n in nodes:  # Blender's two at x -200 and 200 would sit under the nodes made here, left of x = 0
        n.location = (10, 300) if n.bl_idname == 'ShaderNodeBsdfPrincipled' else (350, 300)
    inputs["Alpha"].default_value = want["alpha"]
    for key, prop in (("bright", "bright"), ("double_sided", "DBL")):
        if want.get(key):
            mat[prop] = 1
    # The exporter reads the Strength of an emission node behind Shader to RGB.
    emission = nodes.new('ShaderNodeEmission')
    emission.inputs['Strength'].default_value = want["emission"]
    converter = nodes.new('ShaderNodeShaderToRGB')
    links.new(emission.outputs['Emission'], converter.inputs['Shader'])
    links.new(converter.outputs['Color'], inputs['Emission Color'])
    inputs['Emission Strength'].default_value = 1.0
    converter.hide = True
    converter.location = [-150, -170]
    emission.location = [-350, -160]
    emission.width = 200
    emission.label = "Emission: Strength value only"
    if "color" in want:
        inputs["Base Color"].default_value = (*want["color"], 1.0)
        return mat
    tex = nodes.new('ShaderNodeTexImage')
    tex.location = [-350, 350]
    tex.image = load_img(file_path, want["name"], options, lines)
    create_texture(tex.image)
    if tex.image.source == 'GENERATED':
        tex.label = "IMAGE NOT FOUND"
    links.new(tex.outputs['Color'], inputs["Base Color"])
    if mtl:
        material_import.apply(mat, mtl, tex, want["emission"], lines)
        same = next((m for m in fits if material_import.look(m) == material_import.look(mat)), None)
        if same:
            bpy.data.materials.remove(mat)
            return same
        if mat.name != want["name"]:
            lines.append(renamed)
    return mat


# --- meshes ----------------------------------------------------------------------------------

def _uv_map(face, uv):
    """The affine map position -> UV of a face, from its largest corner triangle."""
    loops = face.loops
    a = loops[0]
    best = max(((b, c) for i, b in enumerate(loops[1:-1], 1) for c in loops[i + 1:]),
               key=lambda t: (t[0].vert.co - a.vert.co).cross(t[1].vert.co - a.vert.co).length_squared)
    e, f = (x.vert.co - a.vert.co for x in best)
    ee, ef, ff = e.dot(e), e.dot(f), f.dot(f)
    det = ee * ff - ef * ef
    if not det:
        return None
    ua, ub, uc = (x[uv].uv for x in (a, *best))

    def at(p):
        r = p - a.vert.co
        s, t = (r.dot(e) * ff - r.dot(f) * ef) / det, (r.dot(f) * ee - r.dot(e) * ef) / det
        return ua + s * (ub - ua) + t * (uc - ua)
    return at


def _may_merge(edge, uv, light):
    """Texture and light run on over the edge between two flat neighbours."""
    f, g = edge.link_faces
    if light:
        for v in edge.verts:
            a, b = (next(x for x in face.loops if x.vert is v)[light] for face in (f, g))
            if (a - b).length > 1e-3:
                return False
    maps = [(_uv_map(f, uv), g), (_uv_map(g, uv), f), (_uv_map(f, uv), f)]
    return all(m and all((m(x.vert.co) - x[uv].uv).length <= UV_EPS for x in face.loops)
               for m, face in maps)


def merge_flat(bm, uv, light):
    """Limited Dissolve, but the UV direction and the light normals must fit too. Its own UV
    check sees only seams, so edges that do not fit are made seams for the moment."""
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(math.pi) <= FLAT_ANGLE:
            e.seam = not _may_merge(e, uv, light)
    bmesh.ops.dissolve_limit(bm, angle_limit=FLAT_ANGLE, use_dissolve_boundaries=False,
                             verts=bm.verts[:], edges=bm.edges[:], delimit={'MATERIAL', 'UV', 'SEAM'})
    bmesh.ops.connect_verts_concave(bm, faces=bm.faces[:])
    for e in bm.edges:
        e.seam = False


def make_mesh(sub, materials, options):
    """materials: all of the model's. The mesh gets those it uses."""
    mesh = bpy.data.meshes.new(sub["name"])
    slots = sorted({p["mat"] for p in sub["polygons"]})
    for s in slots:
        mesh.materials.append(materials[s])
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    light = bm.loops.layers.float_vector.new(LIGHT_LAYER) if options['custom_normals'] else None
    verts = {}
    for p, layer in zip(sub["polygons"], bin_to_ir.layers(sub["polygons"])):
        corners = []
        for v in p["v"]:
            if (layer, v) not in verts:
                verts[layer, v] = bm.verts.new(sub["vertices"][v])
            corners.append(verts[layer, v])
        try:
            face = bm.faces.new(corners)
        except ValueError:  # a corner twice in one face
            face = bm.faces.new([bm.verts.new(v.co) for v in corners])
        face.material_index = slots.index(p["mat"])
        face.smooth = light is not None
        for loop, (u, v), n in zip(face.loops, p["uv"], p["ln"]):
            loop[uv].uv = (u, 1 - v)
            if light:
                loop[light] = n
    bm.normal_update()
    if options['merge_flat']:
        merge_flat(bm, uv, light)
    normals = [loop[light].normalized() for f in bm.faces for loop in f.loops] if light else None
    if light:
        bm.loops.layers.float_vector.remove(light)
    bm.to_mesh(mesh)
    bm.free()
    if normals:
        mesh.normals_split_custom_set(normals)
    return mesh


# --- objects ---------------------------------------------------------------------------------

def _model_box(ir):
    """Bounding box of the vertices with every joint at rest."""
    world, points = [], []
    for s in ir["subobjects"]:
        mtx = mu.Matrix.Identity(4) if s["parent"] is None else world[s["parent"]] @ mu.Matrix(s["matrix"])
        world.append(mtx)
        points += [mtx @ mu.Vector(v) for v in s["vertices"]]
    if not points:
        return None
    return [min(c) for c in zip(*points)], [max(c) for c in zip(*points)]


def make_bbox(ir, collection):
    """An object "bbox", which the exporter uses as the box, if the file's box is not simply that
    of the mesh."""
    lo, hi = ir["bbox"]["min"], ir["bbox"]["max"]
    box = _model_box(ir)
    size = max((b - a for a, b in zip(lo, hi)), default=0.0)
    if box and all(abs(a - b) <= 1e-4 * size for a, b in zip(lo + hi, box[0] + box[1])):
        return
    mesh = bpy.data.meshes.new("bbox")
    mesh.from_pydata([lo, hi], [(0, 1)], [])
    obj = bpy.data.objects.new("bbox", mesh)
    obj.display_type = 'BOUNDS'
    collection.objects.link(obj)


def _oldschool_axis(obj, char, motion, collection):
    # XX must be replaced by the parent, but we don't have that info yet.
    # TODO: Angles in Gon/4?
    lo = int(motion["min"] / math.pi * 50) or "00"
    hi = int(motion["max"] / math.pi * 50) or "00"
    mesh = bpy.data.meshes.new(f"{char}{obj.name[2:4]}XX{hi}{lo}")
    mesh.from_pydata([(0, 0, 0), (obj.dimensions[0], 0, 0)], [(0, 1)], [])
    axis = bpy.data.objects.new(mesh.name, mesh)
    axis.parent = obj
    axis.show_axis = True
    axis.show_in_front = True
    collection.objects.link(axis)


def make_vhot(vhot, sub, obj, collection, options):
    if options['support_3ds_export']:  # a cube, for 3ds to bin
        mesh = bpy.data.meshes.new(f"@h{vhot['id']:02d}{sub['name']}")
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=0.075)
        bm.to_mesh(mesh)
        bm.free()
        empty = bpy.data.objects.new(mesh.name, mesh)
        empty.display_type = 'BOUNDS'
    else:  # the exporter takes the first number in the name as the ID
        empty = bpy.data.objects.new(f"vhot{vhot['id']}", None)
        empty.empty_display_type = 'CUBE'
        empty.empty_display_size = 0.075
    collection.objects.link(empty)
    empty.parent = obj
    empty.location = vhot["pos"]
    empty.show_in_front = True


def make_objects(ir, file_path, options, lines):
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    collection = bpy.context.scene.collection
    if options['use_collections']:
        collection = bpy.data.collections.new(os.path.splitext(os.path.basename(file_path))[0])
        bpy.context.scene.collection.children.link(collection)
    materials = [make_material(w, file_path, options, lines) for w in ir["materials"]]
    objs = []
    for s in ir["subobjects"]:
        mesh = make_mesh(s, materials, options)
        obj = bpy.data.objects.new(s["name"] or "object", mesh)
        collection.objects.link(obj)
        if s["parent"] is not None:
            obj.parent = objs[s["parent"]]
            obj.matrix_basis = mu.Matrix(s["matrix"])
        motion = s["motion"]
        if motion["type"] != "none":
            slide = motion["type"] == "slide"
            limits = obj.constraints.new('LIMIT_LOCATION' if slide else 'LIMIT_ROTATION')
            limits.owner_space = 'LOCAL'
            limits.min_x, limits.max_x = motion["min"], motion["max"]
            obj[JOINT_PROP] = s["joint"]
            if options['support_3ds_export']:
                _oldschool_axis(obj, "@z" if slide else "@x", motion, collection)
            else:
                obj.show_axis = True
        for v in s["vhots"]:
            make_vhot(v, s, obj, collection, options)
        objs.append(obj)
    make_bbox(ir, collection)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        if o.name in bpy.context.view_layer.objects:
            o.select_set(True)
    if objs[0].name in bpy.context.view_layer.objects:
        bpy.context.view_layer.objects.active = objs[0]
    return objs


LAST = {"result": None, "lines": []}  # the last import, for the report panel: (level, sentence), lines


def result(file_path, lines, objs):
    """(level, sentence) of an import for the status bar and the panel."""
    text = "\n".join(lines)
    undone = re.search(r"^BSP cuts undone: (\d+)", text, re.M)
    missing = re.findall(r"^Texture (.+?): no file in txt or txt16", text, re.M)
    unreadable = re.findall(r"^Texture (.+?): Blender cannot read", text, re.M)
    maps = re.findall(r"^Material file .+?: (?:normal|specular) map (.+): no such file$", text, re.M)
    maps = list(dict.fromkeys(re.split(r"[\\/]", m)[-1] for m in maps))
    partly = list(dict.fromkeys(m[1] for line in lines if (m := re.match(r"Material file (.+?): ", line)) and (
        "Blender cannot read the" in line or line.endswith((". Not used", "txt16 or txt. Not loaded", "pixels. Not loaded")))))
    faces = sum(len(o.data.polygons) for o in objs)
    out = [f"Imported {os.path.basename(file_path)}: {faces} face{'s' * (faces != 1)}"
           + (f" ({undone[1]} cut{'s' * (undone[1] != '1')} undone)" if undone else "")]
    for kind, names in (("texture", missing), ("map", maps)):
        one = len(names) == 1
        if names:
            out.append(f"{len(names)} {kind}{'' if one else 's'} not found ({', '.join(names)}). Put"
                       f" {'it' if one else 'them'} into a folder txt16 or txt beside the .bin and import again")
    if unreadable:
        out.append(f"{len(unreadable)} texture{'s' * (len(unreadable) > 1)} Blender cannot read"
                   f" ({', '.join(unreadable)}): a placeholder is shown. Save a PNG copy beside {'it' if len(unreadable) == 1 else 'each'} and"
                   " import again")
    gifs = list(dict.fromkeys(re.findall(r"^GIF (.+?): Blender saves", text, re.M)))
    if gifs:
        out.append(f"Read from GIF: {', '.join(gifs)}. Blender saves {'it' if len(gifs) == 1 else 'each'} as .gif.png,"
                   " the GIF stays as it is")
    if partly:
        out.append(f"Not everything of {', '.join(partly)} was loaded. The report says why")
    return ("WARNING" if len(out) > 1 else "INFO"), ". ".join(out) + "."


def do_import(file_path, options):
    """Returns (report lines, objects). Raises ImportFailed before anything is created."""
    file_path = os.path.abspath(bpy.path.abspath(file_path))
    options, lines = {**OPTIONS, **options}, []
    ir = load_ir(file_path, options, lines)
    objs = make_objects(ir, file_path, options, lines)
    if options['merge_flat']:
        lines.append(f"Flat faces merged, faces now {sum(len(o.data.polygons) for o in objs)}")
    return lines, objs
