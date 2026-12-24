"""Blender side of the importer (main's io_scene_dark_bin.py 0.5.7 import code).

Ported to Blender 4.5+/5.x with the smallest changes: the Principled emission socket names, a
guarded colour space name, and GIF conversion parked (the old gif2png module needs
pkg_resources and a sys.path hack; images that need it import as blank images).
"""

import glob
import math
import os
from struct import unpack

import bmesh
import bpy
import mathutils as mu

###
### Import
###

class FaceImported:
    binVerts   = []
    binUVs     = []
    binMat     = None
    bmeshVerts = []

def aka(key, l):
    result = None
    for i in range(len(l)):
        if key == l[i][0]:
            result = (i,l[i])
            break
    return result

def get_uints(bs):
    spec = '<' + str(len(bs) // 4) + 'I'
    return list(unpack(spec, bs))

def get_ushorts(bs):
    spec = '<' + str(len(bs) // 2) + 'H'
    return list(unpack(spec, bs))

def get_floats(bs):
    spec = '<' + str(len(bs) // 4) + 'f'
    return list(unpack(spec, bs))

def get_string(bs):
    s = ""
    for b in bs:
        s += chr(b)
    result = ""
    for c in filter(lambda x: x!='\x00', s):
        result += c
    return result

class SubobjectImported(object):
    def __init__(self, bs, faceRefs, faces, materials, vhots):
        self.name   = get_string(bs[:8])
        self.motion, self.parm, self.min, self.max = unpack('<Biff', bs[8:21])
        self.child, self.next  = unpack('<hh', bs[69:73])
        self.xform = get_floats(bs[21:69])
        curVhotsStart, numCurVhots = get_ushorts(bs[73:77])
        self.vhots = vhots[curVhotsStart:curVhotsStart+numCurVhots]
        facesHere = [faces[addr] for addr in faceRefs]
        matsUsed = {}
        for f in facesHere:
            m = f.binMat
            if m != None:
                matsUsed[m] = materials[m]
        self.faces = facesHere
        self.matsUsed = matsUsed
    def matSlotIndexFor(self, matIndex):
        if matIndex != None:
            return list(self.matsUsed.values()).index(self.matsUsed[matIndex])
    def localMatrix(self):
        if all(map(lambda x: x == 0.0, self.xform)):
            return mu.Matrix.Identity(4)
        else:
            matrix = mu.Matrix()
            matrix[0][0], matrix[1][0], matrix[2][0] = self.xform[:3]
            matrix[0][1], matrix[1][1], matrix[2][1] = self.xform[3:6]
            matrix[0][2], matrix[1][2], matrix[2][2] = self.xform[6:9]
            matrix[0][3] = self.xform[9]
            matrix[1][3] = self.xform[10]
            matrix[2][3] = self.xform[11]
            return matrix

def prep_materials(matBytes, numMats, file_path):
    materials = {}
    stage1 = []
    stage2 = []
    for _ in range(numMats):
        matName = get_string(matBytes[:16])
        matSlot = matBytes[17]
        stage1.append((matSlot,matName))
        matBytes = matBytes[26:]
    if matBytes: # if there's aux data
        auxChunkSize = len(matBytes) // numMats
        for _ in range(numMats):
            clear, bright = get_floats(matBytes[:8])
            stage2.append((clear,bright))
            matBytes = matBytes[auxChunkSize:]
    else:
        for _ in range(numMats):
            stage2.append((0.0,0.0))
    for i in range(numMats):
        s, n = stage1[i]
        c, b = stage2[i]
        materials[s] = (n,c,b)
    return materials

def prep_vhots(vhotBytes):
    result = []
    while len(vhotBytes):
        result.append((
            unpack('<I', vhotBytes[:4])[0],
            list(get_floats(vhotBytes[4:16]))))
        vhotBytes = vhotBytes[16:]
    return result

def prep_verts(vertBytes):
    floats = list(get_floats(vertBytes))
    verts = []
    i = -1
    while floats:
        i += 1
        x = floats.pop(0)
        y = floats.pop(0)
        z = floats.pop(0)
        verts.append((i,(x,y,z)))
    return verts

def prep_uvs(uvBytes):
    floats = list(get_floats(uvBytes))
    uvs = []
    i = -1
    while floats:
        i += 1
        u = floats.pop(0)
        v = floats.pop(0)
        uvs.append(mu.Vector((u,v)))
    return uvs

def prep_faces(faceBytes, version):
    garbage = 9 + version # magic 12 or 13: v4 has an extra byte at the end
    faces = {}
    faceAddr = 0
    faceIndex = 0
    while len(faceBytes):
        matIndex = unpack('<H', faceBytes[2:4])[0]
        type = faceBytes[4] & 3
        num_verts = faceBytes[5]
        verts = get_ushorts(faceBytes[12:12+num_verts*2])
        uvs = []
        if type == 3:
            faceEnd = garbage + num_verts * 6
            uvs.extend(get_ushorts(faceBytes[12+num_verts*4:12+num_verts*6]))
        else:
            faceEnd = garbage + num_verts * 4
            matIndex = None
        face = FaceImported()
        face.binVerts = verts
        face.binUVs = uvs
        face.binMat = matIndex
        faces[faceAddr] = face
        faceAddr += faceEnd
        faceIndex += 1
        faceBytes = faceBytes[faceEnd:]
    return faces

def node_subobject(bs):
    return ([],bs[3:])

def node_vcall(bs):
    return ([],bs[19:])

def node_call(bs):
    facesStart = 23
    num_faces1 = unpack('<H', bs[17:19])[0]
    num_faces2 = unpack('<H', bs[21:facesStart])[0]
    facesEnd = facesStart + (num_faces1 + num_faces2) * 2
    faces = get_ushorts(bs[facesStart:facesEnd])
    return (faces,bs[facesEnd:])

def node_split(bs):
    facesStart = 31
    num_faces1 = unpack('<H', bs[17:19])[0]
    num_faces2 = unpack('<H', bs[29:facesStart])[0]
    facesEnd = facesStart + (num_faces1 + num_faces2) * 2
    faces = get_ushorts(bs[facesStart:facesEnd])
    return (faces,bs[facesEnd:])

def node_raw(bs):
    facesStart = 19
    num_faces = unpack('<H', bs[17:facesStart])[0]
    facesEnd = facesStart + num_faces * 2
    faces = get_ushorts(bs[facesStart:facesEnd])
    return (faces,bs[facesEnd:])

def prep_face_refs(nodeBytes):
    faceRefs = []
    while len(nodeBytes):
        nodeType = nodeBytes[0]
        if nodeType == 4:
            faceRefs.append([])
            process = node_subobject
        elif nodeType == 3:
            process = node_vcall
        elif nodeType == 2:
            process = node_call
        elif nodeType == 1:
            process = node_split
        elif nodeType == 0:
            process = node_raw
        else:
            return
        faces, newNodeBytes = process(nodeBytes)
        nodeBytes = newNodeBytes
        faceRefs[-1].extend(faces)
    return faceRefs

def prep_subobjects(subBytes, faceRefs, faces, materials, vhots):
    subs = []
    index = 0
    while len(subBytes):
        sub = SubobjectImported(
            subBytes[:93],
            faceRefs[index],
            faces,
            materials,
            vhots)
        subs.append(sub)
        index += 1
        subBytes = subBytes[93:]
    return subs

def parse_bin(binBytes, file_path):
    version = unpack('<I', binBytes[4:8])[0]
    bbox = get_floats(binBytes[24:48])
    numMats = binBytes[66]
    subobjOffset,\
    matOffset,\
    uvOffset,\
    vhotOffset,\
    vertOffset,\
    lightOffset,\
    normOffset,\
    faceOffset,\
    nodeOffset = get_uints(binBytes[70:106])
    materials  = prep_materials(binBytes[matOffset:uvOffset], numMats, file_path)
    uvs        = prep_uvs(binBytes[uvOffset:vhotOffset])
    vhots      = prep_vhots(binBytes[vhotOffset:vertOffset])
    verts      = prep_verts(binBytes[vertOffset:lightOffset])
    faces      = prep_faces(binBytes[faceOffset:nodeOffset], version)
    faceRefs   = prep_face_refs(binBytes[nodeOffset:])
    subobjects = prep_subobjects(
        binBytes[subobjOffset:matOffset],
        faceRefs,
        faces,
        materials,
        vhots)
    return (bbox,subobjects,verts,uvs,materials)

def build_bmesh(bm, sub, verts):
    faces = sub.faces
    for v in verts:
        bm.verts.new(v[1])
        bm.verts.index_update()
    for f in faces:
        bmVerts = []
        for oldIndex in f.binVerts:
            newIndex = aka(oldIndex, verts)[0]
            bm.verts.ensure_lookup_table()
            bmVerts.append(bm.verts[newIndex])
        bmVerts.reverse() # flip normal
        try:
            bm.faces.new(bmVerts)
            f.bmeshVerts = bmVerts
        except ValueError:
            extraVerts = []
            for oldIndex in reversed(f.binVerts):
                sameCoords = aka(oldIndex, verts)[1][1]
                ev = bm.verts.new(sameCoords)
                bm.verts.index_update()
                extraVerts.append(ev)
            bm.faces.new(extraVerts)
            f.bmeshVerts = extraVerts
        bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    for i in range(len(faces)):
        bmFace = bm.faces[i]
        binFace = faces[i]
        mi = sub.matSlotIndexFor(binFace.binMat)
        if mi != None:
            bmFace.material_index = sub.matSlotIndexFor(binFace.binMat)
    bm.edges.index_update()
    return

def assign_uvs(bm, faces, uvs):
    bm.loops.layers.uv.new()
    uvData = bm.loops.layers.uv.active
    for x in range(len(bm.faces)):
        bmFace = bm.faces[x]
        binFace = faces[x]
        loops = bmFace.loops
        binUVs = binFace.binUVs
        binUVs.reverse() # to match the face's vert direction
        for i in range(len(binUVs)):
            loop = loops[i]
            u, v = uvs[binUVs[i]]
            loop[uvData].uv = (u,1-v)
    return

def make_mesh(subobject, verts, uvs):
    faces = subobject.faces
    vertsSubset = []
    for f in faces:
        vertsSubset.extend([aka(v, verts)[1] for v in f.binVerts])
    vertsSubset = list(set(vertsSubset))
    bm = bmesh.new()
    build_bmesh(bm, subobject, vertsSubset)
    assign_uvs(bm, faces, uvs)
    mesh = bpy.data.meshes.new(subobject.name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh

def parent_index(index, subobjects):
    for i in range(len(subobjects)):
        if subobjects[i].next == index:
            return parent_index(i, subobjects)
        elif subobjects[i].child == index:
            return i
    return -1

# NEW adding bbox to new collection if enabled.
def make_bbox(coords, collection):
    bm = bmesh.new()
    v1 = bm.verts.new(coords[:3])
    v2 = bm.verts.new(coords[3:])
    e = bm.edges.new((v1, v2))
    mesh = bpy.data.meshes.new("bbox")
    bm.to_mesh(mesh)
    bm.free()
    bbox = bpy.data.objects.new(name="bbox", object_data=mesh)
    bbox.display_type = 'BOUNDS'
    collection.objects.link(bbox)
    return bbox

# NEW discarding file name extension for import.
# Always creating a generated texture with UV_GRID image if not found
# NEW : Returns image not texture!
def load_img(file_path, img_name, options):
    dir_path = os.path.dirname(file_path)
    # File name without extension
    img_noext, ext = os.path.splitext(img_name.lower())
    # Special for replace#
    if options['fancy_txtrepl'] and img_noext.startswith('replace'):
        try:
            num = int(img_noext[7]) # This could fail
            if not img_name in bpy.data.images:
                # Create fancy texture
                bpy.ops.image.new(name=img_name, generated_type='COLOR_GRID')
            img = bpy.data.images[img_name]
            # This is just visual to differentiate between the textures.
            try:
                if img_noext[-1] == "1":
                    img.colorspace_settings.name = 'Filmic Log'
                elif img_noext[-1] == "2":
                    img.colorspace_settings.name = 'Linear Rec.709'
            except TypeError:
                pass  # colour space names differ between Blender versions; purely visual
            return img
        except ValueError:
            pass # Fall back to standard import
    
    ps       = os.sep
    files    = []
    for n in (glob.glob(dir_path + ps + "*")):
        nl = os.path.split(n)[-1].lower()
        if ((nl == "txt") or (nl == "txt16")) and os.path.isdir(n):
            files.extend(glob.glob(n + ps + "*.???"))
    if not files:
        print("No txt folder or image file found. Using empty image for", img_name)
        bpy.ops.image.new(name=img_name, generated_type='UV_GRID')
        return bpy.data.images[img_name]
    img_file = None
    for f in files:
        fbase = os.path.splitext(os.path.split(f)[-1])[0]
        # Problem this could be blustn.png vs blustn
        # Using material / image without extension.
        if img_noext == fbase.lower():
            img_file = f
            break
    if not img_file:
        print(img_name, "not found in txt subfolders. Using empty image.")
        img = bpy.ops.image.new(name=img_name, generated_type='UV_GRID')
        return bpy.data.images[img_name]
    # Textures are not used anymore still keeping this around for a bit longer
    for t in bpy.data.textures:
        if t.type == 'IMAGE' and t.image != None and t.image.filepath == img_file:
            return t.image
    img = None
    # Already loaded images
    for i in bpy.data.images:
        if i.filepath == img_file:
            img = i
            break
    # Image already present    
    if img:
        return img
    # Making sure that the found texture is not a gif in case one was searched for.
    ext_found = os.path.splitext(img_file.lower())[1]
    if ext_found != ".gif" or not options['convert_gif']:
        if ext == ".gif" and ext_found != ".gif":
            print("Was searching for", img_name, " but found supported image type:", img_noext+ext_found)
        return bpy.data.images.load(img_file)   
    # Do gif conversion
    try:
        # Convert to png and import temporary file.
        # shortcut: gif2png is parked (see module docstring), so this always falls back to a
        # blank image; port a stdlib GIF decoder if GIF import matters.
        raise ImportError("GIF conversion is not available in this version")
        filename = gif2png(img_file, bpy.app.tempdir+"temp.png")
        try:
            # This should not fail but in case.
            img = bpy.data.images.load(filename)
        except Exception as e:
            print(e, "\nConversion of",img_file,"to", filename,"was successful but can't load file.")
            raise e
    except Exception as e:
        print(e, "Importer could not convert gif:", img_file, "Using blank image.")
        bpy.ops.image.new(name=img_name, generated_type='BLANK')
        img = bpy.data.images[img_name]
    else:
        print(img_name, 'found. Converted and packed as png.')
        img.pack()
        img.name = img_name
        img.source = 'FILE'
        img.filepath = img_file # So the above bpy.data.images check works.
    return img
            
def create_texture(img):
    # Optional textures are not needed anymore but good to manage images.
    if "TEX for " + img.name.lower() in bpy.data.textures:
        return bpy.data.textures["TEX for " + img.name.lower()]
    tex = bpy.data.textures.new(name="TEX for " + img.name.lower(), type='IMAGE')
    tex.image = img
    tex.use_fake_user = True
    return tex

def make_objects(object_data, file_path, options):
    bbox, subobjects, verts, uvs, mats = object_data
    objs = []
    # Making a collection out of the filename, alternative to old layers
    if (options['use_collections']):
        collection = bpy.data.collections.new(os.path.splitext(os.path.split(file_path)[-1])[0])
        bpy.context.scene.collection.children.link(collection)
    else:
        collection = bpy.context.scene.collection
   
    for s in subobjects:
        mesh = make_mesh(s, verts, uvs)
        obj = bpy.data.objects.new(name=mesh.name, object_data=mesh)
        obj.matrix_local = s.localMatrix()
        collection.objects.link(obj)
        
        if (s.motion):
            # For better visualization of the rotation axis
            if s.motion == 1:
                limits = obj.constraints.new(type='LIMIT_ROTATION')
                limits.owner_space = 'LOCAL'
                limits.min_x = s.min
                limits.max_x = s.max
                oldschool_char = "@x"
            elif s.motion == 2:
                limits = obj.constraints.new(type='LIMIT_LOCATION')
                limits.owner_space = 'LOCAL'
                limits.min_x = s.min
                limits.max_x = s.max
                oldschool_char = "@z"
            if options['support_3ds_export']:
                # Create axle for old school support
                # XX must be replaced by parent but we don't have that info yet.
                # TODO: Angles in Gon/4?
                min = int(s.min / math.pi * 50) or "00"
                max = int(s.max / math.pi * 50) or "00"
                mesh = bpy.data.meshes.new(oldschool_char 
                                            + obj.name[2:4] 
                                            + "XX"
                                            + str(max) + str(min))
                axis = bpy.data.objects.new(mesh.name, mesh)
                inv = obj.matrix_world.copy()
                inv.invert()
                # Vector as long as X, to be tested.
                trans = mu.Vector([obj.dimensions[0], 0.0, 0.0]) @ inv
                mesh.from_pydata([obj.matrix_world.translation, obj.matrix_world.translation + trans], [(0,1)], [])
                axis.parent = obj
                axis.show_axis = True
                axis.show_in_front = True
                collection.objects.link(axis)
            else:
                obj.show_axis = True
                
        for v in s.vhots:
            if not options['support_3ds_export']:
                vhot_name = s.name + "-vhot-" + str(v[0])
                vhot = bpy.data.objects.new(vhot_name, None)
                # Purely visual
                vhot.empty_display_type = 'CUBE'
                vhot.empty_display_size = 0.075
            else:
                # Create as a cube to for (future) 3ds to bin
                vhot_name = "@h" + ("0" + str(v[0]) if v[0] < 10 else str(v[0])) + s.name
                mesh = bpy.data.meshes.new(vhot_name)
                vhot = bpy.data.objects.new(vhot_name, mesh)
                # Create as cube
                bm = bmesh.new()
                bmesh.ops.create_cube(bm, size=0.075)
                bm.to_mesh(mesh)
                bm.free()
                vhot.display_type = 'BOUNDS'
                
            collection.objects.link(vhot)
            vhot.parent = obj
            vhot.location = v[1]
            vhot.show_in_front = True
                
        # Only select new object.
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode='EDIT') # initializes UVmap correctly
        mesh.uv_layers.new()
        for m in s.matsUsed.values():
            bpy.ops.object.material_slot_add()
            mat = None
            mat_name = m[0]
            for a in bpy.data.materials:
                if a.name == mat_name:
                    mat = a
                    break
            if not mat:
                mat = bpy.data.materials.new(mat_name)
                
            # NEW NODE IMPORT
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            # This is the main node for the interface Surface
            shaders = nodes['Principled BSDF'].inputs
            
            # 0 is no alpha value => opaque => alpha = 1
            if m[1] == 0.0:
                shaders["Alpha"].default_value = 1.0
            else:
                shaders["Alpha"].default_value = m[1]
            # For emission use nodes
            # Blender 4.0+: 'Emission Color' + 'Emission Strength' (2.83: 'Emission' only)
            if (not shaders['Emission Color'].is_linked):
                # Need a shader to RGB so it is displayed correctly
                emissionNode = nodes.new('ShaderNodeEmission')
                emissionNode.inputs['Strength'].default_value = m[2]
                converter = nodes.new('ShaderNodeShaderToRGB')
                mat.node_tree.links.new( emissionNode.outputs['Emission'], converter.inputs['Shader'])
                mat.node_tree.links.new( converter.outputs['Color'], shaders['Emission Color'])
                shaders['Emission Strength'].default_value = 1.0
                # Visual stuff
                converter.hide = True
                converter.location = [-150, -170]
                emissionNode.location = [-350, -160]
                emissionNode.width = 200
                emissionNode.label = "Emission: Strength value only"
            
            # Add image to new material
            if (not shaders["Base Color"].is_linked
                or shaders["Base Color"].links[0].from_node.image == None): # This allows reimport after deletion
                if (shaders["Base Color"].is_linked):
                    texNode = shaders["Base Color"].links[0].from_node
                else:
                    texNode = nodes.new('ShaderNodeTexImage')
                    texNode.location = [-350, 350]
                texNode.image = load_img(file_path, mat_name, options) # Always returns an image
                # Might be useful for management.
                create_texture(texNode.image)
                if (texNode.image.type == 'UV_TEST'):
                    texNode.label = "IMAGE NOT FOUND"
                mat.node_tree.links.new( texNode.outputs['Color'], shaders["Base Color"] )
            
            # End of new stuff apply mat to object
            obj.material_slots[-1].material = mat
        # Object Materials done
        objs.append(obj)
    for i in range(len(subobjects)):
        mum = parent_index(i, subobjects)
        if mum >= 0:
            objs[i].parent = objs[mum]
    make_bbox(bbox, collection)
    return {'FINISHED'}

def do_import(file_path, options):
    binData = open(file_path, 'r+b')
    binBytes = binData.read(-1)
    typeID = binBytes[:4]
    if typeID == b'LGMD':
        object_data = parse_bin(binBytes, file_path)
        msg = "File \"" + file_path + "\" loaded successfully."
        result = make_objects(object_data, file_path, options)
    elif typeID == b'LGMM':
        msg = "The Dark Engine AI mesh format is not supported."
        result = {'CANCELLED'}
    else:
        msg = "Cannot understand the file format."
        result = {'CANCELLED'}
    return (msg,result)

