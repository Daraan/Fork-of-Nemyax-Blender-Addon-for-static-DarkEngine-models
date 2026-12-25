"""Encode numbered PNG frames to an MP4 (H.264) with Blender's own video output. No ffmpeg needed.

    blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/encode_clip.py -- \
        FRAMES_DIR OUT.mp4 [FPS] [LOOPS]

Frame sizes are cut to even numbers (yuv420). Written for Blender 5.3 and 4.5: 5.x needs
image_settings.media_type = "VIDEO" before the file format.
"""
import os
import sys

import bpy

src, out, *rest = sys.argv[sys.argv.index("--") + 1:]
fps, loops = int(rest[0]) if rest else 12, int(rest[1]) if len(rest) > 1 else 1
src = os.path.abspath(src)
names = sorted(n for n in os.listdir(src) if n.endswith(".png")) * loops
scene = bpy.context.scene
editor = scene.sequence_editor_create()
strips = editor.strips if hasattr(editor, "strips") else editor.sequences
strip = strips.new_image("frames", os.path.join(src, names[0]), 1, 1, fit_method="ORIGINAL")
for n in names[1:]:
    strip.elements.append(n)
width, height = strip.elements[0].orig_width, strip.elements[0].orig_height
render = scene.render
render.resolution_x, render.resolution_y, render.resolution_percentage = width // 2 * 2, height // 2 * 2, 100
render.fps, render.fps_base = fps, 1.0
scene.frame_start, scene.frame_end = 1, len(names)
scene.view_settings.view_transform = "Standard"
render.use_stamp = False
for prop in render.bl_rna.properties:  # the "stamp" data is also written as file metadata, .blend path included
    if prop.identifier.startswith("use_stamp_") and not prop.is_readonly:
        setattr(render, prop.identifier, False)
if hasattr(render.image_settings, "media_type"):
    render.image_settings.media_type = "VIDEO"
render.image_settings.file_format = "FFMPEG"
render.ffmpeg.format, render.ffmpeg.codec = "MPEG4", "H264"
render.ffmpeg.constant_rate_factor, render.ffmpeg.ffmpeg_preset = "MEDIUM", "BEST"
render.use_file_extension = False
render.filepath = os.path.abspath(out)
bpy.ops.render.render(animation=True)
print(f"{len(names)} frames, {len(names) / fps:.1f} s, {os.path.getsize(out) // 1024} KB")
