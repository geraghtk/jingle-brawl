"""Render board-free character sprites from the shared Blender models, viewed from the village camera."""
from pathlib import Path
import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[3]
art = root / 'web/public/art'
for kind in ('elf', 'snowman', 'penguin', 'reindeer', 'polar_bear', 'gingerbread'):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(art / 'snowcross' / (kind + '.glb')))
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj.type == 'ARMATURE':
            obj.data.pose_position = 'REST'
    scene.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    bounds = [mesh.matrix_world @ vert.co for obj in scene.objects if obj.type == 'MESH'
              for mesh in [obj.evaluated_get(graph)] for vert in mesh.data.vertices]
    center = Vector([(max(v[i] for v in bounds) + min(v[i] for v in bounds)) / 2 for i in range(3)])
    bpy.ops.object.camera_add(location=center + Vector((2.2, 5, 2.2)))
    cam = bpy.context.object
    cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.type = 'ORTHO'
    bpy.context.view_layer.update()
    coords = [cam.matrix_world.inverted() @ v for v in bounds]
    cam.data.ortho_scale = 1.04 * max(max(v[i] for v in coords)-min(v[i] for v in coords) for i in (0, 1))
    offset = Vector([(max(v[i] for v in coords) + min(v[i] for v in coords)) / 2 for i in (0, 1)] + [0])
    cam.location += cam.rotation_euler.to_matrix() @ offset
    scene.camera = cam
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 8
    scene.world = bpy.data.worlds.new('Snow light')
    scene.world.color = (.55,.55,.55)
    bpy.ops.object.light_add(type='AREA', location=center + Vector((2, 4, 5)))
    light = bpy.context.object
    light.rotation_euler = (center - light.location).to_track_quat('-Z','Y').to_euler()
    light.data.energy = 520
    light.data.shape = 'DISK'
    light.data.size = 4
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = 256
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = str(art / 'village/defenders' / (kind + '.png'))
    bpy.ops.render.render(write_still=True)

    # Transparent space below the mesh makes the feet float above the team marker.
    # Measure the rendered silhouette (some wardrobe geometry is transparent).
    image = bpy.data.images.load(scene.render.filepath)
    width, height = image.size
    alpha = image.pixels[3::4]
    visible = [i for i, a in enumerate(alpha) if a > 0.05]
    left, right = min(i % width for i in visible), max(i % width for i in visible)
    bottom, top = min(i // width for i in visible), max(i // width for i in visible)
    scene.render.use_border = scene.render.use_crop_to_border = True
    size = min(width, height, max(right-left, top-bottom) + 5)
    x = max(0, min(width-size, (left+right-size)//2))
    y = max(0, min(height-size, bottom-2))
    scene.render.border_min_x, scene.render.border_max_x = x/width, (x+size)/width
    scene.render.border_min_y, scene.render.border_max_y = y/height, (y+size)/height
    bpy.ops.render.render(write_still=True)
