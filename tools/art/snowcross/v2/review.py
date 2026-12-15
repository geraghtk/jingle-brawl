"""Review renders for the v2 riders: the exported rider dressed from the game's wardrobe (as the game does it, with a
fit given by the rider script), rendered on a plain grey ground at front, side, back and three-quarter angles in the
rest pose, and in the ride pose. Writes PNGs with a transparent background (compare.py lays them under the sheet).

Used from inside a rider script after export():  review.render(OUT, SHOTS, fit, pieces, colours)
"""
import math
import os

import bpy
from mathutils import Matrix, Vector

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
# The riders need v2/wardrobe_fit.py even when review loads first.
sys.path.insert(0, HERE)
from rider_common import preview_bib  # noqa: E402
WARDROBE = r'C:/Users/Kevin/Art/yd-3d-review/wardrobe/wardrobe.glb'     # (the v2 wardrobe: v2/rider_wardrobe.py)
FIT_BONES = {'hat': 'head', 'scarf': 'neck', 'goggles': 'head'}
SLOTS = ('hat', 'scarf', 'goggles')


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


def gl_to_bl(v):
    return Vector((v[0], -v[2], v[1]))


def fit_matrix(P, f):
    """M = T(P + offset) S(scale) T(-P), in Blender's axes (the fit is written in the game's)."""
    sx, sy, sz = f['scale']
    S = Matrix.Diagonal((sx, sz, sy, 1.0))
    return Matrix.Translation(P + gl_to_bl(f['offset'])) @ S @ Matrix.Translation(-P)


def dress(glb, fit, pieces):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    preview_bib()
    rig = bpy.data.objects['Rig']
    rig.name = 'CharRig'
    before = set(bpy.data.objects)
    acts = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=WARDROBE)
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.type == 'MESH' and o.name in pieces:
            slot = next((s for s in SLOTS if o.name.startswith(s + '_')), None)
            o.data.transform(o.matrix_world)
            if slot:
                o.data.transform(fit_matrix(rig.data.bones[FIT_BONES[slot]].head_local.copy(), fit[slot]))
            o.parent = rig
            o.matrix_world = Matrix()
            for m in list(o.modifiers):
                o.modifiers.remove(m)
            mod = o.modifiers.new('Rig', 'ARMATURE')
            mod.object = rig
        else:
            bpy.data.objects.remove(o)
    for a in set(bpy.data.actions) - acts:
        bpy.data.actions.remove(a)
    return rig


def recolour(colours):
    for m in bpy.data.materials:
        base = m.name.split('.')[0]
        if base in colours and m.node_tree:
            b = m.node_tree.nodes.get('Principled BSDF')
            if b:
                b.inputs['Base Color'].default_value = hexc(colours[base])
        if m.node_tree:
            b = m.node_tree.nodes.get('Principled BSDF')
            if b:
                b.inputs['Roughness'].default_value = 0.55


def stage(px):
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE'
    sc.render.resolution_x = sc.render.resolution_y = px
    sc.render.film_transparent = True
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('w')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = hexc('#e6e8ec')
    bg.inputs['Strength'].default_value = 1.0
    for name, energy, ang, rot in (('key', 2.6, 30, (45, 0, 40)), ('fill', 1.2, 60, (60, 0, -60)), ('rim', 0.8, 40, (70, 0, 180))):
        Ld = bpy.data.lights.new(name, 'SUN')
        Ld.energy = energy
        Ld.angle = math.radians(ang)
        o = bpy.data.objects.new(name, Ld)
        sc.collection.objects.link(o)
        o.rotation_euler = tuple(math.radians(a) for a in rot)
    try:
        sc.eevee.taa_render_samples = 32
    except Exception:
        pass
    cd = bpy.data.cameras.new('cam')
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def aim(cam, loc, target, ortho=None, lens=60):
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    if ortho:
        cam.data.type = 'ORTHO'
        cam.data.ortho_scale = ortho
    else:
        cam.data.type = 'PERSP'
        cam.data.lens = lens


def pose(rig, name=None, frame=0):
    ad = rig.animation_data or rig.animation_data_create()
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)
    if name is None:
        ad.action = None
        for pb in rig.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_euler = (0, 0, 0)
            pb.scale = (1, 1, 1)
    else:
        act = bpy.data.actions.get(name) or next(a for a in bpy.data.actions if a.name.startswith(name))
        ad.action = act
        try:
            if act.slots and ad.action_slot is None:
                ad.action_slot = act.slots[0]
        except AttributeError:
            pass
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()


def render(glb, outdir, fit, pieces, colours, px=900):
    os.makedirs(outdir, exist_ok=True)
    rig = dress(glb, fit, pieces)
    recolour(colours)
    cam = stage(px)
    sc = bpy.context.scene
    T = (0.0, 0.0, 0.98)
    views = [
        # (tag, pose, camera, target, ortho)
        ('front', None, (0.03, 8, 0.98), T, 2.3),        # the face (it looks +Y, down the hill)
        ('side', None, (8, 0.0, 0.98), T, 2.3),          # toe side: the head in profile
        ('back', None, (0.03, -8, 0.98), T, 2.3),
        ('threequarter', None, (5.2, 5.6, 2.2), (0, 0, 1.0), 2.4),
        ('face', None, (0.6, 6, 1.5), (0.03, 0.0, 1.46), 0.95),
        ('faceside', None, (6, 0.02, 1.5), (0.03, 0.02, 1.46), 0.95),
        ('ride_front34', 'ride', (3.2, 4.6, 1.7), (0.02, 0.05, 0.9), None),
        ('ride_chase', 'ride', (0, -6, 2.7), (0, 0, 0.85), None),
        ('chase', 'ride', (0, -6, 1.6), (0, 0, 0.95), None),         # straight down the board's long axis, as the race camera
        ('ride_side', 'ride', (6, 0.0, 1.0), (0, 0, 0.85), None),
        ('tuck_chase', 'tuck', (0, -6, 2.7), (0, 0, 0.75), None),
        ('tuck_side', 'tuck', (6, 0.0, 1.0), (0, 0, 0.75), None),
        ('skid_side', 'skid', (6, 0.0, 1.0), (0, 0, 0.85), None),
        ('tuck_front34', 'tuck', (3.2, 4.6, 1.7), (0.02, 0.05, 0.8), None),
        ('air_front34', 'air', (3.2, 4.6, 1.9), (0.02, 0.05, 1.0), None),
        ('skid_chase', 'skid', (0, -6, 2.7), (0, 0, 0.85), None),
    ]
    for tag, act, loc, tgt, ortho in views:
        pose(rig, act, 12 if act in ('tuck', 'air', 'skid') else 0)
        aim(cam, loc, tgt, ortho, 70 if act else 60)
        sc.render.filepath = os.path.join(outdir, tag + '.png')
        bpy.ops.render.render(write_still=True)
        print('SHOT', sc.render.filepath)
