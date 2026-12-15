"""Review renders of a rebuilt rider, dressed from the wardrobe as the game dresses it.

  blender --background --python tools/art/snowcross/v2/dressed_review.py -- --glb FILE --kind elf --out DIR
          [--pieces hat_elf,scarf_striped,goggles_classic,board_stripe] [--team #d8262e] [--px 768] [--only front,face]

Imports the rider and the v2 wardrobe.glb (read only), fits each named piece by v2/wardrobe_fit.py and binds it to the rider's
armature by bone name, then renders: front (looking at the face, along the hill), side (the toe side), back (behind
the head), heel (the bib side), three (three-quarter), face (close), ride (the ride action, three-quarter), chase.
"""
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rider_common import preview_bib  # noqa: E402
sys.path.insert(0, HERE)
import wardrobe_fit as W  # noqa: E402  (v2's)

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
GLB = arg('--glb')
KIND = arg('--kind')
OUT = arg('--out')
WARDROBE = arg('--wardrobe', r'C:/Users/Kevin/Art/yd-3d-review/wardrobe/wardrobe.glb')     # (the v2 wardrobe)
PIECES = [p for p in arg('--pieces', ','.join(v for k, v in W.DEFAULTS[KIND].items())).split(',') if p]
TEAM = arg('--team', '#d8262e')
PX = int(arg('--px', 768))
ONLY = arg('--only')


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


def gl_to_bl(v):
    return Vector((v[0], -v[2], v[1]))


def slot_of(name):
    return next((k for k, v in W.PIECES.items() if name in v), None)


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
preview_bib()
rig = bpy.data.objects['Rig']
rig.name = 'CharRig'
before = set(bpy.data.objects)
acts_before = set(bpy.data.actions)
if PIECES:
    bpy.ops.import_scene.gltf(filepath=WARDROBE)
new = [o for o in bpy.data.objects if o not in before]
for o in new:
    if o.type != 'MESH':
        continue
    slot = slot_of(o.name)
    if slot is None or o.name not in PIECES:
        bpy.data.objects.remove(o)
        continue
    o.data.transform(o.matrix_world)
    if slot != 'board':
        f = W.fit_of(KIND, slot, o.name)
        sx, sy, sz = f['scale']
        P = rig.data.bones[W.FIT_BONES[slot]].head_local.copy()
        o.data.transform(Matrix.Translation(P + gl_to_bl(f['offset'])) @ Matrix.Diagonal((sx, sz, sy, 1.0)) @ Matrix.Translation(-P))
    o.parent = rig
    o.matrix_world = Matrix()
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    o.modifiers.new('Rig', 'ARMATURE').object = rig
for o in list(bpy.data.objects):
    if o.type == 'ARMATURE' and o is not rig:
        bpy.data.objects.remove(o)
for a in set(bpy.data.actions) - acts_before:
    bpy.data.actions.remove(a)
for m in bpy.data.materials:
    if m.name.split('.')[0] == 'team' and m.node_tree:
        b = m.node_tree.nodes.get('Principled BSDF')
        if b:
            b.inputs['Base Color'].default_value = hexc(TEAM)

sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x = sc.render.resolution_y = PX
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w')
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes['Background']
bg.inputs['Color'].default_value = hexc('#e6e6e8')
bg.inputs['Strength'].default_value = 1.0
for name, energy, ang, rot in (('sun', 3.0, 20, (50, 10, 150)), ('fill', 1.2, 40, (60, 0, -30)), ('rim', 0.8, 30, (70, 0, 60))):
    Ld = bpy.data.lights.new(name, 'SUN')
    Ld.energy = energy
    Ld.angle = math.radians(ang)
    lo = bpy.data.objects.new(name, Ld)
    sc.collection.objects.link(lo)
    lo.rotation_euler = tuple(math.radians(a) for a in rot)
try:
    sc.eevee.taa_render_samples = 32
except Exception:
    pass
cd = bpy.data.cameras.new('cam')
cam = bpy.data.objects.new('cam', cd)
sc.collection.objects.link(cam)
sc.camera = cam

ad = rig.animation_data or rig.animation_data_create()
for tr in list(ad.nla_tracks):
    ad.nla_tracks.remove(tr)


def use(name, frame):
    act = bpy.data.actions.get(name) or next(a for a in bpy.data.actions if a.name.startswith(name))
    ad.action = act
    try:
        if act.slots and ad.action_slot is None:
            ad.action_slot = act.slots[0]
    except AttributeError:
        pass
    sc.frame_set(frame)


def rest():
    ad.action = None
    for pb in rig.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.scale = (1, 1, 1)
    sc.frame_set(0)


Z = 1.02
VIEWS = {
    # name: (location, target, ortho scale or None, lens)
    'front': ((0.03, 6.0, Z), (0.03, 0.0, Z), 2.3, 0),
    'side': ((6.0, 0.0, Z), (0.0, 0.0, Z), 2.3, 0),
    'back': ((0.03, -6.0, Z), (0.03, 0.0, Z), 2.3, 0),
    'heel': ((-6.0, 0.0, Z), (0.0, 0.0, Z), 2.3, 0),
    'three': ((3.6, 4.6, 1.5), (0.02, 0.05, Z), None, 62),
    'face': ((0.03, 6.0, 1.45), (0.03, 0.0, 1.45), 0.95, 0),
    'faceside': ((4.0, 4.0, 1.45), (0.03, 0.0, 1.45), 1.0, 0),
    'ride': ((3.6, 4.6, 1.5), (0.02, 0.05, 0.9), None, 62),
    'chase': ((0.0, -6.0, 2.7), (0.0, 0.0, 0.85), None, 85),
}


def look(view):
    loc, target, ortho, lens = VIEWS[view]
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    if ortho:
        cd.type = 'ORTHO'
        cd.ortho_scale = ortho
    else:
        cd.type = 'PERSP'
        cd.lens = lens


os.makedirs(OUT, exist_ok=True)
for view in VIEWS:
    if ONLY and view not in ONLY.split(','):
        continue
    if view in ('ride', 'chase'):
        use('ride', 12)
    else:
        use('ride', 0)
    look(view)
    sc.render.filepath = os.path.join(OUT, view + '.png')
    bpy.ops.render.render(write_still=True)
    print('SHOT', sc.render.filepath)
