"""Review renders for the v2 wardrobe: a v2 rider dressed from it as the game dresses it, or a piece alone.

  blender --background --python tools/art/snowcross/v2/wardrobe_review.py -- --kind elf --pieces hat_elf,scarf_striped
          --out DIR [--views front,three,chase,head,headside,headback] [--prefix elf_] [--wardrobe FILE.glb]
          [--riders DIR] [--pose rest|ride] [--team #d8262e] [--px 640]
  blender ... -- --alone hat_pom --out DIR [--views alone,alone_side]

The rider (RIDERS/<kind>/<kind>.glb) and the wardrobe (read only) are imported; each piece is fitted by
v2/wardrobe_fit.py (scaled about its slot's bone, then moved) and bound to the rider's armature by bone name. The team
colour is painted red (the sheets' red), the scarf red and white. Close views of the head frame the head bone.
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
import wardrobe_fit as W  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


REVIEW = r'C:\Users\Kevin\Art\yd-3d-review'
KIND = arg('--kind')
ALONE = arg('--alone')
OUT = arg('--out')
RIDERS = arg('--riders', REVIEW)
WARDROBE = arg('--wardrobe', os.path.join(REVIEW, 'wardrobe', 'wardrobe.glb'))
PIECES = [p for p in (arg('--pieces') or (ALONE or '')).split(',') if p]
if KIND and (not PIECES or PIECES == ['defaults']):                # (what the rider wears by habit)
    PIECES = [p for p in W.DEFAULTS[KIND].values() if p]
TEAM = arg('--team', '#d8262e')
PX = int(arg('--px', 640))
PREFIX = arg('--prefix', '')
POSE = arg('--pose', 'ride')
VIEWS = arg('--views', 'alone,alone_side' if ALONE else 'front,three,chase').split(',')
COLOURS = {'team': TEAM, 'scarf_main': '#d8262e', 'scarf_stripe': '#f4f6fb'}


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


def gl_to_bl(v):
    return Vector((v[0], -v[2], v[1]))


def slot_of(name):
    return next((k for k, v in W.PIECES.items() if name in v), None)


bpy.ops.wm.read_factory_settings(use_empty=True)
rig = None
if KIND:
    bpy.ops.import_scene.gltf(filepath=os.path.join(RIDERS, KIND, KIND + '.glb'))
    preview_bib()
    rig = bpy.data.objects['Rig']
    rig.name = 'CharRig'
before = set(bpy.data.objects)
acts_before = set(bpy.data.actions)
bpy.ops.import_scene.gltf(filepath=WARDROBE)
for o in [o for o in bpy.data.objects if o not in before]:
    if o.type != 'MESH':
        continue
    slot = slot_of(o.name)
    if slot is None or o.name not in PIECES:
        bpy.data.objects.remove(o)
        continue
    o.data.transform(o.matrix_world)
    if rig is not None:
        if slot != 'board':
            f = W.fit_of(KIND, slot, o.name)
            sx, sy, sz = f['scale']
            P = rig.data.bones[W.FIT_BONES[slot]].head_local.copy()
            o.data.transform(Matrix.Translation(P + gl_to_bl(f['offset'])) @ Matrix.Diagonal((sx, sz, sy, 1.0))
                             @ Matrix.Translation(-P))
        o.parent = rig
        o.matrix_world = Matrix()
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        o.modifiers.new('Rig', 'ARMATURE').object = rig
    else:
        o.parent = None
        o.matrix_world = Matrix()
        for m in list(o.modifiers):
            o.modifiers.remove(m)
for o in list(bpy.data.objects):
    if o.type == 'ARMATURE' and o is not rig:
        bpy.data.objects.remove(o)
for a in set(bpy.data.actions) - acts_before:
    bpy.data.actions.remove(a)
for m in bpy.data.materials:
    base = m.name.split('.')[0]
    if m.node_tree:
        b = m.node_tree.nodes.get('Principled BSDF')
        if b:
            if base in COLOURS:
                b.inputs['Base Color'].default_value = hexc(COLOURS[base])
            b.inputs['Roughness'].default_value = 0.6

sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x = sc.render.resolution_y = PX
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w')
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes['Background']
bg.inputs['Color'].default_value = hexc('#e8e8ea')
bg.inputs['Strength'].default_value = 1.0
for name, energy, ang, rot in (('sun', 2.8, 25, (50, 10, 150)), ('fill', 1.2, 50, (60, 0, -30)), ('rim', 0.9, 30, (70, 0, 60))):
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

if rig is not None:
    ad = rig.animation_data or rig.animation_data_create()
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)
    if POSE == 'rest':
        ad.action = None
        for pb in rig.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.scale = (1, 1, 1)
        sc.frame_set(0)
    else:
        act = bpy.data.actions.get(POSE) or next(a for a in bpy.data.actions if a.name.startswith(POSE))
        ad.action = act
        try:
            if act.slots and ad.action_slot is None:
                ad.action_slot = act.slots[0]
        except AttributeError:
            pass
        sc.frame_set(int(arg('--frame', 0)))
bpy.context.view_layer.update()


def head_centre():
    pb = rig.pose.bones['head']                     # (the head's centre: 0.27 above the head bone's root)
    return rig.matrix_world @ pb.matrix.translation + Vector((0, 0, 0.27))


def bounds():
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in bpy.data.objects:
        if o.type == 'MESH':
            e = o.evaluated_get(dg)
            me = e.to_mesh()
            pts += [e.matrix_world @ v.co for v in me.vertices]
            e.to_mesh_clear()
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return pts, lo, hi


def frame_ortho(direction, pts, pad=1.12, centre=None, size=None):
    d = Vector(direction).normalized()
    c = centre if centre is not None else sum(pts, Vector()) / len(pts)
    q = d.to_track_quat('Z', 'Y')                  # the camera looks along -Z: it stands at c + d
    R = q.to_matrix()
    xs = [(R.transposed() @ (p - c)) for p in pts]
    w = max(p.x for p in xs) - min(p.x for p in xs)
    h = max(p.y for p in xs) - min(p.y for p in xs)
    mid = R @ Vector(((max(p.x for p in xs) + min(p.x for p in xs)) / 2, (max(p.y for p in xs) + min(p.y for p in xs)) / 2, 0))
    if centre is not None:
        mid = Vector()
    cam.location = c + mid + d * 8
    cam.rotation_euler = q.to_euler()
    cd.type = 'ORTHO'
    cd.ortho_scale = size or max(w, h) * pad


def persp(loc, target, lens):
    cam.location = loc
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    cd.type = 'PERSP'
    cd.lens = lens


os.makedirs(OUT, exist_ok=True)
pts, lo, hi = bounds()
for view in VIEWS:
    if view == 'alone':                              # three-quarter front, a little above
        frame_ortho((0.75, 1.0, 0.35), pts)
    elif view == 'alone_side':
        frame_ortho((1.0, -0.15, 0.25), pts)
    elif view == 'alone_top':
        frame_ortho((0.0, 0.0, 1.0), pts)
    elif view == 'alone_back':
        frame_ortho((-0.5, -1.0, 0.35), pts)
    elif view == 'front':
        frame_ortho((0, 1, 0.05), pts, centre=Vector((0.03, 0, 1.05)), size=2.45)
    elif view == 'three':
        persp((3.6, 4.6, 1.7), (0.02, 0.05, 1.0), 58)
    elif view == 'chase':                            # the race camera: behind the rider, low
        persp((0.0, -6.0, 1.6), (0.0, 0.0, 0.95), 62)
    elif view == 'chase_hi':
        persp((0.0, -6.0, 2.7), (0.0, 0.0, 0.85), 62)
    elif view == 'side':
        frame_ortho((1, 0, 0.05), pts, centre=Vector((0, 0, 1.05)), size=2.45)
    elif view == 'back':
        frame_ortho((0, -1, 0.05), pts, centre=Vector((0.03, 0, 1.05)), size=2.45)
    elif view.startswith('head'):
        c = head_centre() + Vector((0, 0, 0.08))
        print('HEADC', c)
        d = {'head': (0.0, 1.0, 0.12), 'headside': (1.0, 0.0, 0.1), 'headback': (0.0, -1.0, 0.25),
             'headheel': (-1.0, 0.0, 0.1), 'head34': (0.8, 1.0, 0.3), 'headtop': (0.15, 0.3, 1.0)}[view]
        frame_ortho(d, pts, centre=c, size=float(arg('--headsize', 1.05)))
    sc.render.filepath = os.path.join(OUT, PREFIX + view + '.png')
    bpy.ops.render.render(write_still=True)
    print('SHOT', sc.render.filepath)
