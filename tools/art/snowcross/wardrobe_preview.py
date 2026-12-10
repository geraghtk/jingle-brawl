"""North Pole Snowboard Cross: dress the riders from the wardrobe, as the game does, and render them.

  blender --background --python tools/art/snowcross/wardrobe_preview.py -- --out DIR [--chars elf,penguin] [--px 300]
                                                                            [--jobs hats,goggles,scarves,boards,defaults,bare,backs,legs]

For each character it imports the exported character file and the exported wardrobe.glb, and for every piece makes a
copy, applies the piece's fit (wardrobe_fit.py: M = T(P + offset) * S(scale) * T(-P), P the slot bone's rest head) to
its geometry and binds it by bone name to the character's own armature, which is what the game does in three.js.
Renders go to DIR/<character>/<job>_<combo>_<view>.png.
"""
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wardrobe_fit as W  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'web', 'public', 'art', 'snowcross'))
OUTDIR = arg('--out')
CHARS = arg('--chars', 'elf,polar_bear,penguin,snowman,gingerbread,reindeer').split(',')
PX = int(arg('--px', 300))
JOBS = arg('--jobs', 'hats,goggles,scarves,boards,defaults,bare,backs,legs').split(',')
BONE_HEADS_GL = {}                       # filled from the character's own armature


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


def gl_to_bl(v):
    return Vector((v[0], -v[2], v[1]))


def fit_matrix(rig, character, slot, piece):
    f = W.fit_of(character, slot, piece)
    sx, sy, sz = f['scale']
    S = Matrix.Diagonal((sx, sz, sy, 1.0))
    P = rig.data.bones[W.FIT_BONES[slot]].head_local.copy()          # the bone's rest head, in the rig's space
    return Matrix.Translation(P + gl_to_bl(f['offset'])) @ S @ Matrix.Translation(-P)


def setup_scene():
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE'
    sc.render.resolution_x = sc.render.resolution_y = PX
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('w')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = hexc('#cfe3f5')
    bg.inputs['Strength'].default_value = 0.9
    for name, energy, ang, rot in (('sun', 3.2, 20, (50, 10, -30)), ('fill', 1.0, 40, (60, 0, 150))):
        L = bpy.data.lights.new(name, 'SUN')
        L.energy = energy
        L.angle = math.radians(ang)
        o = bpy.data.objects.new(name, L)
        sc.collection.objects.link(o)
        o.rotation_euler = tuple(math.radians(a) for a in rot)
    try:
        sc.eevee.taa_render_samples = 24
    except Exception:
        pass
    cd = bpy.data.cameras.new('cam')
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


VIEWS = {
    'chase': ((0, -6, 2.7), (0, 0, 0.85), 85),
    'front34': ((3.2, 4.6, 1.7), (0.02, 0.05, 0.95), 70),
    'face': ((1.4, 3.0, 1.6), (0.03, 0.03, 1.45), 80),
    'side': ((6, 0.0, 1.0), (0, 0, 0.8), 75),
    'profile': ((0.0, 6.5, 0.9), (0.0, 0, 0.62), 75),             # along the board: the knees' angle
    'back': ((-5.5, -1.6, 1.6), (0, 0, 0.9), 70),
    'top': ((0, 0, 6.0), (0, 0.0, 0), 50),
}


def look(cam, view):
    loc, target, lens = VIEWS[view]
    cam.location = loc
    d = Vector(target) - Vector(loc)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y' if view != 'top' else 'Y').to_euler()
    cam.data.lens = lens


def use(rig, name, frame):
    ad = rig.animation_data or rig.animation_data_create()
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)
    act = bpy.data.actions.get(name) or next(a for a in bpy.data.actions if a.name.startswith(name))
    ad.action = act
    try:
        if act.slots and ad.action_slot is None:
            ad.action_slot = act.slots[0]
    except AttributeError:
        pass
    bpy.context.scene.frame_set(frame)


def dress(character):
    """A fresh scene: the character, and every wardrobe piece fitted to it and bound to its armature (hidden)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(ART, character + '.glb'))
    rig = bpy.data.objects['Rig']
    rig.name = 'CharRig'
    body = max((o for o in bpy.data.objects if o.type == 'MESH'), key=lambda o: len(o.data.vertices))
    for o in bpy.data.objects:
        if o.type == 'MESH' and o is not body:
            o.hide_render = True
    before = set(bpy.data.objects)
    actions_before = set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=os.path.join(ART, 'wardrobe.glb'))
    new = [o for o in bpy.data.objects if o not in before]
    pieces = {}
    for o in new:
        if o.type != 'MESH':
            continue
        slot = next((k for k, v in W.PIECES.items() if o.name in v), None)
        if slot is None:                 # (the importer's bone-shape mesh, not a piece)
            o.hide_render = True
            continue
        o.data.transform(o.matrix_world)
        if slot != 'board':
            o.data.transform(fit_matrix(rig, character, slot, o.name))
        o.parent = rig
        o.matrix_world = Matrix()
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        mod = o.modifiers.new('Rig', 'ARMATURE')
        mod.object = rig
        o.hide_render = True
        pieces[o.name] = o
    for o in new:
        if o.type == 'ARMATURE':
            bpy.data.objects.remove(o)
    for a in set(bpy.data.actions) - actions_before:
        bpy.data.actions.remove(a)
    return rig, body, pieces


def show(pieces, names):
    for n, o in pieces.items():
        o.hide_render = n not in names


def render(cam, path, view):
    look(cam, view)
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


for ch in CHARS:
    rig, body, pieces = dress(ch)
    cam = setup_scene()
    d = os.path.join(OUTDIR, ch)
    os.makedirs(d, exist_ok=True)
    defaults = W.DEFAULTS[ch]
    use(rig, 'ride', 0)
    if 'hats' in JOBS:
        for h in ['none'] + W.PIECES['hat']:
            show(pieces, {h})
            render(cam, os.path.join(d, 'hats_%s_front34.png' % h), 'front34')
    if 'goggles' in JOBS:
        for g in ['none'] + W.PIECES['goggles']:
            show(pieces, {g})
            render(cam, os.path.join(d, 'goggles_%s_face.png' % g), 'face')
    if 'scarves' in JOBS:
        for s in ['none'] + W.PIECES['scarf']:
            show(pieces, {s})
            render(cam, os.path.join(d, 'scarves_%s_front34.png' % s), 'front34')
    if 'boards' in JOBS and ch == 'elf':
        for b in W.PIECES['board']:
            show(pieces, {b})
            render(cam, os.path.join(d, 'boards_%s_chase.png' % b), 'chase')
            body.hide_render = True
            render(cam, os.path.join(d, 'boards_%s_top.png' % b), 'top')
            body.hide_render = False
    if 'defaults' in JOBS:
        show(pieces, set(defaults.values()))
        for v in ('front34', 'chase'):
            render(cam, os.path.join(d, 'defaults_%s.png' % v), v)
    if 'bare' in JOBS:
        show(pieces, {defaults['board']})
        render(cam, os.path.join(d, 'bare_chase.png'), 'chase')
    if 'backs' in JOBS:
        show(pieces, set())
        render(cam, os.path.join(d, 'bare_back.png'), 'back')
    if 'legs' in JOBS:
        show(pieces, {defaults['board']})
        for act, fr in (('ride', 0), ('tuck', 12), ('air', 12), ('skid', 12)):
            use(rig, act, fr)
            render(cam, os.path.join(d, 'legs_%s_side.png' % act), 'side')
            render(cam, os.path.join(d, 'legs_%s_profile.png' % act), 'profile')
            render(cam, os.path.join(d, 'legs_%s_chase.png' % act), 'chase')
            show(pieces, set(defaults.values()))
            render(cam, os.path.join(d, 'defaults_%s_chase.png' % act), 'chase')
            render(cam, os.path.join(d, 'defaults_%s_side.png' % act), 'side')
            show(pieces, {defaults['board']})
        use(rig, 'ride', 0)
    if 'bounds' in JOBS:
        # the dressed pieces' bounds in the game's axes, in ride at frame 0 (to compare with the three.js assembly)
        use(rig, 'ride', 0)
        dg = bpy.context.evaluated_depsgraph_get()
        for n in arg('--pieces', '').split(','):
            if n not in pieces:
                continue
            me = pieces[n].evaluated_get(dg).to_mesh()
            pts = [Vector((v.co.x, v.co.z, -v.co.y)) for v in me.vertices]
            mn = [min(p[k] for p in pts) for k in range(3)]
            mx = [max(p[k] for p in pts) for k in range(3)]
            print('BLENDER', ch, n, ','.join('%.3f' % x for x in mn), '|', ','.join('%.3f' % x for x in mx))
    print('DONE', ch)
