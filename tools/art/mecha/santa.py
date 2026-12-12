"""Mecha Santa Mayhem: the giant wind-up robot Santa, modelled by script against the ComfyUI reference
(Art/yd-3d-review/refs/mecha_santa_blocky.png: a boxy mech, its face kept open and friendly), exported as one GLB whose nodes are the groups the scene animates.

Run:
  blender --background --python tools/art/mecha/santa.py -- --out <file.glb> [--shots <dir>] [--px 900]

Axes. Everything is built in the game's axes (three.js): +x forward (the way it walks), +y up, +z towards the
camera (the side the shared screen sees). `T()` turns a game point into Blender's (x, -z, y); the glTF exporter
turns it back, so the GLB is in the game's axes and units with no fix-up.

Nodes (the same names, places and units as `buildSanta` in web/src/ui/mecha/scene3d.ts; units are the ones
inside `tilt`, which is scaled 0.9):
  root                      on the roof, feet at 0
    tilt                    scale 0.9, everything; leans from the feet
      leg0, leg1            hips at (0, 0.95, -/+0.34); a leg swings about its z
      body                  (0, 0.95, 0): above the hips; bobs and crouches
        head                the neck (not animated by the scene)
          face              the painted-on face: eyes, nose, cheeks, moustache, smile (drawn without ink)
        arm0, arm1          shoulders; swing about z, out about x
        key                 the wind-up key in the back panel; turns about x
        flame               the booster flame behind; hidden unless boosting, scaled per frame
Each node holds one mesh child named `<node>_mesh` (the parts joined), with materials by role:
team (recoloured per team), white, gold, dark, steel, iron, skin, blush, nose, eye, mouth, flame, flame_core.
No animation: the scene animates the nodes.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


OUT = os.path.abspath(arg('--out', r'C:\Users\Kevin\Art\yd-3d-review\mecha_santa\mecha_santa.glb'))
SHOTS = arg('--shots')
PX = int(arg('--px', 900))
V = Vector

# ---------------------------------------------------------------- the code's numbers (scene3d.ts)
HIP = 0.95
LEG_Z = 0.34
TILT_SCALE = 0.9
SHOULDER = (0.0, 1.04, 0.66)      # body-local; the code has z 0.9 for its wider coat
HEAD_AT = (0.06, 1.27, 0.0)       # body-local: the neck
KEY_AT = (-0.47, 0.86, 0.0)       # body-local: the keyhole in the back panel
FLAME_AT = (-1.02, 0.42, 0.0)     # body-local: the flame's middle, a cone 0.9 long pointing -x from the nozzle


def T(p):
    x, y, z = p
    return V((x, -z, y))


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


COLOURS = {
    'team': '#d8262b', 'white': '#f6f7fb', 'gold': '#ffc21a', 'dark': '#1d2a3a', 'steel': '#b9c3cf',
    'iron': '#4d5562', 'skin': '#ffd3b4', 'blush': '#ff9488', 'nose': '#ff8a4c', 'eye': '#eef2f6',
    'mouth': '#8d1d2c', 'flame': '#ffa726', 'flame_core': '#fff3b0',
}
MATS = {}


def begin():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name, hx in COLOURS.items():
        m = bpy.data.materials.new(name)
        m.diffuse_color = hexc(hx)
        if m.node_tree is None:
            m.use_nodes = True
        bsdf = m.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = hexc(hx)
        bsdf.inputs['Roughness'].default_value = 0.55
        bsdf.inputs['Metallic'].default_value = 0.0
        if name.startswith('flame'):
            bsdf.inputs['Emission Color'].default_value = hexc(hx)
            bsdf.inputs['Emission Strength'].default_value = 1.0
        MATS[name] = m


# ---------------------------------------------------------------- parts (built in game axes, in tilt units)
PARTS = {}          # group name -> [objects]


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def put(group, ob, mat, smooth=True):
    me = ob.data
    me.materials.clear()
    me.materials.append(MATS[mat])
    for p in me.polygons:
        p.use_smooth = smooth
    PARTS.setdefault(group, []).append(ob)
    return ob


def from_bm(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return link(bpy.data.objects.new(name, me))


def axis_rot(axis):
    """The rotation that takes Blender +Z (a primitive's axis) to the game's axis `axis`."""
    if axis == 'y':
        return Matrix.Identity(3)
    if axis == 'x':
        return Matrix.Rotation(math.pi / 2, 3, 'Y')
    if axis == 'z':                                  # game +z = Blender -y
        return Matrix.Rotation(math.pi / 2, 3, 'X')
    raise ValueError(axis)


def place(bm, c, axis='y', scale=(1, 1, 1), rot=None):
    """Scale (in game axes x, y, z), orient a primitive built along Blender Z, then move it to game point c."""
    sx, sy, sz = scale
    S = Matrix.Diagonal((sx, sz, sy))                 # game (x, y, z) -> Blender (x, y=-z, z=y): scale |y| by sz
    R = axis_rot(axis)
    M = S @ R if rot is None else S @ rot @ R
    bmesh.ops.transform(bm, matrix=M.to_4x4(), verts=bm.verts)
    bmesh.ops.translate(bm, vec=T(c), verts=bm.verts)


def sphere(g, c, r, mat, scale=(1, 1, 1), seg=24, rings=14, axis='y', rot=None):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=rings, radius=r)
    place(bm, c, axis, scale, rot)
    return put(g, from_bm('part_' + mat, bm), mat)


def cyl(g, c, r1, r2, h, mat, axis='y', seg=24, scale=(1, 1, 1), rot=None, caps=True):
    """A cylinder or cone frustum along `axis`: r1 at the low end, r2 at the high end."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=caps, cap_tris=False, segments=seg, radius1=r1, radius2=r2, depth=h)
    place(bm, c, axis, scale, rot)
    ob = put(g, from_bm('part_' + mat, bm), mat)
    sharp(ob, 50)
    return ob


def torus(g, c, R, r, mat, axis='y', seg=32, ring=12, scale=(1, 1, 1), rot=None):
    bm = bmesh.new()
    verts = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        for j in range(ring):
            b = 2 * math.pi * j / ring
            rr = R + r * math.cos(b)
            verts.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), r * math.sin(b))))
    for i in range(seg):
        for j in range(ring):
            a = verts[i * ring + j]
            b = verts[((i + 1) % seg) * ring + j]
            cc = verts[((i + 1) % seg) * ring + (j + 1) % ring]
            d = verts[i * ring + (j + 1) % ring]
            bm.faces.new((a, b, cc, d))
    place(bm, c, axis, scale, rot)
    return put(g, from_bm('part_' + mat, bm), mat)


def lathe(g, prof, mat, c=(0, 0, 0), sx=1.0, sz=1.0, seg=36, axis='y', close=(True, True)):
    """A turned shape about the game's y axis: prof is [(radius, y)], bottom to top; x radius times sx, z times sz."""
    bm = bmesh.new()
    rings = []
    for r, y in prof:
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            ring.append(bm.verts.new((r * sx * math.cos(a), r * sz * math.sin(a), y)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        for i in range(seg):
            bm.faces.new((rings[k][i], rings[k][(i + 1) % seg], rings[k + 1][(i + 1) % seg], rings[k + 1][i]))
    if close[0]:
        bm.faces.new(list(reversed(rings[0])))
    if close[1]:
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    place(bm, c, axis)
    return put(g, from_bm('part_' + mat, bm), mat)


def rbox(g, c, size, mat, bevel=0.03, rot=None, segs=3):
    """A rounded box, size in game axes (x, y, z)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    x, y, z = size
    bmesh.ops.scale(bm, vec=(x, z, y), verts=bm.verts)
    if bevel:
        bmesh.ops.bevel(bm, geom=list(bm.verts) + list(bm.edges), offset=bevel, segments=segs, affect='EDGES',
                        profile=0.5)
    if rot is not None:
        bmesh.ops.transform(bm, matrix=rot.to_4x4(), verts=bm.verts)
    bmesh.ops.translate(bm, vec=T(c), verts=bm.verts)
    return put(g, from_bm('part_' + mat, bm), mat)


def sharp(ob, deg):
    ob.data.set_sharp_from_angle(angle=math.radians(deg))


def blob(g, name, elems, mat, res=0.03, tris=1800):
    """A metaball surface (fluffy, fused): elems are (centre, radii) in game axes."""
    mb = bpy.data.metaballs.new('MB_' + name)
    mb.resolution = res
    mb.render_resolution = res
    mb.threshold = 0.6
    ob = link(bpy.data.objects.new('MB_' + name, mb))
    for c, rad in elems:
        e = mb.elements.new(type='ELLIPSOID')
        m = max(rad)
        e.co = T(c)
        e.radius = m / 0.575
        rx, ry, rz = rad
        e.size_x, e.size_y, e.size_z = rx / m, rz / m, ry / m
        e.stiffness = 2.0
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob)
    bpy.data.metaballs.remove(mb)
    out = link(bpy.data.objects.new(name, me))
    now = len(me.polygons) * 2
    if now > tris:
        d = out.modifiers.new('dec', 'DECIMATE')
        d.ratio = tris / now
        apply_mods(out)
    return put(g, out, mat)


def select_only(ob):
    bpy.context.view_layer.update()
    for o in bpy.context.scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def apply_mods(ob):
    select_only(ob)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


# ================================================================ the model
def build_leg(g, z):
    """A leg of boxes, in tilt space; the hip at (0, HIP, z)."""
    H = HIP
    rbox(g, (0, H - 0.05, z), (0.3, 0.16, 0.3), 'iron', bevel=0.03)                             # hip block
    rbox(g, (0, H - 0.21, z), (0.3, 0.26, 0.3), 'team', bevel=0.04)                             # thigh
    rbox(g, (0, H - 0.365, z), (0.22, 0.09, 0.24), 'iron', bevel=0.02)                          # knee
    rbox(g, (0, H - 0.47, z), (0.38, 0.13, 0.38), 'white', bevel=0.04)                          # the fur cuff, a band
    rbox(g, (0, H - 0.64, z), (0.32, 0.22, 0.32), 'team', bevel=0.04)                           # shin
    rbox(g, (0, H - 0.765, z), (0.25, 0.05, 0.25), 'iron', bevel=0.012, segs=1)                 # ankle
    # the boot: a big box with the toe out front, a dark sole under it
    rbox(g, (0.08, 0.16, z), (0.56, 0.24, 0.38), 'team', bevel=0.05)
    rbox(g, (0.08, 0.03, z), (0.58, 0.06, 0.4), 'iron', bevel=0.015, segs=1)


def build_arm(g, s, z):
    """An arm of boxes hanging from the shoulder at (0, HIP + 1.04, z) in tilt space; s is the side (+1 near the camera)."""
    sy = HIP + SHOULDER[1]
    rbox(g, (0, sy + 0.02, z + s * 0.02), (0.38, 0.28, 0.34), 'team', bevel=0.05)              # shoulder pad
    rbox(g, (0, sy - 0.07, z + s * 0.02), (0.4, 0.05, 0.36), 'iron', bevel=0.012, segs=1)       # its rim
    for x in (-0.12, 0.12):
        sphere(g, (x, sy + 0.1, z + s * 0.19), 0.022, 'steel', seg=8, rings=6)                  # its rivets
    rbox(g, (0, sy - 0.24, z), (0.18, 0.26, 0.18), 'team', bevel=0.03)                          # upper arm
    rbox(g, (0, sy - 0.415, z), (0.15, 0.09, 0.16), 'iron', bevel=0.02)                         # elbow
    rbox(g, (0, sy - 0.56, z), (0.22, 0.2, 0.22), 'team', bevel=0.035)                          # forearm
    rbox(g, (0, sy - 0.685, z), (0.28, 0.1, 0.28), 'white', bevel=0.03)                         # fur cuff
    rbox(g, (0, sy - 0.77, z), (0.17, 0.06, 0.17), 'steel', bevel=0.012, segs=1)                # wrist
    # a square mitten: the palm block, three stubby fingers, a thumb forward
    rbox(g, (0.0, sy - 0.88, z), (0.25, 0.2, 0.2), 'team', bevel=0.05)
    for fx in (-0.075, 0.0, 0.075):
        rbox(g, (fx + 0.02, sy - 1.0, z), (0.07, 0.1, 0.18), 'team', bevel=0.025)
    rbox(g, (0.14, sy - 0.86, z - s * 0.02), (0.08, 0.13, 0.09), 'team', bevel=0.025)


BX, BZ = 0.5, 0.55                                                                              # the coat box's half depth (front to back) and half width


def build_body(g):
    """The box of a coat, in tilt space (hip at HIP)."""
    H = HIP
    rbox(g, (0, H + 0.6, 0), (2 * BX, 1.26, 2 * BZ), 'team', bevel=0.1, segs=3)
    rbox(g, (0, H - 0.02, 0), (0.7, 0.14, 0.9), 'iron', bevel=0.03)                             # the hips' block under it
    # the fur hem: a fat square band around the coat
    rbox(g, (0, H + 0.2, 0), (2 * BX + 0.1, 0.22, 2 * BZ + 0.1), 'white', bevel=0.06)
    # the belt and its gold buckle
    rbox(g, (0, H + 0.67, 0), (2 * BX + 0.03, 0.15, 2 * BZ + 0.03), 'dark', bevel=0.02, segs=1)
    bx = BX + 0.02
    rbox(g, (bx, H + 0.67, 0), (0.05, 0.22, 0.26), 'gold', bevel=0.02)
    rbox(g, (bx + 0.02, H + 0.67, 0.02), (0.03, 0.11, 0.13), 'dark', bevel=0.008, segs=1)
    rbox(g, (bx + 0.025, H + 0.67, -0.02), (0.03, 0.035, 0.16), 'gold', bevel=0.008, segs=1)
    # rivets: two rows across the chest, a column down each side
    for zz in (-0.4, -0.2, 0.2, 0.4):
        for yy in (H + 0.86, H + 1.08):
            sphere(g, (BX, yy, zz), 0.03, 'steel', seg=10, rings=6)
    for s in (-1, 1):
        for xx in (-0.3, 0.0, 0.3):
            sphere(g, (xx, H + 0.95, s * BZ), 0.03, 'steel', seg=10, rings=6)
    # the fur collar round the neck: a square band
    rbox(g, (0.0, H + 1.25, 0), (0.62, 0.14, 0.74), 'white', bevel=0.05)
    # the back panel: an iron plate over the belt, a gold keyhole ring, a plaque
    bxp = -BX - 0.02
    rbox(g, (bxp + 0.01, H + 0.8, 0), (0.06, 0.6, 0.46), 'iron', bevel=0.03)
    for zz in (-0.18, 0.18):
        for yy in (H + 0.56, H + 1.04):
            sphere(g, (bxp - 0.025, yy, zz), 0.022, 'steel', seg=8, rings=6)
    cyl(g, (bxp - 0.025, H + KEY_AT[1], 0), 0.06, 0.06, 0.03, 'gold', axis='x', seg=16)
    rbox(g, (bxp - 0.025, H + 0.64, 0), (0.02, 0.1, 0.28), 'steel', bevel=0.01, segs=1)
    for zz in (-0.09, -0.03, 0.03, 0.09):
        rbox(g, (bxp - 0.035, H + 0.64, zz), (0.01, 0.05, 0.035), 'dark', bevel=0.0)
    # a small square rocket nozzle above the hem, for the boost
    rbox(g, (bxp - 0.04, H + FLAME_AT[1], 0), (0.1, 0.15, 0.15), 'iron', bevel=0.02)


def build_head(g, F='face'):
    """The head in tilt space; the neck at body + HEAD_AT. The painted-on face (eyes, nose, cheeks, moustache, smile,
    rivets) goes in its own group F, a node of its own under the head, so the game can leave it without ink."""
    ox, oy = HEAD_AT[0], HIP + HEAD_AT[1]
    C = (ox, oy + 0.5, 0.0)                                                                     # the head ball's centre
    R = 0.44                                                                                    # the helmet cube's half size
    cyl(g, (ox, oy + 0.03, 0), 0.17, 0.17, 0.12, 'iron', seg=16)                                # neck
    rbox(g, C, (2 * R, 2 * R - 0.02, 2 * R + 0.04), 'team', bevel=0.1, segs=3)                 # the helmet
    # the face: a skin panel in the front of the helmet, a fur bar over the brow and down both cheeks
    rbox(g, (C[0] + R - 0.01, C[1] - 0.03, 0), (0.06, 0.56, 0.7), 'skin', bevel=0.03)
    rbox(g, (C[0] + R + 0.02, C[1] + 0.3, 0), (0.12, 0.12, 0.84), 'white', bevel=0.05)
    for s in (-1, 1):
        rbox(g, (C[0] + R + 0.0, C[1] - 0.06, s * 0.375), (0.11, 0.44, 0.1), 'white', bevel=0.04)
    # eyes: big steel-rimmed goggle eyes, a big dark pupil, a glint
    for s in (-1, 1):
        ez = s * 0.155
        ex, ey = C[0] + 0.48, C[1] + 0.05
        cyl(F, (ex - 0.03, ey, ez), 0.135, 0.135, 0.07, 'steel', axis='x', seg=24,
            rot=Matrix.Rotation(-s * 0.3, 3, 'Z'))
        sphere(F, (ex + 0.0, ey, ez + s * 0.01), 0.112, 'eye', seg=20, rings=12, scale=(0.55, 1, 1),
               rot=Matrix.Rotation(-s * 0.3, 3, 'Z'))
        sphere(F, (ex + 0.05, ey - 0.005, ez - s * 0.012), 0.072, 'dark', seg=16, rings=10, scale=(0.45, 1, 1))
        sphere(F, (ex + 0.08, ey + 0.03, ez + 0.022), 0.022, 'white', seg=10, rings=6, scale=(0.5, 1, 1))
    # the nose and the cheeks
    sphere(F, (C[0] + 0.55, C[1] - 0.08, 0), 0.06, 'nose', seg=14, rings=8)
    for s in (-1, 1):
        sphere(F, (C[0] + 0.45, C[1] - 0.12, s * 0.26), 0.065, 'blush', scale=(0.3, 0.7, 1.0), seg=14, rings=8,
               rot=Matrix.Rotation(-s * 0.6, 3, 'Z'))
    # the beard: one soft mass under the smile, to a rounded point on the chest; it joins the face trim
    bx = C[0] + 0.3
    beard = [
        ((bx - 0.03, C[1] - 0.36, 0.0), (0.21, 0.16, 0.37)),
        ((bx + 0.0, C[1] - 0.5, 0.0), (0.21, 0.2, 0.31)),
        ((bx + 0.04, C[1] - 0.65, 0.0), (0.17, 0.17, 0.21)),
        ((bx + 0.07, C[1] - 0.79, 0.0), (0.1, 0.1, 0.09)),
        ((bx - 0.07, C[1] - 0.22, 0.31), (0.14, 0.18, 0.1)),
        ((bx - 0.07, C[1] - 0.22, -0.31), (0.14, 0.18, 0.1)),
    ]
    blob(g, 'beard', beard, 'white', res=0.03, tris=2000)
    # the moustache: two soft curls either side under the nose
    must = []
    for s in (-1, 1):
        must += [((C[0] + 0.52, C[1] - 0.16, s * 0.07), (0.055, 0.045, 0.075)),
                 ((C[0] + 0.49, C[1] - 0.17, s * 0.15), (0.045, 0.04, 0.06))]
    blob(F, 'moustache', must, 'white', res=0.014, tris=800)
    # the smile under it
    torus(F, (C[0] + 0.51, C[1] - 0.15, 0), 0.11, 0.022, 'mouth', axis='x', seg=24, ring=6)
    sm = PARTS[F][-1]                                                     # (only its lower half: a smile)
    bm = bmesh.new()
    bm.from_mesh(sm.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > C[1] - 0.19], context='VERTS')
    bm.to_mesh(sm.data)
    bm.free()
    # the metal ear discs, a bolt in each
    for s in (-1, 1):
        cyl(g, (C[0] - 0.03, C[1] + 0.0, s * (R - 0.01)), 0.15, 0.15, 0.08, 'iron', axis='z', seg=20)
        cyl(g, (C[0] - 0.03, C[1] + 0.0, s * (R + 0.04)), 0.13, 0.115, 0.04, 'steel', axis='z', seg=20,
            rot=None if s > 0 else Matrix.Rotation(math.pi, 3, 'X'))
        sphere(g, (C[0] - 0.03, C[1], s * (R + 0.06)), 0.06, 'steel', seg=12, rings=8, scale=(1, 1, 0.5))
    # a couple of rivets on the helmet's back, and the antenna on top
    for s in (-1, 1):
        sphere(F, (C[0] - 0.44, C[1] + 0.05, s * 0.1), 0.018, 'dark', seg=8, rings=6)
    rbox(g, (C[0], C[1] + R + 0.01, 0), (0.14, 0.06, 0.14), 'iron', bevel=0.015, segs=1)
    cyl(g, (C[0], C[1] + R + 0.09, 0), 0.022, 0.022, 0.18, 'steel', seg=10)
    sphere(g, (C[0], C[1] + R + 0.22, 0), 0.075, 'team', seg=16, rings=10)


HEAD_SCALE = 1.07                     # (the reference's head is nearly as wide as the coat)


def scale_head(*groups):
    neck = T((HEAD_AT[0], HIP + HEAD_AT[1], 0))
    M = Matrix.Translation(neck) @ Matrix.Scale(HEAD_SCALE, 4) @ Matrix.Translation(-neck)
    for o in [o for g in groups for o in PARTS[g]]:
        o.data.transform(M)


def build_key(g):
    """The wind-up key out of the keyhole, along -x; it turns about x."""
    bx = -BX - 0.05
    y = HIP + KEY_AT[1]
    cyl(g, (bx - 0.12, y, 0), 0.04, 0.04, 0.24, 'steel', axis='x', seg=12)
    cyl(g, (bx - 0.05, y, 0), 0.06, 0.06, 0.04, 'gold', axis='x', seg=14)
    # the bow: two round wings and a hub, flat in the y-z plane
    for s in (-1, 1):
        cyl(g, (bx - 0.28, y + s * 0.15, 0), 0.13, 0.13, 0.06, 'gold', axis='x', seg=24,
            scale=(1, 1.0, 0.85))
        cyl(g, (bx - 0.28, y + s * 0.17, 0), 0.05, 0.05, 0.075, 'dark', axis='x', seg=14)
    cyl(g, (bx - 0.28, y, 0), 0.07, 0.07, 0.08, 'gold', axis='x', seg=16)


def build_flame(g):
    """The booster flame: a cone pointing -x out of the nozzle, a pale core inside."""
    c = V((FLAME_AT[0], HIP + FLAME_AT[1], 0))
    flip = Matrix.Rotation(math.pi, 3, 'Y')           # (axis 'x' points the cone's tip to +x; flip it to -x)
    cyl(g, tuple(c), 0.2, 0.0, 0.9, 'flame', axis='x', seg=14, rot=flip)
    cyl(g, tuple(c + V((0.15, 0, 0))), 0.11, 0.0, 0.5, 'flame_core', axis='x', seg=12, rot=flip)


# ================================================================ the node tree
def empty(name, parent=None, loc=(0, 0, 0)):
    ob = link(bpy.data.objects.new(name, None))
    ob.empty_display_size = 0.2
    ob.parent = parent
    ob.location = T(loc)
    return ob


def join_into(group, node, pivot):
    """Join a group's parts into one mesh `<group>_mesh`, its vertices moved so the node's pivot is its origin."""
    obs = PARTS[group]
    for o in obs:
        o.data.transform(Matrix.Translation(-T(pivot)))
    select_only(obs[0])
    for o in obs[1:]:
        o.select_set(True)
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = ob.data.name = group + '_mesh'
    # (merge materials that the join left as duplicate slots)
    ob.parent = node
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.location = (0, 0, 0)
    return ob


def build():
    begin()
    for k, z in enumerate((-LEG_Z, LEG_Z)):
        build_leg('leg%d' % k, z)
    build_body('body')
    build_head('head')
    scale_head('head', 'face')
    for k, z in enumerate((-SHOULDER[2], SHOULDER[2])):
        build_arm('arm%d' % k, 1 if z > 0 else -1, z)
    build_key('key')
    build_flame('flame')

    root = empty('root')
    tilt = empty('tilt', root)
    legs = [empty('leg%d' % k, tilt, (0, HIP, z)) for k, z in enumerate((-LEG_Z, LEG_Z))]
    body = empty('body', tilt, (0, HIP, 0))
    head = empty('head', body, HEAD_AT)
    face = empty('face', head)
    arms = [empty('arm%d' % k, body, (SHOULDER[0], SHOULDER[1], z)) for k, z in enumerate((-SHOULDER[2], SHOULDER[2]))]
    key = empty('key', body, (KEY_AT[0], KEY_AT[1], 0))
    flame = empty('flame', body, FLAME_AT)
    meshes = []
    for k, z in enumerate((-LEG_Z, LEG_Z)):
        meshes.append(join_into('leg%d' % k, legs[k], (0, HIP, z)))
        meshes.append(join_into('arm%d' % k, arms[k], (0, HIP + SHOULDER[1], (-SHOULDER[2], SHOULDER[2])[k])))
    meshes.append(join_into('body', body, (0, HIP, 0)))
    meshes.append(join_into('head', head, (HEAD_AT[0], HIP + HEAD_AT[1], 0)))
    meshes.append(join_into('face', face, (HEAD_AT[0], HIP + HEAD_AT[1], 0)))
    meshes.append(join_into('key', key, (KEY_AT[0], HIP + KEY_AT[1], 0)))
    meshes.append(join_into('flame', flame, (FLAME_AT[0], HIP + FLAME_AT[1], 0)))
    tilt.scale = (TILT_SCALE,) * 3
    bpy.context.view_layer.update()
    tris = 0
    for o in meshes:
        n = sum(len(p.vertices) - 2 for p in o.data.polygons)
        tris += n
        print('MESH %-12s tris %6d mats %s' % (o.name, n, [m.name for m in o.data.materials]))
    print('TRIS', tris)
    return root, meshes


def export():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT, export_format='GLB', use_selection=False, export_apply=True, export_animations=False,
        export_cameras=False, export_lights=False, export_yup=True, export_texcoords=False, export_extras=False,
        export_normals=True,
    )
    print('WROTE', OUT, os.path.getsize(OUT))


# ================================================================ previews: the house toon look, render-only
def toon_materials():
    for name, m in MATS.items():
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        col = hexc(COLOURS[name]) if name in COLOURS else m.diffuse_color
        if name.startswith('flame'):
            em = nt.nodes.new('ShaderNodeEmission')
            em.inputs['Color'].default_value = col
            nt.links.new(em.outputs[0], out.inputs['Surface'])
            continue
        dif = nt.nodes.new('ShaderNodeBsdfDiffuse')
        dif.inputs['Color'].default_value = (1, 1, 1, 1)
        s2r = nt.nodes.new('ShaderNodeShaderToRGB')
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.interpolation = 'CONSTANT'
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.62, 0.64, 0.72, 1)
        ramp.color_ramp.elements[1].position = 0.4
        ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
        mix = nt.nodes.new('ShaderNodeMix')
        mix.data_type = 'RGBA'
        mix.blend_type = 'MULTIPLY'
        mix.inputs['Factor'].default_value = 1.0
        mix.inputs[6].default_value = col
        em = nt.nodes.new('ShaderNodeEmission')
        nt.links.new(dif.outputs[0], s2r.inputs[0])
        nt.links.new(s2r.outputs['Color'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], mix.inputs[7])
        nt.links.new(mix.outputs[2], em.inputs['Color'])
        nt.links.new(em.outputs[0], out.inputs['Surface'])
    ink = bpy.data.materials.new('ink')
    ink.use_nodes = True
    nt = ink.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = hexc('#1d2a3a')
    nt.links.new(em.outputs[0], out.inputs['Surface'])
    ink.use_backface_culling = True
    return ink


def outlines(meshes, ink, w=0.02):
    for o in meshes:
        if o.name.startswith('flame'):
            continue
        c = o.copy()
        bpy.context.scene.collection.objects.link(c)
        c.parent = o.parent
        c.matrix_parent_inverse = Matrix.Identity(4)
        for s in c.material_slots:
            s.link = 'OBJECT'
            s.material = ink
        c.visible_shadow = False                      # (the hull must not shade what it wraps)
        m = c.modifiers.new('hull', 'SOLIDIFY')
        m.thickness = w
        m.offset = 1.0
        m.use_flip_normals = True
        m.use_rim = False


def set_team(hx):
    m = MATS['team']
    for n in m.node_tree.nodes:
        if n.type == 'MIX':
            n.inputs[6].default_value = hexc(hx)


def rig_pose(nodes, pose):
    """pose: node -> (game z angle, game x angle); y offset for root; the code's sign conventions."""
    for name, ob in nodes.items():
        ob.rotation_mode = 'QUATERNION'
        ob.rotation_quaternion = (1, 0, 0, 0)
    for name, val in pose.items():
        ob = nodes[name]
        if name == 'tilt':                                # (the code: tilt.rotation.z = -lean; give it the lean)
            ob.rotation_quaternion = Matrix.Rotation(val, 3, 'Y').to_quaternion()
            continue
        if name == 'root':
            ob.location = T((0, val, 0))
            continue
        az, ax = val if isinstance(val, tuple) else (val, 0.0)
        # three: R = Rx(ax) Rz(az); game x = Blender x, game z = Blender -y
        M = Matrix.Rotation(ax, 3, 'X') @ Matrix.Rotation(-az, 3, 'Y')
        ob.rotation_quaternion = M.to_quaternion()
    bpy.context.view_layer.update()


def shots(meshes):
    os.makedirs(SHOTS, exist_ok=True)
    ink = toon_materials()
    outlines(meshes, ink)
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE'
    sc.view_settings.view_transform = 'Standard'
    sc.render.film_transparent = False
    w = bpy.data.worlds.new('w')
    sc.world = w
    w.use_nodes = True
    wt = w.node_tree
    bg = wt.nodes['Background']                       # (the backdrop grey to the camera, a dim fill for the shading)
    bg.inputs['Color'].default_value = hexc('#dedfe2')
    fill = wt.nodes.new('ShaderNodeBackground')
    fill.inputs['Color'].default_value = (0.25, 0.25, 0.28, 1)
    lp = wt.nodes.new('ShaderNodeLightPath')
    mx = wt.nodes.new('ShaderNodeMixShader')
    wt.links.new(lp.outputs['Is Camera Ray'], mx.inputs[0])
    wt.links.new(fill.outputs[0], mx.inputs[1])
    wt.links.new(bg.outputs[0], mx.inputs[2])
    wt.links.new(mx.outputs[0], wt.nodes['World Output'].inputs['Surface'])
    sun = bpy.data.lights.new('sun', 'SUN')
    sun.energy = 3.5
    sun.angle = math.radians(5)
    so = link(bpy.data.objects.new('sun', sun))
    so.rotation_euler = (-V((1.0, -0.8, 1.3))).to_track_quat('-Z', 'Y').to_euler()     # (from the front, the near side, above)
    try:
        sc.eevee.taa_render_samples = 16
    except Exception:
        pass
    cam_d = bpy.data.cameras.new('cam')
    cam = link(bpy.data.objects.new('cam', cam_d))
    sc.camera = cam
    nodes = {n: bpy.data.objects[n] for n in ('root', 'tilt', 'leg0', 'leg1', 'body', 'arm0', 'arm1', 'key', 'flame')}
    flame_meshes = [o for o in meshes if o.name.startswith('flame')]

    def look(loc, target, ortho=None, lens=50):
        cam.location = loc
        d = V(target) - V(loc)
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        if ortho:
            cam_d.type = 'ORTHO'
            cam_d.ortho_scale = ortho
        else:
            cam_d.type = 'PERSP'
            cam_d.lens = lens

    def shot(name, w_px, h_px):
        sc.render.resolution_x, sc.render.resolution_y = w_px, h_px
        sc.render.filepath = os.path.join(SHOTS, name + '.png')
        bpy.ops.render.render(write_still=True)
        print('SHOT', sc.render.filepath)

    def flame(on):
        for o in flame_meshes:
            o.hide_render = not on

    # rest pose, for the compare sheet: 512 x 768 each, the robot the reference's height
    flame(False)
    rig_pose(nodes, {})
    zc = 1.545
    OS = 3.53
    D = 20
    for name, loc in (('front', (D, 0, zc)), ('side', (0, -D, zc)), ('back', (-D, 0, zc))):
        look(loc, (0, 0, zc), ortho=OS)
        shot(name, 512, 768)
    # three-quarter views, larger
    look((9, -9, 3.4), (0, 0, 1.55), lens=120)
    shot('three_quarter', PX, PX)
    look((-9, -9, 3.4), (0, 0, 1.55), lens=120)
    shot('three_quarter_back', PX, PX)
    look((3.0, -1.6, 2.75), (0.1, 0, 2.55), lens=85)
    shot('face', PX, PX)
    # poses on the game's side view: mid-stride and a jump (the code's angles)
    rig_pose(nodes, {'tilt': 0.62 * 0.25, 'leg0': -0.35, 'leg1': 0.725, 'root': 0.12,
                     'arm0': (0.25 + 0.15, 0.3), 'arm1': (0.25 + 0.15, -0.3)})
    look((0.3, -D, 1.75), (0.3, 0, 1.75), ortho=4.4)
    shot('pose_stride', PX, PX)
    rig_pose(nodes, {'tilt': -0.1, 'leg0': 0.9, 'leg1': -0.54, 'root': 0.0,
                     'arm0': (2.4, 0.25), 'arm1': (2.4, -0.25)})
    shot('pose_jump', PX, PX)
    flame(True)
    rig_pose(nodes, {'tilt': 0.2, 'leg0': -0.5, 'leg1': -0.5, 'arm0': (3.0, 0.25), 'arm1': (3.0, -0.25)})
    look((0.2, -D, 1.75), (0.2, 0, 1.75), ortho=4.6)
    shot('pose_boost', PX, PX)
    flame(False)
    # the other team's colour, to show the recolour
    rig_pose(nodes, {})
    set_team('#18b88a')
    look((9, -9, 3.4), (0, 0, 1.55), lens=120)
    shot('team_green', PX, PX)


if __name__ == '__main__':
    root, meshes = build()
    export()
    if SHOTS:
        shots(meshes)
