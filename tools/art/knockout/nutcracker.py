"""Nutcracker Knockout's fighter: a wind-up toy nutcracker boxer, modelled by script against the ComfyUI reference
(C:/Users/Kevin/Art/yd-3d-review/refs/nutcracker.png: tall black hat with a gold badge and ball, painted face with a
handlebar moustache over a row of teeth, gold shoulder plates, a chest door, a black belt, red boxing gloves, black
boots on gold legs).

  blender --background --python tools/art/knockout/nutcracker.py -- --out <glb> [--style guardsman|drum-major] [--shots <dir>] [--team #rrggbb]

The GLB is built to stand in for `buildRobot` in web/src/ui/robots/scene3d.ts: one node per pivot the scene moves,
named as there and placed at the same point (three.js units, Y up, the fighter facing +X), each knock-off part its own
node, every mesh a `<pivot>_geo` child of its pivot with an identity transform. Materials are named by role (`team` is
the coat, recoloured per side). No animation: the scene turns the pivots.

Blender axes while building: Z up, +X the way it faces, +Y its left. The glTF exporter turns that into the game's axes
(three.js x = Blender x, y = Blender z, z = -Blender y), so the left arm at Blender +Y lands at three.js z < 0, as in
`buildRobot`.

--shots DIR re-imports the GLB and renders previews with flat toon shading and ink outlines: front, side, back,
three-quarter, a guard and a punch (the pivots turned as the scene turns them), a second team colour, and the three
views at the reference sheet's framing for compare.png.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

V = Vector
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


MAJOR = arg("--style", "guardsman") == "drum-major"
OUT = os.path.abspath(arg('--out', r'C:/Users/Kevin/Art/yd-3d-review/nutcracker/nutcracker.glb'))
SHOTS = arg('--shots')


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


# roles; `team` is a placeholder the scene replaces with the side's colour (red, as on the reference sheet)
COLOURS = {
    'team': arg('--team', '#d42a30'),
    'gold': '#ffc21a',      # the house GOLD
    'dark': '#262a33',      # hat, belt, boots, moustache, brows
    'skin': '#ffe3c2',
    'white': '#ffffff',
    'steel': '#c9d2de',
    'glove': '#e63946',     # the house GLOVE: the same red for both sides
    'bronze': '#b9832f',    # the shoes
    'cheek': '#ff9aa8',
    'nose': '#f9c6a6',
    'iris': '#3f8ed8',
}
ORDER = list(COLOURS)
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
        bsdf.inputs['Roughness'].default_value = 0.6
        bsdf.inputs['Metallic'].default_value = 0.0
        MATS[name] = m


# ---------------------------------------------------------------- pivots (Blender world, from buildRobot's numbers)
def T(x, y, z):
    """A three.js point (x fwd, y up, z right) as a Blender one."""
    return V((x, -z, y))


PIVOTS = {}          # name -> (parent, world position)


def pivot(name, parent, local_three):
    base = PIVOTS[parent][1] if parent else V((0, 0, 0))
    PIVOTS[name] = (parent, base + T(*local_three))


pivot('root', None, (0, 0, 0))
pivot('body', 'root', (0, 0.52, 0))
pivot('chest_door', 'body', (0.27, 0.52, 0))
pivot('key', 'body', (-0.27, 0.55, 0))
pivot('head', 'body', (0, 0.93, 0))
pivot('hat', 'head', (0, 0.4, 0))
for side, z in (('L', -0.45), ('R', 0.45)):
    pivot('shoulder_' + side, 'body', (0, 0.72, z))
    pivot('elbow_' + side, 'shoulder_' + side, (0, -0.3, 0))
    pivot('glove_' + side, 'elbow_' + side, (0, -0.34, 0))
pivot('left_shoulder', 'body', (0, 0.76, -0.48))
pivot('right_shoulder', 'body', (0, 0.76, 0.48))


# ---------------------------------------------------------------- mesh kit: pieces as bmesh, merged per pivot
GROUPS = {n: bmesh.new() for n in PIVOTS}


def put(group, bm, mat):
    """Merge a piece (built in Blender world coordinates) into its pivot's mesh."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    k = ORDER.index(mat)
    for f in bm.faces:
        f.material_index = k
        f.smooth = True
    me = bpy.data.meshes.new('tmp')
    bm.to_mesh(me)
    bm.free()
    GROUPS[group].from_mesh(me)
    bpy.data.meshes.remove(me)


def xform(bm, M):
    bmesh.ops.transform(bm, matrix=M, verts=bm.verts)


def place(loc=(0, 0, 0), rot=None, scale=None):
    M = Matrix.Translation(V(loc))
    if rot is not None:
        M = M @ (rot.to_matrix().to_4x4() if hasattr(rot, 'to_matrix') else rot)
    if scale is not None:
        M = M @ Matrix.Diagonal(V(tuple(scale) + (1,)))
    return M


AXIS = {'Z': Matrix.Identity(4), 'Y': Matrix.Rotation(-math.pi / 2, 4, 'X'), 'X': Matrix.Rotation(math.pi / 2, 4, 'Y')}


def lathe(group, mat, prof, loc=(0, 0, 0), axis='Z', segs=22, sx=1.0, sy=1.0, ribs=0, rib_depth=0.0, rot=None):
    """A turned shape: prof is (radius, height) from bottom to top along `axis`; ends close with a cap."""
    bm = bmesh.new()
    rings = []
    for (r, z) in prof:
        if r <= 1e-6:
            rings.append([bm.verts.new((0, 0, z))])
            continue
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            rr = r * (1 - rib_depth * (0.5 + 0.5 * math.cos(a * ribs))) if ribs else r
            ring.append(bm.verts.new((rr * math.cos(a) * sx, rr * math.sin(a) * sy, z)))
        rings.append(ring)
    for A, B in zip(rings, rings[1:]):
        if len(A) == 1 and len(B) == 1:
            continue
        if len(A) == 1:
            for i in range(segs):
                bm.faces.new((A[0], B[i], B[(i + 1) % segs]))
        elif len(B) == 1:
            for i in range(segs):
                bm.faces.new((A[i], B[0], A[(i + 1) % segs]))
        else:
            for i in range(segs):
                bm.faces.new((A[i], A[(i + 1) % segs], B[(i + 1) % segs], B[i]))
    if len(rings[0]) > 1:
        bm.faces.new(list(reversed(rings[0])))
    if len(rings[-1]) > 1:
        bm.faces.new(rings[-1])
    M = Matrix.Translation(V(loc)) @ (rot if rot is not None else Matrix.Identity(4)) @ AXIS[axis]
    xform(bm, M)
    put(group, bm, mat)


def rounded(r, h, z0=0.0, b=None, n=4, top=True, bottom=True):
    """A lathe profile for a cylinder of radius r and height h from z0 with rounded rims of radius b."""
    b = b if b is not None else min(r, h) * 0.25
    p = [(0.0, z0)]
    if bottom:
        for i in range(n + 1):
            a = -math.pi / 2 + (math.pi / 2) * i / n
            p.append((r - b + b * math.cos(a), z0 + b + b * math.sin(a)))
    else:
        p.append((r, z0))
    if top:
        for i in range(n + 1):
            a = (math.pi / 2) * i / n
            p.append((r - b + b * math.cos(a), z0 + h - b + b * math.sin(a)))
    else:
        p.append((r, z0 + h))
    p.append((0.0, z0 + h))
    return p


def ell(group, mat, c, radii, rot=None, u=18, v=10):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=1.0)
    M = Matrix.Translation(V(c)) @ (rot if rot is not None else Matrix.Identity(4)) @ Matrix.Diagonal(V(tuple(radii) + (1,)))
    xform(bm, M)
    put(group, bm, mat)


def rbox(group, mat, c, size, bev=0.02, segs=3, taper=None, rot=None):
    """A box with rounded edges; taper=(sx, sy) scales its bottom face."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    if taper:
        for vtx in bm.verts:
            if vtx.co.z < 0:
                vtx.co.x *= taper[0]
                vtx.co.y *= taper[1]
    xform(bm, Matrix.Diagonal(V(tuple(size) + (1,))))
    if bev > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=segs, profile=0.5, affect='EDGES', clamp_overlap=True)
    xform(bm, Matrix.Translation(V(c)) @ (rot if rot is not None else Matrix.Identity(4)))
    put(group, bm, mat)


def tube(group, mat, pts, radius, taper=None, cyclic=False, res=3, resu=8, extrude=0.0, tilt=None):
    cu = bpy.data.curves.new('tube', 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = radius
    cu.bevel_resolution = res
    cu.extrude = extrude
    cu.resolution_u = resu
    cu.use_fill_caps = True
    cu.twist_mode = 'MINIMUM'
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        bp = sp.bezier_points[i]
        bp.co = V(p)
        bp.handle_left_type = bp.handle_right_type = 'AUTO'
        if taper:
            bp.radius = taper[i]
        if tilt:
            bp.tilt = tilt[i]
    sp.use_cyclic_u = cyclic
    ob = bpy.data.objects.new('tube', cu)
    bpy.context.scene.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    put(group, bm, mat)


def slab(group, mat, outline, depth, origin, u, v, n, bev=0.0):
    """A flat shape (outline in the u, v plane) given thickness along n, its back face at origin."""
    bm = bmesh.new()
    vs = [bm.verts.new(V(origin) + V(u) * a + V(v) * b) for a, b in outline]
    f = bm.faces.new(vs)
    ext = bmesh.ops.extrude_face_region(bm, geom=[f])
    moved = [e for e in ext['geom'] if isinstance(e, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, vec=V(n) * depth, verts=moved)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bev > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=2, profile=0.5, affect='EDGES', clamp_overlap=True)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    put(group, bm, mat)


# ---------------------------------------------------------------- the model
def legs():
    """Root: gold turned legs, tall black boots, bronze shoes with a dark sole."""
    for y in (0.14, -0.14):
        lathe('root', 'gold', [(0, 0.40), (0.048, 0.40), (0.045, 0.56), (0.048, 0.74), (0, 0.74)], loc=(0, y, 0), segs=16)
        ell('root', 'gold', (0, y, 0.585), (0.058, 0.058, 0.03), u=16, v=8)            # a turned ring on the leg
        lathe('root', 'dark', rounded(0.098, 0.34, 0.10, b=0.03), loc=(0, y, 0), segs=24)
        lathe('root', 'dark', rounded(0.104, 0.05, 0.40, b=0.018), loc=(0, y, 0), segs=24)   # the boot's top
        rbox('root', 'bronze', (0.055, y, 0.07), (0.34, 0.2, 0.11), bev=0.045, segs=3)
        rbox('root', 'dark', (0.055, y, 0.016), (0.355, 0.21, 0.032), bev=0.012, segs=2)   # sole


def torso():
    b = 'body'
    # the coat: a skirt below the belt (a touch flared), the chest above it
    rbox(b, 'team', (0, 0, 0.785), (0.48, 0.64, 0.3), bev=0.05, taper=(1.08, 1.08))
    rbox(b, 'team', (0, 0, 1.17), (0.48, 0.66, 0.38), bev=0.07, segs=4)
    # belt, with a gold buckle
    rbox(b, 'dark', (0, 0, 0.965), (0.515, 0.695, 0.085), bev=0.025)
    rbox(b, 'gold', (0.268, 0, 0.965), (0.025, 0.12, 0.1), bev=0.01, segs=2)
    rbox(b, 'dark', (0.282, 0, 0.965), (0.012, 0.07, 0.05), bev=0.004, segs=1)
    # the front of the skirt: a dark panel edged in gold
    rbox(b, 'gold', (0.262, 0, 0.78), (0.02, 0.13, 0.27), bev=0.008, segs=2, taper=(1, 1.15))
    rbox(b, 'dark', (0.272, 0, 0.78), (0.012, 0.085, 0.25), bev=0.004, segs=1, taper=(1, 1.15))
    # hem: a gold edge round the skirt's bottom
    rbox(b, 'gold', (0, 0, 0.652), (0.53, 0.7, 0.028), bev=0.012, segs=2)
    if MAJOR:
        for sign in (-1,1):
            for z in (1.13,1.21,1.29):
                tube(b,'gold',[(.247,sign*.14,z),(.246,sign*.201,z-.033),(.226,sign*.283,z+.012)],.013,res=2)
    # gold buttons down the chest, beside the door
    for y in (0.17, -0.17):
        for z in (1.28, 1.19, 1.1):
            ell(b, 'gold', (0.24, y, z), (0.018, 0.024, 0.024), u=12, v=6)
    # the shoulders' tops round over to the arms
    for y in (0.3, -0.3):
        ell(b, 'team', (0, y, 1.3), (0.22, 0.08, 0.07), u=16, v=8)
    # a gold collar under the neck, the dark neck
    lathe(b, 'gold', rounded(0.15, 0.03, 1.345, b=0.012), segs=24, sx=1.0, sy=1.0)
    lathe(b, 'dark', [(0, 1.34), (0.12, 1.34), (0.118, 1.47), (0, 1.47)], segs=20)
    # the back: a gold plate the key turns in
    rbox(b, 'gold', (-0.248, 0, 1.165), (0.03, 0.3, 0.3), bev=0.012, segs=2)
    lathe(b, 'dark', [(0, 0), (0.035, 0), (0.035, 0.02), (0, 0.02)], loc=(-0.262, 0, 1.07), axis='X', segs=16,
          rot=Matrix.Rotation(math.pi, 4, 'Z'))
    for y in (0.12, -0.12):                                                     # rivets
        for z in (1.29, 1.04):
            ell(b, 'dark', (-0.264, y, z), (0.008, 0.014, 0.014), u=10, v=6)


def chest_door():
    g = 'chest_door'
    x0 = 0.24
    rbox(g, 'gold', (x0 + 0.018, 0, 1.2), (0.036, 0.24, 0.25), bev=0.012, segs=2)
    rbox(g, 'dark', (x0 + 0.034, 0, 1.185), (0.012, 0.17, 0.16), bev=0.008, segs=2)
    rbox(g, 'gold', (x0 + 0.04, 0, 1.298), (0.02, 0.11, 0.03), bev=0.008, segs=2)        # the plaque
    ell(g, 'gold', (x0 + 0.044, -0.098, 1.185), (0.014, 0.012, 0.03), u=10, v=6)           # the latch
    ell(g, 'white', (x0 + 0.042, 0.045, 1.22), (0.004, 0.022, 0.011), u=10, v=6)          # a glint on the glass


def key():
    g = 'key'
    k = PIVOTS['key'][1]
    lathe(g, 'steel', [(0, -0.21), (0.03, -0.21), (0.03, 0.03), (0, 0.03)], loc=k, axis='X', segs=12)
    ell(g, 'gold', k + V((-0.215, 0, 0)), (0.04, 0.045, 0.045), u=14, v=8)              # the hub
    # the bow: two lobes, a butterfly in the plane of the shaft and the up axis
    for s in (1, -1):
        out = []
        for i in range(24):
            a = 2 * math.pi * i / 24
            out.append((-0.255 + 0.055 * math.cos(a), s * (0.095 + 0.075 * math.sin(a))))
        slab(g, 'gold', out, 0.035, k + V((0, -0.0175, 0)), (1, 0, 0), (0, 0, 1), (0, 1, 0), bev=0.008)
        ell(g, 'dark', k + V((-0.255, 0, s * 0.1)), (0.025, 0.02, 0.035), u=12, v=8)        # (a hole, painted)


def head():
    g = 'head'
    H = PIVOTS['head'][1] + V((0, 0, 0.03))      # (the face sits a little above the neck pivot, clear of the collar)
    R = 0.19
    # a turned wooden head: round chin, straight sides (the hat covers the top)
    prof = [(0.0, -0.1)]
    for i in range(6):
        a = -math.pi / 2 + (math.pi / 2) * i / 5
        prof.append((R - 0.1 + 0.1 * math.cos(a), 0.0 + 0.1 * math.sin(a)))
    prof += [(R + 0.004, 0.12), (R, 0.27), (R - 0.03, 0.3), (0.0, 0.3)]
    lathe(g, 'skin', prof, loc=H, segs=28)

    def fp(y, z, out=0.0):
        """A point on the face (the cylinder of radius R) and its outward turn."""
        th = math.asin(max(-0.99, min(0.99, y / R)))
        return H + V(((R + out) * math.cos(th), (R + out) * math.sin(th), z)), Matrix.Rotation(th, 4, 'Z')

    # big round ears
    for s in (1, -1):
        ell(g, 'skin', H + V((-0.015, s * (R + 0.012), 0.13)), (0.078, 0.052, 0.085), u=18, v=10)
        ell(g, 'nose', H + V((-0.015, s * (R + 0.052), 0.13)), (0.04, 0.012, 0.045), u=14, v=6)
    # eyes: white, a blue iris, a pupil, a glint
    for s in (1, -1):
        y = s * 0.07
        p, Rz = fp(y, 0.148, -0.014)
        ell(g, 'white', p, (0.024, 0.044, 0.054), rot=Rz)
        p, Rz = fp(y - s * 0.006, 0.142, 0.006)
        ell(g, 'iris', p, (0.01, 0.029, 0.033), rot=Rz, u=14, v=8)
        p, Rz = fp(y - s * 0.006, 0.142, 0.013)
        ell(g, 'dark', p, (0.006, 0.016, 0.018), rot=Rz, u=12, v=6)
        p, Rz = fp(y + s * 0.004, 0.156, 0.019)
        ell(g, 'white', p, (0.004, 0.008, 0.008), rot=Rz, u=8, v=6)
        # brows: thick, raised and arched (bright-eyed, not cross)
        pts, tap = [], []
        for i in range(6):
            t = i / 5
            yy = s * (0.022 + 0.1 * t)
            zz = 0.206 + 0.018 * math.sin(math.pi * t) - 0.01 * t
            pts.append(fp(yy, zz, 0.006)[0])
            tap.append(0.85 + 0.25 * math.sin(math.pi * t) - 0.3 * t)
        tube(g, 'dark', pts, 0.018, taper=tap, res=2, resu=5)
        # cheeks
        p, Rz = fp(s * 0.135, 0.075, -0.004)
        ell(g, 'cheek', p, (0.012, 0.036, 0.03), rot=Rz, u=14, v=8)
    # nose
    ell(g, 'nose', H + V((R + 0.024, 0, 0.09)), (0.052, 0.046, 0.046))
    # mouth: a dark grin with two rows of teeth, the corners turned up
    for i in range(-3, 4):
        y = i * 0.026
        lift = 0.003 * i * i
        p, Rz = fp(y, -0.031 + lift, -0.006)
        rbox(g, 'dark', p, (0.03, 0.032, 0.07), bev=0.008, segs=1, rot=Rz)
    for zc, h in ((-0.014, 0.028), (-0.046, 0.026)):
        for i in range(-3, 3):
            y = (i + 0.5) * 0.026
            lift = 0.003 * (i + 0.5) ** 2
            p, Rz = fp(y, zc + lift, 0.004)
            rbox(g, 'white', p, (0.022, 0.022, h), bev=0.005, segs=1, rot=Rz)
    # a handlebar moustache: full under the nose, sweeping out, curling up at the tips
    for s in (1, -1):
        path = [(0.0, 0.042, 0.034), (0.035, 0.036, 0.03), (0.078, 0.032, 0.022), (0.118, 0.042, 0.012),
                (0.145, 0.072, 0.006), (0.138, 0.1, 0.004), (0.116, 0.098, 0.004)]
        pts = [fp(s * y, z, o)[0] for (y, z, o) in path]
        tube(g, 'dark', pts, 0.034, taper=[1.0, 0.92, 0.74, 0.52, 0.36, 0.27, 0.2], res=2, resu=5)


def hat():
    g = 'hat'
    P = PIVOTS['hat'][1]
    zb, zt = -.14, (.205 if MAJOR else .46)
    prof = [(0.0, zb), (0.222, zb), (0.226, zb + 0.01)]
    prof += [(0.236, zt - 0.03), (0.232, zt - 0.012), (0.22, zt - 0.002), (0.0, zt)]
    lathe(g, 'team' if MAJOR else 'dark', prof, loc=P, segs=32)
    lathe(g, 'dark', rounded(0.242, 0.04, zb - 0.002, b=0.014), loc=P, segs=32)      # band at the bottom
    lathe(g, 'gold', rounded(0.236, 0.016, zb + 0.05, b=0.006, n=2), loc=P, segs=32)
    lathe(g, 'gold', rounded(0.237, 0.01, zb + 0.078, b=0.004, n=2), loc=P, segs=32)
    lathe(g, 'gold', rounded(.231,.017,zt-.049,b=.005), loc=P, segs=32)
    for side in (-1,1):
        tube(g,'gold',[P+V((.205,side*.11,.12)), P+V((.12,side*.215,.02)),P+V((-.06,side*.236,.085))],.012,res=2)
    # a fine zigzag cord round the hat
    pts = []
    n = 40
    for i in range(n):
        a = 2 * math.pi * i / n
        z = zb + 0.135 + (0.012 if i % 2 else -0.012)
        pts.append(P + V((0.239 * math.cos(a), 0.239 * math.sin(a), z)))
    tube(g, 'gold', pts, 0.0045, cyclic=True, res=1, resu=2)
    ell(g, 'gold', P + V((0.236, 0, zb + 0.205)), (0.016, 0.024, 0.024), u=12, v=6)     # a stud
    # the badge: a gold shield high on the front, a raised boss, a little emblem
    shield = []
    for i in range(13):
        a = math.pi * i / 12
        shield.append((0.08 * math.cos(a), 0.045 + 0.06 * math.sin(a)))
    shield += [(-0.078, -0.012), (-0.045, -0.065), (0.0, -0.095), (0.045, -0.065), (0.078, -0.012)]
    shield = [(-u_, v_) for u_, v_ in shield]
    o = P + V((0.226, 0, zb + 0.335))
    slab(g, 'gold', shield, 0.025, o, (0, 1, 0), (0, 0, 1), (1, 0, 0), bev=0.007)
    ell(g, 'gold', o + V((0.03, 0, 0.01)), (0.01, 0.036, 0.036), u=14, v=8)
    tube(g, 'dark', [o + V((0.04, 0.022 * math.sin(a), 0.01 + 0.022 * math.cos(a))) for a in
                     (math.radians(d) for d in (-120, -60, 0, 60, 120))], 0.004, res=1, resu=3)
    if MAJOR:
        ell(g,'dark',P+V((.115,0,zb)),(.228,.235,.034))
        ell(g,'white',P+V((-.09,.06,zt+.105)),(.06,.048,.148),rot=Matrix.Rotation(-.5,4,'Y'))
        return
    # the top: a gold stalk and ball
    lathe(g, 'gold', [(0, zt - 0.01), (0.07, zt - 0.01), (0.07, zt + 0.006), (0.03, zt + 0.02), (0.022, zt + 0.06),
                      (0, zt + 0.06)], loc=P, segs=18)
    ell(g, 'gold', P + V((0, 0, zt + 0.105)), (0.062, 0.062, 0.06))


def arms():
    for side, s in (('L', 1), ('R', -1)):
        S = PIVOTS['shoulder_' + side][1]
        E = PIVOTS['elbow_' + side][1]
        Gp = PIVOTS['glove_' + side][1]
        sh, el, gl = 'shoulder_' + side, 'elbow_' + side, 'glove_' + side
        ell(sh, 'team', S, (0.094, 0.094, 0.094), u=16, v=8)                                  # the shoulder's ball
        lathe(sh, 'team', rounded(0.09, 0.3, -0.3, b=0.04), loc=S, segs=20)                  # upper sleeve
        ell(el, 'team', E, (0.084, 0.084, 0.084), u=16, v=8)                                  # elbow
        lathe(el, 'team', rounded(0.085, 0.17, -0.17, b=0.03), loc=E, segs=20)                 # forearm sleeve
        lathe(el, 'gold', rounded(0.095, 0.016, -0.15, b=0.006, n=2), loc=E, segs=20)           # cuff: gold, dark, gold
        lathe(el, 'dark', rounded(0.094, 0.024, -0.173, b=0.006, n=2), loc=E, segs=20)
        lathe(el, 'gold', rounded(0.095, 0.016, -0.19, b=0.006, n=2), loc=E, segs=20)
        # the glove: a big round mitt, a thumb on the inside, a wrist where it meets the arm
        ell(gl, 'glove', Gp, (0.146, 0.136, 0.153), u=22, v=12)
        ell(gl, 'glove', Gp + V((0.098, -s * 0.100, 0.033)), (0.068, 0.053, 0.081), u=12, v=8,
            rot=Matrix.Rotation(-s * 0.4, 4, 'X'))
        lathe(gl,'gold',rounded(.098,.016,.166,b=.004),loc=Gp,segs=20)
        lathe(gl, 'dark', rounded(0.096, 0.075, 0.1, b=0.02), loc=Gp, segs=18)


def plates():
    for side, s in (('left_shoulder', 1), ('right_shoulder', -1)):
        P = PIVOTS[side][1]
        # Seated ferrule remains with the body when the pegged epaulette detaches.
        ell('body','dark',P+V((0,-s*.079,0)),(.078,.037,.064))
        ell('body','gold',P+V((0,-s*.053,0)),(.045,.031,.038))
        lathe(side,'gold',rounded(.032,.073,-.071,b=.006),loc=P,axis='Y')
        # a knurled gold pad over the top of the shoulder (the reference's epaulette), a little in from the pivot
        lathe(side, 'gold', rounded(0.11, 0.135, -0.055, b=0.035), loc=P + V((0, -s * 0.035, 0)), segs=36,
              sx=1.12, sy=1.0, ribs=18, rib_depth=0.05)


def build():
    begin()
    legs()
    torso()
    chest_door()
    key()
    head()
    hat()
    arms()
    plates()
    # the pivots, then each pivot's mesh under it
    obs = {}
    for name, (parent, pos) in PIVOTS.items():
        e = bpy.data.objects.new(name, None)
        e.empty_display_type = 'PLAIN_AXES'
        e.empty_display_size = 0.08
        bpy.context.scene.collection.objects.link(e)
        if parent:
            e.parent = obs[parent]
            e.location = pos - PIVOTS[parent][1]
        else:
            e.location = pos
        obs[name] = e
    tris = 0
    for name, bm in GROUPS.items():
        if not bm.verts:
            continue
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bmesh.ops.translate(bm, vec=-PIVOTS[name][1], verts=bm.verts)
        used = sorted({f.material_index for f in bm.faces})
        remap = {k: i for i, k in enumerate(used)}
        for f in bm.faces:
            f.material_index = remap[f.material_index]
        me = bpy.data.meshes.new(name + '_geo')
        bm.to_mesh(me)
        bm.free()
        for k in used:
            me.materials.append(MATS[ORDER[k]])
        me.set_sharp_from_angle(angle=math.radians(48))
        ob = bpy.data.objects.new(name + '_geo', me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = obs[name]
        ob.matrix_parent_inverse = Matrix.Identity(4)
        tris += len(me.polygons)
        print('GEO', name, len(me.polygons))
    print('TRIS', tris)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT, export_format='GLB', use_selection=False, export_apply=True, export_yup=True,
        export_texcoords=False, export_normals=True, export_animations=False, export_extras=False,
        export_cameras=False, export_lights=False,
    )
    print('WROTE', OUT, os.path.getsize(OUT))


# ---------------------------------------------------------------- previews
INK = '#1d2a3a'


def toon_material(m):
    col = m.diffuse_color[:]
    bsdf = m.node_tree.nodes.get('Principled BSDF') if m.node_tree else None
    if bsdf is not None:
        col = bsdf.inputs['Base Color'].default_value[:]
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    dif = nt.nodes.new('ShaderNodeBsdfDiffuse')
    dif.inputs['Color'].default_value = (1, 1, 1, 1)
    s2r = nt.nodes.new('ShaderNodeShaderToRGB')
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'CONSTANT'
    els = ramp.color_ramp.elements
    els[0].position = 0.0
    els[0].color = (0.6, 0.62, 0.72, 1)
    els[1].position = 0.32
    els[1].color = (0.8, 0.81, 0.87, 1)
    e3 = els.new(0.62)
    e3.color = (1, 1, 1, 1)
    mul = nt.nodes.new('ShaderNodeVectorMath')
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = col[:3]
    em = nt.nodes.new('ShaderNodeEmission')
    nt.links.new(dif.outputs[0], s2r.inputs[0])
    nt.links.new(s2r.outputs['Color'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], mul.inputs[0])
    nt.links.new(mul.outputs[0], em.inputs['Color'])
    nt.links.new(em.outputs[0], out.inputs['Surface'])


def shots():
    os.makedirs(SHOTS, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=OUT)
    print('NODES', sorted(o.name for o in bpy.data.objects))
    for m in bpy.data.materials:
        toon_material(m)
    ink = bpy.data.materials.new('ink')
    ink.use_nodes = True
    nt = ink.node_tree
    nt.nodes.clear()
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = hexc(INK)
    o = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(em.outputs[0], o.inputs['Surface'])
    ink.use_backface_culling = True
    for ob in list(bpy.data.objects):
        if ob.type != 'MESH':
            continue
        n = len(ob.data.materials)
        for _ in range(n):
            ob.data.materials.append(ink)
        so = ob.modifiers.new('outline', 'SOLIDIFY')
        so.thickness = 0.009
        so.offset = 1.0
        so.use_flip_normals = True
        so.use_rim = False
        so.material_offset = n
    sc.render.engine = 'BLENDER_EEVEE'
    sc.view_settings.view_transform = 'Standard'
    try:
        sc.eevee.taa_render_samples = 24
    except Exception:
        pass
    w = bpy.data.worlds.new('w')
    sc.world = w
    w.use_nodes = True
    wn = w.node_tree.nodes
    bg = wn['Background']
    bg.inputs['Color'].default_value = hexc('#e4e6ea')
    bg.inputs['Strength'].default_value = 1.0
    amb = wn.new('ShaderNodeBackground')                  # what lights the model: dimmer than what the camera sees
    amb.inputs['Color'].default_value = (1, 1, 1, 1)
    amb.inputs['Strength'].default_value = 0.45
    lp = wn.new('ShaderNodeLightPath')
    mix = wn.new('ShaderNodeMixShader')
    wo = wn['World Output']
    w.node_tree.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0])
    w.node_tree.links.new(amb.outputs[0], mix.inputs[1])
    w.node_tree.links.new(bg.outputs[0], mix.inputs[2])
    w.node_tree.links.new(mix.outputs[0], wo.inputs['Surface'])
    sun = bpy.data.lights.new('sun', 'SUN')
    sun.energy = 2.6
    so_ = bpy.data.objects.new('sun', sun)
    sc.collection.objects.link(so_)
    cam_d = bpy.data.cameras.new('cam')
    cam = bpy.data.objects.new('cam', cam_d)
    sc.collection.objects.link(cam)
    sc.camera = cam
    O = {o.name: o for o in bpy.data.objects}

    def look(loc, target, lens=None, ortho=None):
        cam.location = V(loc)
        cam.rotation_euler = (V(target) - V(loc)).to_track_quat('-Z', 'Y').to_euler()
        if ortho:
            cam_d.type = 'ORTHO'
            cam_d.ortho_scale = ortho
        else:
            cam_d.type = 'PERSP'
            cam_d.lens = lens
        # the light comes from over the camera's right shoulder
        d = (V(target) - V(loc)).normalized()
        right = d.cross(V((0, 0, 1))).normalized()
        ldir = (d * 0.8 - right * 0.5 + V((0, 0, -0.9))).normalized()
        so_.rotation_euler = ldir.to_track_quat('-Z', 'Y').to_euler()

    def render(tag, w_, h_):
        sc.render.resolution_x, sc.render.resolution_y = w_, h_
        sc.render.filepath = os.path.join(SHOTS, tag + '.png')
        bpy.ops.render.render(write_still=True)
        print('SHOT', sc.render.filepath)

    C = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))

    def turn(name, rx=0.0, ry=0.0, rz=0.0):
        """Set a pivot's rotation as the scene would (three.js Euler XYZ, three.js axes)."""
        Rt = Euler((rx, ry, rz), 'ZYX').to_matrix()       # (three's intrinsic XYZ is mathutils' ZYX)
        ob = O[name]
        ob.rotation_mode = 'QUATERNION'
        ob.rotation_quaternion = (C @ Rt @ C.transposed()).to_quaternion()

    def rest():
        for n in ('body', 'head', 'key', 'shoulder_L', 'shoulder_R', 'elbow_L', 'elbow_R', 'glove_L', 'glove_R'):
            turn(n)

    # the reference sheet's framing: 512 x 768 per view, the figure filling the height, orthographic
    T_ = V((0, 0, 1.18))
    views = {
        'side': ((0, 6, 1.18), T_),
        'front': ((6, 0, 1.18), T_),
        'back': ((-6, 0, 1.18), T_),
    }
    for tag, (loc, tgt) in views.items():
        look(loc, tgt, ortho=2.62)
        render(tag, 512, 768)
    look((3.6, -3.3, 1.75), (0, 0, 1.12), lens=50)
    render('threequarter', 800, 1000)
    look((1.15, -0.95, 1.7), (0.05, 0, 1.6), lens=50)
    render('face', 700, 700)
    # the stances, as the scene turns the pivots (the TV's camera is on three.js +z, Blender -Y)
    cam34 = ((2.4, -4.4, 1.6), (0.15, 0, 1.15))
    # Guard brings the gloves to the cheeks with the lead elbow slightly higher.
    rest()
    turn('body', 0, 0, 0.08)
    for side, sg in (('L', 1), ('R', -1)):
        turn('shoulder_' + side, sg * 0.4, 0, 1.67 if side == 'L' else 1.52)
        turn('elbow_' + side, 0, 0, 2.04 if side == 'L' else 2.18)
    look(*cam34, lens=50)
    render('pose_guard', 800, 1000)
    # punch: the left jab at full reach (shoulder 0.55 + 1.42, elbow 0.05), the right held ready; leaning in
    rest()
    turn('body', 0, 0, -0.16)
    turn('shoulder_L', 0.12, 0, 0.55 + 1.42)
    turn('elbow_L', 0, 0, 0.05)
    turn('shoulder_R', -0.12, 0, -0.13)
    turn('elbow_R', 0, 0, 1.01)
    render('pose_punch', 800, 1000)
    # a haymaker wound back: the right glove swollen, the key turned
    rest()
    turn('body', 0, -0.48, 0.27)
    turn('shoulder_R', -0.12, 0, -2.08)
    turn('elbow_R', 0, 0, 1.44)
    O['glove_R'].scale = (1.34, 1.34, 1.34)
    turn('shoulder_L', 0.12, 0, 0.33)
    turn('elbow_L', 0, 0, 1.39)
    turn('key', 1.2)
    look((-1.0, -4.8, 1.7), (0, 0, 1.15), lens=50)
    render('pose_haymaker', 800, 1000)
    O['glove_R'].scale = (1, 1, 1)
    rest()
    # the second side's colour
    team = bpy.data.materials.get('team')
    for nd in team.node_tree.nodes:
        if nd.type == 'VECT_MATH':
            nd.inputs[1].default_value = hexc('#18b88a')[:3]
    look((3.6, -3.3, 1.75), (0, 0, 1.12), lens=50)
    render('team_green', 800, 1000)


if __name__ == '__main__':
    if '--shots-only' not in argv:
        build()
    if SHOTS:
        shots()
