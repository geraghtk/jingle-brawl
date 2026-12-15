"""North Pole Snowboard Cross riders: what every rider shares, used by one small script per character
(rider_elf.py, rider_polar_bear.py, ...).

Blender axes while building: Z up, +Y down the hill (the direction of travel), +X the rider's toe side. The glTF
exporter turns that into the game's axes: Y up, travel -Z, toes +X. The rider stands side-on, regular stance (left
foot forward), feet and board bottom at height 0, the head turned to look down the hill.

Shared here: the metaball and curve modelling kit, the skeleton's landmarks, the board and bindings (`Board`, a
2.04 m twin tip), the armature `Rig` and its bone names, the skin-weight helpers, the four actions (ride, tuck, air,
skid; the legs solved by IK to the feet on the `board` bone and baked by the exporter), the export, and the preview
renders made by re-importing the exported file. Also a kit of worn things for the characters after the elf:
goggles, a bobble beanie, a scarf, a race bib.

A character script: begin(colours); model its parts; Board = build_board(); Rig = build_rig(hat_chain,
scarf_chain, Board); weight the parts; join_parts(...); make_actions(Rig); export(...); shots(...).
--detail scales every part's triangle budget; --shots DIR renders previews; --only TAG limits them; --px size.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def out_path(name):
    return os.path.abspath(arg('--out', os.path.join(REPO, 'web', 'public', 'art', 'snowcross', name + '.glb')))


SHOTS = arg('--shots')
FPS = 24
TRI_SCALE = float(arg('--detail', 0.54))     # scales every part's triangle budget

V = Vector


def hexc(h):
    h = h.lstrip('#')
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb) + (1.0,)


COLOURS = {
    'team': '#ff3366', 'jacket': '#18b88a', 'trousers': '#2c3a6b', 'skin': '#f4c3a0',
    'trim': '#f4f6fb', 'dark': '#262a36', 'scarf': '#ffc634', 'hair': '#b5562b', 'accent': '#ffc21a',
    'blush': '#ffb0a4', 'nose': '#f29a7e',
}


def link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


MATS = {}


def begin(colours=None):
    """A fresh scene and the materials, by name: COLOURS, with `colours` changing or adding to them."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS
    MATS.clear()
    cs = dict(COLOURS)
    cs.update(colours or {})
    cs.update({'indigo': '#253457', 'honey': '#ffb224', 'pine': '#106853', 'oat': '#ffedcf'})
    cs.update({f'lane{i}': '#fffdf5' for i in range(1, 5)})
    for name, hx in cs.items():
        m = bpy.data.materials.new(name)
        m.diffuse_color = hexc(hx)
        if m.node_tree is None:
            m.use_nodes = True
        bsdf = m.node_tree.nodes.get('Principled BSDF')
        bsdf.inputs['Base Color'].default_value = hexc(hx)
        bsdf.inputs['Roughness'].default_value = 0.65 if name != 'dark' else 0.45
        MATS[name] = m


# ---------------------------------------------------------------- metaball sculpting
TH = 0.6          # threshold; with stiffness 2 a lone ball of radius R shows a surface at 0.575 R
K1 = 0.575


def _tube_R(r, step):
    """The element radius that makes a row of balls `step` apart into a tube of radius r."""
    lo, hi = r * 0.6, r * 4
    for _ in range(40):
        R = (lo + hi) / 2
        f = 0.0
        n = int(R / step) + 2
        for i in range(-n, n + 1):
            q = 1 - (r * r + (i * step) ** 2) / (R * R)
            if q > 0:
                f += 2 * q ** 3
        if f > TH:
            hi = R
        else:
            lo = R
    return (lo + hi) / 2


def catmull(pts, n):
    """Points along a Catmull-Rom spline through pts, n per segment."""
    out = []
    P = [pts[0]] + list(pts) + [pts[-1]]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(pts[-1])
    return out


class Blob:
    """One metaball object: its elements fuse into one smooth surface."""

    def __init__(self, name, res=0.014):
        self.mb = bpy.data.metaballs.new('MB_' + name)
        self.mb.resolution = res
        self.mb.render_resolution = res
        self.mb.threshold = TH
        self.ob = link(bpy.data.objects.new('MB_' + name, self.mb))
        self.name = name

    def ball(self, c, r, neg=False):
        e = self.mb.elements.new(type='BALL')
        e.co = c
        e.radius = r / K1
        e.stiffness = 2.0
        e.use_negative = neg
        return e

    def ell(self, c, radii, rot=None, neg=False):
        m = max(radii)
        e = self.mb.elements.new(type='ELLIPSOID')
        e.co = c
        e.radius = m / K1
        e.size_x, e.size_y, e.size_z = (radii[0] / m, radii[1] / m, radii[2] / m)
        e.stiffness = 2.0
        e.use_negative = neg
        if rot is not None:
            e.rotation = rot
        return e

    def tube(self, pts, radii, density=0.33, flat=None):
        """A tube through pts whose radius runs through radii (one per point)."""
        pts = [V(p) for p in pts]
        dense = catmull(pts, 12)
        rs = []
        # radius along the dense path: interpolate by segment
        for i in range(len(pts) - 1):
            for j in range(12):
                t = j / 12
                rs.append(radii[i] * (1 - t) + radii[i + 1] * t)
        rs.append(radii[-1])
        # resample by arc length with a step that follows the radius
        out = [(dense[0], rs[0])]
        acc = 0.0
        for i in range(1, len(dense)):
            seg = (dense[i] - dense[i - 1]).length
            acc += seg
            r = rs[i]
            if acc >= density * r or i == len(dense) - 1:
                out.append((dense[i], r))
                acc = 0.0
        for k, (p, r) in enumerate(out):
            step = density * r
            R = _tube_R(r, step)
            if flat is None:
                e = self.mb.elements.new(type='BALL')
                e.co = p
                e.radius = R
                e.stiffness = 2.0
            else:
                # flattened tube: an ellipsoid squashed along `flat` (a normal vector)
                d = (out[min(k + 1, len(out) - 1)][0] - out[max(k - 1, 0)][0]).normalized()
                n = (flat - flat.dot(d) * d).normalized()
                s = d.cross(n)
                rot = Matrix((d, s, n)).transposed().to_quaternion()
                e = self.mb.elements.new(type='ELLIPSOID')
                e.co = p
                e.radius = R
                e.size_x, e.size_y, e.size_z = 1.0, 1.0, flat.length
                e.rotation = rot
                e.stiffness = 2.0

    def mesh(self, mat, tris=None, smooth=1):
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(self.ob.evaluated_get(dg))
        me.name = self.name
        bpy.data.objects.remove(self.ob)
        ob = link(bpy.data.objects.new(self.name, me))
        finish(ob, mat, tris, smooth)
        return ob


def upd_vl():
    bpy.context.view_layer.update()


def select_only(ob):
    upd_vl()
    for o in bpy.context.scene.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def apply_mods(ob):
    select_only(ob)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)


def finish(ob, mat, tris=None, smooth=1, sharp=None):
    """Clean, smooth, decimate to a triangle budget, smooth-shade and give the object its material."""
    if ob.modifiers:
        apply_mods(ob)                       # (its own modifiers first, so the budget counts the final mesh)
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        m = ob.modifiers.new('smooth', 'SMOOTH')
        m.factor = 0.5
        m.iterations = smooth
    if tris:
        tris = int(tris * TRI_SCALE)
        now = sum(len(p.vertices) - 2 for p in me.polygons)
        if now > tris:
            d = ob.modifiers.new('dec', 'DECIMATE')
            d.ratio = tris / now
            d.use_collapse_triangulate = True
    apply_mods(ob)
    me = ob.data
    me.materials.clear()
    me.materials.append(MATS[mat])
    for p in me.polygons:
        p.use_smooth = True
    if sharp:
        me.set_sharp_from_angle(angle=math.radians(sharp))
    return ob


def curve_tube(name, pts, depth, mat, extrude=0.0, tilt=None, res=2, cyclic=False, taper=None, tris=None, subsurf=0, resu=10):
    """A tube or a ribbon along pts (a poly spline made smooth), meshed."""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = depth
    cu.bevel_resolution = res
    cu.extrude = extrude
    cu.resolution_u = resu
    cu.use_fill_caps = True
    cu.twist_mode = 'MINIMUM'
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        bp = sp.bezier_points[i]
        bp.co = p
        bp.handle_left_type = bp.handle_right_type = 'AUTO'
        if tilt is not None:
            bp.tilt = tilt[i]
        if taper is not None:
            bp.radius = taper[i]
    sp.use_cyclic_u = cyclic
    ob = link(bpy.data.objects.new(name + '_cu', cu))
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    mo = link(bpy.data.objects.new(name, me))
    if subsurf:
        s = mo.modifiers.new('sub', 'SUBSURF')
        s.levels = subsurf
        s.render_levels = subsurf
    finish(mo, mat, tris, smooth=0)
    return mo


# ---------------------------------------------------------------- the skeleton's landmarks (Blender axes)
def rz(v, deg, pivot=V((0, 0, 0))):
    return Matrix.Rotation(math.radians(deg), 3, 'Z') @ (V(v) - pivot) + pivot


TWIST_HIPS, TWIST_CHEST = 8, 24      # the upper body opens toward the nose (+Y)
FOOT_Y = 0.28                         # feet at +/- this along the board; +Y is the front (left) foot
ANKLE_Z = 0.16
J = {}
for s, side in ((1, 'L'), (-1, 'R')):
    J['ankle.' + side] = V((-0.01, s * FOOT_Y, ANKLE_Z))
    J['knee.' + side] = V((0.21, s * 0.235, 0.385))
    J['hip.' + side] = rz((-0.08, s * 0.115, 0.61), TWIST_HIPS)
J['pelvis'] = V((-0.08, 0.0, 0.57))
J['spine'] = V((-0.06, 0.0, 0.71))
J['chest'] = V((-0.02, 0.0, 0.86))
J['neck'] = V((0.02, 0.0, 1.08))
J['head'] = V((0.03, 0.01, 1.16))
J['headtop'] = V((0.03, 0.01, 1.70))
for s, side in ((1, 'L'), (-1, 'R')):
    J['shoulder.' + side] = rz((0.01, s * 0.215, 1.03), TWIST_CHEST)
sL, sR = J['shoulder.L'], J['shoulder.R']
J['elbow.L'] = sL + V((0.07, 0.22, -0.10))
J['wrist.L'] = J['elbow.L'] + V((0.08, 0.19, -0.07))
J['elbow.R'] = sR + V((-0.03, -0.22, -0.09))
J['wrist.R'] = J['elbow.R'] + V((0.02, -0.20, -0.07))

HC = V((0.03, 0.02, 1.43))           # head centre
HEAD_R = (0.24, 0.255, 0.27)          # depth (face direction), width, height
FACE = 90                              # the face looks straight down the hill (+Y here, -Z in the game)
F = rz((1, 0, 0), FACE)               # face direction
L = rz((0, 1, 0), FACE)               # the head's left
U = V((0, 0, 1))


def hp(f, l, u):
    """A point in the head's frame."""
    return HC + F * f + L * l + U * u


def frame_rot(x, y, z):
    return Matrix((x.normalized(), y.normalized(), z.normalized())).transposed().to_quaternion()


def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length, t


def ring_pts(c, a, b, rx, ry, n=16):
    """A closed loop round centre c in the plane of unit vectors a, b."""
    return [c + a * (math.cos(2 * math.pi * i / n) * rx) + b * (math.sin(2 * math.pi * i / n) * ry) for i in range(n)]


def axes(d):
    d = d.normalized()
    a = d.cross(U if abs(d.dot(U)) < 0.9 else V((1, 0, 0))).normalized()
    return d, a, d.cross(a).normalized()



# ---------------------------------------------------------------- the board: a twin tip with a sidecut and a kicked nose
# and tail; team-coloured top with trim bands, a trim sidewall, a dark base. Then the bindings.
BOARD_L, BOARD_W, BOARD_T = 2.04, 0.46, 0.034
CONTACT = 0.72                         # where the edge leaves the snow, as a fraction of the half length


def board_section(t, tips=(2.4, 2.4)):
    """Half width, lift (nose and tail kick) and thickness at t in -1 (tail) .. 1 (nose). tips: the roundness of the
    (tail, nose) outline: 2.4 round, higher is squarer (a squash tail), lower is pointier."""
    u = abs(t)
    if u <= CONTACT:
        half_w = BOARD_W / 2 * (1 - 0.075 * (1 - (u / CONTACT) ** 2))      # the sidecut
        lift = 0.0
    else:
        q = (u - CONTACT) / (1 - CONTACT)
        e = tips[0] if t < 0 else tips[1]
        half_w = BOARD_W / 2 * (1 - q ** e) ** (1 / e)                    # the tip's outline
        lift = 0.2 * q ** 1.8
    thick = BOARD_T * (0.45 + 0.55 * (1 - u ** 8))
    return half_w, lift, thick


def build_board(graphic='stripe', tips=(2.4, 2.4), name='Board'):
    NS, NR = 72, 14
    bm = bmesh.new()
    rows = []
    for i in range(NS + 1):
        t = -1 + 2 * i / NS
        half_w, lift, thick = board_section(t, tips)
        half_w = max(half_w, 0.004)
        y = t * BOARD_L / 2
        ring = []
        for j in range(NR):
            a = 2 * math.pi * j / NR
            cx, cy = math.cos(a), math.sin(a)
            e = 0.22
            sx = math.copysign(abs(cx) ** e, cx)
            sy = math.copysign(abs(cy) ** e, cy)
            ring.append(bm.verts.new((sx * half_w, y, lift + thick / 2 + sy * thick / 2)))
        rows.append(ring)
    for i in range(NS):
        tc = -1 + 2 * (i + 0.5) / NS
        uc = abs(tc)
        for j in range(NR):
            f = bm.faces.new((rows[i][j], rows[i][(j + 1) % NR], rows[i + 1][(j + 1) % NR], rows[i + 1][j]))
            sa = math.sin(2 * math.pi * (j + 0.5) / NR)
            if sa < -0.6:
                f.material_index = 1          # the base
            elif sa < 0.6:
                f.material_index = 2          # the sidewall
            elif graphic == 'stripe' and (0.48 < uc < 0.53 or 0.86 < uc < 0.9):
                f.material_index = 2          # bands across the top
            elif graphic == 'stripe' and 0.545 < uc < 0.565:
                f.material_index = 3          # a thin accent line beside the band
    for k in (0, NS):
        bm.faces.new(rows[k] if k == NS else list(reversed(rows[k])))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    idx = [p.material_index for p in me.polygons]
    finish(ob, 'team', tris=None, smooth=0)
    for m in ('dark', 'trim', 'accent'):
        ob.data.materials.append(MATS[m])
    for p, k in zip(ob.data.polygons, idx):
        p.material_index = k
    return ob




def build_bindings_into(Board):
    """The bindings, joined into the board."""
    bind_parts = []
    for s, side in ((1, 'L'), (-1, 'R')):
        y = s * FOOT_Y
        # the base plate: a disc on the board and a plate over it
        for (sx, sy, sz, zc) in ((0.2, 0.2, 0.012, 0.04), (0.33, 0.185, 0.02, 0.054)):
            bm = bmesh.new()
            if sx == sy:
                bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.5, radius2=0.5, depth=1)
            else:
                bmesh.ops.create_cube(bm, size=1)
            bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
            bmesh.ops.translate(bm, vec=(0.03 if sx != sy else 0.0, y, zc), verts=bm.verts)
            me = bpy.data.meshes.new('Base' + side)
            bm.to_mesh(me)
            bm.free()
            ob = link(bpy.data.objects.new('Base' + side, me))
            bv = ob.modifiers.new('bev', 'BEVEL')
            bv.width = 0.006
            bv.segments = 2
            bind_parts.append(finish(ob, 'dark', smooth=0, sharp=40))
        # highback: a smooth shell cupping the heel, its top edge rounded, a little forward lean
        bm = bmesh.new()
        rows = []
        NA, NH = 11, 8
        for i in range(NH):
            h = i / (NH - 1)
            row = []
            for j in range(NA):
                a = -1 + 2 * j / (NA - 1)                       # -1..1 round the heel
                top = 0.285 - 0.095 * a * a                     # rounded top edge
                z = 0.06 + h * (top - 0.06)
                ang = a * math.radians(82)
                r = 0.108 - 0.012 * h
                x = -0.025 - math.cos(ang) * r - 0.03 * h
                row.append(bm.verts.new((x, y + math.sin(ang) * r * 0.95, z)))
            rows.append(row)
        for i in range(NH - 1):
            for j in range(NA - 1):
                bm.faces.new((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]))
        me = bpy.data.meshes.new('High' + side)
        bm.to_mesh(me)
        bm.free()
        ob = link(bpy.data.objects.new('High' + side, me))
        so = ob.modifiers.new('thick', 'SOLIDIFY')
        so.thickness = 0.016
        so.offset = 1
        sub = ob.modifiers.new('sub', 'SUBSURF')
        sub.levels = 1
        bind_parts.append(finish(ob, 'dark', tris=500, smooth=0))
        # padded straps over the boot (ankle and toe), each with a ratchet buckle in the accent colour
        for xc, zc, hw, rr in ((-0.005, 0.235, 0.102, 0.034), (0.145, 0.15, 0.095, 0.022)):
            pts = []
            for i in range(11):
                a = math.radians(-90 + 180 * i / 10)
                pts.append(V((xc + 0.022 * math.cos(a), y + math.sin(a) * hw, 0.065 + (zc - 0.065) * math.cos(a) ** 0.55)))
            bind_parts.append(curve_tube('Strap' + side, pts, 0.012, 'dark', extrude=rr, res=2, resu=3, tris=220))
            bk = Blob('Buckle', res=0.005)
            bk.ell(V((xc + 0.02, y - 0.06, zc - 0.012)), (0.02, 0.03, 0.014))
            bind_parts.append(bk.mesh('accent', tris=80, smooth=0))

    select_only(Board)
    for p in bind_parts:
        p.select_set(True)
    bpy.ops.object.join()
    Board.name = 'Board'
    Board.data.name = 'Board'
    return Board


def build_rig(hb, SCARF_CHAIN, Board):
    """The armature `Rig`: the same bones for every rider. hb: four points for the hat chain (hat1..hat3);
    SCARF_CHAIN: four points for the scarf tail (scarf1..scarf3)."""
    global arm, BONES, DEFORM, E
    arm = bpy.data.armatures.new('Rig')
    Rig = link(bpy.data.objects.new('Rig', arm))
    select_only(Rig)
    bpy.ops.object.mode_set(mode='EDIT')
    E = arm.edit_bones


    def bone(name, head, tail, parent=None, deform=True, roll_up=None):
        b = E.new(name)
        b.head, b.tail = V(head), V(tail)
        if parent:
            b.parent = E[parent]
        b.use_deform = deform
        if roll_up is not None:
            b.align_roll(V(roll_up))
        return b


    bone('root', (0, 0, 0), (0, -0.3, 0), deform=False, roll_up=(0, 0, 1))
    bone('board', (0, 0, 0.02), (0, 0.4, 0.02), 'root', deform=True, roll_up=(0, 0, 1))   # (deforms: boards skin to it)
    bone('hips', J['pelvis'], J['spine'], 'root', roll_up=(1, 0, 0))
    bone('spine', J['spine'], J['chest'], 'hips', roll_up=(1, 0, 0))
    bone('chest', J['chest'], J['neck'], 'spine', roll_up=(1, 0, 0))
    bone('neck', J['neck'], J['head'], 'chest', roll_up=(1, 0, 0))
    bone('head', J['head'], J['headtop'], 'neck', roll_up=(1, 0, 0))
    bone('hat1', hb[0], hb[1], 'head', roll_up=(1, 0, 0))
    bone('hat2', hb[1], hb[2], 'hat1', roll_up=(1, 0, 0))
    bone('hat3', hb[2], hb[3], 'hat2', roll_up=(1, 0, 0))
    bone('scarf1', SCARF_CHAIN[0], SCARF_CHAIN[1], 'chest', roll_up=(0, 0, 1))
    bone('scarf2', SCARF_CHAIN[1], SCARF_CHAIN[2], 'scarf1', roll_up=(0, 0, 1))
    bone('scarf3', SCARF_CHAIN[2], SCARF_CHAIN[3], 'scarf2', roll_up=(0, 0, 1))
    for s, side in ((1, 'L'), (-1, 'R')):
        d = (J['wrist.' + side] - J['elbow.' + side]).normalized()
        bone('upperarm.' + side, J['shoulder.' + side], J['elbow.' + side], 'chest', roll_up=(0, 0, 1))
        bone('forearm.' + side, J['elbow.' + side], J['wrist.' + side], 'upperarm.' + side, roll_up=(0, 0, 1))
        bone('hand.' + side, J['wrist.' + side], J['wrist.' + side] + d * 0.17, 'forearm.' + side, roll_up=(0, 0, 1))
        bone('thigh.' + side, J['hip.' + side], J['knee.' + side], 'hips', roll_up=(1, 0, 0))
        bone('shin.' + side, J['knee.' + side], J['ankle.' + side], 'thigh.' + side, roll_up=(1, 0, 0))
        bone('foot.' + side, J['ankle.' + side], J['ankle.' + side] + V((0.2, 0, -0.06)), 'board', roll_up=(0, 0, 1))
    bpy.ops.object.mode_set(mode='OBJECT')

    for side in ('L', 'R'):
        c = Rig.pose.bones['shin.' + side].constraints.new('IK')
        c.target = Rig
        c.subtarget = 'foot.' + side
        c.chain_count = 2
        c.use_stretch = False

    # board on its bone
    if Board is not None:
        Board.parent = Rig
        Board.parent_type = 'BONE'
        Board.parent_bone = 'board'
        bpy.context.view_layer.update()
        Board.matrix_world = Matrix()
    DEFORM = [b.name for b in arm.bones if b.use_deform]
    BONES = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm.bones}
    return Rig


# ---------------------------------------------------------------- skin weights


def set_weights(ob, weights):
    """weights: per vertex a dict bone -> weight."""
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    groups = {n: ob.vertex_groups.new(name=n) for n in DEFORM}
    for i, w in enumerate(weights):
        tot = sum(w.values())
        items = sorted(w.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(v for _, v in items) or 1
        for n, v in items:
            if v / tot > 1e-3:
                groups[n].add([i], v / tot, 'REPLACE')


def seg_dist(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length, t


def rigid(ob, bname):
    set_weights(ob, [{bname: 1.0} for _ in ob.data.vertices])


def chain(ob, names, pts):
    """Weights along a chain of bones by where each vertex lies along it."""
    ws = []
    for v in ob.data.vertices:
        p = v.co
        best = None
        for i in range(len(pts) - 1):
            d, t = seg_dist(p, pts[i], pts[i + 1])
            if best is None or d < best[0]:
                best = (d, i, t)
        _, i, t = best
        w = {names[i]: 1.0}
        if t < 0.3 and i > 0:
            k = 0.5 + t / 0.6
            w = {names[i]: k, names[i - 1]: 1 - k}
        elif t > 0.7 and i < len(names) - 1:
            k = 0.5 + (1 - t) / 0.6
            w = {names[i]: k, names[i + 1]: 1 - k}
        ws.append(w)
    set_weights(ob, ws)




def soft(ob, allowed, falloff=None, power=6, knees=True):
    """Weights by distance to each allowed bone, then smoothed over the mesh."""
    falloff = falloff or {}
    me = ob.data
    ws = []
    for v in me.vertices:
        w = {}
        for n in allowed:
            d, _ = seg_dist(v.co, *BONES[n])
            d = d / falloff.get(n, 1.0)
            w[n] = 1.0 / (d ** power + 1e-9)
        tot = sum(w.values())
        ws.append({n: x / tot for n, x in w.items()})
    # smooth over the mesh's edges so the joins bend softly
    nbr = [[] for _ in me.vertices]
    for e in me.edges:
        a, b = e.vertices
        nbr[a].append(b)
        nbr[b].append(a)
    for _ in range(6):
        new = []
        for i, w in enumerate(ws):
            acc = dict(w)
            for j in nbr[i]:
                for n, x in ws[j].items():
                    acc[n] = acc.get(n, 0) + x
            tot = sum(acc.values())
            new.append({n: x / tot for n, x in acc.items()})
        ws = new
    if knees:
        ws = [sharp_knee(v.co, w) for v, w in zip(me.vertices, ws)]
    set_weights(ob, ws)
    return ws


def sharp_knee(co, w, span=0.022):
    """Share a vertex's leg weight between thigh and shin by which side of the knee it is on, over a short span, so a
    leg folds at a joint instead of bending like a tube."""
    for side in ('L', 'R'):
        th, sh = 'thigh.' + side, 'shin.' + side
        t = w.get(th, 0.0) + w.get(sh, 0.0)
        if t <= 0:
            continue
        hip, knee, ankle = BONES[th][0], BONES[th][1], BONES[sh][1]
        n = ((knee - hip).normalized() + (ankle - knee).normalized()).normalized()
        d = (V(co) - knee).dot(n)
        x = max(0.0, min(1.0, (d + span) / (2 * span)))
        k = x * x * (3 - 2 * x)
        w = dict(w)
        w[th], w[sh] = t * (1 - k), t * k
    return w


def copy_from(ob, src):
    kd = KDTree(len(src.data.vertices))
    for i, v in enumerate(src.data.vertices):
        kd.insert(v.co, i)
    kd.balance()
    sw = [{} for _ in src.data.vertices]
    names = {g.index: g.name for g in src.vertex_groups}
    for v in src.data.vertices:
        for g in v.groups:
            sw[v.index][names[g.group]] = g.weight
    set_weights(ob, [dict(sw[kd.find(v.co)[1]]) for v in ob.data.vertices])



def racing_cuffs(radius, mat, edge):
    kit = []
    for side in ['L', 'R']:
        el, wr = J['elbow.' + side], J['wrist.' + side]
        d, a, b = axes(wr - el)
        for t, depth, color in [(0.68, .034, mat), (0.45, .013, edge)]:
            ring = curve_tube('RibbedCuff', ring_pts(el.lerp(wr, t), a, b, radius, radius, 16),
                              depth, color, cyclic=True, res=1, resu=2, tris=200)
            rigid(ring, 'forearm.' + side)
            kit.append(ring)
    return kit


def join_parts(parts, active, name, Rig):
    """Join the parts into one mesh skinned to the rig, its material slots merged by name."""
    select_only(active)
    for p in parts:
        p.select_set(True)
    bpy.ops.object.join()
    Elf = active
    Elf.name = name
    Elf.data.name = name
    Elf.parent = Rig
    mod = Elf.modifiers.new('Rig', 'ARMATURE')
    mod.object = Rig
    # merge duplicate material slots left by the join
    slots = {}
    remap = []
    for i, m in enumerate(Elf.data.materials):
        if m.name not in slots:
            slots[m.name] = len(slots)
        remap.append(slots[m.name])
    mats = list(Elf.data.materials)
    idx = [remap[p.material_index] for p in Elf.data.polygons]
    Elf.data.materials.clear()
    for n in slots:
        Elf.data.materials.append(MATS[n])
    for p, k in zip(Elf.data.polygons, idx):
        p.material_index = k
    return Elf


P = None
ACTIONS = []

def upd():
    bpy.context.view_layer.update()


def reset():
    for pb in P:
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
    upd()


def rot(name, axis, deg, pivot=None):
    pb = P[name]
    M = pb.matrix.copy()
    c = V(pivot) if pivot is not None else M.translation.copy()
    R = Matrix.Rotation(math.radians(deg), 4, V(axis).normalized())
    pb.matrix = Matrix.Translation(c) @ R @ Matrix.Translation(-c) @ M
    upd()


def move(name, d):
    pb = P[name]
    M = pb.matrix.copy()
    M.translation += V(d)
    pb.matrix = M
    upd()


def aim(name, target):
    pb = P[name]
    head, tail = pb.head.copy(), pb.tail.copy()
    q = (tail - head).rotation_difference(V(target) - head)
    M = pb.matrix.copy()
    pb.matrix = Matrix.Translation(head) @ q.to_matrix().to_4x4() @ Matrix.Translation(-head) @ M
    upd()


def reach(side, wrist, pole):
    """Point the arm so the wrist lands at `wrist`, the elbow bending toward `pole`."""
    up, fo = P['upperarm.' + side], P['forearm.' + side]
    a, b = up.length, fo.length
    S = up.head.copy()
    W = V(wrist)
    d = W - S
    L_ = min(d.length, a + b - 1e-3)
    dn = d.normalized()
    cosA = (a * a + L_ * L_ - b * b) / (2 * a * L_)
    A = math.acos(max(-1, min(1, cosA)))
    pn = (V(pole) - S)
    pn = (pn - pn.dot(dn) * dn).normalized()
    elbow = S + dn * math.cos(A) * a + pn * math.sin(A) * a
    aim('upperarm.' + side, elbow)
    aim('forearm.' + side, S + dn * L_)


def key_all(f):
    for pb in P:
        pb.keyframe_insert('location', frame=f)
        pb.keyframe_insert('rotation_quaternion', frame=f)




def action(name, frames, cyclic=False):
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    RIG.animation_data.action = act
    for f, pose in frames:
        reset()
        pose()
        key_all(f)
    if cyclic:
        act.use_cyclic = True
    try:
        for fc in act.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'
    except AttributeError:
        pass
    ACTIONS.append(act)
    return act


def look_down_hill():
    """Turn the neck so the head looks straight down the hill again, whatever the chest has turned: the camera behind
    must see the back of the head, never the face."""
    pb = P['head']
    posed = (pb.matrix.to_3x3() @ pb.bone.matrix_local.to_3x3().inverted()) @ F
    a = math.atan2(posed.y, posed.x) - math.atan2(F.y, F.x)
    rot('neck', (0, 0, 1), -math.degrees(a))


def flutter(t, amp=1.0, lift=0.3, side0=0.32):
    """The scarf tail streams back up the hill (-Y) and out over the toe side, clear of the bib, whatever the body
    does; each link lags the one before it, so the wave runs down the tail. The hat tip swings a beat behind the head.
    t in 0..1 is the phase."""
    w = 2 * math.pi * t
    for i, name in enumerate(('scarf1', 'scarf2', 'scarf3')):
        pb = P[name]
        ph = w - i * 1.4
        side = side0 + 0.07 * i + 0.22 * amp * math.sin(ph)
        up = lift + 0.05 * i + 0.22 * amp * math.sin(ph + 0.9)
        d = V((side, -1.0, up)).normalized()
        aim(name, pb.head + d * pb.length)
    rot('hat1', (1, 0, 0), 3 * amp * math.sin(w - 0.4))
    rot('hat2', (1, 0, 0), 7 * amp * math.sin(w - 1.0))
    rot('hat3', (1, 0, 0), 11 * amp * math.sin(w - 1.7))
    rot('hat3', (0, 1, 0), 7 * amp * math.sin(w - 1.2))


def elf_ride(t):
    w = 2 * math.pi * t
    bob = 0.5 - 0.5 * math.cos(w)          # 0 at the top of the bob, 1 at the bottom
    # weight down over bent knees, hips a touch toward the toes; the shoulders counter the hips
    move('hips', (0.025 + 0.012 * bob, 0, -0.042 - 0.085 * bob))
    rot('hips', (0, 0, 1), 7 * math.sin(w))
    rot('spine', (0, 1, 0), 2 + 2 * bob)
    rot('chest', (0, 1, 0), 3 + 2 * bob)
    rot('chest', (0, 0, 1), -8 - 10 * math.sin(w))
    rot('neck', (0, 0, 1), 2 + 5 * math.sin(w))
    rot('head', (0, 1, 0), -6 - 5 * bob)
    rot('upperarm.L', (1, 0, 0), 12 * math.sin(w))
    rot('upperarm.R', (1, 0, 0), -12 * math.sin(w + 0.6))
    rot('upperarm.L', (0, 0, 1), -6)
    rot('forearm.L', (1, 0, 0), 5 * math.sin(w - 0.5))
    rot('forearm.R', (1, 0, 0), -5 * math.sin(w))
    look_down_hill()
    rot("hand.L", (0,1,0), 9*math.sin(w-.45))
    flutter(t, 1.14)


def tuck_pose(t):
    w = 2 * math.pi * t
    move('hips', (0.13, 0, -0.26 - 0.008 * math.sin(w)))
    rot('hips', (0, 1, 0), 4)
    rot('spine', (0, 1, 0), 15)
    rot('chest', (0, 1, 0), 15)
    rot('neck', (0, 1, 0), -16)
    rot('head', (0, 1, 0), -24)
    # hands in front of the knees, elbows tucked
    kl, kr = V((0.30, 0.25, 0.30)), V((0.30, -0.16, 0.27))
    sh = P['upperarm.L'].head
    reach('L', kl + V((0.08, 0.04, 0.1)), sh + V((0.0, 0.1, -0.35)))
    sh = P['upperarm.R'].head
    reach('R', kr + V((0.08, 0.0, 0.1)), sh + V((0.0, -0.1, -0.35)))
    rot('hand.L', (0, 1, 0), 40)
    rot('hand.R', (0, 1, 0), 40)
    rot('hat1', (1, 0, 0), 14)
    look_down_hill()
    flutter(t, 1.5, lift=0.1)


def air_pose(t):
    w = 2 * math.pi * t
    # knees high: the board comes right up under the hips, the nose a touch high
    move('board', (0.0, 0, 0.36 + 0.01 * math.sin(w)))
    rot('board', (1, 0, 0), 8, pivot=P['board'].head)
    rot('board', (0, 1, 0), 6, pivot=P['board'].head)
    move('hips', (0.07, 0, -0.06))
    rot('hips', (0, 1, 0), 3)
    rot('spine', (0, 1, 0), 14)
    rot('chest', (0, 1, 0), 10)
    rot('chest', (0, 0, 1), -8)
    rot('neck', (0, 1, 0), -10)
    rot('head', (0, 1, 0), -14)
    # back hand grabs the toe edge between the feet
    grab = P['board'].matrix @ V((0.21, -0.08, 0.03))
    sh = P['upperarm.R'].head
    reach('R', grab + V((0.0, 0.0, 0.1)), sh + V((0.3, -0.3, 0.1)))
    rot('hand.R', (0, 1, 0), 70)
    # the free arm up high, reaching out ahead
    sh = P['upperarm.L'].head
    reach('L', sh + V((0.02, 0.22, 0.42)), sh + V((-0.2, 0.1, -0.3)))
    rot('hat1', (1, 0, 0), -12)
    look_down_hill()
    flutter(t, 1.3, lift=0.5)


def skid_pose(t):
    w = 2 * math.pi * t
    # the board set on its heel edge, the rider sat back against it, arms wide
    rot('board', (0, 1, 0), -13, pivot=P['board'].head)
    move('board', (0, 0, 0.045))
    move('hips', (-0.1, -0.03, -0.1))
    rot('hips', (0, 1, 0), -5)
    rot('spine', (0, 1, 0), -10)
    rot('chest', (0, 1, 0), -10)
    rot('chest', (0, 0, 1), -10)
    rot('neck', (0, 1, 0), 6)
    rot('head', (0, 1, 0), 8)
    sh = P['upperarm.L'].head
    reach('L', sh + V((0.08, 0.40, 0.2 + 0.03 * math.sin(w))), sh + V((-0.2, 0, -0.3)))
    sh = P['upperarm.R'].head
    reach('R', sh + V((0.06, -0.40, 0.22 + 0.03 * math.sin(w + 1))), sh + V((-0.2, 0, -0.3)))
    rot('hand.L', (1, 0, 0), -25)
    rot('hand.R', (1, 0, 0), 25)
    look_down_hill()
    flutter(t, 1.3, lift=0.2)



def ride_pose(t):
    w = 2 * math.pi * t
    bob = 0.5 - 0.5 * math.cos(w)          # 0 at the top of the bob, 1 at the bottom
    # weight down over bent knees, hips a touch toward the toes; the shoulders counter the hips
    move('hips', (0.025 + 0.012 * bob, 0, -0.05 - 0.04 * bob))
    rot('hips', (0, 0, 1), 4 * math.sin(w))
    rot('spine', (0, 1, 0), 2 + 2 * bob)
    rot('chest', (0, 1, 0), 3 + 2 * bob)
    rot('chest', (0, 0, 1), -6 - 6 * math.sin(w))
    rot('neck', (0, 0, 1), 2 + 5 * math.sin(w))
    rot('head', (0, 1, 0), -6 - 5 * bob)
    rot('upperarm.L', (1, 0, 0), 7 * math.sin(w))
    rot('upperarm.R', (1, 0, 0), -7 * math.sin(w + 0.6))
    rot('upperarm.L', (0, 0, 1), -6)
    rot('forearm.L', (1, 0, 0), 5 * math.sin(w - 0.5))
    rot('forearm.R', (1, 0, 0), -5 * math.sin(w))
    look_down_hill()
    flutter(t)


def club_ride(t, kind):
    """Each rider keeps the board and IK contacts of the shared run."""
    if kind is None:
        ride_pose(t)
        return
    if kind == 'elf':
        elf_ride(t)
        return
    ride_pose(t)
    w = math.tau*t
    wave, dip = math.sin(w), (1-math.cos(w))*.5
    if kind == 'polar_bear':
        move('hips', (.014, .018*wave, -.035-.026*dip))
        rot('chest', (0,1,0), 7)
        rot('neck', (0,1,0), -6)
        spread = -15 + 3*wave
    elif kind == 'penguin':
        move('hips', (0,.025*wave,.015*math.cos(2*w)))
        rot('spine', (1,0,0), 7*wave)
        spread = -8 + 17*math.sin(2*w)
    elif kind == 'snowman':
        rot('chest', (1,0,0), 9*wave)
        rot('head', (1,0,0), -6*math.sin(w-.6))
        spread = 6 + 3*wave
    elif kind == 'gingerbread':
        move('hips', (0,0,.025*math.cos(2*w)-.012))
        rot('chest', (0,0,1), 8*wave)
        spread = 5 + 10*math.sin(w-.5)
    else:
        move('hips', (.018,0,-.055+.013*wave))
        rot('spine', (0,1,0), 11)
        rot('neck', (0,1,0), -8)
        spread = -12 + 4*wave
    for sign, side in ((1,'L'),(-1,'R')):
        rot('upperarm.'+side, (1,0,0), sign*spread)
        if kind == 'reindeer':
            rot('upperarm.'+side,(0,0,1),sign*18)
        if kind == 'gingerbread':
            rot('forearm.'+side,(1,0,0),sign*12)
    look_down_hill()


def make_actions(Rig, kind=None):
    """Key the four actions onto the rig and stash them as NLA tracks."""
    global P, RIG
    RIG = Rig
    P = Rig.pose.bones
    select_only(Rig)
    bpy.ops.object.mode_set(mode='POSE')
    for pb in P:
        pb.rotation_mode = 'QUATERNION'
    Rig.animation_data_create()
    duration = {'polar_bear': 36, 'snowman': 32, 'penguin': 24, 'gingerbread': 24, 'reindeer': 28}.get(kind,24)
    frames = sorted({round(i*duration/8) for i in range(9)}) if kind != 'elf' else (0,6,12,18,24)
    action('ride', [(f, (lambda f=f: club_ride(f/duration, kind))) for f in frames], cyclic=True)
    action('tuck', [(f, (lambda f=f: tuck_pose(f / 24))) for f in (0, 12, 24)], cyclic=True)
    action('air', [(f, (lambda f=f: air_pose(f / 24))) for f in (0, 12, 24)], cyclic=True)
    action('skid', [(f, (lambda f=f: skid_pose(f / 24))) for f in (0, 12, 24)], cyclic=True)
    Rig.animation_data.action = None
    reset()
    for act in ACTIONS:
        tr = Rig.animation_data.nla_tracks.new()
        tr.name = act.name
        st = tr.strips.new(act.name, 0, act)
        tr.mute = True
    bpy.ops.object.mode_set(mode='OBJECT')


def export(Elf, Board, Rig, OUT, keep=(), animations=True):
    """The GLB: the mesh (and the board, and any objects in keep) and the rig with its four actions; nothing else."""
    meshes = [o for o in (Elf, Board, *keep) if o is not None]
    tris = sum(len(p.vertices) - 2 for o in meshes for p in o.data.polygons)
    print('TRIS', tris, ' '.join('%s %d' % (o.name, sum(len(p.vertices) - 2 for p in o.data.polygons)) for o in meshes))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for o in list(bpy.data.objects):
        if o not in meshes and o is not Rig:
            bpy.data.objects.remove(o)
    bpy.ops.export_scene.gltf(
        filepath=OUT, export_format='GLB', use_selection=False, export_apply=True,
        export_animations=animations, export_animation_mode='ACTIONS', export_force_sampling=True,
        export_cameras=False, export_lights=False, export_skins=True, export_def_bones=False,
        export_anim_slide_to_zero=True, export_yup=True, export_texcoords=any(o.data.uv_layers.get('Club') or o.data.uv_layers.get('Alpine') for o in meshes), export_extras=False,
    )
    print('WROTE', OUT, os.path.getsize(OUT))


def preview_bib(number='1'):
    """Show only the chosen digit in Blender, matching the game's primitive selection."""
    for mesh in bpy.data.meshes:
        unused = {i for i, m in enumerate(mesh.materials) if m and m.name in ('lane1', 'lane2', 'lane3', 'lane4')
                  and m.name != 'lane' + number}
        if unused:
            bm = bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in unused], context='FACES')
            bm.to_mesh(mesh)
            bm.free()


def shots(OUT, SHOTS):
    """Previews rendered from the exported file, re-imported."""
    os.makedirs(SHOTS, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=OUT)
    preview_bib()
    rig = bpy.data.objects['Rig']
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE'
    sc.render.resolution_x = sc.render.resolution_y = int(arg('--px', 900))
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('w')
    sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = hexc('#cfe3f5')
    bg.inputs['Strength'].default_value = 0.9
    sun = bpy.data.lights.new('sun', 'SUN')
    sun.energy = 3.2
    sun.angle = math.radians(20)
    so = link(bpy.data.objects.new('sun', sun))
    so.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
    fill = bpy.data.lights.new('fill', 'SUN')
    fill.energy = 1.0
    fill.angle = math.radians(40)
    fo = link(bpy.data.objects.new('fill', fill))
    fo.rotation_euler = (math.radians(60), 0, math.radians(150))
    try:
        sc.eevee.taa_render_samples = 32
        sc.eevee.use_shadows = True
    except Exception:
        pass
    # ground for contact
    cam_d = bpy.data.cameras.new('cam')
    cam = link(bpy.data.objects.new('cam', cam_d))
    sc.camera = cam

    def look(loc, target, lens):
        cam.location = loc
        d = V(target) - V(loc)
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        cam_d.lens = lens

    ad = rig.animation_data or rig.animation_data_create()
    for tr in list(ad.nla_tracks):
        ad.nla_tracks.remove(tr)

    def use(name, frame):
        act = bpy.data.actions.get(name)
        if act is None:
            act = next(a for a in bpy.data.actions if a.name.startswith(name))
        ad.action = act
        try:
            if act.slots and ad.action_slot is None:
                ad.action_slot = act.slots[0]
        except AttributeError:
            pass
        sc.frame_set(frame)

    print('ACTIONS', [a.name for a in bpy.data.actions])
    views = {
        'chase': ((0, -6, 2.7), (0, 0, 0.85), 85),
        'front34': ((3.2, 4.6, 1.7), (0.02, 0.05, 0.9), 70),
        'side': ((6, 0.0, 1.0), (0, 0, 0.88), 75),
        'face': ((1.6, 3.4, 1.55), (0.03, 0.03, 1.35), 85),
        'back34': ((-4.0, -4.2, 2.0), (0, 0, 0.9), 75),
        'headon': ((0.03, 2.6, 1.47), (0.03, 0.02, 1.42), 85),       # the face, straight on
        'chaseoff': ((2.5, -6, 2.7), (0, 0, 0.85), 85),            # the chase camera with the rider a lane over
    }
    jobs = [('ride', 0, v) for v in views] + [('ride', 12, 'chase')] + [(a, 12, 'chase') for a in ('tuck', 'air', 'skid')] + \
        [(a, 12, 'front34') for a in ('tuck', 'air', 'skid')] + [(a, 12, 'side') for a in ('tuck', 'air', 'skid')] + [
        (a, 12, 'chaseoff') for a in ('tuck', 'air', 'skid')]
    jobs = [j for j in jobs if j[2] not in ('chaseoff',) or j[0] != 'ride' or j[1] == 0]
    only = arg('--only')
    for name, frame, view in jobs:
        tag = '%s_%s_%d' % (name, view, frame)
        if only and only not in tag:
            continue
        use(name, frame)
        look(*views[view])
        sc.render.filepath = os.path.join(SHOTS, tag + '.png')
        bpy.ops.render.render(write_still=True)
        print('SHOT', sc.render.filepath)


# ================================================================ the kit of worn things (the characters after the elf)
def chest(x, y, z, tw=TWIST_CHEST):
    """A point in the upper body's frame (it is turned toward the nose by tw degrees)."""
    return rz((x, y, z), tw)


def cast(ob, c, d, out=0.0):
    """Where a ray from outside toward c along -d meets ob's surface, and the normal there."""
    d = V(d).normalized()
    ok, p, n, _ = ob.ray_cast(V(c) + d * 1.5, -d)
    if not ok:
        return V(c) + d * 0.2, d
    return p + n * out, n


def ring_at(c, rf, rl, R=None, f=None, l=None):
    """at(a, o, du): a point round an elliptical ring (centre c, radii rf along f, rl along l, turned by R)."""
    f = f or F
    l = l or L
    R = R or Matrix.Identity(3)

    def at(a, o=0.0, du=0.0):
        return c + R @ (f * (math.cos(a) * (rf + o)) + l * (math.sin(a) * (rl + o)) + U * du)
    return at


def make_goggles(at, frame_mat='team', A=36, H=0.048, DU=0.03, O=0.1, strap=(36, 326), strap_o=0.04, tag=''):
    """Goggles on a ring round the head: a rounded frame, a domed lens with a glint, a strap round the back."""
    GA = math.radians(A)

    def gog_pt(th, k=1.0, o=0.0, n=4.0):
        c, s_ = math.cos(th), math.sin(th)
        a = k * GA * math.copysign(abs(c) ** (2 / n), c)
        du = k * H * math.copysign(abs(s_) ** (2 / n), s_)
        return at(a, O + o, DU + du)

    outline = [gog_pt(2 * math.pi * i / 32) for i in range(32)]
    frame = curve_tube('GoggleFrame' + tag, outline, 0.015, frame_mat, res=3, cyclic=True, resu=4, tris=700)
    bm = bmesh.new()
    rings = []
    for kk in range(6):
        k = 1.0 - kk / 6
        rings.append([bm.verts.new(gog_pt(2 * math.pi * i / 32, k * 0.96, 0.004 + 0.02 * (1 - k * k))) for i in range(32)])
    mid = bm.verts.new(gog_pt(0, 0, 0.028))
    for r in range(5):
        for i in range(32):
            bm.faces.new((rings[r][i], rings[r][(i + 1) % 32], rings[r + 1][(i + 1) % 32], rings[r + 1][i]))
    for i in range(32):
        bm.faces.new((rings[5][i], rings[5][(i + 1) % 32], mid))
    me = bpy.data.meshes.new('GoggleLens' + tag)
    bm.to_mesh(me)
    bm.free()
    lens = link(bpy.data.objects.new('GoggleLens' + tag, me))
    so = lens.modifiers.new('thick', 'SOLIDIFY')
    so.thickness = 0.008
    finish(lens, 'dark', tris=500, smooth=0)
    glint = curve_tube('GoggleGlint' + tag, [gog_pt(math.radians(a), 0.62, 0.033) for a in (150, 128, 108)], 0.007, 'trim',
                       res=1, resu=4, tris=60)
    parts = [frame, lens, glint]
    if strap:
        parts.append(curve_tube('GoggleStrap' + tag, [at(math.radians(a), strap_o, DU) for a in range(strap[0], strap[1], 10)],
                                0.006, 'dark', extrude=0.02, res=1, resu=3, tris=300))
    return parts


def fluff_ball(name, c, r, mat='trim', tris=900):
    """A pom: tufts round a sphere."""
    pom = Blob(name, res=0.007)
    pom.ball(c, r * 0.93)
    for i in range(22):
        z = 1 - 2 * (i + 0.5) / 22
        rr = math.sqrt(1 - z * z)
        a = i * 2.39996
        d = V((math.cos(a) * rr, math.sin(a) * rr, z))
        pom.ball(c + d * (r * 0.8 + 0.008 * math.sin(i * 3.1)), r * 0.4)
    return pom.mesh(mat, tris=tris)


def make_beanie(c, rf, rl, h, R=None, mat='team', cuff_mat='team', pom_r=0.07, ribs=True, tag=''):
    """A bobble beanie: a knitted dome (ribbed), a rolled cuff, a pom. c is the cuff's centre; the dome rises h above it.
    Returns (parts, at, pom, hat_chain): at() runs round the cuff (for goggles pushed up onto it)."""
    R = R or Matrix.Identity(3)
    bm = bmesh.new()
    NA, NE = 32, 10
    rows = []
    for e in range(NE):
        phi = math.radians(-12 + 100 * e / NE)
        row = []
        for i in range(NA):
            th = 2 * math.pi * i / NA
            rib = 1 + (0.018 * math.cos(16 * th) if ribs else 0) * max(0.0, math.cos(phi))
            p = c + R @ (F * (math.cos(phi) * math.cos(th) * (rf + 0.012) * rib) + L * (math.cos(phi) * math.sin(th) * (rl + 0.012) * rib)
                         + U * (max(math.sin(phi), -0.2) * h))
            row.append(bm.verts.new(p))
        rows.append(row)
    top = bm.verts.new(c + R @ (U * h * 1.0))
    for e in range(NE - 1):
        for i in range(NA):
            bm.faces.new((rows[e][i], rows[e][(i + 1) % NA], rows[e + 1][(i + 1) % NA], rows[e + 1][i]))
    for i in range(NA):
        bm.faces.new((rows[-1][i], rows[-1][(i + 1) % NA], top))
    me = bpy.data.meshes.new('Beanie' + tag)
    bm.to_mesh(me)
    bm.free()
    dome = link(bpy.data.objects.new('Beanie' + tag, me))
    so = dome.modifiers.new('thick', 'SOLIDIFY')
    so.thickness = 0.012
    s = dome.modifiers.new('sub', 'SUBSURF')
    s.levels = 1
    finish(dome, mat, tris=1500, smooth=0)
    at = ring_at(c, rf + 0.02, rl + 0.02, R)
    cuff = curve_tube('BeanieCuff' + tag, [at(2 * math.pi * i / 28) for i in range(28)], 0.03, cuff_mat, extrude=0.03,
                      res=3, cyclic=True, resu=3, tris=900)
    pom_c = c + R @ (U * (h + pom_r * 0.75))
    pom = fluff_ball('Pom' + tag, pom_c, pom_r)
    chain_pts = [c + R @ (U * 0.04), c + R @ (U * h * 0.45), c + R @ (U * h * 0.85), pom_c]
    at_cuff = ring_at(c, rf + 0.02, rl + 0.02, R)
    return [dome, cuff, pom], at_cuff, pom_c, chain_pts


def make_scarf(mat='jacket', stripe='trim', cx=0.03, cz=1.145, rx=0.125, ry=0.135, r=0.058, knot=(0.07, -0.15),
               tail_d=(0.35, -1.0, 0.22), tag=''):
    """A scarf: two turns round the neck, a knot on the toe side, a striped tail streaming back up the hill (clear of the
    bib on the heel side) and a short end hanging. Returns (wrap, tail, short, TAIL0, chain)."""
    sc = Blob('ScarfWrap' + tag, res=0.009)
    for i in range(18):
        a = 2 * math.pi * i / 18
        sc.ball(chest(cx + rx * math.cos(a), ry * math.sin(a), cz + 0.015 * math.cos(a)), r)
    for i in range(18):
        a = 2 * math.pi * (i + 0.5) / 18
        sc.ball(chest(cx + (rx + 0.005) * math.cos(a), (ry + 0.005) * math.sin(a), cz - 0.045 + 0.012 * math.cos(a)), r * 0.78)
    KNOT, T0, pts = scarf_path(cx, cz, rx, ry, knot, tail_d)
    sc.ball(KNOT, r * 1.03)
    wrap = sc.mesh(mat, tris=900)
    tail = curve_tube('ScarfTail' + tag, pts, 0.02, mat, extrude=0.058, tilt=[0.0, 0.1, 0.25, 0.2, 0.0, 0.1, 0.3, 0.2],
                      res=2, resu=7, tris=900)
    short = curve_tube('ScarfShort' + tag, [T0 + V((0.01, 0.0, -0.02)), T0 + V((0.05, -0.04, -0.10)), T0 + V((0.08, -0.07, -0.19)),
                                            T0 + V((0.10, -0.10, -0.25))], 0.018, mat, extrude=0.045, tilt=[1.4, 1.5, 1.6, 1.6],
                       res=2, resu=6, tris=400)
    for ob, bands in ((tail, ((0.26, 0.33), (0.46, 0.53), (0.66, 0.73), (0.84, 9))), (short, ((0.13, 0.19), (0.26, 9)))):
        if stripe:
            ob.data.materials.append(MATS[stripe])
            for p in ob.data.polygons:
                d = (V(p.center) - T0).length
                if any(a < d < b for a, b in bands):
                    p.material_index = 1
    return wrap, tail, short, T0, [T0, pts[3], pts[5], pts[7]]


def make_bib(probe, bib_c, backdir, w=0.29, h=0.28, tag='', ties=True):
    """A race bib worn on the back: a tabard panel in the team colour lying close on the back (it is skinned onto the
    surface, no slab and no gap), ties that wrap round toward the sides, and one bold white digit in the middle."""
    B = V(backdir).normalized()
    side = -B.cross(U).normalized()
    orient = frame_rot(side, U, B).to_matrix().to_4x4()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=15, y_segments=15, size=0.5)
    for v in bm.verts:                       # the square becomes a rounded rectangle (a superellipse)
        x, y = v.co.x * 2, v.co.y * 2
        m = max(abs(x), abs(y))
        if m > 1e-6:
            k = m / (abs(x) ** 6 + abs(y) ** 6) ** (1 / 6)
            v.co.x, v.co.y = x * k / 2, y * k / 2
    bmesh.ops.scale(bm, vec=(w, h, 1), verts=bm.verts)
    me = bpy.data.meshes.new('Bib' + tag)
    bm.to_mesh(me)
    bm.free()
    bib = link(bpy.data.objects.new('Bib' + tag, me))
    bib.matrix_world = Matrix.Translation(bib_c) @ orient
    sw = bib.modifiers.new('wrap', 'SHRINKWRAP')
    sw.target = probe
    sw.wrap_method = 'NEAREST_SURFACEPOINT'
    sw.wrap_mode = 'OUTSIDE_SURFACE'          # (always onto the outside, whichever side of the surface it started)
    sw.offset = 0.006
    so = bib.modifiers.new('thick', 'SOLIDIFY')
    so.thickness = 0.022
    so.offset = -1                           # (the thickness goes into the body: nothing stands off it)
    apply_mods(bib)
    bib.data.transform(bib.matrix_world)
    bib.matrix_world = Matrix()
    finish(bib, 'team', smooth=0)
    parts = [bib]
    # ties: two bands from the sides of the panel wrapping a little way round the body
    if ties:
        centre = bib_c - B * 0.22
        for dz in (h * 0.36, -h * 0.36):
            for sgn in (1, -1):
                pts = []
                for k in range(6):
                    a = (0.42 + 0.17 * k) * sgn
                    d = (Matrix.Rotation(a, 3, 'Z') @ B).normalized()
                    ok, p, n, _ = probe.ray_cast(centre + U * dz, d)
                    if ok:
                        pts.append(p + n * 0.001)
                if len(pts) > 2:
                    parts.append(curve_tube('BibTie' + tag, pts, 0.005, 'team', extrude=0.016, res=1, resu=3,
                                            taper=[1, 1, 1, 1, 0.8, 0.5][:len(pts)], tris=140))
    # the digit: bold, white, centred, lying on the panel
    font = None
    for f in ('C:/Windows/Fonts/ariblk.ttf', 'C:/Windows/Fonts/arialbd.ttf'):
        if os.path.exists(f):
            font = bpy.data.fonts.load(f)
            break
    # The game keeps just the called lane. Unnumbered outfits use the plain team patch.
    for number in '1234':
        cu = bpy.data.curves.new('Num', 'FONT')
        cu.body = number
        if font:
            cu.font = font
        cu.size = 0.23 * min(1.0, h / 0.28)
        cu.align_x = 'CENTER'
        cu.align_y = 'CENTER'
        cu.extrude = 0.004
        cu.resolution_u = 5
        tob = link(bpy.data.objects.new('NumC', cu))
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(tob.evaluated_get(dg))
        bpy.data.objects.remove(tob)
        mark = link(bpy.data.objects.new('BibMark' + tag, me))
        mark.matrix_world = Matrix.Translation(bib_c) @ orient
        apply_mods(mark)
        mark.data.transform(mark.matrix_world)
        mark.matrix_world = Matrix()
        for v in mark.data.vertices:
            front = (v.co - bib_c).dot(B) > 0
            ok, p, n, _ = bib.ray_cast(v.co + B * 0.4, -B)
            if ok:
                v.co = p + B * (0.003 if front else -0.003)
        finish(mark, 'lane' + number, smooth=0)
        parts.append(mark)
    return parts


def make_eyes(surface, spots, size=(0.02, 0.031, 0.045), mat='dark', tag=''):
    """Dark oval eyes with a glint, at spots: a list of (centre, direction) cast onto surface."""
    eyes = Blob('Eyes' + tag, res=0.005)
    glints = Blob('Glints' + tag, res=0.004)
    for k, (c, d) in enumerate(spots):
        p, n = cast(surface, c, d)
        side = U.cross(n).normalized()
        up = n.cross(side).normalized()
        s = 1 if k == 0 else -1
        eyes.ell(p - n * 0.006, size, frame_rot(n, side, up))
        glints.ball(p + n * (size[0] * 0.6) + up * size[2] * 0.36 - side * s * 0.008, size[1] * 0.35)
    return [eyes.mesh(mat, tris=240, smooth=0), glints.mesh('trim', tris=80, smooth=0)]


BIB_BACK = -rz((1, 0, 0), 16)


# ================================================================ the face kit
# The game draws an ink outline by pushing a copy of the mesh out along its normals and drawing its back faces, so a
# small separate piece standing proud of the head grows a thick dark ring. Every face feature here is therefore a cap:
# an ellipsoid sunk into the surface so that only its front shows and its widest part (where the ring would come
# from) lies under the surface. Flat colour patches (blush, inner ears) are painted onto the head mesh itself.
def surface_frame(n):
    side = U.cross(n)
    if side.length < 1e-4:
        side = V((0, 1, 0))
    side.normalize()
    return side, n.cross(side).normalized()


def cap(name, p, n, a, b, mat, e=0.008, rn=0.03, side=None, res=0.004, tris=300):
    """A cap: shows as an oval a x b (half sizes) standing e proud of the surface at p (normal n)."""
    if side is None:
        side, up = surface_frame(n)
    else:
        up = n.cross(side).normalized()
    sink = rn - e
    k = math.sqrt(max(0.05, 1 - (sink / rn) ** 2))
    bl = Blob(name, res=res)
    bl.ell(p - n * sink, (rn, a / k, b / k), frame_rot(n, side, up))
    return bl.mesh(mat, tris=tris, smooth=0)


def face_eye(head, c, d, w=0.075, h=0.09, white=True, look=(0.1, -0.05), lash='dark', iris=0.66, tag='', shine=(0.015, 0.017),
             shine2=0.0, lash_r=0.011, lash_lift=0.0):
    """A big cartoon eye on head: a white, a large dark iris looking a little toward the nose, a highlight, and a lash
    line over the top. c, d: aim (a point inside the head and the direction to come from). Returns the parts."""
    p, n = cast(head, c, d)
    side, up = surface_frame(n)
    parts = []
    base = head
    if white:
        sc = cap('Sclera' + tag, p, n, w / 2, h / 2, 'trim', e=0.01, rn=0.03, side=side, tris=500)
        parts.append(sc)
        base = sc
    ic = p + side * (look[0] * w) + up * (look[1] * h)
    ip, inn = cast(base, ic - n * 0.05, n)
    ir = cap('Iris' + tag, ip, inn, w * iris / 2 * (1 if white else 1.0), h * iris / 2 * 1.05, 'dark', e=0.006, rn=0.025,
             side=side, tris=400)
    parts.append(ir)
    hp_, hn = cast(ir, ip + up * (h * iris * 0.22) - side * (w * iris * 0.18) - inn * 0.05, inn)
    parts.append(cap('Shine' + tag, hp_, hn, shine[0], shine[1], 'trim', e=0.004, rn=0.015, side=side, tris=150))
    if shine2:
        q, qn = cast(ir, ip - up * (h * iris * 0.22) + side * (w * iris * 0.2) - inn * 0.05, inn)
        parts.append(cap('Shine2' + tag, q, qn, shine2, shine2, 'trim', e=0.003, rn=0.012, side=side, tris=80))
    if lash:
        pts = []
        for k in range(7):
            a = math.radians(8 + 164 * k / 6)
            q, qn = cast(head, p + side * (math.cos(a) * w * 0.55) + up * (math.sin(a) * h * 0.56 + lash_lift) - n * 0.05, n)
            pts.append(q - qn * 0.004)
        parts.append(curve_tube('Lash' + tag, pts, lash_r, lash, res=2, taper=[0.35, 0.8, 1, 1.05, 1, 0.8, 0.35], resu=3,
                                tris=260))
    return parts


def face_brow(head, pts_cd, r=0.018, mat='dark', tag=''):
    """A thick brow: a tapered tube along points cast onto head (pts_cd: (point, direction) pairs), half sunk."""
    pts = []
    for c, d in pts_cd:
        q, qn = cast(head, c, d)
        pts.append(q - qn * r * 0.35)
    return curve_tube('Brow' + tag, pts, r, mat, res=2, taper=[0.55, 1.0, 0.75][:len(pts)] if len(pts) == 3 else None,
                      resu=5, tris=220)


def face_mouth(head, c, d, width=0.11, smile=3.0, open_h=0.022, teeth=True, tongue=True, mat='dark', tag=''):
    """An open grin: a dark crescent (wide at the middle), teeth along the top, a tongue at the bottom; all caps."""
    p0, n0 = cast(head, c, d)
    side, up = surface_frame(n0)
    blob = Blob('Mouth' + tag, res=0.004)
    hw = width / 2
    N = 9
    centres = []
    for k in range(N):
        l = -hw + width * k / (N - 1)
        t = l / hw
        q, qn = cast(head, p0 + side * l + up * (smile * l * l) - n0 * 0.05, n0)
        r = 0.009 + open_h * (1 - t * t)
        drop = 0.45 * open_h * (1 - t * t)
        centres.append((q, qn, r, drop))
        blob.ball(q - up * drop - qn * r * 0.6, r)
    parts = [blob.mesh(mat, tris=500, smooth=0)]
    mouth = parts[0]
    mid = centres[N // 2]
    if teeth:
        # a row of top teeth: a wide cap along the top of the opening
        q, qn = cast(mouth, mid[0] - up * (mid[3] - mid[2] * 0.55) - n0 * 0.05, n0)
        parts.append(cap('Teeth' + tag, q, qn, width * 0.3, max(0.009, open_h * 0.42), 'trim', e=0.004, rn=0.02, side=side,
                         tris=200))
    if tongue:
        q, qn = cast(mouth, mid[0] - up * (mid[3] + mid[2] * 0.5) - n0 * 0.05, n0)
        parts.append(cap('Tongue' + tag, q, qn, width * 0.2, max(0.01, open_h * 0.5), 'blush', e=0.004, rn=0.02, side=side,
                         tris=200))
    return parts


def paint(ob, mat, test):
    """Give the faces of ob that pass test(centre, normal) the material mat (painted on, no separate piece)."""
    me = ob.data
    names = [m.name for m in me.materials]
    if mat not in names:
        me.materials.append(MATS[mat])
        names.append(mat)
    k = names.index(mat)
    for p in me.polygons:
        if test(V(p.center), V(p.normal)):
            p.material_index = k


def blush_test(centres, rx=0.05, ry=0.035):
    """A test for paint(): within an oval round any of the (point, normal) centres."""
    def t(c, n):
        for q, qn in centres:
            d = c - q
            if d.length > 0.08 or n.dot(qn) < 0.6:
                continue
            side, up = surface_frame(qn)
            if (d.dot(side) / rx) ** 2 + (d.dot(up) / ry) ** 2 < 1:
                return True
        return False
    return t


# ================================================================ the wardrobe: the reference chains and the fit
# The elf's floppy hat and the scarf tail define the hat and scarf bones of the wardrobe's rig; each character's own
# hat and scarf bones are those chains fitted to it (wardrobe_fit.py), so a fitted piece bends about the right points.
BRIM_U = 0.15
BRIM_RING = (HEAD_R[0] * 0.93, HEAD_R[1] * 0.93)
HAT_TILT = Matrix.Rotation(math.radians(-10), 3, L)        # the front of a brim up a little
BRIM_C = HC + HAT_TILT @ (U * BRIM_U)
HAT_BACK = V((-0.62, -0.58, 0)).normalized()                 # a floppy hat flops back over the heel side, up the hill
HAT_POM = BRIM_C + U * 0.05 + HAT_BACK * 0.48
HAT_CHAIN_REF = [BRIM_C + U * 0.08, BRIM_C + U * 0.27 + HAT_BACK * 0.08, BRIM_C + U * 0.27 + HAT_BACK * 0.3, HAT_POM]


def scarf_path(cx=0.03, cz=1.145, rx=0.125, ry=0.135, knot=(0.07, -0.15), tail_d=(0.35, -1.0, 0.22)):
    """The scarf's knot, tail start and tail points (the tail streams back up the hill over the toe side)."""
    knot_p = chest(cx + knot[0] - 0.03, knot[1] - (ry - 0.135), cz - 0.025)
    t0 = knot_p + V((0.0, -0.03, 0.0))
    td = V(tail_d).normalized()
    tn = td.cross(U).cross(td).normalized()
    pts = [t0, t0 + V((0.03, -0.08, 0.0))]
    for k in range(1, 7):
        d = 0.08 + k * 0.13
        pts.append(pts[1] + td * (d - 0.08) + tn * (0.035 * math.sin(k * 1.4)))
    return knot_p, t0, pts


_k, _t0, _pts = scarf_path()
SCARF_CHAIN_REF = [_t0, _pts[3], _pts[5], _pts[7]]

BONE_HEADS = {'head': J['head'], 'neck': J['neck'], 'chest': J['chest']}


def gl_to_bl(v):
    """A vector in the game's axes (x toes, y up, z back) in Blender's (x toes, y down the hill, z up)."""
    return V((v[0], -v[2], v[1]))


def fit_matrix(character, slot, piece=None):
    """The fit (wardrobe_fit.py) as a 4x4 matrix in Blender's axes: scale about the slot bone's rest head, then move."""
    import wardrobe_fit as W
    f = W.fit_of(character, slot, piece)
    sx, sy, sz = f['scale']
    S = Matrix.Diagonal((sx, sz, sy, 1.0))                     # (game x, y, z) -> (Blender x, z, y)
    P = BONE_HEADS[W.FIT_BONES[slot]]
    return Matrix.Translation(P + gl_to_bl(f['offset'])) @ S @ Matrix.Translation(-P)


def fitted_chains(character):
    """The character's own hat and scarf bone chains: the reference chains with its slot fits applied."""
    mh, ms = fit_matrix(character, 'hat'), fit_matrix(character, 'scarf')
    return [mh @ p for p in HAT_CHAIN_REF], [ms @ p for p in SCARF_CHAIN_REF]
