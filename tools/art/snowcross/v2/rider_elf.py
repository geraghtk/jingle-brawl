"""North Pole Snowboard Cross: the elf rider, rebuilt against its ComfyUI reference sheet (yd-3d-review/refs/elf.png),
on the shared rig and kit (../rider_common.py).

  blender --background --python tools/art/snowcross/v2/rider_elf.py -- [--out FILE.glb] [--shots DIR]

The sheet: a round friendly face (big dark teal eyes with whites and a shine, short brows, a small round nose, big
rosy cheeks, a small closed smile), pointed ears standing out sideways, a ginger fringe swept across under the hat;
a chubby green puffer to mid-thigh with horizontal quilting, a big hood lying on the back, a black belt with a gold
buckle, a name badge, red cuffs, green mittens; green knee breeches, dark socks, brown boots with round black toe
caps and green boot cuffs. Hat, goggles, scarf and board are the wardrobe's (the game dresses the rider), so the body
here carries none of them; the race bib stays on the back, as the game's chase camera wants it.

Materials: team (bib, badge frame), jacket (jacket, hood, hem), trousers (breeches, boot cuffs), skin, nose, blush,
eye (irises), mouth, trim (eye whites, shines, badge, bib digit), dark (pupils, lashes, belt, buttons, socks, toe caps,
soles, laces), scarf (the mittens), hair (hair, brows), accent (the red cuffs), leather (boots), gold (buckle).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403
import wardrobe_fit as W  # noqa: E402  (v2's: the fit the wardrobe is worn with)
import rider_common as C  # noqa: E402

OUT = os.path.abspath(arg('--out', r'C:\Users\Kevin\Art\yd-3d-review\elf\elf.glb'))
begin({'jacket': '#3f7a3a', 'trousers': '#47773b', 'skin': '#f6c9a9', 'hair': '#a95a2e', 'accent': '#cc2630',
       'scarf': '#3c6c34', 'blush': '#f6a2a0', 'nose': '#f2a48e', 'eye': '#1e3a44', 'mouth': '#7a3026',
       'leather': '#6e4026', 'gold': '#e2aa2a', 'dark': '#23262f'})


def set_mat(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(MATS[mat])
    return ob


# ---------------------------------------------------------------- the head: round, a wide soft lower face, full cheeks
FR = frame_rot(F, L, U)
skin = Blob('Skin', res=0.0062)
skin.ell(HC, (HEAD_R[0], HEAD_R[1], HEAD_R[2]), FR)
skin.ell(hp(0.06, 0, -0.1), (0.18, 0.235, 0.16), FR)              # a round, wide lower face
for s in (1, -1):
    skin.ball(hp(0.12, s * 0.135, -0.1), 0.092)                      # full cheeks
skin.ell(hp(0.14, 0, -0.19), (0.07, 0.08, 0.05), FR)                # a soft little chin
skin.ball(V((0.02, 0.0, 1.15)), 0.075)                              # neck
for s in (1, -1):
    # pointed ears standing out sideways, a little up and back, a broad base
    pts = [hp(-0.02, s * 0.21, -0.04), hp(-0.04, s * 0.29, -0.005), hp(-0.06, s * 0.37, 0.045), hp(-0.08, s * 0.445, 0.1)]
    skin.tube(pts, [0.072, 0.056, 0.032, 0.009], density=0.25, flat=F * 0.4)
Skin = skin.mesh('skin', tris=2400)


def on_skin(f, l, u, out=0.0):
    d = (F * f + L * l + U * u).normalized()
    ok, p, n, _ = Skin.ray_cast(HC + d * 1.0, -d)
    return p + n * out, n


face = []
# big kind eyes: whites, a large dark teal iris, a pupil, two shines, a thin lash line
for s in (1, -1):
    tag = 'L' if s > 0 else 'R'
    parts = face_eye(Skin, hp(0.0, s * 0.102, -0.03), F * 0.95 + L * s * 0.27, w=0.09, h=0.1, white=True, iris=0.82,
                     look=(-s * 0.03, -0.02), shine=(0.018, 0.021), shine2=0.0085, lash_r=0.0055, lash_lift=0.004, tag=tag)
    iris = next(p for p in parts if p.name.startswith('Iris'))
    set_mat(iris, 'eye')
    face += parts
    # short soft brows, well above the eyes, in the hair colour
    face.append(face_brow(Skin, [(hp(0, s * l, u), F * 0.9 + L * s * l * 1.5) for l, u in ((0.065, 0.062), (0.105, 0.075), (0.145, 0.066))],
                          r=0.0105, mat='hair'))
    # big rosy cheeks, low and out on the round of the face
    face.append(cap('Cheek' + tag, *on_skin(0.76, s * 0.56, -0.42), 0.038, 0.032, 'blush', e=0.0025, rn=0.012, tris=700))
# a small round nose
np_, nn = cast(Skin, hp(0, 0, -0.075), F)
nb = Blob('Nose', res=0.004)
nb.ell(np_ + nn * 0.008, (0.032, 0.036, 0.03), frame_rot(nn, L, U))
face.append(nb.mesh('nose', tris=400))
# a small closed smile
face += face_mouth(Skin, hp(0, 0, -0.142), F, width=0.11, smile=4.8, open_h=0.003, teeth=False, tongue=False, mat='mouth')
# the insides of the ears
inner = Blob('EarIn', res=0.005)
for s in (1, -1):
    pts = [hp(-0.005, s * 0.26, -0.025), hp(-0.03, s * 0.325, 0.008), hp(-0.055, s * 0.39, 0.055)]
    inner.tube([p_ + F * 0.011 for p_ in pts], [0.036, 0.026, 0.01], density=0.3, flat=F * 0.32)
face.append(inner.mesh('blush', tris=300))

# ---------------------------------------------------------------- hair: a cap over the crown, a fringe swept across
hair = Blob('Hair', res=0.0062)
hair.ell(HC + U * 0.014 - F * 0.014, (HEAD_R[0] + 0.012, HEAD_R[1] + 0.012, HEAD_R[2] + 0.014), FR)
hair.ell(hp(0.24, 0, 0.0), (0.2, 0.25, 0.19), FR, neg=True)         # (the face)
hair.ell(hp(0.0, 0, -0.33), (0.3, 0.3, 0.2), FR, neg=True)            # (the nape and under the ears)
for s_ in (1, -1):
    hair.ell(hp(0.02, s_ * 0.26, -0.07), (0.09, 0.08, 0.12), FR, neg=True)
# the fringe (its own blob, so the cuts above leave it whole): locks sweeping across the forehead, pointed tips
fringe = Blob('Fringe', res=0.0055)
for k, (a_deg, tip_u) in enumerate(((-58, 0.5), (-38, 0.4), (-17, 0.32), (4, 0.29), (25, 0.33), (46, 0.43), (66, 0.55))):
    a = math.radians(a_deg)
    f, l = math.cos(a), math.sin(a)
    p0, n0 = on_skin(f * 0.6, l * 0.6 + 0.25, 0.9)
    p1, n1 = on_skin(f, l + 0.05, 0.56)
    p2, n2 = on_skin(f, l - 0.2, 0.42 + 0.4 * (tip_u - 0.27))
    p3, n3 = on_skin(f, l - 0.36, tip_u)
    fringe.tube([p0 - n0 * 0.02, p1 + n1 * 0.014, p2 + n2 * 0.01, p3 + n3 * 0.004], [0.055, 0.042, 0.026, 0.008],
              density=0.25, flat=n1 * 0.45)
for s_ in (1, -1):                                                     # sideburns in front of the ears
    p0, n0 = on_skin(0.32, s_ * 0.95, 0.3)
    p1, n1 = on_skin(0.36, s_ * 0.93, 0.04)
    fringe.tube([p0 - n0 * 0.015, p1 + n1 * 0.006], [0.034, 0.012], density=0.25, flat=n1 * 0.45)
for i in range(7):                                                     # soft locks at the back, under the hat
    a = math.radians(125 + 110 * i / 6)
    f, l = math.cos(a), math.sin(a)
    p0, n0 = on_skin(f, l, 0.4)
    p1, n1 = on_skin(f, l, -0.12)
    hair.tube([p0 - n0 * 0.03, p1 + n1 * 0.02, p1 + n1 * 0.025 - U * 0.025], [0.07, 0.045, 0.02], density=0.25, flat=n1 * 0.45)
Hair = hair.mesh('hair', tris=1500)
Fringe = fringe.mesh('hair', tris=1000)

# ---------------------------------------------------------------- the jacket: a chubby puffer to mid-thigh
TW_C = TWIST_CHEST
BAFFLES = ((0.585, 0.205, 0.255, 0.072, TWIST_HIPS), (0.67, 0.218, 0.272, 0.072, 9), (0.755, 0.222, 0.278, 0.072, 12),
           (0.84, 0.216, 0.272, 0.07, 16), (0.925, 0.204, 0.258, 0.068, 20), (1.0, 0.18, 0.232, 0.064, TW_C))


def body_c(z, tw):
    return chest(-0.055 + (z - 0.64) * 0.14, 0, z, tw)


def jacket_blob(seams=()):
    jk = Blob('Jacket', res=0.0105)
    for z, rx, ry, rzz, tw in BAFFLES:
        jk.ell(body_c(z, tw), (rx, ry, rzz), frame_rot(rz((1, 0, 0), tw), rz((0, 1, 0), tw), U))
    for s, side in ((1, 'L'), (-1, 'R')):
        jk.ball(J['shoulder.' + side] + V((0, 0, -0.015)), 0.11)
        sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
        jk.tube([sh, (sh + el) / 2, el, (el + wr) / 2, wr], [0.078, 0.074, 0.07, 0.066, 0.064], density=0.3)
        for t in (0.3, 0.75):
            jk.ball(sh.lerp(el, t), 0.094)
        for t in (0.28, 0.7):
            jk.ball(el.lerp(wr, t), 0.085)
    for p in seams:
        jk.ball(p, 0.02, neg=True)
    return jk


def arm_dist(p):
    return min(seg_dist(p, J['shoulder.' + sd], J['wrist.' + sd])[0] for sd in ('L', 'R'))


probe = jacket_blob().mesh('jacket', tris=None, smooth=0)
seams = []
for k in range(len(BAFFLES) - 1):
    z = (BAFFLES[k][0] + BAFFLES[k + 1][0]) / 2
    tw = (BAFFLES[k][4] + BAFFLES[k + 1][4]) / 2
    c = body_c(z, tw)
    for i in range(32):
        a = 2 * math.pi * i / 32
        d = V((math.cos(a), math.sin(a), 0))
        ok, p, n, _ = probe.ray_cast(c + d * 1.0, -d)
        if ok and arm_dist(p) > 0.13:
            seams.append(p + n * 0.012)
Jacket = jacket_blob(seams).mesh('jacket', tris=3400)


def on_probe(o, d, out=0.002):
    ok, p, n, _ = probe.ray_cast(o + d * 1.0, -d)
    return p + n * out, n


def tw_at(z):
    return TWIST_HIPS + (TW_C - TWIST_HIPS) * max(0.0, min(1.0, (z - 0.6) / 0.42))


def front_at(z, y=0.0, out=0.002):
    """A point on the jacket's front at height z, y across it."""
    tw = tw_at(z)
    return on_probe(rz(V((-0.05 + (z - 0.64) * 0.14, y, z)), tw), rz(V((1, 0, 0)), tw), out)


# the hem: a soft band round the bottom
hem_c = rz(V((-0.06, 0, 0.535)), TWIST_HIPS)
hem = [on_probe(hem_c + U * 0.0, rz(V((math.cos(2 * math.pi * i / 26), math.sin(2 * math.pi * i / 26), 0.25)), TWIST_HIPS), -0.004)[0]
       for i in range(26)]
Hem = curve_tube('Hem', hem, 0.024, 'jacket', extrude=0.016, res=2, cyclic=True, resu=3, tris=500)

# the belt round the waist, a gold buckle at the front
bz = 0.722
belt_c = body_c(bz, tw_at(bz))
belt = [on_probe(belt_c, rz(V((math.cos(2 * math.pi * i / 32), math.sin(2 * math.pi * i / 32), 0)), tw_at(bz)), 0.004)[0]
        for i in range(32)]
Belt = curve_tube('Belt', belt, 0.011, 'dark', extrude=0.03, res=1, cyclic=True, resu=3, tris=600)
bp, bn = front_at(bz, 0.0, 0.012)
bside = U.cross(bn).normalized()
buckle = []
frame_pts = []                                       # (three points a side keep the corners square)
corners = [V((1, 1, 0)), V((-1, 1, 0)), V((-1, -1, 0)), V((1, -1, 0))]
for i in range(4):
    a, b = corners[i], corners[(i + 1) % 4]
    for t in (0.12, 0.5, 0.88):
        q = a.lerp(b, t)
        frame_pts.append(bp + bside * (0.042 * q.x) + U * (0.036 * q.y))
buckle.append(curve_tube('Buckle', frame_pts, 0.008, 'gold', res=2, cyclic=True, resu=2, tris=300))


def plate(name, surf, c, n, w, h, mat, off=0.004, thick=0.008):
    """A rounded rectangle w x h lying on surf at c (outward normal n), standing off it by off."""
    n = V(n).normalized()
    side = U.cross(n).normalized()
    up = n.cross(side).normalized()
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=7, y_segments=5, size=0.5)
    for v in bm.verts:
        x, y = v.co.x * 2, v.co.y * 2
        m = max(abs(x), abs(y))
        if m > 1e-6:
            k = m / (abs(x) ** 5 + abs(y) ** 5) ** (1 / 5)
            x, y = x * k, y * k
        p = c + side * (x * w / 2) + up * (y * h / 2)
        ok, q, qn, _ = surf.ray_cast(p + n * 0.2, -n)
        v.co = (q + qn * off) if ok else p
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    so = ob.modifiers.new('thick', 'SOLIDIFY')
    so.thickness = thick
    so.offset = 1
    return finish(ob, mat, smooth=0)


# the name badge on the chest: white, framed in the team colour
gp, gn = front_at(0.865, 0.1, 0.0)
badge = [plate('BadgeFrame', probe, gp, gn, 0.15, 0.085, 'team', off=0.003, thick=0.008),
         plate('Badge', probe, gp, gn, 0.125, 0.062, 'trim', off=0.0115, thick=0.003)]
# buttons down the front
buttons = [cap('Button', *front_at(z, 0.0, 0.0), 0.016, 0.016, 'dark', e=0.007, rn=0.02, tris=100) for z in (0.62, 0.8, 0.95)]

# the hood, down, lying across the shoulders and the upper back, with a thick rolled rim
hood = Blob('Hood', res=0.0095)
hb_c = chest(-0.2, 0.0, 1.0)
HROT = frame_rot(rz((1, 0, 0), TW_C), rz((0, 1, 0), TW_C), U)
hood.ell(hb_c, (0.09, 0.22, 0.14), HROT)
hood.ell(chest(-0.15, 0.0, 1.09), (0.11, 0.21, 0.08), HROT)
for i in range(22):
    a = math.pi * (0.04 + 0.92 * i / 21)
    hood.ball(chest(-0.035 - 0.18 * math.sin(a), 0.205 * math.cos(a), 1.12 + 0.03 * math.sin(a)), 0.048)
Hood = hood.mesh('jacket', tris=800)

# red cuffs at the wrists
cuffs = []
for side in ('L', 'R'):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d, a, b = axes(wr - el)
    c = wr - d * 0.02
    cuffs.append(curve_tube('Cuff' + side, ring_pts(c, a, b, 0.066, 0.066, 18), 0.022, 'accent', extrude=0.022, res=2,
                            cyclic=True, resu=2, tris=300))

# green mittens with a clear thumb
mitts = []
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    side_ax = d.cross(U).normalized()
    n = side_ax.cross(d).normalized()
    mb = Blob('Mitt' + side, res=0.0075)
    c = wr + d * 0.09
    mb.ell(c, (0.095, 0.078, 0.056), frame_rot(d, side_ax, n))
    mb.ell(c + d * 0.035 - n * 0.006, (0.068, 0.072, 0.05), frame_rot(d, side_ax, n))
    t0 = c - d * 0.03 + side_ax * (-s) * 0.052 - n * 0.01
    thumb_dir = (d * 0.55 + side_ax * (-s) * 0.65 + n * 0.25).normalized()
    mb.tube([t0, t0 + thumb_dir * 0.05, t0 + thumb_dir * 0.088 + d * 0.02], [0.032, 0.03, 0.024], density=0.3)
    mb.ell(wr + d * 0.02, (0.03, 0.058, 0.058), frame_rot(d, side_ax, n))
    mitts.append(mb.mesh('scarf', tris=650))

# ---------------------------------------------------------------- legs: green knee breeches, dark socks
tr = Blob('Trousers', res=0.0105)
tr.ell(rz((-0.08, 0, 0.59), TWIST_HIPS), (0.15, 0.185, 0.12), frame_rot(rz((1, 0, 0), TWIST_HIPS), rz((0, 1, 0), TWIST_HIPS), U))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    tr.tube([hip, hip.lerp(kn, 0.5), kn, kn.lerp(an, 0.2)], [0.1, 0.094, 0.088, 0.088], density=0.3)
    tr.ball(kn + V((0.035, 0, 0.015)), 0.068)
    tr.ball(rz((-0.13, s * 0.085, 0.58), TWIST_HIPS), 0.08)
Trousers = tr.mesh('trousers', tris=2100)
sk = Blob('Socks', res=0.009)
for side in ('L', 'R'):
    kn, an = J['knee.' + side], J['ankle.' + side]
    sk.tube([kn.lerp(an, 0.1), kn.lerp(an, 0.6)], [0.064, 0.062], density=0.3)
Socks = sk.mesh('dark', tris=480)

# ---------------------------------------------------------------- boots: brown leather, round black toe caps, green cuffs
boots, caps_, soles, bcuffs, laces = [], [], [], [], []
for s, side in ((1, 'L'), (-1, 'R')):
    an, kn = J['ankle.' + side], J['knee.' + side]
    y = an.y
    sd = (kn - an).normalized()                       # up the shin
    bb = Blob('Boot' + side, res=0.008)
    bb.ell(V((0.03, y, 0.105)), (0.15, 0.09, 0.062))     # the foot
    bb.tube([an + V((-0.01, 0, -0.03)), an + sd * 0.1], [0.09, 0.086], density=0.3)   # the shaft, along the shin
    bb.ell(V((0.04, y, -0.0)), (0.3, 0.2, 0.07), neg=True)
    boots.append(bb.mesh('leather', tris=650))
    tc = Blob('Toe' + side, res=0.007)
    tc.ell(V((0.13, y, 0.103)), (0.088, 0.094, 0.068))   # a big round toe cap
    tc.ell(V((0.04, y, -0.0)), (0.3, 0.2, 0.07), neg=True)
    caps_.append(tc.mesh('dark', tris=360))
    d_, a_, b_ = axes(sd)
    bcuffs.append(curve_tube('BootCuff' + side, ring_pts(an + sd * 0.1, a_, b_, 0.088, 0.088, 16), 0.024, 'trousers',
                             extrude=0.022, res=2, cyclic=True, resu=2, tris=280))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(0.37, 0.19, 0.028), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0.04, y, 0.062), verts=bm.verts)
    me = bpy.data.meshes.new('Sole' + side)
    bm.to_mesh(me)
    bm.free()
    so_ = link(bpy.data.objects.new('Sole' + side, me))
    bv = so_.modifiers.new('bev', 'BEVEL')
    bv.width = 0.012
    bv.segments = 3
    soles.append(finish(so_, 'dark', smooth=0, sharp=40))
    lp = []
    for k in range(4):
        x = 0.065 - 0.022 * k
        z = 0.15 + 0.02 * k
        lp += [V((x, y + 0.04, z)), V((x + 0.006, y - 0.04, z + 0.01))]
    laces.append(curve_tube('Laces' + side, lp, 0.006, 'dark', res=1, resu=2, tris=200))

# ---------------------------------------------------------------- the race bib on the back
bib = make_bib(Jacket, rz((-0.24, 0.0, 0.865), 16), BIB_BACK, h=0.24)
bpy.data.objects.remove(probe)

# ---------------------------------------------------------------- rig and weights
HAT_CHAIN, SCARF_CHAIN = ([V(p) for p in c] for c in W.chains('elf'))   # (the bones the wardrobe bends on: v2/wardrobe_fit.py)
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)

for o in (Skin, *face, Hair, Fringe):
    rigid(o, 'head')
soft(Jacket, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.6, 'spine': 1.6, 'chest': 1.6, 'neck': 1.0})
for side, o in zip(('L', 'R'), cuffs):
    rigid(o, 'forearm.' + side)
rigid(Hood, 'chest')
for o in (Hem, Belt, *buckle, *badge, *buttons, *bib):
    copy_from(o, Jacket)
for side, o in zip(('L', 'R'), mitts):
    rigid(o, 'hand.' + side)
soft(Trousers, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.5})
copy_from(Socks, Trousers)


def boot_weights(ob, side):
    """The foot below the ankle, the shin up the shaft, blended over the ankle."""
    an = J['ankle.' + side]
    sd = (J['knee.' + side] - an).normalized()
    ws = []
    for v in ob.data.vertices:
        t = (v.co - an).dot(sd)
        k = max(0.0, min(1.0, (t - 0.02) / 0.06))
        ws.append({'foot.' + side: 1 - k, 'shin.' + side: k} if k > 0 else {'foot.' + side: 1.0})
    set_weights(ob, ws)


for side, o in zip(('L', 'R'), boots):
    boot_weights(o, side)
for side, o in zip(('L', 'R'), bcuffs):
    rigid(o, 'shin.' + side)
for side, objs in zip(('L', 'R'), zip(caps_, soles, laces)):
    for o in objs:
        rigid(o, 'foot.' + side)

parts = [Skin, *face, Hair, Fringe, Hem, Belt, *buckle, *badge, *buttons, Hood, *cuffs, Jacket, *mitts, Trousers, Socks,
         *boots, *caps_, *bcuffs, *soles, *laces, *bib]
Elf = join_parts(parts, Jacket, 'Elf', Rig)
make_actions(Rig)
export(Elf, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
