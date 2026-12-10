"""North Pole Snowboard Cross: the elf rider, modelled by Blender on the shared rig (rider_common.py).

  blender --background --python tools/art/snowcross/rider_elf.py -- [--out web/public/art/snowcross/elf.glb] [--shots DIR]

Soft forms from metaballs (meshed, decimated, smooth-shaded), hard parts from curves and meshes with bevels.

Materials: team (board top, hat, goggle frame, bib number), jacket (jacket, hood, hem), trousers, skin, trim (fur
brim, cuffs, pom, bib, scarf stripes, boot soles, board sidewall and bands, glints), dark (eyes, brows, mouth, zip,
pockets, goggle lens and strap, boots, bindings, board base), scarf (scarf and mittens), hair, accent (arm stripes,
zip pull, laces, binding buckles, a line on the board).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403
import rider_common as C  # noqa: E402

OUT = out_path('elf')
begin()


# ---------------------------------------------------------------- skin: a round, soft head (full cheeks, a little chin), ears
skin = Blob('Skin', res=0.0065)
skin.ell(HC, (HEAD_R[0], HEAD_R[1], HEAD_R[2]), frame_rot(F, L, U))
skin.ell(hp(0.07, 0, -0.10), (0.17, 0.21, 0.15), frame_rot(F, L, U))          # jowls: a round lower face
for s in (1, -1):
    skin.ball(hp(0.13, s * 0.13, -0.1), 0.088)                                  # full, soft cheeks
skin.ell(hp(0.15, 0, -0.19), (0.06, 0.07, 0.05), frame_rot(F, L, U))           # a little chin
skin.ball(V((0.02, 0.0, 1.15)), 0.075)                                          # neck
for s in (1, -1):
    # elf ears: flat leaves out of the sides, pointing out, up and back
    root = hp(-0.01, s * 0.225, 0.0)
    pts = [root, hp(-0.04, s * 0.32, 0.06), hp(-0.08, s * 0.41, 0.13), hp(-0.12, s * 0.48, 0.19)]
    skin.tube(pts, [0.075, 0.058, 0.034, 0.012], density=0.25, flat=F * 0.42)
    skin.tube(pts[:3], [0.045, 0.03, 0.015], density=0.3, flat=F * 0.4)          # (the inner fold, adds a rim)
Skin = skin.mesh('skin', tris=2600)


def on_skin(f, l, u, out=0.0):
    """Where a ray from outside toward the head's centre meets the skin, and the surface normal there."""
    d = (F * f + L * l + U * u).normalized()
    ok, p, n, _ = Skin.ray_cast(HC + d * 1.0, -d)
    return p + n * out, n


# a friendly face: a round button nose standing off the face (its own warmer tone), big round dark eyes set low and
# wide with a large shine and a soft lid line, short soft brows well above them, a closed smile, small pale cheeks
face = []
np_, nn = cast(Skin, hp(0, 0, -0.075), F)
nb = Blob('Nose', res=0.004)
nb.ell(np_ + nn * 0.012, (0.04, 0.046, 0.038), frame_rot(nn, L, U))
face.append(nb.mesh('nose', tris=500))
for s in (1, -1):
    face += face_eye(Skin, hp(0.0, s * 0.1, -0.02), F * 0.95 + L * s * 0.31, w=0.072, h=0.086, white=False, iris=1.0,
                     look=(0, 0), shine=(0.021, 0.024), shine2=0.01, lash_r=0.0075, lash_lift=0.01,
                     tag='L' if s > 0 else 'R')
    face.append(face_brow(Skin, [(hp(0, s * l, u), F * 0.9 + L * s * l * 1.5) for l, u in ((0.06, 0.07), (0.1, 0.078), (0.14, 0.064))],
                          r=0.011, mat='dark'))
    face.append(cap('Cheek', *on_skin(0.8, s * 0.62, -0.42), 0.026, 0.018, 'blush', e=0.002, rn=0.015))
face += face_mouth(Skin, hp(0, 0.012, -0.152), F, width=0.1, smile=3.4, open_h=0.006, teeth=False, tongue=False)
# the insides of the ears (a flat leaf sunk into the front of each ear)
inner = Blob('EarIn', res=0.005)
for s in (1, -1):
    pts = [hp(0.0, s * 0.27, 0.02), hp(-0.035, s * 0.33, 0.065), hp(-0.07, s * 0.4, 0.12)]
    inner.tube([p_ + F * 0.012 for p_ in pts], [0.04, 0.03, 0.012], density=0.3, flat=F * 0.32)
face.append(inner.mesh('blush', tris=300))

# ---------------------------------------------------------------- hair: a smooth cap under the hat, broad flat locks with soft tips
hair = Blob('Hair', res=0.0065)
for i in range(9):
    a = math.radians(112 + 136 * i / 8)           # round the back of the head, behind the ears
    f, l = math.cos(a), math.sin(a)
    length = 1.0 - 0.25 * abs(i - 4) / 4
    p0, n0 = on_skin(f, l, 0.6)
    p1, n1 = on_skin(f, l, 0.15)
    p2, n2 = on_skin(f, l, -0.2 * length)
    tip = p2 + n2 * 0.03 - U * 0.025 * length
    hair.tube([p0 - n0 * 0.035, p1 + n1 * 0.01, p2 + n2 * 0.018, tip], [0.075, 0.068, 0.045, 0.02], density=0.25,
              flat=n1 * 0.45)
# from the front: a fringe peeking out under the brim, and sideburns in front of the ears
for a_deg, ln in ((-62, 0.8), (-38, 1.0), (-14, 0.7), (16, 0.75), (40, 1.0), (64, 0.8)):
    a = math.radians(a_deg)
    f, l = math.cos(a), math.sin(a)
    p0, n0 = on_skin(f, l, 0.62)
    p1, n1 = on_skin(f, l + 0.1 * (1 if a_deg > 0 else -1), 0.47 - 0.07 * ln)
    hair.tube([p0 - n0 * 0.02, p1 + n1 * 0.012], [0.05, 0.016], density=0.25, flat=n1 * 0.45)
for s_ in (1, -1):
    p0, n0 = on_skin(0.28, s_ * 0.96, 0.32)
    p1, n1 = on_skin(0.34, s_ * 0.94, 0.02)
    hair.tube([p0 - n0 * 0.015, p1 + n1 * 0.006], [0.036, 0.014], density=0.25, flat=n1 * 0.45)
# the crown: a cap of hair over the top and back, the face left clear, and a tuft standing up on top
hair.ell(HC + U * 0.012 - F * 0.012, (HEAD_R[0] + 0.012, HEAD_R[1] + 0.012, HEAD_R[2] + 0.014), frame_rot(F, L, U))
hair.ell(hp(0.24, 0, -0.1), (0.2, 0.25, 0.2), frame_rot(F, L, U), neg=True)        # (the face)
hair.ell(hp(0.0, 0, -0.33), (0.3, 0.3, 0.2), frame_rot(F, L, U), neg=True)         # (under the ears and the nape)
for s_ in (1, -1):
    hair.ell(hp(0.02, s_ * 0.27, -0.06), (0.09, 0.08, 0.12), frame_rot(F, L, U), neg=True)   # (round the ears)
for k, (a_deg, lean) in enumerate(((-20, 0.08), (15, 0.1), (60, 0.07))):
    a = math.radians(a_deg)
    p0, n0 = on_skin(math.cos(a) * 0.3 - 0.1, math.sin(a) * 0.3, 1.0)
    tip = p0 + U * 0.09 - F * lean + L * (0.03 * (k - 1))
    hair.tube([p0 - n0 * 0.02, p0 + n0 * 0.03 - F * lean * 0.3, tip], [0.045, 0.03, 0.01], density=0.25, flat=F * 0.45)
Hair = hair.mesh('hair', tris=2400)

# ---------------------------------------------------------------- jacket: a puffer with a hood, a hem, stripes and a zip
TW_C = TWIST_CHEST


def chest(x, y, z, tw=TW_C):
    return rz((x, y, z), tw)


BAFFLES = ((0.655, 0.195, 0.225, 0.07, TWIST_HIPS), (0.745, 0.20, 0.235, 0.068, 11), (0.835, 0.205, 0.243, 0.068, 15),
           (0.925, 0.205, 0.247, 0.068, 20), (1.005, 0.19, 0.24, 0.065, TW_C))


def jacket_blob(seams=()):
    jk = Blob('Jacket', res=0.0105)
    # the body: stacked puffs, the quilting pressed in between them
    for z, rx, ry, rzz, tw in BAFFLES:
        jk.ell(chest(-0.055 + (z - 0.64) * 0.14, 0, z, tw), (rx, ry, rzz), frame_rot(rz((1, 0, 0), tw), rz((0, 1, 0), tw), U))
    for s, side in ((1, 'L'), (-1, 'R')):
        jk.ball(J['shoulder.' + side] + V((0, 0, -0.01)), 0.105)
        sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
        # puffy sleeve: a tube with quilted swells
        jk.tube([sh, (sh + el) / 2, el, (el + wr) / 2, wr], [0.075, 0.07, 0.066, 0.063, 0.06], density=0.3)
        for t in (0.3, 0.75):
            jk.ball(sh.lerp(el, t), 0.09)
        for t in (0.25, 0.68):
            jk.ball(el.lerp(wr, t), 0.081)
    for p in seams:
        jk.ball(p, 0.022, neg=True)
    return jk


def arm_dist(p):
    return min(seg_dist(p, J['shoulder.' + sd], J['wrist.' + sd])[0] for sd in ('L', 'R'))


probe = jacket_blob().mesh('jacket', tris=None, smooth=0)
seams = []
for k in range(len(BAFFLES) - 1):
    z = (BAFFLES[k][0] + BAFFLES[k + 1][0]) / 2
    tw = (BAFFLES[k][4] + BAFFLES[k + 1][4]) / 2
    c = chest(-0.055 + (z - 0.64) * 0.14, 0, z, tw)
    for i in range(32):
        a = 2 * math.pi * i / 32
        d = V((math.cos(a), math.sin(a), 0))
        ok, p, n, _ = probe.ray_cast(c + d * 1.0, -d)
        if ok and arm_dist(p) > 0.13:
            seams.append(p + n * 0.012)
Jacket = jacket_blob(seams).mesh('jacket', tris=4000)


def on_probe(o, d, out=0.002):
    ok, p, n, _ = probe.ray_cast(o + d * 1.0, -d)
    return p + n * out, n


# the hem: a ribbed band round the bottom, standing proud of the puffs
hem_c = rz(V((-0.055, 0, 0.615)), TWIST_HIPS)
hem = [on_probe(hem_c, rz(V((math.cos(2 * math.pi * i / 24), math.sin(2 * math.pi * i / 24), 0)), TWIST_HIPS), 0.0)[0]
       for i in range(24)]
Hem = curve_tube('Hem', hem, 0.022, 'jacket', extrude=0.022, res=2, cyclic=True, resu=3, tris=500)

# the hood, down, lying on the upper back with a thick rim round its opening
hood = Blob('Hood', res=0.01)
hb_c = chest(-0.17, 0.0, 1.05)
hood.ell(hb_c, (0.07, 0.17, 0.1), frame_rot(rz((1, 0, 0), TW_C), rz((0, 1, 0), TW_C), U))
hood.ell(chest(-0.13, 0.0, 1.10), (0.09, 0.16, 0.06), frame_rot(rz((1, 0, 0), TW_C), rz((0, 1, 0), TW_C), U))
for i in range(18):
    a = math.pi * (0.1 + 0.8 * i / 17)
    hood.ball(chest(-0.05 - 0.14 * math.sin(a), 0.165 * math.cos(a), 1.13 + 0.02 * math.sin(a)), 0.035)
Hood = hood.mesh('jacket', tris=900)

# a stripe round each upper arm, in the accent colour
stripes_arm = []
for side in ('L', 'R'):
    sh, el = J['shoulder.' + side], J['elbow.' + side]
    d, a, b = axes(el - sh)
    c = sh.lerp(el, 0.53)
    stripes_arm.append(curve_tube('ArmStripe' + side, ring_pts(c, a, b, 0.081, 0.081, 16), 0.013, 'accent', extrude=0.014,
                                  res=1, cyclic=True, resu=2, tris=200))

# the zip down the front, its pull, and a pocket each side
zip_pts = []
for z in (0.63, 0.72, 0.82, 0.92, 1.0, 1.06):
    tw = TWIST_HIPS + (TW_C - TWIST_HIPS) * (z - 0.62) / 0.47
    o = rz(V((-0.04 + (z - 0.64) * 0.14, 0, z)), tw)
    zip_pts.append(on_probe(o, rz(V((1, 0, 0)), tw), 0.001)[0])
Zip = curve_tube('Zip', zip_pts, 0.009, 'dark', res=1, resu=5, tris=120)
zp, zn = on_probe(rz(V((0.0, 0, 0.97)), 22), rz(V((1, 0, 0)), 22), 0.012)
pull = Blob('ZipPull', res=0.005)
pull.ell(zp - U * 0.02, (0.012, 0.018, 0.03), frame_rot(zn, U.cross(zn), U))
ZipPull = pull.mesh('accent', tris=80, smooth=0)
pockets = []
for s in (1, -1):
    pts = []
    for k in range(4):
        z = 0.67 + 0.025 * k
        y = s * (0.09 + 0.03 * k)
        tw = 12
        pts.append(on_probe(rz(V((-0.04, y, z)), tw), rz(V((1, 0, 0)), tw), 0.001)[0])
    pockets.append(curve_tube('Pocket', pts, 0.007, 'dark', res=1, resu=4, tris=60))

# wrist cuffs of fur
cuffs = []
for side in ('L', 'R'):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d, a, b = axes(wr - el)
    cb = Blob('Cuff' + side, res=0.008)
    for i in range(16):
        t = 2 * math.pi * i / 16
        cb.ball(wr - d * 0.01 + (a * math.cos(t) + b * math.sin(t)) * (0.066 + 0.004 * math.sin(i * 2.1)), 0.036)
    cuffs.append(cb.mesh('trim', tris=420))

# mittens, knitted to match the scarf, with a clear thumb
mitts = []
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    side_ax = d.cross(U).normalized()          # across the palm
    n = side_ax.cross(d).normalized()          # the back of the hand faces up
    mb = Blob('Mitt' + side, res=0.0075)
    c = wr + d * 0.085
    mb.ell(c, (0.092, 0.074, 0.054), frame_rot(d, side_ax, n))
    mb.ell(c + d * 0.035 - n * 0.006, (0.065, 0.068, 0.048), frame_rot(d, side_ax, n))
    t0 = c - d * 0.03 + side_ax * (-s) * 0.05 - n * 0.01
    thumb_dir = (d * 0.55 + side_ax * (-s) * 0.65 + n * 0.25).normalized()
    mb.tube([t0, t0 + thumb_dir * 0.05, t0 + thumb_dir * 0.085 + d * 0.02], [0.03, 0.028, 0.022], density=0.3)
    mb.ell(wr + d * 0.012, (0.032, 0.058, 0.058), frame_rot(d, side_ax, n))        # the knit cuff
    mitts.append(mb.mesh('scarf', tris=800))

# ---------------------------------------------------------------- trousers: baggy, a seat, knees, cuffs over the boots
tr = Blob('Trousers', res=0.0105)
tr.ell(rz((-0.08, 0, 0.59), TWIST_HIPS), (0.155, 0.19, 0.12), frame_rot(rz((1, 0, 0), TWIST_HIPS), rz((0, 1, 0), TWIST_HIPS), U))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    tr.tube([hip, hip.lerp(kn, 0.5), kn], [0.112, 0.106, 0.096], density=0.3)              # the thigh
    tr.tube([kn, kn.lerp(an, 0.55), an + V((0, 0, 0.05))], [0.094, 0.094, 0.104], density=0.3)  # the shin
    tr.ball(kn + (kn - hip).normalized().cross(V((0, 1, 0))).normalized() * 0 + V((0.045, 0, 0.02)), 0.07)   # the kneecap
    tr.ball(kn.lerp(an, 0.68), 0.104)                          # the bag above the cuff
    tr.ball(rz((-0.13, s * 0.085, 0.58), TWIST_HIPS), 0.082)  # a slim seat
Trousers = tr.mesh('trousers', tris=2800)
tcuffs = []
for side in ('L', 'R'):
    kn, an = J['knee.' + side], J['ankle.' + side]
    d, a, b = axes(kn - an)
    c = an + d * 0.035
    tcuffs.append(curve_tube('TrouserCuff' + side, ring_pts(c, a, b, 0.108, 0.108, 16), 0.022, 'trousers', extrude=0.014,
                             res=2, cyclic=True, resu=2, tris=360))

# ---------------------------------------------------------------- snowboard boots: a sole, a padded cuff, laces
boots, soles, bcuffs, laces = [], [], [], []
for s, side in ((1, 'L'), (-1, 'R')):
    an = J['ankle.' + side]
    y = an.y
    bb = Blob('Boot' + side, res=0.008)
    bb.ell(V((0.04, y, 0.10)), (0.168, 0.086, 0.06))       # the foot, toes to +X
    bb.ell(V((0.135, y, 0.098)), (0.075, 0.082, 0.058))    # a round toe
    bb.ell(V((-0.025, y, 0.17)), (0.098, 0.09, 0.11))      # the shaft
    bb.ell(V((0.05, y, 0.17)), (0.06, 0.07, 0.07))         # the tongue
    bb.ell(V((0.04, y, -0.0)), (0.3, 0.2, 0.07), neg=True)  # flat underside, onto the sole
    boots.append(bb.mesh('dark', tris=900))
    # the sole: a rounded slab, a shade lighter than the boot
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(0.37, 0.18, 0.03), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0.035, y, 0.067), verts=bm.verts)
    me = bpy.data.meshes.new('Sole' + side)
    bm.to_mesh(me)
    bm.free()
    so_ = link(bpy.data.objects.new('Sole' + side, me))
    bv = so_.modifiers.new('bev', 'BEVEL')
    bv.width = 0.014
    bv.segments = 3
    soles.append(finish(so_, 'trim', smooth=0, sharp=40))
    # laces up the tongue
    lp = []
    for k in range(5):
        z = 0.135 + 0.025 * k
        x = 0.105 - 0.018 * k
        lp += [V((x, y + 0.035, z)), V((x + 0.006, y - 0.035, z + 0.012))]
    laces.append(curve_tube('Laces' + side, lp, 0.006, 'accent', res=1, resu=2, tris=200))

# ---------------------------------------------------------------- race bib on the back
bib = make_bib(Jacket, rz((-0.21, 0.0, 0.85), 16), BIB_BACK)
bpy.data.objects.remove(probe)

# ---------------------------------------------------------------- the rig (its hat and scarf bones fitted for the wardrobe)
HAT_CHAIN, SCARF_CHAIN = fitted_chains('elf')
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)

# ---------------------------------------------------------------- skin weights
rigid(Skin, 'head')
for o in (*face, Hair):
    rigid(o, 'head')
soft(Jacket, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.6, 'spine': 1.6, 'chest': 1.6, 'neck': 1.0})
for side, o in zip(('L', 'R'), cuffs):
    rigid(o, 'forearm.' + side)
for side, o in zip(('L', 'R'), stripes_arm):
    rigid(o, 'upperarm.' + side)
rigid(Hood, 'chest')
for o in (Hem, ZipPull, *pockets):
    copy_from(o, Jacket)
for side, o in zip(('L', 'R'), mitts):
    rigid(o, 'hand.' + side)
soft(Trousers, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.5})
for side, o in zip(('L', 'R'), boots):
    rigid(o, 'foot.' + side)
for side, o in zip(('L', 'R'), soles):
    rigid(o, 'foot.' + side)
for side, o in zip(('L', 'R'), laces):
    rigid(o, 'foot.' + side)
for o in tcuffs:
    copy_from(o, Trousers)
copy_from(Zip, Jacket)
for o in bib:
    copy_from(o, Jacket)

parts = [Skin, *face, Hair, Zip, ZipPull, *pockets, Hem, Hood, *stripes_arm, Jacket, *cuffs, *mitts, Trousers, *tcuffs,
         *boots, *soles, *laces, *bib]
Elf = join_parts(parts, Jacket, 'Elf', Rig)
make_actions(Rig)
export(Elf, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
