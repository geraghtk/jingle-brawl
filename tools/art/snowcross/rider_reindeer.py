"""North Pole Snowboard Cross: the reindeer rider, on the shared rig (rider_common.py).

  blender --background --python tools/art/snowcross/rider_reindeer.py -- [--out ...reindeer.glb] [--shots DIR]

Upright like the others: brown fur, a cream muzzle, belly and tail, a red nose, leafy ears, antlers with two tines
each, a small bobble beanie between them with goggles on its cuff, a Christmas jumper, a striped scarf, hooves for
mitts and boots. Materials: team (board top, beanie, goggle frame, bib number), jacket (the jumper), fur and antler
(added), skin (cream: muzzle, inner ears, belly, tail), scarf (red), nose (the red nose), blush, trim, dark (eyes, hooves),
accent.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403

OUT = out_path('reindeer')
begin({'fur': '#8c5a3a', 'antler': '#ead6ac', 'skin': '#f3e2c3', 'scarf': '#e5352f', 'nose': '#e8322e'})

HEAD = (0.22, 0.235, 0.235)
TW = TWIST_CHEST


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


# ---------------------------------------------------------------- head: a snout, a cream muzzle, a red nose, ears, antlers
hd = Blob('Head', res=0.008)
hd.ell(HC, HEAD, frame_rot(F, L, U))
hd.ell(hp(0.13, 0, -0.1), (0.17, 0.15, 0.115), frame_rot(F, L, U))     # the snout
hd.ball(V((0.02, 0.0, 1.15)), 0.085)
for s in (1, -1):
    hd.tube([hp(-0.02, s * 0.19, 0.1), hp(-0.05, s * 0.3, 0.12), hp(-0.07, s * 0.39, 0.1)], [0.05, 0.045, 0.012], density=0.25,
            flat=F * 0.4)                                               # leafy ears, out to the sides
Head = hd.mesh('fur', tris=1900)
mz = Blob('Muzzle', res=0.007)
mz.ell(hp(0.21, 0, -0.12), (0.11, 0.12, 0.085), frame_rot(F, L, U))
for s in (1, -1):
    mz.tube([hp(-0.005, s * 0.22, 0.105), hp(-0.035, s * 0.3, 0.125), hp(-0.055, s * 0.36, 0.11)], [0.03, 0.026, 0.008],
            density=0.3, flat=F * 0.4)                                  # inside the ears
Muzzle = mz.mesh('skin', tris=700)
# a big shiny red nose, an open grin on the muzzle, eyes with whites and lashes, brows, rosy cheeks
nose = Blob('Nose', res=0.005)
np_, nn = cast(Muzzle, hp(0.25, 0, -0.08), F + U * 0.4)
nose.ball(np_ + nn * 0.02, 0.062)
Nose = nose.mesh('nose', tris=400)
sp, sn = cast(Nose, np_ + nn * 0.02 + U * 0.025 - L * 0.02 - nn * 0.1, nn + U * 0.6)
eyes = [cap('NoseShine', sp, sn, 0.016, 0.013, 'trim', e=0.003, rn=0.012, tris=100)]
eyes += face_mouth(Muzzle, hp(0.15, 0.01, -0.165), F, width=0.1, smile=3.4, open_h=0.006, teeth=False, tongue=False)
for s in (1, -1):
    eyes += face_eye(Head, hp(0.0, s * 0.088, 0.03), F * 0.95 + L * s * 0.34 + U * 0.08, w=0.075, h=0.088,
                     look=(s * -0.04, -0.06), iris=0.8, tag='L' if s > 0 else 'R')
    eyes.append(face_brow(Head, [(hp(0, s * l, u), F * 0.9 + L * s * l * 1.6 + U * 0.2) for l, u in ((0.05, 0.135), (0.11, 0.142),
                                                                                                    (0.17, 0.115))],
                          r=0.014, mat='dark'))
    eyes.append(cap('Cheek', *cast(Head, hp(0, s * 0.15, -0.07), F * 0.8 + L * s * 0.6), 0.026, 0.018, 'blush', e=0.002,
                    rn=0.02))
antlers = []
for s in (1, -1):
    b0 = hp(-0.04, s * 0.14, 0.18)
    beam = [b0, b0 + U * 0.12 + L * s * 0.05, b0 + U * 0.23 + L * s * 0.13 - F * 0.05, b0 + U * 0.31 + L * s * 0.19 - F * 0.13,
            b0 + U * 0.36 + L * s * 0.21 - F * 0.23]
    antlers.append(curve_tube('Antler', beam, 0.026, 'antler', res=2, taper=[1.1, 1.0, 0.85, 0.7, 0.45], resu=4, tris=340))
    for k, (dv, ln) in enumerate(((U * 0.9 + F * 0.6 + L * s * 0.1, 0.13), (U * 1.0 + F * 0.35 + L * s * 0.25, 0.11))):
        t0 = beam[k + 1]
        tip = t0 + dv.normalized() * ln
        antlers.append(curve_tube('Tine', [t0, t0.lerp(tip, 0.55) + F * 0.01, tip], 0.02, 'antler', res=2, taper=[1, 0.8, 0.45],
                                  resu=3, tris=120))

# ---------------------------------------------------------------- body: a Christmas jumper over fur, cream belly and tail
def jumper_blob():
    jp = Blob('Jumper', res=0.0105)
    jp.ell(chest(-0.05, 0, 0.78, 12), (0.21, 0.24, 0.16), tw_rot(12))
    jp.ell(chest(-0.02, 0, 0.95), (0.2, 0.25, 0.13), tw_rot(TW))
    for s, side in ((1, 'L'), (-1, 'R')):
        sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
        jp.ball(sh, 0.1)
        jp.tube([sh, el, wr], [0.085, 0.078, 0.07], density=0.3)
    return jp


Jumper = jumper_blob().mesh('jacket', tris=2600)


def out_cast(ob, c, d, out=0.002):
    """From inside outward: the first surface the ray meets, and its normal."""
    d = V(d).normalized()
    ok, p, n, _ = ob.ray_cast(c, d)
    return ((p + n * out) if ok else (c + d * 0.2)), (n if ok else d)


hem_c = rz(V((-0.05, 0, 0.655)), 12)
hem = [out_cast(Jumper, hem_c, rz(V((math.cos(2 * math.pi * i / 24), math.sin(2 * math.pi * i / 24), 0)), 12))[0] for i in range(24)]
Hem = curve_tube('Hem', hem, 0.02, 'jacket', extrude=0.02, res=2, cyclic=True, resu=3, tris=500)
band = []
for i in range(48):
    a = 2 * math.pi * i / 48
    d = rz(V((math.cos(a), math.sin(a), 0)), 20)
    p, n = out_cast(Jumper, chest(-0.03, 0, 0.88 + (0.025 if i % 2 else -0.025), 20), d, 0.003)
    if abs(math.sin(a)) < 0.93:
        band.append(p)
    else:
        band.append(None)
segs, cur = [], []
for p in band + [None]:
    if p is None:
        if len(cur) > 2:
            segs.append(cur)
        cur = []
    else:
        cur.append(p)
Zig = [curve_tube('Zigzag', sg, 0.012, 'trim', res=1, resu=1, tris=300) for sg in segs]
cuffs = []
for side in ('L', 'R'):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d, a, b = axes(wr - el)
    cuffs.append(curve_tube('Cuff' + side, ring_pts(wr - d * 0.01, a, b, 0.072, 0.072, 16), 0.02, 'jacket', extrude=0.015,
                            res=2, cyclic=True, resu=2, tris=300))
legs = Blob('Legs', res=0.011)
legs.ell(rz((-0.08, 0, 0.6), 8), (0.18, 0.22, 0.14), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    legs.tube([hip, kn, an + V((0, 0, 0.03))], [0.125, 0.105, 0.085], density=0.3)
    legs.ball(rz((-0.13, s * 0.085, 0.57), 8), 0.085)
    legs.ball(kn + V((0.04, 0, 0.015)), 0.07)                      # the kneecap
Legs = legs.mesh('fur', tris=1900)
bl = Blob('Belly', res=0.008)
bl.ell(rz((0.06, 0, 0.61), 8), (0.19, 0.2, 0.12), tw_rot(8))          # a cream belly that shows in profile
for k in range(3):
    bl.ball(rz((-0.26 - 0.03 * k, (k - 1) * 0.035, 0.66 + 0.04 * k), 8), 0.07 - 0.008 * k)   # a big pale tail, a tuft
Belly = bl.mesh('skin', tris=700)

# hooves: cloven, dark, with a fur fetlock
hooves = []
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    sa = d.cross(U).normalized()
    n = sa.cross(d).normalized()
    fk = Blob('Wrist' + side, res=0.007)
    fk.ball(wr + d * 0.02, 0.066)
    hooves.append(fk.mesh('fur', tris=300))
    hv = Blob('Hoof' + side, res=0.006)
    for k in (-1, 1):
        hv.ell(wr + d * 0.1 + sa * k * 0.04, (0.075, 0.045, 0.07), frame_rot(d, sa, n))       # big cloven hooves
    hooves.append(hv.mesh('dark', tris=350))
feet = []
for side in ('L', 'R'):
    y = J['ankle.' + side].y
    fb = Blob('Fetlock' + side, res=0.008)
    fb.ell(V((-0.01, y, 0.2)), (0.09, 0.085, 0.07))
    feet.append(fb.mesh('fur', tris=400))
    hv = Blob('Foot' + side, res=0.008)
    for k in (-1, 1):
        hv.ell(V((0.055, y + k * 0.052, 0.11)), (0.17, 0.06, 0.08))
    hv.ell(V((-0.01, y, 0.14)), (0.09, 0.09, 0.08))
    hv.ell(V((0.04, y, -0.0)), (0.3, 0.2, 0.06), neg=True)
    feet.append(hv.mesh('dark', tris=600))

# ---------------------------------------------------------------- scarf and bib
bib = make_bib(Jumper, rz((-0.23, 0.0, 0.86), 16), BIB_BACK, w=0.26, h=0.25)

# ---------------------------------------------------------------- board, rig, weights
HAT_CHAIN, SCARF_CHAIN = fitted_chains('reindeer')
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, Muzzle, Nose, *eyes, *antlers):
    rigid(o, 'head')
soft(Jumper, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.6, 'spine': 1.6, 'chest': 1.6, 'neck': 1.0})
for o in (Hem, *Zig):
    copy_from(o, Jumper)
soft(Legs, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.5})
copy_from(Belly, Legs)
for k, side in enumerate(('L', 'R')):
    rigid(cuffs[k], 'forearm.' + side)
    rigid(hooves[2 * k], 'hand.' + side)
    rigid(hooves[2 * k + 1], 'hand.' + side)
    rigid(feet[2 * k], 'foot.' + side)
    rigid(feet[2 * k + 1], 'foot.' + side)
for o in bib:
    copy_from(o, Jumper)

parts = [Head, Muzzle, Nose, *eyes, *antlers, Jumper, Hem, *Zig, *cuffs, Legs, Belly, *hooves, *feet, *bib]
Deer = join_parts(parts, Jumper, 'Reindeer', Rig)
make_actions(Rig)
export(Deer, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
