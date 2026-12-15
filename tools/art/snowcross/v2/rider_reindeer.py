"""North Pole Snowboard Cross: the reindeer rider, v2, built against the reference sheet
(C:/Users/Kevin/Art/yd-3d-review/refs/reindeer.png), on the shared rig (../rider_common.py).

  blender --background --python tools/art/snowcross/v2/rider_reindeer.py -- --out <reindeer.glb> [--shots DIR]

As on the sheet: a big round head with a lighter tan muzzle, a big shiny red nose, big eyes with whites and brows, a
small smile, pink cheeks; big leaf ears out to the sides; gold-banded antlers rising from the upper sides of the head
(clear of the beanie's crown, which sits between them); a slim brown body with a pale belly, a little tail, black
gloves, tan boots with dark toes under brown fur cuffs; the race bib on the back. Hat, goggles, scarf and board come
from the wardrobe (the fit is v2/wardrobe_fit.py's). Materials: fur, muzzle, antler, nose, skin (the pale belly),
boot, cuff, dark, trim, blush, team (the bib), pine, honey.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from rider_common import *  # noqa: E402,F401,F403

import review  # noqa: E402
import northstar  # noqa: E402
import wardrobe_fit as W  # noqa: E402  (v2's: the fit the wardrobe is worn with)

OUT = os.path.abspath(arg('--out', 'REVIEW/reindeer.glb'))
FIT = {s: W.fit_of('reindeer', s) for s in ('hat', 'scarf', 'goggles')}   # (v2/wardrobe_fit.py)
begin({'club_shell': '#ffffff', 'fur': '#8a4b26', 'muzzle': '#c27a44', 'antler': '#6b3a1c', 'nose': '#e3171d', 'skin': '#ece6dc',
       'boot': '#d98b3e', 'cuff': '#5c3520', 'dark': '#24252b', 'blush': '#ff8f8a'})

HEAD = (0.222, 0.24, 0.255)     # depth, width, height
TW = TWIST_CHEST


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


def out_cast(ob, c, d, out=0.002):
    d = V(d).normalized()
    ok, p, n, _ = ob.ray_cast(c, d)
    return ((p + n * out) if ok else (c + d * 0.2)), (n if ok else d)



def jointed_leg(b, hip, kn, an, r_hip, r_knee, r_calf, r_ank, cap_r, crease_r):
    """A leg that reads as a leg: a straight thigh thick at the hip, a kneecap bulge at the front of the bend, a small
    crease behind it, a straight shin with a calf."""
    b.tube([hip, hip.lerp(kn, 0.5), kn], [r_hip, (r_hip + r_knee) / 2, r_knee], density=0.3)
    b.tube([kn, kn.lerp(an, 0.35), an], [r_knee, r_calf, r_ank], density=0.3)
    front = -((hip - kn).normalized() + (an - kn).normalized()).normalized()
    b.ball(kn + front * r_knee * 0.55, cap_r)
    b.ball(kn - front * (r_knee + crease_r * 0.55), crease_r, neg=True)


# ---------------------------------------------------------------- head: round, wide at the cheeks
hd = Blob('Head', res=0.008)
hd.ell(HC, HEAD, frame_rot(F, L, U))
for s in (1, -1):
    hd.ball(hp(0.05, s * 0.1, -0.09), 0.13)                             # full cheeks
hd.ball(V((0.02, 0.0, 1.14)), 0.08)                                     # the neck
# ears: big leaves out to the sides, a little up, their faces to the front
for s in (1, -1):
    hd.tube([hp(-0.03, s * 0.17, 0.07), hp(-0.05, s * 0.27, 0.11), hp(-0.06, s * 0.36, 0.13), hp(-0.07, s * 0.42, 0.14)],
            [0.04, 0.064, 0.052, 0.014], density=0.25, flat=(F * 0.85 + U * 0.25).normalized() * 0.35)
Head = hd.mesh('fur', tris=2200)

# the muzzle: a lighter tan snout over the lower face
mz = Blob('Muzzle', res=0.007)
mz.ell(hp(0.12, 0, -0.135), (0.145, 0.165, 0.1), frame_rot(F, L, U))
mz.ell(hp(0.2, 0, -0.115), (0.1, 0.105, 0.078), frame_rot(F, L, U))
Muzzle = mz.mesh('muzzle', tris=900)
ein = Blob('EarIn', res=0.006)
for s in (1, -1):
    base = (F * 0.85 + U * 0.25).normalized()
    ein.tube([hp(-0.03 + 0.03, s * 0.21, 0.085), hp(-0.05 + 0.03, s * 0.28, 0.115), hp(-0.06 + 0.028, s * 0.35, 0.13),
              hp(-0.07 + 0.02, s * 0.39, 0.135)], [0.024, 0.04, 0.031, 0.009], density=0.3, flat=base * 0.3)
EarIn = ein.mesh('muzzle', tris=500)

# a big shiny red nose at the front of the snout
np_, nn = cast(Muzzle, hp(0.22, 0, -0.095), F + U * 0.2)
nose = Blob('Nose', res=0.005)
NOSE_C = np_ + nn * 0.025
nose.ell(NOSE_C, (0.074, 0.086, 0.07), frame_rot(F, L, U))
Nose = nose.mesh('nose', tris=500)
sp, sn = cast(Nose, NOSE_C, F * 0.55 + U * 0.6 + L * 0.35)
face = [cap('NoseShine', sp, sn, 0.018, 0.012, 'trim', e=0.003, rn=0.012, tris=100)]
# a small closed smile under the nose
face += face_mouth(Muzzle, hp(0.2, 0.0, -0.19), F + U * -0.3, width=0.11, smile=4.0, open_h=0.004, teeth=False, tongue=False)
for s in (1, -1):
    tag = 'L' if s > 0 else 'R'
    face += face_eye(Head, hp(0.0, s * 0.092, 0.005), F * 0.95 + L * s * 0.32 + U * 0.05, w=0.1, h=0.118,
                     look=(s * -0.03, -0.04), iris=0.74, tag=tag, shine=(0.019, 0.022), shine2=0.008, lash_r=0.007)
    face.append(face_brow(Head, [(hp(0, s * l, u), F * 0.9 + L * s * l * 1.5 + U * 0.25) for l, u in
                                 ((0.05, 0.088), (0.095, 0.104), (0.14, 0.094))], r=0.011, mat='dark', tag=tag))
    face.append(cap('Cheek', *cast(Head, hp(0, s * 0.15, -0.065), F * 0.7 + L * s * 0.7), 0.028, 0.018, 'blush', e=0.002,
                    rn=0.02, tris=400))

# antlers: dark brown, from the upper sides of the head, out and up with two tines curling in
antlers = []
for s in (1, -1):
    b0 = hp(-0.03, s * 0.15, 0.17)
    beam = [b0, b0 + U * 0.05 + L * s * 0.08, b0 + U * 0.13 + L * s * 0.14, b0 + U * 0.23 + L * s * 0.16 - F * 0.01,
            b0 + U * 0.32 + L * s * 0.13 - F * 0.02]
    beam = [b0 + (p - b0) * 1.26 for p in beam]
    antlers.append(curve_tube('Antler', beam, 0.034, 'antler', res=2, taper=[1.1, 1.0, 0.9, 0.78, 0.55], resu=5, tris=460))
    for k, (t0, dv, ln) in enumerate(((beam[2] + U * 0.01, -L * s * 0.35 + U * 0.9 + F * 0.05, 0.1),
                                      (beam[3] + U * 0.0, L * s * 0.8 + U * 0.6, 0.085))):
        tip = t0 + dv.normalized() * (ln * 1.35)
        antlers.append(curve_tube('Tine', [t0, t0.lerp(tip, 0.5) + U * 0.01, tip], 0.026, 'antler', res=2,
                                  taper=[1, 0.85, 0.55], resu=3, tris=150))

# ---------------------------------------------------------------- body: slim, brown, a pale belly, thin arms
tb = Blob('Torso', res=0.0105)
tb.ell(chest(-0.06, 0, 0.74, 12), (0.16, 0.175, 0.16), tw_rot(12))
tb.ell(chest(-0.03, 0, 0.92), (0.135, 0.15, 0.13), tw_rot(TW))
tb.ball(V((0.02, 0.0, 1.07)), 0.085)
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    tb.ball(sh, 0.07)
    tb.tube([sh, el, wr], [0.058, 0.05, 0.045], density=0.3)
Torso = tb.mesh('club_shell', tris=2400)
# the pale belly: an oval cap on the front of the torso
BELLY_N = rz(V((1, 0, 0)), 16)
bp_, bn_ = cast(Torso, rz(V((-0.04, 0.0, 0.8)), 14), BELLY_N)
bside = U.cross(BELLY_N).normalized()
bly = Blob('Belly', res=0.007)
bly.ell(bp_ - BELLY_N * 0.03, (0.05, 0.125, 0.2), frame_rot(BELLY_N, bside, U))
Belly = bly.mesh('skin', tris=600)

legs = Blob('Legs', res=0.011)
legs.ell(rz((-0.08, 0, 0.6), 8), (0.16, 0.19, 0.13), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    legs.ball(hip, 0.11)
    jointed_leg(legs, hip, kn, an + V((0, 0, 0.1)), 0.112, 0.068, 0.078, 0.06, 0.062, 0.035)
    legs.ball(rz((-0.13, s * 0.08, 0.57), 8), 0.08)
Legs = legs.mesh('fur', tris=1900)
tl = Blob('Tail', res=0.006)
TAIL = rz(V((-0.22, 0.0, 0.66)), 8)
for k in (-1, 1):
    tl.ell(TAIL + rz(V((-0.02, k * 0.025, -0.03)), 8), (0.05, 0.038, 0.076))
tl.ball(TAIL + V((0.02, 0, 0.02)), 0.035)
Tail = tl.mesh('skin', tris=300)

# gloves: black, a mitt with a thumb
gloves = []
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    sa = d.cross(U).normalized()
    n = sa.cross(d).normalized()
    g = Blob('Glove' + side, res=0.006)
    g.ball(wr + d * 0.01, 0.05)
    g.ell(wr + d * 0.08, (0.075, 0.055, 0.04), frame_rot(d, sa, n))
    g.ell(wr + d * 0.05 + n * 0.045 + sa * s * 0.01, (0.035, 0.02, 0.02), frame_rot((d + n).normalized(), sa, n.cross(sa)))
    gloves.append(g.mesh('dark', tris=420))
# boots: tan with a dark toe and sole, a brown fur cuff above
feet = []
for side in ('L', 'R'):
    y = J['ankle.' + side].y
    cf = Blob('Cuff' + side, res=0.007)
    cf.ell(V((-0.01, y, 0.3)), (0.085, 0.085, 0.045))
    feet.append(cf.mesh('cuff', tris=400))
    bt = Blob('Boot' + side, res=0.008)
    bt.ell(V((0.03, y, 0.135)), (0.165, 0.1, 0.088))
    bt.ell(V((-0.01, y, 0.215)), (0.092, 0.088, 0.09))
    bt.ell(V((0.04, y, -0.01)), (0.3, 0.2, 0.065), neg=True)
    feet.append(bt.mesh('boot', tris=600))
    tc = Blob('Toe' + side, res=0.007)
    tc.ell(V((0.11, y, 0.115)), (0.085, 0.098, 0.07))
    tc.ell(V((0.02, y, 0.072)), (0.16, 0.1, 0.022))
    tc.ell(V((0.04, y, -0.01)), (0.3, 0.2, 0.065), neg=True)
    feet.append(tc.mesh('dark', tris=500))

# ---------------------------------------------------------------- bib on the back
bib = make_bib(Torso, rz((-0.19, 0.0, 0.84), 16), BIB_BACK, w=0.22, h=0.22)

# ---------------------------------------------------------------- rig, weights, export
HAT_CHAIN, SCARF_CHAIN = ([V(p) for p in c] for c in W.chains('reindeer'))   # (the bones the wardrobe bends on: v2/wardrobe_fit.py)
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, Muzzle, EarIn, Nose, *face, *antlers):
    rigid(o, 'head')
soft(Torso, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.6, 'spine': 1.6, 'chest': 1.6, 'neck': 1.0})
soft(Legs, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.5})
rigid(Tail, 'hips')
copy_from(Belly, Torso)
for k, side in enumerate(('L', 'R')):
    rigid(gloves[k], 'hand.' + side)
    for o in feet[3 * k:3 * k + 3]:
        rigid(o, 'foot.' + side)
for o in bib:
    copy_from(o, Torso)

bands = []
for s in [-1, 1]:
    b0 = hp(-0.03, s * 0.15, 0.17)
    d, a, b = axes(U * 0.05 + L * s * 0.08)
    band = curve_tube('Brass', ring_pts(b0 + d * .095, a, b, .038, .038, 14), .016, 'honey', cyclic=True, res=1, resu=2, tris=160)
    rigid(band,'head')
    bands.append(band)
club = northstar.trim_kit(Torso, "reindeer")
parts = [*club, *racing_cuffs(.046, 'pine', 'honey'), *bands, Head, Muzzle, EarIn, Nose, *face, *antlers, Torso, Belly, Legs, Tail, *gloves, *feet, *bib]
Deer = join_parts(parts, Torso, 'Reindeer', Rig)
northstar.bake(Deer, "reindeer")
make_actions(Rig, "reindeer")
export(Deer, None, Rig, OUT)
if SHOTS:
    review.render(OUT, SHOTS, FIT, {'hat_pom', 'scarf_striped', 'goggles_classic', 'board_stripe'},
                  {'team': '#e3262b', 'jacket': '#e3262b'}, px=int(arg('--px', 900)))
