"""North Pole Snowboard Cross: the polar bear rider, built against its turnaround sheet
(yd-3d-review/refs/polar_bear.png), on the shared rig (../rider_common.py).

  blender --background --python tools/art/snowcross/v2/rider_polar_bear.py -- --out polar_bear.glb [--shots DIR]

From the sheet: a big round head, broad at the cheeks, with small round ears at its upper corners and a short muzzle
that shows in profile; a big glossy black nose, small black eyes with a shine, a thin smile under the nose, big pink
cheeks; a pear of a body, thick arms hanging out from it, short thick legs; mittens and boots (in the team colour,
as the sheet's red is); a round tail. Hat, scarf, goggles and board come from the wardrobe. Materials: fur, skin
(inside the ears, added), dark, trim, blush, team (the bib, the mittens and the boots), indigo, honey.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403
import northstar  # noqa: E402
import wardrobe_fit as W  # noqa: E402  (v2's: the fit the wardrobe is worn with)

OUT = os.path.abspath(arg('--out', 'REVIEW/polar_bear.glb'))
begin({'club_shell': '#ffffff', 'fur': '#f4f2ed', 'skin': '#ddd0cf', 'blush': '#ff9ea3'})

HEAD = (0.275, 0.3, 0.27)              # depth (the face direction), width, height: the old head's size, so the hats fit
TW = TWIST_CHEST
FL = frame_rot(F, L, U)


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


def surface_line(name, head, pts_fl, r, mat='dark', sink=0.35):
    """A thin line drawn on head: points given as (f, l, u) in the head's frame, cast onto the surface along F."""
    pts = []
    for f, l, u in pts_fl:
        q, qn = cast(head, hp(f, l, u), F)
        pts.append(q - qn * r * sink)
    return curve_tube(name, pts, r, mat, res=2, resu=4, tris=200)


# ---------------------------------------------------------------- head: big and round, a short muzzle, ears up at the corners
hd = Blob('Head', res=0.0085)
hd.ell(HC, HEAD, FL)
hd.ell(hp(0.03, 0, -0.08), (0.23, 0.295, 0.19), FL)                 # broad at the cheeks
hd.ell(hp(0.185, 0, -0.085), (0.12, 0.155, 0.105), FL)              # the muzzle: soft from the front, a bump in profile
hd.ball(V((0.02, 0.0, 1.13)), 0.14)                                  # a thick neck
EARS = [(s, hp(-0.03, s * 0.293, 0.226)) for s in (1, -1)]
for s, e in EARS:
    hd.ell(e, (0.063, 0.108, 0.11), frame_rot(F + L * s * 0.25, L - F * s * 0.25, U))
Head = hd.mesh('fur', tris=3200)
inner = Blob('EarIn', res=0.006)
for s, e in EARS:
    inner.ell(e + F * 0.046 + L * s * 0.006 + U * 0.006, (0.025, 0.056, 0.054), frame_rot(F + L * s * 0.25, L - F * s * 0.25, U))
EarIn = inner.mesh('skin', tris=300)

face = []
# the nose: big, black, glossy, on the end of the muzzle
np_, nn = cast(Head, hp(0.25, 0, -0.045), F * 0.92 + U * 0.3)
face.append(cap('Nose', np_, nn, 0.085, 0.058, 'dark', e=0.03, rn=0.042, tris=500))
sp, sn = cast(face[-1], np_ + U * 0.022 - L * 0.026 - nn * 0.05, nn)
face.append(cap('NoseShine', sp, sn, 0.02, 0.012, 'trim', e=0.003, rn=0.012, tris=100))
# a thin smile: a short line down from the nose, then a wide curve
face.append(surface_line('Philtrum', Head, [(0.0, 0.0, -0.105), (0.0, 0.0, -0.13), (0.0, 0.0, -0.155)], 0.0055))
face.append(surface_line('Smile', Head, [(0.0, l, -0.158 + 5.4 * l * l) for l in
                                          (-0.092, -0.068, -0.044, -0.02, 0.0, 0.02, 0.044, 0.068, 0.092)], 0.0055))
for s in (1, -1):
    face += face_eye(Head, hp(0.0, s * 0.095, 0.035), F * 0.95 + L * s * 0.31 + U * 0.1, w=0.05, h=0.064, white=False,
                     lash=None, look=(0, 0), iris=1.0, shine=(0.012, 0.013), shine2=0.0, tag='L' if s > 0 else 'R')
    face.append(cap('Cheek', *cast(Head, hp(0, s * 0.17, -0.07), F * 0.8 + L * s * 0.55 - U * 0.08), 0.044, 0.038,
                    'blush', e=0.005, rn=0.03, res=0.003, tris=400))

# ---------------------------------------------------------------- body: a pear, thick arms, mittens
top = Blob('BodyTop', res=0.011)
top.ell(chest(-0.03, 0, 0.73, 10), (0.29, 0.31, 0.29), tw_rot(10))           # the belly, low and round
top.ell(chest(-0.03, 0, 0.97), (0.224, 0.304, 0.18), tw_rot(TW))                # the chest, narrower
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    top.ball(sh + V((0, 0, -0.02)), 0.14)
    top.tube([sh, el, wr + (wr - el).normalized() * 0.03], [0.105, 0.095, 0.088], density=0.3)
BodyTop = top.mesh('club_shell', tris=3600)
legs = Blob('BodyLegs', res=0.011)
legs.ell(rz((-0.04, 0, 0.56), 8), (0.24, 0.27, 0.17), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    legs.tube([hip, hip.lerp(kn, 0.5), kn], [0.155, 0.148, 0.132], density=0.3)
    legs.tube([kn, an + V((0, 0, 0.07))], [0.13, 0.118], density=0.3)
Legs = legs.mesh('fur', tris=2600)
tail = Blob('Tail', res=0.007)
tc = rz((-0.31, 0.0, 0.6), 8)
tail.ball(tc, 0.085)
tail.ball(tc + V((-0.025, 0, 0.012)), 0.045)
Tail = tail.mesh('fur', tris=400)

mitts = []
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    sa = d.cross(U).normalized()
    n = sa.cross(d).normalized()
    mb = Blob('Mitt' + side, res=0.0065)
    c = wr + d * 0.09
    mb.ell(c, (0.1, 0.085, 0.07), frame_rot(d, sa, n))
    mb.ell(wr + d * 0.01, (0.06, 0.114, 0.105), frame_rot(d, sa, n))                 # the cuff, over the fur
    mb.tube([c - d * 0.03 + n * 0.04, c + (d * 0.3 + n * 0.9).normalized() * 0.1], [0.036, 0.03], density=0.3)   # the thumb
    mitts.append(mb.mesh('team', tris=900))

# boots: a rounded toe, a shaft up the ankle, a rolled top and a pale sole
boots = []
for s, side in ((1, 'L'), (-1, 'R')):
    y = J['ankle.' + side].y
    bb = Blob('Boot' + side, res=0.0075)
    bb.ell(V((0.05, y, 0.1)), (0.18, 0.115, 0.075))
    bb.tube([V((-0.01, y, 0.09)), V((-0.015, y, 0.25))], [0.115, 0.122], density=0.3)
    bb.ell(V((0.04, y, -0.0)), (0.32, 0.2, 0.06), neg=True)
    boot = bb.mesh('team', tris=1000)
    boots.append(boot)
    boots.append(curve_tube('BootTop' + side, ring_pts(V((-0.015, y, 0.255)), V((1, 0, 0)), V((0, 1, 0)), 0.126, 0.126, 20),
                            0.022, 'indigo', cyclic=True, res=2, resu=2, tris=400))
    sb = Blob('Sole' + side, res=0.007)
    sb.ell(V((0.05, y, 0.068)), (0.19, 0.122, 0.022))
    boots.append(sb.mesh('trim', tris=400))

# ---------------------------------------------------------------- the bib
bib = make_bib(BodyTop, rz((-0.3, 0.0, 0.86), 16), BIB_BACK, w=0.28, h=0.27)

# ---------------------------------------------------------------- rig and weights
HAT_CHAIN, SCARF_CHAIN = ([V(p) for p in c] for c in W.chains('polar_bear'))   # (the bones the wardrobe bends on: v2/wardrobe_fit.py)
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, EarIn, *face):
    rigid(o, 'head')
soft(BodyTop, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.8, 'spine': 1.8, 'chest': 1.8, 'neck': 1.0})
soft(Legs, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.4})
copy_from(Tail, Legs)
for k, side in enumerate(('L', 'R')):
    soft(mitts[k], ['hand.' + side, 'forearm.' + side], falloff={'forearm.' + side: 0.4}, knees=False)
    for o in boots[3 * k:3 * k + 3]:
        soft(o, ['foot.' + side, 'shin.' + side], falloff={'shin.' + side: 0.5}, knees=False)
for o in bib:
    copy_from(o, BodyTop)

club = northstar.trim_kit(BodyTop, "polar_bear")
parts = [*club, *racing_cuffs(.096, 'honey', 'trim'), Head, EarIn, *face, BodyTop, Legs, Tail, *mitts, *boots, *bib]
Bear = join_parts(parts, BodyTop, 'PolarBear', Rig)
northstar.bake(Bear, "polar_bear")
make_actions(Rig, "polar_bear")
export(Bear, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
