"""North Pole Snowboard Cross: the snowman rider, v2, built against the reference sheet
(C:/Users/Kevin/Art/yd-3d-review/refs/snowman.png), on the shared rig (../rider_common.py).

  blender --background --python tools/art/snowcross/v2/rider_snowman.py -- --out <snowman.glb> [--shots DIR]

As on the sheet: a round snowball head with the face set high (small coal eyes, a short carrot, a thin wide smile,
pink cheeks), one big egg of a body with two dark buttons, short white stub legs, thin grey arms,
navy boots with white soles, team-coloured mittens and a race bib on the back. Hat, goggles, scarf and board come from the wardrobe (the fit is
v2/wardrobe_fit.py's). Materials: trim (the head, soles, shines), snow (the body and legs), carrot, arm, dark, blush,
team, indigo.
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

OUT = os.path.abspath(arg('--out', 'REVIEW/snowman.glb'))
FIT = {s: W.fit_of('snowman', s) for s in ('hat', 'scarf', 'goggles')}   # (v2/wardrobe_fit.py)
begin({'club_shell': '#ffffff', 'snow': '#edf2f8', 'trim': '#f7f9fc', 'carrot': '#f7941d', 'arm': '#533742', 'dark': '#2b2e36',
       'blush': '#ffa3a8'})
HR = (0.235, 0.242, 0.252)                         # the head: depth, width, height



def jointed_leg(b, hip, kn, an, r_hip, r_knee, r_calf, r_ank, cap_r, crease_r):
    """A leg that reads as a leg: a straight thigh thick at the hip, a kneecap bulge at the front of the bend, a small
    crease behind it, a straight shin with a calf."""
    b.tube([hip, hip.lerp(kn, 0.5), kn], [r_hip, (r_hip + r_knee) / 2, r_knee], density=0.3)
    b.tube([kn, kn.lerp(an, 0.35), an], [r_knee, r_calf, r_ank], density=0.3)
    front = -((hip - kn).normalized() + (an - kn).normalized()).normalized()
    b.ball(kn + front * r_knee * 0.55, cap_r)
    b.ball(kn - front * (r_knee + crease_r * 0.55), crease_r, neg=True)


# ---------------------------------------------------------------- head
HCs = HC + V((0, 0, -0.005))
hd = Blob('Head', res=0.008)
hd.ell(HCs, HR, frame_rot(F, L, U))
Head = hd.mesh('trim', tris=1800)


def on_head(f, l, u):
    """Where a ray from the head's centre through (f, l, u) in the head's frame meets its surface."""
    return cast(Head, HCs, F * f + L * l + U * u)


face = []
# a short carrot, just under the eyes
c0, n0 = on_head(1.0, 0, 0.1)
cr = Blob('Carrot', res=0.004)
cr.tube([c0 - n0 * 0.03, c0 + n0 * 0.045, c0 + n0 * 0.1 - U * 0.012, c0 + n0 * 0.145 - U * 0.026],
        [0.038, 0.031, 0.019, 0.006], density=0.3)
face.append(cr.mesh('carrot', tris=500))
for s in (1, -1):
    # small coal eyes, a little taller than wide, each with a shine, set high
    p, n = on_head(1.0, s * 0.36, 0.42)
    eye = cap('CoalEye', p, n, 0.024, 0.032, 'dark', e=0.01, rn=0.025, tris=300)
    face.append(eye)
    side, up = surface_frame(n)
    sp, sn = cast(eye, p + up * 0.012 - side * 0.006, n)
    face.append(cap('Shine', sp, sn, 0.007, 0.008, 'trim', e=0.003, rn=0.01, tris=80))
    # a little lash flick at the outer corner
    q0, _ = on_head(1.0, s * 0.5, 0.56)
    q1, _ = on_head(0.95, s * 0.6, 0.6)
    face.append(curve_tube('Flick', [q0, q1], 0.0045, 'dark', res=1, resu=2, tris=60))
    # pink cheeks
    face.append(cap('Cheek', *on_head(0.8, s * 0.78, 0.06), 0.034, 0.024, 'blush', e=0.004, rn=0.02, res=0.003, tris=500))
# the smile: a thin dark line from cheek to cheek, curving up at the ends
pts = []
for k in range(11):
    t = (k - 5) / 5
    q, qn = on_head(1.0, t * 0.55, -0.27 + 0.19 * t * t)
    pts.append(q - qn * 0.002)
face.append(curve_tube('Smile', pts, 0.0065, 'dark', res=2, resu=3, taper=[0.6, 0.9, 1, 1, 1, 1, 1, 1, 1, 0.9, 0.6],
                       tris=400))
for s in (1, -1):
    # little dimples at the ends of the smile
    q, qn = on_head(1.0, s * 0.58, -0.05)
    q2, _ = on_head(1.0, s * 0.62, -0.11)
    face.append(curve_tube('Dimple', [q, q2], 0.005, 'dark', res=1, resu=2, tris=60))

# ---------------------------------------------------------------- body: one big egg, stub legs, boots
EGG = rz(V((-0.03, 0, 0.76)), 12)
eg = Blob('Body', res=0.011)
eg.ell(EGG + U * 0.14, (0.24, 0.243, 0.204))
eg.ell(EGG + V((0, 0, -0.12)), (0.303, 0.31, 0.21))
eg.ell(V((EGG.x * 0.6 + 0.01, EGG.y * 0.6, 1.0)), (0.17, 0.17, 0.14))     # round shoulders up to the head
Body = eg.mesh('club_shell', tris=2600)
# a short neck of snow from the top of the egg up inside the head, so the head sits sunk into the body with or without
# a scarf, in every pose (it bends from the chest to the head; its top is hidden inside the head)
nk = Blob('Neck', res=0.008)
nk.ell(V((0.02, 0.005, 1.075)), (0.15, 0.15, 0.08))
nk.ell(V((0.025, 0.008, 1.14)), (0.135, 0.135, 0.085))
Neck = nk.mesh('snow', tris=700)
# legs as a snowman's would be: a thick thigh of snow going up into the egg, a round snowball knee, a stub of a shin
# into the boot; thigh and shin are separate pieces, so the knee shows as a joint from every side
thighs, shins = [], []
for side in ('L', 'R'):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    th = Blob('Thigh' + side, res=0.009)
    th.tube([hip, hip.lerp(kn, 0.5), kn], [0.13, 0.115, 0.085], density=0.3)
    thighs.append(th.mesh('snow', tris=700))
    sh = Blob('Shin' + side, res=0.008)
    front = -((hip - kn).normalized() + (an - kn).normalized()).normalized()
    sh.ball(kn + front * 0.012, 0.1)                       # the knee: a snowball
    sh.tube([kn, kn.lerp(an, 0.45), an + V((0, 0, 0.08))], [0.08, 0.092, 0.085], density=0.3)
    shins.append(sh.mesh('snow', tris=800))
feet = []
for side in ('L', 'R'):
    y = J['ankle.' + side].y
    bt = Blob('Boot' + side, res=0.008)
    bt.ell(V((0.05, y, 0.125)), (0.18, 0.108, 0.092))
    bt.ell(V((-0.005, y, 0.2)), (0.108, 0.1, 0.09))
    bt.ell(V((0.04, y, 0.0)), (0.3, 0.2, 0.075), neg=True)
    feet.append(bt.mesh('indigo', tris=700))
    so = Blob('Sole' + side, res=0.007)
    so.ell(V((0.05, y, 0.085)), (0.188, 0.113, 0.026))
    so.ell(V((0.04, y, 0.0)), (0.3, 0.2, 0.065), neg=True)
    feet.append(so.mesh('trim', tris=400))

# two dark buttons on the front of the egg
FRONT = rz(V((1, 0, 0)), 18)
buttons = []
for z in (0.958, 0.89):
    p, n = cast(Body, rz(V((-0.03, 0, z)), 12), FRONT)
    buttons.append(cap('Button', p, n, 0.032, 0.032, 'honey', e=0.009, rn=0.025, tris=200))

# ---------------------------------------------------------------- thin grey arms, big mittens
arms, mitts = [], []
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    root = sh.lerp(EGG + V((0, 0, 0.2)), 0.3)
    arms.append(curve_tube('Arm' + side, [root, sh.lerp(el, 0.5), el, el.lerp(wr, 0.5), wr + d * 0.02], 0.027, 'arm', res=2,
                           resu=4, tris=500))
    sa = d.cross(U).normalized()
    n = sa.cross(d).normalized()
    m = Blob('Mitt' + side, res=0.006)
    m.ell(wr + d * 0.02, (0.05, 0.07, 0.07), frame_rot(d, sa, n))           # the cuff
    m.ell(wr + d * 0.13, (0.115, 0.078, 0.06), frame_rot(d, sa, n))
    td = (d * 0.5 + n * 0.9).normalized()
    m.ell(wr + d * 0.09 + n * 0.07, (0.055, 0.034, 0.032), frame_rot(td, sa, td.cross(sa)))   # the thumb
    mitts.append(m.mesh('team', tris=600))

# ---------------------------------------------------------------- bib on the back
bib = make_bib(Body, rz((-0.3, 0.0, 0.88), 16), BIB_BACK, w=0.22, h=0.2)

# ---------------------------------------------------------------- rig, weights, export
HAT_CHAIN, SCARF_CHAIN = ([V(p) for p in c] for c in W.chains('snowman'))   # (the bones the wardrobe bends on: v2/wardrobe_fit.py)
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, *face):
    rigid(o, 'head')
soft(Body, ['hips', 'spine', 'chest'], falloff={'spine': 1.4, 'chest': 1.2})
for o in buttons:
    copy_from(o, Body)
ws = []
for v in Neck.data.vertices:
    t = max(0.0, min(1.0, (v.co.z - 1.04) / 0.16))
    t = t * t * (3 - 2 * t)
    ws.append({'chest': 1 - t, 'head': t})
set_weights(Neck, ws)
for k, side in enumerate(('L', 'R')):
    soft(thighs[k], ['hips', 'thigh.' + side], falloff={'hips': 0.5}, knees=False)
    rigid(shins[k], 'shin.' + side)
for k, side in enumerate(('L', 'R')):
    for o in feet[2 * k:2 * k + 2]:
        rigid(o, 'foot.' + side)
    soft(arms[k], ['chest', 'upperarm.' + side, 'forearm.' + side], falloff={'chest': 0.4})
    rigid(mitts[k], 'hand.' + side)
for o in bib:
    copy_from(o, Body)

club = northstar.trim_kit(Body, "snowman")
parts = [*club, *racing_cuffs(.039, 'indigo', 'trim'), Head, *face, Body, Neck, *buttons, *thighs, *shins, *feet, *arms, *mitts, *bib]
Snowman = join_parts(parts, Body, 'Snowman', Rig)
northstar.bake(Snowman, "snowman")
make_actions(Rig, "snowman")
export(Snowman, None, Rig, OUT)
if SHOTS:
    review.render(OUT, SHOTS, FIT, {'hat_pom', 'scarf_striped', 'goggles_classic', 'board_plain'},
                  {'team': '#e3262b', 'jacket': '#e3262b'}, px=int(arg('--px', 900)))
