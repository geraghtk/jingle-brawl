"""North Pole Snowboard Cross: the gingerbread rider, rebuilt against its ComfyUI reference sheet
(yd-3d-review/refs/gingerbread.png), on the shared rig and kit (../rider_common.py).

  blender --background --python tools/art/snowcross/v2/rider_gingerbread.py -- [--out FILE.glb] [--shots DIR]

The sheet: a big round biscuit head with small round ears, black oval icing eyes with little lashes, big red cheeks,
a wide black smile; a tall soft body with piped seams and two candy buttons; short round arms held out with a thumb and a
white icing zigzag near each hand; straight legs with a small icing hook above each knee, front and back, and an icing
zigzag above each rounded foot. Beanie, goggles, scarf and board are the wardrobe's (the game dresses the rider); the
race bib stays on the back, as the game's chase camera wants it.

Materials: biscuit (added), pine and blush (buttons and cheeks), dark (eyes, lashes, smile),
trim (icing, shines, bib digit), team (bib).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403
import northstar  # noqa: E402
import wardrobe_fit as W  # noqa: E402  (v2's: the fit the wardrobe is worn with)

OUT = os.path.abspath(arg('--out', 'REVIEW/gingerbread.glb'))
begin({'club_shell': '#ffffff', 'biscuit': '#b96a35', 'button': '#a85a28', 'blush': '#e8566a', 'dark': '#1b1b21', 'trim': '#fbfaf6'})

HEAD = (0.178, 0.275, 0.245)        # a thick biscuit: shallow along the face direction (the wardrobe's fit expects it)
TW = 16
FR = frame_rot(F, L, U)


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


def out_cast(ob, c, d, out=0.002):
    """From inside a limb outward: the first surface the ray meets."""
    d = V(d).normalized()
    ok, p, n, _ = ob.ray_cast(c, d)
    return (p + n * out) if ok else (c + d * 0.08)


# ---------------------------------------------------------------- the head: big and round, small round ears
hd = Blob('Head', res=0.0075)
hd.ell(HC, HEAD, FR)
for s in (1, -1):
    hd.ell(hp(-0.01, s * 0.262, -0.055), (0.042, 0.036, 0.05), FR)   # ears
hd.ball(V((0.0, 0.0, 1.15)), 0.125)                                  # no neck to speak of: the head sits on the body
Head = hd.mesh('biscuit', tris=2000)

face = []
for s in (1, -1):
    tag = 'L' if s > 0 else 'R'
    # black oval icing eyes with a shine, three little lashes at the outer top
    ep, en = cast(Head, hp(0, s * 0.095, -0.035), F)
    face += face_eye(Head, hp(0, s * 0.095, -0.035), F, w=0.058, h=0.072, white=False, iris=1.0, look=(0, 0), lash=None,
                     shine=(0.009, 0.011), shine2=0.0, tag=tag)
    side, up = surface_frame(en)
    for k, ang in enumerate((60, 35, 10)):
        a = math.radians(ang)
        o = side * (s * math.cos(a) * 0.03) + up * (math.sin(a) * 0.036)        # round the top outer rim
        root = ep + o
        dirn = (side * (s * math.cos(a)) + up * (math.sin(a) + 0.5)).normalized()
        pts = [cast(Head, root - en * 0.05, en)[0], cast(Head, root + dirn * 0.012 - en * 0.05, en)[0] + en * 0.003,
               cast(Head, root + dirn * 0.024 + side * s * 0.004 - en * 0.05, en)[0] + en * 0.003]
        face.append(curve_tube('Lash' + tag, pts, 0.0042, 'dark', res=1, resu=3, taper=[1, 0.9, 0.5], tris=60))
    # big red cheeks
    face.append(cap('Cheek' + tag, *cast(Head, hp(0, s * 0.188, -0.1), F), 0.038, 0.035, 'blush', e=0.0025, rn=0.012,
                    tris=700))
# a wide black smile: one smooth line of icing, thick in the middle, round at the ends
sm = []
for k in range(13):
    t = -1 + 2 * k / 12
    sm.append(cast(Head, hp(0, t * 0.097, -0.16 + 0.065 * t * t), F)[0])
sm = [p_ - F * 0.003 for p_ in sm]
face.append(curve_tube('Smile', sm, 0.0095, 'dark', res=2, resu=3, taper=[0.75, 0.9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.9, 0.75],
                       tris=400))

# ---------------------------------------------------------------- body: tall and soft, round arms out, straight legs
body = Blob('Body', res=0.0095)
body.ell(chest(-0.04, 0, 0.99, TW), (0.135, 0.212, 0.17), tw_rot(TW))
body.ell(chest(-0.045, 0, 0.84, TW), (0.142, 0.225, 0.2), tw_rot(TW))
body.ell(chest(-0.05, 0, 0.7, TW), (0.142, 0.228, 0.14), tw_rot(TW))
hands = []
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    body.tube([sh + V((0, 0, -0.03)), el, wr + d * 0.06], [0.1, 0.086, 0.08], density=0.28, flat=rz((1, 0, 0), TW) * 0.75)
    body.ball(wr + d * 0.075, 0.08)                                 # a round hand
    sa = d.cross(U).normalized()
    up_ = sa.cross(d).normalized()
    tp = wr + d * 0.04 + up_ * 0.05 - sa * s * 0.03                 # a stubby thumb on top
    body.tube([wr + d * 0.03, tp, tp + d * 0.03 + up_ * 0.012], [0.04, 0.034, 0.026], density=0.3)
Body = body.mesh('biscuit', tris=3200)
legs = Blob('Legs', res=0.0095)
legs.ell(rz((-0.07, 0, 0.6), 8), (0.135, 0.215, 0.12), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    legs.tube([hip, kn, an + V((0.02, 0, -0.02))], [0.112, 0.104, 0.1], density=0.28)
Legs = legs.mesh('biscuit', tris=2800)

# rounded feet in the bindings
feet = []
for side in ('L', 'R'):
    y = J['ankle.' + side].y
    fb = Blob('Foot' + side, res=0.0085)
    fb.ell(V((0.05, y, 0.1)), (0.16, 0.1, 0.075))
    fb.ell(V((-0.01, y, 0.15)), (0.1, 0.1, 0.085))
    fb.ell(V((0.04, y, -0.0)), (0.3, 0.2, 0.06), neg=True)
    feet.append(fb.mesh('biscuit', tris=700))

# ---------------------------------------------------------------- icing and buttons
Icing = []                    # (name, object, weight source)
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d, a, b = axes(wr - el)
    c = wr - d * 0.01
    zz = [c + d * (0.017 * (1 if i % 2 else -1)) + (a * math.cos(2 * math.pi * i / 18) + b * math.sin(2 * math.pi * i / 18)) * 0.07
          for i in range(18)]
    zz = [out_cast(Body, c, p - c, 0.001) for p in zz]
    Icing.append((curve_tube('IcingWrist' + side, zz, 0.014, 'trim', res=1, cyclic=True, resu=2, tris=320), Body))
    kn, an = J['knee.' + side], J['ankle.' + side]
    sd = (kn - an).normalized()
    d, a, b = axes(-sd)
    c = an + sd * 0.085
    zz = [c + sd * (0.019 * (1 if i % 2 else -1)) + (a * math.cos(2 * math.pi * i / 20) + b * math.sin(2 * math.pi * i / 20)) * 0.1
          for i in range(20)]
    zz = [out_cast(Legs, c, p - c, 0.001) for p in zz]
    Icing.append((curve_tube('IcingAnkle' + side, zz, 0.014, 'trim', res=1, cyclic=True, resu=2, tris=320), Legs))
    # a little icing hook above each knee, on the front and on the back of the leg
    hip = J['hip.' + side]
    ld = (kn - hip).normalized()
    for face_dir, outward in ((rz(V((1, 0, 0)), 8), 1), (rz(V((-1, 0, 0.3)), 8), -1)):
        pts = []
        for t, off in ((0.55, 0.0), (0.82, 0.0), (0.86, 0.035)):
            q = hip.lerp(kn, t) + V((0, s * off, 0))
            pts.append(out_cast(Legs, q, face_dir + V((0, s * 0.55, 0)), -0.003))
        Icing.append((curve_tube('IcingKnee' + side, pts, 0.0085, 'trim', res=1, resu=4, tris=120), Legs))
# A continuous piped scallop around the waist, below the race panel.
scallop = []
for i in range(32):
    a = math.tau * i / 32
    c = chest(-0.045, 0, 0.681 + 0.023 * math.cos(8 * a), TW)
    scallop.append(out_cast(Body, c, V((math.cos(a), math.sin(a), 0)), 0.003))
Icing.append((curve_tube('Waist', scallop, 0.018, 'trim', res=1, cyclic=True, resu=2, tris=450), Body))
for sign in [-1, 1]:
    pts = []
    for k in range(13):
        a = sign * (0.65 + 1.8 * k / 12)
        c = chest(-.045, 0, .859 + .04 * math.cos(k * math.pi / 2), TW)
        pts.append(out_cast(Body, c, V((math.cos(a), math.sin(a), 0)), .004))
    Icing.append((curve_tube('PipedSeam', pts, .014, 'trim', res=1, resu=2, tris=260), Body))
buttons = []
for z in (0.99, 0.8):
    p, n = cast(Body, chest(-0.04, 0, z, TW), rz((1, 0, 0), TW + 4))
    g = Blob('Button', res=0.005)
    g.ell(p + n * 0.004, (0.042, 0.042, 0.03), frame_rot(n.cross(U), U, n))
    g.ell(p + n * 0.016, (0.032, 0.032, 0.022), frame_rot(n.cross(U), U, n))
    buttons.append(g.mesh('pine' if buttons else 'blush', tris=260))
bib = make_bib(Body, rz((-0.18, 0.0, 0.88), TW), BIB_BACK, w=0.22, h=0.22, ties=False)

# ---------------------------------------------------------------- rig and weights
HAT_CHAIN, SCARF_CHAIN = ([V(p) for p in c] for c in W.chains('gingerbread'))   # (the bones the wardrobe bends on: v2/wardrobe_fit.py)
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, *face):
    rigid(o, 'head')
soft(Body, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.6, 'spine': 1.6, 'chest': 1.6, 'neck': 1.0})
soft(Legs, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.5})
for o, src in Icing:
    copy_from(o, src)
for o in (*buttons, *bib):
    copy_from(o, Body)
for k, side in enumerate(('L', 'R')):
    rigid(feet[k], 'foot.' + side)

club = northstar.trim_kit(Body, "gingerbread")
parts = [*club, Head, *face, *(o for o, _ in Icing), Body, Legs, *buttons, *feet, *bib]
Ginger = join_parts(parts, Body, 'Gingerbread', Rig)
northstar.bake(Ginger, "gingerbread")
make_actions(Rig, "gingerbread")
export(Ginger, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
