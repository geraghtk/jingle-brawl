"""North Pole Snowboard Cross: the gingerbread rider, on the shared rig (rider_common.py).

  blender --background --python tools/art/snowcross/rider_gingerbread.py -- [--out ...gingerbread.glb] [--shots DIR]

A soft, flattened biscuit with rounded limbs; white icing piped round the face, at the wrists and ankles, an icing
smile; gumdrop buttons; a beanie with goggles, a scarf. Materials: team (board top, beanie, goggle frame, bib number,
a gumdrop), jacket (the scarf), biscuit (added), trim (icing, pom, bib), dark (eyes), accent and scarf (gumdrops).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403

OUT = out_path('gingerbread')
begin({'biscuit': '#c97a3c', 'scarf': '#ff4f6e'})

HEAD = (0.15, 0.26, 0.26)       # flat: thin along the face direction
TW = TWIST_CHEST


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


def out_cast(ob, c, d, out=0.002):
    """From inside a limb outward: the first surface the ray meets (never the other limb)."""
    d = V(d).normalized()
    ok, p, n, _ = ob.ray_cast(c, d)
    return (p + n * out) if ok else (c + d * 0.08)


def flat_tube(b, pts, radii, normal, k=0.5):
    b.tube(pts, radii, density=0.28, flat=V(normal).normalized() * k)


# ---------------------------------------------------------------- head: a round flat biscuit
hd = Blob('Head', res=0.008)
hd.ell(HC, HEAD, frame_rot(F, L, U))
hd.ball(V((0.02, 0.0, 1.15)), 0.08)
Head = hd.mesh('biscuit', tris=1800)
# icing eyes (white, a dark middle, a shine), pink icing cheeks
eyes = []
for s in (1, -1):
    eyes += face_eye(Head, hp(0, s * 0.085, 0.045), F, w=0.07, h=0.08, lash=None, look=(s * -0.04, -0.06), iris=0.74,
                     tag='L' if s > 0 else 'R')
    eyes.append(cap('Cheek', *cast(Head, hp(0, s * 0.14, -0.06), F), 0.03, 0.024, 'blush', e=0.003, rn=0.016))
# icing: a wavy line round the face, a smile, cheeks
ring = []
for i in range(40):
    a = 2 * math.pi * i / 40
    r = 0.205 + 0.008 * math.sin(a * 10)
    ring.append(cast(Head, HC + L * (math.sin(a) * r) + U * (math.cos(a) * r), F, -0.005)[0])
Icing = [curve_tube('IcingFace', ring, 0.014, 'trim', res=2, cyclic=True, resu=2, tris=800)]
Icing += face_mouth(Head, hp(0, 0, -0.095), F, width=0.13, smile=2.6, open_h=0.012, teeth=False, tongue=False, mat='trim')

# ---------------------------------------------------------------- body: flat, soft-edged, rounded limbs
fwd = rz((1, 0, 0), TW)
body = Blob('Body', res=0.01)
body.ell(chest(-0.04, 0, 0.84, 16), (0.13, 0.25, 0.3), tw_rot(16))
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    flat_tube(body, [sh + V((0, 0, -0.02)), el, wr + d * 0.07], [0.11, 0.098, 0.09], fwd)
Body = body.mesh('biscuit', tris=3000)
legs = Blob('Legs', res=0.01)
legs.ell(rz((-0.07, 0, 0.6), 8), (0.13, 0.22, 0.12), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    flat_tube(legs, [hip, kn, an + V((0.02, 0, -0.035))], [0.135, 0.125, 0.112], rz((1, 0, 0), 8) * 0.9 + V((0, 0, 0)), k=0.55)
Legs = legs.mesh('biscuit', tris=2600)

# icing zigzags at the wrists and ankles, and gumdrop buttons
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d, a, b = axes(wr - el)
    c = wr - d * 0.005
    zz = [c + d * (0.018 * (1 if i % 2 else -1)) + (a * math.cos(2 * math.pi * i / 20) * 0.075 + b * math.sin(2 * math.pi * i / 20) * 0.075)
          for i in range(20)]
    zz = [out_cast(Body, c, p - c) for p in zz]
    Icing.append(curve_tube('IcingWrist' + side, zz, 0.009, 'trim', res=1, cyclic=True, resu=2, tris=300))
    kn, an = J['knee.' + side], J['ankle.' + side]
    d, a, b = axes(an - kn)
    c = an - d * 0.02
    zz = [c + d * (0.02 * (1 if i % 2 else -1)) + (a * math.cos(2 * math.pi * i / 22) * 0.1 + b * math.sin(2 * math.pi * i / 22) * 0.1)
          for i in range(22)]
    zz = [out_cast(Legs, c, p - c) for p in zz]
    Icing.append(curve_tube('IcingAnkle' + side, zz, 0.009, 'trim', res=1, cyclic=True, resu=2, tris=300))
gum = []
for z, mat in ((0.95, 'accent'), (0.84, 'scarf'), (0.73, 'team')):
    p, n = cast(Body, chest(-0.04, 0, z, 16), rz((1, 0, 0), 18))
    g = Blob('Gum', res=0.005)
    g.ell(p + n * 0.012, (0.035, 0.035, 0.03), frame_rot(n.cross(U), U, n))
    g.ell(p + n * 0.025, (0.025, 0.025, 0.022), frame_rot(n.cross(U), U, n))
    gum.append(g.mesh(mat, tris=200))

# biscuit feet sit in the bindings: rounded ends, a little flat underneath
feet = []
for side in ('L', 'R'):
    y = J['ankle.' + side].y
    fb = Blob('Foot' + side, res=0.009)
    fb.ell(V((0.04, y, 0.1)), (0.15, 0.095, 0.07))
    fb.ell(V((-0.01, y, 0.15)), (0.09, 0.095, 0.08))
    fb.ell(V((0.04, y, -0.01)), (0.3, 0.2, 0.06), neg=True)
    feet.append(fb.mesh('biscuit', tris=600))

# ---------------------------------------------------------------- scarf and bib
# icing piped round the edge of the back, so he is a biscuit from behind too
back_c = chest(-0.04, 0, 0.84, 16)
B = -rz(V((1, 0, 0)), 16)
sd = rz(V((0, 1, 0)), 16)
border = []
for k in range(34):
    a = math.radians(150 + 240 * k / 33)                # down one side, under the bottom, up the other
    d = (B * 1.0 + sd * math.cos(a) * 0.62 + U * math.sin(a) * 0.95).normalized()
    p = out_cast(Body, back_c, d, -0.004)
    border.append(p + B * (0.006 * (1 if k % 2 else -1)))
BackIcing = [curve_tube('IcingBack', border, 0.015, 'trim', res=2, resu=2, tris=700)]
# and a wavy line down the back of each leg
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn = J['hip.' + side], J['knee.' + side]
    line = []
    for k in range(9):
        c = hip.lerp(kn, 0.1 + 0.8 * k / 8)
        d = (V((-1, 0, 0.35)) + V((0, s * 0.25 * (1 if k % 2 else -1), 0))).normalized()
        line.append(out_cast(Legs, c, d, -0.003))
    BackIcing.append(curve_tube('IcingLeg' + side, line, 0.011, 'trim', res=2, resu=3, tris=300))
bib = make_bib(Body, rz((-0.16, 0.0, 0.86), 16), BIB_BACK, w=0.22, h=0.22)

# ---------------------------------------------------------------- board, rig, weights
HAT_CHAIN, SCARF_CHAIN = fitted_chains('gingerbread')
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, *eyes, Icing[0], Icing[1]):
    rigid(o, 'head')
soft(Body, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.6, 'spine': 1.6, 'chest': 1.6, 'neck': 1.0})
soft(Legs, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.5})
for o in Icing[2:]:
    copy_from(o, Body if 'Wrist' in o.name else Legs)
for o in gum:
    copy_from(o, Body)
for k, side in enumerate(('L', 'R')):
    rigid(feet[k], 'foot.' + side)
copy_from(BackIcing[0], Body)
for o in BackIcing[1:]:
    copy_from(o, Legs)
for o in bib:
    copy_from(o, Body)

parts = [Head, *eyes, *Icing, *BackIcing, Body, Legs, *gum, *feet, *bib]
Ginger = join_parts(parts, Body, 'Gingerbread', Rig)
make_actions(Rig)
export(Ginger, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
