"""North Pole Snowboard Cross: the penguin rider, on the shared rig (rider_common.py).

  blender --background --python tools/art/snowcross/rider_penguin.py -- [--out ...penguin.glb] [--shots DIR]

A round dark body with a white belly and face, flippers held out for balance (skinned to the arm bones, so they bend),
an orange beak and webbed feet, a tail. Hats, scarves, goggles and boards come from the wardrobe. Materials: team (the
bib), feathers and beak (added), trim (belly, face, the bib's number), dark, blush,
accent.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403

OUT = out_path('penguin')
begin({'feathers': '#27304a', 'beak': '#ff9922'})

HEAD = (0.23, 0.245, 0.24)
TW = TWIST_CHEST


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


# ---------------------------------------------------------------- head: dark, a white face, an orange beak
hd = Blob('Head', res=0.008)
hd.ell(HC, HEAD, frame_rot(F, L, U))
hd.ell(hp(0.03, 0, -0.1), (0.19, 0.22, 0.16), frame_rot(F, L, U))
Head = hd.mesh('feathers', tris=2000)
fc = Blob('Face', res=0.007)
fc.ell(hp(0.075, 0, -0.04), (0.19, 0.2, 0.19), frame_rot(F, L, U))
for s in (1, -1):
    fc.ell(hp(0.1, s * 0.09, 0.02), (0.15, 0.1, 0.12), frame_rot(F, L, U))    # the two lobes round the eyes
Face = fc.mesh('trim', tris=1200)
# a big beak, closed in a smile (upper and lower halves), big round eyes with a shine, rosy cheeks
b0, bn = cast(Face, hp(0.2, 0, -0.06), F)
bk = Blob('Beak', res=0.0045)
bk.tube([b0 - F * 0.05 + U * 0.005, b0 + F * 0.07 + U * 0.0, b0 + F * 0.16 - U * 0.02], [0.072, 0.05, 0.014], density=0.3,
        flat=U * 0.62)
bk.tube([b0 - F * 0.05 - U * 0.022, b0 + F * 0.05 - U * 0.032, b0 + F * 0.1 - U * 0.04], [0.055, 0.036, 0.012], density=0.3,
        flat=U * 0.6)
Beak = bk.mesh('beak', tris=700)
tg = Blob('Tongue', res=0.004)
tg.ell(b0 + F * 0.035 - U * 0.035, (0.04, 0.03, 0.014), frame_rot(F, L, U))
bpy.data.objects.remove(tg.ob)
eyes = [Beak]
for s_ in (1, -1):
    eyes += face_eye(Face, hp(0.0, s_ * 0.08, 0.0), F * 0.95 + L * s_ * 0.27 + U * 0.04, w=0.075, h=0.092, white=False,
                     lash=None, look=(0, 0), iris=1.0, tag='L' if s_ > 0 else 'R')
    eyes.append(cap('Cheek', *cast(Face, hp(0, s_ * 0.12, -0.03), F * 0.92 + L * s_ * 0.4 - U * 0.08), 0.026, 0.018, 'blush', e=0.002,
                    rn=0.02))
# ---------------------------------------------------------------- body: an egg, the belly white, a skirt over the knees
up = Blob('Body', res=0.011)
up.ell(chest(-0.06, 0, 0.8, 14), (0.28, 0.3, 0.36), tw_rot(14))
up.ell(chest(-0.03, 0, 1.03), (0.18, 0.22, 0.12), tw_rot(TW))
for s, side in ((1, 'L'), (-1, 'R')):
    up.ball(J['shoulder.' + side] + V((0, 0, -0.03)), 0.085)
Body = up.mesh('feathers', tris=2600)
lo = Blob('Lower', res=0.011)
lo.ell(rz((-0.02, 0, 0.5), 8), (0.27, 0.3, 0.2), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn = J['hip.' + side], J['knee.' + side]
    lo.tube([hip, kn], [0.11, 0.09], density=0.3)              # (thin: the knees stay inside the belly)
Lower = lo.mesh('feathers', tris=1800)
bl = Blob('Belly', res=0.01)
bl.ell(chest(0.03, 0, 0.78, 12), (0.25, 0.25, 0.35), tw_rot(12))
bl.ell(rz((0.06, 0, 0.5), 8), (0.24, 0.25, 0.17), tw_rot(8))
Belly = bl.mesh('trim', tris=1900)
shins = Blob('Shins', res=0.009)
for side in ('L', 'R'):
    kn, an = J['knee.' + side], J['ankle.' + side]
    shins.tube([kn, an + V((0, 0, 0.01))], [0.085, 0.065], density=0.3)
Shins = shins.mesh('feathers', tris=700)
tl = Blob('Tail', res=0.006)
t0 = rz((-0.3, 0, 0.42), 8)
tl.tube([t0 + V((0.08, 0, 0.08)), t0, t0 + V((-0.1, 0, -0.07)), t0 + V((-0.16, 0, -0.12))], [0.09, 0.08, 0.05, 0.02],
        density=0.25, flat=U * 0.45)                    # a tail that shows from behind: a broad, flat wedge
Tail = tl.mesh('feathers', tris=500)

# flippers held out for balance: flat blades along the arm bones
flippers = []
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    fb = Blob('Flipper' + side, res=0.0075)
    fb.tube([sh, sh.lerp(el, 0.5), el, wr, wr + d * 0.13], [0.085, 0.08, 0.072, 0.055, 0.016], density=0.25,
            flat=(V((1, 0, 0)) + U * 0.4).normalized() * 0.42)
    flippers.append(fb.mesh('feathers', tris=900))

# webbed orange feet
feet = []
for s, side in ((1, 'L'), (-1, 'R')):
    y = J['ankle.' + side].y
    fb = Blob('Foot' + side, res=0.0075)
    fb.ell(V((0.02, y, 0.085)), (0.12, 0.08, 0.05))
    for k in (-1, 0, 1):
        fb.tube([V((0.06, y + k * 0.02, 0.08)), V((0.2, y + k * 0.06, 0.075))], [0.04, 0.03], density=0.3, flat=U * 0.6)
    fb.ell(V((0.04, y, -0.0)), (0.3, 0.2, 0.06), neg=True)
    feet.append(fb.mesh('beak', tris=700))

# ---------------------------------------------------------------- scarf and bib
bib = make_bib(Body, rz((-0.3, 0.0, 0.86), 16), BIB_BACK, w=0.26, h=0.25)

# ---------------------------------------------------------------- board, rig, weights
HAT_CHAIN, SCARF_CHAIN = fitted_chains('penguin')
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, Face, *eyes):
    rigid(o, 'head')
soft(Body, ['hips', 'spine', 'chest', 'neck'], falloff={'neck': 0.8})
soft(Lower, ['hips', 'thigh.L', 'thigh.R', 'spine'], falloff={'hips': 1.6, 'spine': 1.2})
soft(Belly, ['hips', 'spine', 'chest', 'thigh.L', 'thigh.R'], falloff={'hips': 1.6, 'spine': 1.4, 'chest': 1.4})
soft(Shins, ['shin.L', 'shin.R', 'thigh.L', 'thigh.R'], falloff={'thigh.L': 0.6, 'thigh.R': 0.6})
copy_from(Tail, Lower)
for k, side in enumerate(('L', 'R')):
    soft(flippers[k], ['chest', 'upperarm.' + side, 'forearm.' + side, 'hand.' + side], falloff={'chest': 0.5})
    rigid(feet[k], 'foot.' + side)
for o in bib:
    copy_from(o, Body)

parts = [Head, Face, *eyes, Body, Lower, Belly, Shins, Tail, *flippers, *feet, *bib]
Penguin = join_parts(parts, Body, 'Penguin', Rig)
make_actions(Rig)
export(Penguin, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
