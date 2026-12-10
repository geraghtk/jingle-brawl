"""North Pole Snowboard Cross: the polar bear rider (the body; hats, scarves, goggles and boards are in the wardrobe),
on the shared rig (rider_common.py).

  blender --background --python tools/art/snowcross/rider_polar_bear.py -- [--out ...polar_bear.glb] [--shots DIR]

A bear, not a man in a white suit: a big round head with a short muzzle that shows in profile, large round ears set
wide, a thick neck, a barrel body with a low belly, short thick legs, big paws with dark pads, a round tail; warm
off-white fur with a greyer belly. Materials: fur and belly (added), skin (inside the ears), dark, trim, blush, team
(the bib).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403

OUT = out_path('polar_bear')
begin({'fur': '#eee3d0', 'belly': '#d8cdbb', 'skin': '#e9b3aa'})

HEAD = (0.28, 0.3, 0.27)                 # depth (the face direction), width, height
TW = TWIST_CHEST


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


# ---------------------------------------------------------------- head: big and round, a short muzzle, ears set wide
hd = Blob('Head', res=0.0085)
hd.ell(HC, HEAD, frame_rot(F, L, U))
hd.ell(hp(0.06, 0, -0.09), (0.22, 0.27, 0.18), frame_rot(F, L, U))              # full cheeks
hd.ell(hp(0.235, 0, -0.085), (0.115, 0.13, 0.095), frame_rot(F, L, U))          # the muzzle, standing out in profile
hd.ball(V((0.02, 0.0, 1.13)), 0.13)                                              # a thick neck
EARS = [hp(-0.03, s * 0.3, 0.15) for s in (1, -1)]
for s, e in zip((1, -1), EARS):
    hd.ell(e, (0.05, 0.095, 0.09), frame_rot(F, L, U))                           # large round ears
Head = hd.mesh('fur', tris=2800)
inner = Blob('EarIn', res=0.006)
for s, e in zip((1, -1), EARS):
    inner.ell(e + F * 0.025 + L * s * 0.01, (0.03, 0.06, 0.056), frame_rot(F, L, U))
EarIn = inner.mesh('skin', tris=300)
# the face: a big dark nose with a shine at the end of the muzzle, a closed smile, round dark eyes, pale cheeks
face = []
np_, nn = cast(Head, hp(0.25, 0, -0.06), F * 0.9 + U * 0.35)
face.append(cap('Nose', np_, nn, 0.06, 0.042, 'dark', e=0.022, rn=0.035, tris=400))
sp, sn = cast(face[-1], np_ + U * 0.012 - L * 0.014 - nn * 0.05, nn)
face.append(cap('NoseShine', sp, sn, 0.016, 0.011, 'trim', e=0.003, rn=0.012, tris=100))
face += face_mouth(Head, hp(0.15, 0.01, -0.165), F, width=0.09, smile=3.4, open_h=0.006, teeth=False, tongue=False)
for s in (1, -1):
    face += face_eye(Head, hp(0.0, s * 0.105, 0.0), F * 0.95 + L * s * 0.33 + U * 0.02, w=0.072, h=0.084, white=False,
                     lash=None, look=(0, 0), iris=1.0, shine=(0.02, 0.022), shine2=0.009, tag='L' if s > 0 else 'R')
    face.append(cap('Cheek', *cast(Head, hp(0, s * 0.16, -0.09), F * 0.8 + L * s * 0.6), 0.028, 0.02, 'blush', e=0.002,
                    rn=0.02))

# ---------------------------------------------------------------- body: a barrel with a low belly, thick arms, big paws
top = Blob('BodyTop', res=0.011)
top.ell(chest(-0.04, 0, 0.72, 10), (0.29, 0.31, 0.26), tw_rot(10))              # the barrel, low
top.ell(chest(-0.02, 0, 0.96), (0.23, 0.28, 0.16), tw_rot(TW))                   # the chest
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    top.ball(sh, 0.125)
    top.tube([sh, el, wr], [0.11, 0.1, 0.092], density=0.3)
BodyTop = top.mesh('fur', tris=3600)
bp = Blob('Belly', res=0.01)
bp.ell(chest(0.06, 0, 0.72, 10), (0.25, 0.25, 0.22), tw_rot(10))                 # (only the front shows: a greyer belly)
Belly = bp.mesh('belly', tris=1200)
legs = Blob('BodyLegs', res=0.011)
legs.ell(rz((-0.06, 0, 0.58), 8), (0.19, 0.24, 0.14), tw_rot(8))
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn, an = J['hip.' + side], J['knee.' + side], J['ankle.' + side]
    legs.tube([hip, hip.lerp(kn, 0.5), kn], [0.158, 0.15, 0.136], density=0.3)      # short thick thighs
    legs.tube([kn, an + V((0, 0, 0.03))], [0.132, 0.122], density=0.3)
    legs.ball(kn + V((0.04, 0, 0.015)), 0.085)                                       # the knee
Legs = legs.mesh('fur', tris=2800)
tail = Blob('Tail', res=0.007)
tc = rz((-0.33, 0.0, 0.62), 8)
tail.ball(tc, 0.075)
tail.ball(tc + V((-0.02, 0, 0.02)), 0.05)
Tail = tail.mesh('fur', tris=400)

# big paws: round mitts with a thumb and dark pads; feet with toes, dark toe pads and claws
paws = []
for s, side in ((1, 'L'), (-1, 'R')):
    el, wr = J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    sa = d.cross(U).normalized()
    n = sa.cross(d).normalized()
    pb = Blob('Paw' + side, res=0.0075)
    c = wr + d * 0.085
    pb.ell(c, (0.11, 0.1, 0.075), frame_rot(d, sa, n))
    pb.tube([c - d * 0.02 + sa * (-s) * 0.065, c + (d * 0.5 + sa * (-s) * 0.6).normalized() * 0.11], [0.04, 0.034], density=0.3)
    paw = pb.mesh('fur', tris=800)
    paws.append(paw)
    q, qn = cast(paw, c, -n)
    paws.append(cap('Pad', q, qn, 0.05, 0.045, 'dark', e=0.004, rn=0.02, side=d, tris=150))
feet = []
for s, side in ((1, 'L'), (-1, 'R')):
    y = J['ankle.' + side].y
    fb = Blob('Foot' + side, res=0.0085)
    fb.ell(V((0.04, y, 0.105)), (0.19, 0.115, 0.08))
    fb.ell(V((-0.02, y, 0.18)), (0.11, 0.11, 0.1))
    for k in (-1, 0, 1):
        fb.ball(V((0.2, y + k * 0.055, 0.1)), 0.045)            # toes
    fb.ell(V((0.04, y, -0.01)), (0.3, 0.2, 0.06), neg=True)
    foot = fb.mesh('fur', tris=900)
    feet.append(foot)
    for k in (-1, 0, 1):
        q, qn = cast(foot, V((0.2, y + k * 0.055, 0.1)), V((1, 0, 0.3)))
        feet.append(cap('ToePad', q, qn, 0.022, 0.02, 'dark', e=0.004, rn=0.015, tris=80))

# ---------------------------------------------------------------- the bib
bib = make_bib(BodyTop, rz((-0.3, 0.0, 0.86), 16), BIB_BACK, w=0.28, h=0.27)

# ---------------------------------------------------------------- rig and weights
HAT_CHAIN, SCARF_CHAIN = fitted_chains('polar_bear')
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, EarIn, *face):
    rigid(o, 'head')
soft(BodyTop, ['hips', 'spine', 'chest', 'neck', 'upperarm.L', 'forearm.L', 'upperarm.R', 'forearm.R'],
     falloff={'hips': 1.8, 'spine': 1.8, 'chest': 1.8, 'neck': 1.0})
copy_from(Belly, BodyTop)
soft(Legs, ['hips', 'thigh.L', 'shin.L', 'thigh.R', 'shin.R'], falloff={'hips': 1.4})
copy_from(Tail, Legs)
for k, side in enumerate(('L', 'R')):
    rigid(paws[2 * k], 'hand.' + side)
    rigid(paws[2 * k + 1], 'hand.' + side)
for o in feet:
    rigid(o, 'foot.' + ('L' if o.data.vertices[0].co.y > 0 else 'R'))
for o in bib:
    copy_from(o, BodyTop)

parts = [Head, EarIn, *face, BodyTop, Belly, Legs, Tail, *paws, *feet, *bib]
Bear = join_parts(parts, BodyTop, 'PolarBear', Rig)
make_actions(Rig)
export(Bear, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
