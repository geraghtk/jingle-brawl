"""North Pole Snowboard Cross: the penguin rider, built against its turnaround sheet (yd-3d-review/refs/penguin.png),
on the shared rig (../rider_common.py).

  blender --background --python tools/art/snowcross/v2/rider_penguin.py -- --out penguin.glb [--shots DIR]

From the sheet: one egg from crown to feet, the head nearly as wide as the body and flowing into it; a black cap that
comes down to a point between the eyes, the rest of the face white and running down into a big white belly; round
black eyes with a shine, rosy cheeks, a broad orange wedge of a beak; striped black flippers; a small pointed tail;
orange feet with three round toes; a race bib on the belly as well as the back. Hat, scarf, goggles and board come
from the wardrobe. Materials: team (the bibs), feathers, beak (added), trim (face, belly, the bibs' number), dark
(eyes), blush.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403
import northstar  # noqa: E402
import wardrobe_fit as W  # noqa: E402  (v2's: the fit the wardrobe is worn with)

OUT = os.path.abspath(arg('--out', 'REVIEW/penguin.glb'))
begin({'club_shell': '#ffffff', 'feathers': '#23262e', 'beak': '#ffa41f', 'blush': '#ff9aa2'})

HEAD = (0.23, 0.25, 0.235)          # depth (the face direction), width, height: the old head's size, so the hats fit
TW = TWIST_CHEST
FL = frame_rot(F, L, U)


def tw_rot(t):
    return frame_rot(rz((1, 0, 0), t), rz((0, 1, 0), t), U)


# ---------------------------------------------------------------- head: black, a white face under a black cap
hd = Blob('Head', res=0.0065)
hd.ell(HC, HEAD, FL)
hd.ell(hp(0.0, 0, -0.1), (0.21, 0.25, 0.17), FL)                  # full lower cheeks: the head widens toward the body
Head = hd.mesh('feathers', tris=2600)
fc = Blob('Face', res=0.0055)
fc.ell(hp(0.085, 0, -0.075), (0.18, 0.245, 0.175), FL)            # the white of the lower face, round the sides
for s in (1, -1):
    fc.ell(hp(0.1, s * 0.11, 0.035), (0.15, 0.12, 0.14), FL)        # a lobe round each eye
fc.ell(hp(0.22, 0, 0.13), (0.09, 0.03, 0.1), FL, neg=True)          # the cap's point, down between the eyes
Face = fc.mesh('trim', tris=4200)
# a broad orange wedge of a beak, its upper half over a smaller lower one
b0, bn = cast(Face, hp(0.2, 0, -0.065), F)
bk = Blob('Beak', res=0.0045)
bk.tube([b0 - F * 0.05 + U * 0.014, b0 + F * 0.055 + U * 0.002, b0 + F * 0.14 - U * 0.045],
        [0.105, 0.066, 0.013], density=0.3, flat=U * 0.5)
bk.tube([b0 - F * 0.05 - U * 0.03, b0 + F * 0.035 - U * 0.04, b0 + F * 0.085 - U * 0.048],
        [0.07, 0.045, 0.012], density=0.3, flat=U * 0.5)
Beak = bk.mesh('beak', tris=800)
face = [Beak]
for s_ in (1, -1):
    face += face_eye(Face, hp(0.0, s_ * 0.105, 0.02), F * 0.93 + L * s_ * 0.34 + U * 0.06, w=0.07, h=0.088, white=False,
                     lash=None, look=(0, 0), iris=1.0, shine=(0.016, 0.019), shine2=0.007, tag='L' if s_ > 0 else 'R')
    face.append(cap('Cheek', *cast(Face, hp(0, s_ * 0.165, -0.06), F * 0.82 + L * s_ * 0.55 - U * 0.1), 0.034, 0.024,
                    'blush', e=0.002, rn=0.02))

# ---------------------------------------------------------------- body: an egg, widest low, the belly white
up = Blob('Body', res=0.011)
up.ell(chest(-0.05, 0, 0.74, 14), (0.31, 0.35, 0.38), tw_rot(14))      # the egg
up.ell(chest(-0.03, 0, 1.03), (0.22, 0.27, 0.17), tw_rot(TW))          # up into the neck, as wide as the head
up.ball(V((0.02, 0.0, 1.17)), 0.2)
for s, side in ((1, 'L'), (-1, 'R')):
    up.ball(J['shoulder.' + side] + V((0, 0, -0.04)), 0.08)
Body = up.mesh('club_shell', tris=2800)
lo = Blob('Lower', res=0.011)
lo.ell(rz((0.0, 0, 0.5), 8), (0.32, 0.36, 0.24), tw_rot(8))     # the bottom of the egg, round the thighs
for s, side in ((1, 'L'), (-1, 'R')):
    hip, kn = J['hip.' + side], J['knee.' + side]
    lo.tube([hip, kn], [0.125, 0.092], density=0.3)
Lower = lo.mesh('feathers', tris=1800)
bl = Blob('Belly', res=0.01)
bl.ell(chest(0.05, 0, 0.75, 12), (0.27, 0.3, 0.36), tw_rot(12))
bl.ell(rz((0.09, 0, 0.5), 8), (0.255, 0.33, 0.2), tw_rot(8))
bl.ell(chest(0.07, 0, 1.06), (0.17, 0.21, 0.15), tw_rot(TW))           # up the throat, to meet the face
bl.ell(V((0.075, 0.03, 1.17)), (0.15, 0.17, 0.08), rz((1, 0, 0), 50).to_track_quat('X', 'Z'))
bl.ell(rz((0.13, 0, 0.42), 8), (0.2, 0.17, 0.13), tw_rot(8))           # down between the knees
Belly = bl.mesh('trim', tris=2400)
shins = Blob('Shins', res=0.009)
for side in ('L', 'R'):
    kn, an = J['knee.' + side], J['ankle.' + side]
    shins.tube([kn, an + V((0, 0, 0.02))], [0.085, 0.07], density=0.3)
Shins = shins.mesh('feathers', tris=700)
tl = Blob('Tail', res=0.006)
t0 = rz((-0.3, 0, 0.44), 8)
tl.tube([t0 + V((0.08, 0, 0.07)), t0, t0 + V((-0.09, 0, -0.07)), t0 + V((-0.197, 0, -0.097))], [0.09, 0.075, 0.045, 0.015],
        density=0.25, flat=U * 0.45)
Tail = tl.mesh('feathers', tris=500)

# long flippers: flat blades along the arm bones, broad at the shoulder, a rounded point at the tip
flippers = []
bands = []
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    fb = Blob('Flipper' + side, res=0.0075)
    fb.tube([sh, sh.lerp(el, 0.5), el, wr - U * 0.02, wr + d * 0.164 - U * 0.05], [0.095, 0.096, 0.085, 0.064, 0.02], density=0.25,
            flat=(V((1, 0, 0)) + U * 0.3).normalized() * 0.4)
    flippers.append(fb.mesh('feathers', tris=900))
    _, a, b = axes(d)
    for t, mat, size in [(.22, 'beak', .023), (.47, 'trim', .014)]:
        c = el.lerp(wr, t) - U * (.02 * t)
        pts = []
        for p in ring_pts(c, a, b, .16, .16, 16):
            ok, hit, n, _ = flippers[-1].ray_cast(c, (p-c).normalized())
            if ok:
                pts.append(hit)
        stripe = curve_tube('Flash', pts, size, mat, cyclic=True, res=1, resu=2, tris=200)
        bands.append((stripe, flippers[-1]))

# orange feet: a pad with three round toes
feet = []
for s, side in ((1, 'L'), (-1, 'R')):
    y = J['ankle.' + side].y
    fb = Blob('Foot' + side, res=0.007)
    fb.ell(V((0.03, y, 0.08)), (0.13, 0.085, 0.05))
    for k in (-1, 0, 1):
        fb.tube([V((0.08, y + k * 0.025, 0.075)), V((0.22, y + k * 0.065, 0.06))], [0.042, 0.036], density=0.3,
                flat=U * 0.65)
    fb.ell(V((0.04, y, -0.0)), (0.32, 0.2, 0.06), neg=True)
    feet.append(fb.mesh('beak', tris=800))

# ---------------------------------------------------------------- bibs: on the back (the game's) and on the belly (the sheet's)
bib = make_bib(Body, rz((-0.3, 0.0, 0.86), 16), BIB_BACK, w=0.26, h=0.25)
FRONT = rz((1, 0, 0), 14)
bib += make_bib(Belly, chest(0.33, 0, 0.8, 14), FRONT, w=0.25, h=0.18, ties=False, tag='Front')

# ---------------------------------------------------------------- rig and weights
def copy_from_any(ob, srcs):
    """Each vertex takes the weights of the nearest vertex of any of srcs: a shell laid over several skinned parts
    moves with whichever it lies on, so it never parts from them."""
    pts, ws = [], []
    for src in srcs:
        names = {g.index: g.name for g in src.vertex_groups}
        for v in src.data.vertices:
            pts.append(v.co.copy())
            ws.append({names[g.group]: g.weight for g in v.groups})
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    set_weights(ob, [dict(ws[kd.find(v.co)[1]]) for v in ob.data.vertices])


HAT_CHAIN, SCARF_CHAIN = ([V(p) for p in c] for c in W.chains('penguin'))   # (the bones the wardrobe bends on: v2/wardrobe_fit.py)
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, Face, *face):
    rigid(o, 'head')
soft(Body, ['hips', 'spine', 'chest', 'neck'], falloff={'neck': 0.8})
soft(Lower, ['hips', 'thigh.L', 'thigh.R', 'spine'], falloff={'hips': 1.6, 'spine': 1.2})
soft(Shins, ['shin.L', 'shin.R', 'thigh.L', 'thigh.R'], falloff={'thigh.L': 0.6, 'thigh.R': 0.6})
copy_from(Tail, Lower)
copy_from_any(Belly, [Body, Lower])
for k, side in enumerate(('L', 'R')):
    soft(flippers[k], ['chest', 'upperarm.' + side, 'forearm.' + side, 'hand.' + side], falloff={'chest': 0.5})
    rigid(feet[k], 'foot.' + side)
for o in bib:
    copy_from_any(o, [Body, Lower]) if 'Front' in o.name else copy_from(o, Body)

for stripe, src in bands:
    copy_from(stripe, src)
club = northstar.trim_kit(Body, "penguin")
parts = [*club, *(b for b, _ in bands), Head, Face, *face, Body, Lower, Belly, Shins, Tail, *flippers, *feet, *bib]
Penguin = join_parts(parts, Body, 'Penguin', Rig)
northstar.bake(Penguin, "penguin")
make_actions(Rig, "penguin")
export(Penguin, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
