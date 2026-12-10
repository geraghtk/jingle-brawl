"""North Pole Snowboard Cross: the snowman rider, on the shared rig (rider_common.py).

  blender --background --python tools/art/snowcross/rider_snowman.py -- [--out ...snowman.glb] [--shots DIR]

Three snowballs: the bottom one sits on the bindings and is skinned to the hips and the legs, so it squashes and leans
when he crouches, grabs and skids; the middle one follows the spine. Sturdy branch arms with twig fingers, a carrot
nose, coal eyes, smile and buttons, clean snow feet in the bindings, a small bib high on the middle ball. Hats, scarves,
goggles and boards come from the wardrobe. Materials: snow (added: the cooler lower balls), trim (the whiter head, the
bib's digit), carrot (added), hair (the branches: brown wood), dark, blush, team (the bib).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403

OUT = out_path('snowman')
begin({'snow': '#dce7f4', 'carrot': '#ff8a24', 'hair': '#7a5232'})   # (the head is trim: whiter than the cooler body)
HR = 0.225                                    # head radius


def lumpy(b, c, r, seed):
    """A hand-rolled snowball: a ball with a few soft lumps."""
    b.ball(c, r * 0.97)
    for i in range(8):
        a = seed + i * 2.1
        d = V((math.cos(a) * math.sin(a * 0.7 + 1), math.sin(a) * math.sin(a * 0.7 + 1), math.cos(a * 0.7 + 1)))
        b.ball(c + d * r * (0.55 + 0.06 * math.sin(i * 1.7)), r * (0.4 + 0.07 * math.cos(i * 2.3)))


# ---------------------------------------------------------------- head
hd = Blob('Head', res=0.008)
lumpy(hd, HC + V((0, 0, -0.02)), HR, 0.3)
hd.ball(V((0.02, 0.0, 1.13)), 0.13)                       # a snowy neck down into the middle ball
Head = hd.mesh('trim', tris=1800)
c0, n0 = cast(Head, HC, F + U * -0.05)
cr = Blob('Carrot', res=0.0045)
cr.tube([c0 - n0 * 0.04, c0 + n0 * 0.08 - U * 0.012, c0 + n0 * 0.17 - U * 0.03, c0 + n0 * 0.25 - U * 0.035],
        [0.05, 0.038, 0.022, 0.007], density=0.3)
Carrot = cr.mesh('carrot', tris=600)
# coal: big round eyes with a shine, a smile of five chunky lumps; rosy cheeks
Coal = []
for s in (1, -1):
    p, n = cast(Head, HC, F * 0.9 + L * s * 0.42 + U * 0.32)
    eye = cap('CoalEye', p, n, 0.04, 0.046, 'dark', e=0.014, rn=0.03, tris=300)
    Coal.append(eye)
    side, up = surface_frame(n)
    sp, sn = cast(eye, p + up * 0.016 - side * s * 0.01 - n * 0.05, n)
    Coal.append(cap('Shine', sp, sn, 0.013, 0.014, 'trim', e=0.003, rn=0.012, tris=100))
    Coal.append(cap('Cheek', *cast(Head, HC, F * 0.8 + L * s * 0.75 - U * 0.25), 0.03, 0.022, 'blush', e=0.002, rn=0.015))
for k in range(5):
    t = (k - 2) / 2
    p, n = cast(Head, HC, F * 0.9 + L * t * 0.46 + U * (-0.44 + 0.2 * t * t))
    Coal.append(cap('CoalLump', p, n, 0.021, 0.021, 'dark', e=0.012, rn=0.02, tris=120))

# ---------------------------------------------------------------- the body: two more balls, snowy feet in the bindings
mid = Blob('Middle', res=0.011)
MID_C = chest(-0.03, 0, 0.86, 14)
lumpy(mid, MID_C, 0.255, 1.1)
Middle = mid.mesh('snow', tris=2400)
bot = Blob('Bottom', res=0.012)
BOT_C = rz((-0.03, 0, 0.37), 8)
lumpy(bot, BOT_C, 0.315, 2.3)
Bottom = bot.mesh('snow', tris=2800)
feet = []
for side in ('L', 'R'):
    y = J['ankle.' + side].y
    fb = Blob('Foot' + side, res=0.009)
    fb.ell(V((0.035, y, 0.11)), (0.185, 0.12, 0.09))         # a clean round snow foot, over the bindings' straps
    fb.ell(V((-0.0, y, 0.19)), (0.13, 0.12, 0.1))
    fb.ell(V((0.04, y, -0.01)), (0.3, 0.2, 0.065), neg=True)
    feet.append(fb.mesh('snow', tris=800))
buttons = Blob('Buttons', res=0.005)
for z, k in ((0.95, 1.0), (0.84, 1.05), (0.72, 1.0)):
    p, n = cast(Middle, rz(V((-0.03, 0, z)), 14), rz(V((1, 0, 0)), 18))
    buttons.ell(p, (0.03 * k, 0.03 * k, 0.03 * k))
p, n = cast(Bottom, rz(V((-0.03, 0, 0.5)), 10), rz(V((1, 0, 0.3)), 12))
buttons.ball(p, 0.03)
Buttons = buttons.mesh('dark', tris=400, smooth=0)

# ---------------------------------------------------------------- stick arms with twig fingers
sticks, twigs = [], []
for s, side in ((1, 'L'), (-1, 'R')):
    sh, el, wr = J['shoulder.' + side], J['elbow.' + side], J['wrist.' + side]
    d = (wr - el).normalized()
    a_ = d.cross(U).normalized()
    root = sh.lerp(MID_C, 0.35)
    # a sturdy branch with a kink, a side twig, and three twig fingers
    sticks.append(curve_tube('Stick' + side, [root, sh.lerp(el, 0.5) + U * 0.02, el, el.lerp(wr, 0.5) - U * 0.012, wr + d * 0.04],
                             0.033, 'hair', res=2, resu=4, taper=[1.15, 1.0, 0.9, 0.8, 0.7], tris=700))
    twig = sh.lerp(el, 0.6)
    tw_pts = [twig, twig + (d + U * 1.1).normalized() * 0.07, twig + (d * 1.2 + U * 1.2).normalized() * 0.12]
    twigs.append(curve_tube('Twig' + side, tw_pts, 0.018, 'hair', res=2, resu=3, taper=[1, 0.75, 0.4], tris=160))
    h0 = wr + d * 0.04
    for k, spread in enumerate((-0.75, 0.0, 0.8)):
        tip = h0 + (d + a_ * spread * 0.85 + U * (0.3 if k == 1 else 0.06)).normalized() * 0.12
        twigs.append(curve_tube('Finger' + side, [h0, h0.lerp(tip, 0.5) + U * 0.01, tip], 0.016, 'hair', res=2, resu=3,
                                taper=[1, 0.8, 0.45], tris=140))

# ---------------------------------------------------------------- scarf and bib
# a small bib, high on the middle ball (a team-coloured panel and a white digit: it reads as worn, not as a lump)
bib = make_bib(Middle, rz((-0.27, 0.0, 0.95), 16), BIB_BACK, w=0.2, h=0.17)

# ---------------------------------------------------------------- board, rig, weights
HAT_CHAIN, SCARF_CHAIN = fitted_chains('snowman')
Rig = build_rig(HAT_CHAIN, SCARF_CHAIN, None)
for o in (Head, Carrot, *Coal):
    rigid(o, 'head')
soft(Middle, ['hips', 'spine', 'chest'], falloff={'spine': 1.4, 'chest': 1.2})
soft(Bottom, ['hips', 'thigh.L', 'thigh.R', 'shin.L', 'shin.R'], falloff={'hips': 1.5}, power=4)
copy_from(Buttons, Middle)
for k, side in enumerate(('L', 'R')):
    rigid(feet[k], 'foot.' + side)
    soft(sticks[k], ['chest', 'upperarm.' + side, 'forearm.' + side], falloff={'chest': 0.4})
for o in twigs:
    side = 'L' if o.data.vertices[0].co.y > 0 else 'R'
    nm = o.name
    rigid(o, ('hand.' if nm.startswith('Finger') else 'upperarm.') + side)
for o in bib:
    copy_from(o, Middle)

parts = [Head, Carrot, *Coal, Middle, Bottom, *feet, Buttons, *sticks, *twigs, *bib]
Snowman = join_parts(parts, Middle, 'Snowman', Rig)
make_actions(Rig)
export(Snowman, None, Rig, OUT)
if SHOTS:
    shots(OUT, SHOTS)
