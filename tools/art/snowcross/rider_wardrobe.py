"""North Pole Snowboard Cross: the shared wardrobe, one file of hats, scarves, goggles and boards that any rider wears.

  blender --background --python tools/art/snowcross/rider_wardrobe.py -- [--out web/public/art/snowcross/wardrobe.glb]

Writes wardrobe.glb (the rider rig `Rig`, the same bones and rest pose as every character, and each piece as its own
skinned object, authored on the elf) and wardrobe.json (how each piece fits each character: wardrobe_fit.py).
Every hat and every board top is `team`, every scarf `jacket`; details in trim, dark and accent.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rider_common import *  # noqa: E402,F401,F403
import wardrobe_fit as W  # noqa: E402

OUT = out_path('wardrobe')
JSON = OUT[:-4] + '.json'
begin()

# ---------------------------------------------------------------- a stand-in head to fit things to (the elf's, with hair)
hd = Blob('HeadProbe', res=0.01)
hd.ell(HC, (HEAD_R[0], HEAD_R[1], HEAD_R[2]), frame_rot(F, L, U))
hd.ell(hp(0.07, 0, -0.10), (0.17, 0.21, 0.15), frame_rot(F, L, U))
for s in (1, -1):
    hd.ball(hp(0.13, s * 0.13, -0.1), 0.088)
Probe = hd.mesh('skin', tris=None, smooth=0)
HAIR = 0.016                                          # the elf's hair stands this far off his scalp
pieces = {}                                           # name -> (parts, weigh(parts))


def piece(name, parts, weigh):
    pieces[name] = (parts, weigh)


def rigid_all(bone):
    def w(parts):
        for o in parts:
            rigid(o, bone)
    return w


# ================================================================ hats
# a bobble beanie, the cuff a little high so goggles on the forehead show beneath it
R8 = Matrix.Rotation(math.radians(-8), 3, L)
parts, at_cuff, pomc, _ = make_beanie(HC + R8 @ (U * 0.15), 0.215, 0.228, 0.2, R8, pom_r=0.078, tag='_pom')
piece('hat_pom', parts, rigid_all('head'))

# the elf's floppy hat: a fluffy fur brim, a cone with a fold that flops back, a pom (it bends on hat1..hat3)
def brim_at(a, o=0.0, du=0.0):
    off = F * (math.cos(a) * (BRIM_RING[0] + o)) + L * (math.sin(a) * (BRIM_RING[1] + o))
    return HC + HAT_TILT @ (off + U * (BRIM_U + du))


def fur_ring(name, r_ball=0.06, fluff=0.03, n=30, o=0.0):
    b = Blob(name, res=0.009)
    for i in range(n):
        a = 2 * math.pi * i / n
        j = math.sin(i * 2.7) * 0.5 + math.sin(i * 1.3 + 1) * 0.5
        b.ball(brim_at(a, o, 0.015 * math.sin(i * 1.9)), r_ball + 0.008 * j)
        b.ball(brim_at(a + 0.1, o + 0.045 + 0.008 * j, 0.01 * math.cos(i * 2.3)), fluff)
    return b.mesh('trim', tris=1500)


def floppy(name, pts, radii, fold=True, tris=1900):
    b = Blob(name, res=0.009)
    b.tube(pts, radii, density=0.25)
    if fold:
        fp = BRIM_C + U * 0.30 + HAT_BACK * 0.12
        b.ball(fp - HAT_BACK * 0.08 + U * 0.07, 0.05, neg=True)
        b.ball(fp + U * 0.07, 0.07)
    return b.mesh('team', tris=tris)


brim = fur_ring('ElfBrim')
cone = floppy('ElfCone', [BRIM_C, BRIM_C + U * 0.17, BRIM_C + U * 0.29 + HAT_BACK * 0.07, BRIM_C + U * 0.33 + HAT_BACK * 0.22,
                          BRIM_C + U * 0.26 + HAT_BACK * 0.37, BRIM_C + U * 0.13 + HAT_BACK * 0.46],
              [0.205, 0.17, 0.125, 0.088, 0.064, 0.045])
pom = fluff_ball('ElfPom', HAT_POM, 0.07, tris=700)


def weigh_floppy(parts):
    b, c, p = parts
    rigid(b, 'head')
    chain(c, ['head', 'hat1', 'hat2', 'hat3'], [BRIM_C - U * 0.1] + HAT_CHAIN_REF)
    rigid(p, 'hat3')


piece('hat_elf', [brim, cone, pom], weigh_floppy)

# Santa's hat: a fatter fur roll, a shorter cone that droops down the back, a big pom (it bends on hat1..hat3 too)
sbrim = fur_ring('SantaBrim', r_ball=0.072, fluff=0.034, n=32, o=0.012)
spom_c = BRIM_C + U * 0.02 + HAT_BACK * 0.42
scone = floppy('SantaCone', [BRIM_C, BRIM_C + U * 0.16, BRIM_C + U * 0.25 + HAT_BACK * 0.1, BRIM_C + U * 0.22 + HAT_BACK * 0.27,
                             BRIM_C + U * 0.1 + HAT_BACK * 0.38, spom_c + U * 0.03], [0.215, 0.18, 0.135, 0.095, 0.065, 0.05],
               fold=False, tris=1700)
spom = fluff_ball('SantaPom', spom_c, 0.085, tris=800)
piece('hat_santa', [sbrim, scone, spom], weigh_floppy)

# the top hat: a crown, a brim and a band
RH = Matrix.Rotation(math.radians(-8), 3, L) @ Matrix.Rotation(math.radians(5), 3, F)
th_base = HC + RH @ (U * 0.235)


def hat_cyl(name, r, h, z0, mat, bevel=0.01, seg=32):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r * 1.04, depth=h)
    bmesh.ops.translate(bm, vec=(0, 0, z0 + h / 2), verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    ob.data.transform(Matrix.Translation(th_base) @ RH.to_4x4())
    bv = ob.modifiers.new('bev', 'BEVEL')
    bv.width = bevel
    bv.segments = 3
    return finish(ob, mat, smooth=0, sharp=50)


piece('hat_tophat', [hat_cyl('TopBrim', 0.235, 0.026, 0.0, 'team', bevel=0.01), hat_cyl('TopCrown', 0.15, 0.29, 0.01, 'team', bevel=0.015),
                     hat_cyl('TopBand', 0.155, 0.06, 0.024, 'dark', bevel=0.006)], rigid_all('head'))

# earmuffs: a band over the top of the head and two fluffy muffs over the ears
band_pts = []
for k in range(13):
    a = math.radians(-82 + 164 * k / 12)
    band_pts.append(HC - F * 0.03 + L * (math.sin(a) * (HEAD_R[1] + HAIR + 0.016)) + U * (math.cos(a) * (HEAD_R[2] + HAIR + 0.016)))
band = curve_tube('MuffBand', band_pts, 0.012, 'team', extrude=0.016, res=2, resu=4, tris=500)
muffs = []
for s in (1, -1):
    c = HC - F * 0.03 + L * s * (HEAD_R[1] + 0.035) - U * 0.01
    cup = Blob('MuffCup', res=0.007)
    cup.ell(c + L * s * 0.02, (0.075, 0.035, 0.08), frame_rot(F, L, U))
    muffs.append(cup.mesh('team', tris=500))
    muffs.append(fluff_ball('MuffFluff', c - L * s * 0.005, 0.068, tris=700))
piece('hat_earmuffs', [band, *muffs], rigid_all('head'))

# a rounded snow helmet: a hard shell with a raised front edge, a rim, vents and a stripe
bm = bmesh.new()
NA, NE = 40, 12
rows = []
for e in range(NE):
    row = []
    for i in range(NA):
        th = 2 * math.pi * i / NA
        front = max(0.0, min(1.0, (math.cos(th) + 0.35) / 1.35)) ** 0.8   # 1 at the face, 0 at the back
        phi0 = math.radians(-20 + 66 * front)
        phi = phi0 + (math.radians(90) - phi0) * e / NE
        rr = (1.0 + 0.04 * front)
        p = HC + F * (math.cos(phi) * math.cos(th) * (HEAD_R[0] + HAIR + 0.03) * rr) \
            + L * (math.cos(phi) * math.sin(th) * (HEAD_R[1] + HAIR + 0.03)) + U * (math.sin(phi) * (HEAD_R[2] + HAIR + 0.03) + 0.01)
        row.append(bm.verts.new(p))
    rows.append(row)
top = bm.verts.new(HC + U * (HEAD_R[2] + HAIR + 0.04))
for e in range(NE - 1):
    for i in range(NA):
        bm.faces.new((rows[e][i], rows[e][(i + 1) % NA], rows[e + 1][(i + 1) % NA], rows[e + 1][i]))
for i in range(NA):
    bm.faces.new((rows[-1][i], rows[-1][(i + 1) % NA], top))
me = bpy.data.meshes.new('Helmet')
bm.to_mesh(me)
bm.free()
shell = link(bpy.data.objects.new('Helmet', me))
so = shell.modifiers.new('thick', 'SOLIDIFY')
so.thickness = 0.02
so.offset = -1
sub = shell.modifiers.new('sub', 'SUBSURF')
sub.levels = 1
finish(shell, 'team', tris=1600, smooth=0)
rim_pts = []
for i in range(NA):
    th = 2 * math.pi * i / NA
    front = max(0.0, min(1.0, (math.cos(th) + 0.35) / 1.35)) ** 0.8
    phi0 = math.radians(-20 + 66 * front)
    rim_pts.append(HC + F * (math.cos(phi0) * math.cos(th) * (HEAD_R[0] + HAIR + 0.03) * (1 + 0.04 * front))
                   + L * (math.cos(phi0) * math.sin(th) * (HEAD_R[1] + HAIR + 0.03)) + U * (math.sin(phi0) * (HEAD_R[2] + HAIR + 0.03) + 0.01))
rim = curve_tube('HelmetRim', rim_pts, 0.014, 'dark', res=2, cyclic=True, resu=2, tris=700)
stripe = []
for k in range(9):
    a = math.radians(55 + 110 * k / 8)
    stripe.append(HC + F * (math.cos(a) * (HEAD_R[0] + HAIR + 0.048)) + U * (math.sin(a) * (HEAD_R[2] + HAIR + 0.045) + 0.01))
ridge = curve_tube('HelmetStripe', stripe, 0.01, 'accent', extrude=0.022, res=2, resu=3, tris=400)
vents = []
for s in (1, -1):
    for k in range(2):
        a = math.radians(55 + 25 * k)
        p = HC + F * (math.cos(a) * 0.0 + 0.02 - 0.09 * k) + L * s * 0.09 + U * (HEAD_R[2] + HAIR + 0.035 - 0.02 * k)
        ok, q, n, _ = shell.ray_cast(p + U * 0.3 + L * s * 0.1, -(U * 0.3 + L * s * 0.1).normalized())
        if ok:
            vents.append(cap('Vent', q, n, 0.05, 0.016, 'dark', e=0.006, rn=0.02, side=F, tris=120))
piece('hat_helmet', [shell, rim, ridge, *vents], rigid_all('head'))

# ================================================================ scarves (all in the rider's colour: `jacket`)
w, t, sh, T0, chain_pts = make_scarf('jacket', stripe='trim', tag='_striped')


def weigh_scarf(parts):
    w_, t_, s_ = parts[:3]
    rigid(w_, 'chest')
    rigid(s_, 'chest')
    chain(t_, ['chest', 'scarf1', 'scarf2', 'scarf3'], [T0 + V((0.05, 0.05, 0))] + SCARF_CHAIN_REF)
    for o in parts[3:]:
        rigid(o, 'chest')


piece('scarf_striped', [w, t, sh], weigh_scarf)
w, t, sh, _, _ = make_scarf('jacket', stripe=None, r=0.064, tag='_plain')
piece('scarf_plain', [w, t, sh], weigh_scarf)

# the bandana: a neckerchief round the neck, a triangle over the chest, a knot behind with two short ends, dots
bw = Blob('BandanaWrap', res=0.008)
for i in range(20):
    a = 2 * math.pi * i / 20
    bw.ball(chest(0.03 + 0.122 * math.cos(a), 0.132 * math.sin(a), 1.13 + 0.012 * math.cos(a)), 0.042)
wrap = bw.mesh('jacket', tris=700)
fwd = chest(1, 0, 0) - chest(0, 0, 0)
side = chest(0, 1, 0) - chest(0, 0, 0)
bm = bmesh.new()
N = 8
grid = {}
for i in range(N + 1):
    for j in range(N + 1 - i):
        # a triangle: across the chest (j), down to the point (i)
        u_ = (j - (N - i) / 2) / N
        d = i / N
        p = chest(0.03, 0, 1.11) + side * (u_ * 0.3) - U * (d * 0.2) + fwd * (0.21 + 0.05 * d - 0.06 * abs(u_) - 0.03 * (1 - d))
        grid[(i, j)] = bm.verts.new(p)
for i in range(N):
    for j in range(N - i):
        bm.faces.new((grid[(i, j)], grid[(i, j + 1)], grid[(i + 1, j)]))
        if j < N - i - 1:
            bm.faces.new((grid[(i, j + 1)], grid[(i + 1, j + 1)], grid[(i + 1, j)]))
me = bpy.data.meshes.new('BandanaFront')
bm.to_mesh(me)
bm.free()
tri = link(bpy.data.objects.new('BandanaFront', me))
so = tri.modifiers.new('thick', 'SOLIDIFY')
so.thickness = 0.012
sub = tri.modifiers.new('sub', 'SUBSURF')
sub.levels = 1
finish(tri, 'jacket', tris=600, smooth=0)
dots = []
for (u_, d) in ((-0.06, 0.15), (0.06, 0.15), (0.0, 0.42), (-0.03, 0.68), (0.03, 0.68)):
    p0 = chest(0.03, 0, 1.11) + side * (u_ * 0.3) - U * (d * 0.2) + fwd * 0.4
    ok, q, n, _ = tri.ray_cast(p0, -fwd)
    if ok:
        dots.append(cap('Dot', q, n, 0.016, 0.016, 'trim', e=0.004, rn=0.012, tris=80))
knot = Blob('BandanaKnot', res=0.006)
kp = chest(-0.1, 0, 1.12)
knot.ball(kp, 0.035)
for s in (1, -1):
    knot.tube([kp, kp + side * s * 0.05 - U * 0.06 - fwd * 0.03, kp + side * s * 0.07 - U * 0.11 - fwd * 0.04], [0.025, 0.02, 0.01],
              density=0.3, flat=fwd * 0.4)
piece('scarf_bandana', [wrap, tri, knot.mesh('jacket', tris=400), *dots], rigid_all('chest'))

# ================================================================ goggles
# classic: worn up on the forehead (under a hat's brim, on the hair when bare-headed)
G_U = 0.125
kf = math.sqrt(1 - (G_U / HEAD_R[2]) ** 2)
at_fh = ring_at(HC + U * G_U, HEAD_R[0] * kf + HAIR, HEAD_R[1] * kf + HAIR)
piece('goggles_classic', make_goggles(at_fh, A=40, H=0.042, DU=-0.01, O=0.042, strap_o=0.014, tag='_classic'), rigid_all('head'))
# visor: one wide lens worn down over the eyes
at_eye = ring_at(HC + U * -0.02, HEAD_R[0] + 0.012, HEAD_R[1] + 0.005)
piece('goggles_visor', make_goggles(at_eye, A=62, H=0.06, DU=0.0, O=0.04, strap=(64, 296), strap_o=0.01, tag='_visor'),
      rigid_all('head'))
# party goggles: two star frames round the eyes, a bridge, arms back to the ears
stars, star_c = [], []
for s in (1, -1):
    ok, p, n, _ = Probe.ray_cast(hp(0, s * 0.1, -0.02) + (F * 0.95 + L * s * 0.31).normalized() * 1.0,
                                 -(F * 0.95 + L * s * 0.31).normalized())
    side_, up_ = surface_frame(n)
    c = p + n * 0.03
    star_c.append((c, side_, up_, n))
    pts = []
    for k in range(10):
        a = math.pi / 2 + 2 * math.pi * k / 10
        r = 0.075 if k % 2 == 0 else 0.038
        pts.append(c + side_ * (math.cos(a) * r) + up_ * (math.sin(a) * r))
    stars.append(curve_tube('Star', pts, 0.012, 'team', res=2, cyclic=True, resu=2, tris=500))
(cl, sl, ul, nl), (cr, sr, ur, nr) = star_c
stars.append(curve_tube('StarBridge', [cl + ul * 0.01 - sl * 0.03, (cl + cr) / 2 + F * 0.03 + U * 0.012, cr + ur * 0.01 - sr * 0.03 * -1],
                        0.01, 'team', res=2, resu=4, tris=150))
for s, (c, sd, ud, nn) in zip((1, -1), star_c):
    ear = hp(-0.04, s * (HEAD_R[1] + HAIR + 0.005), 0.02)
    stars.append(curve_tube('StarArm', [c + L * s * 0.07, c + L * s * 0.1 - F * 0.08, ear], 0.008, 'dark', res=1, resu=4,
                            tris=120))
piece('goggles_star', stars, rigid_all('head'))

# ================================================================ boards (the same 2.04 m twin tip and bindings)
def top_z(y, tips):
    t = max(-1.0, min(1.0, y / (BOARD_L / 2)))
    hw, lift, thick = board_section(t, tips)
    return lift + thick + 0.0015, hw


def inlay(name, outline, mat, tips):
    """A flat shape lying on the board's top (outline: (across, along) points in order)."""
    bm = bmesh.new()
    vs = []
    for x, y in outline:
        z, hw = top_z(y, tips)
        x = max(-hw * 0.93, min(hw * 0.93, x))
        vs.append(bm.verts.new((x, y, z)))
    f = bm.faces.new(vs)
    bmesh.ops.triangulate(bm, faces=[f], quad_method='BEAUTY', ngon_method='BEAUTY')
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    finish(ob, mat, smooth=0)
    for p in ob.data.polygons:
        p.use_smooth = False
    return ob


def star_outline(cx, cy, R, r_in=0.45, n=5):
    return [(cx + math.sin(math.pi * k / n) * (R if k % 2 == 0 else R * r_in),
             cy + math.cos(math.pi * k / n) * (R if k % 2 == 0 else R * r_in)) for k in range(2 * n)]


def smooth_loop(pts, n=6):
    P = [V((x, y, 0)) for x, y in pts]
    out = []
    for i in range(len(P)):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % len(P)], P[(i + 2) % len(P)]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            out.append((q.x, q.y))
    return out


FLAMES = [(-0.21, -0.73), (-0.205, -0.55), (-0.17, -0.38), (-0.15, -0.16), (-0.11, -0.36), (-0.07, -0.42), (-0.035, -0.2),
          (0.0, 0.06), (0.03, -0.18), (0.06, -0.4), (0.095, -0.34), (0.13, -0.12), (0.16, -0.36), (0.2, -0.55), (0.21, -0.73)]


def board_piece(name, graphic, tips, extras):
    b = build_board(graphic=graphic, tips=tips, name=name)
    b = build_bindings_into(b)
    shapes = extras(tips)
    select_only(b)
    for o in shapes:
        o.select_set(True)
    bpy.ops.object.join()
    b.name = name
    b.data.name = name
    return b


boards = {}
boards['board_stripe'] = board_piece('BoardStripe', 'stripe', (2.4, 2.4), lambda tips: [])
boards['board_plain'] = board_piece('BoardPlain', 'plain', (2.4, 2.4), lambda tips: [])
boards['board_flame'] = board_piece(
    'BoardFlame', 'plain', (6.0, 2.4),                  # a squared-off (squash) tail
    lambda tips: [inlay('Flame', smooth_loop(FLAMES), 'accent', tips),
                  inlay('FlameIn', smooth_loop([(x * 0.6, -0.73 + (y + 0.73) * 0.6) for x, y in FLAMES]), 'trim', tips)])
boards['board_star'] = board_piece(
    'BoardStar', 'plain', (1.7, 1.7),                   # pointier nose and tail
    lambda tips: [inlay('BigStar', star_outline(0, 0, 0.2), 'accent', tips),
                  inlay('StarA', star_outline(0.02, 0.56, 0.085), 'trim', tips),
                  inlay('StarB', star_outline(-0.02, -0.56, 0.085), 'trim', tips)])
for nm, b in boards.items():
    piece(nm, [b], rigid_all('board'))

# ================================================================ rig, weights, one skinned object per piece
bpy.data.objects.remove(Probe)
Rig = build_rig(HAT_CHAIN_REF, SCARF_CHAIN_REF, None)
objs = []
for name, (parts, weigh) in pieces.items():
    weigh(parts)
    objs.append(join_parts(parts, parts[0], name, Rig))
print('PIECES', [o.name for o in objs])
for o in objs:
    print('PIECE', o.name, sum(len(p.vertices) - 2 for p in o.data.polygons), [m.name for m in o.data.materials])
export(objs[0], None, Rig, OUT, keep=objs[1:], animations=False)

# ================================================================ the fit, for the game
doc = {
    'version': 1,
    'axes': 'glTF / three.js: x toward the toes, y up, z back up the hill (the rider travels toward -z); metres',
    'maths': ('For a worn piece on a character: P = the rest position of the slot bone (fitBones) in the rig\'s space, '
              'i.e. the translation of the inverse of that bone\'s inverse bind matrix in the CHARACTER\'s skin. '
              'M = T(P + offset) * S(scale) * T(-P): scale about P, then move by offset. Apply M to the piece\'s '
              'geometry (positions; normals by the inverse transpose) in its bind space, then bind the piece to the '
              'character\'s skeleton by bone name, with the character\'s inverse bind matrices. A piece in overrides '
              'uses its own entry instead of the slot\'s. Boards are not fitted (bind them as they are).'),
    'fitBones': W.FIT_BONES,
    'pieces': W.PIECES,
    'fit': W.FIT,
    'overrides': W.OVERRIDES,
    'defaults': W.DEFAULTS,
}
with open(JSON, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(doc, f, indent=2)
print('WROTE', JSON)
