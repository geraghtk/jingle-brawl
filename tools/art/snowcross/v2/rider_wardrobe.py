"""North Pole Snowboard Cross, v2: the shared wardrobe, rebuilt against its reference sheets
(C:/Users/Kevin/Art/yd-3d-review/wardrobe-refs/picked/<piece>.png), one file of hats, scarves, goggles and boards that
any v2 rider wears.

  blender --background --python tools/art/snowcross/v2/rider_wardrobe.py -- [--out FILE.glb] [--probe ELF.glb]

Writes wardrobe.glb (the rider rig `Rig`, the same bones and rest pose as every v2 rider, and each piece as its own
skinned object, authored on the v2 elf) and wardrobe.json (how each piece fits each rider: v2/wardrobe_fit.py).
The default output is the review folder, never web/public.

The hats are fitted to the elf's real head: the script reads the v2 elf (--probe) and sizes every cuff, dome and
shell from the points of his head and hair (his ears left out), so a beanie sits snug on him and the fit numbers carry
it to the others.

The sheets, piece by piece (red on a sheet is the team colour):
  hat_pom        a knitted beanie: a ribbed dome, a thick ribbed turned-up cuff, a big yarn pom
  hat_elf        a pointed knit beanie: a pine cuff, cream and honey stripes and a gold pom
  hat_santa      a thick white fur band, a soft red cone drooping back, a white fur pom
  hat_tophat     a flared top hat: a wide brim, a crown that pinches in at a team-coloured band and flares to a puffy top,
                 a holly sprig on the band
  hat_earmuffs   a thin black band over the head with a padded sleeve on top, fluffy round muffs on hard cups
  hat_helmet     a rounded skate helmet: a smooth shell with a lip over the brow, vents, a dark liner, chin straps
  scarf_*        a chunky knitted scarf (striped red and white, or plain), a fat roll round the neck, a tail with
                 tassels; the bandana: a rolled collar, a soft triangle on the chest, a knot behind with two ends
  goggles_*      classic: wide ski goggles, white frame, blue lens, worn up on the hat; visor: one wide amber lens over
                 the eyes, buttons on a red strap; star: two round white frames, dark lenses with a gold star each
  board_*        the same 2.04 m twin tip and bindings, its top in the team colour: diagonal white stripes, gold
                 flame wisps, white stars, or plain

Materials, by name (the game colours by name):
  team          every hat's knit, cone or shell, the goggle straps, the board tops (the side's colour)
  scarf_main    a scarf's knit (red on the sheets) and the bandana
  scarf_stripe  a striped scarf's stripes (white on the sheets)
  trim          white: fur, goggle frames, board stripes and stars; dark: bands, liners, bindings, star lenses
  lens          the classic goggles' blue lens;  lens_amber: the visor's;  accent: the gold stars and flames
  holly, berry  the top hat's sprig;  strap: the helmet's chin straps
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from rider_common import *  # noqa: E402,F401,F403
import wardrobe_fit as W  # noqa: E402  (v2's: HERE is first on the path)

REVIEW = r'C:\Users\Kevin\Art\yd-3d-review'
OUT = os.path.abspath(arg('--out', os.path.join(REVIEW, 'wardrobe', 'wardrobe.glb')))
assert os.path.normpath(os.path.join(REPO, 'web')) not in os.path.normpath(OUT), 'v2 never writes into web/'
JSON = OUT[:-4] + '.json'
PROBE = arg('--probe', os.path.join(REVIEW, 'elf', 'elf.glb'))
begin({'team': '#d8262e', 'scarf_main': '#d8262e', 'scarf_stripe': '#f4f6fb', 'lens': '#3f9fe6',
       'lens_amber': '#ff8a1c', 'holly': '#2f8f3f', 'berry': '#d42a2a', 'strap': '#7c2a24', 'accent': '#f5b21e'})
TAU = 2 * math.pi
pieces = {}                                           # name -> (parts, weigh(parts))


def piece(name, parts, weigh):
    pieces[name] = (parts, weigh)


def rigid_all(bone):
    def w(parts):
        for o in parts:
            rigid(o, bone)
    return w


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


# ================================================================ mesh helpers
def surface(name, rows, mats=('team',), face_mat=None, loop=False, pole0=None, pole1=None, closed=False, out_from=None):
    """Quads between rows of points (each row a closed ring of the same length). loop: the last row joins the first
    (a torus). pole0 / pole1: close the first / last row on a point. closed: the result is watertight (normals are
    recalculated); otherwise out_from, a function of a face's centre giving a point inside, turns them outward."""
    bm = bmesh.new()
    R = [[bm.verts.new(V(p)) for p in row] for row in rows]
    n = len(rows[0])
    for i in range(len(R) if loop else len(R) - 1):
        a, b = R[i], R[(i + 1) % len(R)]
        for j in range(n):
            f = bm.faces.new((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]))
            f.material_index = face_mat(i, j) if face_mat else 0
    for pole, row, i in ((pole0, R[0], 0), (pole1, R[-1], len(R) - 1)):
        if pole is not None:
            v = bm.verts.new(V(pole))
            for j in range(n):
                f = bm.faces.new((row[j], row[(j + 1) % n], v))
                f.material_index = face_mat(min(i, len(R) - 2), j) if face_mat else 0
    bm.normal_update()
    if closed:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    elif out_from is not None:
        s = sum((f.calc_center_median() - out_from(f.calc_center_median())).dot(f.normal) for f in bm.faces)
        if s < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
    return to_object(name, bm, mats)


def to_object(name, bm, mats):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(bpy.data.objects.new(name, me))
    for m in mats:
        me.materials.append(MATS[m])
    for p in me.polygons:
        p.use_smooth = True
    return ob


def ptf(pts, up):
    """Frames along a path by parallel transport: (tangent, normal, binormal) per point; normal starts toward up."""
    n = len(pts)
    T = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    N = (up - T[0] * up.dot(T[0])).normalized()
    out = []
    for i in range(n):
        if i:
            q = T[i - 1].rotation_difference(T[i])
            N = (q @ N)
            N = (N - T[i] * N.dot(T[i])).normalized()
        out.append((T[i], N, T[i].cross(N).normalized()))
    return out


def sweep(name, pts, section, mats=('team',), face_mat=None, up=None, caps=True, frames=None):
    """A tube along pts: section(s, i) gives the cross-section at path fraction s as (a, b) offsets along the normal
    and the binormal (the same count every time). Capped flat at both ends."""
    up = up or U
    frames = frames or ptf(pts, up)
    n = len(pts)
    rows = []
    for i, (p, (t, nn, bb)) in enumerate(zip(pts, frames)):
        rows.append([p + nn * a + bb * b for a, b in section(i / (n - 1), i)])
    return surface(name, rows, mats, face_mat, pole0=pts[0] - frames[0][0] * 0.002 if caps else None,
                   pole1=pts[-1] + frames[-1][0] * 0.002 if caps else None, closed=caps)


def ellipse_section(ra, rb, m=8, ribs=0, amp=0.0, rot=0.0):
    def sec(s, i):
        out = []
        for k in range(m):
            a = TAU * k / m + rot
            rr = 1 + (amp * math.cos(ribs * a) if ribs else 0)
            out.append((math.cos(a) * ra * rr, math.sin(a) * rb * rr))
        return out
    return sec


def dense(pts, n=6):
    return catmull([V(p) for p in pts], n)


def blob_ball(name, c, r, mat, tufts=48, tuft_r=0.34, seed=1.0, tris=700, res=0.006):
    """A yarn pom: a ball crowded with short tufts, so it reads lumpy and soft."""
    b = Blob(name, res=res)
    b.ball(c, r * 0.82)
    for i in range(tufts):
        z = 1 - 2 * (i + 0.5) / tufts
        rr = math.sqrt(1 - z * z)
        a = i * 2.39996 + seed
        d = V((math.cos(a) * rr, math.sin(a) * rr, z))
        j = 0.5 + 0.5 * math.sin(i * 7.31 + seed * 3)
        b.ball(c + d * (r * (0.74 + 0.1 * j)), r * tuft_r * (0.85 + 0.3 * j))
    return b.mesh(mat, tris=tris, smooth=1)


# ================================================================ the elf's head, as points in the hat's frame
HO, HU, HF, HL = V(W.HAT_O), V(W.HAT_U), V(W.HAT_F), V(W.HAT_L)


def hat_pt(th, r, h):
    return HO + (HF * math.cos(th) + HL * math.sin(th)) * r + HU * h


def hat_dir(th):
    return HF * math.cos(th) + HL * math.sin(th)


def head_points():
    """The v2 elf's head and hair (weighted wholly to the head bone, ears and face left out) in the hat's frame:
    (theta, r, h) and the same points in the head's frame (f, l, u)."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=PROBE)
    new = [o for o in bpy.data.objects if o not in before]
    pts = []
    for o in new:
        if o.type != 'MESH':
            continue
        gi = o.vertex_groups.get('head')
        if gi is None:
            continue
        M = o.matrix_world
        for v in o.data.vertices:
            w = next((g.weight for g in v.groups if g.group == gi.index), 0.0)
            if w > 0.99:
                pts.append(M @ v.co)
    for o in new:
        bpy.data.objects.remove(o)
    hat, head = [], []
    for p in pts:
        d = p - HO
        x, y, h = d.dot(HF), d.dot(HL), d.dot(HU)
        r = math.hypot(x, y)
        q = p - HC
        f, l, u = q.dot(F), q.dot(L), q.dot(U)
        if math.hypot(f, l) > 0.3:                    # (the ears)
            continue
        hat.append((math.atan2(y, x), r, h))
        head.append((f, l, u))
    print('PROBE', len(hat), 'points from', PROBE)
    return hat, head


CLOUD, CLOUD_HEAD = head_points()
NB = 72


def radius_table(h0, h1, cloud=CLOUD):
    """Per bin of angle round the hat's axis: the furthest point of the head between heights h0 and h1, spread to the
    neighbouring bins and smoothed (a ring at that radius plus a gap clears the head)."""
    raw = [0.0] * NB
    for th, r, h in cloud:
        if h0 <= h <= h1:
            b = int(((th % TAU) / TAU) * NB) % NB
            raw[b] = max(raw[b], r)
    for k in range(NB):                              # (an empty bin: its neighbours)
        if raw[k] == 0:
            raw[k] = max(raw[(k - 1) % NB], raw[(k + 1) % NB])
    mx = [max(raw[(k + d) % NB] for d in (-2, -1, 0, 1, 2)) for k in range(NB)]
    sm = [sum(mx[(k + d) % NB] for d in range(-3, 4)) / 7 for k in range(NB)]
    return sm


def rfun(table):
    def r(th):
        x = ((th % TAU) / TAU) * NB - 0.5
        k = int(math.floor(x))
        t = x - k
        return table[k % NB] * (1 - t) + table[(k + 1) % NB] * t
    return r


def clear_of_head(rad_at, h_lo, h_hi, margin=0.008):
    """How far a surface (rad_at(theta, h)) falls short of clearing the head by margin, at worst (<= 0: clear)."""
    worst = -1.0
    for th, r, h in CLOUD:
        if h_lo <= h <= h_hi:
            worst = max(worst, r + margin - rad_at(th, h))
    return worst


# the cuff's ring: the head between the cuff's bottom and its top, a gap of 5 mm
CUFF_H, CUFF_T, CUFF_GAP = 0.112, 0.05, 0.005
R_CUFF = rfun(radius_table(-0.01, CUFF_H + 0.02))


def r_in(th):
    return R_CUFF(th) + CUFF_GAP


def rib(th, ribs):
    """A knit rib's profile round the hat, sampled three times a rib: a rounded ridge and a narrow groove."""
    c = math.cos(ribs * th)
    return 0.5 + 0.5 * math.copysign(abs(c) ** 0.6, c)


def cuff(name, mat='team', h=CUFF_H, T=CUFF_T, ribs=23, nsec=8, amp=0.017, fur=False, na=None):
    """A thick turned-up knitted cuff (ribbed up and down its outside), or a fur band (fur=True: lumpy, not ribbed)."""
    na = na or ribs * 3
    rows = []
    for k in range(nsec):
        ph = TAU * (k + 0.5) / nsec
        c, s = math.cos(ph), math.sin(ph)
        e = 2 / 3.4
        dr = T / 2 + T / 2 * math.copysign(abs(c) ** e, c)
        hh = h / 2 + h / 2 * math.copysign(abs(s) ** e, s)
        w = max(0.0, c) ** 0.6                       # the ribs show on the outside face
        row = []
        for j in range(na):
            th = TAU * j / na
            barrel = 0.007 * math.sin(math.pi * hh / h) * (dr / T)
            if fur:
                bump = 0.0045 * (1 + 0.6 * math.sin(th * 23 + hh * 90) * math.sin(th * 17 - hh * 70) + 0.4 * math.sin(th * 41 + ph * 3))
                rr = r_in(th) + dr + barrel + bump * w
            else:
                rr = r_in(th) + dr - amp + barrel + amp * rib(th + math.pi / ribs, ribs) * w
            row.append(hat_pt(th, rr, hh))
        rows.append(row)
    return surface(name, rows, (mat,), loop=True, closed=True)


def cuff_outer(th, hh=CUFF_H * 0.5):
    """The cuff's outside at angle th (no ribs): where things worn over it rest."""
    return r_in(th) + CUFF_T + 0.006 * math.sin(math.pi * hh / CUFF_H)


# ================================================================ hats
# ---- the bobble beanie: a ribbed dome rising out of the cuff, a big yarn pom
DOME_H0, DOME_TOP = 0.07, 0.4


def dome_r(th, h, top=DOME_TOP, p=2.6):
    t = max(0.0, min(1.0, (h - DOME_H0) / (top - DOME_H0)))
    return (r_in(th) + 0.01) * (1 - t ** p) ** (1 / p) * (1 + 0.025 * math.sin(math.pi * min(1.0, t * 1.4)))


def knit_dome(name, ribs=18, ne=10, amp=0.019):
    na = ribs * 3
    rows = []
    for e in range(ne):
        t = e / ne
        h = DOME_H0 + (DOME_TOP - DOME_H0) * t
        row = []
        for j in range(na):
            th = TAU * j / na
            k = (1 - t ** 1.6)
            row.append(hat_pt(th, dome_r(th, h) - amp * 0.5 * k + amp * rib(th, ribs) * k, h))
        rows.append(row)
    return surface(name, rows, ('team',), pole1=HO + HU * DOME_TOP, out_from=lambda c: HO + HU * DOME_H0)


print('CLEAR dome', round(clear_of_head(dome_r, CUFF_H, 0.5), 4))
POM_R = 0.095
pom_c = HO + HU * (DOME_TOP + POM_R * 0.62)
piece('hat_pom', [cuff('PomCuff'), knit_dome('PomDome'), blob_ball('PomPom', pom_c, POM_R, 'team', tufts=60, tris=850)],
      rigid_all('head'))

# ---- the elf's pointed knit beanie: the ribbed cuff, a tall smooth cone bending back, a small pom; it bends on hat1..3
CONE_R0 = 0.02


def cone_axis(t):
    return V(W.hat_axis(t))


def cone_prof(t):
    """A bell: full shoulders over the cuff, then a long narrowing point."""
    return (1 - t) ** 1.7 * (1 + 1.5 * t * (1 - t))


def frames_on(axis, ts, up_hint):
    out = []
    for t in ts:
        a, b = axis(max(0.0, t - 0.01)), axis(min(1.0, t + 0.01))
        T = (b - a).normalized()
        e1 = (up_hint - T * up_hint.dot(T)).normalized()
        e2 = T.cross(e1).normalized()
        out.append((axis(t), T, e1, e2))
    return out


def cone(name, axis, prof, r_base, mat='team', ne=20, na=40, tip_r=0.016, wrinkle=0.0):
    """A soft cone along axis(t): its section the head's shape at the base, round toward the tip."""
    rows = []
    ts = [e / (ne - 1) for e in range(ne)]
    rmean = sum(r_base(TAU * j / na) for j in range(na)) / na
    for (c, T, e1, e2), t in zip(frames_on(axis, ts, HF), ts):
        row = []
        k = smoothstep(0.0, 0.6, t)
        for j in range(na):
            th = TAU * j / na
            base = r_base(th) * (1 - k) + rmean * k
            r = max(tip_r, base * prof(t))
            r *= 1 + wrinkle * t * (math.sin(3 * th + 1.3) * 0.6 + math.sin(5 * th + t * 6) * 0.4)
            row.append(c + (e1 * math.cos(th) + e2 * math.sin(th)) * r)
        rows.append(row)
    tip = axis(1.0) + frames_on(axis, [1.0], HF)[0][1] * tip_r
    if name == 'ElfCone':
        return surface(name, rows, (mat, 'oat', 'honey'), lambda i, j: 1 if i in [5, 10] else 2 if i == 6 else 0, pole1=tip, out_from=lambda p: axis(0.5))
    if name == 'SantaCone':
        return surface(name, rows, (mat, 'trim'), lambda i, j: int((j + i) % 10 < 3), pole1=tip, out_from=lambda p: axis(0.5))
    return surface(name, rows, (mat,), pole1=tip, out_from=lambda p: axis(0.5))


def elf_r_base(th):
    return r_in(th) + 0.012


elf_cone = cone('ElfCone', cone_axis, cone_prof, elf_r_base, ne=17, na=36)
etip = cone_axis(1.0)
elf_pom = blob_ball('ElfPom', etip + (etip - cone_axis(0.96)).normalized() * 0.05, 0.081, 'honey', tufts=44, tris=900)
HAT_CHAIN = [V(p) for p in W.HAT_CHAIN]


def weigh_pointed(parts):
    cf, cn, pm = parts
    rigid(cf, 'head')
    chain(cn, ['head', 'hat1', 'hat2', 'hat3'], [HO] + HAT_CHAIN)
    rigid(pm, 'hat3')


piece('hat_elf', [cuff('ElfCuff', mat='pine'), elf_cone, elf_pom], weigh_pointed)

# ---- Santa's hat: a thick fur band, a soft red cone drooping back, a fur pom
SANTA_BK = V(W.HAT_BK)


def santa_axis(t):
    return HO + HU * (0.06 + 0.42 * t - 0.1 * t ** 3) + SANTA_BK * (0.22 * t ** 2.1)


def santa_prof(t):
    """Full width up through the fur band, then a soft taper to the tip."""
    q = max(0.0, t - 0.14) / 0.86
    return (1 - q) ** 1.2 * (1 + 0.45 * q * (1 - q))


def santa_r_base(th):
    return r_in(th) + 0.022


s_cone = cone('SantaCone', santa_axis, santa_prof, santa_r_base, ne=15, na=36, tip_r=0.02, wrinkle=0.05)
stip = santa_axis(1.0)
s_pom = blob_ball('SantaPom', stip + (stip - santa_axis(0.95)).normalized() * 0.055, 0.082, 'trim', tufts=56, tuft_r=0.3,
                  tris=1000)
piece('hat_santa', [cuff('SantaFur', mat='trim', h=0.165, T=0.042, nsec=8, na=56, fur=True), s_cone, s_pom],
      weigh_pointed)

# ---- the top hat: a wide brim, a crown pinched in at a black band and flaring to a puffy top, holly on the band
TOP_B = 0.1                                          # its base, up the hat's axis (it sits higher than a beanie)
R_TOPB = rfun(radius_table(TOP_B - 0.01, TOP_B + 0.05))


def top_base(th):
    return R_TOPB(th) + 0.006


TOP_PROF = [(0.0, 1.0), (0.05, 0.985), (0.11, 0.9), (0.15, 0.87), (0.2, 0.88), (0.25, 0.97), (0.3, 1.1), (0.335, 1.16),
            (0.36, 1.12), (0.372, 0.98), (0.38, 0.75)]


def top_k(h):
    P = TOP_PROF
    if h <= P[0][0]:
        return P[0][1]
    for (h0, k0), (h1, k1) in zip(P, P[1:]):
        if h <= h1:
            t = (h - h0) / (h1 - h0)
            t = t * t * (3 - 2 * t)
            return k0 + (k1 - k0) * t
    return P[-1][1]


def top_crown():
    rows = []
    hs = [0.0, 0.025, 0.05, 0.08, 0.11, 0.135, 0.16, 0.19, 0.22, 0.25, 0.28, 0.305, 0.325, 0.343, 0.358, 0.368, 0.376]
    for h in hs:
        rows.append([hat_pt(TAU * j / 36, top_base(TAU * j / 36) * top_k(h), TOP_B + h) for j in range(36)])
    return surface('TopCrown', rows, ('indigo','honey'), lambda i, j: int(i == 7), pole1=HO + HU * (TOP_B + 0.388), out_from=lambda c: HO + HU * (TOP_B + 0.15))


def top_brim():
    rows = []
    sec = []
    for k in range(8):                               # a flat ring, its outer edge rolled up a little
        ph = TAU * k / 8
        c, s = math.cos(ph), math.sin(ph)
        x = 0.5 + 0.5 * math.copysign(abs(c) ** 0.5, c)        # 0 inner .. 1 outer
        sec.append((x, 0.012 * math.copysign(abs(s) ** 0.6, s)))
    for x, z in sec:
        row = []
        for j in range(36):
            th = TAU * j / 36
            r0 = top_base(th) * 0.97
            r = r0 + x * (top_base(th) * 0.42)
            row.append(hat_pt(th, r, TOP_B + 0.004 + z + 0.022 * x ** 3))
        rows.append(row)
    return surface('TopBrim', rows, ('indigo',), loop=True, closed=True)


def top_band():
    rows = []
    for k in range(6):
        ph = TAU * k / 6
        c, s = math.cos(ph), math.sin(ph)
        dr = 0.006 + 0.006 * math.copysign(abs(c) ** 0.5, c)
        hh = 0.13 + 0.032 * math.copysign(abs(s) ** 0.4, s)
        rows.append([hat_pt(TAU * j / 36, top_base(TAU * j / 36) * top_k(hh) + dr, TOP_B + hh) for j in range(36)])
    return surface('TopBand', rows, ('team',), loop=True, closed=True)


def leaf(name, c, along, out, length=0.085, width=0.04):
    """A holly leaf: a pointed oval with three spikes a side, lying on the surface (normal out), slightly cupped."""
    side = out.cross(along).normalized()
    pts = []
    n = 14
    for k in range(n):
        t = k / (n - 1)
        w = width / 2 * math.sin(math.pi * t) ** 0.8
        spike = 0.006 * (1 if (k % 4 == 2) else 0)
        pts.append((t, w + spike))
    outline = [c + along * (t - 0.5) * length + side * w for t, w in pts] + \
              [c + along * (t - 0.5) * length - side * w for t, w in reversed(pts[1:-1])]
    bm = bmesh.new()
    vs = [bm.verts.new(p + out * (0.006 * (1 - ((p - c).dot(side) / (width / 2)) ** 2))) for p in outline]
    f = bm.faces.new(vs)
    bmesh.ops.triangulate(bm, faces=[f])
    ob = to_object(name, bm, ('holly',))
    so = ob.modifiers.new('thick', 'SOLIDIFY')
    so.thickness = 0.006
    so.offset = 0
    return finish(ob, 'holly', smooth=0)


def holly(th):
    hb = 0.131
    r = top_base(th) * top_k(hb) + 0.012
    c = hat_pt(th, r, TOP_B + hb)
    out = hat_dir(th)
    tang = (HF * -math.sin(th) + HL * math.cos(th))
    parts = [leaf('HollyA', c + tang * 0.035 + HU * 0.012, (tang + HU * 0.45).normalized(), out),
             leaf('HollyB', c - tang * 0.03 + HU * 0.018, (-tang + HU * 0.6).normalized(), out)]
    bb = Blob('Berries', res=0.004)
    for d in (V((0, 0, 0)), tang * 0.022 - HU * 0.008, -tang * 0.012 - HU * 0.02):
        bb.ball(c + d + out * 0.008, 0.016)
    parts.append(bb.mesh('berry', tris=260, smooth=0))
    return parts


piece('hat_tophat', [top_crown(), top_brim(), top_band(), *holly(math.radians(-28))], rigid_all('head'))

# ---- earmuffs: a thin black band over the crown with a padded sleeve, round fluffy muffs on hard cups
MUFF_F, MUFF_U = -0.035, -0.015                      # where a muff sits on the side of the head (head frame)


def head_reach(direction, cone_deg=7, origin=None):
    """How far from origin (default the head's centre) the head reaches along direction: the furthest point of the
    head within a small cone round it."""
    d = direction.normalized()
    d = V((d.dot(F), d.dot(L), d.dot(U)))           # (the cloud is in the head's frame: f, l, u)
    o = V((0, 0, 0)) if origin is None else V(((origin - HC).dot(F), (origin - HC).dot(L), (origin - HC).dot(U)))
    best = 0.0
    cosc = math.cos(math.radians(cone_deg))
    for f, l, u in CLOUD_HEAD:
        p = V((f, l, u)) - o
        n = p.length
        if n > 1e-6 and p.dot(d) / n > cosc:
            best = max(best, n)
    return best


def smooth_list(vals, k=2, it=2, keep_ends=True):
    for _ in range(it):
        out = []
        for i in range(len(vals)):
            lo, hi = max(0, i - k), min(len(vals), i + k + 1)
            acc = vals[lo] * 0
            for v in vals[lo:hi]:
                acc = acc + v
            out.append(acc / (hi - lo))
        if keep_ends:
            out[0], out[-1] = vals[0], vals[-1]
        vals = out
    return vals


MUFF_O = HC + F * MUFF_F


def band_pts(off=0.012, n=17, a0=-74, a1=74):
    rs, ds = [], []
    for k in range(n):
        a = math.radians(a0 + (a1 - a0) * k / (n - 1))
        d = L * math.sin(a) + U * math.cos(a)
        ds.append(d)
        rs.append(head_reach(d, origin=MUFF_O) + off)
    rs = smooth_list(rs, 1, 2, keep_ends=False)
    return [MUFF_O + d * r for d, r in zip(ds, rs)]


band = sweep('MuffBand', dense(band_pts(0.02), 2), ellipse_section(0.009, 0.011, m=6), ('dark',), up=F)
pad = sweep('MuffPad', dense(band_pts(0.03, 17)[4:13], 2), ellipse_section(0.017, 0.032, m=8), ('team',), up=F)
muffs = []
for s in (1, -1):
    side_r = head_reach(L * s + U * MUFF_U * 2, cone_deg=12)
    c = HC + F * MUFF_F + U * MUFF_U + L * s * (side_r + 0.006)
    out = L * s
    # the cup: a hard rounded shell on the outside
    cup = Blob('MuffCup', res=0.0055)
    cup.ell(c + out * 0.048, (0.078, 0.04, 0.088), frame_rot(F, out, U))
    muffs.append(cup.mesh('team', tris=500, smooth=1))
    # the fluffy ring against the head, with a hollow in the middle
    fl = Blob('MuffFluff', res=0.0055)
    for k in range(28):
        a = TAU * k / 28
        j = 0.5 + 0.5 * math.sin(k * 2.3)
        p = c + out * 0.022 + F * (math.cos(a) * 0.058) + U * (math.sin(a) * 0.066)
        fl.ball(p, 0.033 + 0.007 * j)
    fl.ball(c + out * 0.008, 0.034, neg=True)
    muffs.append(fl.mesh('oat', tris=900, smooth=1))
piece('hat_earmuffs', [band, pad, *muffs], rigid_all('head'))

# ---- the helmet: a smooth shell, its lip over the brow, sides dropping over the temples, vents, liner, chin straps
HEL_DH = 0.01
HEL_C = HO + HU * HEL_DH


def helmet_radii():
    """An ellipsoid round HEL_C that holds the whole head above the rim with 8 mm to spare."""
    a, b, c = 0.25, 0.265, 0.27
    k = 0.0
    for th, r, h in CLOUD:
        hh = h - HEL_DH
        if hh < -0.02:
            continue
        x, y = math.cos(th) * r, math.sin(th) * r
        k = max(k, math.sqrt((x / a) ** 2 + (y / b) ** 2 + (hh / c) ** 2))
    return a * k + 0.008, b * k + 0.008, c * k + 0.008


HA, HB, HCc = helmet_radii()
print('HELMET radii', round(HA, 3), round(HB, 3), round(HCc, 3))
HEL_T = 0.022


def hel_rim(th):
    """The rim's elevation (radians) at angle th: high at the brow, low at the sides and back."""
    front = max(0.0, math.cos(th)) ** 1.4
    return math.radians(-20 + 42 * front)


def hel_pt(th, el, off=0.0):
    x = math.cos(el) * math.cos(th) * (HA + off)
    y = math.cos(el) * math.sin(th) * (HB + off)
    z = math.sin(el) * (HCc + off)
    return HEL_C + HF * x + HL * y + HU * z


def helmet_shell():
    NA_, NE_ = 40, 10
    outer, inner, lip = [], [], []
    for e in range(NE_):
        row_o, row_i = [], []
        for j in range(NA_):
            th = TAU * j / NA_
            el0 = hel_rim(th)
            el = el0 + (math.radians(88) - el0) * (e / (NE_ - 1)) ** 1.1
            row_o.append(hel_pt(th, el, HEL_T))
            row_i.append(hel_pt(th, el, 0.0))
        outer.append(row_o)
        inner.append(row_i)
    for j in range(NA_):                             # the rim, rounded: a row half way, a little below
        th = TAU * j / NA_
        lip.append(hel_pt(th, hel_rim(th) - 0.035, HEL_T * 0.5))
    rows = list(reversed(inner)) + [lip] + outer
    return surface('HelmetShell', rows, ('team', 'trim','indigo'), lambda i, j: 1 if j % 20 in (0,19) else 2 if j % 20 in (1,18) else 0, pole0=HEL_C + HU * HCc, pole1=HEL_C + HU * (HCc + HEL_T), closed=True)


def helmet_liner():
    pts = []
    for j in range(40):
        th = TAU * j / 40
        pts.append(hel_pt(th, hel_rim(th) + 0.01, -0.004))
    sec = ellipse_section(0.011, 0.011, m=6)
    rows = []
    fr = ptf(pts + pts[:2], HU)[:40]
    for p, (t, nn, bb) in zip(pts, fr):
        rows.append([p + nn * a + bb * b for a, b in sec(0, 0)])
    return surface('HelmetLiner', rows, ('dark',), loop=True, closed=True)


def helmet_vents():
    """Pill-shaped slots sunk into the shell: two on top running front to back, one in the middle, two a side."""
    slots = [((22, 50), (22, 68)), ((-22, 50), (-22, 68)), ((0, 66), (0, 78))]
    for s in (1, -1):
        for el in (16, 30):
            slots.append(((s * 54, el), (s * 74, el)))
    out = []
    for (t1, e1), (t2, e2) in slots:
        bl = Blob('Vent', res=0.0045)
        pts = []
        for k in range(7):
            q = k / 6
            th, el = math.radians(t1 + (t2 - t1) * q), math.radians(e1 + (e2 - e1) * q)
            pts.append(hel_pt(th, el, HEL_T - 0.006))
        bl.tube(pts, [0.0125] * 7, density=0.3)
        out.append(bl.mesh('dark', tris=120, smooth=0))
    return out


def helmet_straps():
    out = []
    for s in (1, -1):
        th = s * math.radians(64)
        top = hel_pt(th, hel_rim(th) + 0.06, -0.006)
        d = hat_dir(th)
        pts = [top, top - HU * 0.06 + d * 0.006, top - HU * 0.12 + d * 0.004 - HF * 0.01, top - HU * 0.17 - HF * 0.02]
        fr = ptf(dense(pts, 4), d)
        out.append(sweep('Strap', dense(pts, 4), ellipse_section(0.0045, 0.019, m=6), ('strap',), frames=fr))
        bk = Blob('StrapBuckle', res=0.004)
        c = pts[2] + d * 0.008
        bk.ell(c, (0.012, 0.026, 0.022), frame_rot(d, d.cross(HU).normalized(), HU))
        out.append(bk.mesh('dark', tris=120, smooth=0))
    return out


hshell = helmet_shell()
piece('hat_helmet', [hshell, helmet_liner(), *helmet_vents(), *helmet_straps()], rigid_all('head'))

# ================================================================ goggles
G_H = CUFF_H * 0.95                                  # the classic goggles' middle: on the cuff's top edge


def goggle_outline(A, H, n=32, dip=0.3, e=0.42, dip_w=0.3):
    """A ski goggle's outline as (a, du): a rounded rectangle, a dip for the nose at the bottom middle."""
    out = []
    for k in range(n):
        ph = TAU * k / n
        c, s = math.cos(ph), math.sin(ph)
        a = A * math.copysign(abs(c) ** e, c)
        du = H * math.copysign(abs(s) ** e, s)
        if s < 0:
            du += H * dip * math.exp(-(a / (A * dip_w)) ** 2) * (-s) ** 0.5
        out.append((a, du))
    return out


def strap_frames(pts, out_of):
    fr = []
    for i, p in enumerate(pts):
        T = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        o = out_of(i, p)
        nn = (o - T * o.dot(T)).normalized()
        fr.append((T, nn, T.cross(nn).normalized()))
    return fr


def flat_band(w, t=0.0045, m=6):
    return lambda s, i: [(t * math.cos(TAU * k / m), w * math.copysign(abs(math.sin(TAU * k / m)) ** 0.35, math.sin(TAU * k / m)))
                         for k in range(m)]


def goggles(tag, at, A, H, lens_mat, strap_pts, strap_out, frame_r=0.019, clip='block', pad_at=None, dip=0.3, dip_w=0.3):
    """Ski goggles on a surface at(a, du, o): a chunky white frame, a domed lens set in it with a glint, side clips,
    and a flat strap through strap_pts (strap_out(i, p): the outward direction there)."""
    outline = goggle_outline(A, H, dip=dip, dip_w=dip_w)
    fpts = [at(a, du) for a, du in outline]
    outward = (at(0, 0) - at(0, 0, -0.05)).normalized()
    rows = []
    fr = ptf(fpts + fpts[:2], outward)[:len(fpts)]
    for p, (t, nn, bb) in zip(fpts, fr):
        rows.append([p + nn * (math.cos(TAU * k / 8) * frame_r * 1.1) + bb * (math.sin(TAU * k / 8) * frame_r * 0.85)
                     for k in range(8)])
    frame = surface('GoggleFrame' + tag, rows, ('trim',), loop=True, closed=True)
    lrows = []
    for kk in range(5):
        k = 1.0 - kk / 5
        lrows.append([at(a * k * 0.94, du * k * 0.92, 0.002 + 0.02 * (1 - k * k)) for a, du in outline])
    lens = surface('GoggleLens' + tag, lrows, (lens_mat,), pole1=at(0, 0, 0.024), out_from=lambda c: at(0, 0, -0.1))
    glint = sweep('GoggleGlint' + tag, dense([at(-A * 0.6, H * 0.15, 0.019), at(-A * 0.42, H * 0.45, 0.022),
                                              at(-A * 0.18, H * 0.58, 0.024)], 3),
                  ellipse_section(0.005, 0.005, m=6), ('trim',))
    parts = [frame, lens, glint]
    parts.append(sweep('GoggleStrap' + tag, strap_pts, flat_band(0.021), ('team',), frames=strap_frames(strap_pts, strap_out)))
    for s in (1, -1):
        p = at(s * A * 1.04, 0.0, -0.002)
        side = (at(s * A * 1.1, 0.0) - at(s * A * 0.9, 0.0)).normalized()
        n = (p - at(s * A * 1.04, 0.0, -0.05)).normalized()
        bk = Blob('GoggleClip', res=0.0045)
        if clip == 'block':
            bk.ell(p + side * 0.012, (0.024, 0.014, 0.03), frame_rot(side, n, n.cross(side).normalized()))
        else:                                         # a round button on a red tab
            bk.ell(p + side * 0.02 + n * 0.004, (0.024, 0.024, 0.009), frame_rot(side, side.cross(n).normalized(), n))
        parts.append(bk.mesh('trim', tris=160, smooth=0))
    if pad_at is not None:                           # a white pad on the strap at the back
        p, n, side = pad_at
        bk = Blob('GogglePad', res=0.0045)
        bk.ell(p + n * 0.006, (0.075, 0.007, 0.024), frame_rot(side, n, side.cross(n).normalized()))
        parts.append(bk.mesh('trim', tris=160, smooth=0))
    return parts


# classic: up on the hat, its lower rim on the cuff, leaning back onto the dome
def classic_at(a, du, o=0.0):
    r = cuff_outer(a, CUFF_H * 0.85) + 0.014 - 0.3 * max(0.0, du)
    return hat_pt(a, r + o, G_H + du)


def cl_strap(t):
    th = math.radians(t)
    k = smoothstep(0.0, 0.45, (1 - math.cos(th)) / 2)        # 0 at the clips, 1 round the back
    hh = (G_H - 0.01) * (1 - k) + CUFF_H * 0.5 * k
    return hat_pt(th, cuff_outer(th, hh) + 0.0035, hh)


cl_pts = [cl_strap(t) for t in range(36, 325, 11)] + [cl_strap(324)]
piece('goggles_classic', goggles('_classic', classic_at, math.radians(31), 0.064, 'lens', cl_pts,
                                 lambda i, p: hat_dir(math.radians(36 + 8 * i))), rigid_all('head'))

# visor and star goggles: down over the eyes, the strap rising over the ears to the back of the head
EYE_U = -0.02


def horiz_reach(a, u, da=5.0, du=0.02, skip_nose=True):
    """The furthest the head reaches out from its vertical axis near angle a (round from the face) and height u."""
    best = 0.0
    for f, l, uu in CLOUD_HEAD:
        if abs(uu - u) > du:
            continue
        ang = math.degrees(math.atan2(l, f))
        if abs((ang - math.degrees(a) + 180) % 360 - 180) > da:
            continue
        if skip_nose and abs(ang) < 16 and uu < EYE_U - 0.012:
            continue
        best = max(best, math.hypot(f, l))
    return best


def envelope(H, u0=EYE_U, a_max=80, step=4):
    """A smooth band round the face over the eyes: per angle, how far out it must stand."""
    angs = list(range(-a_max, a_max + 1, step))
    rs = [max(horiz_reach(math.radians(a), u0 + du) for du in (-H, -H / 2, 0, H / 2, H)) for a in angs]
    rs = smooth_list(rs, 2, 3, keep_ends=False)
    tab = dict(zip(angs, rs))

    def r(a):
        x = max(-a_max, min(a_max, math.degrees(a)))
        k = int((x + a_max) // step)
        k = min(k, len(angs) - 2)
        t = (x - angs[k]) / step
        return rs[k] * (1 - t) + rs[k + 1] * t
    return r


ENV = envelope(0.06)


def over_eyes(clear=0.022):
    def at(a, du, o=0.0):
        r = ENV(a) + clear - 0.12 * du
        return HC + (F * math.cos(a) + L * math.sin(a)) * (r + o) + U * (EYE_U + du)
    return at


def eye_strap(t0, t1, step=10):
    """Round the back of the head from the temples (angles t0..t1 round from the face), rising over the ears."""
    angs = list(range(t0, t1 + 1, step))
    us = [EYE_U + 0.085 * smoothstep(0.0, 1.0, (1 - math.cos(math.radians(a))) / 2 * 1.4) for a in angs]
    rs = [horiz_reach(math.radians(a), u, da=8, du=0.025, skip_nose=False) + 0.007 for a, u in zip(angs, us)]
    rs = smooth_list(rs, 2, 3)
    pts = [HC + (F * math.cos(math.radians(a)) + L * math.sin(math.radians(a))) * r + U * u for a, r, u in zip(angs, rs, us)]
    return pts, [F * math.cos(math.radians(a)) + L * math.sin(math.radians(a)) for a in angs]


VA = math.radians(54)
vis_at = over_eyes()
vs_pts, vs_out = eye_strap(int(math.degrees(VA)) + 6, 360 - int(math.degrees(VA)) - 6)
vs_pts = [vis_at(VA * 1.02, 0.0)] + vs_pts + [vis_at(-VA * 1.02, 0.0)]
vs_out = [vs_out[0]] + vs_out + [vs_out[-1]]
piece('goggles_visor', goggles('_visor', vis_at, VA, 0.058, 'lens_amber', vs_pts, lambda i, p: vs_out[i], frame_r=0.016,
                               clip='button', dip=0.85, dip_w=0.22), rigid_all('head'))


def star_goggles():
    at = over_eyes(0.026)
    parts = []
    eyes = []
    for s in (1, -1):
        a0 = s * math.radians(17)
        c = at(a0, 0.0)
        n = (F * math.cos(a0) + L * math.sin(a0)).normalized()
        side = U.cross(n).normalized()
        up = n.cross(side).normalized()
        eyes.append((c, n, side, up))
        R = 0.054
        ring = [c + side * math.cos(TAU * k / 22) * R + up * math.sin(TAU * k / 22) * R for k in range(22)]
        rows = []
        fr = ptf(ring + ring[:2], n)[:22]
        for p, (t, nn, bb) in zip(ring, fr):
            rows.append([p + nn * (math.cos(TAU * k / 7) * 0.02) + bb * (math.sin(TAU * k / 7) * 0.019) for k in range(7)])
        parts.append(surface('StarFrame', rows, ('trim',), loop=True, closed=True))
        disc = Blob('StarLens', res=0.004)
        disc.ell(c - n * 0.004, (R * 0.98, R * 0.98, 0.012), frame_rot(side, up, n))
        parts.append(disc.mesh('dark', tris=300, smooth=0))
        bm = bmesh.new()                              # a raised gold star on the lens
        outer = []
        for k in range(10):
            ang = math.pi / 2 + TAU * k / 10
            rr = 0.037 if k % 2 == 0 else 0.017
            outer.append(c + n * 0.008 + side * math.cos(ang) * rr + up * math.sin(ang) * rr)
        vs = [bm.verts.new(p) for p in outer]
        f = bm.faces.new(vs)
        ext = bmesh.ops.extrude_face_region(bm, geom=[f])
        for v in [g for g in ext['geom'] if isinstance(g, bmesh.types.BMVert)]:
            v.co += n * 0.007
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.triangulate(bm, faces=bm.faces)
        st = to_object('StarGlyph', bm, ('accent',))
        for p in st.data.polygons:
            p.use_smooth = False
        parts.append(st)
    (cl, nl, sl, ul), (cr, nr, sr, ur) = eyes
    mid = (cl + cr) / 2
    bridge = [cl - sl * 0.052 - ul * 0.004, mid - U * 0.004 + F * 0.03, cr + sr * 0.052 - ur * 0.004]
    parts.append(sweep('StarBridge', dense(bridge, 5), ellipse_section(0.015, 0.012, m=8), ('trim',), up=F))
    sa = math.radians(17) + 0.075 / 0.25
    st_pts, st_out = eye_strap(int(math.degrees(sa)) + 4, 360 - int(math.degrees(sa)) - 4)
    hinge = [(c + sd * s * 0.07) for s, (c, n, sd, up) in zip((1, -1), eyes)]
    for s, (c, n, sd, up), hpt in zip((1, -1), eyes, hinge):
        parts.append(sweep('StarHinge', dense([c + sd * s * 0.05, hpt], 2), ellipse_section(0.016, 0.015, m=8), ('trim',), up=n))
    st_pts = [hinge[0]] + st_pts + [hinge[1]]
    st_out = [st_out[0]] + st_out + [st_out[-1]]
    parts.append(sweep('StarStrap', st_pts, flat_band(0.019), ('team',), frames=strap_frames(st_pts, lambda i, p: st_out[i])))
    k = len(st_pts) // 2
    p = st_pts[k]
    n = st_out[k - 1]
    bk = Blob('StarPad', res=0.0045)
    bk.ell(p + n * 0.006, (0.075, 0.007, 0.022), frame_rot(n.cross(U).normalized(), n, U))
    parts.append(bk.mesh('trim', tris=160, smooth=0))
    return parts


piece('goggles_star', star_goggles(), rigid_all('head'))

# ================================================================ scarves (scarf_main, with scarf_stripe stripes)
S_CX, S_CZ, S_RX, S_RY = 0.035, 1.125, 0.14, 0.152
T0 = V(W.SCARF_CHAIN[0])
SCHAIN = [V(p) for p in W.SCARF_CHAIN]


def neck_loop(cz, rx, ry, n=42, dz=0.014):
    return [chest(S_CX + rx * math.cos(TAU * k / n), ry * math.sin(TAU * k / n), cz + dz * math.cos(TAU * k / n)) for k in range(n)]


def roll(name, pts, ra, rb, mats, stripes=0, m=8):
    """A closed knitted roll along a loop of points: ribbed down its length, striped across it."""
    n = len(pts)
    fr = ptf(pts + pts[:2], U)[:n]
    rows = []
    for p, (t, nn, bb) in zip(pts, fr):
        out = (p - chest(S_CX, 0, p.z)).normalized()
        nn = (out - t * out.dot(t)).normalized()
        bb = t.cross(nn).normalized()
        row = []
        for k in range(m):
            a = TAU * k / m
            row.append(p + nn * math.cos(a) * ra + bb * math.sin(a) * rb)
        rows.append(row)
    fm = (lambda i, j: (i * stripes // n) % 2) if stripes else None
    return surface(name, rows, mats, fm, loop=True, closed=True)


def tail_path(start, chain_pts, n=22):
    return dense([start] + chain_pts, 6)[:]


def tassels(end, along, across, mat, n=6, length=0.095, spread=0.1):
    out = []
    knot = Blob('TasselKnot', res=0.005)
    knot.ell(end + along * 0.012, (0.024, spread * 0.5, 0.022), frame_rot(along, across, along.cross(across)))
    out.append(knot.mesh(mat, tris=160, smooth=0))
    for k in range(n):
        x = (k - (n - 1) / 2) / max(1, (n - 1) / 2)
        a = end + along * 0.02 + across * (x * spread * 0.45)
        b = a + (along + across * x * 0.25).normalized() * length * (0.85 + 0.15 * math.cos(k * 2.1))
        out.append(sweep('Tassel', [a, a.lerp(b, 0.5), b], ellipse_section(0.0085, 0.0085, m=5), (mat,), up=across))
    return out


def scarf(tag, striped):
    mats = ('scarf_main', 'scarf_stripe') if striped else ('scarf_main',)
    loop = neck_loop(S_CZ, S_RX, S_RY)
    wrap = roll('ScarfWrap' + tag, loop, 0.06, 0.052, mats, stripes=14 if striped else 0)
    lower = roll('ScarfWrap2' + tag, neck_loop(S_CZ - 0.06, S_RX + 0.012, S_RY + 0.012, n=30, dz=0.02), 0.04, 0.04, mats,
                 stripes=10 if striped else 0, m=6)
    knot_c = T0 + V((0.025, 0.03, 0.0))
    kb = Blob('ScarfKnot' + tag, res=0.0065)
    kb.ell(knot_c, (0.06, 0.05, 0.058))
    knot = kb.mesh('scarf_main', tris=500, smooth=1)
    # the tail: a wide flat knitted band streaming back along the scarf bones, striped, with tassels
    tp = dense(SCHAIN, 7)
    tfr = ptf(tp, V((0.25, 0.0, 1.0)))
    n = len(tp)
    acc = [0.0]
    for i in range(1, n):
        acc.append(acc[-1] + (tp[i] - tp[i - 1]).length)
    stripe_at = lambda i, j: int(acc[i] / 0.085) % 2 if striped else 0          # noqa: E731

    def tail_sec(s, i):
        out = []
        for k in range(10):
            a = TAU * k / 10
            c, sn = math.cos(a), math.sin(a)
            w = 0.058 * (1 - 0.15 * s)
            th = 0.018 * (1 + 0.15 * math.cos(5 * a))
            out.append((c * th, math.copysign(abs(sn) ** 0.6, sn) * w))
        return out
    tail = sweep('ScarfTail' + tag, tp, tail_sec, mats, face_mat=(lambda i, j: stripe_at(i, j)) if striped else None,
                 frames=tfr)
    tend = tp[-1]
    tdir = tfr[-1][0]
    across = tfr[-1][2]
    parts = [wrap, tail, lower, knot]
    tass = tassels(tend, tdir, across, 'scarf_main')
    # the short end hanging down the front from the knot, with tassels too
    sp = dense([knot_c + V((0.02, 0.01, -0.03)), knot_c + V((0.05, 0.0, -0.11)), knot_c + V((0.065, -0.015, -0.2))], 5)
    sfr = ptf(sp, V((1.0, 0.0, 0.0)))
    sacc = [0.0]
    for i in range(1, len(sp)):
        sacc.append(sacc[-1] + (sp[i] - sp[i - 1]).length)
    short = sweep('ScarfShort' + tag, sp, lambda s, i: [(math.cos(TAU * k / 10) * 0.016,
                                                          math.copysign(abs(math.sin(TAU * k / 10)) ** 0.6, math.sin(TAU * k / 10)) * 0.05)
                                                         for k in range(10)],
                  mats, face_mat=(lambda i, j: int((sacc[i] + 0.04) / 0.085) % 2) if striped else None, frames=sfr)
    stass = tassels(sp[-1], sfr[-1][0], sfr[-1][2], 'scarf_main', n=5, length=0.07, spread=0.085)
    return parts + [short], tass, stass


def scarf_piece(name, tag, striped):
    main, tass, stass = scarf(tag, striped)

    def weigh(parts):
        wrap, tail, lower, knot, short = parts[:5]
        for o in (wrap, lower, knot, short):
            rigid(o, 'chest')
        chain(tail, ['chest', 'scarf1', 'scarf2', 'scarf3'], [T0 + V((0.04, 0.05, 0))] + SCHAIN)
        for o in parts[5:5 + len(tass)]:
            rigid(o, 'scarf3')
        for o in parts[5 + len(tass):]:
            rigid(o, 'chest')
    piece(name, main + tass + stass, weigh)


scarf_piece('scarf_striped', '_striped', True)
scarf_piece('scarf_plain', '_plain', False)


# the bandana: a rolled collar, a soft triangle down the chest, a knot behind with two pointed ends
def bandana():
    fwd = chest(1, 0, 0) - chest(0, 0, 0)
    side = chest(0, 1, 0) - chest(0, 0, 0)
    collar = roll('BandanaCollar', neck_loop(S_CZ - 0.01, S_RX + 0.005, S_RY + 0.005, n=36, dz=0.012), 0.024, 0.04,
                  ('scarf_main',))
    # the triangle: from the collar's front, down to a point, its middle folded in soft waves
    rows = []
    NJ, NI = 9, 7
    top_c = chest(S_CX + S_RX + 0.012, 0, S_CZ - 0.04)
    for i in range(NI):
        d = i / (NI - 1)
        row = []
        half = 0.17 * (1 - d) + 0.004
        for j in range(NJ):
            u = (j / (NJ - 1)) * 2 - 1
            wave = 0.012 * math.sin(u * 3.0 * math.pi) * d * (1 - abs(u))
            p = top_c + side * (u * half) - U * (d * 0.2) + fwd * (0.02 + 0.04 * d - 0.07 * u * u * (1 - d) + wave)
            row.append(p)
        rows.append(row)
    bm = bmesh.new()
    R = [[bm.verts.new(p) for p in row] for row in rows]
    for i in range(NI - 1):
        for j in range(NJ - 1):
            bm.faces.new((R[i][j], R[i + 1][j], R[i + 1][j + 1], R[i][j + 1]))
    tri = to_object('BandanaFront', bm, ('scarf_main',))
    so = tri.modifiers.new('thick', 'SOLIDIFY')
    so.thickness = 0.014
    so.offset = -1
    sub = tri.modifiers.new('sub', 'SUBSURF')
    sub.levels = 1
    finish(tri, 'scarf_main', smooth=0)
    # the knot behind, two pointed ends
    kp = chest(S_CX - S_RX - 0.035, 0.0, S_CZ - 0.02)
    knot = Blob('BandanaKnot', res=0.006)
    knot.ell(kp, (0.035, 0.045, 0.035))
    kn = knot.mesh('scarf_main', tris=300, smooth=1)
    ends = []
    for s in (1, -1):
        p0 = kp - fwd * 0.01
        pts = [p0, p0 + side * s * 0.04 - U * 0.05 - fwd * 0.03, p0 + side * s * 0.055 - U * 0.11 - fwd * 0.03]
        ends.append(sweep('BandanaEnd', dense(pts, 4), lambda s_, i: [(math.cos(TAU * k / 8) * 0.012,
                                                                        math.sin(TAU * k / 8) * 0.034 * (1 - s_ * 0.85) ** 0.8)
                                                                       for k in range(8)], ('scarf_main',), up=-fwd))
    return [collar, tri, kn, *ends]


piece('scarf_bandana', bandana(), rigid_all('chest'))


# ================================================================ boards
def top_z(y, tips, x=0.0):
    t = max(-1.0, min(1.0, y / (BOARD_L / 2)))
    hw, lift, thick = board_section(t, tips)
    return lift + thick + 0.0016, hw


def clip_poly(subject, clip):
    """Sutherland-Hodgman: subject (any simple polygon) cut by a convex clip polygon (both CCW (x, y) lists)."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

    def inter(p, q, a, b):
        x1, y1, x2, y2 = p[0], p[1], q[0], q[1]
        x3, y3, x4, y4 = a[0], a[1], b[0], b[1]
        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    out = subject
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(inter(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(inter(s, e, a, b))
            s = e
    return out


def board_outline(tips, k=0.93, n=60):
    pts = []
    for i in range(n + 1):
        y = -BOARD_L / 2 + BOARD_L * i / n
        hw = top_z(y, tips)[1]
        pts.append((hw * k, y))
    left = [(-x, y) for x, y in reversed(pts)]
    return pts + left                                    # CCW: up the right side (x > 0), down the left


def decal(name, outline, mat, tips):
    """A flat shape lying on the board's top, cut into strips across so it follows the kick of nose and tail."""
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, 0.0)) for x, y in outline]
    f = bm.faces.new(vs)
    bmesh.ops.triangulate(bm, faces=[f], quad_method='BEAUTY', ngon_method='BEAUTY')
    for k in range(-25, 26):
        y = k * 0.04
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, y, 0), plane_no=(0, 1, 0))
    bmesh.ops.triangulate(bm, faces=bm.faces)
    for v in bm.verts:
        z, hw = top_z(v.co.y, tips)
        v.co.x = max(-hw * 0.94, min(hw * 0.94, v.co.x))
        v.co.z = z - 0.004 * (abs(v.co.x) / max(hw, 1e-3)) ** 6
    ob = to_object(name, bm, (mat,))
    for p in ob.data.polygons:
        p.use_smooth = False
    for p in ob.data.polygons:
        if p.normal.z < 0:
            p.flip()
    return ob


def stripe_band(yc, w, slant):
    """A parallelogram right across the board, slanting: CCW."""
    X = 0.4
    return [(-X, yc - w / 2 - slant), (X, yc - w / 2 + slant), (X, yc + w / 2 + slant), (-X, yc + w / 2 - slant)]


def star_outline(cx, cy, R, r_in=0.45, n=5, rot=0.0):
    return [(cx + math.sin(math.pi * k / n + rot) * (R if k % 2 == 0 else R * r_in),
             cy + math.cos(math.pi * k / n + rot) * (R if k % 2 == 0 else R * r_in)) for k in range(2 * n)][::-1]


def wisp(x0, y0, length, width, wave, dirn=1, phase=0.0, n=16):
    """A flame tongue: a wavy stroke, broad at its root, curling to a point (dirn: toward the nose (1) or tail (-1))."""
    left, right = [], []
    for k in range(n + 1):
        t = k / n
        y = y0 + dirn * length * t
        x = x0 + wave * math.sin(TAU * 0.8 * t + phase) * t
        w = width * (math.sin(math.pi * min(1.0, t * 1.15 + 0.08)) ** 0.7) * (1 - t) ** 0.35
        left.append((x - w / 2, y))
        right.append((x + w / 2, y))
    pts = right + list(reversed(left[1:-1]))
    # CCW for either direction
    area = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    return pts if area > 0 else list(reversed(pts))


def board_piece(name, tips, decals):
    b = build_board(graphic='plain', tips=tips, name=name)
    for p in b.data.polygons:                          # (the sidewall in the top's colour: the sheets' boards are one red)
        if p.material_index == 2:
            p.material_index = 0
    d = b.modifiers.new('flat', 'DECIMATE')            # (the long flat runs of the board in fewer, longer faces)
    d.decimate_type = 'DISSOLVE'
    d.angle_limit = math.radians(1.5)
    d.delimit = {'MATERIAL', 'SHARP'}
    apply_mods(b)
    tri = b.modifiers.new('tri', 'TRIANGULATE')
    apply_mods(b)
    b = build_bindings_into(b)
    shapes = [decal(name + 'Decal', o, m, tips) for o, m in decals]
    select_only(b)
    for o in shapes:
        o.select_set(True)
    bpy.ops.object.join()
    b.name = name
    b.data.name = name
    return b


TIPS = (2.4, 2.4)
OUTL = board_outline(TIPS)
stripes = []
for yc, w in ((-0.64, 0.1), (-0.02, 0.15), (0.5, 0.075), (0.66, 0.075)):
    poly = clip_poly(OUTL, stripe_band(yc, w, 0.24))
    if len(poly) >= 3:
        stripes.append((poly, 'trim'))
flames = []
for dirn, y0 in ((1, 0.37), (-1, -0.37)):
    for x0, ln, wd, ph in ((-0.085, 0.27, 0.062, 0.0), (0.0, 0.34, 0.072, 1.2), (0.085, 0.24, 0.058, 2.3)):
        flames.append((wisp(x0, y0, ln, wd, 0.035, dirn, ph), 'accent'))
stars = []
for (cx, cy, R, rot) in ((0.07, -0.76, 0.085, 0.2), (-0.11, -0.6, 0.05, -0.3), (0.1, -0.5, 0.038, 0.5),
                         (-0.05, -0.06, 0.085, 0.1), (0.11, 0.1, 0.045, -0.4), (-0.13, 0.13, 0.036, 0.3),
                         (0.07, 0.6, 0.075, -0.2), (-0.1, 0.72, 0.045, 0.4), (0.02, 0.86, 0.034, 0.0), (0.12, -0.13, 0.034, 0.6)):
    stars.append((star_outline(cx, cy, R, rot=rot), 'trim'))
boards = {
    'board_stripe': board_piece('BoardStripe', TIPS, stripes),
    'board_flame': board_piece('BoardFlame', TIPS, flames),
    'board_star': board_piece('BoardStar', TIPS, stars),
    'board_plain': board_piece('BoardPlain', TIPS, []),
}
for nm, b in boards.items():
    piece(nm, [b], rigid_all('board'))

# ================================================================ rig, weights, one skinned object per piece
Rig = build_rig(HAT_CHAIN, SCHAIN, None)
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
    'version': 2,
    'axes': 'glTF / three.js: x toward the toes, y up, z back up the hill (the rider travels toward -z); metres',
    'maths': ('For a worn piece on a character: P = the rest position of the slot bone (fitBones) in the rig\'s space, '
              'i.e. the translation of the inverse of that bone\'s inverse bind matrix in the CHARACTER\'s skin. '
              'M = T(P + offset) * S(scale) * T(-P): scale about P, then move by offset. Apply M to the piece\'s '
              'geometry (positions; normals by the inverse transpose) in its bind space, then bind the piece to the '
              'character\'s skeleton by bone name, with the character\'s inverse bind matrices. A piece in overrides '
              'uses its own entry instead of the slot\'s. Boards are not fitted (bind them as they are).'),
    'materials': ('team: hats, goggle straps, board tops (the side\'s colour). scarf_main: a scarf\'s knit and the '
                  'bandana (red on the sheets); scarf_stripe: a striped scarf\'s stripes (white). trim: white (fur, '
                  'frames, board graphics); dark; lens, lens_amber: goggle lenses; accent: gold; holly, berry, strap. Alpine Club accents: indigo, honey, pine, oat.'),
    'fitBones': W.FIT_BONES,
    'pieces': W.PIECES,
    'fit': W.FIT,
    'overrides': W.OVERRIDES,
    'defaults': W.DEFAULTS,
}
with open(JSON, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(doc, f, indent=2)
print('WROTE', JSON)
