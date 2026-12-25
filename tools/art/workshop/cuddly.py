"""The elephant (refs3/v8/e-patch1: white corduroy, bead eyes, red bow tie) and the Grump (refs3/v8/r2: green felt), sewn toys."""
from core import *
def tree_of(o): return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [p.vertices[:] for p in o.data.polygons])
def front(b, x, z, lift=0, miss=-.3): h = b.ray_cast(Vector((x, -6, z)), Vector((0, 1, 0)))[0]; return (h.y if h else miss) - lift
def cloth_mat(name, h, rib=0, weave=.25, rough=.9, sheen=.35, attr=None, noise_=90):
    """Woven or felted cloth. rib: depth of corduroy, from the 'rib' (two phases) and 'amp' (their strengths) attributes."""
    m = mat(name, h, rough, sheen=sheen, spec=.15, attr=attr); n, l = m.node_tree.nodes, m.node_tree.links; p = n['Principled BSDF']; M = lambda op, a, b=None: (lambda q: (setattr(q, 'operation', op), [l.new(v, q.inputs[i]) if hasattr(v, 'links') else setattr(q.inputs[i], 'default_value', v) for i, v in enumerate((a, b)) if v is not None], q.outputs[0])[-1])(n.new('ShaderNodeMath'))
    tc = n.new('ShaderNodeTexCoord'); t = n.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = noise_; t.inputs['Detail'].default_value = 4; l.new(tc.outputs['Object'], t.inputs['Vector']); t.inputs['Roughness'].default_value = .75; b = n.new('ShaderNodeBump'); b.inputs['Strength'].default_value = min(1, weave * 1.9); b.inputs['Distance'].default_value = .022; l.new(t.outputs['Fac'], b.inputs['Height']); last = b
    if rib:
        at = []
        for k in ('rib', 'amp'): a = n.new('ShaderNodeAttribute'); a.attribute_name = k; s = n.new('ShaderNodeSeparateXYZ'); l.new(a.outputs['Vector'], s.inputs[0]); at.append(s)
        H = None
        for i in (0, 1): w = M('MULTIPLY', M('POWER', M('ABSOLUTE', M('SINE', M('MULTIPLY', at[0].outputs[i], math.pi))), .55), at[1].outputs[i]); H = w if H is None else M('ADD', H, w)
        b2 = n.new('ShaderNodeBump'); b2.inputs['Strength'].default_value = 1; b2.inputs['Distance'].default_value = rib; l.new(H, b2.inputs['Height']); l.new(b.outputs['Normal'], b2.inputs['Normal']); last = b2
    l.new(last.outputs['Normal'], p.inputs['Normal']); return m
def ribs(o, fn):   # fn(points) -> phase A, phase B, amp A, amp B
    n = len(o.data.vertices); c = np.empty(n * 3); o.data.vertices.foreach_get('co', c); r = [np.broadcast_to(v, (n,)) for v in fn(c.reshape(-1, 3))]
    for k, a, b in (('rib', r[0], r[1]), ('amp', r[2], r[3])): q = o.data.attributes.new(k, 'FLOAT_VECTOR', 'POINT'); q.data.foreach_set('vector', np.c_[a, b, 0 * a].astype('f').ravel())
    return o
def around(pts, count):   # ribs that run along a limb
    P = spline(pts, 60); D = np.gradient(P, axis=0); D /= np.linalg.norm(D, axis=1)[:, None]
    def fn(c):
        i = np.argmin(((c[:, None] - P[None]) ** 2).sum(2), 1); d = D[i]; v = c - P[i]; b = np.array([0, 1., 0]) - d * d[:, 1:2]; b /= np.linalg.norm(b, axis=1)[:, None]; s = np.cross(d, b); return np.arctan2((v * s).sum(1), -(v * b).sum(1)) / (2 * math.pi) * count, 0, 1, 0
    return fn
def patch(bvh, m, parent, x, z, rx, rz, lift=.012, thick=.016, rot=0):   # a felt circle sewn on
    vs = []; R, S = 9, 48
    for i in range(R + 1):
        for k in range(S): a = 2 * math.pi * k / S; u, v = rx * i / R * math.cos(a), rz * i / R * math.sin(a); X, Z = x + u * math.cos(rot) - v * math.sin(rot), z + u * math.sin(rot) + v * math.cos(rot); vs.append((X, front(bvh, X, Z, lift), Z))
    o = add('patch', vs, [(i * S + k, i * S + (k + 1) % S, (i + 1) * S + (k + 1) % S, (i + 1) * S + k) for i in range(R) for k in range(S)], m, parent); s = o.modifiers.new('t', 'SOLIDIFY'); s.thickness = thick; s.offset = 0; return o
def seat(b, e, x, z, lift=0):   # sit something on the face, turned to its slope
    sl = (front(b, x + .05, z) - front(b, x - .05, z)) / .1; sz = (front(b, x, z + .05) - front(b, x, z - .05)) / .1; e.location = (x, front(b, x, z, lift), z); e.rotation_euler = (-math.atan(sz) * .8, 0, math.atan(sl) * .8)
BEAD = mat('bead', '0b0709', .20, coat=.5, spec=.5); THREAD = mat('thread', '141016', .8, spec=.2)

FLUFF = mat('fluff', 'ffffff', .8, attr='col', spec=.1)
def fluff(o, n, colour, L=.022, thick=.0013, keep=None): return fur(o, n, lambda P: np.full(len(P), L), lambda P: np.minimum(1, colour(P) * 1.06), lay=.30, thick=thick, curl=.5, clump=.4, k=4, vary=.10, m=FLUFF, keep=keep)
def stitch(bvh, m, parent, x, z, a, L=.05, r=.0075): d = (math.cos(a) * L / 2, math.sin(a) * L / 2); return tube([(x - d[0], front(bvh, x - d[0], z - d[1], -.004), z - d[1]), (x, front(bvh, x, z, .008), z), (x + d[0], front(bvh, x + d[0], z + d[1], -.004), z + d[1])], r, m, parent, n=8, seg=8)
def toes(o, bvh_at, xs, z, m, parent):
    for x in xs: pass
def patch_tip(h, s): o = ball(.085, cloth_mat('etip', 'd9a79c', weave=.4), h, seg=32); o.scale = (1, .25, .9); return o
class Elephant:
    """refs3/v10/elephant3: white felt, a wink, the trunk thrown up to one side, a red bow, orange soles."""
    Y0, Z0, L = -.66, -.06, 1.34; R = [.31, .285, .24, .205, .178, .160, .172]; SIDE = -1
    def __init__(s, boxed=True, sit=False, f=1):
        W_ = rgb('f7f3ed'); full = lambda c: np.tile(W_, (len(c), 1)); FELT = cloth_mat('efelt', 'f7f3ed', weave=.38, sheen=.45, noise_=70); LINE = mat('ethread', 'cdbfae', .9, spec=.1); SOLE = cloth_mat('sole', 'f59a14', weave=.45, sheen=.4, noise_=70); OR = mat('sthread', 'd9700c', .85, spec=.1)
        s.root = empty('ele'); s.box = empty('ebox', s.root); s.b = b = empty('eb', s.root); s.arms, s.legs = [], []; dz_ = 0 if sit else -.42
        B = sculpt(E((0, .10, .55), (.70, .58, .56)) + E((0, .08, .98), (.60, .50, .50)) + E((0, .04, 1.36), (.42, .38, .34)) if sit else E((0, .05, .15), (.62, .52, .5)) + E((0, .05, .55), (.60, .50, .50)) + E((0, .02, .95), (.42, .38, .34)), FELT, b, voxel=.03, smooth=14); fluff(B, 30000, full)
        for q in (-1, 1) if not sit else ():   # paws that reach over the edge of the box
            a = empty('arm', b, (q * .60, -.42, .98)); dents = lambda c, q=q: np.c_[c[:, 0], c[:, 1] + .045 * sum(np.exp(-((c[:, 0] - q * .09 - x) / .020) ** 2) for x in (-.075, .075)) * step(-c[:, 1], .52, .66), c[:, 2]]
            fluff(sculpt(limb([(-q * .1, .1, -.05), (q * .06, -.2, 0), (q * .09, -.46, -.03)], [.20, .215, .23]) + E((q * .09, -.55, -.04), (.245, .22, .21)), FELT, a, voxel=.022, smooth=9, warp=dents), 16000, full); s.arms.append(a)
        for q in (-1, 1) if sit else ():
            a = empty('arm', b, (q * .40, -.10, 1.28)); P = [(0, 0, 0), (q * .10, -.26, -.45), (q * .02, -.50, -.98)]; dents = lambda c, q=q: np.c_[c[:, 0], c[:, 1] + .05 * sum(np.exp(-((c[:, 0] - q * .02 - x) / .020) ** 2) for x in (-.075, .075)) * (c[:, 1] < -.55) * step(-c[:, 2], .86, .98), np.maximum(c[:, 2], -1.24)]
            o = sculpt(limb(P, [.22, .235, .215]) + E((q * .02, -.56, -1.07), (.235, .27, .185)), FELT, a, voxel=.022, smooth=9, warp=dents); fluff(o, 16000, full); s.arms.append(a)
            l = empty('leg', b, (q * .46, -.05, .36)); K = [(0, 0, 0), (q * .22, -.32, 0), (q * .42, -.62, .02)]; fluff(sculpt(limb(K, [.28, .32, .385]), FELT, l, voxel=.028, smooth=7), 12000, full); s.legs.append(l)
            d = Vector((q * .24, -1, .12)).normalized(); g = empty('foot', l, tuple(Vector(K[-1]) + d * .16)); g.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
            o = lathe([(.0, -.3), (.30, -.24), (.405, -.10), (.435, .02), (.425, .12), (.385, .175), (.335, .175), (.2, .15), (0, .15)], FELT, g, seg=96); fluff(sculpt([((.40 * math.cos(t), .40 * math.sin(t), .10), (.045, .045, .075), (0, 0, 0)) for t in np.linspace(0, 6.28, 80)], FELT, g, voxel=.02, smooth=5), 9000, full)
            n = 96; vs = [(r * (1 + .012 * math.sin(7 * t) * (r > .3)) * math.cos(t), r * (1 + .012 * math.sin(7 * t) * (r > .3)) * math.sin(t), z) for r, z in ((.362, .165), (.355, .200), (.335, .212), (.2, .226), (.08, .230)) for t in [2 * math.pi * k / n for k in range(n)]]; add('sole', vs, [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(4) for k in range(n)] + [tuple(4 * n + k for k in range(n))], SOLE, g)
            for i in range(30): t = 2 * math.pi * i / 30; tube([(.318 * math.cos(t + e), .318 * math.sin(t + e), .211 + z) for e, z in ((-.062, -.002), (0, .008), (.062, -.002))], .0085, OR, g, n=8, seg=8)
        s.head = h = empty('ehead', b, (0, -.12, 2.20 + dz_)); base = E((0, .06, .14), (.79, .72, .71)) + E((0, .02, -.16), (.78, .70, .56)) + E((-.32, -.22, -.24), (.42, .42, .36)) + E((.32, -.22, -.24), (.42, .42, .36))
        n = 44; u = np.linspace(0, 1, n); tk = [((0, s.Y0 + .3 - (s.L + .3) * v, s.Z0), (r,) * 3, (0, 0, 0)) for v, r in zip(u, np.interp(u, np.linspace(0, 1, 7), s.R))]
        s.face = sculpt(base + tk, FELT, h, voxel=.022, smooth=11); me = s.face.data; s.rest = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', s.rest); s.rest = s.rest.reshape(-1, 3)
        # shallow creases sewn across the top of the trunk, and a flat, open tip
        t_ = (s.Y0 - s.rest[:, 1]) / s.L; on = (t_ > .02) & (np.hypot(s.rest[:, 0], s.rest[:, 2] - s.Z0) < .42); up = step(s.rest[:, 2] - s.Z0, -.10, .10); dip = sum(np.exp(-((t_ - v) / .010) ** 2) for v in np.linspace(.12, .86, 11)) * on * up; s.rest[:, 2] -= .016 * dip; end = s.Y0 - s.L - .10; s.rest[:, 1] = np.where(on, np.maximum(s.rest[:, 1], end + .055 * (1 - step(np.hypot(s.rest[:, 0], s.rest[:, 2] - s.Z0), .06, .13))), s.rest[:, 1])
        me.vertices.foreach_set('co', s.rest.ravel()); me.update(); s.hair = fluff(s.face, 60000, full); m = len(s.hair.data.points); s.hr = np.empty(m * 3, 'f'); s.hair.data.position_data.foreach_get('vector', s.hr); s.hr = s.hr.reshape(-1, 3).astype(float)
        t = sculpt(base, FELT, h, voxel=.04, smooth=10); s.bvh = tree_of(t); bpy.data.objects.remove(t); CK = cloth_mat('cheek', 'e5262e', weave=.45, noise_=70); RT = mat('rthread', 'b3151d', .9); s.eyes, s.brows, s.ears, s.lids = [], [], [], []
        tube([(0, front(s.bvh, 0, z, -.004), z) for z in np.linspace(.30, .74, 9)], .006, LINE, h)
        for q in (-1, 1):
            patch(s.bvh, CK, h, q * .56, -.24, .145, .165, thick=.022)
            for i in range(20): a = 2 * math.pi * i / 20; stitch(s.bvh, RT, h, q * .56 + .128 * math.cos(a), -.24 + .147 * math.sin(a), a + math.pi / 2, .026, .005).location.y = -.016
            e = empty('eye', h); d = ball(.128, BEAD, e, (0, 0, 0), (1, .66, 1.04)); g = ball(.028, mat('glint', 'ffffff', .3, emit=1.2), e, (-.040, -.080, .050), (1, .4, 1.1), seg=20); lash = [tube([(q * .10, -.02, .055 + .03 * i), (q * .15, -.03, .080 + .045 * i)], .010, THREAD, e, radii=[1, .4], n=6, seg=8) for i in (0, 1)]
            w = empty('wink', e); tube([(-.13, .02, -.03), (-.07, -.02, .035), (0, -.03, .055), (.07, -.02, .035), (.13, .02, -.03)], .022, THREAD, w, radii=[.7, 1, 1.05, 1, .7]); [tube([(q * x, -.02, z), (q * (x + .05), -.02, z + dz)], .010, THREAD, w, radii=[1, .4], n=6, seg=8) for x, z, dz in ((.085, .02, .05), (.12, -.01, .025))]; ld = lathe([(.140 * math.cos(a), .140 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 10)], FELT, e, seg=48); ld.scale = (1, .72, 1.03); s.lids.append(ld); s.eyes.append((e, [d, g] + lash, w, q))
            br = empty('brow', h); tube([(-.10, .014, -.055), (-.055, 0, .012), (.02, 0, .034), (.10, .014, -.01)], .023, THREAD, br, radii=[.7, 1, 1, .7]).scale.x = -q; s.brows.append((br, q))
            e = empty('eear', h, (q * .60, .16, .26)); C = np.array([q * .54, 0, .03]); rr = lambda c, C=C: np.hypot((c[:, 0] - C[0]) / .58, (c[:, 2] - C[2]) / .70)
            def shape(c, rr=rr, q=q):   # cupped, with a soft rolled rim that flops forward at the top
                r = rr(c); d = np.hypot(c[:, 0], c[:, 2]); f = c[:, 1] < .03; cup = .20 * (1 - step(r, .55, .90)) * f; a = np.arctan2(c[:, 2], q * c[:, 0] + .1); fold = .022 * np.cos(a * 3.2 + .8) * step(d, .1, .35) * (1 - step(r, .6, .9)); top = .16 * step(c[:, 2], .30, .72); return np.c_[c[:, 0], c[:, 1] + cup + fold - top - .18 * step(q * c[:, 0], .60, 1.12), c[:, 2] - .10 * step(c[:, 2], .45, .75) * step(-c[:, 1], -.05, .1)]
            P_ = E((q * .56, 0, .10), (.55, .175, .60)) + E((q * .50, 0, -.14), (.47, .17, .56)) + limb([(-q * .05, 0, .02), (q * .3, 0, .02)], [.20, .26]); o = sculpt(P_, FELT, e, voxel=.022, smooth=11, warp=shape); fluff(o, 26000, full); t = tree_of(o)
            for a in np.linspace(-1.25, 1.35, 13): x, z = C[0] + q * .43 * math.cos(a), C[2] + .53 * math.sin(a); stitch(t, LINE, e, x, z, math.atan2(math.sin(a), q * math.cos(a)), .075, .009)
            s.ears.append(e)
        s.tip = patch_tip(h, s); s.smirk = tube([(x, front(s.bvh, x, z, .006), z) for x, z in spline([(.10, -.50, 0), (.24, -.50, 0), (.37, -.44, 0), (.44, -.34, 0)], 16)[:, :2]], .017, THREAD, h, radii=[.6, 1, 1, .6]); tube([(x, front(s.bvh, x, z, .006), z) for x, z in ((.405, -.325), (.44, -.338), (.48, -.355))], .015, THREAD, h, radii=[.6, 1, .6], n=12)
        RED = cloth_mat('tie', 'd8141c', weave=.45, sheen=.5, noise_=70); s.tie = t = empty('tie', b, (0, -.52, 1.44 + dz_)); t.rotation_euler.x = -.12
        for q in (-1, 1):
            n, c = 40, 13; v = np.linspace(-1, 1, c); u = np.linspace(0, 2 * math.pi, n); o_ = (1 - np.cos(u)) / 2; P = np.zeros((n, c, 3))
            for j in range(c): w = v[j] * (.085 + .155 * o_ ** .8); P[:, j] = np.c_[q * (.03 + .42 * o_), -.10 * np.sin(u) * (1.15 - .5 * o_) + .014 * np.cos(v[j] * 9) * (1 - o_ * .7), w + .05 * o_]
            cloth(P, RED, t, thick=.03)
            u = np.linspace(0, 1, 20); P = np.zeros((20, 9, 3)); v = np.linspace(-1, 1, 9)
            for j in range(9): cut = u * (1 - .13 * (1 - abs(v[j]))); P[:, j] = np.c_[q * (.05 + .20 * cut) + v[j] * (.055 + .085 * u), .035 - .06 * np.sin(cut * 2.6) + .012 * np.cos(v[j] * 6), -.04 - .66 * cut + q * v[j] * .03]
            cloth(P, RED, t, thick=.028)
        o = sculpt(E((0, -.06, 0), (.095, .10, .115)) + E((0, -.06, .03), (.085, .09, .10)), RED, t, voxel=.015, smooth=4)
        nu, nv = 24, 7; quad = [(i * nu + j, i * nu + j + 1, (i + 1) * nu + j + 1, (i + 1) * nu + j) for i in range(nv - 1) for j in range(nu - 1)]; s.maw = add('maw', [(0, 0, 0)] * (nu * nv), quad, cloth_mat('maw', '9c1f3c', weave=.4), h); s.tng = add('tng', [(0, 0, 0)] * (nu * nv), quad, cloth_mat('tng', 'ff8b98', weave=.4), h)
        if boxed:
            from kit2 import redbox
            s.lid = redbox(s.box, 2.15, 1.25)
        s.set()
    def laugh(s, k):   # the smirk opens downward, a felt mouth behind the thread
        show(s.maw, k > .05); show(s.tng, k > .3)
        if k <= .05: return
        x = np.linspace(.10, .44, 24); u = (x - .10) / .34; top = np.interp(x, *np.array(spline([(.10, -.50, 0), (.24, -.50, 0), (.37, -.44, 0), (.44, -.34, 0)], 24))[:, :2].T); low = top - .20 * k * np.sqrt(np.maximum(0, np.sin(np.pi * np.clip(u * .94 + .06, 0, 1)))); hi = low + (top - low) * .45 * np.sin(np.pi * u) ** .5
        for o, a, l in ((s.maw, top, .004), (s.tng, hi, .010)): o.data.vertices.foreach_set('co', np.array([(x[j], front(s.bvh, x[j], a[j] + (low[j] - a[j]) * v, l), a[j] + (low[j] - a[j]) * v) for v in np.linspace(0, 1, 7) for j in range(24)]).ravel()); o.data.update()
    def spine(s, curl, sway, n=80):
        k = clamp(curl); u = np.linspace(0, 1, n); I = lambda a: np.interp(u, [0, .2, .45, .74, 1], np.radians(a)); lo, hi = (I([0, 0, 0, 2, 6]), I([-34, -62, -80, -88, -84])), (I([0, 22, 58, 74, 70]), I([-30, -58, -44, 28, 86])); w = np.ones(13) / 13; sm = lambda a: np.convolve(np.pad(a, 6, mode='edge'), w, 'valid')
        yaw, pit = s.SIDE * sm(lo[0] * (1 - k) + hi[0] * k) + sway * u, sm(lo[1] * (1 - k) + hi[1] * k); d = np.c_[np.sin(yaw) * np.cos(pit), -np.cos(yaw) * np.cos(pit), np.sin(pit)]; p = np.vstack([[0, 0, 0], np.cumsum((d[1:] + d[:-1]) / 2, 0) * s.L / (n - 1)]) + (0, s.Y0, s.Z0); a = np.zeros((n, 3)); v = np.array([1., 0, 0])
        for i in range(n): v = v - d[i] * (v @ d[i]); v /= np.linalg.norm(v); a[i] = v
        return u, p, d, a, np.cross(d, a)
    def bend(s, R_, S_):   # any points of the resting face, moved with the trunk (the skin and its fuzz alike)
        u, p, d, a, b = S_; k = (R_[:, 1] < s.Y0) & (np.hypot(R_[:, 0], R_[:, 2] - s.Z0) < .44); r = R_[k]; w = step(-r[:, 1], -s.Y0, -s.Y0 + .20)[:, None]; t = (s.Y0 - r[:, 1]) / s.L; T = np.clip(t, 0, 1); at = lambda A: np.stack([np.interp(T, u, A[:, i]) for i in range(3)], 1); out = R_.copy()
        out[k] = r * (1 - w) + (at(p) + at(a) * r[:, :1] + at(b) * (r[:, 2:] - s.Z0) + at(d) * ((t - T) * s.L)[:, None]) * w; return out
    def set(s, look=(0, 0), wide=0, blink=0, wink=0, curl=0, sway=0, flap=0, open=0, shut=0, brow=None, **_):
        brow = wink if brow is None else brow; s.laugh(clamp((open - .5) / .5))
        for ld, (e, _d, _w, q) in zip(s.lids, s.eyes): show(ld, shut > .15 and max(blink, wink if q < 0 else 0) <= .5); ld.rotation_euler = (1.25 - 1.15 * clamp(shut), 0, 0)
        for e, ds, w, q in s.eyes: seat(s.bvh, e, q * .40 + look[0] * .45, .03 + look[1] * .45, .012); ds[1].location = (-.040 + look[0] * .22, -.080, .050 + look[1] * .2); c = max(blink, wink if q < 0 else 0) > .5; show(w, c); [show(d, not c) for d in ds]; ds[0].scale = (1 + .1 * wide, .66, 1.04 + .1 * wide)
        for br, q in s.brows: seat(s.bvh, br, q * .39, .34 + .06 * wide + (.05 * brow if q > 0 else -.02 * brow), .012); br.rotation_euler.y = q * (.26 + .1 * brow)
        for e, q in zip(s.ears, (-1, 1)): e.rotation_euler = (0, -q * .10, q * (-.10 + .4 * flap))
        S_ = s.spine(curl, sway); u_, p_, d_, a_, b_ = S_; e_ = p_[-1] + d_[-1] * .045; s.tip.location = e_; s.tip.rotation_euler = Matrix((Vector(a_[-1]), Vector(-d_[-1]), Vector(b_[-1]))).transposed().to_euler(); s.face.data.vertices.foreach_set('co', s.bend(s.rest, S_).ravel()); s.face.data.update(); s.hair.data.position_data.foreach_set('vector', s.bend(s.hr, S_).astype('f').ravel()); s.hair.data.update_tag()

class Grump:
    def __init__(s, hip=False, f=1):
        G, GD, PK = rgb('8fc22a'), rgb('6f9c1c'), rgb('d9946a'); FELT = cloth_mat('gfelt', '8fc22a', weave=.45, sheen=.5, attr='col', noise_=60); full = lambda c: np.tile(G, (len(c), 1)); HAT = cloth_mat('ghat', '1c1a20', weave=.30, sheen=.35, noise_=70); BROW = cloth_mat('gbrow', '121014', weave=.5, sheen=.2)
        s.root = empty('grump'); s.b = b = empty('b', s.root, (0, 0, .5)); s.legs, s.arms = [], []; fuzz = lambda o, n, colour=full, L=.020: fluff(o, n, colour, L)
        fuzz(sculpt(E((0, .0, .16), (.58, .50, .42)) + E((0, .02, .50), (.44, .38, .36)), FELT, b, voxel=.028, smooth=12, colour=full), 26000)
        for q in (-1, 1):
            l = empty('leg', b, (q * .27, 0, -.02)); toes = lambda c, q=q: np.c_[c[:, 0], c[:, 1] + .045 * sum(np.exp(-((c[:, 0] - q * (.07) - x) / .022) ** 2) for x in (-.10, .10)) * step(-c[:, 1], .26, .40) , np.maximum(c[:, 2], -.46)]
            fuzz(sculpt(limb([(-q * .03, 0, .12), (q * .03, 0, -.2)], [.20, .175]) + E((q * .07, -.13, -.36), (.255, .31, .15)), FELT, l, voxel=.02, smooth=8, colour=full, warp=toes), 14000); s.legs.append(l)
            a = empty('arm', b, (q * .36, -.02, .50)); fuzz(sculpt((limb([(0, 0, 0), (q * .28, -.04, -.18), (q * .40, -.10, -.42)], [.13, .135, .125]) + E((q * .41, -.13, -.54), (.155, .15, .17)) + limb([(q * .31, -.24, -.46), (q * .26, -.30, -.58)], [.066, .062]) if q < 0 or not hip else limb([(0, 0, .02), (.33, .0, -.12), (.47, -.04, -.24)], [.13, .13, .125]) + limb([(.47, -.04, -.24), (.38, -.18, -.40), (.25, -.30, -.46)], [.125, .115, .12]) + E((.22, -.34, -.47), (.15, .12, .13)) + limb([(.24, -.36, -.40), (.16, -.42, -.32)], [.06, .055])), FELT, a, voxel=.02, smooth=7, colour=full), 12000); s.arms.append(a)
        K1 = lambda r, k: np.tile(rgb('1d1a22'), (len(r), 1)); ring = [(.50 * math.sin(a), .02 - .47 * math.cos(a), .72 + .05 * math.cos(a)) for a in np.linspace(math.pi, 3 * math.pi, 30)]; knit(ring, [.20, .215, .215, .20], 44, b, K1, flat=1, up=(0, 0, 1), rib=4, n=200); knit([(-.10, -.50, .74), (-.24, -.66, .60), (-.34, -.74, .30), (-.38, -.74, .0)], [.13, .17, .175, .17], 40, b, K1, flat=.42, up=(0, 1, 0), rib=4, n=90)
        for i_ in range(9): x = -.38 + (i_ - 4) * .036; tube([(x, -.74 + .02 * (i_ % 2), .02), (x - .01, -.76, -.07), (x - .02 + .01 * (i_ % 3), -.75, -.17)], .017, mat_of(rgb('1d1a22')), b, n=10, seg=8)
        s.head = h = empty('head', b, (0, -.05, 1.32)); arcz = lambda x: -.30 - .62 * np.maximum(0, abs(x) - .02) ** 1.8 * 1.35
        sk = E((0, .02, .06), (.82, .70, .72)) + E((0, -.02, -.20), (.84, .70, .56)) + E((0, -.26, -.50), (.50, .48, .26))
        def face(c): k = c[:, 1] < -.2; return np.c_[c[:, 0], c[:, 1] + k * .035 * np.exp(-(c[:, 0] / .020) ** 2) * step(c[:, 2], .20, .34) * (1 - step(c[:, 2], .50, .66)), c[:, 2]]
        mz = lambda x: -.34 - 1.05 * np.maximum(0, abs(x) - .06) ** 1.9 + .06 * x
        sk = E((0, .02, .06), (.82, .70, .72)) + E((0, -.02, -.20), (.84, .70, .56)) + E((0, -.20, -.44), (.56, .46, .28)); H = sculpt(sk, FELT, h, voxel=.018, smooth=10, colour=full, warp=face); s.bvh = tree_of(H); fuzz(H, 70000); t = sculpt(sk, FELT, h, voxel=.04, smooth=10); s.sm = tree_of(t); bpy.data.objects.remove(t)
        gz = lambda x: -.44 + .62 * (x - .02) ** 2 + .16 * x; s.M = {n_: tube([(x, front(s.bvh, x, fz(x), .004), fz(x)) for x in np.linspace(a_, b_, 24)], .022, THREAD, h, radii=[.6, 1, 1, 1, .6], n=60) for n_, fz, a_, b_ in (('frown', mz, -.47, .47), ('grin', gz, -.40, .50))}; TO = cloth_mat('gtooth', 'fffaf0', weave=.3); s.teeth = {}
        for n_, x, z in (('frown', .17, mz(.17)), ('grin', .30, gz(.30))): o = add('tooth', [(x - .055, 0, 0), (x + .055, 0, 0), (x + .038, 0, .085), (x, 0, .122), (x - .038, 0, .085)], [(0, 1, 2, 3, 4)], TO, h, (0, front(s.sm, x, z + .05, .026), z + .004), smooth=False); m = o.modifiers.new('t', 'SOLIDIFY'); m.thickness = .035; bevel(o, .012, 3); s.teeth[n_] = o
        CK = cloth_mat('gcheek', 'e0383a', weave=.45, noise_=70)
        for q in (-1, 1): patch(s.sm, CK, h, q * .60, -.20, .125, .135, thick=.03, lift=.018)
        s.nose = sculpt(E((0, 0, 0), (.225, .20, .175)), FELT, h, (0, front(s.sm, 0, .0) - .10, .0), voxel=.02, smooth=6, colour=full); fuzz(s.nose, 9000)
        LID = cloth_mat('glid', '7fae22', weave=.4); GB = mat('gbead', '140a08', .20, coat=.5, spec=.5); s.eyes, s.brows, s.ears, s.lids = [], [], [], []
        for q in (-1, 1):
            e = empty('eye', h); ball(.135, GB, e, (0, .02, 0), (1, .62, 1)); ball(.026, mat('glint', 'ffffff', .3, emit=1.1), e, (-.045, -.070, .028), (1.2, .4, .9), seg=20); s.eyes.append((e, q))
            L_ = [(.152 * math.cos(a) , .152 * math.sin(a)) for a in np.linspace(0, math.pi / 2, 10)]; ld = lathe(L_, LID, e, (0, .02, 0), seg=48, rot=(0, 0, 0)); ld.scale = (1, .66, 1); s.lids.append(ld)
            br = empty('brow', h); n = 26; xs = np.linspace(-.29, .29, n); z0 = .035 * (1 - (xs / .29) ** 2); vs = []   # a thick felt strip, cut square, bent round the head
            s.brows.append((br, q)); s.strip(br, q, BROW)
            e = empty('ear', h, (q * .78, .05, -.02)); rr = lambda c, q=q: np.hypot((c[:, 0] - q * .19) / .17, (c[:, 2] - .03) / .18); cup = lambda c, rr=rr: np.c_[c[:, 0], c[:, 1] + (c[:, 1] < .02) * .13 * (1 - step(rr(c), .55, .98)), c[:, 2]]
            fuzz(sculpt(E((q * .18, 0, .04), (.235, .10, .235)) + limb([(-q * .06, 0, -.04), (q * .1, 0, -.02)], [.13, .15]), FELT, e, voxel=.017, smooth=7, warp=cup, colour=lambda c, rr=rr: mix(full(c), GD, .5 * (c[:, 1] < .06) * (1 - step(rr(c), .5, 1)))), 9000); s.ears.append(e)
        s.hat = t = empty('hat', h, (.15, .06, .50)); t.rotation_euler = (-.10, .30, 0); t.scale = (1.03,) * 3; black = lambda c: np.tile(rgb('26232a'), (len(c), 1))
        o = lathe([(0, .02), (.52, .0), (.70, -.03), (.84, .0), (.885, .035), (.87, .075), (.72, .06), (.55, .075), (.515, .12), (.50, .5), (.555, .86), (.565, .90), (.545, .925), (.4, .935), (0, .925)], HAT, t, seg=96); lathe([(.518, .10), (.538, .11), (.526, .33), (.500, .34)], mat('hband', 'd4127e', .45, sheen=.4, bump=.1, scale=80), t, seg=96)
        HO = cloth_mat('holly', '1f8a3a', weave=.4); lf = [(0, -.20), (.05, -.15), (.13, -.15), (.085, -.06), (.15, -.01), (.085, .05), (.11, .13), (.04, .15), (0, .25)]; lf = lf + [(-x, z) for x, z in lf[-2:0:-1]]; g = empty('hollyg', t, (.36, -.46, .20)); g.rotation_euler = (0, 0, .62)
        for a, x, z in ((.25, .0, .17), (2.1, .15, -.05), (-1.15, -.14, .02)):
            o = add('leaf', [(X, -.02 - .05 * abs(X) * 4 * .5, Z) for X, Z in lf] + [(0, -.05, 0)], [(i, (i + 1) % len(lf), len(lf)) for i in range(len(lf))], HO, g, (x, -.03, z), smooth=False); o.rotation_euler = (0, a, 0); m = o.modifiers.new('t', 'SOLIDIFY'); m.thickness = .02
        ball(.082, mat('berry', 'd3124e', .35, coat=.4), g, (.03, -.10, .03), seg=36); s.set()
    def strip(s, br, q, m):
        n = 30; xs = np.linspace(-.29, .29, n); vs = []
        for x in xs:
            X, zc = q * .37 + q * x, .215 + .025 * (1 - (x / .29) ** 2) + (.13 if q < 0 else .10) * (x / .29) + (0 if q < 0 else .075); h = .070 - .010 * abs(x) / .29; y = [front(s.sm, X, zc + k * h * .6) for k in (-1, 1)]
            for z, yy, l in ((zc - h, y[0], .0), (zc - h, y[0], .10), (zc + h, y[1], .085), (zc + h, y[1], .0)): vs.append((X, yy - l + .015, z))
        o = add('strip', vs, [(i * 4 + k, i * 4 + (k + 1) % 4, i * 4 + 4 + (k + 1) % 4, i * 4 + 4 + k) for i in range(n - 1) for k in range(4)] + [(0, 1, 2, 3), tuple((n - 1) * 4 + k for k in (3, 2, 1, 0))], m, br); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); bevel(o, .016, 3); return o
    def set(s, look=(0, 0), shut=.45, sly=0, wide=0, blink=0, mouth='frown', **_):
        shut = clamp((shut - .45) * 1.8)
        for n_ in s.M: show(s.M[n_], n_ == mouth); show(s.teeth[n_], n_ == mouth)
        for (e, q), ld in zip(s.eyes, s.lids): seat(s.sm, e, q * .36 + look[0] * .35, .065 + look[1] * .35, .03); k = max(blink, shut * (1 - wide)); show(ld, k > .05); ld.rotation_euler = (.9 - 1.5 * k + .45, 0, 0)
        for br, q in s.brows: br.location.z = .11 * wide - .03 * sly * (q < 0) + .03 * sly * (q > 0)

SATINP = lambda n, h: mat(n, h, .34, sheen=.4, aniso=.5, spec=.55, bump=.05, scale=70)
def keep(m, k):   # holds its own colour a little against the light bounced off a strong wall
    p = m.node_tree.nodes['Principled BSDF']; p.inputs['Emission Color'].default_value = p.inputs['Base Color'].default_value; p.inputs['Emission Strength'].default_value = k; return m
def bigbow(m, parent, loc, k=1.0):
    """Wide satin: two full loops each side, a wrapped knot, and swallow tails that fall over the lid."""
    g0 = empty('bow', parent, loc); g = empty('bw', g0); g.scale = (k,) * 3; n, c = 60, 17; v = np.linspace(-1, 1, c)
    for q in (-1, 1):
        for L, H, wd, tilt, yaw, y0, z0 in ((.98, .40, .40, .42, -.50, .06, .14), (.80, .31, .34, .06, -.50, -.22, .05), (.80, .34, .36, .20, .55, .16, .06)):
            u = np.linspace(0, 2 * math.pi, n); o = (1 - np.cos(u)) / 2; x = L * o ** .92; z = H * np.sin(u) * np.sin(u / 2) ** .7 * 1.15; P = np.zeros((n, c, 3)); tx, tz = np.gradient(x), np.gradient(z); l = np.hypot(tx, tz) + 1e-6
            for j in range(c): f = .045 * np.cos(v[j] * 7) * (1 - o) ** 1.5 + .02 * v[j] ** 2 * o; y = v[j] * wd * (.30 + .70 * np.minimum(1, o * 1.6) ** .7); X_, Z_ = x - tz / l * f, z + tx / l * f; P[:, j] = np.c_[q * (X_ * math.cos(tilt) - Z_ * math.sin(tilt)), y, X_ * math.sin(tilt) + Z_ * math.cos(tilt)]
            o_ = cloth(P, m, g, thick=.016); o_.rotation_euler.z = q * yaw; o_.location = (0, y0, z0 + .06)
        u = np.linspace(0, 1, 30); P = np.zeros((30, c, 3))
        for j in range(c): cut = u * (1 - .15 * (1 - abs(v[j]))); P[:, j] = np.c_[q * (.05 + .92 * cut), v[j] * (.07 + .15 * np.minimum(1, u * 2.2)), .10 + .15 * np.sin(cut * 3.0) - .13 * cut + .02 * np.cos(v[j] * 5 + cut * 6) * (1 - cut * .5)]
        o_ = cloth(P, m, g, thick=.016); o_.rotation_euler.z = q * -.95; o_.location.y = -.12
    sculpt(E((0, -.22, .16), (.17, .26, .16)) + E((0, -.34, .17), (.145, .17, .15)), m, g, voxel=.018, smooth=5); return g0
class Present:
    """refs3/cast-picks 8 and 9: crisp plain paper, teal lid, a huge satin bow, big glossy eyes; or horns, a tail and a plan."""
    def __init__(s, naughty=False):
        PA = keep(mat('pap', 'ffc62e', .45, coat=.10, bump=.08, scale=4.5), .22); LD = keep(mat('plid', '22b5a6', .40, coat=.12, bump=.06, scale=5), .12); PK = SATINP('pbow', 'ff4f93' if not naughty else 'ee3a8c'); TL = SATINP('pband', '1fa89a'); s.root = empty('present'); s.b = b = empty('b', s.root); X, Y, Z = 2.0, 1.85, 1.95; box((X, Y, Z), PA, b, (0, 0, Z / 2), .045, 5); H = .36
        box((X + .16, Y + .16, H), LD, b, (0, 0, Z - H / 2 + .06), .045, 5); BD = TL if not naughty else PK; w = .34
        if not naughty: box((w, Y + .03, Z - .02), TL, b, (0, 0, Z / 2 - .01), .012, 3)
        box((w, Y + .19, H + .03), BD, b, (0, 0, Z - H / 2 + .06), .035, 4); box((X + .19, w, H + .03), BD, b, (0, 0, Z - H / 2 + .06), .035, 4); s.bow = bigbow(PK, b, (0, -.10, Z + .06), 1.12 if not naughty else .74); y = -Y / 2; f = s.face = empty('face', b, (0, y - .004, .92)); BLK = mat('pblack', '100c12', .30, coat=.25, spec=.4); GL = mat('pglint', 'ffffff', .3, emit=1.4); LN = mat('pline', '16121a', .5); CH = mat('pcheek', 'fb6a5c', .7)
        dot = lambda r, m, x, z, sx=1, sz=1, d=.02: ball(r, m, f, (x, -d * .2, z), (sx, d / r, sz), seg=48); line = lambda pts, r, rad=None: tube([(x, -.018, z) for x, z in pts], r, LN, f, radii=rad or [.45, 1, 1, .45], n=40, flat=1)
        if not naughty:
            for q in (-1, 1):
                dot(.20, BLK, q * .46, .12, .92, 1.08, .055); dot(.058, GL, q * .46 - .065, .215, 1, 1.1, .022).location.y = -.052; dot(.030, GL, q * .46 + .07, .05, 1, 1, .016).location.y = -.054; dot(.145, CH, q * .66, -.20, 1.2, .72, .014)
                [line([(q * (.46 + .15 * math.cos(a) * 1.1), .12 + .20 * math.sin(a)), (q * (.46 + .24 * math.cos(a) * 1.1), .13 + .29 * math.sin(a))], .017, [1, .4]) for a in (.35, .75, 1.12)]; line([(q * .34, .44), (q * .44, .485), (q * .56, .46)], .024)
            line([(-.17, -.17), (-.09, -.255), (0, -.28), (.09, -.255), (.17, -.17)], .024, [.5, 1, 1, 1, .5])
        else:
            dot(.20, mat('pwhite', 'ffffff', .2, coat=.6), -.42, .10, 1, .98, .05); dot(.118, mat('piris', '17a79b', .2, coat=.6), -.37, .075, 1, 1, .058); dot(.058, BLK, -.36, .07, 1, 1, .066); dot(.024, GL, -.40, .115, 1, 1, .072)
            LIDM = mat('pel', 'f3ab14', .45, coat=.1); n = 24; vs = [(-.42, -.066, .34)] + [(-.42 + .225 * math.cos(a), -.066, .10 + .225 * math.sin(a)) for a in np.linspace(math.radians(-8), math.radians(150), n)]; o = add('halflid', vs, [(0, i, i + 1) for i in range(1, n)] + [(1, 0, n)][:0], LIDM, f, smooth=False); o.data.clear_geometry(); P = [(-.42 + .225 * math.cos(a), .10 + .222 * math.sin(a)) for a in np.linspace(math.radians(2), math.radians(158), n)]; o.data.from_pydata([(x, -.070, z) for x, z in P], [], [tuple(range(n))]); m = o.modifiers.new('t', 'SOLIDIFY'); m.thickness = .062; m.offset = 0
            line([(P[-1][0] - .015, P[-1][1]), (-.42, .145), (P[0][0] + .02, P[0][1])], .026).location.y = -.080
            line([(.24, .04), (.36, .125), (.48, .125), (.63, .03)], .032, [.5, 1, 1, .5]); [line([(x, z), (x + .07, z + d)], .017, [1, .4]) for x, z, d in ((.60, .06, .055), (.55, .10, .085))]
            for p in ([(-.70, .47), (-.52, .43), (-.33, .33), (-.17, .22)], [(.18, .27), (.32, .42), (.50, .50), (.70, .47)]): line(p, .050, [.35, 1, 1.15, .7])
            line([(-.34, -.22), (-.15, -.33), (.10, -.34), (.33, -.23), (.47, -.06)], .028, [.4, 1, 1.1, 1, .5]); line([(.40, -.065), (.47, -.05), (.53, -.065)], .024); [dot(.13, CH, q * .72, -.17, 1.05, .85, .014) for q in (-1, 1)]
            HO = mat('phorn', 'ff8a1c', .22, coat=.9, sss=.08); 
            for q in (-1, 1):   # fat ridges, stacked to a point
                n = 150; u = np.linspace(0, 1, n); C = np.c_[q * (.40 * np.sin(u * 2.75)), 0 * u, 1.12 * u ** .92]; r = .235 * (1 - u ** 2.2) ** .75 + .004; ph = u * 8.5; r = r * (.86 + .14 * abs(np.sin(ph * math.pi)) ** .5) if True else r; tube([tuple(c) for c in C], 1, HO, b, (q * .64, -.34, Z - .02), radii=list(r), n=n, seg=40, capk=.3) if 'capk' in tube.__code__.co_varnames else tube([tuple(c) for c in C], 1, HO, b, (q * .64, -.34, Z - .02), radii=list(r), n=n, seg=40)
            TA = mat('ptail', '7b3fb0', .4, coat=.3); tube([(X / 2 - .05, .2, .30), (X / 2 + .28, .1, .26), (X / 2 + .50, 0, .52), (X / 2 + .58, 0, .86)], .045, TA, b); o = add('tip', [(-.17, 0, 0), (.17, 0, 0), (0, 0, .30), (0, 0, .04)], [(0, 3, 2), (3, 1, 2)], TA, b, (X / 2 + .585, 0, .84), smooth=False); m = o.modifiers.new('t', 'SOLIDIFY'); m.thickness = .09; m.offset = 0; bevel(o, .02, 3); o.rotation_euler.y = .12
