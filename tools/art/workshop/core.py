"""Film 2, the shared tools: materials, sculpted bodies, fur, knitting, satin, the set, light and camera.
Everything is built from numbers, so any scene can be rebuilt. Scenes import kit2 (the cast), which imports this."""
import bpy, bmesh, sys, math, random, json, os
import numpy as np
from mathutils import Vector, Matrix, Euler, noise
from mathutils.bvhtree import BVHTree
A = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['.', '0', '0']
OUT, F0, F1 = A[0], int(A[1]), int(A[2]); STEP = int(A[3]) if len(A) > 3 and A[3].isdigit() else 1
HERE = ''
opt = lambda k, d: type(d)(A[A.index('--' + k) + 1]) if '--' + k in A else d
W, SPP, FUR = opt('w', 1920), opt('spp', 64), opt('fur', 1.0)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; col = sc.collection; rng = np.random.default_rng(7); random.seed(7)

# ---- colour and materials ----
def lin(h):
    c = [int(h[i:i+2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c) + (1,)
rgb = lambda h: np.array(lin(h)[:3])
def mat(name, h, rough=.5, sheen=0, coat=0, metal=0, sss=0, bump=0, scale=30, trans=0, emit=0, spec=.5, aniso=0, attr=None, img=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; n = m.node_tree.nodes; l = m.node_tree.links; p = n['Principled BSDF']; I = p.inputs
    I['Base Color'].default_value = lin(h); I['Roughness'].default_value = rough; I['Metallic'].default_value = metal; I['Specular IOR Level'].default_value = spec
    I['Sheen Weight'].default_value = sheen; I['Sheen Roughness'].default_value = .4; I['Coat Weight'].default_value = coat; I['Coat Roughness'].default_value = .06; I['Anisotropic'].default_value = aniso
    if sss: I['Subsurface Weight'].default_value = sss; I['Subsurface Radius'].default_value = (.12, .06, .04); I['Subsurface Scale'].default_value = .6
    if trans: I['Transmission Weight'].default_value = trans
    if emit: I['Emission Color'].default_value = lin(h); I['Emission Strength'].default_value = emit
    if attr: a = n.new('ShaderNodeAttribute'); a.attribute_name = attr; l.new(a.outputs['Color'], I['Base Color'])
    if img: t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(img, check_existing=True); t.extension = 'EXTEND'; l.new(t.outputs['Color'], I['Base Color'])
    if bump:
        c = n.new('ShaderNodeTexCoord'); t = n.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = scale; t.inputs['Detail'].default_value = 5
        b = n.new('ShaderNodeBump'); b.inputs['Strength'].default_value = bump; b.inputs['Distance'].default_value = .02
        l.new(c.outputs['Object'], t.inputs['Vector']); l.new(t.outputs['Fac'], b.inputs['Height']); l.new(b.outputs['Normal'], I['Normal'])
    return m
def furmat(name, rough=.45):   # strands coloured by their own 'col'
    m = mat(name, 'ffffff', rough, attr='col', sheen=0, spec=.35); return m

# ---- objects ----
def empty(name, parent=None, loc=(0, 0, 0)):
    o = bpy.data.objects.new(name, None); col.objects.link(o); o.location = loc; o.parent = parent; return o
def add(name, vs, fs, m, parent=None, loc=(0, 0, 0), smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata(vs, [], fs); o = bpy.data.objects.new(name, me); return done(o, m, parent, loc, smooth)
def done(o, m, parent=None, loc=None, smooth=True):
    if o.name not in col.objects: col.objects.link(o)
    if m: o.data.materials.clear(); o.data.materials.append(m)
    o.parent = parent
    if loc is not None: o.location = loc
    if smooth and o.type == 'MESH': o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons))
    return o
def bevel(o, w, seg=4): b = o.modifiers.new('b', 'BEVEL'); b.width = w; b.segments = seg; b.limit_method = 'ANGLE'; o.modifiers.new('w', 'WEIGHTED_NORMAL'); return o
def box(size, m, parent, loc=(0, 0, 0), bev=.06, seg=5):
    x, y, z = [s / 2 for s in size]; return bevel(add('box', [(a, b, c) for a in (-x, x) for b in (-y, y) for c in (-z, z)], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], m, parent, loc), bev, seg)
def ball(r, m, parent, loc=(0, 0, 0), scale=(1, 1, 1), rot=(0, 0, 0), seg=64):
    vs, fs = [], []; R = seg // 2
    for i in range(R + 1):
        a = math.pi * i / R
        for k in range(seg): b = 2 * math.pi * k / seg; vs.append((r * math.sin(a) * math.cos(b), r * math.sin(a) * math.sin(b), r * math.cos(a)))
    for i in range(R):
        for k in range(seg): fs.append((i * seg + k, (i + 1) * seg + k, (i + 1) * seg + (k + 1) % seg, i * seg + (k + 1) % seg))
    o = add('ball', vs, fs, m, parent, loc); o.scale = scale; o.rotation_euler = rot; return o
def lathe(prof, m, parent=None, loc=(0, 0, 0), seg=96, sub=1, rot=(0, 0, 0)):
    vs, fs = [], []; n = len(prof)
    for k in range(seg): a = 2 * math.pi * k / seg; vs += [(r * math.cos(a), r * math.sin(a), z) for r, z in prof]
    for k in range(seg):
        for i in range(n - 1): a, b = k * n + i, ((k + 1) % seg) * n + i; fs.append((a, b, b + 1, a + 1))
    o = add('lathe', vs, fs, m, parent, loc); o.rotation_euler = rot
    if sub: s = o.modifiers.new('s', 'SUBSURF'); s.levels = s.render_levels = sub
    return o
def cyl(r, d, m, parent, loc=(0, 0, 0), rot=(0, 0, 0), bev=.03, r2=None):
    r2 = r if r2 is None else r2; b = bev; return lathe([(0, -d / 2), (r - b * 1.2, -d / 2), (r - b * .3, -d / 2 + b * .3), (r, -d / 2 + b * 1.2), (r2, d / 2 - b * 1.2), (r2 - b * .3, d / 2 - b * .3), (r2 - b * 1.2, d / 2), (0, d / 2)], m, parent, loc, 72, 1, rot)
def torus(R, r, m, parent, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    n = 20; o = lathe([(R + r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)], m, parent, loc, 80, 0, rot); o.scale = scale; return o
def spline(pts, n):   # n points along a smooth curve through pts
    P = np.array(pts, float); k = len(P); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for t in np.linspace(0, k - 1 - 1e-6, n): i = int(t); u = t - i; a, b, c, d = Q[i:i+4]; out.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3))
    return np.array(out)
def tube(pts, r, m, parent, loc=(0, 0, 0), radii=None, n=48, seg=20, flat=1, up=(0, 1, 0), caps=True):
    P = spline(pts, n); R = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(radii)), radii) * r if radii else np.full(n, r); vs, fs = [], []; U = np.array(up, float)
    for i in range(n):
        d = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]; d /= np.linalg.norm(d) + 1e-9; s = np.cross(d, U); s /= np.linalg.norm(s) + 1e-9; w = np.cross(s, d)
        for k in range(seg): a = 2 * math.pi * k / seg; vs.append(P[i] + R[i] * (math.cos(a) * s + math.sin(a) * w * flat))
    for i in range(n - 1):
        for k in range(seg): fs.append((i * seg + k, i * seg + (k + 1) % seg, (i + 1) * seg + (k + 1) % seg, (i + 1) * seg + k))
    for e, q in ((0, P[0]), (n - 1, P[-1])) if caps else ():   # round ends
        d = P[e] - P[1 if e == 0 else n - 2]; d /= np.linalg.norm(d) + 1e-9; prev = e * seg
        for a in (.45, .9, 1.25):
            c = len(vs)
            for k in range(seg): v = np.array(vs[e * seg + k]) - q; vs.append(q + v * math.cos(a) + d * R[e] * math.sin(a) * .9)
            for k in range(seg): f = (prev + k, prev + (k + 1) % seg, c + (k + 1) % seg, c + k); fs.append(f[::-1] if e == 0 else f)
            prev = c
        fs.append(tuple(range(prev, prev + seg)))
    return add('tube', vs, fs, m, parent, loc)

# ---- sculpted bodies: many lumps, melted into one skin ----
def E(c, r, rot=(0, 0, 0)): return [(c, r if isinstance(r, tuple) else (r,) * 3, rot)]
def limb(pts, radii, n=None):
    L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:])); n = n or max(6, int(L / (min(radii) * .3))); P = spline(pts, n); R = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(radii)), radii); return [(tuple(p), (r,) * 3, (0, 0, 0)) for p, r in zip(P, R)]
def sculpt(parts, m, parent, loc=(0, 0, 0), voxel=.03, smooth=10, colour=None, warp=None):
    bm = bmesh.new()
    for c, r, rot in parts: bmesh.ops.create_icosphere(bm, subdivisions=5 if max(r) > .3 else 4 if max(r) > .14 else 3, radius=1, matrix=Matrix.Translation(c) @ Euler(rot).to_matrix().to_4x4() @ Matrix.Diagonal((*r, 1)))
    me = bpy.data.meshes.new('sculpt'); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new('sculpt', me); col.objects.link(o)
    q = o.modifiers.new('r', 'REMESH'); q.mode = 'VOXEL'; q.voxel_size = voxel; q = o.modifiers.new('s', 'SMOOTH'); q.factor = .5; q.iterations = smooth
    dg = bpy.context.evaluated_depsgraph_get(); new = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); o.data = new
    n = len(new.vertices); co = np.empty(n * 3); new.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    if warp: co = warp(co); new.vertices.foreach_set('co', co.ravel()); new.update()
    if colour is not None:
        a = new.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[colour(co), np.ones(n)].ravel())
    return done(o, m, parent, loc)
step = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1))
def mix(a, b, k): return a * (1 - k[:, None]) + b * k[:, None]
near = lambda co, c, r: 1 - step(np.linalg.norm((co - np.array(c)) / np.array(r), axis=1), .8, 1.15)

def fur(o, n, length, colour, comb=(0, 0, -1), lay=.7, m=None, thick=.006, curl=.12, clump=.35, k=5, keep=None, vary=.36):
    """Strands on a mesh. length and colour are functions of the root points; `lay` is how flat they are combed."""
    n = int(n * FUR); me = o.data; me.calc_loop_triangles(); T = np.array([t.vertices[:] for t in me.loop_triangles]); V = np.array([v.co[:] for v in me.vertices]); N = np.array([v.normal[:] for v in me.vertices])
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; ar = np.linalg.norm(np.cross(b - a, c - a), axis=1); t = rng.choice(len(T), n, p=ar / ar.sum()); u = rng.random((n, 2)); f = u.sum(1) > 1; u[f] = 1 - u[f]; w = np.c_[1 - u.sum(1), u]
    P = (V[T[t]] * w[:, :, None]).sum(1); Q = (N[T[t]] * w[:, :, None]).sum(1); Q /= np.linalg.norm(Q, axis=1)[:, None] + 1e-9
    if keep is not None: s = keep(P) > rng.random(n); P, Q = P[s], Q[s]; n = len(P)
    L = length(P) * (.75 + .5 * rng.random(n)); C = np.array(comb(P) if callable(comb) else np.tile(comb, (n, 1)), float); C -= (C * Q).sum(1)[:, None] * Q; C /= np.linalg.norm(C, axis=1)[:, None] + 1e-6
    # neighbours lean together: a slow noise shared by strands that grow near each other
    g = np.array([noise.noise_vector(Vector(p * 7)) for p in P]) * clump + rng.normal(0, curl, (n, 3)); D0 = Q * (1 - lay * .55) + C * lay * .6 + g * .5; D1 = Q * (1 - lay) * .5 + C * (lay + .1) + g
    D0 /= np.linalg.norm(D0, axis=1)[:, None]; D1 /= np.linalg.norm(D1, axis=1)[:, None]; s = np.linspace(0, 1, k)[None, :, None]
    X = P[:, None] - Q[:, None] * .01 + L[:, None, None] * (D0[:, None] * (s - .5 * s * s) + D1[:, None] * .5 * s * s)
    h = bpy.data.hair_curves.new('fur'); h.add_curves([k] * n); h.position_data.foreach_set('vector', X.astype('f').ravel()); r = h.attributes.new('radius', 'FLOAT', 'POINT'); r.data.foreach_set('value', np.tile(thick * np.array([1, .95, .8, .5, .12])[:k] if k == 5 else thick * np.linspace(1, .1, k), n).astype('f'))
    cc = np.clip(colour(P) * (1 - vary / 2 + vary * rng.random(n))[:, None], 0, 1); q = h.attributes.new('col', 'FLOAT_COLOR', 'CURVE'); q.data.foreach_set('color', np.c_[cc, np.ones(n)].astype('f').ravel())
    H = bpy.data.objects.new('fur', h); col.objects.link(H); h.materials.append(m or FURM); H.parent = o; return H

# ---- knitting: every stitch is there ----
def lobe(seg=8, rings=6):
    vs = [(math.sin(math.pi * i / rings) * math.cos(2 * math.pi * k / seg), math.sin(math.pi * i / rings) * math.sin(2 * math.pi * k / seg), math.cos(math.pi * i / rings)) for i in range(rings + 1) for k in range(seg)]
    return np.array(vs), np.array([(i * seg + k, (i + 1) * seg + k, (i + 1) * seg + (k + 1) % seg, i * seg + (k + 1) % seg) for i in range(rings) for k in range(seg)])
def knit(path, radii, cols, parent, colour, loc=(0, 0, 0), flat=1, up=(0, 1, 0), rib=0, cable=0, n=160, fat=1, m=None):
    """A knitted tube along a path. colour(row 0..1, column 0..1) -> rgb arrays. rib: columns sink in turn. cable: plaits down the front."""
    P = spline(path, n); R = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(radii)), radii); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; U = np.array(up, float)
    s = np.cross(d, U); s /= np.linalg.norm(s, axis=1)[:, None] + 1e-9; w = np.cross(s, d); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1) + abs(np.diff(R)) * .8)]; gauge = 2 * math.pi * np.median(R) / cols; rows = max(3, int(L[-1] / (gauge * .82))); t = np.linspace(0, L[-1], rows, endpoint=False) + L[-1] / rows / 2
    at = lambda X: np.stack([np.interp(t, L, X[:, i]) for i in range(3)], 1); p, S_, W_, D_ = at(P), at(s), at(w), at(d); r = np.interp(t, L, R); ro, co = np.meshgrid(np.arange(rows), np.arange(cols), indexing='ij'); ro, co = ro.ravel(), co.ravel(); LV, LF = lobe(); out, faces, cs = [], [], []; h = L[-1] / rows
    # under the stitches, a dark lining so no light shows through
    for side in (-1, 1):
        a = 2 * math.pi * (co + .5 + side * .23) / cols; g = 2 * math.pi * r[ro] / cols; sink = np.zeros(len(ro))
        if rib: sink = np.where((co // rib) % 2, -.55, .15) * g
        if cable: ph = (a / (2 * math.pi) * cable) % 1; sink = sink + g * .45 * np.maximum(0, np.cos((ph - .5 - .16 * np.sin(ro * .55)) * 2 * math.pi * 1.6)) * (abs(ph - .5) < .36)
        q = np.cos(a)[:, None] * S_[ro] + np.sin(a)[:, None] * W_[ro] * flat; tan = -np.sin(a)[:, None] * S_[ro] + np.cos(a)[:, None] * W_[ro] * flat; tan /= np.linalg.norm(tan, axis=1)[:, None]; nor = np.cross(tan, D_[ro]); nor *= np.sign((nor * q).sum(1))[:, None]
        c = p[ro] + q * r[ro][:, None] + nor * sink[:, None]; ax = D_[ro] * math.cos(.5) + tan * side * math.sin(.5); sd = np.cross(ax, nor)
        v = c[:, None] + LV[None, :, 0:1] * sd[:, None] * (g * .33 * fat)[:, None, None] + LV[None, :, 1:2] * nor[:, None] * (g * .34 * fat)[:, None, None] + LV[None, :, 2:3] * ax[:, None] * (np.full(len(g), h * .86))[:, None, None]
        base = sum(len(x) for x in out); out.append(v.reshape(-1, 3)); faces.append((LF[None] + (np.arange(len(ro)) * len(LV))[:, None, None] + base).reshape(-1, 4)); cs.append(np.repeat(colour(ro / rows, co / cols) * (.9 + .2 * rng.random(len(ro)))[:, None], len(LV), 0))
    V = np.vstack(out); F = np.vstack(faces); me = bpy.data.meshes.new('knit'); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype('f').ravel()); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, 4)); me.update(calc_edges=True)
    q = me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); C = np.clip(np.vstack(cs), 0, 1); q.data.foreach_set('color', np.c_[C, np.ones(len(C))].ravel()); o = done(bpy.data.objects.new('knit', me), m or WOOL, parent, loc)
    ln = tube(path, 1, mat_of(C.mean(0) * .45), o, radii=list(np.array(radii) * .97), n=60, seg=32, flat=flat, up=up, caps=False); return o
_mc = {}
def mat_of(c):
    k = tuple(round(float(x), 2) for x in c)
    if k not in _mc: m = mat('u', 'ffffff', .95); m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*k, 1); _mc[k] = m
    return _mc[k]
def one(h): c = rgb(h); return lambda r, k: np.tile(c, (len(r), 1))
def bands(hs, n): C = np.array([rgb(h) for h in hs]); return lambda r, k: C[(np.floor(r * n) % len(hs)).astype(int)]

# ---- satin ----
def cloth(P, m, parent, loc=(0, 0, 0), thick=.018):   # a grid of points, given a little thickness
    a, b, _ = P.shape; o = add('cloth', P.reshape(-1, 3), [(i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j) for i in range(a - 1) for j in range(b - 1)], m, parent, loc); s = o.modifiers.new('t', 'SOLIDIFY'); s.thickness = thick; s.offset = 0; s = o.modifiers.new('s', 'SUBSURF'); s.levels = s.render_levels = 1; return o
def bow(m, parent, loc=(0, 0, 0), k=1.0, tails=True):
    g = empty('bow', parent, loc); w = empty('bw', g); w.scale = (k,) * 3; n, c = 44, 13; v = np.linspace(-1, 1, c)
    for side in (-1, 1):
        for L, H, wd, yaw, lift, seed in ((1.02, .78, .40, .22, .12, 1), (.72, .56, .34, -.5, .04, 2)):
            u = np.linspace(0, 2 * math.pi, n); x = L * .5 * (1 - np.cos(u)); z = H * .62 * np.sin(u) * (.35 + .65 * (1 - np.cos(u)) / 2) * np.where(u < math.pi, 1, .42) + lift + .34 * x; open_ = np.clip((1 - np.cos(u)) / 2, 0, 1) ** .55; P = np.zeros((n, c, 3))
            tx, tz = np.gradient(x), np.gradient(z); q = np.hypot(tx, tz) + 1e-6; nx, nz = -tz / q, tx / q
            for j in range(c):
                f = (.075 * np.cos(v[j] * 5.2 + seed) + .03 * np.cos(v[j] * 11 + seed * 2)) * (1 - open_ * .72); y = v[j] * wd * (.22 + .78 * open_) + .02 * np.sin(u * 2 + seed)
                P[:, j] = np.c_[(x + nx * f) * side, y, z + nz * f]
            o = cloth(P, m, w); o.rotation_euler.z = side * yaw; o.location.y = -.02 if seed == 1 else -.12
        if tails:
            u = np.linspace(0, 1, 26); P = np.zeros((26, c, 3))
            for j in range(c): cut = u * (1 - .13 * (1 - abs(v[j]))) if True else u; P[:, j] = np.c_[side * (.06 + .78 * cut), v[j] * .19 * (.3 + .7 * np.minimum(1, u * 2.4)), .13 + .13 * np.sin(cut * 3.4) - .1 * cut + .03 * np.cos(v[j] * 5 + cut * 6) * (1 - cut * .5)]
            o = cloth(P, m, w); o.rotation_euler.z = side * -.85; o.location.y = -.1
    K = sculpt(E((0, -.05, .17), (.17, .22, .15)) + E((.05, -.05, .2), (.12, .2, .13)), m, w, voxel=.02, smooth=5); return g

# ---- the set: the site's flat panels, with its halftone dots ----
def panel(name, left, right=None, slant=.16, dots=.10):
    f = f'{HERE}blender2/tex/{name}.png'
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True); w, h = 2400, 1200; y, x = np.mgrid[0:h, 0:w]; a = np.array([int(left[i:i+2], 16) for i in (0, 2, 4)], float); im = np.tile(a, (h, w, 1))
        if right: b = np.array([int(right[i:i+2], 16) for i in (0, 2, 4)], float); im[(x - w / 2) > np.maximum(0, .793 * h - y) * slant * 2] = b
        g = 30; dx, dy = (x + (y // g % 2) * g / 2) % g - g / 2, y % g - g / 2; r = 6.2 * np.clip(1.25 - y / h * .9, 0, 1); k = np.clip(r - np.hypot(dx, dy) + .5, 0, 1)[..., None] * dots; im = im * (1 - k) + 255 * k
        img = bpy.data.images.new(name, w, h); px = np.ones((h, w, 4), 'f'); px[..., :3] = im[::-1] / 255; img.pixels.foreach_set(px.ravel()); img.filepath_raw = f; img.file_format = 'PNG'; img.save()
    return f
P_ = dict(pink='ff3366', teal='18b88a', gold='ffc53d', blue='38b6e6', purple='7a4fd0', navy='1b2238')
def wallmat(img):   # holds the site's colour whatever the lamps do: part of it is its own light, the rest takes the shadows
    m = mat('wall', 'ffffff', .85, img=img, spec=.1); n = m.node_tree.nodes; l = m.node_tree.links; p = n['Principled BSDF']; t = next(x for x in n if x.type == 'TEX_IMAGE'); x = n.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = 'MULTIPLY'; x.inputs[0].default_value = 1; x.inputs[7].default_value = (.42, .42, .42, 1)
    l.new(t.outputs['Color'], x.inputs[6]); l.new(x.outputs[2], p.inputs['Base Color']); l.new(t.outputs['Color'], p.inputs['Emission Color']); p.inputs['Emission Strength'].default_value = .5; WALLS.append(p); return m
WALLS = []
def stage(left, right=None, floor=None, disc=None, wall=9.0, cx=0, R=5.08):
    """A flat halftone wall, its floor in the same colour, and the ring's dark platform."""
    n = 'plain2-' + left + ('-' + right if right else ''); m = wallmat(panel(n, P_[left], P_[right] if right else None, dots=0)); w, h, r = 30, 15, 2.2
    prof = [(wall, z) for z in np.linspace(h, r, 12)] + [(wall - r + r * math.cos(a), r - r * math.sin(a)) for a in np.linspace(0, math.pi / 2, 14)[1:]] + [(y, 0) for y in np.linspace(wall - r - .5, -16, 24)]
    L = np.r_[0, np.cumsum([math.dist(a, b) for a, b in zip(prof, prof[1:])])]; xs = np.linspace(-w, w, 3); vs = [(x, y, z) for y, z in prof for x in xs]; fs = [(i * 3 + j, i * 3 + j + 1, i * 3 + j + 4, i * 3 + j + 3) for i in range(len(prof) - 1) for j in range(2)]; o = add('set', vs, fs, m, None)
    uv = o.data.uv_layers.new(name='uv'); cx = .5
    for p in o.data.polygons:
        for li in p.loop_indices: v = vs[o.data.loops[li].vertex_index]; i = o.data.loops[li].vertex_index // 3; uv.data[li].uv = (cx + v[0] / w * .5, .5 + (h * .32 - L[i] + h * .18) / w)
    if disc: lathe([(0, 0), (R - .18, 0), (R - .06, -.04), (R, -.12), (R, -.5)], mat('disc', '1b2238', .5, coat=.08, spec=.25), None, (cx, 0, .0), 160, 1); lathe([(R - .08, .0), (R - .05, .03), (R + .04, .03), (R + .07, 0), (R + .07, -.1)], mat('rim', 'ffc53d', .25, metal=.9), None, (cx, 0, 0), 160, 1)
    o.location.z = 0 if disc is None else -.42; return o
def lamp(loc, e, size, c='ffffff', aim=(0, 0, 1.4)):
    l = bpy.data.lights.new('l', 'AREA'); l.energy = e; l.color = lin(c)[:3]; l.size = size; o = bpy.data.objects.new('l', l); col.objects.link(o); o.location = loc; o.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return o
LAMPS = [lamp((-6.2, -4.6, 6.4), 860, 2.2, 'fff2e2'), lamp((6.5, -5, 3.6), 95, 5, 'dff0ff'), lamp((3.5, 3.8, 6.4), 520, 2, 'ffffff'), lamp((-4.5, 3.6, 5), 380, 1.6, 'ffe6f0'), lamp((0, 3.5, 9), 300, 7, 'ffffff', (0, 9, 3))]; POWER = [l.data.energy for l in LAMPS]
wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True; BG = wd.node_tree.nodes['Background']; BG.inputs[0].default_value = lin('eef2ff'); BG.inputs[1].default_value = .34
def light(k):
    for l, p in zip(LAMPS, POWER): l.data.energy = p * k
    BG.inputs[1].default_value = .34 * k
    for p in WALLS: p.inputs['Emission Strength'].default_value = .5 * k
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); col.objects.link(cam); sc.camera = cam; cam.data.lens = 50; cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = opt('f', .9)
def look_at(at, to, focus=None):
    cam.location = at; cam.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler(); cam.data.dof.focus_distance = focus or (Vector((to[0], to[1] - .6, to[2])) - Vector(at)).length

# ---- time ----
clamp = lambda x: max(0, min(1, x))
def ease(t, a, b): u = clamp((t - a) / (b - a)); return u * u * (3 - 2 * u)
def pop(t, a, k=9, f=17): return 0 if t < a else 1 - math.exp(-k * (t - a)) * math.cos(f * (t - a))
def hit(t, a, d=.35): return 0 if t < a else math.exp(-(t - a) / d) * math.sin(min(1, (t - a) / .05) * math.pi / 2)
def arc(t, a, b): return math.sin(clamp((t - a) / (b - a)) * math.pi)
def blinks(t, *at): return max([math.exp(-((t - b) / .055) ** 2) for b in at] + [0])
def every(t, gap=2.3, off=0): return math.exp(-(((t - off) % gap - .1) / .055) ** 2)
def lerp(a, b, u): return tuple(x + (y - x) * u for x, y in zip(a, b))
def show(root, on):
    for o in [root] + list(root.children_recursive): o.hide_render = not on
FURM, WOOL = furmat('fur'), mat('wool', 'ffffff', .92, sheen=.5, attr='col', spec=.2)

def on(root, v): show(root, v); return v
def run(pose, alpha=False):
    sc.render.engine = 'CYCLES'; pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'OPTIX'; pr.get_devices()
    for d in pr.devices: d.use = d.type == 'OPTIX'
    c = sc.cycles; c.device = 'GPU'; c.samples = SPP; c.use_adaptive_sampling = True; c.adaptive_threshold = .02; c.use_denoising = True; c.denoiser = 'OPTIX'; c.max_bounces = 6; c.transparent_max_bounces = 6; c.sample_clamp_indirect = 6; sc.render.use_persistent_data = True; sc.cycles_curves.shape = 'RIBBONS'
    sc.render.resolution_x = W; sc.render.resolution_y = W * 9 // 16; sc.view_settings.view_transform = 'Standard'; sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 95
    import time
    os.makedirs(OUT, exist_ok=True)
    if alpha: sc.render.film_transparent = True; sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
    for f in range(F0, F1 + 1, STEP):
        t0 = time.time(); sc.render.filepath = f'{OUT}/f{f:04d}.' + ('png' if alpha else 'jpg')
        if '--skip' in A and os.path.exists(sc.render.filepath): continue
        pose(f / 30); bpy.ops.render.render(write_still=True); print(f'FRAME {f} {time.time() - t0:.1f}s', flush=True)
