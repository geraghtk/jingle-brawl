"""How every wardrobe piece fits every v2 rider, measured: for each rider and each hat, scarf and goggles, the piece is
fitted (v2/wardrobe_fit.py) and compared with the rider's body in the rest pose.

  blender --background --python tools/art/snowcross/v2/wardrobe_check.py -- [--kinds elf,reindeer] [--pieces hat_pom]

Prints, per rider and piece: `gap`, how far the piece's nearest point stands off the body (a hat or a scarf that rests
on the body has a gap near 0; more than ~1.5 cm floats), and `in`, the piece's points buried inside the body, by the
body part's material, with the deepest (where the body would show through the piece, or the piece vanish into it).
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wardrobe_fit as W  # noqa: E402

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def arg(name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


REVIEW = r'C:\Users\Kevin\Art\yd-3d-review'
KINDS = arg('--kinds', 'elf,polar_bear,penguin,snowman,gingerbread,reindeer').split(',')
RIDERS = arg('--riders')  # flat export directory, e.g. web/public/art/snowcross
WARDROBE = arg('--wardrobe', os.path.join(REVIEW, 'wardrobe', 'wardrobe.glb'))
ONLY = arg('--pieces')
SLOTS = ('hat', 'scarf', 'goggles')


def gl_to_bl(v):
    return Vector((v[0], -v[2], v[1]))


def islands(ob):
    """The body's separate closed parts: (material name, BVH tree, face count)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.transform(ob.matrix_world)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    seen = set()
    out = []
    mats = [m.name.split('.')[0] if m else '?' for m in ob.data.materials]
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        stack, group = [f0], []
        seen.add(f0.index)
        while stack:
            f = stack.pop()
            group.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        stack.append(g)
        vs = {}
        polys = []
        for f in group:
            polys.append([vs.setdefault(v.index, len(vs)) for v in f.verts])
        co = [None] * len(vs)
        for vi, k in vs.items():
            co[k] = bm.verts[vi].co.copy()
        count = {}
        for f in group:
            count[f.material_index] = count.get(f.material_index, 0) + 1
        mat = mats[max(count, key=count.get)] if mats else '?'
        out.append((mat, BVHTree.FromPolygons(co, polys), len(group)))
    bm.free()
    return out


RAYS = [Vector((0.31, 0.27, 0.91)).normalized(), Vector((-0.52, 0.61, -0.6)).normalized()]


def inside_of(tree, p):
    """Inside a closed part: an odd number of crossings along a ray, on both of two rays."""
    votes = 0
    for d in RAYS:
        n, o = 0, p.copy()
        while n < 40:
            loc, nrm, idx, dist = tree.ray_cast(o, d, 2.0)
            if loc is None:
                break
            n += 1
            o = loc + d * 1e-5
        votes += n % 2
    return votes == 2


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before]


bpy.ops.wm.read_factory_settings(use_empty=True)
wobs = load(WARDROBE)
pieces = {o.name: o for o in wobs if o.type == 'MESH'}
base = {n: [o.matrix_world @ v.co for v in o.data.vertices] for n, o in pieces.items()}
for kind in KINDS:
    objs = load(os.path.join(RIDERS or os.path.join(REVIEW, kind), kind + '.glb'))
    rig = next(o for o in objs if o.type == 'ARMATURE')
    body = [o for o in objs if o.type == 'MESH' and len(o.data.materials)]
    isl = [i for o in body for i in islands(o)]
    print('==', kind, len(isl), 'body parts')
    for slot in SLOTS:
        for name in W.PIECES[slot]:
            if ONLY and name not in ONLY.split(','):
                continue
            f = W.fit_of(kind, slot, name)
            sx, sy, sz = f['scale']
            P = rig.data.bones[W.FIT_BONES[slot]].head_local.copy()
            M = Matrix.Translation(P + gl_to_bl(f['offset'])) @ Matrix.Diagonal((sx, sz, sy, 1.0)) @ Matrix.Translation(-P)
            pts = [M @ p for p in base[name]]
            gap = 9.0
            inside = {}
            for p in pts:
                best = 9.0
                for mat, tree, nf in isl:
                    loc, nrm, idx, d = tree.find_nearest(p, 0.15)
                    if loc is None:
                        continue
                    if inside_of(tree, p):
                        c, dmax = inside.get(mat, (0, 0.0))
                        inside[mat] = (c + 1, max(dmax, d))
                        best = 0.0
                    else:
                        best = min(best, d)
                gap = min(gap, best)
            txt = ', '.join('%s %d/%.3f' % (m, c, d) for m, (c, d) in sorted(inside.items(), key=lambda kv: -kv[1][1]))
            print('%-12s %-16s gap %.3f  in(%d pts): %s' % (kind, name, gap if gap < 9 else -1, len(pts), txt or '-'))
    for o in objs:
        bpy.data.objects.remove(o)
