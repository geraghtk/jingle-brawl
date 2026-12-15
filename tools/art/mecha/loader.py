"""Workshop Loader prototype. Build with Blender as described in docs/MODEL_REVIEW.md.
Coordinates are absolute in the unscaled game frame, with +X forward and +Z near.
"""
import os
import sys
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import santa as rig

rig.OUT = os.path.abspath(rig.arg('--out', 'loader.glb'))
rig.COLOURS.update(amber='#ffad09', glass='#78daf5', paper='#ba6436', velvet='#b71c3b',
                   rubber='#172036', light='#fffbbf')


def box(g, p, size, m, bevel=.03, angle=0):
    rig.rbox(g, p, size, m, bevel, Matrix.Rotation(-angle, 3, 'Y'), segs=2)


def oval(g, p, size, m):
    rig.sphere(g, p, 1, m, size, seg=14, rings=9)


def shaft(g, a, b, r, m, tip=None, seg=12):
    d = rig.T(b) - rig.T(a)
    rot = Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix()
    rig.cyl(g, (Vector(a) + Vector(b)) / 2, r, r if tip is None else tip, d.length, m, rot=rot, seg=seg)


def hub(g, x, y, z, s, r):
    for depth, rad, m, seg in [(0, 1, 'rubber', 16), (.045, .74, 'iron', 16), (.08, .47, 'gold', 6)]:
        rig.cyl(g, (x, y, z + s * depth), rad*r, rad*r, .065, m, 'z', seg)


def chassis():
    g = 'body'
    # Belly pan, painted bonnet, coaming and dark seat.
    rig.lathe(g, [(.52, 1.01), (.76, 1.14), (.84, 1.34), (.85, 1.49)], 'iron', sz=.91, seg=24)
    rig.lathe(g, [(.82, 1.36), (.96, 1.47), (1, 1.67), (.98, 1.9),
                  (.88, 2.11), (.74, 2.23)], 'team', sz=.88, seg=24)
    rig.lathe(g, [(.77, 2.2), (.75, 2.26), (.7, 2.29)], 'gold', sz=.9, seg=24)
    rig.lathe(g, [(.7, 2.29), (.65, 2.34)], 'rubber', sz=.9, seg=24)
    box(g, (-.33, 2.54, 0), (.26, .71, .82), 'iron', .11, .12)
    # Radiator, twin work lights, cropped blue windshield.
    box(g, (.86, 1.43, 0), (.23, .34, .89), 'steel', .095, -.27)
    for y in [1.38, 1.49]:
        box(g, (.987, y, 0), (.04, .06, .52), 'rubber', .018)
    box(g, (.754, 2.3, 0), (.112, .37, .92), 'dark', .05, .32)
    box(g, (.793, 2.314, 0), (.078, .301, .85), 'glass', .035, .32)
    for s in [-1, 1]:
        z = s * .422
        box(g, (.879, 1.847, z), (.214, .37, .391), 'rubber', .079)
        box(g, (.945, 1.85, z), (.16, .284, .31), 'amber', .068)
        box(g, (1.006, 1.85, z), (.065, .19, .22), 'light', .029)
        # Roll hoop sits aft of the pilot so his face reads in profile.
        shaft(g, (-.6, 2.02, z), (-.45, 3.3, z), .064, 'dark')
        oval(g, (-.45, 3.3, z), (.088,)*3, 'gold')
        shaft(g, (-.85, 2.18, z), (-.45, 3.27, z), .042, 'steel')
    shaft(g, (-.45, 3.3, -.426), (-.45, 3.3, .426), .063, 'dark')
    # Rear turbine. The wind-up animation spins the impeller.
    shaft(g, (-.65, 1.44, 0), (-1.13, 1.44, 0), .28, 'rubber', .23)
    shaft(g, (-1.06, 1.44, 0), (-1.17, 1.44, 0), .25, 'steel')
    for a in (0, 1.571):
        rig.rbox('key', (-1.16, 1.44, 0), (.06, .37, .075), 'gold', .021, Matrix.Rotation(a, 3, 'X'), 2)
    box(g, (-.957, 1.894, 0), (.58, .55, 1.17), 'dark', .082)
    for y in (1.78, 1.91, 2.04):
        for s in (-1, 1):
            box(g, (-1.04, y, .586*s), (.32, .051, .044), 'steel', .016)
    # Parcel rack and crossed ribbons.
    box(g, (-.96, 2.16, 0), (.83, .13, 1.37), 'iron', .04)
    for x, y, z, w, h, d, paper, ribbon in [
            (-.967, 2.409, 0, .72, .393, 1.16, 'velvet', 'gold'),
            (-.948, 2.824, .22, .57, .45, .646, 'paper', 'gold'),
            (-.96, 2.76, -.343, .52, .318, .45, 'glass', 'velvet')]:
        box(g, (x, y, z), (w, h, d), paper, .04)
        box(g, (x, y, z), (.113, h+.02, d+.02), ribbon, .012)
        box(g, (x, y, z), (w+.02, h+.022, .105), ribbon, .012)
    for s in (-1, 1):
        box(g, (-.947+s*.103, 3.11, .22), (.235, .107, .116), 'velvet', .05, s*.48)


def pilot():
    g = 'head'
    oval('body', (.088, 2.487, 0), (.353, .343, .379), 'team')
    for s in (-1, 1):
        z = .327*s
        shaft('body', (.026, 2.581, z), (.446, 2.457, z), .134, 'team')
        shaft('body', (.323, 2.493, z), (.411, 2.472, z), .149, 'white')
        shaft('body', (.46, 2.33, z), (.503, 2.59, z), .043, 'steel')
        oval('body', (.482, 2.497, z), (.112, .118, .104), 'rubber')
    oval(g, (.121, 2.874, 0), (.339, .333, .358), 'skin')
    oval(g, (.066, 2.784, 0), (.321, .314, .378), 'white')
    oval(g, (.331, 2.675, 0), (.24, .251, .336), 'white')
    oval(g, (.426, 2.575, 0), (.144, .199, .223), 'white')
    oval('smile', (.552, 2.674, 0), (.022, .047, .092), 'mouth')
    oval('face', (.501, 2.846, 0), (.114, .091, .111), 'nose')
    for k, s in enumerate((-1, 1)):
        oval('face', (.41, 2.923, .132*s), (.054, .084, .058), 'eye')
        oval('face', (.452, 2.919, .135*s), (.033, .06, .034), 'dark')
        oval('face', (.475, 2.946, .14*s), (.012, .016, .012), 'white')
        oval('face', (.387, 2.82, .218*s), (.047, .052, .076), 'blush')
        oval('brow'+str(k), (.442, 3.002, .138*s), (.037, .031, .096), 'white')
        oval('face', (.504, 2.757, .129*s), (.1, .074, .155), 'white')
        oval(g, (.064, 2.881, s*.354), (.091, .107, .051), 'skin')
        oval(g, (.115, 2.99, s*.334), (.1, .121, .052), 'white')
    # Fur band, folded hat and sprung pom. Keep red on both teams.
    rig.lathe(g, [(.369, 3.067), (.353, 3.204), (.228, 3.36), (.104, 3.39)], 'velvet', (.067, 0, 0), seg=18)
    shaft(g, (.08, 3.263, 0), (-.3, 3.354, .094), .16, 'velvet', .087)
    shaft(g, (.068, 3.024, 0), (.068, 3.14, 0), .399, 'white', .39, 20)
    oval('aerial', (-.329, 3.332, .105), (.112,)*3, 'white')
    for s in (-1, 1):
        # Brass pilot goggles pushed up on the hat.
        for dx, r, m in [(0, .137, 'rubber'), (.029, .113, 'gold'), (.055, .084, 'glass')]:
            shaft(g, (.368+dx, 3.152, s*.144), (.411+dx, 3.152, s*.144), r, m, seg=14)


def limbs(k, s):
    z = s*.42
    g = 'leg'+str(k)
    shaft(g, (-.17, 1.083, z), (.094, .595, z), .165, 'iron')
    shaft(g, (-.24, .961, z), (-.063, .593, z), .113, 'amber')
    shaft(g, (.171, .963, z), (.17, .656, z), .073, 'steel')
    hub(g, .084, .639, z+s*.15, s, .181)
    shaft(g, (.084, .607, z), (-.035, .252, z), .122, 'steel')
    shaft(g, (.042, .525, z), (-.04, .263, z), .154, 'rubber')
    box(g, (-.128, .421, z), (.241, .33, .432), 'team', .063, -.302)
    box(g, (.063, .067, z), (.896, .134, .685), 'rubber', .05)
    box(g, (.054, .192, z), (.838, .229, .664), 'steel', .082)
    box(g, (.312, .228, z), (.41, .232, .681), 'team', .049, -.2)
    hub(g, -.102, .258, z+s*.319, s, .137)
    for dx in (-.255, -.011, .221, .387):
        box(g, (dx, .086, z), (.094, .105, .7), 'iron', .02)
    g = 'arm'+str(k)
    z = s*.917
    # Offset the elbow aft so the claw is under the shoulder during an overhead reach.
    shaft(g, (-.092, 1.964, z), (-.239, 1.463, z), .164, 'iron')
    shaft(g, (.077, 1.915, z), (-.061, 1.474, z), .074, 'steel')
    shaft(g, (-.098, 1.99, s*.592), (-.098, 1.99, s*1.009), .288, 'rubber')
    oval(g, (-.099, 2.006, z), (.406, .381, .348), 'team')
    hub(g, -.099, 1.993, z+.294*s, s, .235)
    hub(g, -.185, 1.503, z+.13*s, s, .151)
    forearm = len(rig.PARTS[g])
    shaft(g, (-.016, .969, z), (-.173, 1.446, z), .32, 'team', .247, 18)
    shaft(g, (-.016, .939, z), (-.056, 1.106, z), .333, 'amber', .323, 18)
    for dx in (-.152, .074):
        box(g, (dx, 1.014 + dx*.315, z+s*.308), (.093, .151, .058), 'rubber', .008, -.435)
    shaft(g, (.014, .839, z), (-.006, .961, z), .274, 'rubber', .307, 16)
    for side in (-1, 1):
        box(g, (.029+side*.237, .737, z), (.16, .305, .292), 'steel', .037, side*.31)
        box(g, (.029+side*.204, .563, z), (.236, .144, .256), 'rubber', .029, side*.565)
        hub(g, .029+side*.172, .825, z+s*.13, s, .077)

    # Bend at the elbow to keep the raised gripper behind the pilot's face.
    elbow = rig.T((-.185, 1.503, z))
    bend = Matrix.Translation(elbow) @ Matrix.Rotation(-.26, 4, 'Y') @ Matrix.Translation(-elbow)
    for part in rig.PARTS[g][forearm:]:
        part.data.transform(bend)


def build():
    rig.begin()
    chassis()
    pilot()
    rig.FLAME_AT = (-1.607, .49, 0)
    rig.build_flame('flame')
    origin = Vector((0, 0, 0))
    pivots = {'root': origin}
    nodes = {'root': rig.empty('root')}
    meshes = []

    def mount(name, parent, p):
        pivots[name] = Vector(p)
        nodes[name] = rig.empty(name, nodes[parent], pivots[name] - pivots[parent])
        if name in rig.PARTS:
            meshes.append(rig.join_into(name, nodes[name], p))

    mount('tilt', 'root', origin)
    mount('body', 'tilt', (0, rig.HIP, 0))
    mount('head', 'body', (.121, 3.002-.682*1.07, 0))
    mount('face', 'head', pivots['head'])
    mount('smile', 'face', (.552, 2.674, 0))
    mount('aerial', 'head', (-.212, 3.342, .084))
    mount('key', 'body', (-1.16, 1.44, 0))
    mount('flame', 'body', (-1.607, 1.44, 0))
    for k, s in enumerate((-1, 1)):
        limbs(k, s)
        mount('brow'+str(k), 'face', (.442, 3.002, s*.138))
        mount('arm'+str(k), 'body', (0, rig.HIP+rig.SHOULDER[1], s*.917))
        mount('leg'+str(k), 'tilt', (0, rig.HIP, s*rig.LEG_Z))
    nodes['head'].location.x += .163
    nodes['tilt'].scale = (rig.TILT_SCALE,)*3
    rig.bpy.context.view_layer.update()
    assert set(rig.PARTS) <= nodes.keys()
    for k in range(2):
        leg = nodes['leg'+str(k)].children[0]
        assert abs(min(v.co.z for v in leg.data.vertices) + rig.HIP) < .001, 'Boot misses ground'
    print('TRIS', sum(len(p.vertices)-2 for o in meshes for p in o.data.polygons))
    return meshes


if __name__ == '__main__':
    meshes = build()
    rig.export()
    if rig.SHOTS:
        rig.shots(meshes)
