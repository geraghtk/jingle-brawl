"""Blender --background --factory-startup --python tools/art/winter_town.py
A repeating 24-unit strip behind the ring and rooftops. One mesh, painted by face.
Build in game coordinates, +Y up and +Z towards the audience.
"""
import math
from pathlib import Path
import bpy

out = Path(__file__).resolve().parents[2] / "web/public/art/winter-town.glb"
bpy.ops.wm.read_factory_settings(use_empty=True)
vertices, faces, paint = [], [], []


def face(colour, *points):
    start = len(vertices)
    vertices.extend((x, -z, y) for x, y, z in points)
    faces.append(tuple(range(start, len(vertices))))
    paint.append(colour)


def panel(x, y, z, w, h, colour):
    l, r = x - w/2, x + w/2
    face(colour, (l,y,z), (r,y,z), (r,y+h,z), (l,y+h,z))


def pine(x, y, z, h):
    # Sink the trunk into the bank. The last fir straddles the tile seam.
    panel(x, -2.85, z-.04, .18, y+2.95, '384865')
    for k in range(3):
        base, w = y + k*h*.24, h*(.25 - k*.038)
        for lift, scale, colour in [(0,1,'40587c'),(.08,.84,'91a9cd')]:
            b, t = base + lift*h, base + .52*h
            face(colour, (x-w*scale,b,z), (x+w*scale,b,z), (x,t,z))
            face('637fa8', (x+w*scale,b,z), (x,b,z-w), (x,t,z))
            z += .025


def cottage(x, y, z, w, roof, colour, clock=False):
    l, r = x-w/2, x+w/2
    # Meet the sloping roof at the wall, inside its .16 overhang.
    ridge = y + roof + .16
    eave = y + (ridge-y)*.16/(w/2+.16)
    panel(x,-12,z,w,12+eave,colour)
    face(colour,(l,eave,z),(r,eave,z),(x,ridge,z))
    face('465582',(r,-12,z),(r,-12,z-2),(r,eave,z-2),(r,eave,z))
    face('465582',(l,-12,z-2),(l,-12,z),(l,eave,z),(l,eave,z-2))
    face('465582',(r,-12,z-2),(l,-12,z-2),(l,eave,z-2),(x,ridge,z-2),(r,eave,z-2))
    if not clock:
        panel(x+w*.28,y,z-.4,.29,roof*.92,'635e83')
        panel(x+w*.28,y+roof*.92,z-.4,.38,.12,'abbddd')
    for side in (-1,1):
        a, b = x+side*(w/2+.16), y+roof+.16
        face('94acd2',(a,y,z+.14),(x,b,z+.14),(x,b,z-2),(a,y,z-2))
        face('c2d3ed',(a,y-.15,z+.14),(x,b-.15,z+.14),(x,b,z+.14),(a,y,z+.14))
    if clock:
        def point(i):
            a = math.pi*i/12
            return (x+.36*math.cos(a),y-.49+.36*math.sin(a),z+.02)
        face('ffe0a1', *(point(i) for i in range(24)))
        panel(x,y-.49,z+.04,.048,.26,colour)
        panel(x+.075,y-.51,z+.04,.18,.045,colour)
        panel(x,y+roof,z,.045,.57,'b2c2df')
        panel(x,y+roof+.51,z,.14,.13,'ffde9a')
    else:
        panel(x,y+.09,z+.02,.24,.28,'f2c993')
    for row in range(2):
        for side in (-1,1):
            cx, cy = x+side*w*.23, y-1.1-row*1.25
            if clock and row == 0:
                continue
            panel(cx,cy,z+.02,.38,.59,'414c75')
            for i in (-1,1):
                panel(cx+i*.085,cy+.05,z+.04,.13,.46,'ebc49b' if row == 0 else '9291ab')
            panel(cx,cy,z+.06,.48,.07,'97aed0')


def drift(x):
    return -2.5 + .12*math.sin(x*math.pi/3) + .08*math.cos(x*math.pi/2)


# Close the spaces behind the cottages, then roll a continuous strip of
# moonlit snow across their feet. Both ends meet at the same height.
panel(0, -12, -3, 24, 12, '656f99')
for i in range(48):
    a = i*.5-12
    b = a+.5
    left, right = drift(a), drift(b)
    face('849bc3', (a,left-.22,.62), (b,right-.22,.62), (b,right,.62), (a,left,.62))
    face('4b5f89', (a,-12,.62), (b,-12,.62), (b,right-.22,.62), (a,left-.22,.62))

for i, (height, pitch) in enumerate([(1.45,1.1),(.35,1.6),(1.1,1.3),(2.2,2.15),
                                        (.45,1.15),(1.25,1.55),(.8,.86),(1.7,1.1)]):
    x = i*3-10.5
    cottage(x,height,-(i%3)*.42,1.45 if i == 3 else 2.65,pitch,
            ['596a98','6a719c','526895','545f89'][i%4],i == 3)
    pine(x+1.43,-2, .4, [3.7,4.5,3,3.8,3.2][i%5])

mesh = bpy.data.meshes.new('Village')
mesh.from_pydata(vertices, [], faces)
mesh.update()
colors = mesh.color_attributes.new(name='Paint',type='BYTE_COLOR',domain='CORNER')
for polygon, hex_color in zip(mesh.polygons,paint):
    rgba = [c/255 for c in bytes.fromhex(hex_color)] + [1]
    for loop in polygon.loop_indices:
        colors.data[loop].color_srgb = rgba
bpy.context.collection.objects.link(bpy.data.objects.new('Village',mesh))
bpy.ops.export_scene.gltf(filepath=str(out), export_format='GLB', export_vertex_color='ACTIVE',
                          export_normals=False, export_materials='NONE', export_yup=True)
