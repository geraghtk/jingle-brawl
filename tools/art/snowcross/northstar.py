"""North Star club kit. Coordinates in the rider's bind space, Z up."""
from rider_common import *
import random

def trim_kit(body, kind):
    parts = []
    def attach(part):
        copy_from(part,body)
        parts.append(part)

    def cast(z, angle):
        c = chest(-.04,0,z,15)
        d = rz((math.cos(angle),math.sin(angle),0),15)
        ok,p,n,_ = body.ray_cast(c,d)
        if not ok: raise ValueError((kind,z,angle))
        return p+n*.002,n

    def band(z, r, mat, wave=0):
        points = [cast(z+wave*math.cos(10*t),t)[0] for t in (k*math.tau/48 for k in range(48))]
        attach(curve_tube('Welt',points,r,mat,res=1,cyclic=True,resu=2,tris=396))

    def zip_front(z0,z1,mat):
        points = [cast(z0+(z1-z0)*i/16,0)[0] for i in range(17)]
        attach(curve_tube('Placket',points,.014,mat,res=1,resu=2,tris=164))
        p,n = cast(z1-.046,0)
        attach(cap('ZipPull',p+.014*n,n,.021,.034,'honey',e=.014,rn=.02,tris=96))

    def star(point, normal, size, mat):
        a,b = surface_frame(normal)
        pts = [point+normal*.002]
        for i in range(8):
            t = i*math.pi/4
            pts.append(point+(a*math.sin(t)+b*math.cos(t))*size*(.38 if i%2 else 1))
        me=bpy.data.meshes.new('Star')
        me.from_pydata(pts,[],[(0,1+(i+1)%8,1+i) for i in range(8)])
        attach(finish(link(bpy.data.objects.new('Star',me)),mat,smooth=0))

    if kind=='polar_bear':
        band(.56,.022,'trim')
        band(.601,.011,'honey')
        zip_front(.57,1.016,'trim')
        for side in ('L','R'):
            c=J['shoulder.'+side].lerp(J['elbow.'+side],.55)
            ok,p,n,_=body.ray_cast(c,rz((-1,0,.18),20))
            if ok:
                attach(cap('Patch',p,n,.065,.065,'honey',e=.02,rn=.04,tris=180))
                star(p+n*.025,n,.050,'indigo')
    elif kind=='penguin':
        band(.646,.017,'trim')
        band(.613,.009,'beak')
        for side in [-1,1]:
            for shift,mat in ((0,'beak'),(.047,'trim')):
                pts = [cast(.96+shift-.20*math.sin(math.pi*i/16),side*(1.08+1.05*i/16))[0] for i in range(17)]
                attach(curve_tube('Flash',pts,.016,mat,res=1,resu=2,tris=172))
    elif kind=='snowman':
        band(.604,.018,'indigo')
        band(.642,.009,'honey')
    elif kind=='gingerbread':
        band(.728,.008,'trim',.008)
        for i in range(8):
            p,n=cast(.765,(i+.5)*math.tau/8)
            attach(cap('Gumdrop',p,n,.018,.018,'pine' if i%2 else 'blush',e=.012,rn=.016,tris=72))
    else:
        for side in ('L','R'):
            y=J['ankle.'+side].y
            edge=curve_tube('Gaiter',ring_pts(V((-.01,y,.293)),V((1,0,0)),V((0,1,0)),.086,.086,18),
                            .013,'honey',cyclic=True,res=1,resu=2,tris=146)
            rigid(edge,'foot.'+side)
            parts.append(edge)
        band(.691,.015,'honey')
        band(.722,.008,'skin')
        for side in (-1,1):
            pts=[cast(.71+.268*i/18,side*(1.12+.27*math.sin(i/18*math.pi)))[0] for i in range(19)]
            attach(curve_tube('Seam',pts,.012,'honey',res=1,resu=2,tris=180))
    return parts

def bake(ob,kind):
    """A small repeating swatch in rest coordinates, independent of team colour."""
    size=128
    img=bpy.data.images.new(kind+'_swatch',width=size,height=size,alpha=False)
    pixels=[]
    rng=random.Random(483)
    for y in range(size):
        for x in range(size):
            u,v=(x+.5)/size,(y+.5)/size
            grain=math.sin(math.tau*u*32)*math.cos(math.tau*v*32)
            edge=abs(u*2-1)
            seam=(v*4+.48*edge)%1
            shade=.98-.34*math.exp(-min(seam,1-seam)*10)-.12*seam+.023*grain
            if .062<seam<.124 and (u*16)%1<.60: shade=1
            if kind=='gingerbread':
                shade=.88+.12*rng.random()
                if rng.random()<.016: shade*=.60
                rgb=(.79*shade,.435*shade,.212*shade)
            elif kind=='snowman':
                d=abs((u*4)%1-.5)*2
                h=abs(v-.5)
                rgb=(.16,.26,.46)
                if h<.14: rgb=(.20,.47,.63)
                if abs(.17*d-h)<.034 or .184<h<.207: rgb=(1,.94,.81)
                if .222<h<.247 or (h<.037 and d>.73): rgb=(1,.71,.24)
                if h>.33 and (int(u*16)+int(v*16))%2: rgb=(.19,.31,.51)
                rgb=tuple(c*(.96+.04*grain) for c in rgb)
            elif kind=='penguin':
                rgb=tuple(c*(.88+.06*grain+.06*math.cos(math.tau*(u+v)*4)) for c in (.11,.39,.48))
            else:
                rgb=tuple(c*shade for c in ((.17,.28,.49) if kind=='polar_bear' else (.08,.48,.36)))
            pixels.extend([*rgb,1])
    img.pixels.foreach_set(pixels)
    img.pack()
    mat=MATS['biscuit' if kind=='gingerbread' else 'club_shell']
    tree=mat.node_tree
    tex=tree.nodes.new('ShaderNodeTexImage')
    tex.image=img
    tree.links.new(tex.outputs['Color'],tree.nodes['Principled BSDF'].inputs['Base Color'])
    while ob.data.uv_layers: ob.data.uv_layers.remove(ob.data.uv_layers[0])
    uv=ob.data.uv_layers.new(name='Club')
    for face in ob.data.polygons:
        use=ob.data.materials[face.material_index]==mat
        for k in face.loop_indices:
            p=ob.data.vertices[ob.data.loops[k].vertex_index].co
            q=rz(p,-16)
            coord=(p.x+.3*p.y,p.z-.7*p.y)
            if use:
                if kind=='snowman':
                    angle=math.atan2(q.y,q.x+.03)
                    mid=rz(face.center,-16)
                    anchor=math.atan2(mid.y,mid.x+.03)
                    angle+=math.tau*round((anchor-angle)/math.tau)
                    coord=(angle*3/math.tau+.125,(p.z-.594)/.46)
                elif kind=='gingerbread':
                    coord=((q.x*.54+q.y)/.44,(p.z-.28*q.x)/.44)
                else:
                    coord=((q.y*.77+q.x*.64)/.44+.5,(p.z-.57)/.43)
            uv.data[k].uv=coord
