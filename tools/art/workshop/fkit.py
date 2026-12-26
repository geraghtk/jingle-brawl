"""The felt look: a knitted elf, four soft toys, from the film's own materials."""
import sys, math, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cuddly import *
pi=math.pi
CM={}
def felt(h,w=.45):
    if (h,w) not in CM: CM[h,w]=cloth_mat('f'+h,h,weave=w,noise_=55)
    return CM[h,w]
def M(h,r=.4,**k):
    key=(h,r,tuple(sorted(k.items())))
    if key not in CM: CM[key]=mat('m'+h,h,r,**k)
    return CM[key]
def wood(h='c98f56'): return M(h,.6,bump=.5,scale=7,spec=.25)
def ribbed(prof,m,parent,loc=(0,0,0),n=26,d=.045,seg=208,scale=(1,1,1)):   # a turned shape with knitted ribs
    vs,fs=[],[]; P=spline([(r,0,z) for r,z in prof],40); k_=len(P)
    for k in range(seg):
        a=2*pi*k/seg
        for i,(r,_,z) in enumerate(P): q=r-d*(1-abs(math.sin(a*n/2))**.6)*min(1,r*4)+.010*math.sin(i*2.1+(k*n//seg%2)*pi); vs.append((q*math.cos(a),q*math.sin(a),z))
    for k in range(seg):
        for i in range(k_-1): a,b=k*k_+i,((k+1)%seg)*k_+i; fs.append((a,b,b+1,a+1))
    o=add('rib',vs,fs,m,parent,loc); o.scale=scale; return o
def pom(r,parent,loc,c='ffffff'):
    o=ball(r*.62,felt(c),parent,loc,seg=32); fur(o,2600,lambda p:np.full(len(p),r*.5),lambda p:np.tile(rgb(c),(len(p),1)),lay=.1,thick=.010,curl=.35,clump=.3,k=4,m=FLUFF,vary=.12); return o

class Elf:
    """refs/felt-elf2 and 3. Feet at z=0, about 2.6 high, faces -Y."""
    def __init__(s,cloth,skin='f2bd92',hair='a8602c',boots=None,hat=0,trim='fff6ea',dark=None):
        C=felt(cloth,.5); SK=felt(skin,.22); T=felt(trim,.6); B=felt(boots or cloth,.4); H=felt(hair,.7); s.root=empty('elf'); s.b=b=empty('body',s.root)
        ribbed([(.02,.40),(.40,.42),(.47,.55),(.43,.80),(.34,1.02),(.24,1.14),(.1,1.17)],C,b,n=24)
        torus(.445,.055,C,b,(0,0,.45)); ribbed([(.20,1.06),(.27,1.10),(.28,1.17),(.24,1.24),(.18,1.25)],C,b,n=20,d=.03)
        s.h=h=empty('head',b,(0,0,1.18)); hd=sculpt(E((0,0,.40),(.56,.48,.47))+E((0,-.10,.27),(.46,.37,.31))+E((-.24,-.20,.24),(.2,.18,.16))+E((.24,-.20,.24),(.2,.18,.16)),SK,h,voxel=.03,smooth=8); bv=tree_of(hd)
        for q in (-1,1):
            sculpt(limb([(q*.44,.02,.40),(q*.70,.05,.50),(q*.98,.10,.64)],[.15,.13,.035]),SK,h,voxel=.022,smooth=5); o=ball(.13,felt('f09a86',.3),h,(q*.70,-.045,.49)); o.scale=(1.25,.3,.62); o.rotation_euler=(0,-q*.42,q*.12)
            e=ball(.082,BEAD,h,(q*.20,front(bv,q*.20,.36,-.012),.36)); e.scale=(.92,.6,1.12); ball(.022,M('ffffff',.3,emit=1.2),h,(q*.20-.022,front(bv,q*.2,.36)-.052,.395))
            patch(bv,felt('f4705f',.3),h,q*.335,.20,.095,.072,lift=.008); tube([(q*.12,front(bv,q*.12,.52,.008),.550),(q*.20,front(bv,q*.2,.54,.008),.545),(q*.28,front(bv,q*.28,.51,.008),.515)],.015,H,h,n=12,seg=8)
        ball(.062,felt('f0a07e',.2),h,(0,front(bv,0,.27,.02),.275)); tube([(x,front(bv,x,.10+3.6*x*x,.006),.10+3.6*x*x) for x in (-.11,-.055,0,.055,.11)],.015,THREAD,h,n=16,seg=8)
        for x,z,a in ((-.22,.63,.5),(-.09,.66,.2),(.06,.65,-.2),(.2,.62,-.5)): o=ball(.15,H,h,(x,front(bv,x,z,-.03),z)); o.scale=(.95,.45,.8); o.rotation_euler=(0,a,0)
        o=ball(.55,H,h,(0,.07,.42)); o.scale=(1,.86,.88)
        hz=.79; hatb=s.hat=empty('hat',h,(0,.05,hz)); hatb.rotation_euler=(.0,0,0); K=[((0,0,.04),(0,.02,.32),(.10,.08,.62),(.34,.12,.80),(.60,.10,.66)),((0,0,.04),(0,.03,.35),(-.04,.10,.68),(-.22,.20,.92),(-.46,.24,.84)),((0,0,.04),(0,.02,.25),(.02,.04,.46),(.05,.05,.60),(.05,.05,.66)),((0,0,.04),(0,.05,.34),(.0,.22,.62),(.02,.46,.72),(.02,.62,.54))][hat]
        R=[.50,.47,.31,.17,.06] if hat!=2 else [.50,.50,.42,.24,.06]; tube(K,1,C,hatb,radii=R,n=60,seg=48)
        ribbed([(.50,-.12),(.585,-.10),(.61,.0),(.585,.11),(.50,.13)],T if hat in (0,3) else C,hatb,n=36,d=.03,scale=(1,.92,1)); pom(.17,hatb,K[-1],trim)
        s.arm=[]; s.leg=[]
        for q in (-1,1):
            a=empty('arm',b,(q*.30,-.02,.98)); tube([(0,0,0),(q*.02,0,-.2),(0,0,-.40)],.125,C,a,radii=[1,1.02,1.1],n=16,seg=24); ribbed([(.10,-.46),(.165,-.44),(.17,-.38),(.12,-.35)],T,a,n=16,d=.02); m=ball(.145,C if not dark else felt(dark,.4),a,(0,0,-.57)); m.scale=(.92,.8,1.1); th=ball(.06,C if not dark else felt(dark,.4),a,(-q*.09,-.08,-.51)); th.scale=(1,1,1.5); s.arm.append(a)
            l=empty('leg',s.root,(q*.19,0,.50)); tube([(0,0,.06),(0,0,-.2)],.115,felt(trim if hat%2 else skin,.3),l,n=8,seg=20); ribbed([(.10,-.24),(.175,-.22),(.18,-.14),(.12,-.11)],T,l,n=16,d=.02); sculpt(limb([(0,0,-.20),(0,-.01,-.36)],[.14,.15])+limb([(0,0,-.38),(q*.02,-.20,-.40),(q*.04,-.36,-.37),(q*.05,-.45,-.27),(q*.05,-.41,-.19)],[.13,.125,.095,.06,.045]),B,l,voxel=.02,smooth=5); s.leg.append(l)
        g=s.ham=empty('ham',s.arm[1],(0,-.02,-.60)); g.rotation_euler=(pi/2,0,0); cyl(.035,.62,wood('d8a468'),g,(0,0,.22)); cyl(.11,.34,M('9fb0c4',.3,metal=.7),g,(0,0,.52),(0,pi/2,0),.02)
    def pose(s,col):
        w=1<=col<=8 or 10<=col<=17; f=((col-1)/8 if col<=8 else (col-10)/8)*2*pi if w else 0; S,Cc=math.sin(f),math.cos(f); carry=9<=col<=17; show(s.ham,18<=col<=21); b=s.b
        b.location=(0,0,.045*abs(S) if w else 0); b.rotation_euler=(.10 if w else 0,.05*Cc if w else 0,.10*S if w else 0); s.h.rotation_euler=(-.06,-.07*Cc if w else 0,-.08*S if w else 0); s.hat.rotation_euler=(-.05*abs(Cc) if w else 0,.05*S if w else 0,0); s.root.location.z=0
        for i,l in enumerate(s.leg): q=1 if i else -1; l.rotation_euler=(q*S*.85 if w else 0,0,0); l.location.z=.50+(max(0,q*Cc)*.10 if w else 0)
        for i,a in enumerate(s.arm):
            q=1 if i else -1; a.rotation_euler=(-q*S*.8 if w else 0,-q*.42,0)
            if carry: a.rotation_euler=(-1.35+(.05*S if w else 0),q*.18,0)
            if 18<=col<=21: a.rotation_euler=([-2.7,-1.9,-.95,-1.5][col-18],0,0) if i else (-.9,q*.1,0)
            if 22<=col<=25: a.rotation_euler=(-.2,-q*[2.5,2.8,2.6,2.3][col-22],0)
        if 18<=col<=21: b.rotation_euler=([-.08,.05,.22,.1][col-18],0,0)
        if col==26: b.rotation_euler=(.12,0,0); s.h.rotation_euler=(.42,.10,0); s.hat.rotation_euler=(.12,0,0); [a.__setattr__('rotation_euler',(-.25,-(1 if i else -1)*.16,0)) for i,a in enumerate(s.arm)]
        elif col>=22: s.root.location.z=[0,.14,.2,.08][col-22]; s.h.rotation_euler=(-.15,[0,.1,0,-.1][col-22],0)

INKF='1b1418'
def toy(kind,slot,parent):
    """One layer of a toy (0 base, 1 body, 2 sides, 3 top), on one skeleton for every kind: 25 units to one, foot at z=0, 3.36 high."""
    p=parent; z=lambda y:(84-y)/25; x=lambda v:(v-50)/25
    if kind==0:
        F,L=felt('c98448',.5),felt('f3d5a6',.5)
        if slot==0:
            for q in (-1,1): sculpt(E((q*.52,-.10,.42),(.40,.42,.40))+E((q*.56,-.34,.36),(.34,.30,.38)),F,p); ball(.21,L,p,(q*.57,-.62,.40),(1,.28,1.08))
        if slot==1: b=sculpt(E((0,0,1.42),(.86,.66,.76)),F,p); patch(tree_of(b),L,p,0,1.36,.50,.50); [sculpt(E((q*.17,-.60,1.98),(.17,.09,.13))+E((q*.26,-.60,1.98),(.09,.09,.16)),felt('e8334f'),p,voxel=.02,smooth=4) for q in (-1,1)]; ball(.08,felt('c71f3c'),p,(0,-.66,1.98))
        if slot==2: [sculpt(limb([(q*.62,0,1.98),(q*.98,-.10,1.72),(q*1.10,-.24,1.44)],[.24,.25,.25]),F,p) for q in (-1,1)]
        if slot==3:
            h=sculpt(E((0,0,2.60),(.80,.62,.66))+E((0,-.42,2.40),(.36,.30,.27)),F,p); bv=tree_of(h); o=ball(.33,L,p,(0,-.52,2.40)); o.scale=(1.05,.75,.78)
            for q in (-1,1): ball(.27,F,p,(q*.62,0,3.10),(1,.5,1)); ball(.16,L,p,(q*.62,-.11,3.10),(1,.4,1)); ball(.085,BEAD,p,(q*.27,front(bv,q*.27,2.74,-.01),2.74),(.95,.6,1.1)); ball(.025,M('ffffff',.3,emit=1.2),p,(q*.27-.03,front(bv,q*.27,2.74)-.06,2.78))
            ball(.095,felt(INKF),p,(0,-.76,2.52),(1.3,.7,.85)); tube([(-.13,-.72,2.30),(0,-.765,2.24),(.13,-.72,2.30)],.02,THREAD,p,n=12,seg=8)
    if kind==1:
        A,P,S=M('2fc4c4',.35,coat=.7,bump=.05),M('ff4f7e',.35,coat=.7),M('c3cedb',.3,metal=.9); Y=M('ffc62e',.35,coat=.6)
        if slot==0:
            for q in (-1,1): box((.80,.95,.62),M('34445c',.6),p,(q*.70,0,.42),.26,7); [cyl(.13,.04,Y,p,(q*.70+d,-.49,.40),(pi/2,0,0),.01) for d in (-.22,.22)]
            box((.9,.5,.3),S,p,(0,0,.78),.05)
        if slot==1:
            box((1.62,.95,1.45),A,p,(0,0,1.50),.18,7); box((1.0,.08,.62),P,p,(0,-.48,1.56),.06); [ball(.12,Y if i!=1 else M('ffffff',.3,coat=.6),p,(d,-.54,1.60),(1,.5,1)) for i,d in enumerate((-.3,0,.3))]; box((.6,.03,.07),M('34445c',.5),p,(0,-.53,1.36),.01)
        if slot==2:
            for q in (-1,1): [torus(.15-.004*i,.05,S,p,(q*(.98+.09*i),-.02*i,1.98-.05*i),(0,pi/2+q*.35,0)) for i in range(7)]; ball(.20,P,p,(q*1.66,-.15,1.64)); [tube([(q*1.70,-.16,1.60),(q*(1.70+d),-.2,1.36),(q*(1.72+d*.4),-.2,1.18)],.065,P,p,n=14,seg=12) for d in (-.2,.2)]
        if slot==3:
            box((1.36,.92,.98),A,p,(0,0,2.62),.20,7); box((1.12,.07,.50),M('22344c',.2,coat=.9),p,(0,-.46,2.66),.10); [(ball(.15,M('ffffff',.3,emit=.35),p,(q*.27,-.51,2.68),(1,.5,1)),ball(.075,BEAD,p,(q*.27,-.59,2.67),(1,.5,1)),cyl(.13,.16,P,p,(q*.74,0,2.62),(0,pi/2,0),.03)) for q in (-1,1)]; tube([(0,0,3.08),(.02,0,3.22)],.035,S,p,n=6,seg=10); ball(.11,Y,p,(.02,0,3.27))
    if kind==2:
        R,N,G=M('e23a4b',.35,coat=.7),M('2b3f66',.4,coat=.6),M('f2b534',.25,metal=.7); W_=wood('d8a468')
        if slot==0:
            for q in (-1,1): cyl(.36,.2,N,p,(q*.72,-.1,.38),(0,pi/2,0)); cyl(.2,.24,G,p,(q*.72,-.1,.38),(0,pi/2,0),.02)
            v=[(-.85,-.45,.75),(.85,-.45,.75),(.6,-.85,.10),(-.6,-.85,.10)]; o=add('cow',v,[(0,1,2,3)],R,p,smooth=False); o.modifiers.new('s','SOLIDIFY').thickness=.12; [tube([(d,-.52,.74),(d*.7,-.93,.12)],.045,G,p,n=6,seg=10) for d in (-.6,-.3,0,.3,.6)]; box((1.8,.5,.16),W_,p,(0,-.2,.84),.04)
        if slot==1:
            cyl(.86,.9,N,p,(0,0,1.52),(pi/2,0,0),.1); torus(.80,.07,G,p,(0,-.46,1.52),(pi/2,0,0)); cyl(.62,.1,R,p,(0,-.48,1.52),(pi/2,0,0),.03); ball(.09,G,p,(0,-.57,1.50)); [(ball(.13,M('ffffff',.3,emit=.35),p,(q*.24,-.55,1.66),(1,.5,1.1)),ball(.065,BEAD,p,(q*.24,-.62,1.65),(1,.5,1))) for q in (-1,1)]; tube([(-.24,-.55,1.36),(0,-.57,1.20),(.24,-.55,1.36)],.028,THREAD,p,n=14,seg=8)
        if slot==2:
            for q in (-1,1): box((.62,.3,.16),R,p,(q*1.18,0,1.78),.06); cyl(.19,.34,G,p,(q*1.44,-.18,1.62),(pi/2,0,0)); cyl(.14,.02,M('fff3c4',.3,emit=1.0),p,(q*1.44,-.36,1.62),(pi/2,0,0),.005)
        if slot==3: lathe([(.24,2.28),(.24,2.72),(.30,2.86),(.50,3.12),(.54,3.24),(.44,3.24),(.2,2.95)],N,p); torus(.50,.065,G,p,(0,0,3.18)); torus(.255,.05,R,p,(0,0,2.60)); cyl(.42,.14,R,p,(0,0,2.30))
    if kind==3:
        Y,D,W_=M('ffbd2b',.35,coat=.8),M('2c3850',.5),M('eaf6ff',.15,coat=1); S=M('c3cedb',.3,metal=.9)
        if slot==0:
            for q in (-1,1): cyl(.46,.40,D,p,(q*.82,-.05,.46),(0,pi/2,0),.10); [box((.42,.12,.10),M('1f293c',.7),p,(q*.82,-.05-.44*math.cos(a),.46+.44*math.sin(a)),.02).__setattr__('rotation_euler',(a,0,0)) for a in np.linspace(-1.2,1.4,6)]
            box((1.3,.4,.2),S,p,(0,-.1,.62),.05)
        if slot==1:
            box((1.92,1.0,1.12),Y,p,(0,0,1.44),.16,7); box((1.0,.08,.46),D,p,(0,-.5,1.40),.05); [box((.08,.05,.40),S,p,(d,-.55,1.40),.01) for d in (-.36,-.18,0,.18,.36)]; [(cyl(.17,.12,S,p,(q*.72,-.52,1.46),(pi/2,0,0),.02),ball(.13,M('fff3c4',.3,emit=.8),p,(q*.72,-.57,1.46),(1,.4,1))) for q in (-1,1)]; box((1.96,.16,.18),S,p,(0,-.52,.98),.05)
        if slot==2:
            for q in (-1,1): o=box((.86,.12,.82),Y,p,(q*1.38,0,2.32),.07); o.rotation_euler=(0,-q*.35,0); o=box((.52,.14,.34),W_,p,(q*1.44,-.02,2.50),.04); o.rotation_euler=(0,-q*.35,0)
        if slot==3: box((1.52,.9,1.14),Y,p,(0,.05,2.52),.20,7); box((1.22,.07,.56),M('bfe6f7',.12,coat=1),p,(0,-.40,2.62),.09); [tube([(d,-.47,2.38),(d+.3,-.47,2.56)],.022,D,p,n=6,seg=8) for d in (-.4,.05)]; box((.9,.6,.1),D,p,(0,.05,3.14),.03)

def sheet(png=True):
    """Lights and renderer for sprites and the room: one soft key from the upper left, no backdrop."""
    sc.render.engine='CYCLES'; pr=bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type='OPTIX'; pr.get_devices()
    for d in pr.devices: d.use=d.type=='OPTIX'
    c=sc.cycles; c.device='GPU'; c.samples=SPP; c.use_adaptive_sampling=True; c.adaptive_threshold=.03; c.use_denoising=True; c.denoiser='OPTIX'; c.max_bounces=5; sc.render.use_persistent_data=True; sc.view_settings.view_transform='Standard'; sc.cycles_curves.shape='RIBBONS'
    for l in LAMPS: bpy.data.objects.remove(l,do_unlink=True)
    q=bpy.data.lights.new('sun','SUN'); q.energy=2.9; q.angle=.35; q.color=lin('fff0dc')[:3]; o=bpy.data.objects.new('sun',q); col.objects.link(o); o.rotation_euler=(math.radians(38),math.radians(-30),0)
    q=bpy.data.lights.new('rim','SUN'); q.energy=.7; q.angle=.6; q.color=lin('dff0ff')[:3]; o=bpy.data.objects.new('rim',q); col.objects.link(o); o.rotation_euler=(math.radians(-50),math.radians(35),0); BG.inputs[1].default_value=.75
    sc.render.film_transparent=png; sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='RGBA' if png else 'RGB'; cam.data.type='ORTHO'; cam.data.dof.use_dof=False; cam.data.clip_end=200
def shot(path,w,h): sc.render.resolution_x=w; sc.render.resolution_y=h; sc.render.filepath=path; bpy.ops.render.render(write_still=True)
def ortho(elev,wide,cx,cz):   # looks at (cx, 0, cz) from the front, `elev` degrees up
    e=math.radians(elev); cam.data.ortho_scale=wide; cam.location=(cx,-30*math.cos(e),cz+30*math.sin(e)); cam.rotation_euler=(pi/2-e,0,0)
