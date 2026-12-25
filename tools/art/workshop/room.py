"""The felt workshop: the whole picture (192 x 108 units) from 50 degrees up, straight on. It is drawn 208 units wide (`K`),
between a 16:9 screen and a browser window, because the stage stretches it to the window's edges (WorkshopStage.tsx)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fkit import *
e=math.radians(50); SE,CE=math.sin(e),math.cos(e); K=208/192; X=lambda x:(x-96)*.1*K; Y=lambda y:-(y-54)*.1/SE; Zs=lambda up:up*.1/CE
FLOOR,WALLT=['dbc19c','d7bb95','dfc6a3'],['7fa79f','7aa29a','84aca4']
root=empty('room'); wb=Y(16); W1,W2=wood('b57a45'),wood('d9a566'); CR=felt('fff4e0',.4); GOLD=M('f2b534',.25,metal=.7); rr=random.Random(4)
def ground(x0,x1):   # planks, left to right, with ends here and there
    y=16
    while y<112:
        xs=sorted([x0,x1]+[x for x in [x0+rr.uniform(.25,.75)*(x1-x0)] if x1-x0>20])
        for a,b in zip(xs,xs[1:]): box(((b-a)*.1*K-.012,6*.1/SE-.02,.5),M(rr.choice(FLOOR),.7,bump=.35,scale=5,spec=.15),root,(X((a+b)/2),Y(y+3),-.25),.018,2)
        y+=6
AT=(0,97); Rm=[]
ground(-2,36); ground(46,133); ground(143,194); [box(((b-a)*.1*K,14,.1),M('b98f60',.8),root,(X((a+b)/2),Y(66),-.45)) for a,b in ((-2,36),(46,133),(143,194))]
for i in range(49): x=-3+4*i; box((.4*K-.008,.1,6),M(rr.choice(WALLT),.7,bump=.25,scale=5,spec=.12),root,(X(x+2),wb+.05,2.9),.02,2)
box((24,.10,.20),M('f3e2c4',.6),root,(0,wb-.04,.10),.03); box((24,.16,.07),M('f3e2c4',.6),root,(0,wb-.05,.22),.03)
for r_,X0 in enumerate(AT):
    x=lambda v:X(X0+v); y=Y; P=empty('p',root)
    wtr=mat('w%d'%r_,'5fb4d6',.10,coat=1,bump=.5,scale=1.6); box((1.6*K,13.4,.1),wtr,P,(x(41),y(64),-.42),.01)
    for sx,q in ((36.2,-1),(45.8,1)):
        ys=np.linspace(16.2,114,58); o=tube([(x(sx+q*.4+.7*math.sin(v*.42+sx)+.35*math.sin(v*1.1)),y(v),.02) for v in ys],.115,felt('f6faff',.7),P,radii=[1+.25*math.sin(i*1.7+sx)+.12*math.sin(i*3.1) for i in range(58)],n=330,seg=18,flat=.75,up=(0,0,1)); box((.05,13.4,.5),M('b7dcec',.5),P,(x(sx),y(64),-.27),.01)
    for a,b,s in ((40,28,.22),(43,43,.14),(39.5,54,.12),(42,101,.2),(39,71,.1)): o=sculpt(E((0,0,0),(s,s*1.1,.06))+E((s*.5,s*.3,0),(s*.6,s*.6,.055)),M('eef9ff',.3,coat=.5),P,(x(a),y(b),-.35),voxel=.03,smooth=5)
    # the arch it runs out of
    box((1.5*K,.3,.5),M('25344a',.8),P,(x(41),wb+.04,.2),.02)
    for i in range(8): v=36+i*1.43; box((.132*K,15*.1/SE,.12),W2 if i%2 else wood('d29c5c'),P,(x(v),y(85.5),.07+.07*math.sin(i/7*pi)),.03,3)
    for v in (78.6,92.6):
        for a in (35.2,46.8): cyl(.075,.42,W1,P,(x(a),y(v),.2)); ball(.1,felt('f0305f' if r_==0 else '16a583'),P,(x(a),y(v),.44),seg=32)
        
    # the wall: a window whose sill the silly toys stand on (each team's at its own end of the picture), the raccoon's hole, the order board
    wx=x((11,84.5)[r_]); box((1.86,.12,Zs(11.4)),W1,P,(wx,wb-.06,Zs(8.2)),.04); box((1.62,.05,Zs(9.6)),M('24477a',.6,emit=.35),P,(wx,wb-.11,Zs(8.2)),.01); [ball(.035,felt('ffffff'),P,(wx+.12*a,wb-.15,Zs(8.6+b)),seg=16) for a,b in ((-5,3),(-3,1),(-4,-.5),(2,3.4),(4,2),(3,.4),(5.4,3.3),(-1.6,3.7))]; sculpt(E((-.38,0,0),(.52,.05,.24))+E((.42,0,-.04),(.5,.05,.18)),felt('f6faff',.7),P,(wx,wb-.14,Zs(4)),voxel=.03); box((.08,.1,Zs(9.6)),W1,P,(wx,wb-.15,Zs(8.2)),.02); box((1.62,.1,.09),W1,P,(wx,wb-.15,Zs(8.8)),.02); box((2.1,.42,.1),W1,P,(wx,wb-.2,Zs(2.2)),.03)
    ar=[(.36*math.cos(a),0,.55+.42*math.sin(a)) for a in np.linspace(0,pi,20)]; pts=[(.36,0,0)]+ar+[(-.36,0,0)]; o=add('hole',pts,[tuple(range(len(pts)))],M('1c1420',.9),P,(x(26),wb-.17,0),smooth=False); tube(pts,.085,wood('8a5630'),P,(x(26),wb-.17,0),n=60)
    box((4.6,.12,Zs(12)),W1,P,(x(53),wb-.12,Zs(7.8)),.06); box((4.36,.08,Zs(10.6)),CR,P,(x(53),wb-.17,Zs(7.8)),.04)
    for i in range(28): [box((.09,.012,.03),felt('f0305f' if r_==0 else '16a583'),P,(x(53)-2.04+i*.151,wb-.215,Zs(7.8)+q*(Zs(10.6)/2-.08)),.008,2) for q in (-1,1)]
    # a quiet rug
    [torus(.10+.1*i,.055,felt(('dfb8a4','e9d2b4','c9b9a6')[i%3],.8),P,(x(22.5),y(57),.03),scale=(1,1/SE*.95,.6)) for i in range(9)]
# the garland, all the way along
for i in range(10):
    a=-12.5+i*2.5; z=lambda t:Zs(16.1)-.07*math.sin(t*pi); G=tube([(a+2.5*t,wb-.2,z(t)) for t in np.linspace(0,1,9)],.10,felt('2f8f5b',.8),root,n=40); fur(G,5200,lambda p:np.full(len(p),.13),lambda p:np.tile(rgb('3aa066'),(len(p),1)),lay=.35,thick=.012,curl=.5,k=4,m=FLUFF,vary=.35)
    for j,t in enumerate((.1,.3,.5,.7,.9)): ball(.085,(felt('f0305f'),M('ffe9a8',.3,emit=1.6),felt('ffc62e'),M('ffe9a8',.3,emit=1.6),felt('fff4e0'))[j],root,(a+2.5*t,wb-.36,z(t)-.02),seg=24)
    ball(.13,felt('f0305f'),root,(a,wb-.34,Zs(15.7)),seg=32)
box((.20,14,.62),W1,root,(0,wb-7,.25),.06); box((.25,14,.08),felt('fff4e0',.6),root,(0,wb-7,.60),.03)
# ---- the things to work at: each its own group, photographed again alone ----
TH={}
def stand(r_,X0,only=None):
    x=lambda v:X(X0+v); y=Y
    def g(n): o=empty(n); TH[n+('' if r_==0 else '-b')]=o; return o
    for i in range(4):
        q=g(f'shelf{i}'); yc=23+16*i+6.5; q.location=(x(5),y(yc),0); w,d,h=1.02,1.42,.46; box((w,d,.08),W1,q,(0,0,.05)); [box((.07,d,h),W2,q,(s*w/2,0,h/2),.025) for s in (-1,1)]; box((w,.07,h),W2,q,(0,-d/2,h/2),.025); box((w,.07,h+.2),W2,q,(0,d/2,h/2+.1),.025); box((w-.1,d-.1,.05),felt('f8e6cf',.8),q,(0,0,.22))
        for u,v,l,slot,z,k in ((-.24,.30,.02,1,1.45,.25),(.25,.30,.0,0,.55,.27),(0,-.25,.10,3,2.62,.36)): t=empty('t',q,(u,v,.36+l)); t.scale=(k,)*3; t.rotation_euler=(-.62,0,u*.4); m=empty('m',t,(0,0,-z)); toy(i,slot,m)
    for i,(xb,yb) in enumerate(((70.5,35.5),(70.5,74.5))):
      q=g(f'bench{i}'); q.location=(x(xb),y(yb),0); box((1.95,1.42,.16),W2,q,(0,0,.74),.05); [box((.17,.17,.70),W1,q,(sx*.84,sy*.56,.35),.03) for sx in (-1,1) for sy in (-1,1)]; box((1.75,.08,.16),W1,q,(0,-.60,.52),.03); V=M('e23a4b',.35,coat=.7); box((.22,.26,.2),V,q,(-.82,-.62,.88),.04); cyl(.035,.42,GOLD,q,(-.82,-.84,.80),(pi/2,0,0)); box((1.46,1.0,.03),felt('cfe3dd',.7),q,(.0,.02,.83),.01)
    q=g('wrap'); q.location=(x(90),y(55.2),0); box((1.06,1.72,.12),W2,q,(0,0,.66),.04); [box((.14,.14,.62),W1,q,(sx*.42,sy*.74,.31),.03) for sx in (-1,1) for sy in (-1,1)]; box((.86,1.2,.02),M('ff9fbc',.6),q,(0,.12,.73),.008); cyl(.1,.98,M('ffd25e',.4,coat=.2),q,(0,.70,.82),(0,pi/2,0)); [torus(.085,.05,M(c,.35,coat=.4),q,(d,-.74,.76)) for c,d in (('f0305f',-.33),('2fc4c4',0),('ffc62e',.33))]
    q=g('crate'); q.location=(x(17.5),y(100.5),0); w,d,h=2.42,1.3,.74
    for i in range(3): z=.13+i*.24; box((w,.07,.215),(W2,wood('d29c5c'),W2)[i],q,(0,-d/2,z),.03); box((w,.07,.215),W1,q,(0,d/2,z),.03); [box((.07,d,.215),W2,q,(s*w/2,0,z),.03) for s in (-1,1)]
    [box((.13,.13,.82),W1,q,(a*w/2,b*d/2,.40),.03) for a in (-1,1) for b in (-1,1)]; sculpt([((rr.uniform(-1.05,1.05),rr.uniform(-.5,.5),.50+rr.uniform(-.03,.07)),(.17,.17,.12),(0,0,0)) for _ in range(66)],felt('fff8ee',.9),q,voxel=.03,smooth=2)
    q=g('sleigh'); q.location=(x(71),y(102),0); C=M(('ea2f55','17a583')[r_],.28,coat=.9); up=[(-1.25,1.12),(-1.18,1.24),(-1.02,1.18),(-.85,.86),(-.5,.66),(0,.60),(.5,.70),(.78,1.05),(1.0,1.42),(1.18,1.46)]; lo=[(1.20,1.30),(1.10,.70),(.92,.34),(.5,.22),(-.6,.22),(-1.0,.40),(-1.2,.75)]; S1=[tuple(v) for v in spline([(a,0,b) for a,b in up],40)]; S2=[tuple(v) for v in spline([(a,0,b) for a,b in lo],36)]; ring=S1+S2
    for s in (-1,1): o=add('side',[(a,s*.46,c) for a,_,c in ring],[tuple(range(len(ring)))],C,q,smooth=False); m=o.modifiers.new('s','SOLIDIFY'); m.thickness=.09; m.offset=0; bevel(o,.03,3); tube([(a,s*.46,c) for a,_,c in S1[::3]+[S1[-1]]],.05,GOLD,q,n=60); tube([(-1.2,s*.42,.42),(-1.42,s*.42,.30),(-1.35,s*.42,.06),(-.9,s*.42,.04),(0,s*.42,.04),(1.0,s*.42,.04),(1.35,s*.42,.10)],.045,GOLD,q,n=70); [tube([(a,s*.42,.05),(a+.05,s*.44,.28)],.035,GOLD,q,n=6) for a in (-.6,.1,.75)]
    k=S2; o=add('floor',[(a,s*.45,c) for a,_,c in k for s in (-1,1)],[(2*i,2*i+1,2*i+3,2*i+2) for i in range(len(k)-1)],C,q); o.modifiers.new('s','SOLIDIFY').thickness=.05; box((1.7,.8,.10),felt('fff4e0',.7),q,(-.05,0,.42),.04)
for r_,X0 in enumerate(AT): stand(r_,X0)
for n in ('sleigh','sleigh-b'): show(TH[n],False)   # it flies off at the end: not on the floor's own picture
sheet(False); cam.data.ortho_scale=20.8; cam.location=(0,-30*CE,30*SE); cam.rotation_euler=(pi/2-e,0,0); os.makedirs(OUT,exist_ok=True); shot(OUT+'/plate.png',W,round(W*108/208))
if '--all' in A:
    for o in root.children_recursive: o.hide_render=True
    sc.render.film_transparent=True; sc.render.image_settings.color_mode='RGBA'
    for n,o in TH.items(): show(o,False)
    for n,o in TH.items():
        if n.endswith('-b') and not n.startswith('sleigh'): continue
        show(o,True); shot(f'{OUT}/{n}.png',W,round(W*108/208)); show(o,False)
