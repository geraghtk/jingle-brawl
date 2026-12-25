import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fkit import *
sheet(); os.makedirs(OUT,exist_ok=True)
for k in range(4):
    for s in range(4): r=empty('t'); toy(k,s,r); ortho(12,4,0,1.68); shot(f'{OUT}/toy{k}-{s}.png',600,504); show(r,False)
for t,c,b in (('red','f0305f','ffc62e'),('green','16a583','ffc62e')):
    r=empty('g'); q=empty('q',r); q.rotation_euler.z=.35; box((1.5,1.4,1.3),M(c,.45,coat=.15,bump=.06,scale=5),q,(0,0,.65),.05); rb=M(b,.3,coat=.4); box((.28,1.43,1.31),rb,q,(0,0,.66),.02); box((1.53,.28,1.31),rb,q,(0,0,.66),.02); bigbow(rb,q,(0,0,1.32),.62); ortho(35,2.7,0,.95); shot(f'{OUT}/gift-{t}.png',400,400); show(r,False)
G,D,L=felt('8b909c',.6),felt('3a3d49',.5),felt('eef0f4',.5)
for f in range(4):   # the raccoon, tiptoeing to the right
    r=empty('r'); S=math.sin(f*pi/2+.4); C_=math.cos(f*pi/2+.4); b=empty('b',r,(0,0,.05*abs(S))); b.rotation_euler=(0,.28,0); o=sculpt(E((0,0,.95),(.46,.40,.55))+E((0,0,.75),(.5,.44,.42)),G,b); h=empty('h',b,(.18,0,1.55)); h.rotation_euler=(0,-.2,.45+pi/2-.6)
    H=sculpt(E((0,0,.25),(.50,.42,.40))+E((0,-.34,.14),(.22,.24,.17)),G,h); bv=tree_of(H)
    for q in (-1,1): ball(.17,D,h,(q*.36,.05,.60),(1,.5,1)); patch(bv,L,h,q*.2,.40,.2,.12,rot=-q*.4); patch(bv,D,h,q*.2,.27,.19,.13,lift=.02,rot=q*.35); ball(.075,BEAD,h,(q*.18,front(bv,q*.18,.28,.02),.28)); ball(.022,M('ffffff',.3,emit=1.5),h,(q*.18-.02,front(bv,q*.18,.28)-.09,.31))
    ball(.075,felt(INKF),h,(0,-.58,.20)); 
    for i in range(6): u=i/5; ball(.24-.05*abs(u-.4),D if i%2 else G,b,(-.45-.75*u,.1,.55+.75*u*u+.04*S),(1,1,1),seg=32)
    for q in (-1,1): sculpt(limb([(.1,q*.26,1.15),(.38,q*.24,1.0+.05*q*S),(.56,q*.2,1.18+.08*q*S)],[.12,.11,.12]),D,b,voxel=.02,smooth=4); sculpt(limb([(0,q*.2,.5),(q*S*.3,q*.2,.18),(q*S*.34+.14,q*.2,.10)],[.18,.13,.12]),D,r,voxel=.02,smooth=4)
    ortho(28,3.2,-.1,1.15); shot(f'{OUT}/raccoon{f}.png',300,300); show(r,False)
