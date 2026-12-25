import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fkit import *
CAST=[dict(skin='f6c9a0',hair='a8602c',hat=0),dict(skin='8d5a3a',hair='2a1a14',hat=1,trim='ffd25e'),dict(skin='f3c39a',hair='e8b84a',hat=2),dict(skin='c98d5e',hair='4a2a1c',hat=3,trim='d9c6ff')]
sheet(); os.makedirs(OUT,exist_ok=True)
for w in A[A.index('--who')+1].split(','):
    n,t=w.split('-'); n=int(n); e=Elf({'red':'f0305f','green':'16a583'}[t],**CAST[n]); ortho(28,176/54,0,1.636)
    for r in range(5):
        for c in range(27):
            e.pose(c); e.root.rotation_euler.z=r*pi/4; shot(f'{OUT}/{n}-{t}-{r}-{c:02d}.png',320,352)
    show(e.root,False); [bpy.data.objects.remove(o,do_unlink=True) for o in [*e.root.children_recursive,e.root]]
