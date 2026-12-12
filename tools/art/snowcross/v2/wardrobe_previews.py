"""The wardrobe's review sheets, made with Blender (wardrobe_review.py) and Pillow (montage.py).

  python tools/art/snowcross/v2/wardrobe_previews.py [OUTDIR]      (default C:/Users/Kevin/Art/yd-3d-review/wardrobe)

Writes into OUTDIR:
  pieces.png   each piece alone beside its reference sheet (wardrobe-refs/picked/<piece>.png)
  dressed.png  the six v2 riders in what they wear by habit (wardrobe_fit.DEFAULTS), riding: from the front and
               from the race camera behind
  grid.png     the elf in each hat in turn; the reindeer in each pair of goggles and each scarf
The renders themselves go to OUTDIR/renders.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wardrobe_fit as W  # noqa: E402

BLENDER = r'C:\Users\Kevin\Apps\blender-5.2.3-windows-x64\blender.exe'
PY = r'C:\Users\Kevin\Apps\ComfyUI\.venv\Scripts\python.exe'
REVIEW = r'C:\Users\Kevin\Art\yd-3d-review'
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REVIEW, 'wardrobe')
R = os.path.join(OUT, 'renders')
KINDS = ['elf', 'polar_bear', 'penguin', 'snowman', 'gingerbread', 'reindeer']


def blender(*a):
    subprocess.run([BLENDER, '--background', '--python', os.path.join(HERE, 'wardrobe_review.py'), '--', *a],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def montage(*a):
    subprocess.run([PY, '-I', os.path.join(HERE, 'montage.py'), *a], check=True)


jobs = []
for slot, names in W.PIECES.items():
    for p in names:
        views = {'board': 'alone_top,alone', 'scarf': 'alone,alone_back'}.get(slot, 'alone,alone_side')
        jobs.append(('--alone', p, '--out', os.path.join(R, 'pieces'), '--prefix', p + '_', '--views', views, '--px', '420'))
for k in KINDS:
    jobs.append(('--kind', k, '--pieces', 'defaults', '--out', os.path.join(R, 'dressed'), '--prefix', k + '_',
                 '--views', 'front,chase', '--pose', 'ride', '--px', '520'))
for h in W.PIECES['hat']:
    jobs.append(('--kind', 'elf', '--pieces', h, '--out', os.path.join(R, 'grid'), '--prefix', 'elf_' + h + '_',
                 '--views', 'head34', '--pose', 'rest', '--px', '420'))
for p in W.PIECES['goggles'] + W.PIECES['scarf']:
    jobs.append(('--kind', 'reindeer', '--pieces', p, '--out', os.path.join(R, 'grid'), '--prefix', 'reindeer_' + p + '_',
                 '--views', 'head34', '--pose', 'ride', '--px', '420'))
with ThreadPoolExecutor(6) as ex:
    list(ex.map(lambda j: blender(*j), jobs))

pd = os.path.join(R, 'pieces')
for slot, names in W.PIECES.items():                 # (montage pairs <piece>_alone and <piece>_alone_side)
    for p in names:
        if slot == 'board':
            os.replace(os.path.join(pd, p + '_alone.png'), os.path.join(pd, p + '_alone_side.png'))
            os.replace(os.path.join(pd, p + '_alone_top.png'), os.path.join(pd, p + '_alone.png'))
        elif slot == 'scarf':
            os.replace(os.path.join(pd, p + '_alone_back.png'), os.path.join(pd, p + '_alone_side.png'))
montage(os.path.join(OUT, 'pieces.png'), '--title', 'The v2 wardrobe: each piece beside its reference sheet',
        '--pairs', os.path.join(REVIEW, 'wardrobe-refs', 'picked'), pd, ','.join(n for v in W.PIECES.values() for n in v))
dd = os.path.join(R, 'dressed')
montage(os.path.join(OUT, 'dressed.png'), '--cols', '6', '--cell', '300', '--title',
        'Every rider in what it wears by habit, riding: front, then the race camera behind',
        *['%s front=%s' % (k, os.path.join(dd, k + '_front.png')) for k in KINDS],
        *['%s chase=%s' % (k, os.path.join(dd, k + '_chase.png')) for k in KINDS])
gd = os.path.join(R, 'grid')
montage(os.path.join(OUT, 'grid.png'), '--cols', '6', '--cell', '280', '--title',
        'The elf in each hat; the reindeer in each pair of goggles and each scarf',
        *['%s=%s' % (h, os.path.join(gd, 'elf_%s_head34.png' % h)) for h in W.PIECES['hat']],
        *['%s=%s' % (p, os.path.join(gd, 'reindeer_%s_head34.png' % p)) for p in W.PIECES['goggles'] + W.PIECES['scarf']])
