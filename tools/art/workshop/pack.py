"""The rendered frames into the game: web/public/art/workshop/ and where each piece goes (web/src/ui/workshopArt.ts).
    python pack.py <the folder the renders are in>      (Pillow)"""
import glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
IN = sys.argv[1] + '/'; ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')) + '/'
OUT = ROOT + 'web/public/art/workshop/'; os.makedirs(OUT, exist_ok=True); RX, RY = 2560 / 192, 2560 / 208; COLS = 27
box_of = lambda im, least: im.getchannel('A').point(lambda v: 255 if v > least else 0).getbbox()
Image.open(IN + 'room/plate.png').convert('RGB').save(OUT + 'plate.webp', quality=88, method=5)
def sheet(j):
    e, t = j; A = Image.new('RGBA', (COLS * 160, 5 * 176))
    for r in range(5):
        for c in range(COLS): A.paste(Image.open(f'{IN}elves/{e}-{t}-{r}-{c:02d}.png').convert('RGBA').resize((160, 176), Image.LANCZOS), (c * 160, r * 176))
    A.save(f'{OUT}elf{e}-{t}.webp', quality=88, method=5); Image.open(f'{IN}elves/{e}-{t}-0-00.png').convert('RGBA').save(f'{OUT}me{e}-{t}.webp', quality=88)
with ThreadPoolExecutor(8) as x: list(x.map(sheet, [(e, t) for e in range(4) for t in ('red', 'green')]))
S = {}
for n in ['shelf0', 'shelf1', 'shelf2', 'shelf3', 'bench0', 'bench1', 'wrap', 'crate', 'sleigh', 'sleigh-b']:
    im = Image.open(f'{IN}room/{n}.png').convert('RGBA'); b = box_of(im, 8); X = 97 if n == 'sleigh-b' else 0; m = {'sleigh': 'sleigh-red', 'sleigh-b': 'sleigh-green'}.get(n, n)
    im.crop(b).save(f'{OUT}{m}.webp', quality=90, method=5); S[m] = [round(b[0] / RX - X, 2), round(b[1] / RY, 2), round((b[2] - b[0]) / RX, 2), round((b[3] - b[1]) / RY, 2)]
P = []
for k in range(4):
    q = []
    for s in range(4): im = Image.open(f'{IN}props/toy{k}-{s}.png').convert('RGBA'); b = box_of(im, 20); im.save(f'{OUT}toy{k}-{s}.webp', quality=90, method=5); q.append([round(b[0] / 6, 1), round(b[1] / 6, 1), round((b[2] - b[0]) / 6, 1), round((b[3] - b[1]) / 6, 1)])
    P.append(q)
for t in ('red', 'green'): im = Image.open(f'{IN}props/gift-{t}.png'); im.crop(im.getbbox()).resize((220, 220)).save(f'{OUT}gift-{t}.webp', quality=90)
st = Image.new('RGBA', (1200, 300)); [st.paste(Image.open(f'{IN}props/raccoon{i}.png'), (i * 300, 0)) for i in range(4)]; st.save(OUT + 'raccoon.webp', quality=90)
lines = '\n'.join(f"  '{k}': {v}," for k, v in S.items()); parts = '\n'.join(f'  {q},' for q in P)
open(ROOT + 'web/src/ui/workshopArt.ts', 'w', newline='').write(f'''// Written by tools/art/workshop/pack.py: where Some Assembly Required's pictures go. A station's picture in its workshop's own
// units (x, y, width, height), and each toy's layers (base, body, sides, top) on the 100 x 84 skeleton. Not by hand.
type Box = [number, number, number, number];
export const STATION_BOX: Record<string, Box> = {{
{lines}
}};
export const PART_BOX: Box[][] = [
{parts}
];
''')
print(sum(os.path.getsize(f) for f in glob.glob(OUT + '*')) // 1024, 'KB')
