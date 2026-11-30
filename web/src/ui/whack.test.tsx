import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { RACE_ROWS, raceRows, WHACK_ART, WhackHole } from './whack';

describe('Whack-an-Elf art', () => {
  it('every picture is there', () => {
    for (const name of WHACK_ART) expect(existsSync(resolve(__dirname, `../../public/art/whack/${name}.webp`)), name).toBe(true);
  });
  it('a hit shows the bonked face and the mallet; an empty hole shows no pop-up', () => {
    const hit = renderToStaticMarkup(<WhackHole kind="grump" state="hit" />);
    expect(hit).toContain('art/whack/grump-bonk.webp');
    expect(hit).toContain('art/whack/mallet.webp');
    const up = renderToStaticMarkup(<WhackHole kind="gold" state="up" />);
    expect(up).toContain('src="art/whack/gold.webp" alt="golden elf"');
    expect(up).not.toContain('mallet');
    expect(renderToStaticMarkup(<WhackHole state="down" />)).not.toContain('wh-pop');
  });
});

describe('the live race at a big table', () => {
  const order = Array.from({ length: 24 }, (_, i) => `p${i + 1}`);
  it('a table that fits is shown whole', () => {
    expect(raceRows(order.slice(0, RACE_ROWS), [])).toHaveLength(RACE_ROWS);
  });
  it('a bigger one shows the leaders, and the duelists wherever they are, with their real places', () => {
    const rows = raceRows(order, ['p20', 'p3']);
    expect(rows).toHaveLength(RACE_ROWS);
    expect(rows.map((r) => r.id)).toEqual(['p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p20']);
    expect(rows.at(-1)).toEqual({ id: 'p20', pos: 20 });
  });
});
