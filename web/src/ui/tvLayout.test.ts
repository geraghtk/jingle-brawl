import { describe, expect, it } from 'vitest';
import { bestGrid, breakable, fitBlock, fitText, linesAt, PIC_W, railShape, railWidths } from './tvLayout';

describe('the TV stage: names that fit', () => {
  it('a line breaks at spaces and after a hyphen, never inside a word', () => {
    expect(breakable('Bartholomew-Alexander')).toEqual(['Bartholomew-', 'Alexander']);
    expect(breakable('A really  long gift')).toEqual(['A', 'really', 'long', 'gift']);
    expect(breakable('Al')).toEqual(['Al']);
  });

  it('a short name is set at the biggest size', () => {
    expect(fitText('Bob', { width: 60, max: 10, min: 4 })).toEqual({ size: 10, lines: 1, tight: false });
  });

  it('a long name shrinks until it fits on one line', () => {
    const f = fitText('Bartholomew-Alexander', { width: 60, max: 10, min: 3 });
    expect(f.tight).toBe(false);
    expect(f.size).toBeLessThan(10);
    expect(linesAt('Bartholomew-Alexander', 60, f.size)).toBe(1);
  });

  it('with two lines allowed it wraps between the words and stays bigger', () => {
    const one = fitText('Bartholomew-Alexander', { width: 60, max: 10, min: 3 });
    const two = fitText('Bartholomew-Alexander', { width: 60, max: 10, min: 3, maxLines: 2 });
    expect(two.size).toBeGreaterThan(one.size);
    expect(two.lines).toBe(2);
    // no single piece is wider than the box at that size
    for (const part of breakable('Bartholomew-Alexander')) expect(part.length * 0.63 * two.size).toBeLessThanOrEqual(60);
  });

  it('capitals are wider, so they are set smaller', () => {
    const lower = fitText('Bartholomew-Alexander', { width: 60, max: 12, min: 3 });
    const upper = fitText('BARTHOLOMEW-ALEXANDER', { width: 60, max: 12, min: 3, upper: true });
    expect(upper.size).toBeLessThan(lower.size);
  });

  it('a word that cannot fit even at the smallest size is flagged, at the smallest size', () => {
    expect(fitText('x'.repeat(60), { width: 20, max: 8, min: 3 })).toEqual({ size: 3, lines: 1, tight: true });
  });

  it('a long gift name uses its lines', () => {
    const name = 'The World\'s Largest Novelty Inflatable Reindeer Lawn Ornament';
    const f = fitText(name, { width: 50, max: 7, min: 2.5, maxLines: 3 });
    expect(f.tight).toBe(false);
    expect(linesAt(name, 50, f.size)).toBeLessThanOrEqual(3);
  });
});

describe('the TV stage: grids', () => {
  it('fills the area with the biggest tiles that fit', () => {
    expect(bestGrid(1, 80, 60)).toEqual({ cols: 1, rows: 1, tile: 60 });
    const g = bestGrid(8, 80, 60, { ratio: 1.3, gap: 2 });
    expect(g.cols * g.rows).toBeGreaterThanOrEqual(8);
    expect(g.cols * g.tile + (g.cols - 1) * 2).toBeLessThanOrEqual(80 + 1e-6);
    expect(g.rows * g.tile * 1.3 + (g.rows - 1) * 2).toBeLessThanOrEqual(60 + 1e-6);
  });

  it('every table size from 1 to 30 fits its area', () => {
    for (let n = 1; n <= 30; n++) {
      const g = bestGrid(n, 84, 62, { ratio: 1.35, gap: 1.5, maxTile: 20 });
      expect(g.tile).toBeGreaterThan(0);
      expect(g.tile).toBeLessThanOrEqual(20);
      expect(g.cols * g.rows).toBeGreaterThanOrEqual(n);
      expect(g.cols * g.tile + (g.cols - 1) * 1.5).toBeLessThanOrEqual(84 + 1e-6);
      expect(g.rows * g.tile * 1.35 + (g.rows - 1) * 1.5).toBeLessThanOrEqual(62 + 1e-6);
    }
  });

  it('the rail: one row for a usual table, two rows of smaller tiles for a big one, always inside the picture', () => {
    expect(railShape(6)).toMatchObject({ rows: 1, cols: 6, compact: false });
    expect(railShape(8)).toMatchObject({ rows: 1, cols: 8, compact: false });
    expect(railShape(14)).toMatchObject({ rows: 2, cols: 7, compact: true });
    for (let n = 1; n <= 30; n++) {
      const r = railShape(n);
      expect(r.cols * r.rows).toBeGreaterThanOrEqual(n);
      expect(r.cols * r.tileW + (r.cols - 1) * 1.2).toBeLessThanOrEqual(PIC_W - 6 + 1e-6);
    }
  });
});

describe('one size for a row of names', () => {
  it('a row is set at what its longest ordinary name needs; a very long name alone is smaller', async () => {
    const { fitRow, fitText, LONG_NAME } = await import('./tvLayout');
    const o = { width: 18, max: 2.6, min: 1.1, maxLines: 1 };
    expect(fitRow(['Al', 'Bo'], o)).toBe(o.max);
    expect(fitRow([], o)).toBe(o.max);
    const row = ['Kevin', 'Bot Tinsel', 'Bot Sprinkle', 'Bot Mittens'];
    const size = fitRow(row, o);
    expect(size).toBe(Math.min(...row.map((n) => fitText(n, o).size)));   // "Bot Sprinkle" sets it: everyone alike
    expect(fitRow([...row, 'Bartholomew-Alexander'], o)).toBe(size);       // the long name does not drag the row down
    expect('Bartholomew-Alexander'.length).toBeGreaterThan(LONG_NAME);
    expect(fitText('Bartholomew-Alexander', o).size).toBeLessThan(size);    // it alone is smaller
  });
});

describe('railWidths', () => {
  it("a long name's tile grows into the spare room so it is set at the row's size; the others keep theirs", () => {
    const w = railWidths(['Alice', 'Bartholomew-Alexander', 'Charlotte'], { width: 170, tileW: 30, chrome: 12, size: 2.6, gap: 1.2 });
    expect(w[0]).toBe(30);
    expect(w[2]).toBe(30);
    expect(w[1]).toBeGreaterThan(30);
    expect(linesAt('Bartholomew-Alexander', w[1] - 12, 2.6)).toBe(1);
  });
  it('with no room to spare, the long tiles share what there is and the rail never grows past its width', () => {
    const names = ['Bartholomew-Alexander', 'Maximiliana-Josephine', 'Al', 'Bo', 'Cy'];
    const w = railWidths(names, { width: 100, tileW: 18, chrome: 8, size: 2.6, gap: 1.2 });
    expect(w.reduce((a, x) => a + x, 0) + 1.2 * 4).toBeLessThanOrEqual(100 + 1e-6);
    expect(w[2]).toBeGreaterThanOrEqual(18 * 0.75);   // (a short name gives up room, never below three quarters)
  });
});

describe('railWidths on a full rail', () => {
  it('with no spare room, short names give up some of their tile so the long one fits; the rail keeps its width', () => {
    const names = ['Alice', 'Bob', 'Bartholomew-Alexander', 'Christopher', 'Fay', 'Dee', 'Eli'];
    const tileW = 23.5, gap = 1.2, width = tileW * 7 + gap * 6;
    const w = railWidths(names, { width, tileW, chrome: 11, size: 1.9, gap });
    expect(w.reduce((a, x) => a + x, 0) + gap * 6).toBeLessThanOrEqual(width + 1e-6);
    expect(w[2]).toBeGreaterThan(tileW);
    expect(w[0]).toBeLessThan(tileW);
    expect(w[0]).toBeGreaterThanOrEqual(tileW * 0.75);
    expect(linesAt('Alice', w[0] - 11, 1.9)).toBe(1);
  });
});

describe('a paragraph in a box (the critic\'s review)', () => {
  const words = (n: number) => Array.from({ length: n }, (_, i) => ['the', 'critic', 'adjusts', 'a', 'monocle'][i % 5]).join(' ');
  it('a short one is set as big as allowed; a long one shrinks until every line is inside; the longest allowed still fits', () => {
    const box = { width: 84, height: 18, max: 2.7, min: 1.7, leading: 1.4 };
    expect(fitBlock(words(10), box)).toMatchObject({ size: 2.7, tight: false });
    const long = fitBlock(words(70), box);
    expect(long.size).toBeLessThan(2.7);
    expect(long.lines * long.size * 1.4).toBeLessThanOrEqual(18);
    const longest = fitBlock(words(200).slice(0, 600), box);                 // (a verdict is cut at 600 characters)
    expect(longest.tight).toBe(false);
    expect(longest.size).toBeGreaterThanOrEqual(1.7);
  });
  it('says so when even the smallest size is too big for the box', () => {
    expect(fitBlock(words(400), { width: 30, height: 6, max: 2, min: 1.6, leading: 1.3 })).toMatchObject({ size: 1.6, tight: true });
  });
});
