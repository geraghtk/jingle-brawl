// SVG paints in source order (later = on top), so a hat must come AFTER the face it sits on.
// Santa's and the elf's hats used to be drawn first, so the face covered the brim.
import { beforeAll, describe, expect, it } from 'vitest';

let svg: Record<string, string>;
beforeAll(async () => {
  (globalThis as { location?: unknown }).location ??= { search: '' }; // mascots.ts reads ?mascots=0
  svg = (await import('./mascots')).svg;
});

const at = (s: string, fill: string) => {
  const i = s.indexOf(`fill="${fill}"`);
  expect(i, `${fill} is drawn`).toBeGreaterThan(-1);
  return i;
};

describe('mascots: hats sit on top of heads', () => {
  it("Santa: the face is drawn first, then the hat, its white brim and the bobble", () => {
    const face = at(svg.santa, '#f6c7a6');
    expect(at(svg.santa, '#d7263d')).toBeGreaterThan(face); // red hat
    expect(svg.santa.indexOf('<rect')).toBeGreaterThan(face); // white brim
  });
  it('the elf: the face is drawn first, then the hat and its band', () => {
    const face = at(svg.elf, '#f8d2b5');
    expect(at(svg.elf, '#1f9d55')).toBeGreaterThan(face); // green hat
    expect(at(svg.elf, '#d7263d')).toBeGreaterThan(face); // red band
  });
});

describe('mascots: what they say', () => {
  let lines: Record<string, readonly string[]>;
  let line: (moment: string, x?: string | number, game?: unknown, salt?: string) => string;
  beforeAll(async () => { const m = await import('./mascots'); lines = m.lines; line = m.line; });
  // Each line with a long name / amount filled in, as the bubble would show it
  const render = (l: string) => l.replace(/\{name\}/g, 'Alexandra-Jo').replace(/\{chips\}/g, '4 chips');
  const PLACEHOLDER: Record<string, string> = { noBids: '{name}', gambit: '{name}', reprisal: '{name}', bigBid: '{chips}', tax: '{chips}' };

  it('every moment has plenty of lines, so they rarely repeat', () => {
    expect(Object.keys(lines).length).toBeGreaterThanOrEqual(15);
    for (const [moment, pool] of Object.entries(lines)) expect(pool.length, moment).toBeGreaterThanOrEqual(18);
  });
  it('no line repeats within a moment', () => {
    for (const [moment, pool] of Object.entries(lines)) {
      const said = pool.map(render);
      expect(new Set(said).size, moment).toBe(said.length);
    }
  });
  it('lines fit a speech bubble, use no em dashes, and use their placeholder', () => {
    for (const [moment, pool] of Object.entries(lines)) {
      for (const l of pool) {
        const s = render(l);
        expect(s.length, `${moment}: ${s}`).toBeLessThanOrEqual(90);
        expect(s, moment).not.toMatch(/—|\s–\s/);
        if (PLACEHOLDER[moment]) expect(l, `${moment}: ${l}`).toContain(PLACEHOLDER[moment]);
        else expect(l, moment).not.toMatch(/\{\w+\}/);
      }
    }
  });
  it('a moment uses its whole pool before a line comes round again, and fills in the name and the amount', () => {
    const game = { createdAt: 4242, gifts: {}, players: {} };
    const pool = lines.noBids!;
    const said = Array.from({ length: pool.length }, () => line('noBids', 'Mo', game));
    expect(new Set(said).size).toBe(pool.length);
    for (const s of said) expect(s).not.toMatch(/\{/);
    expect(line('tax', 3, game)).toMatch(/3 chips/);
    expect(line('bigBid', 1, game)).toMatch(/1 chip(?!s)/);
  });
});
