// What stops what: a toy walking past one tower, through the real engine (towerproto-matchups.ts). The whole table
// is pinned, so a change to any number in the rules (a toy's health or pace, a launcher's hurt, the reach, what a
// level or a wave adds) shows here as the cells it moved; and the things the table is meant to say are tests of
// their own, so a change that breaks one of them says which.
// To see the table: `npm run analyze:towerproto -- --matchups`. After a change that is meant, paste the new one here.
import { describe, expect, it } from 'vitest';
import { LEVELS, matchupTable, PACKS, pass, SETUPS, WAVES } from './towerproto-matchups';
import type { Setup } from './towerproto-matchups';

const TABLE = `
Toys against one tower, at a table of 2 a side. Columns: wave 1, 3, 5, 8.

soldier:
  snowball, level 1                   stops it   stops it   85%        62%
  snowball, level 2                   stops it   stops it   stops it   93%
  snowball, level 3                   stops it   stops it   stops it   stops it
  cannon, level 1                     stops it   68%        51%        37%
  cannon, level 2                     stops it   stops it   77%        56%
  cannon, level 3                     stops it   stops it   stops it   75%
  snowball + Big One, level 1         stops it   stops it   stops it   stops it
  snowball + Big One, level 2         stops it   stops it   stops it   stops it
  snowball + Big One, level 3         stops it   stops it   stops it   stops it
  cannon + Big One, level 1           stops it   stops it   stops it   stops it
  cannon + Big One, level 2           stops it   stops it   stops it   stops it
  cannon + Big One, level 3           stops it   stops it   stops it   stops it
  snowball, frost next door, level 1  stops it   stops it   stops it   89%
  snowball, frost next door, level 2  stops it   stops it   stops it   stops it
  snowball, frost next door, level 3  stops it   stops it   stops it   stops it
  cannon, frost next door, level 1    stops it   98%        74%        54%
  cannon, frost next door, level 2    stops it   stops it   stops it   80%
  cannon, frost next door, level 3    stops it   stops it   stops it   stops it

mice:
  snowball, level 1                   all 4      2 of 4     1 of 4     1 of 4
  snowball, level 2                   all 4      all 4      2 of 4     1 of 4
  snowball, level 3                   all 4      all 4      all 4      2 of 4
  cannon, level 1                     all 4      3 of 4     3 of 4     69%
  cannon, level 2                     all 4      all 4      3 of 4     3 of 4
  cannon, level 3                     all 4      all 4      all 4      3 of 4
  snowball + Big One, level 1         all 4      3 of 4     2 of 4     2 of 4
  snowball + Big One, level 2         all 4      all 4      3 of 4     2 of 4
  snowball + Big One, level 3         all 4      all 4      all 4      3 of 4
  cannon + Big One, level 1           all 4      all 4      all 4      1 of 4
  cannon + Big One, level 2           all 4      all 4      all 4      all 4
  cannon + Big One, level 3           all 4      all 4      all 4      all 4
  snowball, frost next door, level 1  all 4      3 of 4     2 of 4     1 of 4
  snowball, frost next door, level 2  all 4      all 4      3 of 4     2 of 4
  snowball, frost next door, level 3  all 4      all 4      all 4      3 of 4
  cannon, frost next door, level 1    all 4      all 4      all 4      3 of 4
  cannon, frost next door, level 2    all 4      all 4      all 4      all 4
  cannon, frost next door, level 3    all 4      all 4      all 4      all 4

bear:
  snowball, level 1                   84%        56%        42%        30%
  snowball, level 2                   stops it   84%        63%        46%
  snowball, level 3                   stops it   stops it   84%        61%
  cannon, level 1                     50%        33%        25%        18%
  cannon, level 2                     75%        50%        38%        27%
  cannon, level 3                     stops it   67%        50%        37%
  snowball + Big One, level 1         stops it   96%        72%        52%
  snowball + Big One, level 2         stops it   stops it   stops it   89%
  snowball + Big One, level 3         stops it   stops it   stops it   stops it
  cannon + Big One, level 1           stops it   73%        55%        40%
  cannon + Big One, level 2           stops it   stops it   98%        71%
  cannon + Big One, level 3           stops it   stops it   stops it   stops it
  snowball, frost next door, level 1  stops it   81%        61%        44%
  snowball, frost next door, level 2  stops it   stops it   91%        66%
  snowball, frost next door, level 3  stops it   stops it   stops it   88%
  cannon, frost next door, level 1    73%        48%        36%        26%
  cannon, frost next door, level 2    stops it   73%        55%        40%
  cannon, frost next door, level 3    stops it   97%        73%        53%
`;

const packs = Object.keys(PACKS), setups = Object.entries(SETUPS);
const at = (pack: string, name: string, level: number, wave: number, aSide = 2) => pass(pack, { ...SETUPS[name], level } as Setup, wave, aSide);
/** Everything a setup did to a pack as one number: toys stopped first, then health taken. */
const score = (pack: string, name: string, level: number, wave: number) => { const r = at(pack, name, level, wave); return r.stopped * 10 + r.taken; };

describe('toys against towers: the table', () => {
  it('is what it was (a change to the rules moves it: read the cells that moved, then paste the new table)', () => {
    expect(`\n${matchupTable(2)}\n`).toBe(TABLE);
  });
  it('the same walk gives the same result every time', () => {
    expect(at('mice', 'cannon', 2, 5)).toEqual(at('mice', 'cannon', 2, 5));
  });
  it('a table of four a side meets toys twice as sturdy: wave 1 there is wave 5 at a table of two', () => {
    for (const pack of packs) for (const [name] of setups) expect(at(pack, name, 1, 1, 4).taken, `${pack}, ${name}`).toBeCloseTo(at(pack, name, 1, 5, 2).taken, 6);
  });
});

describe('toys against towers: what the numbers are meant to say', () => {
  it('the first wave: one level-1 launcher of either kind stops a soldier, and stops all four mice', () => {
    for (const name of ['snowball', 'cannon']) {
      expect(at('soldier', name, 1, 1).stopped, name).toBe(1);
      expect(at('mice', name, 1, 1).stopped, name).toBe(4);
    }
  });
  it('the first wave: no launcher stops a bear by itself; with the Big One, or with frost next door, a snowball does', () => {
    expect(at('bear', 'snowball', 1, 1).stopped).toBe(0);
    expect(at('bear', 'cannon', 1, 1).stopped).toBe(0);
    expect(at('bear', 'snowball + Big One', 1, 1).stopped).toBe(1);
    expect(at('bear', 'snowball, frost next door', 1, 1).stopped).toBe(1);
  });
  it('the snowball is for one toy: it takes more off a soldier and a bear than the cannon does, at every level and wave', () => {
    for (const pack of ['soldier', 'bear']) for (const level of LEVELS) for (const wave of WAVES) {
      const a = at(pack, 'snowball', level, wave), b = at(pack, 'cannon', level, wave);
      expect(a.taken, `${pack} level ${level} wave ${wave}`).toBeGreaterThanOrEqual(b.taken - 1e-9);
      if (!(a.stopped && b.stopped)) expect(a.taken, `${pack} level ${level} wave ${wave}`).toBeGreaterThan(b.taken);
    }
  });
  it('the cannon is for a pack: it stops at least as many mice as the snowball at every level and wave, and more once they are sturdy', () => {
    let more = 0;
    for (const level of LEVELS) for (const wave of WAVES) {
      const a = at('mice', 'cannon', level, wave), b = at('mice', 'snowball', level, wave);
      expect(a.taken, `level ${level} wave ${wave}`).toBeGreaterThanOrEqual(b.taken - 1e-9);
      if (a.stopped > b.stopped) more += 1;
    }
    expect(more).toBeGreaterThanOrEqual(4);
  });
  it('a level never hurts and a later wave never helps: every row of the table only gets better with level and worse with wave', () => {
    for (const pack of packs) for (const [name] of setups) {
      for (const wave of WAVES) for (let i = 1; i < LEVELS.length; i++) expect(score(pack, name, LEVELS[i], wave), `${pack}, ${name}, wave ${wave}, level ${LEVELS[i]}`).toBeGreaterThanOrEqual(score(pack, name, LEVELS[i - 1], wave) - 1e-9);
      for (const level of LEVELS) for (let i = 1; i < WAVES.length; i++) expect(score(pack, name, level, WAVES[i]), `${pack}, ${name}, level ${level}, wave ${WAVES[i]}`).toBeLessThanOrEqual(score(pack, name, level, WAVES[i - 1]) + 1e-9);
    }
  });
  it('a level is worth having: somewhere in every row of soldiers and bears, level 3 stops what level 1 does not', () => {
    for (const pack of ['soldier', 'bear']) for (const name of ['snowball', 'cannon']) {
      expect(WAVES.some((w) => at(pack, name, 3, w).stopped > at(pack, name, 1, w).stopped), `${pack}, ${name}`).toBe(true);
    }
  });
  it('the Big One always helps, and so does frost next door', () => {
    for (const pack of packs) for (const weapon of ['snowball', 'cannon']) for (const level of LEVELS) for (const wave of WAVES) {
      const plain = score(pack, weapon, level, wave);
      expect(score(pack, `${weapon} + Big One`, level, wave), `${pack}, ${weapon} + Big One, level ${level}, wave ${wave}`).toBeGreaterThanOrEqual(plain - 1e-9);
      expect(score(pack, `${weapon}, frost next door`, level, wave), `${pack}, ${weapon} + frost, level ${level}, wave ${wave}`).toBeGreaterThanOrEqual(plain - 1e-9);
    }
  });
  it('toys outgrow a tower that never levels: by wave 5 a level-1 snowball no longer stops a soldier, and a level-3 one still does at wave 8', () => {
    expect(at('soldier', 'snowball', 1, 3).stopped).toBe(1);
    expect(at('soldier', 'snowball', 1, 5).stopped).toBe(0);
    expect(at('soldier', 'snowball', 3, 8).stopped).toBe(1);
  });
  it('late on nobody holds the street alone: at wave 8 no level-1 launcher stops a bear, whatever it has with it, and none stops all four mice by itself', () => {
    for (const [name] of setups) expect(at('bear', name, 1, 8).stopped, name).toBe(0);
    for (const name of ['snowball', 'cannon']) expect(at('mice', name, 1, 8).stopped, name).toBeLessThan(4);
  });
  it('but two things together at the top level do: a level-3 launcher with the Big One stops a wave-8 bear', () => {
    expect(at('bear', 'snowball + Big One', 3, 8).stopped).toBe(1);
    expect(at('bear', 'cannon + Big One', 3, 8).stopped).toBe(1);
  });
});
