// What stops what: a toy walking past one defender, through the real engine (towerproto-matchups.ts). The whole table is
// pinned, so a change to any number in the rules shows here as the cells it moved; and what the table is meant to say
// are tests of their own, so a change that breaks one of them says which.
// To see the table: `npm run analyze:towers -- --matchups`. After a change that is meant, paste the new one here.
import { describe, expect, it } from 'vitest';
import { CROWDED } from '../core/minigames/engines/paths';
import { matchupTable, PACKS, pass, SETUPS, WAVES } from './towerproto-matchups';

const TABLE = `
Toys passing a stationary defender, at a table of 2 a side. Columns: wave 1, 6, 12, 18.

soldier:
  snowball                            stops it   stops it   stops it   stops it
  cannon                              95%        92%        90%        87%
  snowball, frost beside it           stops it   stops it   stops it   stops it
  cannon, frost beside it             stops it   stops it   stops it   stops it
  snowball + Big One                  stops it   stops it   stops it   stops it
  snowball + two together             stops it   stops it   stops it   stops it

mice:
  snowball                            all 3      all 3      2 of 3     2 of 3
  cannon                              all 3      all 3      all 3      all 3
  snowball, frost beside it           all 3      all 3      all 3      all 3
  cannon, frost beside it             all 3      all 3      all 3      all 3
  snowball + Big One                  all 3      all 3      all 3      all 3
  snowball + two together             all 3      all 3      all 3      all 3

bear:
  snowball                            62%        61%        59%        57%
  cannon                              37%        36%        35%        34%
  snowball, frost beside it           stops it   stops it   stops it   stops it
  cannon, frost beside it             81%        79%        77%        75%
  snowball + Big One                  90%        88%        87%        85%
  snowball + two together             stops it   stops it   stops it   stops it
`;

const packs = Object.keys(PACKS), setups = Object.keys(SETUPS);
const at = (pack: string, name: string, wave: number, aSide = 2) => pass(pack, SETUPS[name], wave, aSide);
/** What a setup did to a pack as one number: toys stopped first, then health taken. */
const score = (pack: string, name: string, wave: number) => { const r = at(pack, name, wave); return r.stopped * 10 + r.taken; };

describe('toys against defenders: the table', () => {
  it('is what it was (a change to the rules moves it: read the cells that moved, then paste the new table)', () => {
    expect(`\n${matchupTable(2)}\n`).toBe(TABLE);
  });
  it('the same walk gives the same result every time', () => {
    expect(at('mice', 'cannon', 6)).toEqual(at('mice', 'cannon', 6));
  });
});

describe('toys against defenders: what the numbers are meant to say', () => {
  it('the snowball is for one toy, the cannon for a pack', () => {
    for (const wave of WAVES) {
      for (const pack of ['soldier', 'bear']) expect(score(pack, 'snowball', wave), `${pack} ${wave}`).toBeGreaterThan(score(pack, 'cannon', wave) - 1e-9);
      expect(score('mice', 'cannon', wave), `mice ${wave}`).toBeGreaterThan(score('mice', 'snowball', wave) - 1e-9);
    }
    expect(at('bear', 'snowball', 1).taken).toBeGreaterThan(at('bear', 'cannon', 1).taken);
  });
  it('one defender standing still does not stop a bear, nor with a Big One of their own; two Big Ones together do', () => {
    for (const wave of WAVES) {
      for (const name of ['snowball', 'cannon', 'snowball + Big One']) expect(at('bear', name, wave).stopped, `${name} ${wave}`).toBe(0);
      expect(at('bear', 'snowball + two together', wave).stopped, `${wave}`).toBe(1);
    }
  });
  it('a teammate\'s frost helps every launcher against everything, and the Big One always helps', () => {
    for (const pack of packs) for (const wave of WAVES) {
      for (const w of ['snowball', 'cannon']) expect(score(pack, `${w}, frost beside it`, wave), `${pack} ${w} ${wave}`).toBeGreaterThanOrEqual(score(pack, w, wave) - 1e-9);
      expect(score(pack, 'snowball + Big One', wave), `${pack} ${wave}`).toBeGreaterThanOrEqual(score(pack, 'snowball', wave) - 1e-9);
    }
  });
  it('a later wave is never easier, and a table of four a side meets much sturdier toys', () => {
    for (const pack of packs) for (const name of setups) for (let i = 1; i < WAVES.length; i++) expect(score(pack, name, WAVES[i]), `${pack}, ${name}, wave ${WAVES[i]}`).toBeLessThanOrEqual(score(pack, name, WAVES[i - 1]) + 1e-9);
    expect(at('bear', 'snowball', 1, 4).taken).toBeCloseTo(at('bear', 'snowball', 1, 2).taken / 2 ** CROWDED, 1);
  });
});
