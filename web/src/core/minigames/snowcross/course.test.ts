// The course generator: every seed has a course that keeps the sport's rules, and the same seed is the same hill.
import { describe, expect, it } from 'vitest';
import { courseFault, courseOf, featureHeight, hillAt, HALF_WIDTH, jumpNear, LENGTH_BAND, lineOf, pieceAt } from './course';

describe('snowboard cross courses', () => {
  it('four hundred seeds: every one has a course that breaks no rule, and they are not all the same hill', () => {
    const shapes = new Set<string>();
    for (let seed = 0; seed < 400; seed++) {
      const c = courseOf(seed);
      expect(courseFault(c), `seed ${seed}`).toBeNull();
      expect(c.length).toBeGreaterThanOrEqual(LENGTH_BAND[0]);
      expect(c.length).toBeLessThanOrEqual(LENGTH_BAND[1]);
      expect(c.half).toBe(HALF_WIDTH);
      shapes.add(c.pieces.map((p) => `${Math.sign(p.curve)}${p.feature}`).join(','));
    }
    expect(shapes.size).toBeGreaterThan(150);
  });

  it('the same seed is the same hill, piece for piece', () => {
    expect(JSON.stringify(courseOf(77))).toBe(JSON.stringify(courseOf(77)));
    expect(JSON.stringify(courseOf(77))).not.toBe(JSON.stringify(courseOf(78)));
  });

  it('the grammar: a steep straight start into rollers, turns with banks, features that grow, the kicker last', () => {
    for (const seed of [1, 2, 3, 40, 500, 9001]) {
      const c = courseOf(seed);
      expect(c.pieces[0]).toMatchObject({ curve: 0, feature: 'none' });
      expect(c.pieces[0].slope).toBeGreaterThan(c.pieces[2].slope);
      expect(c.pieces[1].feature).toBe('rollers');
      const turns = c.pieces.filter((p) => p.curve !== 0);
      expect(turns.length).toBeGreaterThanOrEqual(6);
      for (const t of turns) { expect(t.bank).toBeGreaterThan(0.5); expect(1 / Math.abs(t.curve)).toBeGreaterThanOrEqual(30); }
      expect(c.jumps[c.jumps.length - 1]).toMatchObject({ kind: 'kicker', size: 3 });
      expect(c.jumps[0].size).toBeLessThanOrEqual(2);
      // a jump is on a straight, with room after the turn before it
      for (const j of c.jumps) expect(c.pieces[pieceAt(c, j.at)].curve).toBe(0);
    }
  });

  it('a turn eases in and out; the snow is built up at a lip and through the rollers, and flat elsewhere', () => {
    const c = courseOf(2);
    const turn = c.pieces.findIndex((p) => p.curve !== 0), from = c.starts[turn], p = c.pieces[turn];
    expect(hillAt(c, from).curve).toBe(0);
    expect(Math.abs(hillAt(c, from + 3).curve)).toBeLessThan(Math.abs(p.curve));
    expect(hillAt(c, from + p.len / 2).curve).toBeCloseTo(p.curve, 6);
    expect(hillAt(c, from + p.len / 2).bank).toBeCloseTo(p.bank, 6);
    const j = c.jumps[0];
    expect(featureHeight(c, j.at)).toBeCloseTo(j.height, 6);
    expect(featureHeight(c, j.at - j.up - 1)).toBe(0);
    expect(featureHeight(c, j.at + j.down + 1)).toBe(0);
    expect(featureHeight(c, c.rollers[0].from + 4.5)).toBeGreaterThan(0.4);
    expect(featureHeight(c, 5)).toBe(0);
    expect(jumpNear(c, j.at + 3)).toBe(0);
  });

  it('the line for a picture runs the whole course and always downhill', () => {
    const c = courseOf(5), line = lineOf(c);
    expect(line[line.length - 1].s).toBeGreaterThanOrEqual(c.length);
    for (let i = 1; i < line.length; i++) expect(line[i].drop).toBeGreaterThan(line[i - 1].drop);
  });
});
