// North Pole Snowboard Cross: what its numbers must stay within. The duel: one race is short. The team knockout
// (snowcross-sim.ts): an event of every size is over inside its band, either team wins as often as the other when
// they are the same people, and every event ends by itself with a winner. A prototype is not in arena.balance.ts,
// so the checks every game gets are made here for both its forms. What is known to be off is a WANTED test
// (`it.fails`), as in arena.balance.ts.
import { describe, expect, it } from 'vitest';
import { planFor } from '../core/minigames/snowcross/bracket';
import { playMany, said, say } from './arena-sim';
import type { Played } from './arena-sim';
import { measure, SNOWCROSS } from './snowcross-sim';
import type { Measured } from './snowcross-sim';

const GAMES = 100;
/** Nine events in ten are over inside this many seconds: five minutes for a field of four or five (three races),
 *  eight minutes for six to eight (five races), ten minutes for any bigger field (six or seven races). */
const BAND = (n: number) => (n <= 5 ? 300 : n <= 8 ? 480 : 600);
const SIZES = [4, 5, 6, 7, 8, 10, 12, 16];
const EVEN = SIZES.filter((n) => n % 2 === 0);
/** What is known to be off, by field size, and what the numbers were when it was written down. */
const KNOWN_LONG: Record<number, string> = {};
const KNOWN_SIDES: Record<number, string> = {};

const cache = new Map<number, Measured>();
const field = (n: number) => {
  if (!cache.has(n)) {
    const m = measure({ a: Math.ceil(n / 2), b: Math.floor(n / 2), table: 'family' }, GAMES, 1000 * n);
    console.log(`knockout, ${n} riders (${m.field.a} v ${m.field.b}), a family table: ${m.secs[1].toFixed(0)} s (${m.secs[0].toFixed(0)} to ${m.secs[2].toFixed(0)}) | A ${said(m.a)} B ${said(m.b)} none ${m.none.k} | did not finish ${said(m.dnf)}${m.stuck ? ` | ${m.stuck} STUCK` : ''}`);
    cache.set(n, m);
  }
  return cache.get(n)!;
};
let duels: Played | null = null;
const duel = () => (duels ??= say('the duel, a family table', playMany({ gameId: SNOWCROSS, mode: 'direct_duel', players: 2, games: 200, people: 'family' })));

describe('the duel: one race between two', () => {
  it('always ends by itself with a winner', () => {
    expect(duel().stuck).toBe(0);
    expect(duel().none.p).toBeLessThanOrEqual(0.03);
  });
  it('is short: nine races in ten are over inside 90 seconds, gate and all', () => {
    expect(duel().secsHi).toBeLessThanOrEqual(90);
  });
  it('neither lane is the better one: 40 to 60', () => {
    expect(duel().a.p).toBeGreaterThanOrEqual(0.4); expect(duel().a.p).toBeLessThanOrEqual(0.6);
  });
});

describe.each(SIZES)('the knockout, %i riders', (n) => {
  it('always ends by itself, with every race the plan has, and the host is asked to decide at most 3 events in 100', () => {
    const m = field(n);
    expect(m.stuck).toBe(0);
    for (const e of m.all) expect(e.heats.length, e.reason).toBe(planFor(n).races);
    expect(m.none.p).toBeLessThanOrEqual(0.03);
  });
  (KNOWN_LONG[n] ? it.fails : it)(`${KNOWN_LONG[n] ? `WANTED (today ${KNOWN_LONG[n]}): ` : ''}nine events in ten are over inside ${BAND(n) / 60} minutes`, () => {
    expect(field(n).secs[2]).toBeLessThanOrEqual(BAND(n));
  });
});

describe.each(EVEN)('the knockout, %i riders in even teams of the same people', (n) => {
  (KNOWN_SIDES[n] ? it.fails : it)(`${KNOWN_SIDES[n] ? `WANTED (today ${KNOWN_SIDES[n]}): ` : ''}either team wins between 40 and 60 events in 100`, () => {
    const m = field(n);
    expect(m.a.p).toBeGreaterThanOrEqual(0.4); expect(m.a.p).toBeLessThanOrEqual(0.6);
  });
});

describe('the knockout, every even field together', () => {
  it('neither team is the better one: 45 to 55', () => {
    const all = EVEN.flatMap((n) => field(n).all), a = all.filter((e) => e.winnerTeam === 'A').length / all.length;
    expect(a).toBeGreaterThanOrEqual(0.45); expect(a).toBeLessThanOrEqual(0.55);
  });
});
