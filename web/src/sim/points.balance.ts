// The points model's slow check (`npm run test:balance`): a night whose phone games end from the pool
// (sim/points-pool.ts) must say the same as a night whose phone games are played press by press in the night's own
// room, on the same seeds. The two are not the same nights (another ending sends the gift, and so the next
// Reprisal, another way), so they are compared as sets of nights, within a tolerance that is a decision: wide
// enough for the noise of this many nights, narrow enough that a pool dealt onto the wrong seats, a reward paid
// twice or a series cut short would fall outside it.
import { describe, expect, it } from 'vitest';
import { playNights, summarize } from './points';
import type { Night } from './points';
import { Pool } from './points-pool';

const pool = new Pool({ size: 40 });
/** Nights each way, by table size (a night played out takes seconds at a big table). */
const NIGHTS: Record<number, number> = { 6: 60, 10: 24 };
/** How far apart the two may be: duels a night, a player's Party Score, a player's points from phone games (each as
 *  a share of the pooled figure), and the share of duels a phone game settles (in points of a hundred). */
const WITHIN = { duels: 0.12, score: 0.12, games: 0.2, phones: 0.1, aGame: 0.25 };
/** What one game of each kind paid, and how many there were (the nights differ; one game of a kind should not). */
function perGame(nights: Night[]): Record<string, { n: number; points: number }> {
  const out: Record<string, { n: number; points: number }> = {};
  for (const night of nights) for (const a of night.arenas) {
    const k = `${a.gameId} ${a.mode}`, o = (out[k] ??= { n: 0, points: 0 });
    o.n += 1;
    o.points += Object.values(a.rewards).reduce((x, y) => x + y, 0);
  }
  return out;
}

describe.each(Object.keys(NIGHTS).map(Number))('%i players: pooled endings against games played out', (players) => {
  const nights = NIGHTS[players];
  const pooledNights = playNights({ players, nights, pool }), realNights = playNights({ players, nights, pool, real: true });
  const pooled = summarize(pooledNights), real = summarize(realNights);
  const gamesPooled = perGame(pooledNights), gamesReal = perGame(realNights);
  const gamePoints = (s: typeof pooled) => s.total - (s.bySource.duel || 0) - (s.bySource.call || 0);
  const phones = (s: typeof pooled) => 1 - (s.games.room || 0) / s.duels;
  console.log(`${players} players, ${nights} nights: duels ${pooled.duels.toFixed(1)} pooled, ${real.duels.toFixed(1)} played out | Party Score ${pooled.total.toFixed(2)}, ${real.total.toFixed(2)} | phone games' points ${gamePoints(pooled).toFixed(2)}, ${gamePoints(real).toFixed(2)} | duels on the phones ${(phones(pooled) * 100).toFixed(0)}%, ${(phones(real) * 100).toFixed(0)}%`);
  for (const k of new Set([...Object.keys(pooled.bySource), ...Object.keys(real.bySource)])) console.log(`  ${k.padEnd(28)} ${(pooled.bySource[k] || 0).toFixed(2)} pooled, ${(real.bySource[k] || 0).toFixed(2)} played out`);

  it('as many duels a night', () => {
    expect(Math.abs(real.duels - pooled.duels) / pooled.duels).toBeLessThan(WITHIN.duels);
  });
  it('the same Party Score for a player', () => {
    expect(Math.abs(real.total - pooled.total) / pooled.total).toBeLessThan(WITHIN.score);
  });
  it('the same points from phone games', () => {
    expect(Math.abs(gamePoints(real) - gamePoints(pooled)) / gamePoints(pooled)).toBeLessThan(WITHIN.games);
  });
  it('the wheel lands on a phone game as often', () => {
    expect(Math.abs(phones(real) - phones(pooled))).toBeLessThan(WITHIN.phones);
  });
  it('one game of a kind pays as much either way', () => {
    // (kinds that came up at least 20 times each way: fewer says nothing)
    const both = Object.keys(gamesPooled).filter((k) => gamesPooled[k].n >= 20 && (gamesReal[k]?.n || 0) >= 20);
    expect(both.length).toBeGreaterThan(2);
    for (const k of both) {
      const a = gamesPooled[k].points / gamesPooled[k].n, b = gamesReal[k].points / gamesReal[k].n;
      console.log(`  ${players} players, one ${k}: ${a.toFixed(2)} points pooled (${gamesPooled[k].n} games), ${b.toFixed(2)} played out (${gamesReal[k].n})`);
      if (a === 0) expect(b, k).toBe(0);
      else expect(Math.abs(b - a) / a, k).toBeLessThan(WITHIN.aGame);
    }
  });
  it('every source that pays in one pays in the other', () => {
    expect(Object.keys(real.bySource).sort()).toEqual(Object.keys(pooled.bySource).sort());
  });
});
