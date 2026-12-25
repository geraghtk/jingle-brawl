// A short team with its bot against a full team of people, in the team games where a captain may also play one
// short: Mecha Santa Mayhem and Some Assembly Required (Elf Snowball Chaos has its own file: `towerproto-fillin.balance.ts`).
// `fillin-sim.ts` plays them: simulated people on both teams, and on the short team the room's own bot. 100 games a row.
import { describe, expect, it } from 'vitest';
import { atTable, fillLine, fillRun } from './fillin-sim';
import type { FillRow } from './fillin-sim';

type T = 'steady' | 'family' | 'friends';
const ROWS: [string, string, T][] = (['mecha_santa', 'gift_conveyor'] as const).flatMap((id) => (['steady', 'family', 'friends'] as const).map((t): [string, string, T] => [id, id === 'mecha_santa' ? 'Mecha Santa Mayhem' : 'Some Assembly Required', t]));
const cache = new Map<string, FillRow>();
const of = (id: string, name: string, t: T) => {
  const label = `${name}: 2 and the bot v 3, ${t}`;
  if (!cache.has(label)) { const r = fillRun(id, 3, atTable(t), 100); console.log(fillLine(label, r)); cache.set(label, r); }
  return cache.get(label)!;
};

describe('a short team with its bot against a full team of people', () => {
  it.each(ROWS)('%s (%s), %s table: every game has a winner (the host is left to decide at most 2 in 100)', (id, name, t) => {
    expect(of(id, name, t).none).toBeLessThanOrEqual(0.02);
  });
  // (30 to 70, not the 35 to 65 of teams of people: a bot is one way of playing, and a table is many)
  it.each(ROWS)('%s (%s), %s table: it is level: the short team wins between 30 and 70 games in 100', (id, name, t) => {
    const r = of(id, name, t);
    expect(r.short).toBeGreaterThanOrEqual(0.3); expect(r.short).toBeLessThanOrEqual(0.7);
  });
});
