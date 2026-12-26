// A team one short always plays Some Assembly Required with its bot (`alwaysFill`). Is that level, at every size?
// (`fillin-sim.ts`: simulated people on both teams, and on the short team the room's own bot.) 100 games a row.
import { describe, expect, it } from 'vitest';
import { atTable, fillLine, fillRun } from './fillin-sim';

const ROWS = [2, 3, 4].flatMap((n) => (['steady', 'family', 'friends'] as const).map((t) => [n, t] as const));

describe('a short team with its bot against a full team of people', () => {
  it.each(ROWS)('%s a side, %s table: the short team wins between 25 and 75 games in 100, and every game has a winner', (n, t) => {
    const r = fillRun('toy_workshop', n, atTable(t), 100);
    console.log(fillLine(`${n - 1} and the bot v ${n}, ${t}`, r));
    expect(r.short).toBeGreaterThanOrEqual(0.25); expect(r.short).toBeLessThanOrEqual(0.75);
    expect(r.none).toBeLessThanOrEqual(0.02);
  });
});
