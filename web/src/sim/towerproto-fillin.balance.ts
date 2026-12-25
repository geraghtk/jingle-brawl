// A team one short always plays Elf Snowball Chaos with its bot (`alwaysFill`). Is that level? (`fillin-sim.ts`: simulated
// people on both teams, and on the short team the room's own bot.) 150 games a row.
import { describe, expect, it } from 'vitest';
import { TABLES } from './arena-sim';
import { atTable, fillLine, fillRun } from './fillin-sim';
import type { FillRow, Who } from './fillin-sim';

const GAME = 'elf_tower_wars';
type Row = FillRow;
const run = (full: number, who: Who) => fillRun(GAME, full, who);
const table_ = atTable;
const ROWS: [string, number, Who][] = [
  ['1 and the bot v 2, steady', 2, atTable('steady')], ['3 and the bot v 4, steady', 4, atTable('steady')],
  ...(Object.keys(TABLES) as (keyof typeof TABLES)[]).map((t): [string, number, Who] => [`2 and the bot v 3, ${String(t)}`, 3, table_(t)]),
];
const cache = new Map<string, Row>();
const of = (label: string, full: number, who: Who) => {
  if (!cache.has(label)) { const r = run(full, who); console.log(fillLine(label, r)); cache.set(label, r); }
  return cache.get(label)!;
};



describe('a short team with its bot against a full team of people', () => {
  it.each(ROWS)('%s: it is level: the short team wins between 35 and 65 games in 100', (label, full, who) => {
    const r = of(label, full, who);
    expect(r.short).toBeGreaterThanOrEqual(0.35); expect(r.short).toBeLessThanOrEqual(0.65);
  });
  it.each(ROWS)('%s: every game has a winner, and the short team is never shut out or unbeatable (20 to 85 in 100)', (label, full, who) => {
    const r = of(label, full, who);
    expect(r.none).toBeLessThanOrEqual(0.01);
    expect(r.short).toBeGreaterThanOrEqual(0.2); expect(r.short).toBeLessThanOrEqual(0.85);
  });
  // Throwing is automatic here, so a press count says little about how much a bot does: who wins is the measure (above).
  // A bot that presses as often as a person makes the short team the favourite (up to 68 in 100), so this only catches
  // one that stands idle or never stops.
  it.each(ROWS)('%s: the bot takes part: it presses between 0.6 and 1.3 of what a person does', (label, full, who) => {
    const r = of(label, full, who);
    expect(r.botShare).toBeGreaterThanOrEqual(0.6); expect(r.botShare).toBeLessThanOrEqual(1.3);
  });

});
