// A team one short always plays Elf Tower Wars with its bot (`alwaysFill`). Is that level? (`fillin-sim.ts`: simulated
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

const ORDINARY = ROWS.filter(([label]) => !label.endsWith('gamers'));

describe('a short team with its bot against a full team of people', () => {
  it.each(ORDINARY)('%s: it is level: the short team wins between 35 and 65 games in 100', (label, full, who) => {
    const r = of(label, full, who);
    expect(r.short).toBeGreaterThanOrEqual(0.35); expect(r.short).toBeLessThanOrEqual(0.65);
  });
  it.each(ROWS)('%s: every game has a winner, and the short team is never shut out or unbeatable (20 to 85 in 100)', (label, full, who) => {
    const r = of(label, full, who);
    expect(r.none).toBeLessThanOrEqual(0.01);
    expect(r.short).toBeGreaterThanOrEqual(0.2); expect(r.short).toBeLessThanOrEqual(0.85);
  });
  it.each(ROWS)('%s: the bot keeps the people\'s pace: it presses between 0.8 and 1.3 of what a person does', (label, full, who) => {
    const r = of(label, full, who);
    expect(r.botShare).toBeGreaterThanOrEqual(0.8); expect(r.botShare).toBeLessThanOrEqual(1.3);
  });
  // Wanted, not so yet: against a team of experts the short team wins about three games in four. The simulated
  // expert presses so much that its elf is forever hopping and changing launcher (the same finding as "the quicker
  // team loses" in towerproto-balance), and the bot, which chooses as a middling adult, does not. When this starts to
  // pass (vitest then fails it), make it a plain test.
  it.fails('WANTED: against a team of experts too, the short team wins 65 games in 100 or fewer', () => {
    for (const [label, full, who] of ROWS.filter((r) => !ORDINARY.includes(r))) expect(of(label, full, who).short).toBeLessThanOrEqual(0.65);
  });
});
