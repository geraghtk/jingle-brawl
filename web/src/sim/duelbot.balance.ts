// One person against the room's bot in Nutcracker Knockout (the Game Lab, and Try a Duel, where it is the first game
// a newcomer meets). `duelbot-sim.ts` plays it: a simulated person, and the room's own bot (core/bots.ts). The bot
// keeps the fight close and gives the person a little (`BOT_MATCH.close`, `give`): a practice fight should be one a
// person can win. 150 fights a row.
import { describe, expect, it } from 'vitest';
import { PEOPLE } from './arena-sim';
import type { PersonName } from './arena-sim';
import { duelBotLine, duelBotRun } from './duelbot-sim';
import type { DuelBotRow } from './duelbot-sim';

const GAME = 'nutcracker_knockout';
const ROWS: PersonName[] = ['steady', 'adult', 'gamer', 'child', 'grandparent', 'distracted'];
const cache = new Map<string, DuelBotRow>();
const of = (k: PersonName) => { if (!cache.has(k)) { const r = duelBotRun(GAME, PEOPLE[k]); console.log(duelBotLine(`Nutcracker Knockout, ${k} v the bot`, r)); cache.set(k, r); } return cache.get(k)!; };

describe('a person against the bot in Nutcracker Knockout', () => {
  it.each(ROWS)('%s: every fight has a winner', (k) => { expect(of(k).none).toBeLessThanOrEqual(0.01); });
  it.each(['steady', 'adult'] as PersonName[])('%s: a grown-up wins more often than not, and not every time: 50 to 95 fights in 100', (k) => {
    expect(of(k).person).toBeGreaterThanOrEqual(0.5); expect(of(k).person).toBeLessThanOrEqual(0.95);
  });
  it.each(['child', 'grandparent', 'distracted'] as PersonName[])('%s: a slower hand still wins its share: 15 fights in 100 or more', (k) => {
    expect(of(k).person).toBeGreaterThanOrEqual(0.15);
  });
  it.each(ROWS)('%s: the bot keeps the person\'s pace: it presses between 0.8 and 1.3 of what they do', (k) => {
    expect(of(k).botPresses).toBeGreaterThanOrEqual(0.8); expect(of(k).botPresses).toBeLessThanOrEqual(1.3);
  });
  // Wanted, not so yet: the game is won by whoever answers a punch in time, so a little quicker is a lot better: a child
  // or a grandparent wins about a fight in three, a hand that never fumbles nine in ten, and an expert every one. When this starts to pass (vitest then
  // fails it), make it a plain test.
  it.fails('WANTED: everyone, slow or quick, wins between 35 and 80 fights in 100', () => {
    for (const k of ROWS) { expect(of(k).person, k).toBeGreaterThanOrEqual(0.35); expect(of(k).person, k).toBeLessThanOrEqual(0.8); }
  });
});
