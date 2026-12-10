// The two-duelist race, pinned: simulated hands on twenty courses must reach the same winner, for the same
// reason, at the same moment, whatever the event built beside it does.
import { describe, expect, it } from 'vitest';
import { rng } from '../../rng';
import { apply, NOW, table } from '../../testkit';
import { Tx } from '../../tx';
import type { Game } from '../../types';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, startArena } from '../runtime';

const ctx = (now: number, seed = 3) => ({ now, rng: rng(seed) });
function duel(course: number): string {
  const g0 = table(3);
  g0.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const tx = new Tx(g0);
  startArena(tx, 'north_pole_snowboard_cross', { mode: 'direct_duel', participants: ['p1', 'p2'], duelists: ['p1', 'p2'], config: { course } }, ctx(NOW));
  let g: Game = apply(g0, tx.plan());
  const dice = rng(course * 31 + 5);
  const live = () => arenaOf(g)!.lifecycle === 'active';
  let presses = 0;
  for (let now = NOW + 100; live() && now < NOW + 200_000; now += 100) {
    for (let n = 0; n < 50 && live() && arenaOf(g)!.deadlines[0] && arenaOf(g)!.deadlines[0].at <= now; n++) {
      const d = arenaOf(g)!.deadlines[0];
      g = apply(g, arenaDeadline(g, d.id, ctx(d.at)));
    }
    if (!live()) break;
    for (const who of ['p1', 'p2']) {
      const offer = arenaOffers(g, who, now, dice, who === 'p1' ? 0.7 : 0.4)[0];
      if (offer && dice() < 0.5) {
        const plan = arenaAct(g, who, { action: offer }, ctx(now));
        if (!plan.error) { g = apply(g, plan); presses += 1; }
      }
    }
  }
  const a = arenaOf(g)!;
  return `${a.result?.status} ${a.result?.winners.join(',')} | ${a.result?.reason} | ${(a.endedAt ?? 0) - NOW} | ${presses}`;
}

const GOLD: string[] = [
  'resolved p2 | won by a nose | 57200 | 172',
  'resolved p2 | won by a nose | 58600 | 180',
  'resolved p2 | won by 0.2 seconds | 61500 | 179',
  'resolved p1 | won by 0.2 seconds | 55700 | 186',
  'resolved p1 | won by 0.4 seconds | 54600 | 155',
  'resolved p1 | won by a nose | 68400 | 217',
  'resolved p2 | won by 0.2 seconds | 64000 | 193',
  'resolved p1 | won by 0.1 seconds | 60100 | 182',
  'resolved p1 | won by a nose | 60100 | 169',
  'resolved p2 | won by a nose | 53700 | 163',
  'resolved p2 | won by 0.1 seconds | 64900 | 200',
  'resolved p2 | won by 0.5 seconds | 54000 | 185',
  'resolved p2 | won by 0.2 seconds | 63100 | 191',
  'resolved p2 | won by a nose | 53800 | 167',
  'resolved p2 | won by 0.2 seconds | 61900 | 191',
  'resolved p1 | won by 0.1 seconds | 57300 | 147',
  'resolved p1 | won by a nose | 55500 | 168',
  'resolved p1 | won by a nose | 58700 | 180',
  'resolved p2 | won by 0.2 seconds | 55100 | 161',
  'resolved p2 | won by 0.4 seconds | 60900 | 190',
];

describe('North Pole Snowboard Cross, the duel race, pinned', () => {
  it('twenty courses with simulated hands end as they always have', () => {
    const got: string[] = [];
    for (let course = 1; course <= 20; course++) got.push(duel(course));
    expect(got).toEqual(GOLD);
  });
});
