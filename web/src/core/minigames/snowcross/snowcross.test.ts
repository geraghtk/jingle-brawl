// North Pole Snowboard Cross as a duel on the runtime: the gate, steering and Jump from the two duelists only, the
// first over the line, the wait for the second, the long stop, a pause, and the duel getting its winner. (The team
// knockout is event.test.ts.)
import { describe, expect, it } from 'vitest';
import { projectGame } from '../../projection';
import { rng } from '../../rng';
import { apply, NOW, table } from '../../testkit';
import { Tx } from '../../tx';
import type { Game } from '../../types';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, arenaPause, arenaResume, handoff, startArena } from '../runtime';
import { courseOf } from './course';
import { DEFAULTS, snowcross } from './snowcross';
import type { SnowcrossState } from './snowcross';
import { snowcrossView } from './view';

const st = (g: Game) => arenaOf(g)!.state as SnowcrossState;
const ctx = (now: number, seed = 3) => ({ now, rng: rng(seed) });
function race(config: Record<string, unknown> = {}): Game {
  const g = table(3);
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const tx = new Tx(g);
  const out = startArena(tx, 'north_pole_snowboard_cross', { mode: 'direct_duel', participants: ['p1', 'p2'], duelists: ['p1', 'p2'], config: { course: 2, ...config } }, ctx(NOW));
  expect(out.error).toBeUndefined();
  return apply(g, tx.plan());
}
const act = (g: Game, who: string, action: unknown, now: number) => arenaAct(g, who, { action }, ctx(now));
const did = (g: Game, who: string, action: unknown, now: number): Game => { const plan = act(g, who, action, now); expect(plan.error, `${who} ${JSON.stringify(action)}`).toBeUndefined(); return apply(g, plan); };
const due = (g: Game, now?: number): Game => { const d = arenaOf(g)!.deadlines[0]; return apply(g, arenaDeadline(g, d.id, ctx(now ?? d.at))); };
const view = (g: Game, now: number, who?: string) => snowcrossView((projectGame(g, who ? { kind: 'phone', pid: who } : { kind: 'tv' }, now).arenaView as { view: unknown }).view);
/** Let the room's own ticks run the race until it is over or `until`. */
function ride(g: Game, until: number): Game {
  for (let n = 0; n < 2000 && arenaOf(g)!.lifecycle === 'active' && arenaOf(g)!.deadlines[0] && arenaOf(g)!.deadlines[0].at <= until; n++) g = due(g);
  return g;
}
const GO = NOW + DEFAULTS.gateMs;

describe('North Pole Snowboard Cross', () => {
  it('is a duel for two or a knockout for two teams; the duel is on a course from its seed and starts in the gate', () => {
    expect(snowcross.supportedModes).toEqual(['captain_teams', 'direct_duel']);
    expect(snowcross.maxPlayers).toBe(16);
    expect(snowcross.bestOf).toBeUndefined();
    expect(snowcross.compatibility.players).toEqual({ min: 2, max: 16 });
    expect(snowcross.compatibility.modes).toEqual(['captain_teams', 'direct_duel']);
    expect(snowcross.canAlwaysResolve('direct_duel', DEFAULTS, 2).ok).toBe(true);
    for (const n of [2, 6, 16]) expect(snowcross.canAlwaysResolve('captain_teams', DEFAULTS, n).ok, `${n}`).toBe(true);
    for (const n of [1, 17]) expect(snowcross.canAlwaysResolve('captain_teams', DEFAULTS, n).ok, `${n}`).toBe(false);
    expect(snowcross.canAlwaysResolve('party_with_duelists', DEFAULTS, 6).ok).toBe(false);
    expect(snowcross.rules).not.toMatch(/—|TV/);
    expect(() => snowcross.validateConfig({ tickMs: 1 })).toThrow();
    for (const bad of [{ callMs: -1 }, { medalRewards: [3, 2] }, { medalRewards: [3, 2, 'one'] }, { rewardBase: -1 }]) expect(() => snowcross.validateConfig(bad), JSON.stringify(bad)).toThrow();
    expect(snowcross.validateConfig({})).toMatchObject({ firstCallMs: 9000, callMs: 7000, resultMs: 5000, walkoverMs: 2500, rewardBase: 1, medalRewards: [3, 2, 1] });
    const g = race();
    expect(st(g)).toMatchObject({ stage: 'gate', seed: 2, order: ['p1', 'p2'], stageEndsAt: GO });
    expect(view(g, NOW).length).toBe(courseOf(2).length);
    // without a course named, the game's dice choose one
    const tx = new Tx(table(2));
    startArena(tx, 'north_pole_snowboard_cross', { mode: 'direct_duel', participants: ['p1', 'p2'], duelists: ['p1', 'p2'] }, ctx(NOW, 9));
    expect((arenaOf(apply(table(2), tx.plan()))!.state as SnowcrossState).seed).toBeGreaterThan(0);
  });

  it('in the gate: a rider chooses who they are and what they wear, a lean is kept for the drop, Jump waits', () => {
    let g = race();
    g = did(g, 'p1', { kind: 'look', look: { kind: 'polar_bear', jacket: 'gold', board: 'flame' } }, NOW + 100);
    g = did(g, 'p2', { kind: 'look', look: { kind: 'dragon', jacket: 'gold' } }, NOW + 200);          // (a kind there is not: the elf)
    const worn = { hat: 'auto', scarf: 'auto', goggles: 'auto' };
    expect(view(g, NOW + 300).looks).toEqual([{ kind: 'polar_bear', jacket: 'gold', board: 'flame', ...worn }, { kind: 'elf', jacket: 'gold', board: 'stripe', ...worn }]);
    // a hat, a scarf and goggles from the shared wardrobe; a piece there is not is the kind's own
    const dressed = did(g, 'p1', { kind: 'look', look: { kind: 'snowman', hat: 'helmet', scarf: 'none', goggles: 'cape' } }, NOW + 350);
    expect(view(dressed, NOW + 360).looks[0]).toEqual({ kind: 'snowman', jacket: 'team', board: 'stripe', hat: 'helmet', scarf: 'none', goggles: 'auto' });
    g = did(g, 'p1', { kind: 'steer', level: -2 }, NOW + 400);
    expect(act(g, 'p1', { kind: 'jump' }, NOW + 500).error).toBe('Wait for the gate');
    expect(act(g, 'p3', { kind: 'steer', level: 1 }, NOW + 500).error).toBeTruthy();                       // (only the two duellists race)
    expect(act(g, 'p1', { kind: 'steer' }, NOW + 500).error).toBeTruthy();
    expect(act(g, 'p1', { kind: 'wave' }, NOW + 500).error).toBe('Steer or jump');
    g = due(g);
    expect(st(g)).toMatchObject({ stage: 'racing', stageEndsAt: GO + DEFAULTS.longStopMs });
    expect(st(g).race.r[0].steer).toBe(-2);
    expect(act(g, 'p1', { kind: 'look', look: {} }, GO + 100).error).toBe('The race has started');
    const after = ride(g, GO + 3000);
    expect(st(after).race.r[0].x).toBeLessThan(st(after).race.r[1].x - 5);
  });

  it('while the instructions are up a rider can already choose their look (the shared screen shows it); nothing else is taken', () => {
    const g0 = table(3);
    g0.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
    const tx = new Tx(g0);
    startArena(tx, 'north_pole_snowboard_cross', { mode: 'direct_duel', participants: ['p1', 'p2'], duelists: ['p1', 'p2'], config: { course: 2 }, briefing: true }, ctx(NOW));
    let g = apply(g0, tx.plan());
    expect(arenaOf(g)!.lifecycle).toBe('briefing');
    g = did(g, 'p1', { kind: 'look', look: { kind: 'reindeer', jacket: 'sky', board: 'star' } }, NOW + 500);
    expect(view(g, NOW + 600).looks[0]).toEqual({ kind: 'reindeer', jacket: 'sky', board: 'star', hat: 'auto', scarf: 'auto', goggles: 'auto' });
    expect(arenaOf(g)!.lifecycle).toBe('briefing');
    expect(arenaOf(g)!.pressed?.p1).toBeUndefined();                      // (dressing is not playing: it is not counted as a press)
    expect(act(g, 'p1', { kind: 'steer', level: 2 }, NOW + 700).error).toBe('The game has not started');
    expect(act(g, 'p1', { kind: 'jump' }, NOW + 700).error).toBe('The game has not started');
    expect(act(g, 'p3', { kind: 'look', look: {} }, NOW + 700).error).toBeTruthy();
  });

  it('the screens are shown the race as it stands now, and the room keeps looking with nobody pressing', () => {
    let g = due(race());
    expect(view(g, GO + 4000).race.r[0].s).toBeGreaterThan(20);
    expect(view(g, GO + 4000, 'p2').mySeat).toBe(1);
    expect(view(g, GO + 4000, 'p3').mySeat).toBeNull();
    expect(arenaOf(g)!.deadlines).toEqual([{ id: 'tick', at: GO + DEFAULTS.tickMs }]);
    g = ride(g, GO + 2000);
    expect(st(g).race.asOf).toBe(GO + 2000);
  });

  it('a press of Jump is graded and told to the phone; nowhere near a jump it is a miss, then "Not yet"', () => {
    let g = due(race());
    g = did(g, 'p1', { kind: 'jump' }, GO + 1000);
    expect(view(g, GO + 1000, 'p1').pops[0]).toMatchObject({ grade: 'miss' });
    expect(view(g, GO + 1000, 'p1').pops[1]).toBeNull();
    expect(act(g, 'p1', { kind: 'jump' }, GO + 1200).error).toBe('Not yet');
    expect(act(g, 'p2', { kind: 'jump' }, GO + 1200).error).toBeUndefined();
  });

  it('simulated hands race it to the line: a winner, the reason, and the duel gets them', () => {
    let g = due(race());
    const dice = rng(11);
    for (let now = GO + 100; arenaOf(g)!.lifecycle === 'active' && now < GO + 140_000; now += 100) {
      g = ride(g, now);
      if (arenaOf(g)!.lifecycle !== 'active') break;
      for (const who of ['p1', 'p2']) {
        const offer = arenaOffers(g, who, now, dice, who === 'p1' ? 1 : 0.2)[0];
        if (offer && dice() < 0.5) g = did(g, who, offer, now);
      }
    }
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('completed');
    expect(a.result!.status).toBe('resolved');
    expect(a.result!.reason).toMatch(/^won by /);
    // (the ending card says the reason once: the game adds no line of its own that would say it again)
    expect(a.result!.metrics?.line).toBeUndefined();
    expect(st(g).winner).toBe(a.result!.winners[0]);
    expect(st(g).race.r.every((r) => r.s > 100)).toBe(true);
    const out = handoff(g, a.endedAt! + 100);
    expect(out.error).toBeUndefined();
  });

  it('once the first is home the other has a few seconds, then it is called on the metres between them', () => {
    let g = due(race({ graceMs: 3000 }));
    // p2 is held in the soft snow by a full lean; p1 is left to the hill
    g = did(g, 'p2', { kind: 'steer', level: 3 }, GO + 50);
    g = ride(g, GO + 140_000);
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('completed');
    expect(a.result!.winners).toEqual(['p1']);
    expect(a.result!.reason).toMatch(/^won by \d+ m$/);
    expect(st(g).graceEndsAt).toBe(st(g).race.r[0].done! + 3000);
    expect(a.endedAt!).toBeGreaterThanOrEqual(st(g).graceEndsAt!);
    expect(a.endedAt!).toBeLessThan(st(g).graceEndsAt! + DEFAULTS.tickMs + 1);
  });

  it('a race nobody finishes is called at the long stop for whoever is further down the hill', () => {
    let g = due(race({ longStopMs: 6000 }));
    g = did(g, 'p1', { kind: 'steer', level: 3 }, GO + 50);
    g = ride(g, GO + 7000);
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('completed');
    expect(a.result!.winners).toEqual(['p2']);
    expect(a.result!.reason).toMatch(/^time was called: \d+ m ahead$/);
  });

  it('a pause holds the race still: the riders are where they were when it comes back', () => {
    let g = ride(due(race()), GO + 3000);
    const before = view(g, GO + 3000).race.r[0].s;
    g = apply(g, arenaPause(g, GO + 3000));
    g = apply(g, arenaResume(g, GO + 63_000));
    expect(view(g, GO + 63_000).race.r[0].s).toBeCloseTo(before, 6);
    expect(st(g).stageEndsAt).toBe(GO + DEFAULTS.longStopMs + 60_000);
  });
});
