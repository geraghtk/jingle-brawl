// North Pole Snowboard Cross as a team knockout, on the runtime: the call, the gate, the race and the result of
// every heat in order, who goes through, riders who are not there, the final, the duel's winner, the podium and
// the Party points, and what the shared screen and every phone are told on the way.
import { describe, expect, it } from 'vitest';
import { botMove, standIns } from '../../bots';
import { perform, HOST } from '../../table';
import { projectGame } from '../../projection';
import { rng } from '../../rng';
import { apply, NOW, table } from '../../testkit';
import { Tx } from '../../tx';
import type { Game } from '../../types';
import { CEREMONY_DELAY_MS } from '../ceremony';
import { defaultLabMode } from '../lab';
import { arenaAct, arenaBegin, arenaCountdown, arenaDeadline, arenaOf, arenaOffers, arenaPause, arenaResume, handoff, startArena } from '../runtime';
import { planFor } from './bracket';
import { eventRewards } from './event';
import { DEFAULTS, snowcross } from './snowcross';
import type { SnowcrossState } from './snowcross';
import { snowcrossView } from './view';
import type { MyStatus } from './view';

const ID = 'north_pole_snowboard_cross';
const st = (g: Game) => arenaOf(g)!.state as SnowcrossState;
const ev = (g: Game) => st(g).event!;
const ctx = (now: number, seed = 3) => ({ now, rng: rng(seed) });
const ids = (n: number) => Array.from({ length: n }, (_, i) => `p${i + 1}`);
/** Team A is p1 and every odd player, team B p2 and every even one (`a` and `b`: their sizes). */
const teamsOf = (n: number, a = Math.ceil(n / 2)) => {
  const rest = ids(n).slice(2), A = ['p1', ...rest.slice(0, a - 1)], B = ['p2', ...rest.slice(a - 1)];
  return { teams: [{ teamId: 'A', captainId: 'p1', memberIds: A }, { teamId: 'B', captainId: 'p2', memberIds: B }], policy: 'balanced_random', version: '1' };
};
/** Short calls and results, and a long stop a few seconds in: untouched riders are ranked by how far they got
 *  (riders in the same lane of the same course get exactly as far, and the two lanes of a pair too until the first
 *  turn: the lots drawn at the start then say who is ahead, unless a rider is made to skid). */
const QUICK = { course: 2, firstCallMs: 1000, callMs: 1000, resultMs: 600, walkoverMs: 300, gateMs: 500, longStopMs: 3000 };
function start(n: number, config: Record<string, unknown> = {}, o: { seed?: number; a?: number; fill?: string; briefing?: boolean } = {}): Game {
  const g = table(n);
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const tx = new Tx(g);
  const out = startArena(tx, ID, { mode: 'captain_teams', participants: ids(n), duelists: ['p1', 'p2'], config: { teams: teamsOf(n, o.a), ...config }, ...(o.fill ? { fill: o.fill } : {}), ...(o.briefing ? { briefing: true } : {}) }, ctx(NOW, o.seed));
  expect(out.error).toBeUndefined();
  return apply(g, tx.plan());
}
const act = (g: Game, who: string, action: unknown, now: number) => arenaAct(g, who, { action }, ctx(now));
const did = (g: Game, who: string, action: unknown, now: number): Game => { const plan = act(g, who, action, now); expect(plan.error, `${who} ${JSON.stringify(action)}`).toBeUndefined(); return apply(g, plan); };
const view = (g: Game, now: number, who?: string) => snowcrossView((projectGame(g, who ? { kind: 'phone', pid: who } : { kind: 'tv' }, now).arenaView as { view: unknown }).view);
const away = (g: Game, ...who: string[]): Game => ({ ...g, players: { ...g.players, ...Object.fromEntries(who.map((id) => [id, { ...g.players![id], connected: false }])) } });
const live = (g: Game) => arenaOf(g)!.lifecycle === 'active';
const nextAt = (g: Game) => Math.min(...arenaOf(g)!.deadlines.map((d) => d.at));

interface Ran { g: Game; now: number; log: string[]; presses: Record<string, Set<string>> }
/** Let the room's deadlines run from `from`, in steps of 100 ms, until the game ends or `until` says so (asked after
 *  every change). `hands`: riders on the hill press what a simulated hand would. `log`: every change of stage, as
 *  "stage heat +ms to its deadline". */
function run(g: Game, o: { from?: number; until?: (g: Game, now: number) => boolean; hands?: boolean; skid?: boolean; maxMs?: number; seen?: (g: Game, now: number) => void } = {}): Ran {
  const log: string[] = [], presses: Record<string, Set<string>> = {};
  const dice = rng(11);
  let was = `${st(g).stage} ${ev(g).at}`, now = o.from ?? NOW, stop = false;
  const changed = (at: number) => {
    const s = st(g), key = `${s.stage} ${s.event!.at}`;
    if (key !== was) { was = key; log.push(`${key} +${s.stage === 'done' ? 0 : s.stageEndsAt - at}`); o.seen?.(g, at); }
    if (o.until?.(g, at)) stop = true;
  };
  const end = now + (o.maxMs ?? 1_200_000);
  const going = () => live(g) && !stop;
  for (;;) {
    for (let n = 0; n < 50 && going() && arenaOf(g)!.deadlines.length && nextAt(g) <= now; n++) {
      const d = [...arenaOf(g)!.deadlines].sort((x, y) => x.at - y.at)[0];
      g = apply(g, arenaDeadline(g, d.id, ctx(d.at)));
      changed(d.at);
    }
    // (`skid`: the rider in the first lane leans all the way from the gate on, so every heat has a clear order)
    if (o.skid && going() && st(g).stage === 'gate' && st(g).race.r[0].steer !== 3) g = did(g, st(g).order[0], { kind: 'steer', level: 3 }, now);
    if (o.hands && going() && st(g).stage === 'racing') {
      for (const who of st(g).order) {
        const offer = arenaOffers(g, who, now, dice, 0.6)[0] as { kind: string } | undefined;
        if (!offer || dice() >= 0.5) continue;
        const plan = act(g, who, offer, now);
        if (plan.error) continue;
        g = apply(g, plan);
        (presses[who] ||= new Set()).add(offer.kind);
        changed(now);
        if (!going()) break;
      }
    }
    if (!going() || now + 100 >= end) break;
    now += 100;
  }
  return { g, now, log, presses };
}
const toStage = (g: Game, stage: string, from?: number) => run(g, { from, until: (x) => st(x).stage === stage });

describe('the knockout: eight riders, start to podium', () => {
  const g0 = start(8, { course: 2, medalRewards: [7, 5, 2] });
  const done = run(g0, { hands: true });
  const a = arenaOf(done.g)!, r = a.result!;

  it('begins on the board with round one seeded: two heats of four, two of either team in each, the captains apart', () => {
    expect(st(g0)).toMatchObject({ stage: 'board', stageEndsAt: NOW + DEFAULTS.firstCallMs, seed: 2 });
    expect(arenaOf(g0)!.deadlines).toEqual([{ id: 'stage', at: NOW + DEFAULTS.firstCallMs }]);
    const e = ev(g0);
    expect(e.plan).toEqual(planFor(8));
    expect(e.seeds).toEqual([2, 3, 4]);
    expect(e.plan.rounds.map((r) => [r.name, r.heats, r.through, r.fastestLosers])).toEqual([['round1', [4, 4], 2, 0], ['semi', [2, 2], 1, 0], ['final', [2], 1, 0]]);
    expect(e.heats.map((h) => h.riders.length)).toEqual([4, 4]);
    const team = (id: string) => (e.teams[0].memberIds.includes(id) ? 'A' : 'B');
    for (const h of e.heats) expect(h.riders.filter((id) => team(id) === 'A')).toHaveLength(2);
    expect(e.heats.some((h) => h.riders.includes('p1') && h.riders.includes('p2'))).toBe(false);
    expect(Object.keys(e.lots).sort()).toEqual(ids(8).sort());
    expect(st(g0).order).toEqual(e.heats[0].riders);
    expect(st(g0).race.r).toHaveLength(4);
  });

  it('every heat is called, gated, raced and shown in turn, each stage for its own time; five races', () => {
    const t = { call: DEFAULTS.callMs, gate: DEFAULTS.gateMs, stop: DEFAULTS.longStopMs, res: DEFAULTS.resultMs };
    const want: string[] = [];
    for (let h = 0; h < 5; h++) {
      if (h > 0) want.push(`board ${h} +${t.call}`);
      want.push(`gate ${h} +${t.gate}`, `racing ${h} +${t.stop}`, h < 4 ? `result ${h} +${t.res}` : 'done 4 +0');
    }
    expect(done.log).toEqual(want);
    expect(a.lifecycle).toBe('completed');
    expect(r.metrics).toMatchObject({ races: 5, heats: [4, 4, 2, 2, 2], courses: [2, 3, 4], lucky: [] });
    const m = r.metrics as { raceMs: number[]; eventMs: number };
    expect(m.raceMs).toHaveLength(5);
    for (const ms of m.raceMs) { expect(ms).toBeGreaterThan(30_000); expect(ms).toBeLessThan(DEFAULTS.longStopMs); }
    expect(m.eventMs).toBe(a.endedAt! - NOW);
    // the rounds ride different courses, and a round's heats the same one
    expect(ev(done.g).heats.map((h) => ev(done.g).seeds[h.round])).toEqual([2, 2, 3, 3, 4]);
  });

  it('the semi-finals are the top two of each heat, drawn across the heats, and the final the two semi winners', () => {
    const e = ev(done.g);
    const top = (round: number, k: number) => e.heats.filter((h) => h.round === round).flatMap((h) => h.lines!.slice(0, k).map((l) => l.id));
    const semis = e.heats.filter((h) => h.round === 1);
    expect(semis.flatMap((h) => h.riders).sort()).toEqual(top(0, 2).sort());
    // each heat's winner against the other heat's runner-up, whatever the teams
    const [x, y] = e.heats.slice(0, 2).map((h) => h.lines!.map((l) => l.id));
    expect(semis.map((h) => h.riders.slice().sort().join())).toEqual([[x[0], y[1]].sort().join(), [y[0], x[1]].sort().join()]);
    // nobody meets in a semi-final the rider they have just ridden against
    for (const s of semis) expect(e.heats.slice(0, 2).some((h) => s.riders.every((id) => h.riders.includes(id)))).toBe(false);
    expect(e.heats[4].riders.slice().sort()).toEqual(top(1, 1).sort());
    expect(e.lucky).toEqual([]);
    for (const h of e.heats) { expect(h.lines!.map((l) => l.place)).toEqual(h.riders.map((_, i) => i + 1)); expect(h.lines![0].ms).toBeGreaterThan(0); expect(h.ms).toBeGreaterThan(0); }
  });

  it('the team of the final\'s winner wins: its captain takes the duel, everyone is placed, three stand on the podium', () => {
    const e = ev(done.g), gold = e.heats[4].lines![0].id, silver = e.heats[4].lines![1].id;
    const win = e.teams.find((t) => t.memberIds.includes(gold))!, lose = e.teams.find((t) => t !== win)!;
    expect(r).toMatchObject({ status: 'resolved', mode: 'captain_teams', duel: { duelists: ['p1', 'p2'], winningDuelistId: win.captainId, losingDuelistId: lose.captainId } });
    expect(r.winners).toEqual(win.memberIds);
    expect(r.losers).toEqual(lose.memberIds);
    expect(r.reason).toMatch(/^won by .* in the final$/);
    expect(st(done.g)).toMatchObject({ stage: 'done', winner: gold });
    expect(r.placements!.map((p) => p.rank)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(r.placements!.map((p) => p.playerId).sort()).toEqual(ids(8).sort());
    expect(r.podium).toHaveLength(3);
    expect(r.podium!.slice(0, 2)).toEqual([gold, silver]);
    // bronze: the faster of the two who lost a semi-final
    const lostSemi = e.heats.filter((h) => h.round === 1).map((h) => h.lines![1]).sort((x, y) => x.ms! - y.ms!);
    expect(r.podium![2]).toBe(lostSemi[0].id);
    expect(r.placements!.slice(0, 3).map((p) => p.playerId)).toEqual(r.podium);
    const tags = (r.metrics as { podiumTags: Record<string, string> }).podiumTags;
    expect(Object.keys(tags).sort()).toEqual([...r.podium!].sort());
    expect(tags[gold]).toBe(`${(e.heats[4].lines![0].ms! / 1000).toFixed(1)} s`);
  });

  it('Party points: one for each member of the winning team, and the medals at the values the settings give', () => {
    const team = r.winners.map((playerId) => ({ playerId, points: 1, reason: 'the winning team' }));
    const medals = [{ playerId: r.podium![0], points: 7, reason: 'gold' }, { playerId: r.podium![1], points: 5, reason: 'silver' }, { playerId: r.podium![2], points: 2, reason: 'bronze' }];
    expect(r.rewards).toEqual([...team, ...medals]);
    const out = apply(done.g, handoff(done.g, a.endedAt! + CEREMONY_DELAY_MS));
    expect(out.currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: r.duel!.winningDuelistId });
    for (const id of ids(8)) {
      expect(out.players![id].partyPoints || 0, id).toBe((r.winners.includes(id) ? 1 : 0) + ([7, 5, 2][r.podium!.indexOf(id)] ?? 0));
    }
  });
});

describe('eventRewards', () => {
  it('gold, silver and bronze from the one setting; no medallist, no points; a medal worth nothing is not listed', () => {
    expect(eventRewards(['x', 'y', 'z'], DEFAULTS)).toEqual([{ playerId: 'x', points: 3, reason: 'gold' }, { playerId: 'y', points: 2, reason: 'silver' }, { playerId: 'z', points: 1, reason: 'bronze' }]);
    expect(eventRewards(['x', 'y'], { medalRewards: [10, 0, 4] })).toEqual([{ playerId: 'x', points: 10, reason: 'gold' }]);
    expect(eventRewards(['a', 'b', 'c', 'd'], { medalRewards: [5, 4, 3] }).map((x) => x.playerId)).toEqual(['a', 'b', 'c']);
    expect(eventRewards([], DEFAULTS)).toEqual([]);
  });
});

describe('the knockout: other fields', () => {
  it('six riders: two heats of three and the top two of each go through; second is through at once and third is out at once', () => {
    let { g, now } = toStage(start(6, QUICK), 'result');
    // heat 1 is in: its first two are through and its third is out, with a heat of round one still to ride
    const first = ev(g).heats[0].lines!.map((l) => l.id);
    let v = view(g, now);
    expect(v.event!.plan.rounds[0]).toEqual({ name: 'round1', heats: [3, 3], through: 2, fastestLosers: 0 });
    expect(v.event!.plan.races).toBe(5);
    expect(v.event).toMatchObject({ bestOfRest: [], through: [first[0], first[1]], out: [first[2]], outIn: { [first[2]]: 'round1' }, lucky: [], at: { round: 0, heat: 0 }, roundName: 'round1', heatNo: 1, heatsInRound: 2 });
    expect(v.event!.next).toEqual(ev(g).heats[1].riders);
    const stand = (at: number) => first.map((id) => view(g, at, id).my);
    expect(stand(now)).toMatchObject([{ status: 'through', last: { round: 'round1', place: 1 } }, { status: 'through', last: { round: 'round1', place: 2 } }, { status: 'out', outIn: 'round1', last: { round: 'round1', place: 3 } }]);
    for (const id of ev(g).heats[1].riders) expect(view(g, now, id).my).toMatchObject({ status: 'next', racesAway: 1 });
    // and it stays so while the other heat is called and ridden
    for (const stage of ['board', 'gate', 'racing']) {
      ({ g, now } = toStage(g, stage, now));
      expect(stand(now).map((m) => m!.status), stage).toEqual(['through', 'through', 'out']);
      expect(view(g, now).event).toMatchObject({ bestOfRest: [], through: [first[0], first[1]], out: [first[2]] });
    }
    // round one over: the four who go on are the first two of each heat, and nobody as a fastest loser
    ({ g, now } = run(g, { from: now, until: (x) => ev(x).heats.length > 2 }));
    const e = ev(g), top = e.heats.slice(0, 2).flatMap((h) => h.lines!.slice(0, 2).map((l) => l.id)), thirds = e.heats.slice(0, 2).map((h) => h.lines![2].id);
    expect(e.lucky).toEqual([]);
    expect(e.heats.slice(2).map((h) => [h.round, h.riders.length])).toEqual([[1, 2], [1, 2]]);
    expect(e.heats.slice(2).flatMap((h) => h.riders).sort()).toEqual([...top].sort());
    for (const s of e.heats.slice(2)) expect(e.heats.slice(0, 2).some((h) => s.riders.every((id) => h.riders.includes(id)))).toBe(false);
    v = view(g, now);
    expect(v.stage).toBe('result');
    expect(v.event).toMatchObject({ lucky: [], bestOfRest: [] });
    expect([...v.event!.out].sort()).toEqual([...thirds].sort());
    expect([...v.event!.through].sort()).toEqual([...top].sort());
    expect(v.event!.rounds[1].heats.map((h) => h.state)).toEqual(['waiting', 'waiting']);
    expect(v.event!.rounds[2].heats).toEqual([{ riders: [], state: 'waiting' }]);
    // a runner-up of round one is called for a semi-final like anyone
    expect(['next', 'through']).toContain(view(g, now, e.heats[1].lines![1].id).my!.status);
    const end = run(g, { from: now, skid: true });
    expect(end.log.filter((l) => l.startsWith('racing'))).toHaveLength(3);         // (the two semi-finals and the final)
    expect(arenaOf(end.g)!.result).toMatchObject({ status: 'resolved', metrics: { races: 5, lucky: [], heats: [3, 3, 2, 2, 2] } });
    expect(arenaOf(end.g)!.result!.placements).toHaveLength(6);
    expect(arenaOf(end.g)!.result!.podium).toHaveLength(3);
  });

  it('seven riders: a heat of four and a heat of three, the top two of each, five races', () => {
    const g0 = start(7, QUICK);
    expect(ev(g0).plan.rounds[0]).toEqual({ name: 'round1', heats: [4, 3], through: 2, fastestLosers: 0 });
    const { g, now } = toStage(g0, 'result');
    const four = ev(g).heats[0].lines!.map((l) => l.id);
    expect(view(g, now).event).toMatchObject({ through: four.slice(0, 2), out: four.slice(2), bestOfRest: [] });
    expect(four.map((id) => view(g, now, id).my!.status)).toEqual(['through', 'through', 'out', 'out']);
    const end = run(g, { from: now, skid: true });
    expect(arenaOf(end.g)!.result).toMatchObject({ status: 'resolved', metrics: { races: 5, lucky: [], heats: [4, 3, 2, 2, 2] } });
    expect(arenaOf(end.g)!.result!.placements!.map((p) => p.rank)).toEqual([1, 2, 3, 4, 5, 6, 7]);
  });

  it('ten riders: round one is heats of four, three and three, and four riders steer and jump down one hill', () => {
    const g0 = start(10, { course: 2 });
    expect(ev(g0).heats.map((h) => h.riders.length)).toEqual([4, 3, 3]);
    expect(ev(g0).plan.rounds.map((r) => r.heats)).toEqual([[4, 3, 3], [2, 2], [2]]);
    const { g, presses, now } = run(g0, { hands: true, until: (x) => st(x).stage === 'result' });
    const four = ev(g).heats[0];
    expect(st(g).order).toEqual(four.riders);
    expect(st(g).race.r).toHaveLength(4);
    for (const id of four.riders) expect([...presses[id]].sort(), id).toEqual(['jump', 'steer']);
    expect(four.lines!.map((l) => l.place)).toEqual([1, 2, 3, 4]);
    expect(four.lines!.filter((l) => l.ms != null).length).toBeGreaterThanOrEqual(2);
    expect(four.lines![0].ms!).toBeLessThan(four.lines![1].ms!);
    const v = view(g, now, four.riders[3]);
    expect(v.mySeat).toBe(3);
    expect(v.order).toHaveLength(4); expect(v.looks).toHaveLength(4); expect(v.pops).toHaveLength(4); expect(v.race.r).toHaveLength(4);
    expect(v.pops[3]).toMatchObject({ grade: expect.any(String) });
    // the rest of it without hands: three winners and the best of the seven losers make the semi-finals
    const end = run(g, { from: now, hands: true });
    expect(arenaOf(end.g)!.result).toMatchObject({ status: 'resolved', metrics: { races: 6, heats: [4, 3, 3, 2, 2, 2] } });
    expect(arenaOf(end.g)!.result!.placements).toHaveLength(10);
    expect((arenaOf(end.g)!.result!.metrics as { lucky: string[] }).lucky).toHaveLength(1);
  });

  it('five riders: a heat of three and a pair, their winners ride the final, bronze is the fastest of the losers', () => {
    const end = run(start(5, QUICK));
    const e = ev(end.g), r = arenaOf(end.g)!.result!;
    expect(e.heats.map((h) => h.riders.length)).toEqual([3, 2, 2]);
    expect(e.heats[2].riders.slice().sort()).toEqual([e.heats[0].lines![0].id, e.heats[1].lines![0].id].sort());
    expect(end.log.filter((l) => l.startsWith('racing'))).toHaveLength(3);
    const losers = [...e.heats[0].lines!.slice(1), ...e.heats[1].lines!.slice(1)].sort((x, y) => y.m - x.m || e.lots[x.id] - e.lots[y.id]);
    expect(r.podium).toEqual([e.heats[2].lines![0].id, e.heats[2].lines![1].id, losers[0].id]);
    expect(r.placements!.map((p) => p.playerId).sort()).toEqual(ids(5).sort());
    expect(r.metrics).toMatchObject({ races: 3, lucky: [] });
  });

  it('four riders: two pairs and a final; two riders: the final is the whole event, with gold and silver only', () => {
    const four = run(start(4, QUICK), { skid: true });
    expect(ev(four.g).heats.map((h) => [h.round, h.riders.length])).toEqual([[0, 2], [0, 2], [1, 2]]);
    expect(arenaOf(four.g)!.result).toMatchObject({ status: 'resolved', metrics: { races: 3 } });
    expect(arenaOf(four.g)!.result!.podium).toHaveLength(3);
    const two = run(start(2, QUICK), { skid: true });
    expect(st(two.g).winner).toBe(ev(two.g).heats[0].riders[1]);
    expect(two.log).toEqual(['gate 0 +500', 'racing 0 +3000', 'done 0 +0']);
    const r = arenaOf(two.g)!.result!;
    expect(r).toMatchObject({ status: 'resolved', metrics: { races: 1, heats: [2] } });
    expect(r.podium).toEqual([r.duel!.winningDuelistId, r.duel!.losingDuelistId]);
    expect(r.rewards!.map((x) => x.reason)).toEqual(['the winning team', 'gold', 'silver']);
  });

  it('seventeen riders are refused at the start', () => {
    const g = table(17);
    const out = startArena(new Tx(g), ID, { mode: 'captain_teams', participants: ids(17), duelists: ['p1', 'p2'], config: { teams: teamsOf(17) } }, ctx(NOW));
    expect(out.error).toMatch(/2 to 16 riders/);
  });
});

describe('the knockout: riders who are not there', () => {
  it('a rider whose phone is out of the room when their heat is called does not start; the rest race without them', () => {
    const g0 = start(10, QUICK);
    const [a, gone, c, d] = ev(g0).heats[0].riders;
    let g = did(g0, c, { kind: 'steer', level: 2 }, NOW + 100);                    // (a lean made on deck is kept, in the lane they get)
    let now: number;
    ({ g, now } = toStage(away(g, gone), 'gate'));
    expect(st(g).order).toEqual([a, c, d]);
    expect(st(g).race.r.map((r) => r.steer)).toEqual([0, 2, 0]);
    const tv = view(g, now);
    expect(tv.event!.rounds[0].heats[0]).toEqual({ riders: [a, gone, c, d], state: 'riding', dns: [gone] });
    expect(view(g, now, gone)).toMatchObject({ mySeat: null, my: { status: 'waiting' } });
    expect(view(g, now, c)).toMatchObject({ mySeat: 1, my: { status: 'riding', racesAway: 0 } });
    expect(act(g, gone, { kind: 'steer', level: 1 }, now).error).toBe('You are not in this race');
    ({ g, now } = toStage(g, 'result', now));
    const lines = ev(g).heats[0].lines!;
    expect(lines[3]).toEqual({ id: gone, place: 4, m: 0, dns: true });
    expect(lines.slice(0, 3).every((l) => !l.dns && l.m > 0)).toBe(true);
    expect(view(g, now, gone).my).toMatchObject({ status: 'out', outIn: 'round1', last: { round: 'round1', place: 4, dns: true } });
  });

  it('a heat with one rider there is a walkover: no gate, no race, a short result, and they are through; the place nobody took goes to the fastest of the rest', () => {
    const g0 = start(8, QUICK);
    const [here, ...gone] = ev(g0).heats[0].riders;
    let { g, log, now } = run(away(g0, ...gone), { until: (x) => ev(x).at === 1 });
    expect(log).toEqual(['result 0 +300', 'board 1 +1000']);
    const byLot = [...gone].sort((x, y) => ev(g).lots[x] - ev(g).lots[y]);
    expect(ev(g).heats[0]).toEqual({ round: 0, heat: 0, riders: [here, ...gone], walkover: true, lines: [{ id: here, place: 1, m: 0 }, ...byLot.map((id, i) => ({ id, place: i + 2, m: 0, dns: true }))] });
    const v = view(g, now, here);
    expect(v.event!.rounds[0].heats[0]).toMatchObject({ state: 'done', walkover: true });
    expect(v.my!.status).toBe('through');
    // a rider who did not start holds no place: all three are out, second in the heat or not
    expect(v.event).toMatchObject({ through: [here], bestOfRest: [], lucky: [] });
    expect([...v.event!.out].sort()).toEqual([...gone].sort());
    expect(view(g, now, byLot[0]).my).toMatchObject({ status: 'out', last: { place: 2, dns: true } });
    // the other heat is in: its first two by place, its third in the place the walkover left over
    ({ g, now } = run(g, { from: now, until: (x) => ev(x).heats.length > 2 }));
    const other = ev(g).heats[1].lines!.map((l) => l.id);
    expect(ev(g).lucky).toEqual([other[2]]);
    expect(view(g, now).event).toMatchObject({ lucky: [other[2]], bestOfRest: [] });
    expect([...view(g, now).event!.out].sort()).toEqual([...gone, other[3]].sort());
    expect(ev(g).heats.slice(2).flatMap((h) => h.riders).sort()).toEqual([here, ...other.slice(0, 3)].sort());
    expect(['lucky', 'next']).toContain(view(g, now, other[2]).my!.status);
    const end = run(g, { from: now });
    expect(arenaOf(end.g)!.result!.metrics).toMatchObject({ races: 4, heats: [4, 4, 2, 2, 2], lucky: [other[2]] });
  });

  it('a heat nobody is there for is written off and the event moves straight on; its places go to the fastest of the rest', () => {
    const g0 = start(8, QUICK);
    const gone = ev(g0).heats[0].riders;
    let { g, log, now } = run(away(g0, ...gone), { until: (x) => ev(x).at === 1 });
    expect(log).toEqual(['board 1 +1000']);
    expect(now).toBe(NOW + QUICK.firstCallMs);
    expect(ev(g).heats[0].lines!.every((l) => l.dns)).toBe(true);
    expect(ev(g).heats[0].ms).toBeUndefined();
    expect(view(g, now).event).toMatchObject({ through: [], bestOfRest: [] });
    expect([...view(g, now).event!.out].sort()).toEqual([...gone].sort());
    ({ g, now } = run(g, { from: now, until: (x) => ev(x).heats.length > 2 }));
    const e = ev(g), other = e.heats[1].lines!.map((l) => l.id);
    expect(e.lucky).toEqual(other.slice(2));
    expect(e.heats.slice(2).flatMap((h) => h.riders).sort()).toEqual([...other].sort());
    expect([...view(g, now).event!.out].sort()).toEqual([...gone].sort());
  });

  it('a final nobody is there for goes to the host when the two ride for different teams', () => {
    const g0 = start(2, QUICK);
    const end = run(away(g0, 'p1', 'p2'));
    expect(arenaOf(end.g)!.result).toMatchObject({ status: 'requires_tiebreaker', reason: 'nobody started the final', winners: [], metrics: { races: 0 } });
  });

  it('a bot filling in on the short team rides like anyone, and is paid nothing', () => {
    let paid = 0;
    for (let seed = 1; seed <= 12 && !paid; seed++) {
      const g0 = start(5, QUICK, { seed, fill: 'p2' });
      const bot = arenaOf(g0)!.fill!.bot!.id;
      expect(bot).toMatch(/^fill_/);
      expect(ev(g0).teams.map((t) => t.memberIds.length)).toEqual([3, 3]);
      expect(ev(g0).teams[1].memberIds).toContain(bot);
      expect(ev(g0).heats.flatMap((h) => h.riders)).toContain(bot);             // (not in the room's list of players, but at the gate)
      const r = arenaOf(run(g0).g)!.result!;
      expect(r.placements!.map((p) => p.playerId)).toContain(bot);
      expect(r.rewards!.some((x) => x.playerId === bot), `seed ${seed}`).toBe(false);
      if (r.winners.includes(bot) || r.podium!.includes(bot)) paid += 1;      // (it had points coming: they were taken off)
    }
    expect(paid).toBe(1);
  });
});

describe('the knockout: a phone that drops during a race', () => {
  it('the room rides for them until they are back, as in any team game', () => {
    const g0 = start(8, { ...QUICK, longStopMs: 150_000 });
    const [a] = ev(g0).heats[0].riders;
    let { g, now } = toStage(g0, 'racing');
    g = away(g, a);
    expect(standIns(g)).toEqual([a]);
    let pressed = 0;
    const dice = rng(5);
    for (let t = now + 150; t < now + 20_000 && pressed < 3; t += 150) {
      const plan = botMove(g, a, { now: t, rng: dice });
      if (plan && !plan.error) { g = apply(g, plan); pressed += 1; }
    }
    expect(pressed).toBe(3);
    expect(st(g).stage).toBe('racing');
  });
});

describe('the knockout: state as the room stores it', () => {
  it('a state that lost its zeros and empty lists, with its lists keyed by index, plays on the same', () => {
    const g = start(8, QUICK);
    const s = st(g), e = s.event!;
    const { at: _at, lucky: _lucky, ...rest } = e;
    void _at; void _lucky;
    const stored = {
      ...s, order: { ...s.order }, pops: undefined, looks: undefined,
      event: { ...rest, heats: { ...e.heats.map((h) => { const { round: _r, ...x } = h; void _r; return h.heat ? x : { riders: { ...h.riders } }; }) }, plan: { ...e.plan, rounds: e.plan.rounds.map(({ fastestLosers: _f, ...r }) => { void _f; return r; }) } },
    } as unknown as SnowcrossState;
    const mctx = { instanceId: 'x', mode: 'captain_teams' as const, participants: ids(8), duelists: ['p1', 'p2'] as [string, string], connected: () => true, now: s.stageEndsAt, rng: rng(1) };
    const want = snowcross.onDeadline(mctx, s, 'stage'), got = snowcross.onDeadline(mctx, stored, 'stage');
    expect(got.state.stage).toBe('gate');
    expect(got).toEqual(want);
    expect(got.state.event!.plan.rounds.map((r) => [r.through, r.fastestLosers])).toEqual([[2, 0], [1, 0], [1, 0]]);
    // (a one is stored; were it lost with the zeros, a heat still sends its winner on)
    const bare = { ...stored, event: { ...stored.event!, plan: { ...e.plan, rounds: e.plan.rounds.map((r) => ({ name: r.name, heats: r.heats, ...(r.through > 1 ? { through: r.through } : {}) })) } } } as unknown as SnowcrossState;
    expect(snowcross.onDeadline(mctx, bare, 'stage')).toEqual(want);
    expect(snowcrossView(snowcross.projectForPlayer(stored, 'p1', NOW))).toEqual(snowcrossView(snowcross.projectForPlayer(s, 'p1', NOW)));
    expect(snowcross.shiftTime!(stored, 500).event).toMatchObject({ at: 0, t0: e.t0 + 500, lucky: [] });
  });
});

describe('the knockout: what a phone may send', () => {
  it('steer and Jump are for the riders of the heat on the hill; anyone else is told so, and is offered nothing', () => {
    const g0 = start(8, { ...QUICK, longStopMs: 150_000 });
    const [a, b] = ev(g0).heats[0].riders, other = ev(g0).heats[1].riders[0];
    expect(act(g0, other, { kind: 'steer', level: 1 }, NOW + 100).error).toBe('You are not in this race');
    expect(act(g0, a, { kind: 'jump' }, NOW + 100).error).toBe('Wait for the gate');
    expect(act(g0, a, { kind: 'steer' }, NOW + 100).error).toBe('Steer which way?');
    expect(arenaOffers(g0, a, NOW + 100, rng(1))).toEqual([]);                    // (on deck: nothing to press yet)
    let { g, now } = toStage(g0, 'racing');
    g = run(g, { from: now, until: (_x, at) => at >= now + 3000 }).g;
    now += 3000;
    expect(act(g, other, { kind: 'steer', level: 1 }, now).error).toBe('You are not in this race');
    expect(act(g, other, { kind: 'jump' }, now).error).toBe('You are not in this race');
    expect(act(g, a, { kind: 'wave' }, now).error).toBe('Steer or jump');
    expect(arenaOffers(g, other, now, rng(1))).toEqual([]);
    expect(arenaOffers(g, a, now, rng(1), 1).length + arenaOffers(g, b, now, rng(1), 1).length).toBeGreaterThan(0);
    g = did(g, b, { kind: 'steer', level: -2 }, now);
    expect(st(g).race.r[1].steer).toBe(-2);
    g = did(g, a, { kind: 'jump' }, now + 100);
    expect(view(g, now + 100, a).pops[0]).toMatchObject({ grade: 'miss' });
    // someone who is not in the event at all
    const lone = { ...g, players: { ...g.players, p9: { name: 'P9', chips: 10 } } };
    expect(act(lone, 'p9', { kind: 'look', look: {} }, now).error).toBeTruthy();
    // the result is up: the race is over for its riders too
    ({ g, now } = run(g, { from: now, hands: true, until: (x) => st(x).stage === 'result' }));
    expect(act(g, a, { kind: 'steer', level: 1 }, now).error).toBe('The race is over');
    expect(arenaOffers(g, a, now, rng(1))).toEqual([]);
  });

  it('a look: any entrant while the instructions are up and between rides, not a rider on the hill, nobody once it is over', () => {
    const g0 = start(6, QUICK, { briefing: true });
    expect(arenaOf(g0)!.lifecycle).toBe('briefing');
    const later = ev(g0).heats[1].riders[0], [a] = ev(g0).heats[0].riders;
    let g = did(g0, later, { kind: 'look', look: { kind: 'penguin', jacket: 'sky' } }, NOW + 500);
    g = did(g, a, { kind: 'look', look: { kind: 'reindeer' } }, NOW + 600);
    expect(act(g, a, { kind: 'steer', level: 1 }, NOW + 700).error).toBe('The game has not started');
    const v = view(g, NOW + 700);
    expect(v.event!.allLooks[later]).toMatchObject({ kind: 'penguin', jacket: 'sky' });
    expect(Object.keys(v.event!.allLooks).sort()).toEqual(ids(6).sort());
    expect(v.looks[0].kind).toBe('reindeer');                                    // (the lane of the heat on deck shows it too)
    // the instructions were up for a minute: the first call still gets its whole time
    g = apply(g, arenaCountdown(g, NOW + 57_000, true));
    g = apply(g, arenaBegin(g, NOW + 60_000));
    expect(st(g)).toMatchObject({ stage: 'board', stageEndsAt: NOW + 60_000 + QUICK.firstCallMs });
    expect(ev(g).t0).toBe(NOW + 60_000);
    let now: number;
    ({ g, now } = toStage(g, 'racing', NOW + 60_000));
    expect(act(g, a, { kind: 'look', look: {} }, now).error).toBe('The race has started');
    g = did(g, later, { kind: 'look', look: { kind: 'snowman' } }, now);          // (still to ride: they may change)
    expect(view(g, now).event!.allLooks[later].kind).toBe('snowman');
    ({ g, now } = toStage(g, 'result', now));
    g = did(g, a, { kind: 'look', look: { kind: 'elf', board: 'flame' } }, now);  // (their race is over)
    const end = run(g, { from: now });
    expect(act(end.g, a, { kind: 'look', look: {} }, end.now).error).toBeTruthy();
  });
});

describe('the knockout: a pause', () => {
  it('on the board the call waits; in a race the riders hold still and the heat\'s time does not count the pause', () => {
    let g = start(4, QUICK);
    g = apply(g, arenaPause(g, NOW + 400));
    g = apply(g, arenaResume(g, NOW + 60_400));
    expect(st(g)).toMatchObject({ stage: 'board', stageEndsAt: NOW + 61_000 });
    expect(arenaOf(g)!.deadlines).toEqual([{ id: 'stage', at: NOW + 61_000 }]);
    expect(ev(g).t0).toBe(NOW + 60_000);
    let now: number;
    ({ g, now } = toStage(g, 'racing', NOW + 60_400));
    const drop = now;
    expect(ev(g).startedAt).toBe(drop);
    g = run(g, { from: now, until: (_x, at) => at >= drop + 1200 }).g;
    const before = view(g, drop + 1200).race.r.map((r) => r.s);
    g = apply(g, arenaPause(g, drop + 1200));
    g = apply(g, arenaResume(g, drop + 31_200));
    expect(view(g, drop + 31_200).race.r.map((r) => r.s)).toEqual(before);
    expect(ev(g).startedAt).toBe(drop + 30_000);
    expect(st(g).stageEndsAt).toBe(drop + 30_000 + QUICK.longStopMs);
    ({ g, now } = toStage(g, 'result', drop + 31_200));
    expect(ev(g).heats[0].ms).toBe(QUICK.longStopMs);
    const end = run(g, { from: now });
    expect((arenaOf(end.g)!.result!.metrics as { eventMs: number }).eventMs).toBe(arenaOf(end.g)!.endedAt! - NOW - 90_000);
  });
});

describe('the knockout: dead level in the final', () => {
  // (a long stop shorter than one step of the race: nobody has moved, so every heat is dead level)
  const LEVEL = { ...QUICK, longStopMs: 40 };
  it('between riders of different teams the host decides the duel; the lots still split gold and silver', () => {
    const end = run(start(2, LEVEL));
    const r = arenaOf(end.g)!.result!, e = ev(end.g);
    expect(r).toMatchObject({ status: 'requires_tiebreaker', reason: 'a dead heat in the final', winners: [], losers: [], duel: { duelists: ['p1', 'p2'] } });
    expect(r.duel!.winningDuelistId).toBeUndefined();
    expect(st(end.g).winner).toBeUndefined();
    const byLot = ['p1', 'p2'].sort((x, y) => e.lots[x] - e.lots[y]);
    expect(r.podium).toEqual(byLot);
    expect(r.rewards).toEqual([{ playerId: byLot[0], points: 3, reason: 'gold' }, { playerId: byLot[1], points: 2, reason: 'silver' }]);
    expect(view(end.g, end.now).event!.winnerTeam).toBeUndefined();
    expect(apply(end.g, handoff(end.g)).currentTurn!.duelGameWinner).toBeUndefined();
  });

  it('between team-mates their team has won it, and the lots say who has gold', () => {
    let seen = 0;
    for (let seed = 1; seed <= 40 && !seen; seed++) {
      const end = run(start(4, LEVEL, { seed }));
      const e = ev(end.g), [x, y] = e.heats[2].riders, team = (id: string) => e.teams.find((t) => t.memberIds.includes(id))!;
      if (team(x) !== team(y)) continue;
      seen += 1;
      const r = arenaOf(end.g)!.result!, gold = e.lots[x] < e.lots[y] ? x : y;
      expect(r).toMatchObject({ status: 'resolved', reason: 'team-mates dead level in the final', duel: { winningDuelistId: team(x).captainId } });
      expect(r.podium!.slice(0, 2)).toEqual([gold, gold === x ? y : x]);
      expect(view(end.g, end.now).event).toMatchObject({ winnerTeam: team(x).teamId, podium: r.podium, at: null });
    }
    expect(seen).toBe(1);
  });
});

describe('the knockout: what the screens are told', () => {
  it('the shared screen: the teams, the whole bracket with each heat\'s state, the heat on deck and the one after', () => {
    const g0 = start(8, QUICK);
    const e0 = ev(g0);
    const v = view(g0, NOW);
    expect(v).toMatchObject({ stage: 'board', stageEndsAt: NOW + 1000, seed: 2, order: e0.heats[0].riders });
    expect(v.mySeat).toBeUndefined(); expect(v.my).toBeUndefined();
    expect(v.event).toMatchObject({
      teams: [{ teamId: 'A', captainId: 'p1', memberIds: ['p1', 'p3', 'p4', 'p5'] }, { teamId: 'B', captainId: 'p2', memberIds: ['p2', 'p6', 'p7', 'p8'] }],
      teamOf: { p1: 'A', p3: 'A', p2: 'B', p8: 'B' }, plan: planFor(8), at: { round: 0, heat: 0 }, roundName: 'round1', heatNo: 1, heatsInRound: 2,
      next: e0.heats[1].riders, lucky: [], bestOfRest: [], through: [], out: [], outIn: {},
    });
    expect(v.event!.rounds.map((r) => [r.name, r.heats.map((h) => h.state)])).toEqual([['round1', ['on_deck', 'waiting']], ['semi', ['waiting', 'waiting']], ['final', ['waiting']]]);
    expect(v.event!.rounds[0].heats.map((h) => h.riders)).toEqual(e0.heats.map((h) => h.riders));
    expect(v.event!.rounds[1].heats.map((h) => h.riders)).toEqual([[], []]);
    expect(v.event!.podium).toBeUndefined();
    // the gate and the race: riding; the result: done, with its lines, and the next heat named
    let { g, now } = toStage(g0, 'gate');
    expect(view(g, now).event!.rounds[0].heats[0].state).toBe('riding');
    ({ g, now } = toStage(g, 'result', now));
    const r = view(g, now);
    expect(r.event!.rounds[0].heats[0]).toEqual({ riders: e0.heats[0].riders, state: 'done', lines: ev(g).heats[0].lines });
    const in0 = ev(g).heats[0].lines!.map((l) => l.id);
    expect(r.event).toMatchObject({ at: { round: 0, heat: 0 }, next: e0.heats[1].riders, through: in0.slice(0, 2), out: in0.slice(2), outIn: { [in0[2]]: 'round1', [in0[3]]: 'round1' }, bestOfRest: [] });
    // the same on their phones: the first two through, the others out, before the other heat has ridden
    expect(in0.map((id) => view(g, now, id).my!.status)).toEqual(['through', 'through', 'out', 'out']);
    // the end: nothing on deck, the podium and the winning team
    const end = run(g, { from: now, skid: true });
    const last = view(end.g, end.now);
    expect(last.stage).toBe('done');
    expect(last.event).toMatchObject({ at: null, roundName: null, heatNo: 0, next: [], podium: arenaOf(end.g)!.result!.podium, winnerTeam: ev(end.g).teams.find((t) => t.memberIds.includes(st(end.g).winner!))!.teamId });
    expect(last.event!.rounds.every((x) => x.heats.every((h) => h.state === 'done' && h.lines!.length === h.riders.length))).toBe(true);
    expect(last.event!.rounds.map((x) => x.heats.map((h) => h.riders.length))).toEqual([[4, 4], [2, 2], [2]]);
    expect(last.event!.out).toHaveLength(7);
    expect(last.event!.through).toEqual([st(end.g).winner]);
    // the host is told the same as the shared screen
    expect(snowcrossView(snowcross.projectForHost(st(end.g), end.now)).event).toEqual(last.event);
  });

  it('a phone: riding, on deck, next, waiting, through, lucky and out, each when it is so', () => {
    const seen = new Set<MyStatus>(), runnersUp = new Set<string>();
    const check = (g: Game, now: number) => {
      const s = st(g), e = s.event!, tv = view(g, now).event!;
      for (const id of e.teams.flatMap((t) => t.memberIds)) {
        const v = view(g, now, id), my = v.my!;
        seen.add(my.status);
        expect(my.team).toBe(tv.teamOf[id]);
        expect(v.mySeat).toBe(s.order.includes(id) ? s.order.indexOf(id) : null);
        const cur = e.heats[e.at], nxt = e.heats[e.at + 1];
        if (my.status === 'riding') { expect(['gate', 'racing']).toContain(s.stage); expect(s.order).toContain(id); expect(my.racesAway).toBe(0); }
        if (my.status === 'on_deck') { expect(s.stage).toBe('board'); expect(cur.riders).toContain(id); expect(my).toMatchObject({ racesAway: 0, heat: { round: cur.round, heat: cur.heat } }); }
        if (my.status === 'next') { expect(nxt.riders).toContain(id); expect(my).toMatchObject({ racesAway: 1, heat: { round: nxt.round, heat: nxt.heat } }); }
        if (my.status === 'out') { expect(tv.out).toContain(id); expect(my.outIn).toBe(tv.outIn[id]); expect(my.heat).toBeUndefined(); expect(my.last).toBeDefined(); }
        // (through by place: inside the places the plan sends on from a heat of that round; a fastest loser: below them)
        const places = my.last ? tv.plan.rounds.find((x) => x.name === my.last!.round)!.through : 0;
        if (my.status === 'through') { expect(tv.through).toContain(id); expect(my.last!.place).toBeLessThanOrEqual(places); expect(tv.lucky).not.toContain(id); if (my.last!.place > 1) runnersUp.add(id); }
        if (my.status === 'lucky') { expect(tv.lucky).toContain(id); expect(tv.through).toContain(id); expect(my.last!.place).toBeGreaterThan(places); expect(my.racesAway).toBeGreaterThan(1); }
        if (my.status === 'waiting' && my.last) { expect(tv.bestOfRest).toContain(id); expect(tv.plan.rounds[0].fastestLosers).toBeGreaterThan(0); }
        if (my.status === 'waiting' && !my.last) expect(my.racesAway).toBeGreaterThan(1);
        expect(tv.out.includes(id) && tv.through.includes(id)).toBe(false);
      }
    };
    for (const [n, seed] of [[6, 1], [7, 2], [8, 8], [9, 3], [12, 4], [6, 5], [7, 6], [9, 7]] as const) {
      const g0 = start(n, QUICK, { seed });
      check(g0, NOW);
      runnersUp.clear();
      run(g0, { seen: check });
      // where the top two go on, a runner-up of round one was seen as through (the last heat's may be called at once)
      if (n <= 8) expect(runnersUp.size, `n=${n}`).toBeGreaterThanOrEqual(1);
      else expect(runnersUp.size, `n=${n}`).toBe(0);
    }
    expect([...seen].sort()).toEqual(['lucky', 'next', 'on_deck', 'out', 'riding', 'through', 'waiting']);
    // someone at the table who is not in the event has no place in it
    const g = start(4, QUICK);
    const watcher = { ...g, players: { ...g.players, p9: { name: 'P9', chips: 10 } } };
    expect(view(watcher, NOW, 'p9')).toMatchObject({ mySeat: null, me: 'p9' });
    expect(view(watcher, NOW, 'p9').my).toBeUndefined();
  });

  it('a view that lost its empty lists on the way is whole again', () => {
    const v = snowcrossView({ stage: 'board', event: { teams: [{ teamId: 'A', captainId: 'p1', memberIds: ['p1'] }], teamOf: { p1: 'A' }, plan: { races: 1, rounds: [{ name: 'final', heats: [2] }] }, rounds: [{ name: 'final', heats: [{ state: 'waiting' }] }] } });
    expect(v.order).toEqual(['', '']); expect(v.looks).toHaveLength(2); expect(v.pops).toEqual([null, null]); expect(v.race.r).toHaveLength(2);
    expect(v.event).toMatchObject({ at: null, next: [], lucky: [], bestOfRest: [], through: [], out: [], outIn: {}, heatNo: 0, roundName: null });
    expect(v.event!.rounds[0].heats[0]).toEqual({ riders: [], state: 'waiting' });
    expect(v.event!.plan.rounds[0]).toEqual({ name: 'final', heats: [2], through: 1, fastestLosers: 0 });
    const two = snowcrossView({ stage: 'board', event: { plan: { races: 5, rounds: [{ name: 'round1', heats: { 0: 3, 1: 3 }, through: 2 }] } } });
    expect(two.event!.plan.rounds[0]).toEqual({ name: 'round1', heats: [3, 3], through: 2, fastestLosers: 0 });
    expect(v.event!.allLooks.p1.kind).toBe('elf');
    expect(snowcrossView({ stage: 'racing', order: ['a', 'b'] }).event).toBeUndefined();
  });
});

describe('the knockout in the Game Lab', () => {
  const lobby = (n: number): Game => ({ ...table(n, { previewGames: true }), phase: 'lobby' });
  const lab = (g: Game, players: string[]) => perform(g, HOST, { type: 'lab_start', gameId: ID, players }, ctx(NOW));
  it('two players get the duel, more get the knockout with dealt teams; more than it holds is refused', () => {
    expect(defaultLabMode(snowcross as never, 2)).toBe('direct_duel');
    expect(defaultLabMode(snowcross as never, 3)).toBe('captain_teams');
    const two = apply(lobby(2), lab(lobby(2), ['p1', 'p2']));
    expect(arenaOf(two)).toMatchObject({ mode: 'direct_duel' });
    expect((arenaOf(two)!.state as SnowcrossState).event).toBeUndefined();
    const seven = apply(lobby(7), lab(lobby(7), ids(7)));
    expect(arenaOf(seven)).toMatchObject({ mode: 'captain_teams', participants: ids(7), duelists: ['p1', 'p2'] });
    expect(ev(seven).teams.map((t) => t.memberIds.length)).toEqual([4, 3]);
    expect(ev(seven).heats.map((h) => h.riders.length)).toEqual([4, 3]);
    expect(lab(lobby(17), ids(17)).error).toMatch(/2 to 16 riders/);
  });
});
