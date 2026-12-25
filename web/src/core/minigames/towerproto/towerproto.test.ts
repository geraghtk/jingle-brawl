// Elf Snowball Chaos on the runtime: every player a defender on their team's footpath, ten presents a team, no presents left
// loses at once, more presents at the long stop wins, level there is sudden death; a charge spent on the Big One or a bear;
// a look chosen on the Ready screen; a pause does not move the field; simulated hands play; and the village's geometry,
// the footpaths and the thumb pad's steering among it.
import { describe, expect, it } from 'vitest';
import { projectGame } from '../../projection';
import { rng } from '../../rng';
import { apply, NOW, table } from '../../testkit';
import { Tx } from '../../tx';
import type { Game } from '../../types';
import type { MatchCtx } from '../contracts';
import { alongOf, CLASH_PATHS, forkAt, fullOf, walkRunner } from '../engines/paths';
import type { PathField, PathUnit, Shooter } from '../engines/paths';
import { assignTeams } from '../engines/teams';
import { getDef } from '../registry';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, arenaPause, arenaResume, startArena } from '../runtime';
import { handOffers, towers } from './towerproto';
import type { ProtoAction, ProtoState } from './towerproto';
import { BELOW, FIELD, FOOTPATH, footPoint, huddle, knocked, LANE, MAP_COUNT, mapRules, protoClock, protoView, sidestep, steerTo, STREET_WIDTH, streetLine, stretch, tagRows, TEAM_NAMES, unitPoint, unitPointBeside } from './view';
import { VILLAGE_MAPS } from './maps';

const ID = 'elf_tower_wars';
const st = (g: Game) => arenaOf(g)!.state as ProtoState;
const ctx = (now: number) => ({ now, rng: rng(4) });
/** A game of `n` (p1 and p2 captain; the rest dealt in turn), optionally with extra participants who are not at the
 *  table, or on a map named by its number. */
function play(n: number, o: { away?: string[]; extra?: string[]; b?: string[]; map?: number } = {}): Game {
  const g = table(n);
  for (const who of o.away || []) g.players![who].connected = false;
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const ids = [...Object.keys(g.players!), ...(o.extra || [])];
  const dealt = assignTeams(['p1', 'p2'], ids, rng(1));
  const teams = o.b ? { ...dealt, teams: [{ teamId: 'A', captainId: 'p1', memberIds: ids.filter((x) => !o.b!.includes(x)) }, { teamId: 'B', captainId: 'p2', memberIds: o.b }] } : dealt;
  const tx = new Tx(g);
  const out = startArena(tx, ID, { mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], config: { teams, ...(o.map != null ? { rules: { map: o.map } } : {}) } }, ctx(NOW));
  expect(out.error).toBeUndefined();
  return apply(g, tx.plan());
}
const act = (g: Game, who: string, action: unknown, now: number) => arenaAct(g, who, { action }, ctx(now));
function tick(g: Game, now: number): Game {
  for (let i = 0; i < 9000 && !arenaOf(g)!.result; i++) {
    const d = [...arenaOf(g)!.deadlines].sort((a, b) => a.at - b.at)[0];
    if (!d || d.at > now) break;
    g = apply(g, arenaDeadline(g, d.id, ctx(d.at)));
  }
  return g;
}
/** The state changed by hand (a test sets the scene). */
const patch = (g: Game, fn: (s: ProtoState) => ProtoState): Game => ({ ...g, arena: { ...arenaOf(g)!, state: fn(st(g)) } });
const field = (g: Game, fn: (f: PathField) => Partial<PathField>): Game => patch(g, (s) => ({ ...s, field: { ...s.field, ...fn(s.field) } }));
/** No more waves: only what a test puts on a path. */
const calm = (g: Game) => field(g, () => ({ nextWaveAt: NOW + 1e9 }));
const lives = (g: Game, a: number, b: number) => field(g, (f) => ({ sides: [{ ...f.sides[0], lives: a }, { ...f.sides[1], lives: b }] }));
const toy = (id: string, foe: number, kind: string, pos: number, hp = 400): PathUnit => ({ id, foe, kind, pos, hp, max: hp, v: 0.05 });
const toys = (g: Game, ...units: PathUnit[]) => field(g, () => ({ units }));
/** The room wakes at `at` (a test's own scene has nothing walking, so nothing woke it). */
const wake = (g: Game, at: number): Game => ({ ...g, arena: { ...arenaOf(g)!, deadlines: [...arenaOf(g)!.deadlines.filter((d) => d.id !== 'tick'), { id: 'tick', at }] } });
const elf = (g: Game, who: string) => st(g).field.shooters.find((s) => s.id === who)!;
const tv = (g: Game, now: number) => protoView((projectGame(g, { kind: 'tv' }, now).arenaView as { view: unknown }).view);
const phone = (g: Game, who: string, now: number) => protoView((projectGame(g, { kind: 'phone', pid: who }, now).arenaView as { view: unknown }).view);

describe('Elf Snowball Chaos: the rules', () => {
  const def = getDef(ID)!;

  it('is a game players get, for captains and teams, up to four a side, a series at a bigger table', () => {
    expect(def).toBe(towers as unknown as typeof def);
    expect(def).toMatchObject({ id: 'elf_tower_wars', label: 'Elf Snowball Chaos', supportedModes: ['captain_teams'], maxPlayers: 8, bestOf: 3 });
    expect(def.preview).toBeUndefined();
    expect(Number(def.version)).toBeGreaterThan(2);                       // (versions 1 and 2 of this id were another game)
    expect(def.canAlwaysResolve('captain_teams', def.validateConfig({}), 4)).toEqual({ ok: true });
    expect(def.canAlwaysResolve('direct_duel', def.validateConfig({}), 2).ok).toBe(false);
    expect(() => def.validateConfig({ bellMs: -1 })).toThrow();
    expect(def.rules).not.toMatch(/—|\bTV\b/);
    expect(def.rules).toContain('throw by yourself');
    expect(def.rules).not.toMatch(/bell/i);                       // no round clock to tell players about
    expect(def.version).toBe('8');
    expect((def.validateConfig({}) as { bellMs: number }).bellMs).toBe(300_000);   // a long stop, minutes, not a round
  });

  it('assigns distinct defenders per team and saves each available choice on both screens', () => {
    let g = play(8);
    const [me, mate] = st(g).teams[0].members;
    for (const team of st(g).teams) expect(new Set(team.members.map((id) => elf(g, id).character)).size).toBe(4);
    const mine = elf(g,me).character, wanted = elf(g,mate).character;
    g = apply(g, act(g,me,{kind:'character',to:wanted},NOW));
    expect(elf(g,mate).character).toBe(mine);
    expect(act(g,mate,{kind:'character',to:wanted},NOW).error).toBeDefined();
    g = apply(g, act(g, me, {kind:'character', to:'polar_bear'}, NOW));
    expect(act(g, mate, {kind:'character', to:'polar_bear'}, NOW).error).toBeDefined();
    for (const v of [phone(g, me, NOW), tv(g, NOW)]) expect(v.field.shooters.find((s) => s.id === me)?.character).toBe('polar_bear');
  });

  it('takes a junction to change branch and keeps the character after a pause', () => {
    let g = calm(play(4,{map:1}));
    const fork = st(g).cfg.rules.forks![0], middle = 1 - (fork.from + fork.to)/2;
    g = field(g, f => ({shooters:f.shooters.map(s => s.id === 'p1' ? {...s, pos:middle, lane:0} : s)}));
    g = apply(g,act(g,'p1',{kind:'move',to:middle,lane:1},NOW));
    expect(elf(g,'p1').via).toBeDefined();
    g = tick(g,NOW+400);
    expect(elf(g,'p1').lane).toBe(0);
    g = apply(g,arenaPause(g,NOW+400));
    g = apply(g,arenaResume(g,NOW+5400));
    g = tick(g,NOW+11000);
    expect(elf(g,'p1')).toMatchObject({pos:middle,lane:1, character:'elf'});
    expect(elf(g,'p1').goal).toBeUndefined();
  });

  it('runs through intermediate positions, fires while moving and stops at the tapped position', () => {
    let g = calm(play(4, {map:0}));
    const start = elf(g,'p1').pos!;
    g = toys(g,toy('target',0,'brute',start));
    g = apply(g,act(g,'p1',{kind:'move', to:0.413, lane:0}, NOW));
    g = tick(g,NOW+400);
    expect(elf(g,'p1').pos).toBeLessThan(start);
    expect(elf(g,'p1').pos).toBeGreaterThan(0.413);
    expect(st(g).field.units[0].hp).toBeLessThan(400);
    g = tick(g,NOW+5000);
    expect(elf(g,'p1').pos).toBe(0.413);
    expect(elf(g,'p1').goal).toBeUndefined();
    g = apply(g,act(g,'p1',{kind:'switch',to:'cannon'},NOW+5100));
    expect(elf(g,'p1').weapon).toBe('cannon');
    for (const a of [{kind:'move',to:2,lane:0},{kind:'move',to:NaN,lane:0},{kind:'move',to:0.2,lane:3},{kind:'character',to:'x'},{kind:'level'},{kind:'big'},{kind:'send'},{kind:'hop',dir:1}]) expect(act(g,'p1',a,NOW+5200).error).toBeDefined();
  });

  it('a toy that reaches a tree takes a present; a team with none left loses at once, and the other captain wins', () => {
    let g = wake(toys(lives(calm(play(4)), 1, 10), toy('x', 0, 'soldier', 0.995)), NOW + 500);
    g = tick(g, NOW + 1000);
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('completed');
    expect(a.result).toMatchObject({ status: 'resolved', reason: 'the Red elves have no presents left', duel: { winningDuelistId: 'p2', losingDuelistId: 'p1' } });
    expect(a.result!.winners.sort()).toEqual([...st(g).teams[1].members].sort());
    expect(a.result!.rewards!.map((r) => r.playerId).sort()).toEqual([...st(g).teams[1].members].sort());
    expect(st(g)).toMatchObject({ stage: 'done', winner: 'B' });
    expect(tv(g, NOW + 5000)).toMatchObject({ stage: 'done', winner: 'B' });
    expect(act(g, 'p1', { kind: 'big' }, NOW + 2000).error).toBeDefined();
    // a brute takes two
    const three = tick(wake(toys(calm(play(4)), toy('b', 1, 'brute', 0.995)), NOW + 500), NOW + 1000);
    expect(st(three).field.sides.map((x) => x.lives)).toEqual([10, 8]);
    expect(arenaOf(three)!.result).toBeUndefined();
  });

  it('the long stop: the team with more presents wins', () => {
    const g = tick(lives(calm(play(4)), 6, 9), NOW + 300_000);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'time was called: the Green elves have more presents', duel: { winningDuelistId: 'p2' } });
    expect(arenaOf(tick(lives(calm(play(4)), 6, 9), NOW + 299_000))!.result).toBeUndefined();
  });

  it('level at the long stop is sudden death: play goes on and the next present taken decides', () => {
    let g = tick(calm(play(4)), NOW + 300_000);
    expect(arenaOf(g)!.result).toBeUndefined();
    expect(st(g)).toMatchObject({ stage: 'sudden', endsAt: NOW + 330_000 });
    expect(tv(g, NOW + 300_500)).toMatchObject({ stage: 'sudden', sudden: true });
    expect(act(g, 'p1', { kind: 'switch', to: 'cannon' }, NOW + 301_000).error).toBeUndefined();    // still playing
    g = tick(wake(toys(g, toy('x', 1, 'soldier', 0.995)), NOW + 302_000), NOW + 303_000);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'sudden death: the Red elves took the next present', duel: { winningDuelistId: 'p1' } });
    expect(st(g).field.sides.map((x) => x.lives)).toEqual([10, 9]);
  });

  it('the long stop says time was called, and with the trees level it says sudden death follows', () => {
    const m = (now: number): MatchCtx => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'], connected: () => true });
    const level = def.onDeadline(m(NOW + 300_000), st(calm(play(4))), 'end');
    expect((level.state as ProtoState).stage).toBe('sudden');
    expect((level.events || []).join(' ')).toContain('time was called with the trees level. Sudden death: the next present taken decides');
    const ahead = def.onDeadline(m(NOW + 300_000), st(lives(calm(play(4)), 6, 9)), 'end');
    expect(ahead.result).toMatchObject({ reason: 'time was called: the Green elves have more presents' });
    expect(JSON.stringify(ahead.result)).not.toMatch(/bell/i);
  });

  it('sudden death is called off 30 s later: whoever stopped more toys, and dead level is the host\'s to decide', () => {
    const stopped = (g: Game, a: number, b: number) => field(g, (f) => ({ sides: [{ ...f.sides[0], stopped: a }, { ...f.sides[1], stopped: b }] }));
    const more = tick(stopped(calm(play(4)), 5, 3), NOW + 330_000);
    expect(arenaOf(more)!.result).toMatchObject({ status: 'resolved', reason: expect.stringMatching(/^level after sudden death: the (Red|Green) elves stopped more toys$/), duel: { winningDuelistId: 'p1' } });
    const dead = tick(calm(play(4)), NOW + 330_000);
    expect(arenaOf(dead)!.result).toMatchObject({ status: 'requires_tiebreaker', reason: 'level after sudden death', winners: [] });
    // as many stopped: the team whose elves hit the toys harder (what the toys did to each other by bumping does not count)
    const dealt = (g: Game, a: Record<string, number>, b: Record<string, number>) => field(g, (f) => ({ sides: [{ ...f.sides[0], dealt: a }, { ...f.sides[1], dealt: b }] }));
    const harder = tick(dealt(stopped(calm(play(4)), 3, 3), { snowball: 40, melee: 5 }, { snowball: 30, big: 15, melee: 90 }), NOW + 330_000);
    expect(arenaOf(harder)!.result).toMatchObject({ status: 'resolved', reason: 'level after sudden death: the Green elves hit the toys harder', duel: { winningDuelistId: 'p2' } });
    const bumps = tick(dealt(calm(play(4)), { melee: 5 }, { melee: 90 }), NOW + 330_000);
    expect(arenaOf(bumps)!.result).toMatchObject({ status: 'requires_tiebreaker' });
    expect(arenaOf(tick(calm(play(4)), NOW + 329_000))!.result).toBeUndefined();
  });

  it('the same game whether the room wakes once or many times', () => {
    const g0 = play(4);
    const mctx = (now: number): MatchCtx => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'], connected: () => true });
    const once = def.onDeadline(mctx(NOW + 45_000), st(g0), 'tick').state as ProtoState;
    let bit = st(g0);
    for (let t = NOW + 300; t <= NOW + 45_000; t += 470) bit = def.onDeadline(mctx(t), bit, 'tick').state as ProtoState;
    expect((def.onDeadline(mctx(NOW + 45_000), bit, 'tick').state as ProtoState).field).toEqual(once.field);
    expect(once.field.wave).toBeGreaterThanOrEqual(5);
  });

  it('a pause does not move the field on: the toys, the long stop and the next wave are where they were', () => {
    let g = tick(play(4), NOW + 10_000);                                        // (the first wave sets out 8 s in)
    const before = tv(g, NOW + 10_000);
    expect(before.field.units.length).toBeGreaterThan(0);
    g = apply(g, arenaPause(g, NOW + 10_000));
    expect(act(g, 'p1', { kind: 'big' }, NOW + 25_000).error).toMatch(/paused/);
    g = apply(g, arenaResume(g, NOW + 40_000));
    const s = st(g);
    expect(s.endsAt).toBe(NOW + 330_000);
    expect(s.field.nextWaveAt).toBe(before.field.nextWaveAt + 30_000);
    const after = tv(g, NOW + 40_000);
    expect(after.field.units.map((u) => [u.id, u.pos])).toEqual(before.field.units.map((u) => [u.id, u.pos]));
    expect(after.field.sides.map((x) => x.lives)).toEqual(before.field.sides.map((x) => x.lives));
    expect(arenaOf(tick(g, NOW + 41_000))!.result).toBeUndefined();
  });

  it('a smaller team throws harder', () => {
    const uneven = play(7);
    expect(st(uneven).teams.map((t) => t.members.length).sort()).toEqual([3, 4]);
    const small = st(uneven).teams.findIndex((t) => t.members.length === 3);
    expect(st(uneven).field.sides[small].power).toBeCloseTo(4 / 3);
    expect(st(uneven).field.sides[1 - small].power).toBe(1);
    expect(st(uneven).cfg.rules.crowd).toBe(4);
  });

  it('a full charge is spent on the Big One or on a bear, from the buttons, and the result counts them', () => {
    let g = calm(play(4, { map: 0 }));
    const full = (who: string) => field(g, (f) => ({ shooters: f.shooters.map((s) => (s.id === who ? { ...s, charge: fullOf(st(g).cfg.rules) } : s)) }));
    for (const kind of ['big', 'send']) expect(act(g, 'p1', { kind }, NOW + 100).error).toMatch(/charging/);
    g = toys(full('p1'), toy('x', 0, 'brute', elf(g, 'p1').pos));
    g = apply(g, act(g, 'p1', { kind: 'big' }, NOW + 100));
    expect(tv(g, NOW + 100).field.events.at(-1)).toMatchObject({ kind: 'big', who: 'p1' });
    expect(phone(g, 'p1', NOW + 100).field.shooters.find((s) => s.id === 'p1')!.charge).toBe(0);
    g = apply(full('p1'), act(full('p1'), 'p1', { kind: 'send' }, NOW + 300));
    expect(tv(g, NOW + 300).field.units.find((u) => u.by === 'p1')).toMatchObject({ foe: 1, kind: 'brute' });
    const end = tick(wake(lives(toys(g, toy('z', 1, 'soldier', 0.999)), 10, 1), NOW + 500), NOW + 1500);
    expect(arenaOf(end)!.result!.metrics).toMatchObject({ bigs: { A: 1, B: 0 }, sends: { A: 1, B: 0 } });
  });

  it('a look may be chosen while the instructions are up, and nothing else may; it does not start the clock', () => {
    expect(def.beforeStart!({ kind: 'character', to: 'penguin' })).toBe(true);
    for (const kind of ['big', 'send', 'move', 'switch']) expect(def.beforeStart!({ kind }), kind).toBe(false);
    const g = play(4), m: MatchCtx = { ...ctx(NOW + 60_000), instanceId: 'x', mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'], connected: () => true };
    const next = def.reduce(m, st(g), 'p1', { kind: 'character', to: 'penguin' }).state as ProtoState;
    expect(next.field.shooters.find((s) => s.id === 'p1')).toMatchObject({ character: 'penguin', chosen: true });
    expect(next.field.asOf).toBe(st(g).field.asOf);
    expect(next.field.units).toEqual([]);
  });

  it('puts a helper on the short team and lets it intercept a toy', () => {
    const bot = 'fill_abc123';
    let g = calm(play(3, { extra:[bot], b:['p2', bot], map:0 }));
    g = toys(field(g, (f) => ({ shooters: f.shooters.map((s) => (s.id === 'p2' ? { ...s, pos: 0.4 } : s)) })), toy('x',1,'brute',0.72));
    const offers = arenaOffers(g,bot,NOW+100,rng(2)) as ProtoAction[];
    expect(offers[0].kind).toBe('move');
    g = apply(g,act(g,bot,offers[0],NOW+100));
    expect(elf(g,bot).goal).toBeDefined();
  });
});

describe('simulated hands', () => {
  const mctx = (now: number, skill?: number): MatchCtx => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'], connected: () => true, ...(skill != null ? { skill } : {}) });
  // (the first map: no fork, so every toy here is in reach of the posts beside it)
  const scene = () => calm(play(4, { map: 0 }));
  const hands = (g: Game, who: string, now = NOW + 100, skill?: number) => handOffers(mctx(now, skill), st(g), who);

  it('the cannon for a crowd, the frost for a bear a teammate is hurting; a beginner leaves the launcher alone', () => {
    const g0 = scene(), [me, mate] = st(g0).teams[0].members, at = elf(g0, me).pos;
    const crowd = toys(g0, toy('a', 0, 'mouse', at), toy('b', 0, 'mouse', at - 0.02), toy('c', 0, 'mouse', at - 0.04));
    expect(hands(crowd, me, NOW + 100, 0.6)).toEqual([{ kind: 'switch', to: 'cannon' }]);
    expect(hands(crowd, me, NOW + 100, 0)).toEqual([]);
    const beside = field(toys(g0, toy('big', 0, 'brute', at + 0.05)), (f) => ({ shooters: f.shooters.map((s) => (s.id === mate ? { ...s, pos: at + 0.05 } : s)) }));
    expect(hands(beside, me, NOW + 100, 0.6)).toEqual([{ kind: 'switch', to: 'frost' }]);
    expect(hands(toys(g0, toy('big', 0, 'brute', at)), me, NOW + 100, 0.6)).toEqual([]);   // alone on the bear it keeps hurting it
  });

  it('somebody comes home for a toy that has got past everyone, and leaves the one in front of them to do it', () => {
    const g0 = scene(), [me, mate] = st(g0).teams[0].members;
    const up = field(g0, (f) => ({ shooters: f.shooters.map((s) => (s.id === me ? { ...s, pos: 0.5 } : s.id === mate ? { ...s, pos: 0.45 } : s)) }));
    const past = toys(up, toy('front', 0, 'soldier', 0.5), toy('past', 0, 'soldier', 0.75));
    for (const who of [me, mate]) { const [a] = hands(past, who); expect(a, who).toMatchObject({ kind: 'move' }); expect((a as { to: number }).to).toBeGreaterThan(0.75); }
    // once a teammate is on the way, the other stays where they are
    const going = field(past, (f) => ({ shooters: f.shooters.map((s) => (s.id === mate ? { ...s, goal: 0.82 } : s)) }));
    expect(hands(going, me).filter((a) => a.kind === 'move')).toEqual([]);
  });
  it('they do not run up the road after toys, and with nothing to do each goes back to a place of their own', () => {
    const g0 = scene(), [me, mate] = st(g0).teams[0].members;
    const [far] = hands(toys(g0, toy('x', 0, 'soldier', 0.1)), me);
    if (far) expect((far as { to: number }).to).toBeGreaterThanOrEqual(0.45);
    const both = field(g0, (f) => ({ shooters: f.shooters.map((s) => (s.side === 0 ? { ...s, pos: 0.36 } : s)) }));
    const to = [me, mate].map((who) => (hands(both, who)[0] as { to: number }).to);
    expect(Math.min(...to)).toBeGreaterThan(0.5);
    expect(Math.abs(to[0] - to[1])).toBeGreaterThan(0.1);
  });
  it('a full charge: the Big One on a crowd or a bear, a bear of its own when home is quiet', () => {
    const g0 = scene(), me = st(g0).teams[0].members[0], at = elf(g0, me).pos;
    const full = field(g0, (f) => ({ shooters: f.shooters.map((s) => (s.id === me ? { ...s, charge: fullOf(st(g0).cfg.rules) } : s)) }));
    expect(hands(toys(full, toy('big', 0, 'brute', at)), me)).toEqual([{ kind: 'big' }]);
    expect(hands(full, me)).toEqual([{ kind: 'send' }]);
    expect(hands(g0, me)).toEqual([]);
  });
});

describe('the picture the screens draw from', () => {
  /** Where the first map's street is `along` (0 to 1) from team A's tree. */
  const along = (t: number) => unitPoint({}, 1, t);
  it('the village street, the same walk from either end, inside the 16:9 map', () => {
    const F = FIELD, line = streetLine({});
    expect(F).toEqual({ w: 192, h: 108 });                                       // the map is 1920 x 1080: ten pixels a unit
    expect(streetLine({ map: 0 })).toEqual(line);
    expect(line.length).toBeGreaterThan(40);                                      // it winds, with rounded corners
    for (const q of line) { expect(q.x).toBeGreaterThan(8); expect(q.x).toBeLessThan(F.w - 8); expect(q.y).toBeGreaterThan(22); expect(q.y).toBeLessThan(F.h - 8); }   // (clear of the top bar)
    // the second half is the first turned half a turn about the middle of the street, (96, 60)
    const mid = along(0.5);
    expect(mid.x).toBeCloseTo(96);
    expect(mid.y).toBeCloseTo(60);
    for (const t of [0, 0.2, 0.37]) { const q = along(t), r = along(1 - t); expect(r.x).toBeCloseTo(192 - q.x); expect(r.y).toBeCloseTo(120 - q.y); }
    expect(along(0)).toEqual({ x: 15, y: 87 });                                   // team A's tree, bottom left
    expect(along(1)).toEqual({ x: 177, y: 33 });                                  // team B's, top right
    expect(along(0)).toEqual(line[0]);
    expect(along(1)).toEqual(line[line.length - 1]);
  });
  it('a stretch of the street, and the teams by name', () => {
    const rules = towers.validateConfig({}).rules;
    for (const side of [0, 1]) {
      const piece = stretch(rules, side, 0.6, 0.8, 8);
      expect(piece).toHaveLength(9);
      expect(piece[0]).toEqual(unitPoint(rules, side, 0.6));
      expect(piece[8]).toEqual(unitPoint(rules, side, 0.8));
    }
    expect(TEAM_NAMES).toEqual(['Red elves', 'Green elves']);                     // side 0 (team A) is red
    expect(protoClock({ stage: 'done', field: { asOf: 5 } as PathField }, 99)).toBe(5);
    expect(protoClock({ stage: 'running', field: { asOf: 5 } as PathField }, 99)).toBe(99);
  });
});

describe('the footpaths', () => {
  const maps = Array.from({ length: MAP_COUNT }, (_, m) => ({ m, p: { ...CLASH_PATHS, ...mapRules(m) } }));
  it.each(maps)('map $m: each team on its own side of the street, off the cobbles, on the picture, and never a jump on the way', ({ p }) => {
    for (const lane of [0, 1]) {
      for (let k = 4; k <= 96; k++) {
        const at = k / 100, on = forkAt(p, at) < 0 ? 0 : lane;
        const red = footPoint(p, 0, 1 - at, on), green = footPoint(p, 1, at, on), mid = unitPoint(p, 1, at, on);
        for (const q of [red, green]) {
          expect(q.x, `${k}`).toBeGreaterThan(4); expect(q.x).toBeLessThan(FIELD.w - 4);
          expect(q.y, `${k}`).toBeGreaterThan(20); expect(q.y).toBeLessThan(FIELD.h - 2);
          expect(Math.hypot(q.x - mid.x, q.y - mid.y), `${k}`).toBeGreaterThan(STREET_WIDTH / 2 - 1.4);
        }
        expect(Math.hypot(red.x - green.x, red.y - green.y), `${k}`).toBeGreaterThan(STREET_WIDTH);
        const next = footPoint(p, 1, at + 0.004, forkAt(p, at + 0.004) < 0 ? 0 : lane);
        if (forkAt(p, at) === forkAt(p, at + 0.004)) expect(Math.hypot(next.x - green.x, next.y - green.y), `${k}`).toBeLessThan(3.4);
      }
    }
  });
  it('a path below the street runs further out than one above it: defenders stand up from their feet, clear of the toys', () => {
    const p = { ...CLASH_PATHS, map: 0 }, far = (side: number, pos: number) => { const a = footPoint(p, side, pos), b = unitPoint(p, side, pos); return Math.hypot(a.x - b.x, a.y - b.y); };
    // (the first map leaves the red tree level, to the right: the red path is above it, the green below)
    expect(footPoint(p, 1, 0.05).y).toBeGreaterThan(unitPoint(p, 1, 0.05).y);
    expect(far(1, 0.05)).toBeCloseTo(FOOTPATH + BELOW, 0);
    expect(far(0, 0.95)).toBeCloseTo(FOOTPATH, 0);
    expect(FOOTPATH - STREET_WIDTH / 2).toBeGreaterThan(3);
  });
  it('teammates in one place are drawn side by side; one alone, or on another branch, is where they are', () => {
    const s = (id: string, side: number, pos: number, lane = 0) => ({ id, side, pos, lane }) as Shooter;
    const two = [s('a', 0, 0.6), s('b', 0, 0.6), s('c', 1, 0.6), s('d', 0, 0.6, 1)];
    expect(huddle(two, 'b') - huddle(two, 'a')).toBeGreaterThan(0.02);
    expect(huddle(two, 'c')).toBe(0);
    expect(huddle(two, 'd')).toBe(0);
  });
  it('name tags never lie over each other: the lower keeps its place and the next goes up a row', () => {
    const at = [{ x: 50, y: 40 }, { x: 52, y: 40.5 }, { x: 54, y: 41 }, { x: 90, y: 40 }], w = [12, 8, 12, 12], h = 2.7;
    const rows = tagRows(at, w, h);
    expect(rows[2]).toBe(0); expect(rows[3]).toBe(0);
    for (let i = 0; i < 4; i++) for (let j = 0; j < i; j++) {
      const clear = Math.abs(at[i].x - at[j].x) >= (w[i] + w[j]) / 2 || Math.abs(at[i].y - rows[i] * h - at[j].y + rows[j] * h) >= h - 1e-6;
      expect(clear, `${i} ${j}`).toBe(true);
    }
    expect(tagRows([at[0], { x: 59, y: 40 }], [4, 4], h)).toEqual([0, 0]);          // short names side by side stay level
  });
});

describe('the thumb pad', () => {
  const step = (p: typeof CLASH_PATHS, s: Shooter, dx: number, dy: number, ms = 200) => {
    const to = steerTo(p, s.side, s, dx, dy);
    if (to) { s.goal = to.to; s.goalLane = to.lane; if (forkAt(p, alongOf(s.side, s.pos)) < 0) s.lane = to.lane; walkRunner(s, p, ms); }
    return !!to;
  };
  it('a push goes the way it points on the shared screen, for either team, on every map', () => {
    for (let m = 0; m < MAP_COUNT; m++) for (const side of [0, 1]) for (const pos of [0.3, 0.5, 0.7]) for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const p = { ...CLASH_PATHS, ...mapRules(m) }, to = steerTo(p, side, { pos, lane: 0 }, dx, dy);
      if (!to) continue;
      const a = unitPoint(p, side, pos, 0), b = unitPoint(p, side, to.to, to.lane);
      expect((b.x - a.x) * dx + (b.y - a.y) * dy, `map ${m} side ${side} at ${pos}: ${dx},${dy}`).toBeGreaterThan(1.5);
    }
  });
  it('held right, a runner gets from the front to their own tree on every map, without being stuck at a bend or a fork', () => {
    for (let m = 0; m < MAP_COUNT; m++) {
      const p = { ...CLASH_PATHS, ...mapRules(m) }, s = { id: 'a', side: 1, pos: 0.36, lane: 0 } as Shooter;
      for (let i = 0; i < 90; i++) step(p, s, 1, 0);
      expect(s.pos, `map ${m}`).toBeGreaterThan(0.85);
    }
  });
  it('held toward the other tree they stop at the front, past the last fork and well short of where its toys set out', () => {
    for (let m = 0; m < MAP_COUNT; m++) for (const side of [0, 1]) {
      const p = { ...CLASH_PATHS, ...mapRules(m) }, s = { id: 'a', side, pos: 0.6, lane: 0 } as Shooter, dx = side === 0 ? 1 : -1;
      for (const k of p.forks || []) expect(side === 1 ? k.from > p.front! || k.to < p.front! : 1 - k.to > p.front! || 1 - k.from < p.front!, `map ${m}`).toBe(true);
      for (let i = 0; i < 90; i++) for (const dy of [0, 1, -1]) step(p, s, dx, dy);
      expect(s.pos, `map ${m} side ${side}`).toBeGreaterThanOrEqual(p.front!);
    }
  });
  it('at a fork, which way they push chooses the branch; no push, or one at the end of the street, goes nowhere', () => {
    let both = 0;
    for (let m = 1; m < MAP_COUNT; m++) {
      const p = { ...CLASH_PATHS, ...mapRules(m) }, k = p.forks![1], at = { pos: k.from - 0.01, lane: 0 };
      const lanes = new Set(Array.from({ length: 16 }, (_, i) => steerTo(p, 1, at, Math.cos((i * Math.PI) / 8), Math.sin((i * Math.PI) / 8))).filter((t) => t && t.to > k.from).map((t) => t!.lane));
      if (lanes.size === 2) both += 1;
    }
    expect(both).toBe(MAP_COUNT - 1);
    expect(steerTo({ map: 0 }, 1, { pos: 0.5 }, 0, 0)).toBeNull();
    expect(steerTo({ map: 0 }, 1, { pos: 1 }, 1, 0)).toBeNull();
  });
});

describe('toys getting round each other on the shared screen', () => {
  const C = CLASH_PATHS;
  const toy = (id: string, foe: number, pos: number, more: Partial<PathUnit> = {}): PathUnit => ({ id, foe, kind: 'soldier', pos, hp: 12, max: 12, v: 0.05, ...more });
  const posOf = (u: PathUnit) => u.pos;

  it('each steps to its own right, so two walking at each other step apart, a lane each', () => {
    const mid = unitPoint(C, 1, 0.3), a = unitPointBeside(C, 1, 0.3, LANE), b = unitPointBeside(C, 0, 0.7, LANE);
    expect(Math.hypot(a.x - mid.x, a.y - mid.y)).toBeCloseTo(LANE);
    expect(Math.hypot(a.x - b.x, a.y - b.y)).toBeCloseTo(LANE * 2);            // (0.3 at side 1 and 0.7 at side 0 are the same spot)
    expect(unitPointBeside(C, 1, 0.3, 0)).toEqual(mid);
  });

  it('a toy stays in the middle while it is knocked, edges out through the rest of the bump, is widest shoulder to shoulder and back in the middle once clear', () => {
    const now = 10_000;
    // just bumped: 'a' and 'b' face to face, the knock still on
    const a0 = toy('a', 1, 0.49, { vs: 'b', until: now + C.bumpMs }), b0 = toy('b', 0, 0.49, { vs: 'a', until: now + C.bumpMs });
    expect(knocked(a0, C, now)).toBe(true);
    expect(sidestep(a0, { units: [a0, b0] }, C, posOf, now)).toBe(0);
    // the bump nearly over: edging round
    const a1 = { ...a0, until: now + 100 }, b1 = { ...b0, until: now + 100 };
    expect(knocked(a1, C, now)).toBe(false);
    const edging = sidestep(a1, { units: [a1, b1] }, C, posOf, now);
    expect(edging).toBeGreaterThan(0.3);
    // parted and passing shoulder to shoulder: a full lane out, with no jump from where the bump left it
    const a2 = toy('a', 1, 0.5, { done: true }), b2 = toy('b', 0, 0.5, { done: true });
    expect(sidestep(a2, { units: [a2, b2] }, C, posOf, now)).toBeCloseTo(1);
    const a2s = toy('a', 1, 0.49, { done: true }), b2s = toy('b', 0, 0.49, { done: true });
    expect(sidestep(a2s, { units: [a2s, b2s] }, C, posOf, now)).toBeGreaterThanOrEqual(edging);
    // well past: back to the middle
    const a3 = toy('a', 1, 0.5 + C.meleeReach, { done: true }), b3 = toy('b', 0, 0.5 + C.meleeReach, { done: true });
    expect(sidestep(a3, { units: [a3, b3] }, C, posOf, now)).toBeCloseTo(0);
    // a toy that has not had its bump walks down the middle at another that has not (they are about to bump) ...
    expect(sidestep(toy('c', 1, 0.5), { units: [toy('c', 1, 0.5), toy('d', 0, 0.5)] }, C, posOf, now)).toBe(0);
    // ... but keeps right for one that has had its bump and is walking past, as that one does for it
    expect(sidestep(toy('c', 1, 0.5), { units: [toy('c', 1, 0.5), b2] }, C, posOf, now)).toBeCloseTo(1);
    expect(sidestep(b2, { units: [toy('c', 1, 0.5), b2] }, C, posOf, now)).toBeCloseTo(1);
    // never for its own team, and never for a toy on the other branch of a fork
    expect(sidestep(a2, { units: [a2, toy('e', 1, 0.5, { done: true })] }, C, posOf, now)).toBe(0);
    expect(sidestep(a2, { units: [a2, b2] }, C, posOf, now, () => false)).toBe(0);
  });
});

describe('the village maps', () => {
  const C = CLASH_PATHS;
  const rules = (map: number) => ({ ...C, ...mapRules(map) });

  it('there is the first map and eight with forks; a map the set does not have is the first', () => {
    expect(VILLAGE_MAPS.map((m) => m.id)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(MAP_COUNT).toBe(9);
    expect(mapRules(0)).toEqual({ map: 0 });
    expect(mapRules(99)).toEqual({ map: 0 });
    expect(mapRules(3).forks).toHaveLength(2);
    expect(unitPoint(rules(0), 1, 0.3)).toEqual(unitPoint(C, 1, 0.3));
  });

  it('every map is the same walk from either end: the street and its forks turn half a turn onto themselves', () => {
    for (const m of VILLAGE_MAPS) {
      const p = rules(m.id), turn = (q: { x: number; y: number }) => ({ x: 192 - q.x, y: 120 - q.y });
      for (const pos of [0, 0.1, 0.25, 0.4, 0.5, 0.7, 0.93]) for (const lane of [0, 1]) {
        const a = unitPoint(p, 1, pos, lane), b = turn(unitPoint(p, 0, pos, lane));
        expect(Math.hypot(a.x - b.x, a.y - b.y), `map ${m.id} at ${pos} branch ${lane}`).toBeLessThan(0.05);
      }
      const [x, y] = [p.forks![0], p.forks![1]];
      expect(x.from).toBeCloseTo(1 - y.to, 3); expect(x.to).toBeCloseTo(1 - y.from, 3);
      expect(x.to).toBeLessThan(0.5);                                          // a fork in either half, none across the middle
    }
  });

  it('the two branches of a fork part and meet again at the same places, are about as long, and stand well apart between', () => {
    for (const m of VILLAGE_MAPS) {
      const p = rules(m.id), k = p.forks![1], mid = (k.from + k.to) / 2;
      for (const at of [k.from + 0.0005, k.to - 0.0005]) { const a = unitPoint(p, 1, at, 0), b = unitPoint(p, 1, at, 1); expect(Math.hypot(a.x - b.x, a.y - b.y), `map ${m.id}`).toBeLessThan(0.6); }
      const a = unitPoint(p, 1, mid, 0), b = unitPoint(p, 1, mid, 1);
      expect(Math.hypot(a.x - b.x, a.y - b.y), `map ${m.id}`).toBeGreaterThan(20);           // room for a block between them
      const len = (lane: number) => stretch(p, 1, k.from, k.to, 60, lane).slice(1).reduce((n, q, i, all) => n + Math.hypot(q.x - (i ? all[i - 1] : stretch(p, 1, k.from, k.to, 60, lane)[0]).x, q.y - (i ? all[i - 1] : stretch(p, 1, k.from, k.to, 60, lane)[0]).y), 0);
      expect(len(1) / len(0), `map ${m.id}`).toBeGreaterThan(0.85); expect(len(1) / len(0), `map ${m.id}`).toBeLessThan(1.18);
    }
  });

  it('a game picks its map from its seed, and the rules get that map\'s forks; a config can name one', () => {
    const start = (seedRng: () => number, cfg: Record<string, unknown> = {}) => {
      const g = table(4); const ctx = { now: NOW, rng: seedRng, duelists: ['p1', 'p2'] as [string, string], mode: 'captain_teams' as const, instanceId: 'x', participants: ['p1', 'p2', 'p3', 'p4'], connected: () => true, players: g.players! } as unknown as MatchCtx;
      return (towers.createInitialState(ctx, towers.validateConfig(cfg)).state as ProtoState).cfg.rules;
    };
    const seen = new Set<number>();
    for (let i = 0; i < 60; i++) { const r = rng(i + 1); const rules = start(r); seen.add(rules.map!); expect(rules.forks?.length ?? 0).toBe(rules.map ? 2 : 0); }
    expect(seen.size).toBeGreaterThan(5);                                       // different games, different maps
    const named = start(rng(3), { rules: { map: 4 } });
    expect(named.map).toBe(4);
    expect(named.forks).toEqual(mapRules(4).forks);
    const first = start(rng(3), { rules: { map: 0 } });
    expect(first.map).toBe(0); expect(first.forks).toBeUndefined();
  });
});
