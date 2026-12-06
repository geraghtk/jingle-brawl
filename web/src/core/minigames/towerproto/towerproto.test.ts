// The two Elf Tower Wars prototypes on the runtime (tower_race: two paths; tower_clash: one field). The same
// rules on both: every player an elf on a post, seven buttons, ten presents a team, no presents left loses
// at once, more presents at the bell wins, level at the bell is sudden death; purses of one's own; a pause
// does not move the field; simulated hands play; and the pictures' geometry the screens draw from.
import { describe, expect, it } from 'vitest';
import { projectGame } from '../../projection';
import { rng } from '../../rng';
import { apply, NOW, table } from '../../testkit';
import { Tx } from '../../tx';
import type { Game } from '../../types';
import type { MatchCtx } from '../contracts';
import { CLASH_PATHS, purseOf } from '../engines/paths';
import type { PathField, PathUnit } from '../engines/paths';
import { assignTeams } from '../engines/teams';
import { getDef } from '../registry';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, arenaPause, arenaResume, startArena } from '../runtime';
import { handOffers, towerClash, towerRace } from './towerproto';
import type { ProtoAction, ProtoState } from './towerproto';
import { besidePoint, FIELD_H, FIELD_W, fieldOf, TOWER_FOOT, hopLabel, hopTarget, padDir, POST_OFF, postNumber, postPoint, protoClock, protoView, stretch, trackLength, trackLine, trackPoint, unitPoint, knocked, LANE, sidestep, unitPointBeside, MAP_COUNT, mapRules, reachLines } from './view';
import { VILLAGE_MAPS } from './maps';

const IDS = ['tower_race', 'tower_clash'] as const;
const st = (g: Game) => arenaOf(g)!.state as ProtoState;
const ctx = (now: number) => ({ now, rng: rng(4) });
/** A game of `n` (p1 and p2 captain; the rest dealt in turn), optionally with extra participants who are not at the table. */
function play(id: string, n: number, o: { away?: string[]; extra?: string[]; b?: string[] } = {}): Game {
  const g = table(n);
  for (const who of o.away || []) g.players![who].connected = false;
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const ids = [...Object.keys(g.players!), ...(o.extra || [])];
  const dealt = assignTeams(['p1', 'p2'], ids, rng(1));
  const teams = o.b ? { ...dealt, teams: [{ teamId: 'A', captainId: 'p1', memberIds: ids.filter((x) => !o.b!.includes(x)) }, { teamId: 'B', captainId: 'p2', memberIds: o.b }] } : dealt;
  const tx = new Tx(g);
  const out = startArena(tx, id, { mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], config: { teams } }, ctx(NOW));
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
const coins = (g: Game, who: string, n: number) => field(g, (f) => ({ sides: f.sides.map((s) => (who in s.purses ? { ...s, purses: { ...s.purses, [who]: n } } : s)) as PathField['sides'] }));
const toy = (id: string, foe: number, kind: string, pos: number, hp = 400): PathUnit => ({ id, foe, kind, pos, hp, max: hp, v: 0.05 });
const toys = (g: Game, ...units: PathUnit[]) => field(g, () => ({ units }));
/** The room wakes at `at` (a test's own scene has nothing walking, so nothing woke it). */
const wake = (g: Game, at: number): Game => ({ ...g, arena: { ...arenaOf(g)!, deadlines: [...arenaOf(g)!.deadlines.filter((d) => d.id !== 'tick'), { id: 'tick', at }] } });
const elf = (g: Game, who: string) => st(g).field.shooters.find((s) => s.id === who)!;
const tv = (g: Game, now: number) => protoView((projectGame(g, { kind: 'tv' }, now).arenaView as { view: unknown }).view);
const phone = (g: Game, who: string, now: number) => protoView((projectGame(g, { kind: 'phone', pid: who }, now).arenaView as { view: unknown }).view);

describe.each(IDS)('%s: the rules both prototypes share', (id) => {
  const def = getDef(id)!;

  it('is a preview for captains and teams, up to four a side, a series at a bigger table', () => {
    expect(def).toMatchObject({ preview: true, supportedModes: ['captain_teams'], maxPlayers: 8, bestOf: 3 });
    expect(def.canAlwaysResolve('captain_teams', def.validateConfig({}), 4)).toEqual({ ok: true });
    expect(def.canAlwaysResolve('direct_duel', def.validateConfig({}), 2).ok).toBe(false);
    expect(() => def.validateConfig({ bellMs: -1 })).toThrow();
    // (a config cannot turn one battlefield into the other)
    const other = id === 'tower_race' ? 'clash' : 'race';
    expect((def.validateConfig({ rules: { layout: other } }) as { rules: { layout: string } }).rules.layout).not.toBe(other);
    expect(def.label).toMatch(/^Elf Tower Wars: /);
    expect(def.rules).not.toMatch(/—/);
  });

  it('two teams under the captains: every player an elf on a post of their own, ten presents a team, the bell at 90 s; a phone gets its own team and purse', () => {
    const g = play(id, 4);
    const s = st(g);
    expect(s).toMatchObject({ stage: 'running', startedAt: NOW, endsAt: NOW + 90_000 });
    expect(s.teams.map((t) => t.captainId)).toEqual(['p1', 'p2']);
    expect(s.field.sides.map((x) => x.lives)).toEqual([10, 10]);
    expect(s.field.shooters.map((x) => x.id).sort()).toEqual(['p1', 'p2', 'p3', 'p4']);
    for (const side of [0, 1]) { const posts = s.field.shooters.filter((x) => x.side === side).map((x) => x.post); expect(new Set(posts).size).toBe(posts.length); }
    expect(s.cfg.rules.posts).toHaveLength(8);
    const v = tv(g, NOW);
    expect(v).toMatchObject({ layout: s.cfg.rules.layout, stage: 'running', endsAt: NOW + 90_000, winner: null });
    expect(v.myTeam).toBeUndefined();
    const mine = phone(g, 'p2', NOW);
    expect(mine).toMatchObject({ myTeam: 'B', myPurse: s.cfg.rules.purse });
    expect(phone(coins(g, 'p3', 9), 'p3', NOW).myPurse).toBe(9);
    expect(phone(coins(g, 'p3', 9), 'p1', NOW).myPurse).toBe(s.cfg.rules.purse);
    expect(arenaOf(g)!.deadlines.map((d) => d.id).sort()).toEqual(['end', 'tick']);
  });

  it('the pad: hop to the next free post, switch launcher; a press the room does not know is refused', () => {
    let g = calm(play(id, 4));
    const me = st(g).teams[0].members[1], was = elf(g, me).post;
    const dir = was < 7 ? 1 : -1;
    g = apply(g, act(g, me, { kind: 'hop', dir }, NOW + 500));
    expect(elf(g, me).post).not.toBe(was);
    expect(elf(g, me).idleUntil).toBe(NOW + 500 + st(g).cfg.rules.hopMs);
    g = apply(g, act(g, me, { kind: 'switch' }, NOW + 2000));
    expect(elf(g, me).weapon).toBe('cannon');
    expect(tv(g, NOW + 2000).field.shooters.find((s) => s.id === me)).toMatchObject({ weapon: 'cannon', post: elf(g, me).post });
    for (const bad of [{ kind: 'hop', dir: 2 }, { kind: 'hop' }, { kind: 'build', lane: 0 }, { kind: 'send' }, { kind: 'send', unit: 'reindeer' }, null, 'big']) expect(act(g, me, bad, NOW + 2500).error, JSON.stringify(bad)).toBeDefined();
    expect(act(g, 'p9', { kind: 'big' }, NOW + 2500).error).toBeDefined();
  });

  it('coins are one\'s own: what cannot be paid for is refused, and a send or a level comes out of the presser\'s purse only', () => {
    let g = calm(play(id, 4));
    const [me, mate] = st(g).teams[0].members;
    expect(act(g, me, { kind: 'level' }, NOW + 100).error).toMatch(/Not enough coins/);
    expect(act(g, me, { kind: 'send', unit: 'brute' }, NOW + 100).error).toMatch(/Not enough coins/);
    g = coins(g, me, 30);
    g = apply(g, act(g, me, { kind: 'send', unit: 'swarm' }, NOW + 200));
    expect(purseOf(st(g).field, me)).toBe(30 - st(g).cfg.rules.sends.swarm.cost);   // (a group costs more on the one path)
    expect(purseOf(st(g).field, mate)).toBe(st(g).cfg.rules.purse);
    expect(st(g).field.queue).toEqual([{ foe: 1, send: 'swarm', by: me }]);       // they walk at the other team
    g = apply(g, act(g, me, { kind: 'level' }, NOW + 300));
    expect(elf(g, me).level).toBe(2);
    const paid = st(g).cfg.rules.sends.swarm.cost + st(g).cfg.rules.levelCosts[0];
    expect(purseOf(st(g).field, me)).toBe(30 - paid);
    expect(st(g).teams[0].credit[me]).toBe(paid);                                   // (what they spent, for show)
    expect(act(g, me, { kind: 'level' }, NOW + 400).error).toMatch(/Not enough coins/);   // the next one is 18
  });

  it('the Big One: once every six seconds', () => {
    let g = calm(play(id, 4));
    const me = st(g).teams[0].members[0];
    g = apply(g, act(g, me, { kind: 'big' }, NOW + 100));
    expect(elf(g, me).bigAt).toBe(NOW + 100 + st(g).cfg.rules.bigMs);
    expect(act(g, me, { kind: 'big' }, NOW + 3000).error).toMatch(/charging/);
    expect(act(g, me, { kind: 'big' }, NOW + 6100).error).toBeUndefined();
  });

  it('a toy that reaches a tree takes a present; a team with none left loses at once, and the other captain wins', () => {
    let g = wake(toys(lives(calm(play(id, 4)), 1, 10), toy('x', 0, 'soldier', 0.995)), NOW + 500);
    g = tick(g, NOW + 1000);
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('completed');
    expect(a.result).toMatchObject({ status: 'resolved', reason: 'the other team has no presents left', duel: { winningDuelistId: 'p2', losingDuelistId: 'p1' } });
    expect(a.result!.winners.sort()).toEqual([...st(g).teams[1].members].sort());
    expect(a.result!.rewards!.map((r) => r.playerId).sort()).toEqual([...st(g).teams[1].members].sort());
    expect(st(g)).toMatchObject({ stage: 'done', winner: 'B' });
    expect(tv(g, NOW + 5000)).toMatchObject({ stage: 'done', winner: 'B' });
    expect(act(g, 'p1', { kind: 'big' }, NOW + 2000).error).toBeDefined();
    // a brute takes three
    const three = tick(wake(toys(calm(play(id, 4)), toy('b', 1, 'brute', 0.995)), NOW + 500), NOW + 1000);
    expect(st(three).field.sides.map((x) => x.lives)).toEqual([10, 7]);
    expect(arenaOf(three)!.result).toBeUndefined();
  });

  it('the bell: the team with more presents wins', () => {
    const g = tick(lives(calm(play(id, 4)), 6, 9), NOW + 90_000);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'more presents at the bell', duel: { winningDuelistId: 'p2' } });
    expect(arenaOf(tick(lives(calm(play(id, 4)), 6, 9), NOW + 89_000))!.result).toBeUndefined();
  });

  it('level at the bell is sudden death: play goes on and the next present taken decides', () => {
    let g = tick(calm(play(id, 4)), NOW + 90_000);
    expect(arenaOf(g)!.result).toBeUndefined();
    expect(st(g)).toMatchObject({ stage: 'sudden', endsAt: NOW + 120_000 });
    expect(tv(g, NOW + 90_500)).toMatchObject({ stage: 'sudden', sudden: true });
    expect(act(g, 'p1', { kind: 'switch' }, NOW + 91_000).error).toBeUndefined();    // still playing
    g = tick(wake(toys(g, toy('x', 1, 'soldier', 0.995)), NOW + 92_000), NOW + 93_000);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'sudden death: the next present', duel: { winningDuelistId: 'p1' } });
    expect(st(g).field.sides.map((x) => x.lives)).toEqual([10, 9]);
  });

  it('sudden death is called off 30 s later: whoever stopped more toys, and dead level is the host\'s to decide', () => {
    const stopped = (g: Game, a: number, b: number) => field(g, (f) => ({ sides: [{ ...f.sides[0], stopped: a }, { ...f.sides[1], stopped: b }] }));
    const more = tick(stopped(calm(play(id, 4)), 5, 3), NOW + 120_000);
    expect(arenaOf(more)!.result).toMatchObject({ status: 'resolved', reason: 'level after sudden death: stopped more toys', duel: { winningDuelistId: 'p1' } });
    const dead = tick(calm(play(id, 4)), NOW + 120_000);
    expect(arenaOf(dead)!.result).toMatchObject({ status: 'requires_tiebreaker', reason: 'level after sudden death', winners: [] });
    expect(arenaOf(tick(calm(play(id, 4)), NOW + 119_000))!.result).toBeUndefined();
  });

  it('the same game whether the room wakes once or many times', () => {
    const g0 = play(id, 4);
    const mctx = (now: number): MatchCtx => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'], connected: () => true });
    const once = def.onDeadline(mctx(NOW + 45_000), st(g0), 'tick').state as ProtoState;
    let bit = st(g0);
    for (let t = NOW + 300; t <= NOW + 45_000; t += 470) bit = def.onDeadline(mctx(t), bit, 'tick').state as ProtoState;
    expect((def.onDeadline(mctx(NOW + 45_000), bit, 'tick').state as ProtoState).field).toEqual(once.field);
    expect(once.field.wave).toBeGreaterThanOrEqual(5);
  });

  it('a pause does not move the field on: the toys, the bell and the next wave are where they were', () => {
    let g = tick(play(id, 4), NOW + 5000);
    const before = tv(g, NOW + 5000);
    expect(before.field.units.length).toBeGreaterThan(0);
    g = apply(g, arenaPause(g, NOW + 5000));
    expect(act(g, 'p1', { kind: 'big' }, NOW + 20_000).error).toMatch(/paused/);
    g = apply(g, arenaResume(g, NOW + 35_000));
    const s = st(g);
    expect(s.endsAt).toBe(NOW + 120_000);
    expect(s.field.nextWaveAt).toBe(before.field.nextWaveAt + 30_000);
    const after = tv(g, NOW + 35_000);
    expect(after.field.units.map((u) => [u.id, u.pos])).toEqual(before.field.units.map((u) => [u.id, u.pos]));
    expect(after.field.sides.map((x) => x.lives)).toEqual(before.field.sides.map((x) => x.lives));
    expect(arenaOf(tick(g, NOW + 36_000))!.result).toBeUndefined();
  });

  it('a smaller team throws harder, and a dropped phone\'s share of the coins goes to its teammates', () => {
    const uneven = play(id, 7);
    const sizes = st(uneven).teams.map((t) => t.members.length);
    expect(sizes.sort()).toEqual([3, 4]);
    const small = st(uneven).teams.findIndex((t) => t.members.length === 3);
    // (all of the way to the bigger team's size over its own on two paths; a little of it on the one path)
    expect(st(uneven).field.sides[small].power).toBeCloseTo(1 + st(uneven).cfg.rules.evenUp * (4 / 3 - 1));
    expect(st(uneven).field.sides[small].power).toBeGreaterThan(1);
    expect(st(uneven).field.sides[1 - small].power).toBe(1);
    expect(st(uneven).cfg.rules.crowd).toBe(4);
    // p3 is away: the wave's coins for team A all go to whoever is here
    const g0 = play(id, 4, { away: ['p3'] });
    const team = st(g0).teams.find((t) => t.members.includes('p3'))!, mate = team.members.find((m) => m !== 'p3')!;
    const p = st(g0).cfg.rules;
    const g = tick(g0, NOW + p.firstWaveMs + 500);
    expect(purseOf(st(g).field, 'p3')).toBe(p.purse);
    expect(purseOf(st(g).field, mate)).toBe(p.purse + 2 * p.trickle);
  });

  it('a short team\'s fill-in bot is one more elf: it stands on a post, has a purse, and the room can press for it', () => {
    const bot = 'fill_abc123';
    let g = calm(play(id, 3, { extra: [bot], b: ['p2', bot] }));
    expect(st(g).teams[1].members).toEqual(['p2', bot]);
    expect(elf(g, bot)).toMatchObject({ side: 1, weapon: 'snowball', level: 1 });
    expect(purseOf(st(g).field, bot)).toBe(st(g).cfg.rules.purse);
    expect(st(g).field.sides.map((x) => x.power)).toEqual([1, 1]);
    // a toy walks at its team: it has something to press, and the press counts
    g = toys(g, toy('x', 1, 'brute', st(g).cfg.rules.posts[elf(g, bot).post]));
    const offered = arenaOffers(g, bot, NOW + 200, rng(2)) as ProtoAction[];
    expect(offered).toEqual([{ kind: 'big' }]);
    g = apply(g, act(g, bot, offered[0], NOW + 200));
    expect(st(g).field.units[0].hp).toBeLessThanOrEqual(400 - st(g).cfg.rules.big);
    expect(st(g).field.units[0].hp).toBeGreaterThan(400 - st(g).cfg.rules.big - 2);
  });
});

describe('where the toys a team pays for go', () => {
  it('two paths: down the other team\'s path, with its next wave', () => {
    let g = coins(play('tower_race', 4), 'p1', 30);
    g = apply(g, act(g, 'p1', { kind: 'send', unit: 'swarm' }, NOW + 100));
    const v = tv(tick(g, NOW + 2500), NOW + 2500);
    const mice = v.field.units.filter((u) => u.kind === 'mouse');
    expect(mice).toHaveLength(4);
    for (const u of mice) expect(u).toMatchObject({ foe: 1, sent: true });
    expect(v.field.units.filter((u) => u.foe === 0).some((u) => u.kind === 'mouse')).toBe(false);
    // on the picture: team B's path is the right-hand one
    expect(unitPoint(v.rules, 1, 0.5).x).toBeGreaterThan(FIELD_W / 2);
    expect(unitPoint(v.rules, 0, 0.5).x).toBeLessThan(FIELD_W / 2);
  });
  it('one field: with the sender\'s own next wave, from its own tree', () => {
    let g = coins(play('tower_clash', 4), 'p1', 30);
    g = apply(g, act(g, 'p1', { kind: 'send', unit: 'brute' }, NOW + 100));
    const v = tv(tick(g, NOW + 2500), NOW + 2500);
    const brute = v.field.units.find((u) => u.kind === 'brute')!;
    expect(brute).toMatchObject({ foe: 1, sent: true });                          // team A's, walking at team B
    const a = unitPoint(v.rules, 1, 0), tree = unitPoint(v.rules, 0, 1);
    expect(a).toEqual(tree);                                                      // team A's toys set out from team A's tree
    expect(unitPoint(v.rules, 1, 1)).toEqual(unitPoint(v.rules, 0, 0));
  });
});

describe('simulated hands', () => {
  const mctx = (now: number, skill?: number): MatchCtx => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'], connected: () => true, ...(skill != null ? { skill } : {}) });
  const scene = () => calm(play('tower_race', 4));
  const hands = (g: Game, who: string, now = NOW + 100, skill?: number) => handOffers(mctx(now, skill), st(g), who);

  it('with nothing in range they hop towards the toy nobody is throwing at; only the nearest teammate goes', () => {
    const g0 = scene();
    const [a, b] = st(g0).teams[0].members;
    const p = st(g0).cfg.rules;
    const far = Math.max(elf(g0, a).post, elf(g0, b).post), near = Math.min(elf(g0, a).post, elf(g0, b).post);
    expect(hands(g0, a)).toEqual([]);                                             // an empty path: nothing to press
    const g = toys(g0, toy('x', 0, 'soldier', p.posts[0] - 0.05));                // a toy coming in at the top of the path
    const who = elf(g, a).post === near ? a : b, other = who === a ? b : a;
    expect(hands(g, who)).toEqual([{ kind: 'hop', dir: -1 }]);
    expect(hands(g, other)).toEqual([]);
    void far;
  });

  it('the Big One when a toy is in its reach; a level when it can be paid for; toys for the other team when the purse is well over that', () => {
    const g0 = scene();
    const me = st(g0).teams[0].members[0], p = st(g0).cfg.rules;
    const inRange = toys(g0, toy('x', 0, 'soldier', p.posts[elf(g0, me).post]));
    expect(hands(inRange, me)).toEqual([{ kind: 'big' }]);
    const spent = field(inRange, (f) => ({ shooters: f.shooters.map((s) => (s.id === me ? { ...s, bigAt: NOW + 5000 } : s)) }));
    expect(hands(spent, me)).toEqual([]);                                         // 4 coins: nothing to buy
    expect(hands(coins(spent, me, 10), me)).toEqual([{ kind: 'level' }]);
    expect(hands(coins(spent, me, 40), me, NOW + 100, 1)).toEqual([{ kind: 'level' }, { kind: 'send', unit: 'swarm' }, { kind: 'send', unit: 'brute' }]);
    expect(hands(coins(spent, me, 9), me, NOW + 100, 1)).toEqual([{ kind: 'send', unit: 'swarm' }]);     // an expert keeps little back
    expect(hands(coins(spent, me, 9), me, NOW + 100, 0)).toEqual([]);                                    // a beginner saves for the level
  });

  it('the cannon for a crowd, the frost for a brute a teammate is hurting; a beginner leaves the launcher alone', () => {
    const g0 = scene();
    const [me, mate] = st(g0).teams[0].members, p = st(g0).cfg.rules;
    const post = p.posts[elf(g0, me).post];
    const busy = (g: Game) => field(g, (f) => ({ shooters: f.shooters.map((s) => (s.id === me ? { ...s, bigAt: NOW + 5000 } : s)) }));
    const crowd = busy(toys(g0, toy('a', 0, 'mouse', post), toy('b', 0, 'mouse', post - 0.02), toy('c', 0, 'mouse', post - 0.04)));
    expect(hands(crowd, me, NOW + 100, 0.6)).toEqual([{ kind: 'switch' }]);
    expect(hands(crowd, me, NOW + 100, 0)).toEqual([]);
    // a brute with a teammate on the next post throwing at it: two presses round to the frost
    const beside = field(busy(toys(g0, toy('big', 0, 'brute', post + 0.05))), (f) => ({ shooters: f.shooters.map((s) => (s.id === mate ? { ...s, post: elf(g0, me).post + 1 } : s)) }));
    expect(hands(beside, me, NOW + 100, 0.6)).toEqual([{ kind: 'switch' }]);
    const frosty = field(beside, (f) => ({ shooters: f.shooters.map((s) => (s.id === me ? { ...s, weapon: 'frost' } : s)) }));
    expect(hands(frosty, me, NOW + 100, 0.6)).toEqual([]);                        // it is where it wants to be
    // alone on the brute it keeps hurting it
    expect(hands(busy(toys(g0, toy('big', 0, 'brute', post))), me, NOW + 100, 0.6)).toEqual([]);
  });
});

describe('the picture the screens draw from', () => {
  it('two paths: the same shape mirrored, side by side, each ending at its team\'s tree', () => {
    const a = trackLine('race', 0), b = trackLine('race', 1);
    expect(b).toEqual(a.map((q) => ({ x: FIELD_W - q.x, y: q.y })));
    for (const q of a) { expect(q.x).toBeLessThan(FIELD_W / 2); expect(q.y).toBeGreaterThan(0); expect(q.y).toBeLessThan(FIELD_H); }
    expect(trackPoint('race', 0, 0)).toEqual(a[0]);
    expect(trackPoint('race', 0, 1)).toEqual(a[a.length - 1]);
    expect(trackPoint('race', 1, 1).x).toBeCloseTo(FIELD_W - a[a.length - 1].x);
    expect(a.length).toBeGreaterThan(4);                                          // it winds
  });
  it('one field: the village street, the same walk from either end, inside the 16:9 map', () => {
    const F = fieldOf('clash'), line = trackLine('clash', 0);
    expect(F).toEqual({ w: 192, h: 108 });                                       // the map is 1920 x 1080: ten pixels a unit
    expect(fieldOf('race')).toEqual({ w: FIELD_W, h: FIELD_H });
    expect(line).toEqual(trackLine('clash', 1));
    expect(line.length).toBeGreaterThan(40);                                      // it winds, with rounded corners
    for (const q of line) { expect(q.x).toBeGreaterThan(8); expect(q.x).toBeLessThan(F.w - 8); expect(q.y).toBeGreaterThan(22); expect(q.y).toBeLessThan(F.h - 8); }   // (clear of the top bar)
    // the second half is the first turned half a turn about the middle of the street, (96, 60)
    const mid = trackPoint('clash', 0, 0.5);
    expect(mid.x).toBeCloseTo(96);
    expect(mid.y).toBeCloseTo(60);
    for (const t of [0, 0.2, 0.37]) { const q = trackPoint('clash', 0, t), r = trackPoint('clash', 0, 1 - t); expect(r.x).toBeCloseTo(192 - q.x); expect(r.y).toBeCloseTo(120 - q.y); }
    expect(trackPoint('clash', 0, 0)).toEqual({ x: 15, y: 87 });                  // team A's tree, bottom left
    expect(trackPoint('clash', 0, 1)).toEqual({ x: 177, y: 33 });                 // team B's, top right
  });
  it('the village towers: beside the street near their own stretch of it, apart, their feet on the map', () => {
    const rules = towerClash.validateConfig({}).rules, F = fieldOf('clash');
    const pts = [0, 1].flatMap((side) => rules.posts.map((_, k) => ({ side, k, q: postPoint(rules, side, k) })));
    for (const { side, k, q } of pts) {
      expect(q.x).toBeGreaterThan(6); expect(q.x).toBeLessThan(F.w - 6); expect(q.y + TOWER_FOOT - 12.6).toBeGreaterThan(14.5);   // (a manned tower clears the top bar)
      expect(q.y + TOWER_FOOT).toBeLessThan(F.h - 2);
      const on = unitPoint(rules, side, rules.posts[k]), far = Math.hypot(on.x - q.x, on.y - q.y);
      expect(far, `post ${side} ${k}`).toBeGreaterThan(7);                        // off the cobbles
      expect(far, `post ${side} ${k}`).toBeLessThan(11.5);                        // by the stretch it covers
    }
    for (let a = 0; a < pts.length; a++) for (let b = a + 1; b < pts.length; b++) expect(Math.hypot(pts[a].q.x - pts[b].q.x, pts[a].q.y - pts[b].q.y), `${a} ${b}`).toBeGreaterThan(11);
  });
  it('posts stand beside the path inside the picture, apart from each other; the reach is a stretch of the path', () => {
    for (const rules of [towerRace.validateConfig({}).rules]) {
      const pts = [0, 1].flatMap((side) => rules.posts.map((_, k) => postPoint(rules, side, k)));
      for (const q of pts) { expect(q.x).toBeGreaterThan(2); expect(q.x).toBeLessThan(FIELD_W - 2); expect(q.y).toBeGreaterThan(2); expect(q.y).toBeLessThan(FIELD_H - 2); }
      for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) expect(Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y), `${rules.layout} ${i} ${j}`).toBeGreaterThan(6);
      const on = unitPoint(rules, 0, rules.posts[3]), off = postPoint(rules, 0, 3);
      expect(Math.hypot(on.x - off.x, on.y - off.y)).toBeCloseTo(POST_OFF);
      const piece = stretch(rules, 0, rules.posts[3] - rules.range, rules.posts[3] + rules.range, 8);
      expect(piece).toHaveLength(9);
      expect(piece[0]).toEqual(unitPoint(rules, 0, rules.posts[3] - rules.range));
      expect(trackLength(rules.layout)).toBeGreaterThan(FIELD_W * 0.8);
    }
    expect(besidePoint('race', 1, 0.3, 4).x).toBeCloseTo(FIELD_W - besidePoint('race', 0, 0.3, 4).x);
  });
  it('post numbers and the pad\'s left and right: on the one field team A\'s run the other way, so lower is left for both', () => {
    const race = towerRace.validateConfig({}).rules, clash = towerClash.validateConfig({}).rules;
    expect([0, 7].map((k) => postNumber(race, 0, k))).toEqual([1, 8]);
    // the one street winds, so a pad says forward and back: post 1 is each team's front post, by the middle
    expect([0, 7].map((k) => postNumber(clash, 0, k))).toEqual([1, 8]);
    expect([0, 7].map((k) => postNumber(clash, 1, k))).toEqual([1, 8]);
    expect([hopLabel(clash, -1), hopLabel(clash, 1)]).toEqual(['Hop back', 'Hop forward']);
    expect([hopLabel(race, -1), hopLabel(race, 1)]).toEqual(['Hop left', 'Hop right']);
    for (const side of [0, 1]) { expect(padDir(clash, side, 1)).toBe(-1); expect(padDir(clash, side, -1)).toBe(1); }
    expect(padDir(race, 0, -1)).toBe(-1);
    // back on the pad is nearer the team's own tree, for both teams (further along the walk their foes make)
    for (const side of [0, 1]) { const back = 3 + padDir(clash, side, -1); expect(clash.posts[back]).toBeGreaterThan(clash.posts[3]); }
    const f = { shooters: [{ id: 'a', side: 0, post: 2 }, { id: 'b', side: 0, post: 3 }, { id: 'c', side: 1, post: 1 }] } as unknown as PathField;
    expect(hopTarget(f, race, 'a', 1)).toBe(4);
    expect(hopTarget(f, race, 'a', -1)).toBe(1);
    expect(hopTarget(f, race, 'b', 1)).toBe(4);
    expect(hopTarget({ shooters: [{ id: 'a', side: 0, post: 0 }] } as unknown as PathField, race, 'a', -1)).toBeNull();
    expect(protoClock({ stage: 'done', field: { asOf: 5 } as PathField }, 99)).toBe(5);
    expect(protoClock({ stage: 'running', field: { asOf: 5 } as PathField }, 99)).toBe(99);
  });
});

describe('the one field: toys getting round each other on the shared screen', () => {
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

describe('the one field: the village maps', () => {
  const C = CLASH_PATHS, F = fieldOf('clash');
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

  it('both branches of a fork have a post beside them, and every tower is on the map, off the cobbles and apart from the rest', () => {
    for (const m of VILLAGE_MAPS) {
      const p = rules(m.id), k = p.forks![1];
      const beside = p.posts.map((q, i) => ({ q, lane: p.postLanes![i] })).filter((x) => x.q > k.from && x.q < k.to);
      expect(beside.some((x) => x.lane === 0) && beside.some((x) => x.lane === 1), `map ${m.id}`).toBe(true);
      const pts = [0, 1].flatMap((side) => p.posts.map((_, i) => ({ side, i, q: postPoint(p, side, i) })));
      for (const { side, i, q } of pts) {
        expect(q.x, `map ${m.id} post ${side} ${i}`).toBeGreaterThan(6); expect(q.x).toBeLessThan(F.w - 6);
        expect(q.y + TOWER_FOOT - 12.6, `map ${m.id} post ${side} ${i}`).toBeGreaterThan(14.5);           // (a manned tower clears the top bar)
        expect(q.y + TOWER_FOOT, `map ${m.id} post ${side} ${i}`).toBeLessThan(F.h - 2);
        const on = unitPoint(p, side, p.posts[i], p.postLanes![i]), far = Math.hypot(on.x - q.x, on.y - q.y);
        expect(far, `map ${m.id} post ${side} ${i}`).toBeGreaterThan(7);                                  // off the cobbles
        expect(far, `map ${m.id} post ${side} ${i}`).toBeLessThan(17.5);                                  // by the stretch it covers (a tight corner moves one a little along)
      }
      for (let a = 0; a < pts.length; a++) for (let b = a + 1; b < pts.length; b++) expect(Math.hypot(pts[a].q.x - pts[b].q.x, pts[a].q.y - pts[b].q.y), `map ${m.id} ${a} ${b}`).toBeGreaterThan(10);
    }
  });

  it('a post beside a branch shows its reach on that branch; one where the street is one shows it on both', () => {
    const p = rules(1), k = p.forks![1];
    const on = p.posts.findIndex((q) => q > k.from + 0.03 && q < k.to - 0.03), off = 0;
    expect(reachLines(p, 1, on, 0.02)).toHaveLength(1);
    const q = reachLines(p, 1, on, 0.02)[0][10], want = unitPoint(p, 1, p.posts[on], p.postLanes![on]);
    expect(Math.hypot(q.x - want.x, q.y - want.y)).toBeLessThan(0.5);
    expect(reachLines(p, 1, off, C.range).length).toBe(p.posts[off] + C.range > k.from ? 2 : 1);
    expect(reachLines(rules(0), 1, 0, C.range)).toHaveLength(1);
  });

  it('a game picks its map from its seed, and the rules get that map\'s forks and post branches; a config can name one', () => {
    const start = (seedRng: () => number, cfg: Record<string, unknown> = {}) => {
      const g = table(4); const ctx = { now: NOW, rng: seedRng, duelists: ['p1', 'p2'] as [string, string], mode: 'captain_teams' as const, instanceId: 'x', participants: ['p1', 'p2', 'p3', 'p4'], connected: () => true, players: g.players! } as unknown as MatchCtx;
      return (towerClash.createInitialState(ctx, towerClash.validateConfig(cfg)).state as ProtoState).cfg.rules;
    };
    const seen = new Set<number>();
    for (let i = 0; i < 60; i++) { const r = rng(i + 1); const rules = start(r); seen.add(rules.map!); expect(rules.forks?.length ?? 0).toBe(rules.map ? 2 : 0); expect(rules.postLanes).toEqual(mapRules(rules.map!).postLanes); }
    expect(seen.size).toBeGreaterThan(5);                                       // different games, different maps
    const named = start(rng(3), { rules: { map: 4 } });
    expect(named.map).toBe(4);
    expect(named.forks).toEqual(mapRules(4).forks);
    // two paths: no map, no forks
    const g = table(4); const ctx = { now: NOW, rng: rng(2), duelists: ['p1', 'p2'] as [string, string], mode: 'captain_teams' as const, instanceId: 'x', participants: ['p1', 'p2', 'p3', 'p4'], connected: () => true, players: g.players! } as unknown as MatchCtx;
    const race = (towerRace.createInitialState(ctx, towerRace.validateConfig({})).state as ProtoState).cfg.rules;
    expect(race.map).toBeUndefined(); expect(race.forks).toBeUndefined();
  });
});
