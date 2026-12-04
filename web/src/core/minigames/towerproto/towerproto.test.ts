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
import { purseOf } from '../engines/paths';
import type { PathField, PathUnit } from '../engines/paths';
import { assignTeams } from '../engines/teams';
import { getDef } from '../registry';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, arenaPause, arenaResume, startArena } from '../runtime';
import { handOffers, towerClash, towerRace } from './towerproto';
import type { ProtoAction, ProtoState } from './towerproto';
import { besidePoint, FIELD_H, FIELD_W, hopTarget, padDir, POST_OFF, postNumber, postPoint, protoClock, protoView, stretch, trackLength, trackLine, trackPoint, unitPoint } from './view';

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
    expect(purseOf(st(g).field, me)).toBe(24);
    expect(purseOf(st(g).field, mate)).toBe(st(g).cfg.rules.purse);
    expect(st(g).field.queue).toEqual([{ foe: 1, send: 'swarm', by: me }]);       // they walk at the other team
    g = apply(g, act(g, me, { kind: 'level' }, NOW + 300));
    expect(elf(g, me).level).toBe(2);
    expect(purseOf(st(g).field, me)).toBe(14);
    expect(st(g).teams[0].credit[me]).toBe(16);                                   // (what they spent, for show)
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
    expect(st(uneven).field.sides[small].power).toBeCloseTo(4 / 3);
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
  it('one field: one path between the trees, the same seen from either end', () => {
    const line = trackLine('clash', 0);
    expect(line).toEqual(trackLine('clash', 1));
    const mid = trackPoint('clash', 0, 0.5);
    expect(mid.x).toBeCloseTo(FIELD_W / 2);
    expect(mid.y).toBeCloseTo(FIELD_H / 2);
    for (const t of [0, 0.2, 0.37]) { const q = trackPoint('clash', 0, t), r = trackPoint('clash', 0, 1 - t); expect(r.x).toBeCloseTo(FIELD_W - q.x); expect(r.y).toBeCloseTo(FIELD_H - q.y); }
  });
  it('posts stand beside the path inside the picture, apart from each other; the reach is a stretch of the path', () => {
    for (const rules of [towerRace.validateConfig({}).rules, towerClash.validateConfig({}).rules]) {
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
    expect([0, 7].map((k) => postNumber(clash, 0, k))).toEqual([8, 1]);
    expect([0, 7].map((k) => postNumber(clash, 1, k))).toEqual([1, 8]);
    expect(padDir(race, 0, -1)).toBe(-1);
    expect(padDir(clash, 0, -1)).toBe(1);
    expect(padDir(clash, 1, 1)).toBe(1);
    // left on the pad is left on the picture, for both teams
    for (const side of [0, 1]) { const from = postPoint(clash, side, 3), to = postPoint(clash, side, 3 + padDir(clash, side, -1)); expect(to.x).toBeLessThanOrEqual(from.x); expect(postNumber(clash, side, 3 + padDir(clash, side, -1))).toBe(postNumber(clash, side, 3) - 1); }
    const f = { shooters: [{ id: 'a', side: 0, post: 2 }, { id: 'b', side: 0, post: 3 }, { id: 'c', side: 1, post: 1 }] } as unknown as PathField;
    expect(hopTarget(f, race, 'a', 1)).toBe(4);
    expect(hopTarget(f, race, 'a', -1)).toBe(1);
    expect(hopTarget(f, race, 'b', 1)).toBe(4);
    expect(hopTarget({ shooters: [{ id: 'a', side: 0, post: 0 }] } as unknown as PathField, race, 'a', -1)).toBeNull();
    expect(protoClock({ stage: 'done', field: { asOf: 5 } as PathField }, 99)).toBe(5);
    expect(protoClock({ stage: 'running', field: { asOf: 5 } as PathField }, 99)).toBe(99);
  });
});
