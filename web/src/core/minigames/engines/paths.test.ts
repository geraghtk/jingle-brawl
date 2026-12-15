// The path defence (engines/paths.ts): waves from a seed, the same at both sides; shooters on posts throw by
// themselves at the furthest-along unit in range; hop, switch, the charged shot, paying for units and levels;
// a unit that arrives takes lives; bounties shared among who is here; a smaller side hits harder; opposing
// units bump, then pass; and the same field however the clock is stepped.
import { describe, expect, it } from 'vitest';
import { NOW } from '../../testkit';
import { STREET_RULE, alongOf, branchOf, forkAt, postBranch, targetsOf, together, unitLane } from './paths';
import { advance, aimOf, bigShot, bigTarget, busy, CLASH_PATHS as C, decided, healthOf, hop, incoming, levelCost, levelUp, maxLevel, newPaths, pairs, streetWinner, powerOf, purseOf, reachOf, sendUnits, shiftPaths, smallPower, startPosts, switchWeapon, throwing, toughAt, unitAt, waveOf, wholePaths } from './paths';
import type { Did, PathField, PathParams, PathUnit } from './paths';

/** The rules with each side's posts spread along the whole of its line (the game's own are on its half), so a
 *  test of what one elf does to one side's units has room to stand the others well away. */
const P: PathParams = { ...C, posts: Array.from({ length: 8 }, (_, k) => Math.round((0.12 + 0.11 * k) * 1000) / 1000) };
const M: [string[], string[]] = [['a', 'b'], ['c', 'd']];
const must = (d: Did): PathField => { if (!d.field) throw new Error(d.error); return d.field; };
/** A field no wave walks onto: only what a test puts on the path. */
const quiet = (p: PathParams = P, members = M): PathField => ({ ...newPaths(NOW, p, 7, members), nextWaveAt: NOW + 1e9 });
const unit = (id: string, foe: number, kind: string, pos: number, p: PathParams = P, hp = p.units[kind].hp): PathUnit => ({ id, foe, kind, pos, hp, max: hp, v: p.units[kind].speed });
const withUnits = (f: PathField, ...units: PathUnit[]): PathField => ({ ...f, units });
const put = (f: PathField, who: string, patch: Record<string, unknown>): PathField => ({ ...f, shooters: f.shooters.map((s) => (s.id === who ? { ...s, ...patch } : s)) });
const rich = (f: PathField, who: string, coins: number): PathField => ({ ...f, sides: f.sides.map((s) => (who in s.purses ? { ...s, purses: { ...s.purses, [who]: coins } } : s)) as PathField['sides'] });
const of = (f: PathField, id: string) => f.units.find((u) => u.id === id);
const elf = (f: PathField, id: string) => f.shooters.find((s) => s.id === id)!;

describe('the path defence: waves', () => {
  it('a wave follows from the seed alone, is the same at both sides, and each is sturdier than the last', () => {
    expect(waveOf(7, 1, P)).toEqual(['soldier']);                      // a gentle opening: one soldier, twice,
    expect(waveOf(7, 2, P)).toEqual(['soldier']);
    expect(waveOf(7, 3, P).filter((k) => k === 'soldier')).toHaveLength(3);   // then the waves as they always were
    expect(P.firstWaveMs).toBeGreaterThanOrEqual(8000);               // and time to find your elf before the first
    expect(waveOf(7, 5, P)).toEqual(waveOf(7, 5, P));
    expect(waveOf(7, 4, P)).toContain('brute');                       // every fourth wave
    expect(waveOf(7, 3, P)).not.toContain('brute');
    expect(waveOf(7, 9, P).filter((k) => k === 'soldier').length).toBeGreaterThan(2);   // and more of them as it goes on
    const f = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + 100, P);
    expect(f).toMatchObject({ wave: 1, nextWaveAt: NOW + P.firstWaveMs + P.waveMs });
    const at = (foe: number) => f.units.filter((u) => u.foe === foe).map((u) => [u.kind, u.pos, u.hp]);
    expect(at(0)).toEqual(at(1));
    expect(at(0)).toHaveLength(1);
    expect(toughAt(1, P)).toBe(1);
    expect(toughAt(3, P)).toBeCloseTo(1 + 2 * P.toughen);
    const later = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + P.waveMs + 100, P);
    expect(Math.max(...later.units.map((u) => u.max))).toBeCloseTo(P.units.soldier.hp * (1 + P.toughen));
    // a crowd meets sturdier units, not more of them (twice the hands, twice the health)
    expect(toughAt(1, { ...P, crowd: 4 })).toBe(2);
    expect(toughAt(1, { ...P, crowd: 3 })).toBe(1.5);
    expect(waveOf(7, 5, { ...P, crowd: 4 })).toEqual(waveOf(7, 5, P));
  });

  it('every member earns a little each wave; someone who is not here does not: their share goes to the rest', () => {
    const f = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + 100, P);
    for (const who of ['a', 'b', 'c', 'd']) expect(purseOf(f, who)).toBe(P.purse + P.trickle);
    const start = newPaths(NOW, P, 7, M);
    const gone = advance({ ...start, sides: [{ ...start.sides[0], active: ['a'] }, start.sides[1]] }, NOW + P.firstWaveMs + 100, P);
    expect(purseOf(gone, 'a')).toBe(P.purse + 2 * P.trickle);
    expect(purseOf(gone, 'b')).toBe(P.purse);
  });

  it('bringing the field up to date in one go or bit by bit gives the same field; a screen glides a unit between the steps', () => {
    let f = newPaths(NOW, P, 11, M);
    f = must(hop(advance(f, NOW + 3000, P), 'a', 1, NOW + 3000, P));
    f = must(switchWeapon(advance(f, NOW + 5200, P), 'c', NOW + 5200, P));
    f = must(sendUnits(advance(rich(f, 'b', 30), NOW + 6100, P), 'b', 'brute', NOW + 6100, P));
    const once = advance(f, NOW + 60_000, P);
    let slow = f;
    for (let t = NOW + 6100; t <= NOW + 60_000; t += 73) slow = advance(slow, t, P);
    expect(advance(slow, NOW + 60_000, P)).toEqual(once);
    expect(once.wave).toBeGreaterThan(5);
    expect(once.events.length).toBeLessThanOrEqual(16);                // (events are capped)
    const u = { pos: 0.2, v: 0.05 };
    expect(unitAt(u, NOW, NOW + 500)).toBeCloseTo(0.225);
    expect(unitAt({ pos: 0.99, v: 0.05 }, NOW, NOW + 5000)).toBe(1);
    // and the one path likewise
    const clash = newPaths(NOW, C, 11, M);
    let bit = clash;
    for (let t = NOW; t <= NOW + 40_000; t += 130) bit = advance(bit, t, C);
    expect(advance(bit, NOW + 40_000, C)).toEqual(advance(clash, NOW + 40_000, C));
  });

  it('a stored field with its empty lists gone reads whole again; moving every time on leaves the field as it was', () => {
    const f = quiet();
    const stored = { ...f, units: undefined, queue: undefined, events: undefined } as unknown as PathField;
    expect(wholePaths(stored, P)).toMatchObject({ units: [], queue: [], events: [] });
    const busyField = advance(must(hop(must(bigShot(newPaths(NOW, P, 3, M), 'b', NOW, P)), 'a', 1, NOW, P)), NOW + 4000, P);
    const moved = shiftPaths(busyField, 30_000, P);
    expect(moved).toMatchObject({ asOf: busyField.asOf + 30_000, nextWaveAt: busyField.nextWaveAt + 30_000 });
    expect(elf(moved, 'a').idleUntil).toBe(elf(busyField, 'a').idleUntil + 30_000);
    expect(elf(moved, 'b').bigAt).toBe(elf(busyField, 'b').bigAt + 30_000);
    expect(elf(moved, 'c').bigAt).toBe(0);                             // (never thrown: nothing to move)
    expect(moved.events.map((e) => e.at)).toEqual(busyField.events.map((e) => e.at + 30_000));
    expect(moved.units).toEqual(busyField.units);
    // a pause of any length: the field after it is the field there would have been
    expect(advance(shiftPaths(busyField, 30_000, P), NOW + 50_000, P)).toEqual(shiftPaths(advance(busyField, NOW + 20_000, P), 30_000, P));
  });
});

describe('the path defence: shooters', () => {
  it('everyone starts on a post of their own, spread along the path, with the first weapon', () => {
    expect(startPosts(2, P)).toEqual([2, 6]);
    expect(new Set(startPosts(8, P)).size).toBe(8);
    const f = quiet();
    expect(f.shooters.map((s) => [s.id, s.side, s.post, s.weapon, s.level])).toEqual([['a', 0, 2, 'snowball', 1], ['b', 0, 6, 'snowball', 1], ['c', 1, 2, 'snowball', 1], ['d', 1, 6, 'snowball', 1]]);
    expect(alongOf(1, P.posts[2])).toBe(P.posts[2]);                    // team B's posts from team A's tree
    expect(alongOf(0, P.posts[2])).toBeCloseTo(1 - P.posts[2]);         // team A's from the other end
  });

  it('a shooter throws by itself at the furthest-along unit in range, and at nothing out of range or walking at the other team', () => {
    const post = P.posts[2];
    const f = withUnits(quiet(), unit('lead', 0, 'soldier', post + 0.02), unit('behind', 0, 'soldier', post - 0.04), unit('far', 0, 'soldier', post + 0.2), unit('theirs', 1, 'soldier', 0.5));
    expect(aimOf(f, elf(f, 'a'), P)?.id).toBe('lead');
    const g = advance(f, NOW + 1000, P);
    expect(of(g, 'lead')!.hp).toBeCloseTo(P.units.soldier.hp - P.weapons.snowball.dps);
    expect(of(g, 'behind')!.hp).toBe(P.units.soldier.hp);
    expect(of(g, 'far')!.hp).toBe(P.units.soldier.hp);
    expect(of(g, 'theirs')!.hp).toBe(P.units.soldier.hp);
    expect(healthOf(of(g, 'lead')!)).toBeCloseTo(7 / 12);
    // it falls: the side it walked at stopped it, and its bounty is shared between the two who are here
    const done = advance(withUnits(quiet(), unit('lead', 0, 'soldier', post, P, 6)), NOW + 3000, P);
    expect(of(done, 'lead')).toBeUndefined();
    expect(done.sides[0].stopped).toBe(1);
    expect(purseOf(done, 'a')).toBeCloseTo(P.purse + P.units.soldier.bounty / 2);
    expect(purseOf(done, 'b')).toBeCloseTo(P.purse + P.units.soldier.bounty / 2);
    expect(purseOf(done, 'c')).toBe(P.purse);
    expect(done.events.some((e) => e.kind === 'died' && e.side === 0)).toBe(true);
  });

  it('a dropped member\'s share of a bounty goes to the teammates who are here', () => {
    const f0 = withUnits(quiet(), unit('lead', 0, 'soldier', P.posts[2], P, 6));
    const f = { ...f0, sides: [{ ...f0.sides[0], active: ['b'] }, f0.sides[1]] as PathField['sides'] };
    const done = advance(f, NOW + 3000, P);
    expect(purseOf(done, 'b')).toBe(P.purse + P.units.soldier.bounty);
    expect(purseOf(done, 'a')).toBe(P.purse);
  });

  it('a smaller side throws harder: the bigger side\'s size over its own', () => {
    const f = withUnits(quiet(P, [['a', 'b', 'c'], ['d', 'e', 'f', 'g']]), unit('x', 0, 'brute', 0), unit('y', 1, 'brute', 0));
    expect(f.sides.map((s) => s.power)).toEqual([4 / 3, 1]);
    expect(smallPower(4, 4, P)).toBe(1);
    expect(smallPower(3, 2, P)).toBe(1.5);
    expect(smallPower(4, 3, { evenUp: 0.5 })).toBeCloseTo(1 + 1 / 6);      // (a knob: only part of the way)
    expect(newPaths(NOW, { ...P, evenUp: 0 }, 7, [['a'], ['b', 'c']]).sides.map((s) => s.power)).toEqual([1, 1]);
    const a = put(put(put(f, 'a', { post: 0 }), 'b', { post: 7 }), 'c', { post: 6 });
    const d = ['e', 'f', 'g'].reduce((x, id, i) => put(x, id, { post: 5 + i }), put(a, 'd', { post: 0 }));
    const g = advance(d, NOW + 2000, P);                               // (each brute walks into its first post's range)
    const hurt = (id: string) => P.units.brute.hp - of(g, id)!.hp;
    expect(hurt('x')).toBeGreaterThan(0);
    expect(hurt('x') / hurt('y')).toBeCloseTo(4 / 3);
  });

  it('hop: to the next free post that way, past an occupied one; it does not throw for a second', () => {
    let f = put(quiet(), 'b', { post: 3 });
    f = withUnits(f, unit('x', 0, 'brute', P.posts[4]));
    const hopped = must(hop(f, 'a', 1, NOW, P));
    expect(elf(hopped, 'a')).toMatchObject({ post: 4, idleUntil: NOW + P.hopMs });   // (3 is b's)
    expect(hopped.events.at(-1)).toMatchObject({ kind: 'hop', who: 'a', what: '2>4' });
    expect(throwing(elf(hopped, 'a'), NOW + 500)).toBe(false);
    const during = advance(hopped, NOW + P.hopMs, P);
    expect(of(during, 'x')!.hp).toBe(P.units.brute.hp);                 // running: not throwing
    const after = advance(hopped, NOW + P.hopMs + 1000, P);
    expect(of(after, 'x')!.hp).toBeCloseTo(P.units.brute.hp - P.weapons.snowball.dps);
    // the other team's elf on the same number stands on its own team's half: it is not in the way
    expect(elf(must(hop(put(f, 'c', { post: 1 }), 'a', -1, NOW, P)), 'a').post).toBe(1);
    expect(hop(put(f, 'a', { post: 0 }), 'a', -1, NOW, P).error).toMatch(/No free post/);
    expect(hop(put(put(f, 'a', { post: 6 }), 'b', { post: 7 }), 'a', 1, NOW, P).error).toMatch(/No free post/);
    expect(hop(f, 'a', 2, NOW, P).error).toBeDefined();
    expect(hop(f, 'nobody', 1, NOW, P).error).toBeDefined();
  });

  it('switch: snowball, cannon, frost, and round again; it does not throw while it changes', () => {
    const f = withUnits(quiet(), unit('x', 0, 'brute', P.posts[2]));
    const one = must(switchWeapon(f, 'a', NOW, P));
    expect(elf(one, 'a')).toMatchObject({ weapon: 'cannon', idleUntil: NOW + P.switchMs });
    expect(of(advance(one, NOW + P.switchMs, P), 'x')!.hp).toBe(P.units.brute.hp);
    expect(of(advance(one, NOW + P.switchMs + 1000, P), 'x')!.hp).toBeCloseTo(P.units.brute.hp - P.weapons.cannon.dps);
    const two = must(switchWeapon(one, 'a', NOW + 2000, P));
    expect(elf(two, 'a').weapon).toBe('frost');
    expect(elf(must(switchWeapon(two, 'a', NOW + 4000, P)), 'a').weapon).toBe('snowball');
    expect(elf(one, 'b').weapon).toBe('snowball');                      // (only the one who pressed)
  });
  it('switch to a named launcher: straight there in one press; the one in hand or an unknown one is refused and costs nothing', () => {
    const f = quiet();
    const frost = must(switchWeapon(f, 'a', NOW, P, 'frost'));
    expect(elf(frost, 'a')).toMatchObject({ weapon: 'frost', idleUntil: NOW + P.switchMs });
    expect(switchWeapon(frost, 'a', NOW + 5000, P, 'frost').error).toBeDefined();
    expect(switchWeapon(f, 'a', NOW, P, 'snowball').error).toBeDefined();
    expect(switchWeapon(f, 'a', NOW, P, 'bazooka').error).toBeDefined();
    expect(elf(f, 'a')).toMatchObject({ weapon: 'snowball' });           // (a refusal changed nothing)
  });

  it('the cannon hurts less, and everything near its target too; the frost hurts nothing and halves the pace', () => {
    const post = P.posts[2], splash = P.weapons.cannon.splash!;
    const crowd = withUnits(put(quiet(), 'a', { weapon: 'cannon' }), unit('lead', 0, 'mouse', post), unit('near', 0, 'mouse', post - splash * 0.8), unit('apart', 0, 'mouse', post - splash * 1.8));
    const g = advance(crowd, NOW + 1000, P);
    expect(of(g, 'lead')!.hp).toBeCloseTo(P.units.mouse.hp - P.weapons.cannon.dps);
    expect(of(g, 'near')!.hp).toBeCloseTo(P.units.mouse.hp - P.weapons.cannon.dps);
    expect(of(g, 'apart')!.hp).toBe(P.units.mouse.hp);
    expect(P.weapons.cannon.dps).toBeLessThan(P.weapons.snowball.dps);
    const cold = withUnits(put(quiet(), 'a', { weapon: 'frost' }), unit('slow', 0, 'brute', post), unit('free', 0, 'brute', post + 0.3));
    const h = advance(cold, NOW + 1000, P);
    expect(of(h, 'slow')!).toMatchObject({ hp: P.units.brute.hp, v: P.units.brute.speed * 0.5 });
    expect(of(h, 'slow')!.pos).toBeCloseTo(post + P.units.brute.speed * 0.5);
    expect(of(h, 'free')!.v).toBe(P.units.brute.speed);
  });

  it('the Big One: the furthest-along unit within one and a half ranges, hurt by level, once every six seconds; with nothing there it is thrown away', () => {
    const post = P.posts[2];
    const f = withUnits(quiet(), unit('edge', 0, 'brute', post + P.range * 1.4), unit('close', 0, 'brute', post), unit('out', 0, 'brute', post + P.range * 1.7));
    expect(aimOf(f, elf(f, 'a'), P)?.id).toBe('close');                 // (its own throw does not reach the edge)
    expect(bigTarget(f, elf(f, 'a'), P)?.id).toBe('edge');
    const shot = must(bigShot(f, 'a', NOW, P));
    expect(of(shot, 'edge')!.hp).toBe(P.units.brute.hp - P.big);
    expect(of(shot, 'out')!.hp).toBe(P.units.brute.hp);
    expect(elf(shot, 'a').bigAt).toBe(NOW + P.bigMs);
    expect(bigShot(shot, 'a', NOW + P.bigMs - 100, P).error).toMatch(/charging/);
    expect(of(must(bigShot(shot, 'a', NOW + P.bigMs, P)), 'edge')!.hp).toBe(P.units.brute.hp - 2 * P.big);
    expect(of(must(bigShot(put(f, 'a', { level: 3 }), 'a', NOW, P)), 'edge')!.hp).toBe(P.units.brute.hp - 3 * P.big);
    // not in the middle of a hop
    expect(bigShot(must(hop(f, 'a', 1, NOW, P)), 'a', NOW + 200, P).error).toMatch(/Busy/);
    // a soldier falls to it: stopped, and its bounty shared
    const kill = must(bigShot(withUnits(quiet(), unit('s', 0, 'soldier', post)), 'a', NOW, P));
    expect(kill.units).toEqual([]);
    expect(kill.sides[0].stopped).toBe(1);
    expect(purseOf(kill, 'a')).toBe(P.purse + 1);
    // nothing in reach: a miss, and it charges again all the same
    const miss = must(bigShot(quiet(), 'a', NOW, P));
    expect(miss.events.at(-1)).toMatchObject({ kind: 'miss', who: 'a' });
    expect(elf(miss, 'a').bigAt).toBe(NOW + P.bigMs);
  });

  it('a level: 10 coins, then 18, from your own purse; half as hard again each time; three is the top', () => {
    const f = withUnits(rich(quiet(), 'a', 30), unit('x', 0, 'brute', P.posts[2]));
    expect(levelUp(f, 'b', NOW, P).error).toMatch(/Not enough coins/);  // (b has 4)
    expect(levelCost(elf(f, 'a'), P)).toBe(10);
    const two = must(levelUp(f, 'a', NOW, P));
    expect(elf(two, 'a').level).toBe(2);
    expect(purseOf(two, 'a')).toBe(20);
    expect(purseOf(two, 'b')).toBe(P.purse);
    expect(levelCost(elf(two, 'a'), P)).toBe(18);
    const three = must(levelUp(two, 'a', NOW, P));
    expect(purseOf(three, 'a')).toBe(2);
    expect(maxLevel(P)).toBe(3);
    expect(levelUp(rich(three, 'a', 99), 'a', NOW, P).error).toMatch(/Top level/);
    expect(three.sides[0].levels).toBe(2);
    expect([1, 2, 3].map((level) => powerOf({ level }, P))).toEqual([1, 1.5, 2]);
    expect(of(advance(three, NOW + 1000, P), 'x')!.hp).toBeCloseTo(P.units.brute.hp - 2 * P.weapons.snowball.dps);
    expect(reachOf({ level: 3, weapon: 'frost' }, P)).toBeCloseTo(2 * P.range);   // (a frost launcher reaches further instead)
    expect(reachOf({ level: 3, weapon: 'snowball' }, P)).toBe(P.range);
  });
});

describe('the path defence: paying for units', () => {
  const soon = (p: PathParams) => ({ ...rich(newPaths(NOW, p, 7, M), 'a', 20), nextWaveAt: NOW + 1000 });

  it('it comes out of the sender\'s own purse, and what cannot be paid for is refused', () => {
    const f = soon(P);
    expect(sendUnits(f, 'b', 'swarm', NOW, P).error).toMatch(/Not enough coins/);
    expect(sendUnits(f, 'a', 'reindeer', NOW, P).error).toBeDefined();
    const sent = must(sendUnits(f, 'a', 'swarm', NOW, P));
    expect(purseOf(sent, 'a')).toBe(20 - P.sends.swarm.cost);
    for (const who of ['b', 'c', 'd']) expect(purseOf(sent, who)).toBe(P.purse);
    expect(sent.queue).toEqual([{ foe: 1, send: 'swarm', by: 'a' }]);
    expect(incoming(sent, 1, P)).toEqual({ mouse: 4 });
    expect(incoming(sent, 0, P)).toEqual({});
    expect(sent.sides[0].sent).toBe(1);
    const brute = must(sendUnits(sent, 'a', 'brute', NOW, P));
    expect(purseOf(brute, 'a')).toBe(20 - P.sends.swarm.cost - P.sends.brute.cost);
    expect(incoming(brute, 1, P)).toEqual({ mouse: 4, brute: 1 });
    // a wave only takes so many paid-for groups
    let full = rich(f, 'a', 999);
    for (let i = 0; i < P.maxQueue; i++) full = must(sendUnits(full, 'a', 'swarm', NOW, P));
    expect(sendUnits(full, 'a', 'swarm', NOW, P).error).toMatch(/full/);
  });

  it('they join the sender\'s OWN wave, setting out from its own tree at the other', () => {
    const g = advance(must(sendUnits(soon(C), 'a', 'swarm', NOW, C)), NOW + 1100, C);
    const ours = g.units.filter((u) => u.foe === 1);                      // team A's toys walk at team B
    expect(ours.map((u) => u.kind)).toEqual(['soldier', 'mouse', 'mouse', 'mouse', 'mouse']);
    expect(ours.filter((u) => u.sent).map((u) => u.kind)).toEqual(['mouse', 'mouse', 'mouse', 'mouse']);
    expect(g.units.filter((u) => u.foe === 0).map((u) => u.kind)).toEqual(['soldier']);
    expect(g.queue).toEqual([]);
    expect(alongOf(1, 0)).toBe(0);                                        // team A's tree is the path's start
    expect(alongOf(0, 0)).toBe(1);                                        // and team B's toys set out from its end
  });

  it('a paid-for unit pays no bounty when it is stopped (a wave\'s unit does)', () => {
    const post = P.posts[2];
    const f = withUnits(quiet(), { ...unit('paid', 0, 'soldier', post, P, 6), sent: true });
    const done = advance(f, NOW + 4000, P);
    expect(done.sides[0].stopped).toBe(1);
    expect(purseOf(done, 'a')).toBe(P.purse);
  });
});

describe('the path defence: arriving, and toys that meet', () => {
  it('a unit that arrives takes a life (the brute three), and it is decided when a side has none', () => {
    const f = withUnits(quiet(), unit('s', 0, 'soldier', 0.99), unit('b', 1, 'brute', 0.99));
    const g = advance(f, NOW + 1000, P);
    expect(g.sides.map((s) => s.lives)).toEqual([P.lives - 1, P.lives - 3]);
    expect(g.sides.map((s) => s.leaked)).toEqual([1, 3]);
    expect(g.units).toEqual([]);
    expect(busy(g)).toBe(false);
    expect(g.events.filter((e) => e.kind === 'leak').map((e) => [e.side, e.what])).toEqual([[0, 'soldier'], [1, 'brute']]);
    expect(decided(g)).toBe(false);
    expect(decided(g, true)).toBe(true);                                // sudden death: one life apart is enough
    // the last lives: the field stops there
    const last = { ...f, sides: [{ ...f.sides[0], lives: 1 }, f.sides[1]] as PathField['sides'] };
    const over = advance(last, NOW + 60_000, P);
    expect(over.sides[0].lives).toBe(0);
    expect(decided(over)).toBe(true);
    expect(over.asOf).toBeLessThan(NOW + 2000);
    // in sudden death it stops the moment a life is taken
    const sudden = advance(withUnits(quiet(), unit('s', 0, 'soldier', 0.99)), NOW + 60_000, P, { sudden: true });
    expect(sudden.sides.map((s) => s.lives)).toEqual([P.lives - 1, P.lives]);
    expect(sudden.asOf).toBeLessThan(NOW + 2000);
  });

  it('units of opposite sides that meet bump, one against one, then step round each other and walk on', () => {
    // (both teams' elves stand back by their trees, out of this)
    const back = (g: PathField) => put(put(put(put(g, 'a', { post: 7 }), 'b', { post: 6 }), 'c', { post: 7 }), 'd', { post: 6 });
    const f = withUnits(back(quiet(C)), unit('ours', 1, 'soldier', 0.45, C), unit('theirs', 0, 'soldier', 0.45, C), unit('extra', 1, 'soldier', 0.38, C));
    // they meet about a second in (0.07 apart, closing at 0.1 a second) and stand, knocking each other about
    const met = advance(f, NOW + 1500, C);
    expect(of(met, 'ours')!.v).toBe(0);
    expect(of(met, 'theirs')!.v).toBe(0);
    expect(of(met, 'ours')!.pos + of(met, 'theirs')!.pos).toBeGreaterThan(1 - C.meleeReach - 1e-9);
    expect(of(met, 'ours')!.pos + of(met, 'theirs')!.pos).toBeLessThan(1);      // face to face: not past each other yet
    expect(of(met, 'ours')!.hp).toBeLessThan(C.units.soldier.hp);
    expect(of(met, 'ours')!.hp).toBeCloseTo(of(met, 'theirs')!.hp);
    expect(pairs(met, C).get(of(met, 'ours')!)?.id).toBe('theirs');
    expect(of(met, 'extra')!.v).toBe(C.units.soldier.speed);            // nobody free to bump it yet
    // the bump is over after `bumpMs`: both are still standing, a little hurt, and walking on past each other
    const on = advance(f, NOW + 1000 + C.bumpMs + 600, C);
    expect(of(on, 'ours')!.v).toBe(C.units.soldier.speed);
    expect(of(on, 'ours')!.hp).toBeGreaterThan(C.units.soldier.hp * 0.7);
    expect(of(on, 'ours')!.pos + of(on, 'theirs')!.pos).toBeGreaterThan(1);    // they have crossed
    expect(of(on, 'ours')!.done).toBe(true);                            // it has had its bump: no second one
    expect(of(on, 'ours')!.vs).toBeUndefined();
    // a toy bumps once: 'theirs' walks straight past the one behind ('extra'), which is never stopped or hurt
    const clear = advance(f, NOW + 5500, C);
    expect(of(clear, 'theirs')!.done).toBe(true);
    expect(of(clear, 'extra')!.done).toBeUndefined();
    expect(of(clear, 'ours')!.pos).toBeGreaterThan(0.62);
    expect(of(clear, 'theirs')!.pos).toBeGreaterThan(0.55);
    expect(of(clear, 'extra')!.hp).toBe(C.units.soldier.hp);
    expect(of(clear, 'extra')!.pos).toBeCloseTo(0.38 + C.units.soldier.speed * 5.5, 2);   // it never stood still
    // nobody was hit by an elf, and nobody fell
    expect(clear.sides.map((s) => s.stopped)).toEqual([0, 0]);
    // a brute knocks a soldier about much harder than it is knocked, and both walk on
    const uneven = advance(withUnits(back(quiet(C)), unit('brute', 1, 'brute', 0.48, C), unit('soldier', 0, 'soldier', 0.48, C)), NOW + 4000, C);
    const lostS = 1 - of(uneven, 'soldier')!.hp / C.units.soldier.hp, lostB = 1 - of(uneven, 'brute')!.hp / C.units.brute.hp;
    expect(lostS).toBeGreaterThan(lostB * 4);
    expect(of(uneven, 'brute')!.v).toBe(C.units.brute.speed);
    expect(of(uneven, 'soldier')!.v).toBe(C.units.soldier.speed);
    // a toy on its last legs falls in the bump, and the one that bumped it walks on at once
    const weak = advance(withUnits(back(quiet(C)), unit('brute', 1, 'brute', 0.48, C), unit('soldier', 0, 'soldier', 0.48, C, 1)), NOW + 1500, C);
    expect(of(weak, 'soldier')).toBeUndefined();
    expect(of(weak, 'brute')!.v).toBe(C.units.brute.speed);
    // a paused game: the bump lasts as long as it would have
    expect(of(shiftPaths(met, 5000, C), 'ours')!.until).toBe(of(met, 'ours')!.until! + 5000);
  });

  it('a team\'s posts are on its own half, and the first reaches the middle where the waves meet', () => {
    expect(C.posts).toHaveLength(8);
    for (const q of C.posts) expect(q).toBeGreaterThan(0.5);
    expect(C.posts[0] - C.range).toBeLessThan(0.5 - C.meleeReach / 2);
    expect(alongOf(0, C.posts[0])).toBeCloseTo(1 - C.posts[0]);         // team A's are near the path's start (its tree)
    expect(alongOf(1, C.posts[0])).toBe(C.posts[0]);
  });
});

const CS: PathParams = { ...C, street: STREET_RULE };
describe('the street can be fought over (a rule a table may switch on)', () => {
  it('the game does not play it: units pass each other and take lives at the bases', () => {
    expect(C.street).toBeUndefined();
    expect(streetWinner({ reach: [0.9, 0.1] }, C)).toBeNull();
    expect(C.evenUp).toBe(1);                                            // (and a smaller team gets the whole of its boost)
    let f: PathField = { ...withUnits(newPaths(NOW, C, 7, M), unit('x', 0, 'soldier', 0.3, C), unit('y', 1, 'soldier', 0.05, C)), shooters: [], wave: 1, nextWaveAt: NOW + 1000 };
    f = advance(f, NOW + 1200, C);
    expect(f.sides.map((s) => s.lives)).toEqual([C.lives, C.lives]);
    expect(f.events.some((e) => e.kind === 'street')).toBe(false);
  });
  /** A field with nobody throwing (so only what walks decides), whose next wave is `ms` away. */
  const street = (ms = 3000): PathField => ({ ...newPaths(NOW, CS, 7, M), shooters: [], wave: 1, nextWaveAt: NOW + ms });
  it('when a wave ends, the side whose units got further down the street takes a life from the other', () => {
    // side 1's unit (walking at side 0) is far ahead of side 0's (walking at side 1), and they are nowhere near meeting
    let f = withUnits(street(), unit('x', 0, 'soldier', 0.2, CS), unit('y', 1, 'soldier', 0.05, CS));
    f = advance(f, NOW + 2900, CS);
    expect(f.reach[0]).toBeGreaterThan(f.reach[1] + CS.street!);
    expect(streetWinner(f, CS)).toBe(1);
    expect(f.sides.map((s) => s.lives)).toEqual([CS.lives, CS.lives]);        // nothing until the wave is over
    f = advance(f, NOW + 3100, CS);
    expect(f.sides.map((s) => s.lives)).toEqual([CS.lives - 1, CS.lives]);
    expect(f.sides[1].streets).toBe(1);
    expect(f.events.filter((e) => e.kind === 'street')).toMatchObject([{ side: 0 }]);
    // the count starts again from where the units still walking have got to
    expect(f.reach[0]).toBeCloseTo(of(f, 'x')!.pos, 1);
  });
  it('level with each other (within the margin) nobody takes it, and it is decided once a wave, not every step', () => {
    let f = withUnits(street(), unit('x', 0, 'soldier', 0.2, CS), unit('y', 1, 'soldier', 0.2 + CS.street! / 2, CS));
    expect(streetWinner({ reach: [0.2, 0.2 + CS.street! / 2] }, CS)).toBeNull();
    f = advance(f, NOW + 3100, CS);
    expect(f.sides.map((s) => s.lives)).toEqual([CS.lives, CS.lives]);
    expect(f.events.some((e) => e.kind === 'street')).toBe(false);
    let g = withUnits(street(), unit('x', 0, 'soldier', 0.3, CS), unit('y', 1, 'soldier', 0.05, CS));
    g = advance(g, NOW + 3100 + CS.waveMs - 200, CS);                          // a whole further wave has nearly gone by
    expect(g.sides[0].lives).toBe(CS.lives - 1);                              // one life, for the one wave that ended
  });
  it('the very first wave has no street to take, and without the rule no wave has one', () => {
    const first = advance({ ...newPaths(NOW, CS, 7, M), shooters: [] }, NOW + CS.firstWaveMs + 100, CS);
    expect(first.wave).toBe(1);
    expect(first.sides.map((s) => s.lives)).toEqual([CS.lives, CS.lives]);
    expect(P.street).toBeUndefined();
    expect(streetWinner({ reach: [0.9, 0.1] }, P)).toBeNull();
    let f: PathField = { ...withUnits(quiet(), unit('x', 0, 'soldier', 0.5), unit('y', 1, 'soldier', 0.1)), shooters: [], wave: 1, nextWaveAt: NOW + 1000 };
    f = advance(f, NOW + 1200, P);
    expect(f.sides.map((s) => s.lives)).toEqual([P.lives, P.lives]);
  });
  it('a stored field with no reach in it is read as nobody having got anywhere, and a pause moves nothing', () => {
    const f = newPaths(NOW, CS, 7, M);
    const stored = { ...f, reach: undefined } as unknown as PathField;
    expect(advance(stored, NOW + 100, CS).reach).toEqual([0, 0]);
  });
});

describe('the path with a fork', () => {
  // a fork in either half (the same from either end); side 1's posts 2 to 5 are beside it, by turns on each branch
  const F: PathParams = { ...C, forks: [{ from: 0.1, to: 0.35 }, { from: 0.65, to: 0.9 }], postLanes: [0, 0, 0, 1, 0, 1, 0, 0] };
  const lanes = (id: string, k: number) => unitLane(7, id, k);
  /** A unit id that takes branch `lane` at fork `k` (the seed is 7). */
  const idOn = (k: number, lane: number, from = 1) => { for (let n = from; n < 400; n++) if (lanes(`u${n}`, k) === lane) return `u${n}`; throw new Error('none'); };

  it('where the path forks, each unit takes one branch or the other by chance: the same every time, and about half each way', () => {
    expect(forkAt(F, 0.5)).toBe(-1);
    expect(forkAt(F, 0.7)).toBe(1);
    expect(forkAt(C, 0.7)).toBe(-1);                                    // no forks: the path is one all the way
    expect(alongOf(0, 0.8)).toBeCloseTo(0.2);                           // a unit 0.8 of the way at side 0 is 0.2 along the path
    const ones = Array.from({ length: 200 }, (_, n) => lanes(`u${n + 1}`, 1)).filter(Boolean).length;
    expect(ones).toBeGreaterThan(70); expect(ones).toBeLessThan(130);
    expect(lanes('u5', 1)).toBe(lanes('u5', 1));
    const u = unit(idOn(1, 1), 1, 'soldier', 0.7, F);
    expect(branchOf({ seed: 7 }, u, F)).toBe(3);                        // fork 1, branch 1
    expect(branchOf({ seed: 7 }, { ...u, pos: 0.5 }, F)).toBe(-1);      // before the fork: the path is one
    expect(postBranch(1, 3, F)).toBe(3);                                // post 3 (at 0.72) is beside branch 1
    expect(postBranch(1, 2, F)).toBe(2);
    expect(postBranch(1, 0, F)).toBe(-1);                               // post 0 (at 0.57) is where the path is one
    expect(postBranch(0, 3, F)).toBe(1);                                // team A's post 3 is beside the other fork, same branch
    expect(together(-1, 3) && together(3, 3) && !together(2, 3)).toBe(true);
  });

  it('an elf beside one branch reaches only that branch; one where the path is one reaches both', () => {
    const near = unit(idOn(1, 1), 1, 'soldier', 0.72, F), other = unit(idOn(1, 0), 1, 'soldier', 0.73, F);
    const f = withUnits(put(put(quiet(F), 'c', { post: 3 }), 'd', { post: 2 }), near, other);
    expect(targetsOf(f, elf(f, 'c'), F).map((u) => u.id)).toEqual([near.id]);      // post 3, branch 1
    expect(targetsOf(f, elf(f, 'd'), F).map((u) => u.id)).toEqual([other.id]);     // post 2, branch 0 (the nearer toy is on the other)
    expect(bigTarget(f, elf(f, 'c'), F)?.id).toBe(near.id);
    // by the fork's end (post 0 at 0.57 reaches to 0.67): both branches
    const a = unit(idOn(1, 1), 1, 'soldier', 0.66, F), b = unit(idOn(1, 0), 1, 'soldier', 0.655, F);
    const g = withUnits(put(put(quiet(F), 'c', { post: 0 }), 'd', { post: 7 }), a, b);
    expect(targetsOf(g, elf(g, 'c'), F).map((u) => u.id).sort()).toEqual([a.id, b.id].sort());
    // a cannon's blast does not cross to the other branch, and frost slows only its own
    const cannon = advance(put(f, 'c', { weapon: 'cannon' }), NOW + 1000, F);
    expect(of(cannon, near.id)!.hp).toBeLessThan(F.units.soldier.hp);
    const alone = advance(withUnits(put(put(quiet(F), 'c', { post: 3, weapon: 'cannon' }), 'd', { post: 7 }), near, other), NOW + 1000, F);
    expect(of(alone, other.id)!.hp).toBe(F.units.soldier.hp);
    const frost = advance(withUnits(put(put(quiet(F), 'c', { post: 3, weapon: 'frost' }), 'd', { post: 7 }), near, other), NOW + 500, F);
    expect(of(frost, near.id)!.v).toBeCloseTo(F.units.soldier.speed * 0.5);
    expect(of(frost, other.id)!.v).toBe(F.units.soldier.speed);
  });

  it('toys on different branches walk past without meeting; on the same branch they bump', () => {
    const back = (g: PathField) => put(put(put(put(g, 'a', { post: 0 }), 'b', { post: 1 }), 'c', { post: 0 }), 'd', { post: 1 });
    // both in fork 1 (0.65 to 0.9 along): 'ours' walks at side 1 from 0.74, the other at side 0 from 0.76 along (0.24 on its own line)
    const ours1 = idOn(1, 1), theirs0 = idOn(1, 0, 50), theirs1 = idOn(1, 1, 50);
    const apart = advance(withUnits(back(quiet(F)), unit(ours1, 1, 'soldier', 0.74, F), unit(theirs0, 0, 'soldier', 0.24, F)), NOW + 1500, F);
    expect(of(apart, ours1)!.vs).toBeUndefined();
    expect(of(apart, ours1)!.hp).toBe(F.units.soldier.hp);
    expect(of(apart, ours1)!.v).toBe(F.units.soldier.speed);
    const same = advance(withUnits(back(quiet(F)), unit(ours1, 1, 'soldier', 0.74, F), unit(theirs1, 0, 'soldier', 0.24, F)), NOW + 800, F);
    expect(of(same, ours1)!.vs).toBe(theirs1);
    expect(of(same, ours1)!.hp).toBeLessThan(F.units.soldier.hp);
  });
});

describe('a wave gets through a wave', () => {
  it('three against three: each toy bumps once, the bumps happen one after another along the path, and all six are through in a few seconds', () => {
    const back = (g: PathField) => put(put(put(put(g, 'a', { post: 7 }), 'b', { post: 6 }), 'c', { post: 7 }), 'd', { post: 6 });
    const wave = (foe: number, tag: string) => [0, 1, 2].map((i) => unit(`${tag}${i}`, foe, 'soldier', 0.47 - i * C.units.soldier.gap, C));
    const f = withUnits(back(quiet(C)), ...wave(1, 'r'), ...wave(0, 'g'));
    let most = 0;
    for (let t = 100; t <= 6000; t += 100) { const g = advance(f, NOW + t, C); most = Math.max(most, g.units.filter((u) => u.vs).length); }
    expect(most).toBeLessThanOrEqual(4);                                // never all six stopped at once
    const end = advance(f, NOW + 6000, C);                              // (before any of them is in reach of an elf)
    expect(end.units).toHaveLength(6);
    for (const u of end.units) { expect(u.done, u.id).toBe(true); expect(u.vs, u.id).toBeUndefined(); expect(u.v, u.id).toBe(C.units.soldier.speed); }
    // each lost one bump's worth of time, no more: the front ones are where they would be less 0.9 s of walking
    expect(of(end, 'r0')!.pos).toBeCloseTo(0.47 + C.units.soldier.speed * (6 - C.bumpMs / 1000), 1);
    expect(of(end, 'r2')!.pos).toBeGreaterThan(0.47 - 2 * C.units.soldier.gap + C.units.soldier.speed * (6 - C.bumpMs / 1000) - 0.01);
  });
});
