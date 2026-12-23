// The path defence (engines/paths.ts): waves from a seed, the same at both sides; runners who throw by themselves at the
// furthest-along unit in range; three weapons; a charge filled by stopping units and by losing lives, spent on the Big One
// or on a unit of one's own; a smaller side hits harder; opposing units bump, then pass; and the same field however the
// clock is stepped.
import { describe, expect, it } from 'vitest';
import { NOW } from '../../testkit';
import { advance, aimOf, alongOf, bigShot, bigTargets, branchOf, busy, charged, chargeOf, CLASH_PATHS as C, CROWDED, decided, defenderArt, DEFENDERS, directRunner, forkAt, fullOf, healthOf, newPaths, pairs, runnerBranch, sendUnit, shiftPaths, smallPower, startPlaces, stunned, switchWeapon, targetsOf, throwing, together, toughAt, unitAt, walkRunner, unitLane, waveOf, wholePaths } from './paths';
import type { Did, PathField, PathParams, PathUnit } from './paths';

const P = C;
/** Eight places along the whole of a side's line, for a test that wants its runners well apart. */
const AT = Array.from({ length: 8 }, (_, k) => Math.round((0.12 + 0.11 * k) * 1000) / 1000);
const M: [string[], string[]] = [['a', 'b'], ['c', 'd']];
const must = (d: Did): PathField => { if (!d.field) throw new Error(d.error); return d.field; };
const put = (f: PathField, who: string, patch: Record<string, unknown>): PathField => ({ ...f, shooters: f.shooters.map((s) => (s.id === who ? { ...s, ...patch } : s)) });
/** A field no wave walks onto, its runners at places 2 and 6 of `AT`: only what a test puts on the path. */
const quiet = (p: PathParams = P, members = M): PathField => {
  const f = { ...newPaths(NOW, p, 7, members), nextWaveAt: NOW + 1e9 };
  return { ...f, shooters: f.shooters.map((s) => ({ ...s, pos: AT[members[s.side].indexOf(s.id) ? 6 : 2] })) };
};
const unit = (id: string, foe: number, kind: string, pos: number, p: PathParams = P, hp = p.units[kind].hp): PathUnit => ({ id, foe, kind, pos, hp, max: p.units[kind].hp, v: p.units[kind].speed });
const withUnits = (f: PathField, ...units: PathUnit[]): PathField => ({ ...f, units });
const of = (f: PathField, id: string) => f.units.find((u) => u.id === id);
const elf = (f: PathField, id: string) => f.shooters.find((s) => s.id === id)!;
const full = (f: PathField, ...who: string[]) => who.reduce((x, id) => put(x, id, { charge: fullOf(P) }), f);

describe('the path defence: waves', () => {
  it('a wave follows from the seed alone, is the same at both sides, and each is sturdier than the last', () => {
    expect(waveOf(7, 1, P).filter((k) => k === 'soldier')).toHaveLength(2);
    expect(waveOf(7, 5, P)).toEqual(waveOf(7, 5, P));
    expect(waveOf(7, 4, P)).toContain('brute');                       // every fourth wave
    expect(waveOf(7, 3, P)).not.toContain('brute');
    expect(waveOf(7, 12, P).filter((k) => k === 'soldier').length).toBeGreaterThan(2);   // and more of them as it goes on
    const mice = Array.from({ length: 40 }, (_, i) => waveOf(7, i + 1, P)).filter((w) => w.includes('mouse')).length;
    expect(mice).toBeGreaterThan(8); expect(mice).toBeLessThan(32);   // mice in some waves, by the seed
    const f = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + 100, P);
    expect(f).toMatchObject({ wave: 1, nextWaveAt: NOW + P.firstWaveMs + P.waveMs });
    const at = (foe: number) => f.units.filter((u) => u.foe === foe).map((u) => [u.kind, u.pos, u.hp]);
    expect(at(0)).toEqual(at(1));
    expect(at(0)).toHaveLength(waveOf(7, 1, P).length);
    expect(toughAt(1, P)).toBe(1);
    expect(toughAt(3, P)).toBeCloseTo(1 + 2 * P.toughen);
    // a crowd meets sturdier units, not more of them (twice the hands, not quite twice the health), and its charge fills as much more slowly
    expect(toughAt(1, { ...P, crowd: 4 })).toBeCloseTo(2 ** CROWDED);
    expect(fullOf({ ...P, crowd: 4 })).toBe(2 * fullOf(P));
    expect(waveOf(7, 5, { ...P, crowd: 4 })).toEqual(waveOf(7, 5, P));
  });

  it('bringing the field up to date in one go or bit by bit gives the same field; a screen glides a unit between the steps', () => {
    let f = full(newPaths(NOW, P, 11, M), 'a', 'b', 'c');
    f = must(switchWeapon(advance(f, NOW + 5200, P), 'c', NOW + 5200, P, 'frost'));
    f = must(sendUnit(advance(f, NOW + 6100, P), 'b', NOW + 6100, P));
    f = { ...f, shooters: f.shooters.map((s) => (s.id === 'a' ? directRunner(s, P, 0.3, 0) : s)) };
    const once = advance(f, NOW + 60_000, P);
    let slow = f;
    for (let t = NOW + 6100; t <= NOW + 60_000; t += 73) slow = advance(slow, t, P);
    expect(advance(slow, NOW + 60_000, P)).toEqual(once);
    expect(once.wave).toBeGreaterThan(5);
    expect(once.events.length).toBeLessThanOrEqual(24);                // (events are capped)
    expect(unitAt({ pos: 0.2, v: 0.05 }, NOW, NOW + 500)).toBeCloseTo(0.225);
    expect(unitAt({ pos: 0.99, v: 0.05 }, NOW, NOW + 5000)).toBe(1);
  });

  it('a stored field with its empty lists gone reads whole again; moving every time on leaves the field as it was', () => {
    const stored = { ...quiet(), units: undefined, events: undefined } as unknown as PathField;
    expect(wholePaths(stored, P)).toMatchObject({ units: [], events: [] });
    const was = must(bigShot(must(switchWeapon(withUnits(full(quiet(), 'b'), unit('x', 0, 'brute', AT[6])), 'a', NOW, P, 'cannon')), 'b', NOW, P));
    const moved = shiftPaths(was, 30_000, P);
    expect(moved).toMatchObject({ asOf: was.asOf + 30_000, nextWaveAt: was.nextWaveAt + 30_000 });
    expect(elf(moved, 'a').idleUntil).toBe(elf(was, 'a').idleUntil + 30_000);
    expect(of(moved, 'x')!.stun).toBe(of(was, 'x')!.stun! + 30_000);
    expect(moved.events.map((e) => e.at)).toEqual(was.events.map((e) => e.at + 30_000));
    // a pause of any length: the field after it is the field there would have been
    expect(advance(moved, NOW + 50_000, P)).toEqual(shiftPaths(advance(was, NOW + 20_000, P), 30_000, P));
  });
});

describe('the path defence: runners', () => {
  it('everyone starts at a place of their own on their own half, each a different defender, with the first weapon and no charge', () => {
    expect(new Set(startPlaces(4, P)).size).toBe(4);
    for (const q of startPlaces(4, P)) expect(q).toBeGreaterThan(0.5);
    const f = newPaths(NOW, P, 7, M);
    expect(f.shooters.map((s) => [s.id, s.side, s.weapon, s.charge])).toEqual([['a', 0, 'snowball', 0], ['b', 0, 'snowball', 0], ['c', 1, 'snowball', 0], ['d', 1, 'snowball', 0]]);
    expect(elf(f, 'a').character).not.toBe(elf(f, 'b').character);
    expect(alongOf(1, 0.7)).toBe(0.7);
    expect(alongOf(0, 0.7)).toBeCloseTo(0.3);
    for (const k of DEFENDERS) expect(defenderArt(k, 0)).not.toBe(defenderArt(k, 1));
  });

  it('a runner goes no nearer the other base than the front, however far they are sent, and can always come back', () => {
    const f = quiet(), s = directRunner(elf(f, 'a'), P, 0, 0);
    expect(s.goal).toBe(P.front);
    walkRunner(s, P, 60_000);
    expect(s.pos).toBe(P.front);
    const home = directRunner(s, P, 0.95, 0);
    walkRunner(home, P, 60_000);
    expect(home.pos).toBe(0.95);
    expect(directRunner(s, { ...P, front: undefined }, 0, 0).goal).toBe(0);
  });
  it('a runner throws by itself at the furthest-along unit in range, and at nothing out of range or walking at the other team', () => {
    const at = AT[2];
    const f = withUnits(quiet(), unit('lead', 0, 'soldier', at + 0.02), unit('behind', 0, 'soldier', at - 0.04), unit('far', 0, 'soldier', at + 0.2), unit('theirs', 1, 'soldier', 0.5));
    expect(aimOf(f, elf(f, 'a'), P)?.id).toBe('lead');
    const g = advance(f, NOW + 1000, P);
    expect(of(g, 'lead')!.hp).toBeCloseTo(P.units.soldier.hp - P.weapons.snowball.dps);
    for (const id of ['behind', 'far', 'theirs']) expect(of(g, id)!.hp, id).toBe(P.units.soldier.hp);
    expect(healthOf(of(g, 'lead')!)).toBeCloseTo((P.units.soldier.hp - P.weapons.snowball.dps) / P.units.soldier.hp);
    const done = advance(withUnits(quiet(), unit('lead', 0, 'soldier', at, P, 6)), NOW + 3000, P);
    expect(of(done, 'lead')).toBeUndefined();
    expect(done.sides[0].stopped).toBe(1);
    expect(done.events.some((e) => e.kind === 'died' && e.side === 0)).toBe(true);
  });

  it('a smaller side throws harder: the bigger side\'s size over its own', () => {
    const f = quiet(P, [['a', 'b', 'c'], ['d', 'e', 'f', 'g']]);
    expect(f.sides.map((s) => s.power)).toEqual([4 / 3, 1]);
    expect(smallPower(4, 4, P)).toBe(1);
    expect(smallPower(4, 3, { evenUp: 0.5 })).toBeCloseTo(1 + 1 / 6);      // (a knob: only part of the way)
    const away = { pos: 0.95 };
    const g = advance(withUnits(['b', 'c', 'e', 'f', 'g'].reduce((x, id) => put(x, id, away), f), unit('x', 0, 'brute', AT[2]), unit('y', 1, 'brute', AT[2])), NOW + 2000, P);
    const hurt = (id: string) => P.units.brute.hp - of(g, id)!.hp;
    expect(hurt('x') / hurt('y')).toBeCloseTo(4 / 3);
  });

  it('switch: straight to the one named, not throwing for under half a second; the one in hand or an unknown one is refused', () => {
    const f = withUnits(quiet(), unit('x', 0, 'brute', AT[2]));
    const one = must(switchWeapon(f, 'a', NOW, P, 'cannon'));
    expect(P.switchMs).toBeLessThanOrEqual(500);
    expect(elf(one, 'a')).toMatchObject({ weapon: 'cannon', idleUntil: NOW + P.switchMs });
    expect(throwing(elf(one, 'a'), NOW + P.switchMs)).toBe(false);
    expect(of(advance(one, NOW + P.switchMs, P), 'x')!.hp).toBe(P.units.brute.hp);
    expect(of(advance(one, NOW + P.switchMs + 1000, P), 'x')!.hp).toBeCloseTo(P.units.brute.hp - P.weapons.cannon.dps);
    for (const to of ['snowball', 'bazooka']) expect(switchWeapon(f, 'a', NOW, P, to).error).toBeDefined();
  });

  it('the cannon hurts less, and everything near its target too', () => {
    const at = AT[2], splash = P.weapons.cannon.splash!;
    const g = advance(withUnits(put(quiet(), 'a', { weapon: 'cannon' }), unit('lead', 0, 'mouse', at), unit('near', 0, 'mouse', at - splash * 0.8), unit('apart', 0, 'mouse', at - splash * 1.8)), NOW + 1000, P);
    for (const id of ['lead', 'near']) expect(of(g, id)!.hp, id).toBeCloseTo(P.units.mouse.hp - P.weapons.cannon.dps);
    expect(of(g, 'apart')!.hp).toBe(P.units.mouse.hp);
    expect(P.weapons.cannon.dps).toBeLessThan(P.weapons.snowball.dps);
  });

  it('the frost halves the pace of everything in range and makes a teammate\'s throws hurt more', () => {
    const at = AT[2], f = withUnits(put(quiet(), 'a', { weapon: 'frost' }), unit('slow', 0, 'brute', at), unit('free', 0, 'brute', at + 0.3));
    const h = advance(f, NOW + 1000, P);
    expect(of(h, 'slow')!).toMatchObject({ v: P.units.brute.speed * P.weapons.frost.slow!, cold: true });
    expect(of(h, 'free')!.v).toBe(P.units.brute.speed);
    expect(of(h, 'free')!.cold).toBeUndefined();
    const both = advance(put(f, 'b', { pos: at }), NOW + 1000, P);
    expect(P.weapons.frost.chill!).toBeGreaterThan(1);
    expect(of(both, 'slow')!.hp).toBeCloseTo(P.units.brute.hp - P.weapons.snowball.dps * P.weapons.frost.chill!);
  });
});

describe('the path defence: the charge', () => {
  it('stopping a unit charges the whole side that stopped it, and so does losing a life; it never goes past full', () => {
    const f = advance(withUnits(quiet(), unit('s', 0, 'soldier', AT[2], P, 1)), NOW + 500, P);
    for (const who of ['a', 'b']) expect(elf(f, who).charge).toBeCloseTo(P.units.soldier.charge);
    for (const who of ['c', 'd']) expect(elf(f, who).charge).toBe(0);
    const lost = advance(withUnits(quiet(), unit('s', 1, 'soldier', 0.999)), NOW + 500, P);
    expect(elf(lost, 'c').charge).toBeCloseTo(P.comeback);
    const top = advance(withUnits(full(quiet(), 'a'), unit('s', 0, 'soldier', AT[2], P, 1)), NOW + 500, P);
    expect(chargeOf(elf(top, 'a'), P)).toBe(1);
    expect(charged(elf(top, 'a'), P)).toBe(true);
    expect(charged(elf(top, 'b'), P)).toBe(false);
  });

  it('the Big One hurts and stuns everything near, once a charge; with nothing near it is refused and the charge is kept', () => {
    const at = AT[2], f = withUnits(full(quiet(), 'a'), unit('x', 0, 'brute', at), unit('y', 0, 'brute', at + P.range * 1.1), unit('out', 0, 'brute', at + P.range * 1.5));
    expect(bigTargets(f, elf(f, 'a'), P).map((u) => u.id).sort()).toEqual(['x', 'y']);
    const g = must(bigShot(f, 'a', NOW, P));
    for (const id of ['x', 'y']) { expect(of(g, id)!.hp, id).toBe(P.units.brute.hp - P.big); expect(stunned(of(g, id)!, NOW + P.stunMs - 1), id).toBe(true); }
    expect(of(g, 'out')!.hp).toBe(P.units.brute.hp);
    expect(elf(g, 'a').charge).toBe(0);
    expect(bigShot(g, 'a', NOW, P).error).toMatch(/charging/);
    expect(g.events.at(-1)).toMatchObject({ kind: 'big', who: 'a' });
    // stunned: it stands until the stars are gone, then walks on
    expect(of(advance(g, NOW + P.stunMs - 200, P), 'x')!.pos).toBe(at);
    const on = of(advance(g, NOW + P.stunMs + 1000, P), 'x')!;
    expect(on.pos).toBeGreaterThan(at); expect(on.stun).toBeUndefined();
    const none = full(quiet(), 'a');
    expect(bigShot(none, 'a', NOW, P).error).toMatch(/No toys near/);
    expect(charged(elf(none, 'a'), P)).toBe(true);
  });

  it('a teammate\'s Big One on toys still stunned hits three times as hard and says so; one\'s own second does not, nor one too late', () => {
    const at = AT[2], f = withUnits(put(full(quiet(), 'a', 'b'), 'b', { pos: at }), unit('x', 0, 'brute', at, P, 500));
    const one = must(bigShot(f, 'a', NOW, P)), two = must(bigShot(one, 'b', NOW + 500, P));
    expect(of(one, 'x')!.hp - of(two, 'x')!.hp).toBeCloseTo(P.big * P.pair);
    expect(P.pair).toBe(3);
    expect(two.events.at(-1)).toMatchObject({ kind: 'big', who: 'b', pair: true });
    expect(two.sides[0]).toMatchObject({ bigs: 2, pairs: 1 });
    const again = must(bigShot(full(one, 'a'), 'a', NOW + 500, P));
    expect(of(one, 'x')!.hp - of(again, 'x')!.hp).toBeCloseTo(P.big);
    const late = must(bigShot(one, 'b', NOW + P.stunMs + 1, P));
    expect(late.events.at(-1)!.pair).toBeUndefined();
  });

  it('a bear sent sets out at the other side at once, sturdier and quicker than a wave\'s; stopping it charges nobody', () => {
    expect(sendUnit(quiet(), 'a', NOW, P).error).toMatch(/charging/);
    const f = must(sendUnit(full(quiet(), 'a'), 'a', NOW, P));
    expect(f.units).toHaveLength(1);
    expect(f.units[0]).toMatchObject({ foe: 1, kind: 'brute', by: 'a', pos: 0 });
    expect(f.units[0].max).toBeCloseTo(P.units.brute.hp * P.send.tough);
    expect(of(advance(f, NOW + 1000, P), f.units[0].id)!.pos).toBeCloseTo(P.units.brute.speed * P.send.quick);
    expect(elf(f, 'a').charge).toBe(0);
    expect(f.sides[0].sent).toBe(1);
    const stopped = advance({ ...f, units: [{ ...f.units[0], pos: AT[2], hp: 1 }] }, NOW + 1000, P);
    expect(stopped.sides[1].stopped).toBe(1);
    expect(elf(stopped, 'c').charge).toBe(0);
  });
});

describe('the path defence: arriving, and toys that meet', () => {
  it('a unit that arrives takes a life (the brute two), and it is decided when a side has none', () => {
    const f = withUnits(quiet(), unit('s', 0, 'soldier', 0.99), unit('b', 1, 'brute', 0.99));
    const g = advance(f, NOW + 1000, P);
    expect(g.sides.map((s) => s.lives)).toEqual([P.lives - 1, P.lives - 2]);
    expect(g.sides.map((s) => s.leaked)).toEqual([1, 2]);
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
    const back = (g: PathField) => put(put(put(put(g, 'a', { pos: 0.92 }), 'b', { pos: 0.87 }), 'c', { pos: 0.92 }), 'd', { pos: 0.87 });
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

});

describe('the path with a fork', () => {
  // a fork in either half (the same from either end); a runner on it is on one branch or the other (`lane`)
  const F: PathParams = { ...C, forks: [{ from: 0.1, to: 0.35 }, { from: 0.65, to: 0.9 }] };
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
    const f = quiet(F);
    expect(runnerBranch({ ...elf(f, 'c'), pos: 0.72, lane: 1 }, F)).toBe(3);
    expect(runnerBranch({ ...elf(f, 'c'), pos: 0.57, lane: 1 }, F)).toBe(-1);
    expect(runnerBranch({ ...elf(f, 'a'), pos: 0.72, lane: 1 }, F)).toBe(1);        // (the other side's line runs the other way)
    expect(together(-1, 3) && together(3, 3) && !together(2, 3)).toBe(true);
  });

  it('an elf beside one branch reaches only that branch; one where the path is one reaches both', () => {
    const near = unit(idOn(1, 1), 1, 'soldier', 0.72, F), other = unit(idOn(1, 0), 1, 'soldier', 0.73, F);
    const f = withUnits(put(put(quiet(F), 'c', { pos: 0.72, lane: 1 }), 'd', { pos: 0.67 }), near, other);
    expect(targetsOf(f, elf(f, 'c'), F).map((u) => u.id)).toEqual([near.id]);      // post 3, branch 1
    expect(targetsOf(f, elf(f, 'd'), F).map((u) => u.id)).toEqual([other.id]);     // post 2, branch 0 (the nearer toy is on the other)
    expect(bigTargets(f, elf(f, 'c'), F).map((u) => u.id)).toEqual([near.id]);
    // by the fork's end (post 0 at 0.57 reaches to 0.67): both branches
    const a = unit(idOn(1, 1), 1, 'soldier', 0.66, F), b = unit(idOn(1, 0), 1, 'soldier', 0.655, F);
    const g = withUnits(put(put(quiet(F), 'c', { pos: 0.57 }), 'd', { pos: 0.92 }), a, b);
    expect(targetsOf(g, elf(g, 'c'), F).map((u) => u.id).sort()).toEqual([a.id, b.id].sort());
    // a cannon's blast does not cross to the other branch, and frost slows only its own
    const cannon = advance(put(f, 'c', { weapon: 'cannon' }), NOW + 1000, F);
    expect(of(cannon, near.id)!.hp).toBeLessThan(F.units.soldier.hp);
    const alone = advance(withUnits(put(put(quiet(F), 'c', { pos: 0.72, lane: 1, weapon: 'cannon' }), 'd', { pos: 0.92 }), near, other), NOW + 1000, F);
    expect(of(alone, other.id)!.hp).toBe(F.units.soldier.hp);
    const frost = advance(withUnits(put(put(quiet(F), 'c', { pos: 0.72, lane: 1, weapon: 'frost' }), 'd', { pos: 0.92 }), near, other), NOW + 500, F);
    expect(of(frost, near.id)!.v).toBeCloseTo(F.units.soldier.speed * 0.5);
    expect(of(frost, other.id)!.v).toBe(F.units.soldier.speed);
  });

  it('toys on different branches walk past without meeting; on the same branch they bump', () => {
    const back = (g: PathField) => put(put(put(put(g, 'a', { pos: 0.57 }), 'b', { pos: 0.62 }), 'c', { pos: 0.57 }), 'd', { pos: 0.62 });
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
    const back = (g: PathField) => put(put(put(put(g, 'a', { pos: 0.92 }), 'b', { pos: 0.87 }), 'c', { pos: 0.92 }), 'd', { pos: 0.87 });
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
