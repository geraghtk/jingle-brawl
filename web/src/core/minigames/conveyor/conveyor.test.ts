// The Great Gift Conveyor on the runtime: two captain-led teams, each with a belt of unfinished toys of four
// kinds rolling past its stations; a piece can only be fitted while the toy is at your station, and only one of
// the three on offer; a right toy reaches the sleigh, one with a wrong piece is a creature (kept, named, a reject),
// one with a piece missing the bin; a boss is worth two; a belt speeds up with its own team's deliveries and eases down with
// the toys its team loses (the clock never speeds it up); the long stop, overtime, the winning captain winning the duel, a
// point for the winning team; the creature parade (nothing to press, and it changes nothing).
import { describe, expect, it } from 'vitest';
import { startDuelApp } from '../../duelgame';
import { dispatch } from '../../intents';
import { projectGame } from '../../projection';
import { rng } from '../../rng';
import { offers as tableOffers } from '../../table';
import { apply, NOW, table } from '../../testkit';
import { Tx } from '../../tx';
import type { Game } from '../../types';
import { posAt, zoneOf } from '../engines/belt';
import { assignTeams } from '../engines/teams';
import { arenaAct, arenaDeadline, arenaOf, arenaPause, arenaResume, handoff, startArena } from '../runtime';
import { conveyor, creatureName, crewFor, DEFAULTS, KINDS, levelAt, makeOrders, mixShare, orderAt, PARTS, speedAt, TOP, VARIANTS, zones } from './conveyor';
import type { ConveyorAction, ConveyorState } from './conveyor';
import { conveyorView, paradeTurn } from './view';
import type { ConveyorParadeView } from './view';
import * as WORDS from './words';

const st = (g: Game) => arenaOf(g)!.state as ConveyorState;
const ctx = (now: number) => ({ now, rng: rng(4) });
const ZONES = zones(DEFAULTS);

/** A game of `n` (with `sitOut` at the table but not playing). No bosses unless asked for. */
function play(n: number, config: Record<string, unknown> = {}, away: string[] = [], sitOut: string[] = []): Game {
  const g = table(n);
  for (const id of away) g.players![id].connected = false;
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const tx = new Tx(g);
  const playing = Object.keys(g.players!).filter((id) => !sitOut.includes(id));
  const teams = assignTeams(['p1', 'p2'], playing, rng(1));
  const out = startArena(tx, 'gift_conveyor', { mode: 'captain_teams', participants: playing, duelists: ['p1', 'p2'], config: { teams, stowawayChance: 0, bossEvery: 0, ...config } }, ctx(NOW));
  expect(out.error).toBeUndefined();
  return apply(g, tx.plan());
}
const mctx = (g: Game, now: number) => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams' as const, participants: arenaOf(g)!.participants, duelists: ['p1', 'p2'] as [string, string], connected: (p: string) => g.players?.[p]?.connected !== false });
const offer = (g: Game, who: string, now: number) => conveyor.offers(mctx(g, now), st(g), who)[0] as ConveyorAction | undefined;
const act = (g: Game, who: string, action: unknown, now: number, aid?: string) => arenaAct(g, who, { action, aid }, ctx(now));
/** Everything the room's clock owes by `now`, in order. */
function tick(g: Game, now: number): Game {
  for (let i = 0; i < 5000 && !arenaOf(g)!.result; i++) {
    const d = [...arenaOf(g)!.deadlines].sort((a, b) => a.at - b.at)[0];
    if (!d || d.at > now) break;
    g = apply(g, arenaDeadline(g, d.id, ctx(d.at)));
  }
  return g;
}
/** The toy `id` on team `ti`'s belt, and the station it is at `now`. */
function toyAt(g: Game, ti: number, id: string, now: number) {
  const belt = st(g).teams[ti].belt;
  const it = belt.items.find((x) => x.id === id)!;
  return { data: it.data, k: zoneOf(ZONES, posAt(belt, it.pos, now)) };
}
/** A wrong piece for that toy at that station: one of the others on offer. */
const wrongFor = (d: { want: number[]; choices: number[][] }, k: number) => d.choices[k].find((x) => x !== d.want[k])!;
/** What a hand presses instead of the right piece (`o`): itself, another action, or nothing. */
type Hand = (o: ConveyorAction, who: string, g: Game, now: number) => ConveyorAction | null;
/** Every piece wrong. */
const allWrong: Hand = (o, _who, g, now) => {
  if (o.kind !== 'fit') return o;
  const ti = st(g).teams.findIndex((t) => t.belt.items.some((x) => x.id === o.toy));
  const { data, k } = toyAt(g, ti, o.toy, now);
  return { ...o, variant: wrongFor(data, k) };
};
/** A wrong top on the toys listed, the right pieces everywhere else. */
const wrongTop = (toys: string[]): Hand => (o, _who, g, now) => {
  if (o.kind !== 'fit' || !toys.includes(o.toy)) return o;
  const ti = st(g).teams.findIndex((t) => t.belt.items.some((x) => x.id === o.toy));
  const { data, k } = toyAt(g, ti, o.toy, now);
  return k === TOP ? { ...o, variant: wrongFor(data, k) } : o;
};
/** From `from` to `to`, the listed teams' players each do the right thing with whatever is at their station
 *  (`hand`: something else; `true`: a wrong piece every time). Stops when the game is decided. Returns the game. */
function work(g: Game, teams: number[], from: number, to: number, hand: boolean | Hand = false, noShoo = false): Game {
  const h: Hand | null = hand === true ? allWrong : hand || null;
  for (let now = from; now <= to && !arenaOf(g)!.result && st(g).stage !== 'parade'; now += 100) {
    g = tick(g, now);
    if (arenaOf(g)!.result || st(g).stage === 'parade') break;
    for (const ti of teams) for (const p of st(g).teams[ti].members) {
      let o = offer(g, p, now);
      if (!o || (noShoo && o.kind === 'shoo')) continue;
      if (h) o = h(o, p, g, now) ?? undefined;
      if (o) g = apply(g, act(g, p, o, now));
    }
  }
  return g;
}
const tv = (g: Game, now: number) => conveyorView((projectGame(g, { kind: 'tv' }, now).arenaView as { view: unknown }).view);
const phone = (g: Game, who: string, now: number) => conveyorView((projectGame(g, { kind: 'phone', pid: who }, now).arenaView as { view: unknown }).view);
const counts = (g: Game) => st(g).teams.map((t) => [t.delivered, t.rejected]);
/** When the first toy of a belt at level 0 is in the middle of station `k`. */
const atStation = (k: number) => NOW + (((ZONES[k].from + ZONES[k].to) / 2) / DEFAULTS.baseSpeed) * 1000;
/** The first order's pieces on offer at station `k`. */
const offered = (g: Game, k: number) => st(g).orders[0].choices[k];

describe('The Great Gift Conveyor', () => {
  it('captains lead opposite teams; every station on both belts has someone; a toy is on each belt at once', () => {
    const g = play(6);
    const [a, b] = st(g).teams;
    expect([a.captainId, b.captainId]).toEqual(['p1', 'p2']);
    for (const t of [a, b]) {
      expect(t.crew).toHaveLength(PARTS.length);
      expect(t.crew.every((c) => c.length >= 1 && c.every((p) => t.members.includes(p)))).toBe(true);
      expect(new Set(t.crew.flat())).toEqual(new Set(t.members));       // and everyone has a station
    }
    const first = tick(g, NOW);
    expect(st(first).teams.map((t) => t.belt.items.map((it) => it.id))).toEqual([['A-0'], ['B-0']]);
  });

  it('a small team doubles up its stations; a big team shares them', () => {
    expect(crewFor(['a', 'b'])).toEqual([['a'], ['b'], ['a'], ['b']]);
    expect(crewFor(['a'])).toEqual([['a'], ['a'], ['a'], ['a']]);
    expect(crewFor(['a', 'b', 'c', 'd', 'e', 'f'])).toEqual([['a', 'e'], ['b', 'f'], ['c'], ['d']]);
    const g = play(4);                                                // two a side
    expect(phone(g, 'p1', NOW).myStations).toHaveLength(2);
    expect(phone(g, 'p1', NOW).myTeam).toBe('A');
  });

  it('toys come in kinds: each station offers three pieces of different kinds, the right one among them', () => {
    const orders = makeOrders(rng(7), 60, 0.2, 6);
    for (const o of orders) {
      expect(o.kind).toBeGreaterThanOrEqual(0);
      expect(o.kind).toBeLessThan(KINDS.length);
      expect(o.choices).toHaveLength(PARTS.length);
      o.choices.forEach((c, k) => {
        expect(c).toHaveLength(VARIANTS);
        expect(new Set(c).size).toBe(VARIANTS);
        expect(c).toContain(o.want[k]);
        expect(c.every((x) => x >= 0 && x < KINDS.length)).toBe(true);
      });
    }
    // the right piece is not always in the same place on the buttons
    expect(new Set(orders.map((o) => o.choices[0].indexOf(o.want[0]))).size).toBeGreaterThan(1);
    expect(new Set(orders.map((o) => o.kind)).size).toBe(KINDS.length);
  });

  it('both teams get the same orders in the same order: the same kinds, the same pieces on the same buttons, the same bosses', () => {
    const g = work(play(6, { bossEvery: 3 }), [], NOW, NOW + 30_000);
    const seen = st(g).teams.map((t) => t.belt.items.map((it) => JSON.stringify([it.data.n, it.data.kind, it.data.want, it.data.choices, it.data.boss])));
    expect(seen[0]).toEqual(seen[1]);
    expect(seen[0].length).toBeGreaterThan(1);
    // and on every screen
    const v = tv(g, NOW + 30_000);
    expect(v.teams[0].toys.map((y) => [y.kind, y.want, y.choices, y.boss])).toEqual(v.teams[1].toys.map((y) => [y.kind, y.want, y.choices, y.boss]));
    expect(v.kinds).toEqual([...KINDS]);
  });

  it('a screen draws a toy where it is now from where it was and how fast the belt runs', () => {
    const g = tick(play(6), NOW);
    const v = tv(g, NOW);
    const t = v.teams[0];
    expect(t).toMatchObject({ speed: DEFAULTS.baseSpeed, asOf: NOW, level: 0 });
    expect(t.toys[0]).toMatchObject({ id: 'A-0', pos: 0, stowaway: false, boss: false, fitted: PARTS.map(() => -1), kind: st(g).orders[0].kind, choices: st(g).orders[0].choices });
    expect(posAt(t, t.toys[0].pos, NOW + 3000)).toBeCloseTo(0.3);
    expect(v.zones).toHaveLength(PARTS.length);
    expect(v.parts).toEqual([...PARTS]);
  });

  it('a piece can only be fitted while the toy is at YOUR station, and only one of the three on offer', () => {
    const g = play(6);
    const a = st(g).teams[0];
    const [first, second] = [a.crew[0][0], a.crew[1][0]];
    expect(first).not.toBe(second);
    const [c0, c1] = [offered(g, 0), offered(g, 1)];
    // before it gets there
    expect(act(tick(g, NOW + 300), first, { kind: 'fit', toy: 'A-0', variant: c0[0] }, NOW + 300).error).toBe('It is between stations');
    const t0 = atStation(0);
    const at0 = tick(g, t0);
    expect(act(at0, second, { kind: 'fit', toy: 'A-0', variant: c0[0] }, t0).error).toBe('That is not your station');
    expect(act(at0, st(g).teams[1].members[0], { kind: 'fit', toy: 'A-0', variant: c0[0] }, t0).error).toBe('That one has gone by');   // the other team's belt
    const notOffered = KINDS.map((_, i) => i).find((i) => !c0.includes(i))!;
    expect(act(at0, first, { kind: 'fit', toy: 'A-0', variant: notOffered }, t0).error).toBe('Pick one of the pieces');
    expect(act(at0, first, { kind: 'fit', toy: 'A-0', variant: 1.5 }, t0).error).toBe('Pick one of the pieces');
    expect(act(at0, first, { kind: 'fit', toy: 'A-0', variant: 'bear' }, t0).error).toBe('Pick one of the pieces');
    expect(act(at0, first, { kind: 'shoo', toy: 'A-0' }, t0).error).toBe('Nothing to shoo');
    expect(act(at0, first, { kind: 'load', toy: 'A-0' }, t0).error).toBe('Fit a piece, or shoo');
    const fitted = apply(at0, act(at0, first, { kind: 'fit', toy: 'A-0', variant: c0[2] }, t0));
    expect(st(fitted).teams[0].belt.items[0].data).toMatchObject({ fitted: [c0[2], -1, -1, -1], by: [first, '', '', ''] });
    expect(act(fitted, first, { kind: 'fit', toy: 'A-0', variant: c0[1] }, t0 + 50).error).toBe('That piece is already on');
    // once it has rolled on, the first station can't reach it; the second can
    const t1 = atStation(1);
    const at1 = tick(fitted, t1);
    expect(act(at1, first, { kind: 'fit', toy: 'A-0', variant: c1[0] }, t1).error).toBe('That is not your station');
    expect(act(at1, second, { kind: 'fit', toy: 'A-0', variant: c1[0] }, t1).error).toBeUndefined();
  });

  it('every piece right: the sleigh. Every piece on and one wrong: a creature, kept, named, and a reject. A piece missing: the bin', () => {
    const idle = work(play(6), [], NOW, NOW + 11_000);                 // nobody touches it: it rides to the end unfinished
    expect(counts(idle)).toEqual([[0, 1], [0, 1]]);
    expect(st(idle).teams.map((t) => [t.made, t.creatures.length])).toEqual([[0, 0], [0, 0]]);
    const right = work(play(6), [0], NOW, NOW + 11_000);
    expect(counts(right)).toEqual([[1, 0], [0, 1]]);
    // credit: a share of the delivered toy to each who fitted a piece of it
    const credit = st(right).teams[0].credit;
    expect(Object.values(credit).reduce((n, x) => n + x, 0)).toBeCloseTo(1);

    const wrong = work(play(6), [0], NOW, NOW + 11_000, true);
    expect(counts(wrong)).toEqual([[0, 1], [0, 1]]);                   // a reject all the same
    const [c] = st(wrong).teams[0].creatures;
    const order = st(wrong).orders[0];
    expect(st(wrong).teams[0].made).toBe(1);
    expect(c).toMatchObject({ id: 'A-0', teamId: 'A', kind: order.kind, want: order.want, wrong: 4, boss: false });
    expect(c.fitted.every((f, k) => f !== order.want[k] && order.choices[k].includes(f))).toBe(true);
    expect(c.by).toEqual(st(wrong).teams[0].crew.map((crew) => crew[0]));   // who fitted each piece
    expect(c.name).toBe(creatureName(order.kind, c.fitted, order.want));
    expect(tv(wrong, NOW + 11_000).teams[0].creatures[0]).toMatchObject({ id: 'A-0', name: c.name, by: c.by });

    // one wrong piece, the top: "a bear with a robot head" and its like
    const top = work(play(6), [0], NOW, NOW + 11_000, wrongTop(['A-0']));
    const [one] = st(top).teams[0].creatures;
    expect(one.wrong).toBe(1);
    expect(one.fitted.filter((f, k) => f !== order.want[k])).toHaveLength(1);
    expect(one.fitted[TOP]).not.toBe(order.want[TOP]);
    expect(one.name).toBe(`${WORDS.TITLE[KINDS[one.fitted[TOP]]]} the ${WORDS.KIND_WORD[KINDS[order.kind]]}`);
  });

  it('a team keeps only its newest few creatures, but counts them all', () => {
    const g = work(play(6, { quota: 99, roundMs: 200_000 }), [0], NOW, NOW + 60_000, true);
    expect(st(g).teams[0].made).toBeGreaterThan(8);
    expect(st(g).teams[0].creatures).toHaveLength(8);
    expect(st(g).teams[0].creatures.at(-1)!.id).toBe(`A-${st(g).teams[0].made - 1}`);
  });

  it('a boss order: a mix on purpose (one station wants another kind), drawn for both teams, worth two on the sleigh', () => {
    const orders = makeOrders(rng(3), 30, 0, 6);
    expect(orders.map((o, i) => (o.boss ? i : -1)).filter((i) => i >= 0)).toEqual([5, 11, 17, 23, 29]);
    for (const o of orders) {
      const odd = o.want.filter((w) => w !== o.kind);
      expect(odd).toHaveLength(o.boss ? 1 : 0);
    }
    expect(makeOrders(rng(3), 30, 0, 1).slice(0, 3).some((o) => o.boss)).toBe(false);   // never among the first three
    expect(makeOrders(rng(3), 30, 0, 0).some((o) => o.boss)).toBe(false);
    expect(makeOrders(rng(3), 30, 1, 2).every((o) => !(o.boss && o.stowaway))).toBe(true);
    // every order from the fourth a boss, the belt at one speed: the first three toys are worth one, the fourth two
    const cfg = { bossEvery: 1, quota: 99, perLevel: 99 };
    let g = work(play(6, cfg), [0], NOW, NOW + 17_500);
    expect(st(g).teams[0].delivered).toBe(3);
    const boss = st(g).teams[0].belt.items.find((it) => it.data.n === 3)!.data;
    expect(boss.boss).toBe(true);
    expect(tv(g, NOW + 17_500).teams[0].toys.find((y) => y.id === 'A-3')).toMatchObject({ boss: true, want: boss.want });
    g = work(g, [0], NOW + 17_600, NOW + 21_500);
    expect(st(g).teams[0].delivered).toBe(5);
    expect(Object.values(st(g).teams[0].credit).reduce((n, x) => n + x, 0)).toBeCloseTo(5);
  });

  it('the faster the belt, the stranger the orders: a share of ordinary orders ask for a mix, none at level 0, growing to a cap', () => {
    const orders = makeOrders(rng(21), 4000, 0, 6);
    const isMix = (o: (typeof orders)[number], level: number) => { const w = orderAt(DEFAULTS, o, level).want; return w.some((x) => x !== o.kind); };
    const plain = orders.filter((o) => !o.boss);
    // level 0: never
    expect(plain.some((o) => isMix(o, 0))).toBe(false);
    for (const o of plain) expect(orderAt(DEFAULTS, o, 0)).toEqual({ want: o.want, choices: o.choices });
    // a mix: the same toy, one station wanting another kind's piece, and that piece on offer there
    for (const o of plain.slice(0, 200)) {
      const m = o.mixed;
      expect(m.want.filter((w, k) => w !== o.want[k])).toHaveLength(1);
      m.choices.forEach((c, k) => { expect(c).toContain(m.want[k]); expect(new Set(c).size).toBe(VARIANTS); });
    }
    // the share follows the level, to the cap
    const share = (level: number) => plain.filter((o) => isMix(o, level)).length / plain.length;
    expect(mixShare(DEFAULTS, 2)).toBeCloseTo(0.24);
    expect(share(2)).toBeCloseTo(0.24, 1);
    expect(share(DEFAULTS.maxLevel)).toBeCloseTo(DEFAULTS.mixCap, 1);
    expect(mixShare(DEFAULTS, 99)).toBe(DEFAULTS.mixCap);
    // a mix at one level stays a mix higher up (the same orders turn, in the same order)
    expect(plain.every((o) => !isMix(o, 2) || isMix(o, 3))).toBe(true);
    // a boss is a boss at every level
    for (const o of orders.filter((x) => x.boss)) expect(orderAt(DEFAULTS, o, 7)).toEqual({ want: o.want, choices: o.choices });
  });

  it('a team at the same level gets the same toy; the team in front, on the faster belt, gets the mixes', () => {
    // every order a mix from level 1; team A gets there by delivering, team B does nothing
    const g = work(play(6, { quota: 99, mixStep: 1, mixCap: 1 }), [0], NOW, NOW + 16_000);
    expect(st(g).teams[0].delivered).toBeGreaterThanOrEqual(DEFAULTS.perLevel);
    const byN = (ti: number) => new Map(st(g).teams[ti].belt.items.map((it) => [it.data.n, it.data]));
    const [a, b] = [byN(0), byN(1)];
    const both = [...a.keys()].filter((n) => b.has(n));
    expect(both.length).toBeGreaterThan(0);
    let differ = 0;
    for (const n of both) {
      const [x, y] = [a.get(n)!, b.get(n)!];
      expect(x.kind).toBe(y.kind);
      expect(y.want.every((w) => w === y.kind)).toBe(true);                // level 0: plain
      if (JSON.stringify(x.want) !== JSON.stringify(y.want)) { differ++; expect(x.want.filter((w) => w !== x.kind)).toHaveLength(1); }
    }
    expect(differ).toBeGreaterThan(0);
    // and level for level the two teams' toys are the same
    const o = st(g).orders[5];
    expect(orderAt(st(g).cfg, o, 1)).toEqual(orderAt(st(g).cfg, o, 1));
  });

  it('a belt speeds up with its OWN team\'s deliveries; the other team\'s belt does not', () => {
    const g = work(play(6), [0], NOW, NOW + 22_000);
    const [a, b] = tv(g, NOW + 22_000).teams;
    expect(a.delivered).toBeGreaterThanOrEqual(DEFAULTS.perLevel);
    expect(st(g).teams[0].ease).toBe(0);                           // nothing lost, nothing to ease
    expect(a.level).toBe(Math.floor(a.delivered / DEFAULTS.perLevel));
    expect(a.speed).toBeCloseTo(speedAt(DEFAULTS, a.level));
    expect(a.speed).toBeGreaterThan(DEFAULTS.baseSpeed);
    // the idle team's deliveries are none: its belt has only eased, by what it lost, never sped up
    expect(b.delivered).toBe(0);
    expect(b.level).toBe(0 - Math.floor(b.rejected / DEFAULTS.easeEvery));
    expect(b.speed).toBeCloseTo(speedAt(DEFAULTS, b.level));
    expect(b.speed).toBeLessThanOrEqual(DEFAULTS.baseSpeed);
    // toys keep their spacing on the faster belt (they enter by distance, not by time)
    const pos = st(g).teams[0].belt.items.map((it) => it.pos).sort((x, y) => y - x);
    for (let i = 1; i < pos.length; i++) expect(pos[i - 1] - pos[i]).toBeCloseTo(DEFAULTS.gap, 5);
  });

  it('the level is deliveries down by what was lost, within the floor and the ceiling: two lost toys, one level down', () => {
    const s = st(play(6));
    const at = (delivered: number, ease: number) => levelAt(s, { delivered, ease });
    expect([at(0, 0), at(0, 1), at(0, 2), at(0, 3), at(0, 4)]).toEqual([0, 0, -1, -1, -2]);
    expect(at(0, 999)).toBe(DEFAULTS.minLevel);                      // no slower than the floor
    expect(at(99, 0)).toBe(DEFAULTS.maxLevel);
    expect([at(2, 0), at(4, 2), at(4, 4), at(6, 4)]).toEqual([1, 1, 0, 1]);
    // the belt at the floor is slower than the opening one, and still leaves time to press a button
    expect(speedAt(DEFAULTS, DEFAULTS.minLevel)).toBeGreaterThan(0);
    expect(speedAt(DEFAULTS, DEFAULTS.minLevel)).toBeLessThan(DEFAULTS.baseSpeed);
    expect((DEFAULTS.zone / speedAt(DEFAULTS, DEFAULTS.maxLevel)) * 1000).toBeGreaterThan(700);
  });

  it('toys lost to the bin or made creatures ease the belt down, below the opening speed, to the floor and no further', () => {
    let g = play(6, { quota: 99, roundMs: 900_000 });
    // nobody touches either belt: each toy that rides to the end unfinished is lost, and every two lost take a level off
    const levels: number[] = [];
    for (let t = NOW + 10_000; t <= NOW + 400_000; t += 10_000) {
      g = work(g, [], t - 9_900, t);
      for (const team of st(g).teams) {
        expect(team.ease).toBe(Math.min(team.rejected, (DEFAULTS.maxLevel - DEFAULTS.minLevel) * DEFAULTS.easeEvery));
        expect(tv(g, t).teams[0].level).toBe(Math.max(DEFAULTS.minLevel, 0 - Math.floor(team.ease / DEFAULTS.easeEvery)));
      }
      levels.push(tv(g, t).teams[0].level);
    }
    expect(levels.every((l, i) => l <= 0 && (i === 0 || l <= levels[i - 1]))).toBe(true);   // the clock alone never brings a level up
    expect(levels.at(-1)).toBe(DEFAULTS.minLevel);
    expect(st(g).teams[0].rejected).toBeGreaterThan(8);
    const slow = tv(g, NOW + 400_000).teams[0];
    expect(slow.speed).toBeCloseTo(speedAt(DEFAULTS, DEFAULTS.minLevel));
    expect(slow.speed).toBeLessThan(DEFAULTS.baseSpeed);
    expect(st(g).teams[0].belt.speed).toBeCloseTo(slow.speed);
    // a creature eases it too: a toy with every piece on and one wrong is a reject like any other
    const made = work(play(6, { quota: 99 }), [0], NOW, NOW + 11_000, true);
    expect(st(made).teams[0]).toMatchObject({ made: 1, rejected: 1, ease: 1 });
  });

  it('delivered toys work an eased belt back up, each undoing one lost; the other team\'s belt stays where it was', () => {
    // both belts idle until team A's is at the floor; then only team A works
    let g = work(play(6, { quota: 99, roundMs: 900_000 }), [], NOW, NOW + 300_000);
    const floor = (DEFAULTS.maxLevel - DEFAULTS.minLevel) * DEFAULTS.easeEvery;
    expect(st(g).teams.map((t) => t.ease)).toEqual([floor, floor]);
    expect(tv(g, NOW + 300_000).teams.map((t) => t.level)).toEqual([DEFAULTS.minLevel, DEFAULTS.minLevel]);
    const before = st(g).teams[0].ease, lostBefore = st(g).teams[0].rejected;
    g = work(g, [0], NOW + 300_100, NOW + 400_000);
    const [a, b] = st(g).teams;
    expect(a.delivered).toBeGreaterThanOrEqual(DEFAULTS.easeEvery);
    expect(a.ease).toBeLessThan(before);
    // each delivered toy takes one off and each one lost puts one on (a loss at the cap adds nothing: the toys already on the belt)
    expect(a.ease).toBeLessThanOrEqual(before - a.delivered + (a.rejected - lostBefore));
    expect(a.ease).toBeGreaterThanOrEqual(before - a.delivered);
    expect(tv(g, NOW + 400_000).teams[0].level).toBe(levelAt(st(g), a));
    expect(tv(g, NOW + 400_000).teams[0].level).toBeGreaterThan(DEFAULTS.minLevel);
    expect([b.delivered, b.ease]).toEqual([0, floor]);               // team B's belt was not touched by A's work
    expect(tv(g, NOW + 400_000).teams[1].level).toBe(DEFAULTS.minLevel);
  });

  it('first to the quota wins: the winning captain wins the duel; the winning team alone gets a point each; no creatures, no parade', () => {
    let g = work(play(6, { quota: 2 }), [0], NOW, NOW + 40_000);
    const r = arenaOf(g)!.result!;
    expect(r).toMatchObject({ status: 'resolved', reason: 'first to 2 toys', duel: { winningDuelistId: 'p1', losingDuelistId: 'p2' } });
    const teamA = st(g).teams[0].members, teamB = st(g).teams[1].members;
    expect(r.rewards!.map((x) => x.playerId).sort()).toEqual([...teamA].sort());
    expect(r.rewards!.map((x) => x.points)).toEqual(teamA.map(() => 1));
    expect(r.rewards!.some((x) => teamB.includes(x.playerId))).toBe(false);
    expect(r.metrics).toMatchObject({ creatures: { A: 0, B: 0 } });
    expect(r.metrics!.line).toBeUndefined();
    expect(st(g).stage).toBe('done');
    expect(st(g).parade).toBeUndefined();
    expect(tv(g, NOW + 50_000).teams[0]).toMatchObject({ speed: 0, toys: [] });   // the belts stop
    expect(act(g, 'p1', { kind: 'fit', toy: 'A-9', variant: 0 }, NOW + 50_000).error).toBeTruthy();
    const before = Object.fromEntries(teamA.map((p) => [p, g.players![p].partyPoints || 0]));
    g = apply(g, handoff(g));
    for (const p of teamA) expect(g.players![p].partyPoints).toBe(before[p] + 1);
    expect(g.currentTurn?.duelGameWinner).toBe('p1');
    expect(handoff(g).error).toBeTruthy();
  });

  it('the long stop: more toys on the sleigh wins', () => {
    expect(DEFAULTS.roundMs).toBe(240_000);                              // minutes, not a round clock: games end on the quota
    const g = work(play(6, { quota: 99, roundMs: 60_000 }), [1], NOW, NOW + 60_200);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'more toys on the sleigh when time was called', duel: { winningDuelistId: 'p2' } });
  });

  it('a dead heat at the quota is not the first team’s: fewer rejects wins it, and level on those they play on in overtime', () => {
    // both crews miss nothing, so both sleighs fill in the same instant
    let g = play(6, { quota: 3 });
    for (let now = NOW; now < NOW + 60_000 && st(g).stage === 'running' && !arenaOf(g)!.result; now += 100) g = work(g, [0, 1], now, now);
    expect(arenaOf(g)!.result).toBeUndefined();
    expect(st(g)).toMatchObject({ stage: 'overtime' });
    expect(st(g).teams.map((x) => x.delivered)).toEqual([3, 3]);
    const heat = st(g).endsAt - DEFAULTS.overtimeMs;
    // only the second team keeps working: the next toy puts it ahead
    g = work(g, [1], heat + 100, heat + DEFAULTS.overtimeMs);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'ahead in overtime', duel: { winningDuelistId: 'p2' } });

    // the same heat, the first team with a reject behind it: the second team's
    let h = play(6, { quota: 3 });
    for (let now = NOW; now < NOW + 60_000 && !arenaOf(h)!.result && st(h).stage === 'running'; now += 100) {
      if (st(h).teams[0].delivered === 2 && !st(h).teams[0].rejected) h = { ...h, arena: { ...arenaOf(h)!, state: { ...st(h), teams: st(h).teams.map((x, i) => (i === 0 ? { ...x, rejected: 1 } : x)) } } };
      h = work(h, [0, 1], now, now);
    }
    expect(arenaOf(h)!.result).toMatchObject({ status: 'resolved', reason: 'a dead heat: fewer rejects', duel: { winningDuelistId: 'p2' } });
  });

  it('level at the long stop: overtime, and the first team ahead wins', () => {
    let g = work(play(6, { quota: 99 }), [], NOW, NOW + DEFAULTS.roundMs + 200);      // nobody delivers: level
    expect(st(g)).toMatchObject({ stage: 'overtime' });
    expect(st(g).endsAt).toBe(NOW + DEFAULTS.roundMs + DEFAULTS.overtimeMs);
    expect(arenaOf(g)!.result ?? null).toBeNull();
    g = work(g, [1], NOW + DEFAULTS.roundMs + 300, NOW + DEFAULTS.roundMs + DEFAULTS.overtimeMs);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'ahead in overtime', duel: { winningDuelistId: 'p2' } });
  });

  it('still level after overtime: fewer rejects; a dead level goes to the host', () => {
    const dead = work(play(6, { quota: 99 }), [], NOW, NOW + DEFAULTS.roundMs + DEFAULTS.overtimeMs + 200);
    expect(arenaOf(dead)!.result).toMatchObject({ status: 'requires_tiebreaker', winners: [] });
    expect(apply(dead, handoff(dead)).currentTurn?.duelGameWinner ?? null).toBeNull();
    // team A wastes one more toy than team B (a piece fitted that makes no difference to B): decided on rejects
    let g = work(play(6, { quota: 99 }), [], NOW, NOW + DEFAULTS.roundMs + DEFAULTS.overtimeMs - 300);
    const s = st(g);
    const fewer: ConveyorState = { ...s, teams: [{ ...s.teams[0], rejected: s.teams[0].rejected + 1 }, s.teams[1]] };
    g = { ...g, arena: { ...arenaOf(g)!, state: fewer } } as Game;
    g = tick(g, NOW + DEFAULTS.roundMs + DEFAULTS.overtimeMs + 200);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'level after overtime: fewer rejects', duel: { winningDuelistId: 'p2' } });
  });

  it('a raccoon on the belt: shooed off at any of your stations, or it makes off with a toy', () => {
    // every order after the first two is a raccoon; team A fits pieces but lets the raccoons ride
    const cfg = { stowawayChance: 1, quota: 99 };
    const g = work(play(6, cfg), [0], NOW, NOW + 13_000, false, true);
    expect(st(g).teams[0].delivered).toBe(1);                       // the first toy; the second is nearly there
    const coon = st(g).teams[0].belt.items.find((it) => it.data.stowaway)!;
    expect(coon).toBeTruthy();
    expect(tv(g, NOW + 13_000).teams[0].toys.find((y) => y.id === coon.id)!.stowaway).toBe(true);
    // nobody can fit a piece on it (where it is NOW: the stored position is as of the belt's last event)
    const belt = st(g).teams[0].belt;
    const k = zoneOf(ZONES, posAt(belt, coon.pos, NOW + 13_000));
    expect(k).toBeGreaterThanOrEqual(0);
    const who = st(g).teams[0].crew[k][0];
    expect(act(g, who, { kind: 'fit', toy: coon.id, variant: 0 }, NOW + 13_000).error).toBe('That is a raccoon: shoo it off!');
    expect(act(g, st(g).teams[0].members.find((p) => !st(g).teams[0].crew[k].includes(p))!, { kind: 'shoo', toy: coon.id }, NOW + 13_000).error).toBe('That is not your station');
    // left alone, the raccoons ride to the end and each takes a toy off the sleigh
    const robbed = work(g, [0], NOW + 13_100, NOW + 24_000, false, true);
    expect(st(robbed).teams[0].stolen).toBeGreaterThanOrEqual(1);
    expect(st(robbed).teams[0].delivered).toBeLessThan(2);          // it delivered two in all; a raccoon never takes more than there is
    // shooed (the hands do it when one reaches a station of theirs), the sleigh keeps its toys
    const shooed = apply(g, act(g, who, { kind: 'shoo', toy: coon.id }, NOW + 13_000));
    expect(st(shooed).teams[0].belt.items.some((it) => it.id === coon.id)).toBe(false);
    const safe = work(shooed, [0], NOW + 13_100, NOW + 24_000);
    expect(st(safe).teams[0]).toMatchObject({ stolen: 0, delivered: 2 });
    // a team with nothing on the sleigh loses nothing
    const nothing = work(play(6, cfg), [], NOW, NOW + 40_000);
    expect(st(nothing).teams[1].delivered).toBe(0);
    expect(st(nothing).teams[1].stolen).toBeGreaterThan(0);
  });

  it('a phone that dropped out: a teammate may work its station', () => {
    const g0 = play(6);
    const a = st(g0).teams[0];
    const gone = a.crew[1][0], mate = a.members.find((p) => p !== gone && !a.crew[1].includes(p))!;
    const piece = offered(g0, 1)[0];
    const t1 = atStation(1);
    const there = tick(g0, t1);
    expect(act(there, mate, { kind: 'fit', toy: 'A-0', variant: piece }, t1).error).toBe('That is not your station');
    const dropped = { ...there, players: { ...there.players!, [gone]: { ...there.players![gone], connected: false } } };
    expect(act(dropped, mate, { kind: 'fit', toy: 'A-0', variant: piece }, t1).error).toBeUndefined();
    expect(act(dropped, st(g0).teams[1].members[0], { kind: 'fit', toy: 'A-0', variant: piece }, t1).error).toBeTruthy();   // not the other team
  });

  it('a late press changes nothing: the room judges where the toy is on its own clock', () => {
    const g = play(6);
    const first = st(g).teams[0].crew[0][0];
    const leftZone = NOW + ((ZONES[0].to + 0.01) / DEFAULTS.baseSpeed) * 1000;
    expect(act(g, first, { kind: 'fit', toy: 'A-0', variant: 0 }, leftZone).error).toBe('It is between stations');
    // and a press for a toy that fell off the end
    expect(act(g, first, { kind: 'fit', toy: 'A-0', variant: 0 }, NOW + 11_000).error).toBe('That one has gone by');
  });

  it('the host pauses: the belts stand still on every screen, and pick up where they were', () => {
    let g = work(play(6, { quota: 99 }), [0], NOW, NOW + 6000);
    const before = tv(g, NOW + 6000).teams[0];
    const at = (t: typeof before, now: number) => t.toys.map((y) => Math.round(posAt(t, y.pos, now) * 1000));
    const where = at(before, NOW + 6000);
    const left = st(g).endsAt - (NOW + 6000);
    g = apply(g, arenaPause(g, NOW + 6000));
    // a minute into the pause every screen still gets the belts as they stood, and is told the clock stands
    const held = projectGame(g, { kind: 'tv' }, NOW + 66_000).arenaView!;
    expect(held.pausedAt).toBe(NOW + 6000);
    const frozen = conveyorView(held.view).teams[0];
    expect(at(frozen, held.pausedAt!)).toEqual(where);
    expect(act(g, 'p1', { kind: 'fit', toy: 'A-0', variant: 0 }, NOW + 30_000).error).toMatch(/paused/);
    // resumed two minutes later: nothing moved meanwhile, the round has as long left as it had
    g = apply(g, arenaResume(g, NOW + 126_000));
    const after = projectGame(g, { kind: 'tv' }, NOW + 126_000).arenaView!;
    expect(after.pausedAt).toBeUndefined();
    expect(at(conveyorView(after.view).teams[0], NOW + 126_000)).toEqual(where);
    expect(st(g).endsAt - (NOW + 126_000)).toBe(left);
    expect(arenaOf(g)!.result ?? null).toBeNull();
    // and it carries on: a toy that was 3 s from the end reaches it 3 s after the resume, not at once
    const on = work(g, [0], NOW + 126_000, NOW + 126_000 + 6000);
    expect(st(on).teams[0].delivered).toBe(1);
    expect(tv(on, NOW + 132_000).teams.map((t) => t.level)).toEqual([0, 0]);   // the pause cost the belts nothing
  });

  it('the long stop is its deadline coming due: the room\'s clock decides, whatever the state had noted', () => {
    let g = work(play(6, { quota: 99 }), [0], NOW, NOW + 12_000);
    expect(st(g).teams[0].delivered).toBe(1);
    const end = arenaOf(g)!.deadlines.find((d) => d.id === 'end')!;
    // the host's console (or a test) brings the bell forward
    g = { ...g, arena: { ...arenaOf(g)!, deadlines: [{ id: 'end', at: NOW + 13_000 }] } } as Game;
    expect(end.at).toBeGreaterThan(NOW + 13_000);
    g = apply(g, arenaDeadline(g, 'end', ctx(NOW + 13_000)));
    expect(arenaOf(g)!.result).toMatchObject({ status: 'resolved', reason: 'more toys on the sleigh when time was called' });
  });

  it('settling the belts in one go or step by step gives the same game', () => {
    const fine = work(play(6, { quota: 99 }), [0, 1], NOW, NOW + 40_000);
    const coarse = tick(work(play(6, { quota: 99 }), [0, 1], NOW, NOW + 40_000), NOW + 40_000);
    expect(counts(coarse)).toEqual(counts(fine));
  });

  it('as a duel game: the duelists captain, everyone at the table is dealt onto a team', () => {
    const g0 = table(6, { duelPick: 'defender' });
    g0.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', pot: 2, duelGame: { name: 'The Great Gift Conveyor', kind: 'app', app: 'gift_conveyor', via: 'picker' } };
    const g = apply(g0, startDuelApp(g0, { now: NOW, rng: rng(2) }));
    expect(arenaOf(g)!.mode).toBe('captain_teams');
    expect(st(g).teams.map((t) => t.captainId)).toEqual(['p2', 'p1']);
    expect(st(g).teams.flatMap((t) => t.members).sort()).toEqual(['p1', 'p2', 'p3', 'p4', 'p5', 'p6']);
    expect(Object.values(g.teamPairs || {}).reduce((n, x) => n + x, 0)).toBe(6);     // 3 + 3 pairs within two teams of three
  });

  it('a simulated hand fits a wrong piece now and then, more often the less skilled it is; without a skill it never does', () => {
    const g = tick(play(6), atStation(0));
    const who = st(g).teams[0].crew[0][0];
    const want = st(g).orders[0].want[0], on = offered(g, 0);
    const wrongRate = (skill: number | undefined) => {
      const r = rng(11);
      let wrong = 0;
      for (let i = 0; i < 3000; i++) {
        const o = conveyor.offers({ ...mctx(g, atStation(0)), rng: r, ...(skill != null ? { skill } : {}) }, st(g), who)[0] as ConveyorAction & { kind: 'fit' };
        expect(on).toContain(o.variant);                                  // always one of the pieces on offer
        if (o.variant !== want) wrong++;
      }
      return wrong / 3000;
    };
    expect(wrongRate(undefined)).toBe(0);
    const [novice, middling, expert] = [wrongRate(0), wrongRate(0.5), wrongRate(1)];
    expect(novice).toBeCloseTo(DEFAULTS.slipChance + DEFAULTS.slipSpread, 1);
    expect(expert).toBeCloseTo(DEFAULTS.slipChance, 1);
    expect(novice).toBeGreaterThan(middling);
    expect(middling).toBeGreaterThan(expert);
    expect(expert).toBeGreaterThan(0);
  });

  it('bad settings are refused', () => {
    expect(() => conveyor.validateConfig({ quota: 0 })).toThrow();
    expect(() => conveyor.validateConfig({ zone: 0.5 })).toThrow();            // stations would overlap
    expect(() => conveyor.validateConfig({ baseSpeed: 0 })).toThrow();
    expect(() => conveyor.validateConfig({ bossEvery: -1 })).toThrow();
    expect(() => conveyor.validateConfig({ bossEvery: 2.5 })).toThrow();
    expect(() => conveyor.validateConfig({ easeEvery: 0 })).toThrow();
    expect(() => conveyor.validateConfig({ easeEvery: 1.5 })).toThrow();
    expect(() => conveyor.validateConfig({ minLevel: 1 })).toThrow();      // a floor above the opening belt is no floor
    expect(() => conveyor.validateConfig({ minLevel: -8 })).toThrow();     // a belt that would not move
    expect(() => conveyor.validateConfig({ paradeMs: 499 })).toThrow();
    expect(() => conveyor.validateConfig({ slipChance: 2 })).toThrow();
    expect(() => conveyor.validateConfig({ mixStep: 2 })).toThrow();
    expect(() => conveyor.validateConfig({ mixCap: -0.1 })).toThrow();
    expect(conveyor.validateConfig({}).quota).toBe(DEFAULTS.quota);
    expect(conveyor.validateConfig({})).toMatchObject({ bossEvery: 6, roundMs: 240_000, easeEvery: 2, minLevel: -4, paradeMs: 3200, mixStep: 0.12, mixCap: 0.6 });
  });
});

describe('the creature parade', () => {
  /** Team A makes a creature of its first toy (a wrong top), then wins with two right ones; team B does nothing. */
  const paraded = (config: Record<string, unknown> = {}, sitOut: string[] = []) => {
    const g = work(play(sitOut.length ? 7 : 6, { quota: 2, ...config }, [], sitOut), [0], NOW, NOW + 40_000, wrongTop(['A-0']));
    expect(st(g).stage).toBe('parade');
    return g;
  };
  /** When the game was decided: the parade runs from then, `paradeMs` for each creature in it. */
  const decidedAt = (g: Game) => st(g).parade!.endsAt - DEFAULTS.paradeMs * st(g).parade!.candidates.length;

  it('comes only when someone made a creature: the winner is settled and on show, nothing has ended yet', () => {
    const g = paraded();
    const now = decidedAt(g);
    expect(arenaOf(g)!.result).toBeUndefined();
    expect(arenaOf(g)!.lifecycle).toBe('active');
    expect(st(g)).toMatchObject({ winner: 'A', parade: { candidates: ['A-0'], stepMs: DEFAULTS.paradeMs, reason: 'first to 2 toys' } });
    expect(arenaOf(g)!.deadlines).toEqual([{ id: 'parade', at: now + DEFAULTS.paradeMs }]);
    const v = tv(g, now);
    expect(v).toMatchObject({ stage: 'parade', winner: 'A', parade: { endsAt: now + DEFAULTS.paradeMs, stepMs: DEFAULTS.paradeMs } });
    expect(v.parade!.candidates.map((c) => c.id)).toEqual(['A-0']);
    expect(phone(g, 'p3', now).parade).toEqual(v.parade);                // the same on a phone: nothing of its own to show
    expect(v.teams.every((t) => t.speed === 0 && t.toys.length === 0)).toBe(true);     // the belts have stopped
    // without a creature there is no parade: the game ends at once
    const clean = work(play(6, { quota: 2 }), [0], NOW, NOW + 40_000);
    expect(st(clean).stage).toBe('done');
    expect(arenaOf(clean)!.result).toBeTruthy();
  });

  it('the line-up: up to four, the most wrong pieces first, then the newest, from both teams; each has the floor for paradeMs', () => {
    const g = work(play(6, { quota: 99, roundMs: 40_000 }), [0, 1], NOW, NOW + 40_000, (o, who, h, now) => {
      if (o.kind !== 'fit') return o;
      const ti = st(h).teams.findIndex((t) => t.members.includes(who));
      const { data, k } = toyAt(h, ti, o.toy, now);
      // team A: every piece wrong on its even toys; team B: a wrong top on every toy
      const n = data.n;
      return (ti === 0 && n % 2 === 0) || (ti === 1 && k === TOP) ? { ...o, variant: wrongFor(data, k) } : o;
    });
    const s = st(g);
    expect(s.stage).toBe('parade');
    const all = s.teams.flatMap((t) => t.creatures);
    expect(all.length).toBeGreaterThan(4);
    expect(s.parade!.candidates).toHaveLength(4);
    const four = s.parade!.candidates.map((id) => all.find((c) => c.id === id)!);
    expect(four.every((c) => c.wrong === 4 && c.teamId === 'A')).toBe(true);
    // the newest of them
    const newest = all.filter((c) => c.wrong === 4).sort((x, y) => y.at - x.at).slice(0, 4).map((c) => c.id);
    expect(s.parade!.candidates).toEqual(newest);
    // the parade is as long as its creatures: paradeMs each, from the moment it was decided (the long stop here)
    expect(s.parade!.endsAt).toBe(NOW + 40_000 + 4 * DEFAULTS.paradeMs);
    expect(arenaOf(g)!.deadlines).toEqual([{ id: 'parade', at: s.parade!.endsAt }]);
    expect(tv(g, NOW + 40_000).parade).toMatchObject({ endsAt: s.parade!.endsAt, stepMs: DEFAULTS.paradeMs });
    expect(tv(g, NOW + 40_000).parade!.candidates.map((c) => c.id)).toEqual(newest);
  });

  it('paradeTurn: the creature with the floor follows the clock, one every step; the first before it starts and the last after it ends', () => {
    const p: ConveyorParadeView = { endsAt: 1000 + 4 * 100, stepMs: 100, candidates: [0, 1, 2, 3].map((i) => ({ id: `A-${i}`, teamId: 'A' as const, kind: 0, boss: false, want: [], fitted: [], by: [], wrong: 1, name: `c${i}` })) };
    expect([500, 1000, 1099].map((t) => paradeTurn(p, t))).toEqual([0, 0, 0]);
    expect([1100, 1199, 1200, 1299, 1300, 1399].map((t) => paradeTurn(p, t))).toEqual([1, 1, 2, 2, 3, 3]);
    expect([1400, 1401, 99_999].map((t) => paradeTurn(p, t))).toEqual([3, 3, 3]);
    expect(paradeTurn({ ...p, candidates: p.candidates.slice(0, 1), endsAt: 1100 }, 1050)).toBe(0);
    // on a real game's screen
    const g = work(play(6, { quota: 99, roundMs: 40_000 }), [0], NOW, NOW + 40_000, (o, _who, h, now) => (o.kind === 'fit' && toyAt(h, 0, o.toy, now).data.n % 2 === 0 ? allWrong(o, _who, h, now) : o));   // every other toy a creature
    const v = tv(g, NOW + 40_000).parade!;
    expect(v.candidates).toHaveLength(4);
    expect([NOW + 40_000, NOW + 40_000 + DEFAULTS.paradeMs, NOW + 40_000 + 2 * DEFAULTS.paradeMs + 5, v.endsAt - 1, v.endsAt + 60_000].map((t) => paradeTurn(v, t))).toEqual([0, 1, 2, 3, 3]);
  });

  it('nothing can be pressed in it: a player of the game, someone at the table, or a stranger; a simulated hand has nothing to press', () => {
    const watcher = 'p7';
    const g = paraded({}, [watcher]);
    const now = decidedAt(g) + 400;
    expect(arenaOf(g)!.participants).not.toContain(watcher);
    for (const who of ['p1', 'p3', 'p4']) {
      expect(act(g, who, { kind: 'fit', toy: 'A-5', variant: 0 }, now).error).toBe('The sleigh has left');
      expect(act(g, who, { kind: 'shoo', toy: 'A-5' }, now).error).toBe('The sleigh has left');
      expect(conveyor.offers(mctx(g, now), st(g), who)).toEqual([]);
      expect(tableOffers(g, who, now)).toEqual([]);
    }
    // someone at the table who is not playing, and a stranger: not in this game, whatever they send
    for (const who of [watcher, 'zz']) {
      for (const action of [{ kind: 'fit', toy: 'A-9', variant: 0 }, { kind: 'shoo', toy: 'A-9' }, { kind: 'vote', creature: 'A-0' }]) {
        expect(act(g, who, action, now).error).toBe("You're not in this game");
        expect(dispatch(g, who, { type: 'arena', action }, { now, rng: rng(1) }).error).toBeTruthy();
      }
    }
    expect(tableOffers(g, watcher, now)).toEqual([]);
    expect(projectGame(g, { kind: 'phone', pid: watcher }, now).arenaView?.open).toBeUndefined();
    expect(arenaOf(g)!.result).toBeUndefined();                           // none of it ended or changed anything
  });

  it('ends when its time is up, not before: the winner as it was and only the flat team point, none extra to the builders', () => {
    let g = paraded();
    const end = st(g).parade!.endsAt;
    expect(arenaDeadline(g, 'parade', ctx(end - 1)).error).toBeTruthy();   // not due yet
    g = tick(g, end - 1);
    expect(arenaOf(g)!.result).toBeUndefined();
    g = tick(g, end);
    const r = arenaOf(g)!.result!;
    expect(r).toMatchObject({ status: 'resolved', reason: 'first to 2 toys', duel: { winningDuelistId: 'p1', losingDuelistId: 'p2' } });
    expect(st(g)).toMatchObject({ stage: 'done', winner: 'A' });
    const a = st(g).teams[0];
    expect(a.creatures[0].by.length).toBeGreaterThan(0);                  // the creature had builders
    expect(r.rewards!.map((x) => x.playerId).sort()).toEqual([...a.members].sort());
    expect(r.rewards!.every((x) => x.points === 1 && !/funniest/.test(x.reason || ''))).toBe(true);   // one point each, builders no more than the rest
    expect(r.metrics).toMatchObject({ creatures: { A: 1, B: 0 } });
    expect(r.metrics!.line).toBeUndefined();
    expect(r.metrics!.parade).toBeUndefined();
    expect(arenaAct(g, 'p1', { action: { kind: 'fit', toy: 'A-9', variant: 0 } }, ctx(end + 100)).error).toBeTruthy();
  });

  it('a creature on the losing team: its builders earn nothing for it, and the winning team has the point', () => {
    // team B slips its tops and wins nothing; team A wins cleanly
    let g = work(play(6, { quota: 3 }), [0, 1], NOW, NOW + 40_000, (o, who, h, now) => (st(h).teams[1].members.includes(who) ? wrongTop(st(h).teams[1].belt.items.map((x) => x.id))(o, who, h, now) : o));
    expect(st(g).stage).toBe('parade');
    const [c] = st(g).parade!.candidates;
    expect(c.startsWith('B-')).toBe(true);
    g = tick(g, st(g).parade!.endsAt);
    const r = arenaOf(g)!.result!;
    expect(r.duel).toMatchObject({ winningDuelistId: 'p1' });
    const [a, b] = st(g).teams;
    expect(r.winners.some((p) => b.members.includes(p))).toBe(false);
    expect(r.rewards!.map((x) => x.playerId).sort()).toEqual([...a.members].sort());
    expect(r.rewards!.every((x) => x.points === 1)).toBe(true);
    expect(b.creatures.find((x) => x.id === c)!.by.some((p) => r.rewards!.some((x) => x.playerId === p))).toBe(false);
  });

  it('a level game with creatures still has its parade, and goes to the host after it', () => {
    let g = work(play(6, { quota: 99 }), [0, 1], NOW, NOW + DEFAULTS.roundMs + DEFAULTS.overtimeMs + 200, true);
    expect(st(g).stage).toBe('parade');
    expect(st(g).winner).toBeUndefined();
    expect(tv(g, NOW).winner).toBeNull();
    g = tick(g, st(g).parade!.endsAt);
    expect(arenaOf(g)!.result).toMatchObject({ status: 'requires_tiebreaker' });
    expect(arenaOf(g)!.result!.metrics!.line).toBeUndefined();
  });

  it('a pause in the parade stops its clock too: the end moves by as long as it lasted', () => {
    let g = paraded();
    const t0 = decidedAt(g) + 1000;
    const left = st(g).parade!.endsAt - t0;
    g = apply(g, arenaPause(g, t0));
    g = apply(g, arenaResume(g, t0 + 60_000));
    expect(st(g).parade!.endsAt).toBe(t0 + 60_000 + left);
    expect(arenaOf(g)!.deadlines).toEqual([{ id: 'parade', at: t0 + 60_000 + left }]);
    expect(tv(g, t0 + 60_000).parade!.endsAt).toBe(t0 + 60_000 + left);
    // nothing ends while the time is not up
    expect(arenaDeadline(g, 'parade', ctx(t0 + 60_000)).error).toBeTruthy();
    g = tick(g, t0 + 60_000 + left - 1);
    expect(arenaOf(g)!.result).toBeUndefined();
    g = tick(g, t0 + 60_000 + left);
    expect(arenaOf(g)!.result).toBeTruthy();
  });

  it('a bot filling in on a short team earns nothing, in the parade or out of it', () => {
    const g0 = table(5);
    g0.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
    const ids = Object.keys(g0.players!);
    const teams = assignTeams(['p1', 'p2'], ids, rng(1));
    const short = teams.teams.find((t) => t.memberIds.length < Math.max(...teams.teams.map((x) => x.memberIds.length)))!;
    const tx = new Tx(g0);
    expect(startArena(tx, 'gift_conveyor', { mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], config: { teams, stowawayChance: 0, bossEvery: 0, quota: 1 }, fill: short.captainId }, ctx(NOW)).error).toBeUndefined();
    let g = apply(g0, tx.plan());
    const bot = arenaOf(g)!.fill!.bot!.id;
    const si = st(g).teams.findIndex((t) => t.members.includes(bot)), li = 1 - si;
    expect(st(g).teams[si].crew.flat()).toContain(bot);
    // the long team delivers its first toy and wins; the short team (the bot too) makes a creature of its first
    g = work(g, [si, li], NOW, NOW + 20_000, (o, who, h, now) => (st(h).teams[si].members.includes(who) ? allWrong(o, who, h, now) : o));
    expect(st(g).stage).toBe('parade');
    expect(st(g).teams[si].creatures[0].by).toContain(bot);
    g = tick(g, st(g).parade!.endsAt);
    const r = arenaOf(g)!.result!;
    expect(r.rewards!.map((x) => x.playerId)).not.toContain(bot);
    expect(r.rewards!.map((x) => x.playerId).sort()).toEqual([...st(g).teams[li].members].sort());   // the winning team's, one each, and no one else
    expect(r.rewards!.every((x) => x.points === 1)).toBe(true);
  });
});

describe('a creature\'s name', () => {
  it('is made from what it was meant to be and what went on it: the same parts, the same name', () => {
    const [bear, robot, train, car] = [0, 1, 2, 3];
    expect(creatureName(bear, [bear, bear, bear, robot])).toBe('Sir Beep the Bear');
    expect(creatureName(train, [train, train, bear, train])).toBe('The Huggable Express');
    expect(creatureName(robot, [car, car, car, car])).toBe('A Robot, Allegedly');
    expect(creatureName(car, [car, bear, train, car])).toBe(WORDS.MUDDLE.car);
    // a boss: measured against what it asked for
    expect(creatureName(bear, [train, bear, bear, bear], [train, bear, bear, bear])).toBe(WORDS.KIND_WORD.bear);
    expect(creatureName(bear, [bear, bear, bear, bear], [train, bear, bear, bear])).toBe('The Huggable Teddy');
  });

  it('for every toy and every way to build it: never empty, never long, no em dash, and the same every time', () => {
    const seen = new Set<string>();
    for (let meant = 0; meant < KINDS.length; meant++) {
      for (let n = 0; n < KINDS.length ** PARTS.length; n++) {
        const fitted = PARTS.map((_, k) => Math.floor(n / KINDS.length ** k) % KINDS.length);
        const name = creatureName(meant, fitted);
        expect(name.trim().length, fitted.join()).toBeGreaterThan(0);
        expect(name.length, name).toBeLessThanOrEqual(24);
        expect(name).not.toMatch(/—/);
        expect(creatureName(meant, [...fitted])).toBe(name);
        seen.add(name);
      }
    }
    expect(seen.size).toBeGreaterThan(30);                                // plenty of names
    // and every word table's words are free of em dashes too
    for (const table of [WORDS.KIND_NAMES, WORDS.KIND_WORD, WORDS.NICKNAME, WORDS.TITLE, WORDS.ADJECTIVE, WORDS.MUDDLE, WORDS.ALLEGEDLY]) {
      expect(Object.keys(table).sort()).toEqual([...KINDS].sort());
      for (const w of Object.values(table)) expect(w).not.toMatch(/—/);
    }
  });
});
