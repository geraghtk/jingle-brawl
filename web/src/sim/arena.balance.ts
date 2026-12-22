// What every mini-game must manage, checked the same way for each: it always ends, it names a winner, neither
// seat is the better one, a family table gets through it, a phone dropping out does not break it, and quicker
// hands do better. A new game is covered the day it is registered. What is known to be off today is written as a
// WANTED test (`it.fails`): it passes while the problem is there and fails the day it is gone, so it is turned into
// a plain test then. A game's own numbers are in its own file (towerproto-*.balance.ts).
import { describe, expect, it } from 'vitest';
import type { MatchMode } from '../core/minigames/contracts';
import { registered } from '../core/minigames/registry';
import { PEOPLE, playMany, say, simGame } from './arena-sim';
import type { Person, Played } from './arena-sim';

/** How many games of each kind (a slow game gets fewer; `said` in the log shows how sure each share then is). */
const GAMES: Record<string, number> = { elf_tower_wars: 240, mecha_santa: 120, north_pole_snowboard_cross: 60 };
const games = (id: string) => GAMES[id] ?? 200;
/** What is known to be off, by game and mode, and what the numbers were when it was written down. */
const KNOWN: Record<string, { sides?: string; quick?: string }> = {
  // (the same finding as towerproto-choices.balance.ts, "quicker hands win")
  'elf_tower_wars captain_teams': { quick: 'the quicker team falls short of the advantage target' },
};

/** Four minutes, but for the Snowboard Cross knockout: everyone rides, race by race, and six riders take five races
 *  (its band by table size is in snowcross.balance.ts). */
const LONGEST = (k: { key: string }) => (k.key === 'north_pole_snowboard_cross captain_teams' ? 480 : 240);
const KINDS = registered().flatMap((d) => d.supportedModes.map((mode) => ({ id: d.id, mode, key: `${d.id} ${mode}`, players: (mode === 'captain_teams' ? [3, 3] : mode === 'direct_duel' ? 2 : 5) as number | [number, number] })));
const DUELS = KINDS.filter((k) => k.mode !== 'free_for_all');
const cache = new Map<string, Played>();
const once = (label: string, make: () => Played) => { if (!cache.has(label)) cache.set(label, say(label, make())); return cache.get(label)!; };
type Kind = (typeof KINDS)[number];
/** Which side a seat is on: 0 the first duelist or the first captain's team, 1 the second, 2 anyone else. */
const side = (seat: number, team: 0 | 1 | null) => (team != null ? team : seat === 0 ? 0 : seat === 1 ? 1 : 2);
const quick: Person = { react: 400, spread: 1 }, slow: Person = { react: 1400, spread: 1 };

const steady = (k: Kind) => once(`${k.key}: a steady table`, () => playMany({ gameId: k.id, mode: k.mode as MatchMode, players: k.players, games: games(k.id) }));
const family = (k: Kind) => once(`${k.key}: a family table`, () => playMany({ gameId: k.id, mode: k.mode as MatchMode, players: k.players, games: Math.round(games(k.id) / 2), people: 'family', from: 5000 }));
const quickA = (k: Kind) => once(`${k.key}: A quick, B slow`, () => playMany({ gameId: k.id, mode: k.mode as MatchMode, players: k.players, games: Math.round(games(k.id) / 2), from: 7000, people: (s, _i, t) => [quick, slow, PEOPLE.steady][side(s, t)] }));
const quickB = (k: Kind) => once(`${k.key}: A slow, B quick`, () => playMany({ gameId: k.id, mode: k.mode as MatchMode, players: k.players, games: Math.round(games(k.id) / 2), from: 7000, people: (s, _i, t) => [slow, quick, PEOPLE.steady][side(s, t)] }));
const dropped = (k: Kind) => once(`${k.key}: a phone drops out for 20 s`, () => playMany({ gameId: k.id, mode: k.mode as MatchMode, players: k.players, games: 30, from: 9000, people: (s) => (s === 2 ? { ...PEOPLE.steady, drop: { at: 15_000, for: 20_000 } } : PEOPLE.steady) }));

describe.each(KINDS)('$id, $mode', (k) => {
  it('always ends by itself, and the room refuses next to none of what a simulated hand presses', () => {
    const r = steady(k);
    expect(r.stuck).toBe(0);
    expect(r.refused).toBeLessThanOrEqual(0.05);
    expect(r.pressesEach).toBeGreaterThan(1);                             // (everyone has something to do)
  });
  it('the same seed plays the same game', () => {
    const one = () => { const g = simGame({ gameId: k.id, mode: k.mode as MatchMode, players: k.players, seed: 11 }); return [g.winner, g.reason, g.ms, g.presses]; };
    expect(one()).toEqual(one());
  });
  it(`nobody waits long: nine games in ten are over inside ${LONGEST(k) / 60} minutes`, () => {
    expect(steady(k).secsHi).toBeLessThanOrEqual(LONGEST(k));
  });
  it('a family table (children, a grandparent, someone not looking) gets through it too', () => {
    const r = family(k);
    expect(r.stuck).toBe(0);
    if (k.mode !== 'free_for_all') expect(r.none.p).toBeLessThanOrEqual(0.05);
  });
});

describe.each(DUELS)('$id, $mode: a duel', (k) => {
  it('names a winner: at most 3 games in 100 are left to the host', () => {
    expect(steady(k).none.p).toBeLessThanOrEqual(0.03);
  });
  const known = KNOWN[k.key] || {};
  (known.sides ? it.fails : it)(`${known.sides ? `WANTED (today ${known.sides}): ` : ''}neither seat is the better one: the first duelist or captain wins 40 to 60 games in 100`, () => {
    const r = steady(k);
    expect(r.a.p).toBeGreaterThanOrEqual(0.4); expect(r.a.p).toBeLessThanOrEqual(0.6);
  });
  it('a family table is as fair: 35 to 65', () => {
    const r = family(k);
    expect(r.a.p).toBeGreaterThanOrEqual(0.35); expect(r.a.p).toBeLessThanOrEqual(0.65);
  });
  (known.quick ? it.fails : it)(`${known.quick ? `WANTED (today ${known.quick}): ` : ''}quicker hands do better: reacting in 0.4 s against 1.4 s wins 55 games in 100 or more, from either seat`, () => {
    expect(quickA(k).a.p).toBeGreaterThanOrEqual(0.55);
    expect(quickB(k).b.p).toBeGreaterThanOrEqual(0.55);
  });
  it('quick against slow is the same contest from either seat (within 15 games in 100)', () => {
    expect(Math.abs(quickA(k).a.p - quickB(k).b.p)).toBeLessThanOrEqual(0.15);
  });
});

describe.each(KINDS.filter((k) => k.mode !== 'direct_duel'))('$id, $mode: a phone drops out', (k) => {
  it('a player (not a duelist) losing the room for 20 seconds does not stop the game or its winner', () => {
    const r = dropped(k);
    expect(r.stuck).toBe(0);
    if (k.mode !== 'free_for_all') expect(r.none.p).toBeLessThanOrEqual(0.1);
  });
});

describe.each(KINDS.filter((k) => k.mode === 'free_for_all'))('$id, free for all', (k) => {
  it('every game is settled (it names its winners, or as the Gremlin does the one who lost)', () => {
    for (const g of steady(k).all) expect(g.status, `seed ${g.seed}`).toBe('resolved');
  });
});
