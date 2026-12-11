// A tied top bid is settled by one of the phone games the host ticked for the night: one that fits how many are
// tied. The tie's winner then duels the Opener (or, after a yield, the two best duel each other), and that duel
// is not the same game again.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import * as G from './duelgame';
import { withTie } from './minigames/ceremony';
import { arenaOf } from './minigames/runtime';
import type { PartyGame } from './party';
import { projectGame } from './projection';
import { rng } from './rng';
import { apply, NOW, table } from './testkit';
import { arenaOver, settlesTie, TIE_FALLBACK, tieGameFor, tieGames, tieView } from './tiegame';
import type { Game, Settings } from './types';

const ctx = (seed = 3) => ({ now: NOW, rng: rng(seed) });

/** p1 opened a gift; `bids` are in and revealed. */
function tied(n: number, bids: Record<string, number>, settings: Settings = {}): Game {
  const g = table(n, settings);
  g.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
  g.players!.p1.giftId = 'gA';
  g.currentTurn = { phase: 'reveal', openerId: 'p1', activePlayerId: 'p1', giftId: 'gA',
    bids: Object.fromEntries(Object.entries(bids).map(([id, amount]) => [id, { amount }])) };
  return g;
}
/** The game in the arena ends: a pair's winner, or everyone's scores. */
function ends(g: Game, o: { winner?: string; scores?: Record<string, number>; status?: 'resolved' | 'no_contest' }): Game {
  const a = arenaOf(g)!;
  const result = { gameId: a.gameId, instanceId: a.instanceId, status: o.status || 'resolved' as const, mode: a.mode, winners: o.winner ? [o.winner] : [], losers: [], reason: 'over',
    ...(o.scores ? { performance: Object.entries(o.scores).map(([playerId, score]) => ({ playerId, score })) } : {}),
    rewards: [{ playerId: a.participants[a.participants.length - 1], points: 1 }],
    ...(a.duelists ? { duel: { duelists: a.duelists, ...(o.winner ? { winningDuelistId: o.winner } : {}) } } : {}) };
  return { ...g, arena: { ...a, lifecycle: 'completed', deadlines: [], result, endedAt: NOW } as never };
}

describe('which games can settle a tie', () => {
  it('a scored game the whole table plays: any number tied; a team or two-player game: a tie of two only', () => {
    for (const app of ['whack_elf', 'sketch_off', 'reindeer_ring_toss']) {
      expect(settlesTie(app, 2, 'pick_one', 8), app).toBe(true);
      expect(settlesTie(app, 5, 'pick_one', 8), app).toBe(true);
      expect(settlesTie(app, 3, 'pick_two', 8), app).toBe(true);
    }
    for (const app of ['gift_conveyor', 'mecha_santa', 'elf_tower_wars', 'nutcracker_knockout', 'pass_the_gremlin']) {
      expect(settlesTie(app, 2, 'pick_one', 8), app).toBe(true);
      expect(settlesTie(app, 3, 'pick_one', 8), app).toBe(false);
      expect(settlesTie(app, 3, 'pick_two', 8), app).toBe(false);
    }
    // a team game needs a table big enough for teams
    expect(settlesTie('mecha_santa', 2, 'pick_one', 3)).toBe(false);
    expect(settlesTie('nutcracker_knockout', 2, 'pick_one', 3)).toBe(true);
    // Snowboard Cross: the team knockout from four, the race of the two below that; never a tie of three
    expect(settlesTie('north_pole_snowboard_cross', 2, 'pick_one', 8)).toBe(true);
    expect(settlesTie('north_pole_snowboard_cross', 2, 'pick_one', 3)).toBe(true);
    expect(settlesTie('north_pole_snowboard_cross', 3, 'pick_one', 8)).toBe(false);
  });
  it('AI Art Critic never settles a tie, ticked or not', () => {
    expect(settlesTie('draw_off', 2, 'pick_one', 8)).toBe(false);
    const g = tied(4, { p2: 2, p3: 2 }, { duelAppGames: ['draw_off'] });
    for (let s = 1; s <= 20; s++) expect(tieGameFor(g, ['p2', 'p3'], 'pick_one', rng(s))).toBe(TIE_FALLBACK);
  });
  it('only games the host ticked, each of them in time, and Whack-an-Elf when nothing ticked fits', () => {
    const g = tied(6, { p2: 2, p3: 2 }, { duelAppGames: ['mecha_santa', 'sketch_off', 'nutcracker_knockout'] });
    expect(tieGames(g, ['p2', 'p3'], 'pick_one').sort()).toEqual(['mecha_santa', 'nutcracker_knockout', 'sketch_off']);
    const seen = new Set<string>();
    for (let s = 1; s <= 60; s++) seen.add(tieGameFor(g, ['p2', 'p3'], 'pick_one', rng(s)));
    expect([...seen].sort()).toEqual(['mecha_santa', 'nutcracker_knockout', 'sketch_off']);
    // three tied: only the scored whole-table game is left
    expect(tieGames(g, ['p2', 'p3', 'p4'], 'pick_one')).toEqual(['sketch_off']);
    const none = tied(6, { p2: 2, p3: 2, p4: 2 }, { duelAppGames: ['nutcracker_knockout'] });
    expect(tieGameFor(none, ['p2', 'p3', 'p4'], 'pick_one', rng(1))).toBe('whack_elf');
    expect(tieGameFor(tied(6, { p2: 2, p3: 2 }, { duelAppGames: [] }), ['p2', 'p3'], 'pick_one', rng(1))).toBe('whack_elf');
  });
});

describe('a tie of two, settled in the arena', () => {
  it('a two-player game: the tied pair play it, and its winner pays their bid and duels the Opener', () => {
    let g = tied(5, { p2: 3, p3: 3, p4: 1 }, { duelAppGames: ['nutcracker_knockout'] });
    g = apply(g, A.hostTieFight(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', tieGame: 'nutcracker_knockout', tieArena: true, tiedBidders: ['p2', 'p3'], minigameGoal: 'pick_one' });
    expect(arenaOf(g)).toMatchObject({ gameId: 'nutcracker_knockout', mode: 'direct_duel', duelists: ['p2', 'p3'], participants: ['p2', 'p3'] });
    // no gift is promised by a tie's game, and its ending says so
    g = ends(g, { winner: 'p3' });
    const view = projectGame(g, { kind: 'tv' }, NOW).arenaView!;
    expect(view.stakes).toBeUndefined();
    expect(view.tie).toEqual({ goal: 'pick_one', tied: ['p2', 'p3'], openerId: 'p1', winners: ['p3'] });
    const chips = g.players!.p3.chips;
    g = apply(g, arenaOver(g, ctx()));
    expect(g.arena ?? null).toBeNull();
    expect(g.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p3', defenderId: 'p1', isYieldDuel: false });
    expect(g.currentTurn!.tieArena).toBeUndefined();
    expect(g.currentTurn!.duelGameWinner).toBeUndefined();          // the tie is not the duel
    expect(g.players!.p3.chips).toBe(chips - 3);
    expect(g.players!.p2.chips).toBe(10);                           // the loser of the tie pays nothing
  });

  it('a team game: the tied pair captain, everyone else is dealt onto a team', () => {
    let g = tied(6, { p2: 2, p3: 2 }, { duelAppGames: ['gift_conveyor'] });
    g = apply(g, A.hostTieFight(g, ctx()));
    expect(arenaOf(g)).toMatchObject({ gameId: 'gift_conveyor', mode: 'captain_teams', duelists: ['p2', 'p3'] });
    expect(arenaOf(g)!.participants).toHaveLength(6);
    g = apply(ends(g, { winner: 'p2' }), arenaOver(ends(g, { winner: 'p2' }), ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p2', defenderId: 'p1' });
  });

  it('the round pays its Party points once, when the tie is handed on', () => {
    let g = tied(5, { p2: 2, p3: 2 }, { duelAppGames: ['pass_the_gremlin'] });
    g = apply(g, A.hostTieFight(g, ctx()));
    expect(arenaOf(g)).toMatchObject({ gameId: 'pass_the_gremlin', mode: 'party_with_duelists', duelists: ['p2', 'p3'] });
    const paid = arenaOf(g)!.participants[arenaOf(g)!.participants.length - 1];
    g = ends(g, { winner: 'p2' });
    const plan = arenaOver(g, ctx());
    expect(plan.claim).toEqual({ path: 'currentTurn/tieDone', value: arenaOf(g)!.instanceId });
    expect(apply(g, plan).players![paid].partyPoints).toBe(1);
  });

  it('a game that could not decide (level, or stopped by the host): the table plays Whack-an-Elf for it', () => {
    let g = tied(5, { p2: 2, p3: 2 }, { duelAppGames: ['nutcracker_knockout'] });
    g = apply(g, A.hostTieFight(g, ctx()));
    g = ends(g, { status: 'no_contest' });
    expect(tieView(g)!.winners).toEqual([]);
    g = apply(g, arenaOver(g, ctx()));
    expect(g.arena ?? null).toBeNull();
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_party', tieGame: 'whack_elf' });
    expect(g.minigame).toMatchObject({ type: 'whack_elf', minigameGoal: 'pick_one', tiedBidders: ['p2', 'p3'] });
  });
});

describe('a tie of three or more', () => {
  it('Ring Toss: everyone throws for themselves and the best-placed tied bidder goes on', () => {
    let g = tied(6, { p2: 2, p3: 2, p4: 2 }, { duelAppGames: ['reindeer_ring_toss', 'mecha_santa', 'nutcracker_knockout'] });
    g = apply(g, A.hostTieFight(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', tieGame: 'reindeer_ring_toss', tieArena: true });
    const a = arenaOf(g)!;
    expect(a.mode).toBe('free_for_all');
    expect(a.duelists).toBeUndefined();
    expect(a.participants).toHaveLength(6);
    // a bystander tops the table: it is still the best of the tied three who goes on
    g = ends(g, { scores: { p5: 30, p2: 4, p3: 11, p4: 7, p1: 0, p6: 2 } });
    expect(tieView(g)!.winners).toEqual(['p3']);
    g = apply(g, arenaOver(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p3', defenderId: 'p1' });
  });

  it('after a yield the two best tied bidders pay half and duel each other', () => {
    let g = tied(6, { p2: 4, p3: 4, p4: 4 }, { duelAppGames: ['reindeer_ring_toss'] });
    g = apply(g, A.hostTieYield(g, ctx()));
    expect(g.currentTurn).toMatchObject({ minigameGoal: 'pick_two', tieArena: true });
    g = ends(g, { scores: { p2: 4, p3: 11, p4: 7, p1: 0, p5: 1, p6: 2 } });
    g = apply(g, arenaOver(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p3', defenderId: 'p4', isYieldDuel: true, yieldingOpener: 'p1' });
    expect([g.players!.p3.chips, g.players!.p4.chips, g.players!.p2.chips]).toEqual([8, 8, 10]);
  });

  it('level scores are split by a steady coin: the same game always sends the same person on', () => {
    let g = tied(6, { p2: 2, p3: 2, p4: 2 }, { duelAppGames: ['reindeer_ring_toss'] });
    g = ends(apply(g, A.hostTieFight(g, ctx())), { scores: { p2: 5, p3: 5, p4: 5 } });
    const w = tieView(g)!.winners;
    expect(w).toHaveLength(1);
    expect(tieView(g)!.winners).toEqual(w);
    expect(['p2', 'p3', 'p4']).toContain(w[0]);
  });

  it('nothing ticked can rank three: a party game, as before', () => {
    let g = tied(6, { p2: 2, p3: 2, p4: 2 }, { duelAppGames: ['mecha_santa', 'nutcracker_knockout'] });
    g = apply(g, A.hostTieFight(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_party', tieGame: 'whack_elf' });
    expect(g.currentTurn!.tieArena).toBeUndefined();
    expect((g.minigame as PartyGame).tiedBidders).toEqual(['p2', 'p3', 'p4']);
  });
});

describe('the duel after a tie', () => {
  const settings: Settings = { duelPick: 'wheel', duelGames: [], duelAppGames: ['nutcracker_knockout', 'whack_elf'] };
  it('is not the game that settled the tie, when there is another', () => {
    let g = tied(5, { p2: 2, p3: 2 }, settings);
    g = apply(g, A.hostTieFight(g, ctx(1)));
    const tie = g.currentTurn!.tieGame!;
    g = { ...g, arena: null, minigame: null, currentTurn: { ...g.currentTurn!, phase: 'duel', challengerId: 'p2', defenderId: 'p1', tieArena: undefined } } as Game;
    expect(G.duelOptions(g).map((o) => o.app)).toEqual(['nutcracker_knockout', 'whack_elf'].filter((a) => a !== tie));
  });
  it('but the only game on the list still comes up', () => {
    const g = tied(5, { p2: 2, p3: 2 }, { ...settings, duelAppGames: ['whack_elf'] });
    const duel = { ...g, currentTurn: { ...g.currentTurn!, phase: 'duel', challengerId: 'p2', defenderId: 'p1', tieGame: 'whack_elf' } } as Game;
    expect(G.duelOptions(duel).map((o) => o.app)).toEqual(['whack_elf']);
  });
});

describe('the ending of a tie game, in words', () => {
  const name = (id: string) => ({ p1: 'Ana', p2: 'Ben', p3: 'Cy' } as Record<string, string>)[id] || id;
  const c = { tone: 'win' as const, headline: 'Ben wins!', sub: 'knockout', stars: [{ id: 'p2', points: 0 }], also: [{ id: 'p5', points: 2 }], scores: [] };
  it('who won the tie and what comes next; never "wins the duel"', () => {
    const one = withTie(c, { goal: 'pick_one', winners: ['p2'] }, name, { opener: 'Ana', gift: 'the Gift A' });
    expect(one).toMatchObject({ tone: 'win', headline: 'Ben wins the tie!', sub: 'Next: a duel with Ana for the Gift A.' });
    expect(one.stars.map((r) => r.id)).toEqual(['p2']);
    expect(one.also.map((r) => r.id)).toEqual(['p5']);
    const two = withTie(c, { goal: 'pick_two', winners: ['p2', 'p3'] }, name);
    expect(two).toMatchObject({ headline: 'Ben and Cy win the tie!', sub: 'Now they duel each other for the gift.' });
  });
  it('undecided: one more game', () => {
    expect(withTie(c, { goal: 'pick_one', winners: [] }, name)).toMatchObject({ tone: 'level', sub: 'One more game settles the tie.', stars: [] });
  });
});
