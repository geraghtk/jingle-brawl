// A mini-game holds so many people. At a bigger table the duelists always play, the other places go to whoever has
// sat out the most (people before bots), and everyone else watches and may back a duelist.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import * as G from './duelgame';
import { GAMES } from './party';
import type { PartyGame } from './party';
import { startPartyGame } from './partyflow';
import { withSeries } from './minigames/ceremony';
import { registered } from './minigames/registry';
import { arenaOf } from './minigames/runtime';
import { announcedWinner, projectGame } from './projection';
import { rng } from './rng';
import { atTable, fairRoster } from './roster';
import { seriesView } from './series';
import { apply, NOW, table } from './testkit';
import { Tx } from './tx';
import type { Game, Settings } from './types';

/** p1 (defender) vs p2 (challenger) at a table of `n`. */
function duel(n: number, settings: Settings = {}): Game {
  const g = table(n, { duelPick: 'defender', duelTableGames: 'off', duelGames: [], voteWindow: 0, ...settings });
  g.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
  g.players!.p1.giftId = 'gA';
  g.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2 };
  return g;
}
const ctx = (seed = 3) => ({ now: NOW, rng: rng(seed) });

describe('every game the table plays says how many it holds', () => {
  it('a game with jobs or passing has a limit; one where everybody plays their own game has none', () => {
    const max = (id: string) => G.maxPlayers(id);
    // four parts a robot, four stations a belt, eight posts a team's half (four elves a side): two crews of four,
    // and a bigger table plays best of three
    for (const id of ['mecha_santa', 'gift_conveyor', 'elf_tower_wars']) { expect(max(id), id).toBe(8); expect(G.seriesOf(id), id).toBe(3); }
    expect(max('pass_the_gremlin')).toBe(8);
    expect(max('sketch_off')).toBe(15);
    // nobody waits on anybody: the whole table, however big
    for (const id of ['whack_elf', 'reindeer_ring_toss', 'draw_off', 'nutcracker_knockout']) expect(max(id), id).toBeUndefined();
    for (const id of ['pass_the_gremlin', 'sketch_off', 'whack_elf']) expect(G.seriesOf(id), id).toBeUndefined();
    // a team game never holds an odd number, and every limit leaves room beside the duelists
    for (const d of registered()) if (d.maxPlayers != null) { expect(d.maxPlayers, d.id).toBeGreaterThanOrEqual(4); if (d.supportedModes.includes('captain_teams')) expect(d.maxPlayers % 2, d.id).toBe(0); }
  });
  it('in words: a table that fits says everyone plays, a bigger one says how many and what the rest do', () => {
    expect(G.whoPlaysLine('pass_the_gremlin', 6)).toBe('everyone plays');
    expect(G.whoPlaysLine('pass_the_gremlin', 12)).toBe('8 play, the rest back a side');
    expect(G.whoPlaysLine('reindeer_ring_toss', 40)).toBe('everyone plays');
    expect(G.whoPlaysLine('whack_elf', 40)).toBe('everyone plays');
    expect(G.whoPlaysLine('elf_tower_wars', 12)).toBe('in teams: best of 3, 8 a round, a new crew each round');
    expect(G.whoPlaysLine('gift_conveyor', 8)).toBe('in teams: everyone plays');
    expect(G.whoPlaysLine('gift_conveyor', 12)).toBe('in teams: best of 3, 8 a round, a new crew each round');
    expect(G.whoPlaysLine('nutcracker_knockout', 12)).toBe('just the two duelists');
  });
});

describe('the fair pick', () => {
  it('a table that fits has no roster', () => {
    expect(fairRoster(table(8), ['p1', 'p2'], 8)).toBeNull();
    expect(fairRoster(table(30), ['p1', 'p2'], undefined)).toBeNull();
  });
  it('the people it is about always play, even with their phone away; nobody else whose phone is away does', () => {
    const g = table(12);
    g.players!.p1.connected = false; g.players!.p5.connected = false;
    const r = fairRoster(g, ['p1', 'p2'], 8)!;
    expect(r).toHaveLength(8);
    expect(r.slice(0, 2)).toEqual(['p1', 'p2']);
    expect(r).not.toContain('p5');
  });
  it('whoever has sat out the most plays next, and people come before bots', () => {
    const g = table(12);
    g.satOut = { p11: 2, p12: 2, p10: 1 };
    for (const id of ['p3', 'p4']) g.players![id].isBot = true;
    const r = fairRoster(g, ['p1', 'p2'], 5)!;
    expect(r).toEqual(['p1', 'p2', expect.any(String), expect.any(String), 'p10']);
    expect([...r.slice(2, 4)].sort()).toEqual(['p11', 'p12']);
    const full = fairRoster(g, ['p1', 'p2'], 10)!;
    expect(full).toHaveLength(10);
    expect(full.filter((id) => g.players![id].isBot)).toEqual([]);   // ten places, ten people: the two bots sit out
  });
  it('over a night of capped games nobody sits out two more than anybody else', () => {
    let g = duel(14, { duelAppGames: ['pass_the_gremlin'] });
    const turn = g.currentTurn!;
    for (let i = 0; i < 12; i++) {
      g.currentTurn = { ...turn, giftId: `g${i}` };
      g = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
      expect(g.currentTurn!.duelRoster).toHaveLength(8);
      g = apply(g, G.startDuelApp(g, ctx(i)));
      expect([...g.arena!.participants].sort()).toEqual([...g.currentTurn!.duelRoster!].sort());
      g.arena = null; g.arenaView = null;
    }
    const sat = Object.keys(g.players!).filter((id) => id !== 'p1' && id !== 'p2').map((id) => g.satOut?.[id] || 0);
    expect(Math.max(...sat) - Math.min(...sat)).toBeLessThanOrEqual(1);
    expect(g.satOut?.p1 ?? 0).toBe(0);   // the duelists never sat out
  });
});

describe('a duel whose game holds fewer than the table', () => {
  it('the roster is fixed when the game is picked or spun, and only for a game the table plays', () => {
    const g0 = duel(12, { duelAppGames: ['pass_the_gremlin'] });
    const picked = apply(g0, G.chooseDuelGame(g0, 'p1', 0, NOW));
    expect(picked.currentTurn!.duelRoster).toHaveLength(8);
    expect(picked.currentTurn!.duelRoster!.slice(0, 2)).toEqual(['p2', 'p1']);
    const spun = apply(g0, G.spinDuelGame(g0, ctx()));
    expect(spun.currentTurn!.duelRoster).toHaveLength(8);
    const small = duel(6, { duelAppGames: ['pass_the_gremlin'] });
    expect(apply(small, G.chooseDuelGame(small, 'p1', 0, NOW)).currentTurn!.duelRoster).toBeUndefined();
    const two = duel(12, { duelAppGames: ['nutcracker_knockout'] });
    expect(apply(two, G.chooseDuelGame(two, 'p1', 0, NOW)).currentTurn!.duelRoster).toBeUndefined();
  });
  it('a team game deals only the roster into teams', () => {
    let g = duel(14, { duelAppGames: ['elf_tower_wars'] });
    g = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
    expect(g.currentTurn!.duelSeries).toMatchObject({ of: 3, round: 1 });   // four elves a side, a new crew each round
    g = apply(g, G.startDuelApp(g, ctx()));
    expect(g.arena).toMatchObject({ mode: 'captain_teams', duelists: ['p2', 'p1'] });
    expect(g.arena!.participants).toHaveLength(8);
    expect([...g.arena!.participants].sort()).toEqual([...g.currentTurn!.duelRoster!].sort());
    expect(Object.keys(g.satOut || {})).toHaveLength(6);
  });
  it('a party game plays with the roster, and someone who left since is not on it', () => {
    let g = duel(18, { duelAppGames: ['sketch_off'] });
    g = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
    const gone = g.currentTurn!.duelRoster![5];
    delete g.players![gone];
    g = apply(g, G.startDuelApp(g, ctx()));
    const mg = g.minigame as PartyGame;
    expect(mg.participants).toHaveLength(GAMES.sketch_off.maxPlayers! - 1);
    expect(mg.participants).not.toContain(gone);
    expect(mg.tiedBidders).toEqual(['p2', 'p1']);
  });
  it('someone sitting it out may stake a chip on the duel; someone playing in it may not', () => {
    let g = duel(14, { duelAppGames: ['pass_the_gremlin'], spectatorBets: 1, voteWindow: 30 });
    g = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
    const roster = g.currentTurn!.duelRoster!;
    const sitter = Object.keys(g.players!).find((id) => !roster.includes(id))!;
    const player = roster[4];
    expect(G.betsOpen(g, sitter)).toBe(true);
    expect(G.betsOpen(g, player)).toBe(false);
    expect(G.betsOpen(g)).toBe(false);
    g = apply(g, A.voteOnDuel(g, sitter, 'p1', NOW));
    g = apply(g, A.voteOnDuel(g, player, 'p1', NOW));
    expect(g.currentTurn!.duelVotes![sitter].stake).toBeGreaterThan(0);
    expect(g.currentTurn!.duelVotes![player].stake).toBe(0);
  });
  it('with too few sitting out for a pool, nobody stakes', () => {
    let g = duel(10, { duelAppGames: ['pass_the_gremlin'], spectatorBets: 1, voteWindow: 30 });   // 8 play, 2 sit out
    g = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
    const roster = g.currentTurn!.duelRoster!;
    const sitter = Object.keys(g.players!).find((id) => !roster.includes(id))!;
    expect(G.betsOpen(g, sitter)).toBe(false);
  });
});

describe('a tie settled by a party game at a big table', () => {
  it('the tied bidders play, the rest of the places are dealt fairly, and the Game Lab is still everyone', () => {
    const g = table(20);
    g.currentTurn = { phase: 'reveal', giftId: 'gA' };
    const tx = new Tx(g);
    startPartyGame(tx, 'sketch_off', 'pick_one', ['p19', 'p20'], ctx());
    const mg = apply(g, tx.plan()).minigame as PartyGame;
    expect(mg.participants).toHaveLength(15);
    expect(mg.participants.slice(0, 2)).toEqual(['p19', 'p20']);
    const lab = new Tx(g);
    startPartyGame(lab, 'sketch_off', 'lab', [], ctx());
    expect((apply(g, lab.plan()).minigame as PartyGame).participants).toHaveLength(20);
    expect(atTable(g, [])).toHaveLength(20);
    // Whack-an-Elf has no limit: all twenty
    const whack = new Tx(g);
    startPartyGame(whack, 'whack_elf', 'pick_one', ['p19', 'p20'], ctx());
    expect((apply(g, whack.plan()).minigame as PartyGame).participants).toHaveLength(20);
  });
});

describe('a team game with jobs at a table too big for it: best of three, a new crew each round', () => {
  /** The round on the table ends with `winner`'s team in front. */
  function ends(g: Game, winner: string): Game {
    const a = arenaOf(g)!;
    const result = { gameId: a.gameId, instanceId: a.instanceId, status: 'resolved' as const, mode: a.mode, winners: [winner], losers: [],
      rewards: a.participants.filter((id) => id !== 'p1' && id !== 'p2').slice(0, 1).map((playerId) => ({ playerId, points: 1 })),
      duel: { duelists: a.duelists!, winningDuelistId: winner, losingDuelistId: winner === 'p1' ? 'p2' : 'p1' } };
    return { ...g, arena: { ...a, lifecycle: 'completed', deadlines: [], result, endedAt: NOW } as never };
  }
  const start = (n: number, app = 'mecha_santa') => {
    let g = duel(n, { duelAppGames: [app] });
    g = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
    return g;
  };
  const crew = (g: Game) => arenaOf(g)!.participants.filter((id) => id !== 'p1' && id !== 'p2');

  it('only at a table bigger than the game holds, and the room says so when the game is picked', () => {
    expect(start(8).currentTurn!.duelSeries).toBeUndefined();
    expect(start(12).currentTurn!.duelSeries).toEqual({ of: 3, toWin: 2, round: 1 });
    expect(start(12, 'gift_conveyor').currentTurn!.duelSeries).toMatchObject({ of: 3 });
    const spun = duel(12, { duelAppGames: ['mecha_santa'] });
    expect(apply(spun, G.spinDuelGame(spun, ctx())).currentTurn!.duelSeries).toMatchObject({ of: 3, round: 1 });
  });

  it('a round won is not the duel: a second round starts with the people who sat the first one out', () => {
    let g = apply(start(14), G.startDuelApp(start(14), ctx()));
    const first = crew(g);
    expect(first).toHaveLength(6);
    g = ends(g, 'p1');
    expect(seriesView(g)).toMatchObject({ round: 1, wins: { p1: 1 }, over: false });
    expect(announcedWinner(g)).toBeNull();                          // no gift promised for one round
    expect(projectGame(g, { kind: 'tv' }, NOW).arenaView!.stakes).toBeUndefined();
    const before = arenaOf(g)!.instanceId;
    g = apply(g, G.afterArena(g, ctx(5)));
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', duelSeries: { round: 2, wins: { p1: 1 } } });
    expect(g.currentTurn!.duelGameWinner).toBeUndefined();
    expect(arenaOf(g)!.instanceId).not.toBe(before);
    expect(arenaOf(g)).toMatchObject({ mode: 'captain_teams', duelists: ['p2', 'p1'], lifecycle: 'active' });
    const second = crew(g);
    expect(second).toHaveLength(6);
    expect(second.filter((id) => first.includes(id))).toEqual([]);   // 12 others, 6 seats: nobody plays twice running
    expect([...g.currentTurn!.duelRoster!].sort()).toEqual([...arenaOf(g)!.participants].sort());
    expect(g.players![first[0]].partyPoints).toBe(1);               // the round's Party points were paid
    // the same round cannot be handed on twice
    expect(G.afterArena(ends(g, 'p1'), ctx()).claim).toBeTruthy();
  });

  it('two rounds to one duelist end it: the duel is theirs, and only then is the gift announced', () => {
    let g = apply(start(14), G.startDuelApp(start(14), ctx()));
    g = apply(ends(g, 'p1'), G.afterArena(ends(g, 'p1'), ctx(5)));
    g = ends(g, 'p1');
    expect(seriesView(g)).toMatchObject({ wins: { p1: 2 }, over: true });
    expect(announcedWinner(g)).toBe('p1');
    g = apply(g, G.afterArena(g, ctx(6)));
    expect(g.arena ?? null).toBeNull();
    expect(g.currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: 'p1' });
  });

  it('one each goes to a third round with a third crew; its winner takes the duel', () => {
    let g = apply(start(20), G.startDuelApp(start(20), ctx()));
    const seen = [...crew(g)];
    g = apply(ends(g, 'p1'), G.afterArena(ends(g, 'p1'), ctx(5)));
    seen.push(...crew(g));
    g = ends(g, 'p2');
    expect(seriesView(g)).toMatchObject({ wins: { p1: 1, p2: 1 }, over: false });
    g = apply(g, G.afterArena(g, ctx(6)));
    expect(g.currentTurn!.duelSeries).toMatchObject({ round: 3, wins: { p1: 1, p2: 1 } });
    seen.push(...crew(g));
    expect(new Set(seen).size).toBe(18);                             // all eighteen guests got a round
    g = ends(g, 'p2');
    g = apply(g, G.afterArena(g, ctx(7)));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: 'p2' });
  });

  it('a round nobody won, or one the host stopped, goes back to the host as before', () => {
    let g = apply(start(14), G.startDuelApp(start(14), ctx()));
    const a = arenaOf(g)!;
    g = { ...g, arena: { ...a, lifecycle: 'completed', result: { gameId: a.gameId, instanceId: a.instanceId, status: 'no_contest', mode: a.mode, winners: [], losers: [], reason: 'stopped' } } as never };
    g = apply(g, G.afterArena(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', duelGameOutcome: { status: 'no_contest' } });
  });

  it('no chips ride on a series: most of the table plays in it', () => {
    const g = duel(16, { duelAppGames: ['mecha_santa'], spectatorBets: 1, voteWindow: 30 });
    const picked = apply(g, G.chooseDuelGame(g, 'p1', 0, NOW));
    const sitter = Object.keys(picked.players!).find((id) => !picked.currentTurn!.duelRoster!.includes(id))!;
    expect(G.betsOpen(picked, sitter)).toBe(false);
  });

  it('the ending says whose round it was and the score; the last one says the duel', () => {
    const name = (id: string) => ({ p1: 'Ana', p2: 'Ben' } as Record<string, string>)[id] || id;
    const c = { tone: 'win' as const, headline: "Ana's team wins!", sub: 'First over the line', stars: [{ id: 'p1', points: 0 }], also: [], scores: [] };
    const mid = withSeries(c, { round: 1, of: 3, toWin: 2, wins: { p1: 1 }, over: false }, ['p2', 'p1'], name);
    expect(mid.headline).toBe("Round 1 to Ana's team!");
    expect(mid.sub).toBe('Ben 0, Ana 1. First to 2 wins the duel. New crews for round 2!');
    const end = withSeries(c, { round: 3, of: 3, toWin: 2, wins: { p1: 2, p2: 1 }, over: true }, ['p2', 'p1'], name);
    expect(end.headline).toBe("Ana's team wins the duel!");
    expect(end.sub).toBe('Best of 3: Ben 1, Ana 2.');
    const level = { ...c, tone: 'level' as const, stars: [] };
    expect(withSeries(level, { round: 1, of: 3, toWin: 2, wins: {}, over: false }, ['p2', 'p1'], name)).toBe(level);
  });
});
