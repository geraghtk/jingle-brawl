// Which duel gets played: the defender's pick or the wheel, then (for an in-app game) the game decides.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import * as D from './duel';
import * as G from './duelgame';
import { results } from './party';
import type { PartyGame } from './party';
import { advanceParty } from './partyflow';
import { rng } from './rng';
import { apply, NOW, table } from './testkit';
import type { Game, Settings } from './types';

/** p1 (defender) vs p2 (challenger) for gA; p3, p4 watch. */
function duel(settings: Settings = {}, extra: Partial<NonNullable<Game['currentTurn']>> = {}): Game {
  // duelTableGames off: these tests say which in-app games are on (the table's default has its own tests below)
  const g = table(4, { duelPick: 'defender', duelTableGames: 'off', ...settings });
  g.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
  g.players!.p1.giftId = 'gA';
  g.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2, ...extra };
  return g;
}
const ctx = (seed = 3) => ({ now: NOW, rng: rng(seed) });

describe('duel game: what gets played', () => {
  it('the options are the host\'s list plus the in-app games they ticked', () => {
    const g = duel({ duelGames: ['Thumb War', '  ', 'Staring Contest'], duelAppGames: ['whack_elf'] });
    expect(G.duelOptions(g)).toEqual([
      { name: 'Thumb War', kind: 'table' }, { name: 'Staring Contest', kind: 'table' },
      { name: 'Whack-an-Elf', kind: 'app', app: 'whack_elf' },
    ]);
  });

  it('a tiebreak duel never spins an in-app game (its winner goes on to the real duel, it is not settled like one)', () => {
    const g = duel({ duelGames: 'Thumb War', duelAppGames: ['whack_elf'] }, { isTiebreak: true });
    expect(G.duelOptions(g).map((o) => o.name)).toEqual(['Thumb War']);
  });

  it('the list is stored as text, so an emptied list stays empty (RTDB drops empty arrays → defaults)', () => {
    expect(G.duelOptions(duel({ duelGames: 'Thumb War\n\nArm Wrestle ' }))).toEqual([
      { name: 'Thumb War', kind: 'table' }, { name: 'Arm Wrestle', kind: 'table' },
    ]);
    expect(G.duelOptions(duel({ duelGames: '', duelAppGames: ['whack_elf'] })).map((o) => o.name)).toEqual(['Whack-an-Elf']);
  });

  it('a normal duel: the defender picks — nobody else can, and votes wait for the pick', () => {
    let g = duel({ duelGames: ['Thumb War', 'Arm Wrestle'] });
    expect(G.duelGameStep(g)).toBe('picker');
    expect(G.chooseDuelGame(g, 'p2', 0).error).toBe('Not your pick'); // the challenger
    expect(A.voteOnDuel(g, 'p3', 'p1', NOW).error).toBe('Wait until the duel is picked');
    g = apply(g, G.chooseDuelGame(g, 'p1', 1));
    expect(g.currentTurn?.duelGame).toEqual({ name: 'Arm Wrestle', kind: 'table', via: 'picker' });
    expect(G.duelGameStep(g)).toBeNull();
    expect(A.voteOnDuel(g, 'p3', 'p1', NOW).error).toBeUndefined();
  });

  it('a yield duel or a tiebreak has nobody really defending: the wheel picks', () => {
    expect(G.duelGameStep(duel({}, { isYieldDuel: true }))).toBe('wheel');
    expect(G.duelGameStep(duel({}, { isTiebreak: true }))).toBe('wheel');
    expect(G.duelGameStep(duel({ duelPick: 'wheel' }))).toBe('wheel');
    expect(G.chooseDuelGame(duel({}, { isYieldDuel: true }), 'p1', 0).error).toBe('Not your pick');
  });

  it('the wheel records every option and where it landed; the defender may ask for a spin', () => {
    const g0 = duel({ duelGames: ['A', 'B', 'C'] });
    const plan = G.spinDuelGame(g0, ctx(), 'p1');
    const g = apply(g0, plan);
    const w = g.currentTurn!.wheel!;
    expect(w.options.map((o) => o.name)).toEqual(['A', 'B', 'C']);
    expect(g.currentTurn?.duelGame).toEqual({ ...w.options[w.index], via: 'wheel' });
    expect(w.spunAt).toBe(NOW);
    expect(G.spinDuelGame(g0, ctx(), 'p3').error).toBe('Not your pick');
  });

  it('a pick and a spin racing: only the first lands (both claim the duel game)', () => {
    const g0 = duel({ duelGames: ['A', 'B'] });
    const g1 = apply(g0, G.chooseDuelGame(g0, 'p1', 0));
    const g2 = apply(g1, G.spinDuelGame(g0, ctx())); // built from the old state, applied after
    expect(g2.currentTurn?.duelGame?.via).toBe('picker');
    expect(g2.currentTurn?.wheel).toBeUndefined();
  });

  it('"off": people agree on a duel themselves (no pick, no wheel)', () => {
    expect(G.duelGameStep(duel({ duelPick: 'off' }))).toBeNull();
  });

  it('an in-app duel game: everyone plays, the better-placed duellist wins, the duel resolves with them', () => {
    let g = duel({ duelGames: [], duelAppGames: ['whack_elf'], voteWindow: 0 });
    g = apply(g, G.spinDuelGame(g, ctx()));
    expect(g.currentTurn?.duelGame?.app).toBe('whack_elf');
    g = apply(g, G.startDuelApp(g, ctx()));
    expect(g.currentTurn?.phase).toBe('minigame_party');
    const mg = g.minigame as PartyGame;
    expect(mg).toMatchObject({ minigameGoal: 'duel', tiedBidders: ['p2', 'p1'], participants: ['p1', 'p2', 'p3', 'p4'] });
    g = apply(g, advanceParty(g, 'intro', NOW));
    g.minigame = { ...(g.minigame as PartyGame), scores: { p1: { score: 9 }, p2: { score: 4 }, p3: { score: 12 }, p4: { score: 1 } } };
    expect(results(g.minigame as PartyGame).winners).toEqual(['p1']); // p3 scored most but isn't duelling
    g = apply(g, advanceParty(g, 'playing', NOW));
    g = apply(g, advanceParty(g, 'results', NOW));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: 'p1' });
    expect(G.duelAppWinner(g.currentTurn)).toBe('p1');
    g = apply(g, D.resolveDuel(g, 'p1', NOW));
    expect(g.lastDuel).toMatchObject({ winnerId: 'p1', loserId: 'p2' });
    expect(g.players!.p3.partyPoints).toBe(3); // the rest of the table still played for points
  });

  describe('the Under-16 Exception (V2 rules): a duellist under 16 always picks the duel', () => {
    const young = (g: Game, ages: Record<string, number>) => {
      for (const [id, age] of Object.entries(ages)) g.players![id].age = age;
      return g;
    };
    it('an under-16 challenger picks instead of the defender', () => {
      const g = young(duel({ duelGames: 'Thumb War' }), { p2: 12 });
      expect(G.duelPicker(g)).toBe('p2');
      expect(G.chooseDuelGame(g, 'p1', 0).error).toBe('Not your pick');
      expect(apply(g, G.chooseDuelGame(g, 'p2', 0)).currentTurn?.duelGame).toMatchObject({ name: 'Thumb War', via: 'picker' });
    });
    it('both under 16: the youngest picks (a tie: the defender)', () => {
      expect(G.duelPicker(young(duel(), { p1: 14, p2: 9 }))).toBe('p2');
      expect(G.duelPicker(young(duel(), { p1: 10, p2: 10 }))).toBe('p1');
    });
    it('it overrides the wheel too: "always spin", yield duels and tiebreaks', () => {
      expect(G.duelPicker(young(duel({ duelPick: 'wheel' }), { p1: 11 }))).toBe('p1');
      expect(G.duelGameStep(young(duel({}, { isYieldDuel: true }), { p2: 8 }))).toBe('picker');
      expect(G.duelGameStep(young(duel({}, { isTiebreak: true }), { p1: 13 }))).toBe('picker');
    });
    it('the young picker may still hand it to the wheel', () => {
      const g = young(duel({ duelGames: 'A\nB' }, { isYieldDuel: true }), { p2: 8 });
      expect(G.spinDuelGame(g, ctx(), 'p1').error).toBe('Not your pick');
      expect(apply(g, G.spinDuelGame(g, ctx(), 'p2')).currentTurn?.duelGame?.via).toBe('wheel');
    });
    it('16 and over is not "young"; nobody young → the standard rules', () => {
      expect(G.duelPicker(young(duel(), { p2: 16 }))).toBe('p1');
      expect(G.duelGameStep(duel({}, { isYieldDuel: true }))).toBe('wheel');
    });
    it('joining: an age is only kept for under-16s', () => {
      let g: Game = { phase: 'lobby', settings: {} };
      g = apply(g, A.joinPlayer(g, { playerId: 'k', name: 'Kid', uid: 'u', now: NOW, age: 9 }));
      g = apply(g, A.joinPlayer(g, { playerId: 'a', name: 'Adult', uid: 'u', now: NOW, age: 40 }));
      expect(g.players!.k.age).toBe(9);
      expect(g.players!.a.age).toBeUndefined();
    });
  });

  it('an in-app duel game waits for the votes before it starts', () => {
    let g = duel({ duelGames: [], duelAppGames: ['whack_elf'] });
    g = apply(g, G.spinDuelGame(g, ctx()));
    g.currentTurn!.voteEndsAt = NOW + 30000;
    expect(G.startDuelApp(g, ctx()).error).toBe('Waiting for votes');
  });

  describe('whole-table games in regular duels (settings.duelTableGames)', () => {
    const apps = (g: Game) => G.duelOptions(g).filter((o) => o.kind === 'app').map((o) => o.app);

    it('by default every phone game but AI Art Critic comes up, beside the room games; team games wait for a table big enough', () => {
      const g = duel({ duelTableGames: undefined, duelGames: ['Thumb War'] });
      expect(G.duelOptions(g)[0]).toEqual({ name: 'Thumb War', kind: 'table' });
      expect(apps(g).sort()).toEqual(['elf_tower_wars', 'mecha_santa', 'north_pole_snowboard_cross', 'nutcracker_knockout', 'pass_the_gremlin', 'reindeer_ring_toss', 'sketch_off', 'toy_workshop', 'whack_elf']);
      // three at the table: a captain would have no team (Snowboard Cross is then a race of the two)
      delete g.players!.p4;
      expect(apps(g).sort()).toEqual(['north_pole_snowboard_cross', 'nutcracker_knockout', 'pass_the_gremlin', 'reindeer_ring_toss', 'sketch_off', 'whack_elf']);
    });

    it("'teams' keeps it to the team games; 'off' to none; AI Art Critic is never automatic", () => {
      expect(apps(duel({ duelTableGames: 'teams' })).sort()).toEqual(['elf_tower_wars', 'mecha_santa', 'north_pole_snowboard_cross', 'toy_workshop']);
      expect(apps(duel({ duelTableGames: 'off' }))).toEqual([]);
      expect(apps(duel({ duelTableGames: 'all' }))).not.toContain('draw_off');
    });

    it("the host's own ticks win: exactly those games, whatever the table's default", () => {
      expect(apps(duel({ duelTableGames: 'all', duelAppGames: ['whack_elf'] }))).toEqual(['whack_elf']);
      expect(apps(duel({ duelTableGames: 'teams', duelAppGames: [] }))).toEqual([]);
    });

    it('a tiebreak duel has no in-app games, default or not', () => {
      expect(apps(duel({ duelTableGames: 'all' }, { isTiebreak: true }))).toEqual([]);
    });

    it('says who plays each game, from what the game supports', () => {
      expect(G.whoPlays('toy_workshop', 6)).toBe('teams');
      expect(G.whoPlays('reindeer_ring_toss', 6)).toBe('everyone');
      expect(G.whoPlays('reindeer_ring_toss', 2)).toBe('duelists');
      expect(G.whoPlays('whack_elf', 4)).toBe('everyone');
      expect(G.whoPlays('draw_off', 6)).toBe('duelists');
      expect(G.whoPlays(undefined, 6)).toBeNull();
      expect(G.whoPlays('no_such_game', 6)).toBeNull();
    });

    it('Snowboard Cross is a team knockout from four at the table, and a race of the two duelists below that, with no practice round', () => {
      expect(G.whoPlays('north_pole_snowboard_cross', 4)).toBe('teams');
      expect(G.whoPlays('north_pole_snowboard_cross', 3)).toBe('duelists');
      expect(G.whoPlays('elf_tower_wars', 3)).toBe('teams');   // (a team game only: it waits for four)
      const app = 'north_pole_snowboard_cross';
      const pick = { duelGame: { name: app, kind: 'app' as const, app, via: 'picker' as const } };
      const four = apply(duel({ duelGames: [], duelAppGames: [app], practiceRound: true }, pick), G.startDuelApp(duel({ duelGames: [], duelAppGames: [app], practiceRound: true }, pick), ctx()));
      expect(four.arena).toMatchObject({ gameId: app, mode: 'captain_teams' });
      expect(four.arena!.practice).toBeUndefined();
      const g3 = duel({ duelGames: [], duelAppGames: [app] }, pick);
      delete g3.players!.p4;
      expect(G.duelApps(g3)).toEqual([app]);
      const three = apply(g3, G.startDuelApp(g3, ctx()));
      expect(three.arena).toMatchObject({ gameId: app, mode: 'direct_duel', duelists: ['p2', 'p1'] });
      expect([...three.arena!.participants].sort()).toEqual(['p1', 'p2']);
    });

    it('the default team game starts with the duelists as captains and everyone dealt in', () => {
      const g0 = duel({ duelTableGames: undefined, duelGames: [] });
      const picked = apply(g0, G.chooseDuelGame(g0, 'p1', 0));
      expect(picked.currentTurn!.duelGame).toMatchObject({ app: 'toy_workshop', via: 'picker' });
      const g = apply(picked, G.startDuelApp(picked, ctx()));
      expect(g.arena).toMatchObject({ mode: 'captain_teams', duelists: ['p2', 'p1'] });
      expect([...g.arena!.participants].sort()).toEqual(['p1', 'p2', 'p3', 'p4']);
    });
  });

  it('a duelist whose phone is away still plays the whole-table game (they would lose the gift without a turn)', () => {
    for (const app of ['reindeer_ring_toss', 'pass_the_gremlin']) {
      const g0 = duel({ duelGames: [], duelAppGames: [app] }, { duelGame: { name: app, kind: 'app', app, via: 'picker' } });
      g0.players!.p1.connected = false;                       // the defender's phone dropped
      const g = apply(g0, G.startDuelApp(g0, ctx()));
      expect(g.arena!.mode, app).toBe('party_with_duelists');
      expect([...g.arena!.participants].sort(), app).toEqual(['p1', 'p2', 'p3', 'p4']);
      expect(g.arena!.duelists, app).toEqual(['p2', 'p1']);
    }
    // two away of four, one of them a duelist: still everyone-plays (the two duelists and one bystander)
    const g0 = duel({ duelGames: [], duelAppGames: ['reindeer_ring_toss'] }, { duelGame: { name: 'x', kind: 'app', app: 'reindeer_ring_toss', via: 'picker' } });
    g0.players!.p1.connected = false;
    g0.players!.p4.connected = false;
    expect([...apply(g0, G.startDuelApp(g0, ctx())).arena!.participants].sort()).toEqual(['p1', 'p2', 'p3']);
  });
});

describe('fights in the room (`fightGames: room`)', () => {
  const room = (s: Settings = {}, extra = {}) => duel({ fightGames: 'room', duelGames: 'Thumb War\nArm Wrestle\nDance-Off', duelAppGames: ['whack_elf', 'draw_off'], ...s }, extra);
  const names = (g: Game) => G.duelOptions(g).map((o) => o.name);
  it('only room duels are on the list; a game made without the setting keeps every ticked game', () => {
    expect(names(room())).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off']);
    expect(names(room({ fightGames: undefined }))).toHaveLength(5);
  });
  it("a yield duel has the phones' games on the wheel too, and paper still waits its turn", () => {
    const yielded = { isYieldDuel: true };
    expect(names(room({}, yielded))).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off', 'Whack-an-Elf', 'AI Art Critic']);
    expect(G.duelPicker(room({}, yielded))).toBeNull();
    const spent = { ...room({ criticDraw: 'paper' }, yielded), roomPlayed: ['AI Art Critic'] } as Game;
    expect(names(spent)).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off', 'Whack-an-Elf']);
    expect(names(room({ duelAppGames: [] }, yielded))).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off']);   // (nothing ticked on the phones)
  });
  it("with no room duel ticked, or a bot in the fight, it is one of the phones' games", () => {
    expect(names(room({ duelGames: '' }))).toEqual(['Whack-an-Elf', 'AI Art Critic']);
    const g = room();
    g.players!.p2.isBot = true;
    expect(G.duelOptions(g).every((o) => o.kind === 'app')).toBe(true);
  });
  it('AI Art Critic drawn on paper is one of the fights in the room, in its turn; with a bot, or only on the phones, it is not', () => {
    let g = room({ criticDraw: 'paper' });
    expect(names(g)).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off', 'AI Art Critic']);
    expect(names(room({ criticDraw: 'paper', duelAppGames: ['whack_elf'] }))).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off']);   // not ticked
    expect(names(room({ criticDraw: 'paper', duelGames: '' }))).toEqual(['AI Art Critic']);
    const tie = room({ criticDraw: 'paper' }, { isTiebreak: true });
    expect(names(tie)).not.toContain('AI Art Critic');
    g = apply(g, G.chooseDuelGame(g, 'p1', 3));
    expect(g.currentTurn!.duelGame).toMatchObject({ kind: 'app', app: 'draw_off' });
    g = { ...g, currentTurn: { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2 } };
    expect(names(g)).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off']);                       // it has had its turn
  });
  it('a classic game has no ties or bonus rounds for the phones, so it keeps them in its duels', () => {
    expect(names(room({ style: 'classic_duels' }))).toContain('Whack-an-Elf');
  });
  it('a game fought is off the list until every one has had its turn, picked or spun', () => {
    let g = room();
    const again = () => { g = { ...g, currentTurn: { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2 } }; };
    g = apply(g, G.chooseDuelGame(g, 'p1', 1));
    again();
    expect(names(g)).toEqual(['Thumb War', 'Dance-Off']);
    g = apply(g, G.spinDuelGame(g, ctx(), 'p1'));
    const spun = g.currentTurn!.duelGame!.name;
    again();
    expect(names(g)).toHaveLength(1);
    expect(names(g)).not.toContain(spun);
    g = apply(g, G.chooseDuelGame(g, 'p1', 0));
    again();
    expect(names(g)).toEqual(['Thumb War', 'Arm Wrestle', 'Dance-Off']);
  });
});
