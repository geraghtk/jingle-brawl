// Bonus rounds (core/bonus.ts): a game for Party points alone, added between turns when the game is on course to end
// well short of the length it aims for.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { autoMinutes, BONUS_CONFIG, bonusDue, bonusGames, bonusOutlook, bonusOver, lengthOf, queueBonus, startBonus, targetMinutes } from './bonus';
import { resolveDuel } from './duel';
import { hostAuto } from './hostauto';
import { parseIntent } from './intents';
import { advanceParty } from './partyflow';
import type { PartyGame } from './party';
import { config, sanitizeSettings } from './settings';
import { HOST, isOffered, perform } from './table';
import { apply, ctx, NOW, table } from './testkit';
import type { Game, Settings } from './types';
import { STANDINGS_MS } from './standings';
import { GAMES } from './party';
import { registered } from './minigames/registry';
import { simGame } from '../sim/arena-sim';

const MIN = 60_000;
/** A full game of `n`, started `agoMin` minutes ago, with `opened` gifts open and nothing on. */
function mid(n: number, opened: number, agoMin: number, settings: Settings = {}): Game {
  const g = table(n, { autoDraw: true, duelAppGames: ['whack_elf', 'mecha_santa', 'nutcracker_knockout', 'draw_off'], ...settings });
  for (let i = 1; i <= opened; i++) { g.gifts![`g${i}`] = { name: `Gift ${i}`, ownerId: `p${i}`, naughtyLevel: 0 }; g.players![`p${i}`].giftId = `g${i}`; }
  return { ...g, startedAt: NOW - agoMin * MIN };
}
const run = (g: Game, at = NOW) => { const step = hostAuto(g).find((s) => s.key.startsWith('bonusq') || s.key.startsWith('autodraw'))!; return apply(g, step.run(g, { now: at, rng: ctx().rng })); };

describe('the length a game aims for', () => {
  it('automatic is about seven and a half minutes a player, between 30 and 90: eight players, an hour', () => {
    expect([2, 4, 6, 8, 10, 12, 15, 30].map(autoMinutes)).toEqual([30, 30, 45, 60, 75, 90, 90, 90]);
    expect(config({}).gameLength).toBe('auto');
    expect(targetMinutes(mid(8, 1, 0))).toBe(60);
    expect(targetMinutes(mid(8, 1, 0, { gameLength: 45 }))).toBe(45);
    expect(targetMinutes(mid(8, 1, 0, { gameLength: 'off' }))).toBeNull();
  });
  it('a stranger may ask for a length within reason, and nothing else', () => {
    expect(sanitizeSettings({ gameLength: 'off' })).toEqual({ gameLength: 'off' });
    expect(sanitizeSettings({ gameLength: 9999 })).toEqual({ gameLength: 240 });
    expect(sanitizeSettings({ gameLength: 'forever' })).toEqual({});
    expect(config({ gameLength: 'forever' as never }).gameLength).toBe('auto');
  });
  it('the guess is the time played plus the gifts still wrapped at the pace so far, bonus time left out of the pace', () => {
    const o = bonusOutlook(mid(8, 4, 12), NOW)!;
    expect(Math.round(o.elapsed / MIN)).toBe(12);
    expect(Math.round(o.projected / MIN)).toBe(24);              // (12 + 6) min over 6 turns = 3 a turn; 4 to go
    expect(Math.round(o.gap / MIN)).toBe(36);
    const withRounds = { ...mid(8, 4, 20), bonus: { ms: 8 * MIN } };
    expect(Math.round(bonusOutlook(withRounds, NOW)!.projected / MIN)).toBe(32);   // 20 so far + 4 turns at 3
    expect(bonusOutlook({ ...mid(8, 4, 12), startedAt: null }, NOW)).toBeNull();
  });
});

describe('which games', () => {
  it('the ticked games the whole table plays, team games from four players; never the two-player ones or AI Art Critic', () => {
    expect(bonusGames(mid(8, 1, 0))).toEqual(['whack_elf', 'mecha_santa']);
    expect(bonusGames(mid(3, 1, 0))).toEqual(['whack_elf']);
    expect(bonusGames(mid(8, 1, 0, { duelAppGames: ['nutcracker_knockout'] }))).toEqual([]);
    expect(bonusGames(mid(2, 1, 0, { duelAppGames: ['sketch_off', 'reindeer_ring_toss'] }))).toEqual(['reindeer_ring_toss']);   // (a vote needs three)
  });
});

describe('when the room adds one', () => {
  it('between turns, when the game is on course to end well short', () => {
    expect(bonusDue({ ...mid(8, 2, 6), bonus: { quiet: 1 } }, NOW)).toBe(true);
  });
  it('not before the first gift, not once every gift is open, not during a turn, not without a start time', () => {
    expect(bonusDue(mid(8, 0, 1), NOW)).toBe(false);
    expect(bonusDue({ ...mid(8, 8, 10), bonus: { quiet: 1 } }, NOW)).toBe(false);
    expect(bonusDue({ ...mid(8, 8, 10), bonus: { queued: { on: true } } }, NOW)).toBe(true);   // (but one the host asked for is still played)
    expect(bonusDue({ ...mid(8, 2, 6), currentTurn: { phase: 'bidding' } }, NOW)).toBe(false);
    expect(bonusDue({ ...mid(8, 2, 6), startedAt: null }, NOW)).toBe(false);
  });
  it('not when the game is on pace or running long, and not when the host said no', () => {
    expect(bonusDue({ ...mid(8, 4, 40), bonus: { quiet: 1, count: 1 } }, NOW)).toBe(false);        // 40 min for four gifts: it will run past the hour
    expect(bonusDue({ ...mid(8, 2, 6, { gameLength: 'off' }), bonus: { quiet: 1 } }, NOW)).toBe(false);
    expect(bonusDue({ ...mid(8, 2, 6), bonus: { quiet: 1, length: 'off' } }, NOW)).toBe(false);
  });
  it('at most one between two gifts', () => {
    expect(bonusDue({ ...mid(8, 2, 6), bonus: { quiet: 1, atOpened: 2 } }, NOW)).toBe(false);
    expect(bonusDue({ ...mid(8, 3, 9), bonus: { quiet: 1, atOpened: 2 } }, NOW)).toBe(true);
  });
  it('after a turn that had its duel it holds off unless well behind', () => {
    const close = { ...mid(8, 6, 46) };                              // about three minutes short: room for a short round, not for two
    expect(Math.round(bonusOutlook(close, NOW)!.gap / MIN)).toBe(1);
    const behind = (quiet: number) => ({ ...mid(8, 4, 23.5, { gameLength: 45 }), bonus: { quiet, count: 1 } });   // about two minutes short of 45: room for one short round, not two
    expect(bonusDue(behind(1), NOW)).toBe(true);
    expect(bonusDue(behind(0), NOW)).toBe(false);
  });
  it('one at least, once half the gifts are open, however long the game is running; unless the host said no', () => {
    expect(bonusDue({ ...mid(8, 3, 40), bonus: { quiet: 0 } }, NOW)).toBe(false);
    expect(bonusDue({ ...mid(8, 4, 40), bonus: { quiet: 0 } }, NOW)).toBe(true);
    expect(bonusDue({ ...mid(8, 5, 60), bonus: { quiet: 0, count: 1, atOpened: 4 } }, NOW)).toBe(false);   // (it has had it)
    expect(bonusDue({ ...mid(8, 4, 40), bonus: { quiet: 0, length: 'off' } }, NOW)).toBe(false);
  });
  it('neither classic game has them', () => {
    for (const style of ['classic', 'classic_duels'] as const) expect(bonusDue({ ...mid(8, 2, 6, { style }), bonus: { quiet: 1 } }, NOW)).toBe(false);
  });
  it('a turn with no duel is counted, and a duel clears the count', () => {
    let g = mid(4, 0, 1);
    g = apply(g, A.drawGift(g, 'Socks', 'gx', ctx()));
    g = apply(g, A.skipBidding(g));
    g = apply(g, A.keepGift(g));
    expect(g.bonus?.quiet).toBe(1);
    g = { ...g, currentTurn: { phase: 'duel', challengerId: 'p2', defenderId: 'p3', giftId: 'gx', pot: 0 } };
    g = apply(g, resolveDuel(g, 'p2', NOW));
    expect(g.bonus?.quiet).toBe(0);
  });
});

describe('a round', () => {
  it("the room's own step plays it in place of the draw, then draws once it is over", () => {
    let g: Game = { ...mid(8, 2, 6, { duelAppGames: ['whack_elf'] }), bonus: { quiet: 1 } };
    g = run(g);
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_party', bonus: { gameId: 'whack_elf' } });
    expect((g.minigame as PartyGame)).toMatchObject({ type: 'whack_elf', minigameGoal: 'bonus', prize: 'points' });
    expect((g.minigame as PartyGame).participants).toHaveLength(8);
    expect(g.bonus).toMatchObject({ count: 1, last: 'whack_elf', atOpened: 2 });
    // it plays out: top three score 3, 2, 1 Party points and nobody gets a chip
    g = apply(g, advanceParty(g, 'intro', NOW));
    g = { ...g, minigame: { ...(g.minigame as PartyGame), scores: { p1: { score: 9, final: true }, p2: { score: 7, final: true }, p3: { score: 5, final: true }, p4: { score: 1, final: true } } } };
    g = apply(g, advanceParty(g, 'playing', NOW + 30_000));
    expect([g.players!.p1.partyPoints, g.players!.p2.partyPoints, g.players!.p3.partyPoints, g.players!.p4.partyPoints ?? 0]).toEqual([3, 2, 1, 0]);
    expect(Object.values(g.players!).every((p) => p.chips === 10)).toBe(true);
    g = apply(g, advanceParty(g, 'results', NOW + 40_000));
    expect(g.currentTurn).toBeUndefined();
    expect(g.minigame).toBeUndefined();
    expect(g.bonus!.ms).toBe(40_000);
    // the points moved the board: it is shown first (core/standings.ts), and the next name waits for it
    expect(hostAuto(g).some((s) => s.key.startsWith('autodraw') || s.key.startsWith('bonusq'))).toBe(false);
    const board = hostAuto(g).find((s) => s.key.startsWith('standings'))!;
    g = apply(g, board.run(g, { now: NOW + 40_500, rng: ctx().rng }));
    expect(g.standings).toMatchObject({ at: NOW + 40_500, now: { p1: 3, p2: 2, p3: 1 } });
    expect(hostAuto(g).find((s) => s.key.startsWith('autodraw'))!.at).toBe(NOW + 40_500 + STANDINGS_MS);
    // the same gap between gifts gets no second round: the next name is drawn
    const after = run(g, NOW + 41_000 + STANDINGS_MS);
    expect(after.currentTurn?.phase).toBe('naming');
  });
  it('the step has a new key after a round, so the room runs it again', () => {
    const g = { ...mid(8, 2, 6), bonus: { quiet: 1 } };
    const key = (x: Game) => hostAuto(x).find((s) => s.key.startsWith('autodraw'))!.key;
    expect(key({ ...g, bonus: { ...g.bonus, count: 1 } })).not.toBe(key(g));
  });
  it('a team game deals two teams with two of the players as captains, and pays its points at the end', () => {
    let g: Game = { ...mid(8, 2, 6, { duelAppGames: ['mecha_santa'] }), bonus: { quiet: 1 } };
    g = apply(g, startBonus(g, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', bonus: { gameId: 'mecha_santa' } });
    expect(g.arena).toMatchObject({ gameId: 'mecha_santa', mode: 'captain_teams' });
    expect(g.arena!.participants).toHaveLength(8);
    expect(g.arena!.duelists).toHaveLength(2);
    // its ending: points to whoever the game rewards, then the table is free again (no duel follows)
    g = { ...g, arena: { ...g.arena!, lifecycle: 'completed', endedAt: NOW + 60_000, result: { status: 'resolved', mode: 'captain_teams', rewards: [{ playerId: 'p1', points: 1 }, { playerId: 'p2', points: 1 }] } as never } };
    g = apply(g, bonusOver(g, NOW + 70_000));
    expect(g.currentTurn).toBeUndefined();
    expect(g.arena).toBeUndefined();
    expect([g.players!.p1.partyPoints, g.players!.p2.partyPoints, g.players!.p3.partyPoints ?? 0]).toEqual([1, 1, 0]);
    expect(Object.values(g.players!).every((p) => !p.duelsFought && !p.duelWins)).toBe(true);
  });
  // (Pass the Gremlin and Ring Toss paid nobody as a bonus round: they paid only the table round a duel)
  it('every game a bonus round can be pays somebody Party points', () => {
    const all = bonusGames(mid(8, 2, 6, { duelAppGames: [...registered().map((d) => d.id), ...Object.keys(GAMES)] as never }));
    expect(all).toEqual(expect.arrayContaining(['pass_the_gremlin', 'reindeer_ring_toss', 'mecha_santa', 'whack_elf']));
    for (const app of all.filter((a) => !(a in GAMES))) {
      const g = apply({ ...mid(8, 2, 6, { duelAppGames: [app] }), bonus: { quiet: 1 } }, startBonus({ ...mid(8, 2, 6, { duelAppGames: [app] }), bonus: { quiet: 1 } }, ctx()));
      const a = g.arena!;
      const r = simGame({ gameId: app, mode: a.mode, players: 8, seed: 3, config: BONUS_CONFIG[app] });
      expect(r.ended, app).toBe(true);
      expect(Object.values(r.rewards).reduce((s, x) => s + x, 0), app).toBeGreaterThan(0);
      const told = (a.state as { cfg?: Record<string, unknown> }).cfg ?? {};
      for (const [k, v] of Object.entries(BONUS_CONFIG[app] ?? {})) expect(told[k], `${app} ${k}`).toEqual(v);
    }
  });
  it('the same game does not come up twice running while there is another', () => {
    const g = { ...mid(8, 2, 6), bonus: { quiet: 1, last: 'whack_elf' } };
    for (let seed = 1; seed <= 12; seed++) expect(apply(g, startBonus(g, ctx(seed))).bonus!.last).toBe('mecha_santa');
  });
  it('a second start does nothing more', () => {
    const g = { ...mid(8, 2, 6), bonus: { quiet: 1 } };
    const once = apply(g, startBonus(g, ctx()));
    expect(startBonus(once, ctx()).error).toBeTruthy();
  });
});

describe('the host', () => {
  const press = (g: Game, offer: Parameters<typeof perform>[2]) => apply(g, perform(g, HOST, offer, ctx()));
  it('changes the length while the game is on: minutes, automatic again, or off', () => {
    let g = mid(8, 2, 6);
    g = press(g, { type: 'bonus_length', minutes: 0 });
    expect(lengthOf(g)).toBe('off');
    expect(bonusDue({ ...g, bonus: { ...g.bonus, quiet: 1 } }, NOW)).toBe(false);
    g = press(g, { type: 'bonus_length', minutes: 45 });
    expect(targetMinutes(g)).toBe(45);
    g = press(g, { type: 'bonus_length', minutes: -1 });
    expect([lengthOf(g), targetMinutes(g)]).toEqual(['auto', 60]);
    expect(isOffered(g, 'p1', { type: 'bonus_length', minutes: 0 }, NOW)).toBe(false);   // (a player cannot)
  });
  it('asks for a round now: at once between turns, whatever the length says', () => {
    let g = mid(8, 2, 59, { gameLength: 'off' });
    g = press(g, { type: 'bonus_now', gameId: 'mecha_santa' });
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', bonus: { gameId: 'mecha_santa' } });
  });
  it('asks during a turn: it waits, and starts when the turn is over', () => {
    let g: Game = { ...mid(8, 2, 59, { gameLength: 'off' }), currentTurn: { phase: 'bidding', openerId: 'p3', giftId: 'g2' } };
    g = press(g, { type: 'bonus_now' });
    expect(g.currentTurn!.phase).toBe('bidding');
    expect(g.bonus!.queued).toMatchObject({ on: true });
    g = { ...g, currentTurn: null };
    expect(bonusDue(g, NOW)).toBe(true);
    expect(run(g).currentTurn).toMatchObject({ bonus: expect.anything() });
  });
  it('cannot ask for a game that is no bonus round, nor once every gift is open; and can stop one, with nothing paid', () => {
    expect(queueBonus(mid(8, 2, 6), 'nutcracker_knockout', ctx()).error).toBeTruthy();
    expect(queueBonus(mid(8, 8, 30), undefined, ctx()).error).toBeTruthy();
    let g = press(mid(8, 2, 6, { duelAppGames: ['whack_elf'] }), { type: 'bonus_now' });
    expect(isOffered(g, HOST, { type: 'bonus_cancel' }, NOW)).toBe(true);
    g = press(g, { type: 'bonus_cancel' });
    expect(g.currentTurn).toBeUndefined();
    expect(Object.values(g.players!).every((p) => !p.partyPoints)).toBe(true);
    expect(isOffered(g, HOST, { type: 'bonus_cancel' }, NOW)).toBe(false);
  });
  it('the buttons cross the wire within bounds', () => {
    expect(parseIntent({ type: 'bonus_length', minutes: -1 })).toHaveProperty('type');
    expect(parseIntent({ type: 'bonus_length', minutes: 999 })).toHaveProperty('error');
    expect(parseIntent({ type: 'bonus_now' })).toHaveProperty('type');
    expect(parseIntent({ type: 'bonus_now', gameId: '__proto__' })).toHaveProperty('error');
  });
});

describe('the start of a game', () => {
  it('records when it began, and Play again forgets the last game', () => {
    let g: Game = { phase: 'lobby', settings: {}, players: { p1: { name: 'A', chips: 10 }, p2: { name: 'B', chips: 10 } }, gifts: {} };
    g = apply(g, A.startGame(g, ctx().rng));
    expect(g.startedAt).toBe(NOW);
    g = apply({ ...g, phase: 'ended', bonus: { count: 3 } }, A.playAgain({ ...g, phase: 'ended', bonus: { count: 3 } }));
    expect(g.bonus ?? null).toBeNull();
    expect(g.startedAt ?? null).toBeNull();
  });
});

describe('a round the host asked for, with the host drawing the names by hand', () => {
  it('starts by itself when the turn is over, and before the game ends if that was the last gift', () => {
    const waiting: Game = { ...mid(4, 4, 20, { autoDraw: false, gameLength: 'off' }), bonus: { queued: { on: true } } };
    const steps = hostAuto(waiting);
    expect(steps.map((s) => s.key.split('|')[0])).toEqual(['bonusq']);     // (not the end of the game, not the Lottery)
    expect(apply(waiting, steps[0].run(waiting, ctx())).currentTurn).toMatchObject({ bonus: expect.anything() });
    expect(hostAuto({ ...waiting, bonus: {} }).some((s) => s.key.startsWith('bonusq'))).toBe(false);
  });
});
