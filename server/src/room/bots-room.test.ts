// Practice bots in a real room on a fake clock: the host adds them in the lobby, the room plays them,
// every Game Lab game (the runtime's and the two party games) runs to its end with nobody else at the
// table, and since 2026-11-24 they stay for the real game and play it (core/botplay.ts).
import { describe, expect, it } from 'vitest';
import { BOT_TICK_MS, botIds, botSkill, skill01 } from '../../../web/src/core/bots';
import { arenaOf } from '../../../web/src/core/minigames/runtime';
import type { PartyGame } from '../../../web/src/core/party';
import { whackBounds } from '../../../web/src/core/party';
import { HOST, offers } from '../../../web/src/core/table';
import { COIN_TOSS, duelOptions } from '../../../web/src/core/duelgame';
import { hostAuto } from '../../../web/src/core/hostauto';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { RoomActor } from './actor';
import type { Settings } from '../../../web/src/core/types';
import { sanitizeSettings } from '../../../web/src/core/settings';

/** A room on a server that keeps its bots for the night (`fullBots`), unless `settings` says otherwise. */
function room(bots: number, people = 0, seed = 1, settings: Settings = { fullBots: true }) {
  const store = new MemoryStore();
  const clock = new FakeClock();
  let s = seed, id = 0;
  const deps = { store, clock, seed: () => s++ };
  const r = RoomActor.create('BOTS', settings, deps)!;
  const press = (who: string, intent: unknown) => r.handle(who, `a${++id}`, intent);
  const pids: string[] = [];
  for (let i = 0; i < people; i++) { const j = r.join({ name: `P${i}` }); if ('pid' in j) pids.push(j.pid); }
  for (let i = 0; i < bots; i++) expect(press(HOST, { type: 'lab_add_bot' })).toEqual({ ok: true });
  return { r, clock, deps, store, press, pids, game: () => r.state.game, bots: () => botIds(r.state.game) };
}

describe('practice bots', () => {
  it('on a server that does not keep them, bots leave when the night starts, and Start needs two real people', () => {
    const short = room(3, 1, 1, {});
    expect(short.press(HOST, { type: 'start' })).toMatchObject({ ok: false });           // one person and bots: no table
    const t = room(3, 2, 1, {});
    expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
    expect(t.bots()).toHaveLength(0);
    expect(Object.keys(t.game().players!)).toHaveLength(2);
    expect(new Set(Object.values(t.game().players!).map((p) => p.chips))).toEqual(new Set([10]));
    expect(t.game().phase).toBe('main');
  });
  it('a room cannot ask to keep its bots: only the server says so', () => {
    expect(sanitizeSettings({ fullBots: true, publicChips: true })).toEqual({ publicChips: true });
  });
  it('the host adds bots in the lobby: named, marked, here; and takes them away again', () => {
    const t = room(3);
    const bots = t.bots().map((id) => t.game().players![id]);
    expect(bots).toHaveLength(3);
    expect(new Set(bots.map((b) => b.name)).size).toBe(3);
    for (const b of bots) expect(b).toMatchObject({ isBot: true, connected: true });
    expect(t.press('p_someone', { type: 'lab_add_bot' })).toMatchObject({ ok: false });   // the host's button only
    expect(t.press(HOST, { type: 'lab_remove_bots' })).toEqual({ ok: true });
    expect(t.bots()).toHaveLength(0);
    for (let i = 0; i < 8; i++) t.press(HOST, { type: 'lab_add_bot' });
    expect(t.press(HOST, { type: 'lab_add_bot' })).toMatchObject({ ok: false });           // enough
  });

  it('bots are seats in the real game: Start needs one real person and two at the table, and the bots stay (they used to be sent home)', () => {
    const alone = room(3);
    expect(alone.press(HOST, { type: 'start' })).toMatchObject({ ok: false });           // nobody real
    const solo = room(0, 1);
    expect(solo.press(HOST, { type: 'start' })).toMatchObject({ ok: false });            // one person, no table
    const t = room(3, 1);
    expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
    expect(t.bots()).toHaveLength(3);
    expect(Object.keys(t.game().players!)).toHaveLength(4);
    expect(new Set(Object.values(t.game().players!).map((p) => p.chips)).size).toBe(1);  // everyone starts with the same chips, bots too
    expect(t.press(HOST, { type: 'lab_add_bot' })).toMatchObject({ ok: false });           // the lobby only
  });

  it('one person and three bots play a whole game to the end: the bots bid, choose, call duels and duel; nothing waits on a bot', () => {
    const t = room(3, 1, 7);
    const me = t.pids[0];
    expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
    const seen = { botBids: 0, botCalls: 0, turns: 0, tosses: 0, apps: 0 };
    let gifts = 0, waitedOnHost = 0;
    const now = () => t.clock.now();
    // the host, patiently: only the steps that are the host's own; the person: the first thing on their phone
    const HOSTS = ['draw', 'reveal', 'start_duel', 'start_yield_duel', 'start_duel_app', 'reveal_auction', 'auction_duel', 'endgame', 'complete_drawoff'];
    for (let step = 0; step < 40_000 && t.game().phase !== 'ended'; step++) {
      t.clock.advance(250);
      const g = t.game(), turn = g.currentTurn;
      if (turn?.phase === 'bidding' || turn?.phase === 'reveal') seen.botBids = Math.max(seen.botBids, t.bots().filter((b) => turn.bids?.[b] != null).length);   // (the room reveals by itself now)
      if (turn?.phase === 'duel') seen.botCalls = Math.max(seen.botCalls, t.bots().filter((x) => turn.duelVotes?.[x]).length);
      const mine = offers(g, me, now()).filter((o) => o.type !== 'sketch_live');
      if (mine.length) {
        const o = mine.find((x) => x.type === 'bid' && x.amount === 1) || mine.find((x) => ['keep', 'fight', 'skip_reprisal', 'call_duel', 'party_ready', 'arena_ready', 'spin', 'nobids_defender', 'steal'].includes(x.type))
          || mine.find((x) => x.type === 'path' && x.path === 'auction') || mine[Math.floor((step * 7) % mine.length)];
        if (o.type === 'name_gift') { gifts += 1; seen.turns += 1; t.press(me, { ...o, name: `Gift ${gifts}` }); continue; }
        const sent = o.type === 'whack' ? { ...o, score: 4, final: now() >= ((g.minigame as PartyGame)?.phaseEndsAt ?? 0) } : o.type === 'sketch' ? { ...o, drawing: 'data:image/png;base64,iVBORw0KGgo=' } : o;
        t.press(me, sent);
        continue;
      }
      const host = offers(g, HOST, now());
      const next = host.find((o) => HOSTS.includes(o.type));
      if (next) {
        // (reveal only once every bidder is in: the bots must not need the host to hurry them)
        if (next.type === 'reveal' || next.type === 'reveal_auction') {
          const sitter = turn!.openerId || turn!.activePlayerId;
          const bidders = Object.keys(g.players!).filter((id) => id !== sitter);
          if (bidders.some((id) => turn!.bids?.[id] == null)) { waitedOnHost += 1; expect(waitedOnHost).toBeLessThan(400); continue; }   // 100 s: a bot never bid
          seen.botBids += t.bots().filter((b) => turn!.bids?.[b] != null).length;
          waitedOnHost = 0;
        }
        if (next.type === 'draw') { gifts += 1; seen.turns += 1; t.press(HOST, { ...next, giftName: `Gift ${gifts}` }); } else t.press(HOST, next);
        if (next.type === 'start_duel_app') seen.apps += 1;
        continue;
      }
      // a duel nobody can settle but the host (an app game that could not decide): the host picks
      if (host.length === 1 && host[0].type === 'end') { t.press(HOST, host[0]); continue; }      // everyone has a gift: the host ends the night
      const pick = host.find((o) => o.type === 'duel_winner');
      if (pick && turn?.duelGameOutcome) t.press(HOST, pick);
    }
    const g = t.game();
    expect(g.phase).toBe('ended');
    expect(Object.keys(g.gifts || {}).length).toBeGreaterThanOrEqual(4);   // (a gift opened every turn: the bots named theirs themselves)
    expect(seen.botBids).toBeGreaterThan(0);
    expect(seen.botCalls).toBeGreaterThan(0);
    // the table is whole: nobody below nothing, every gift somewhere, nobody holding two
    const players = Object.entries(g.players!);
    for (const [, p] of players) expect(p.chips).toBeGreaterThanOrEqual(0);
    const held = players.map(([, p]) => p.giftId).filter(Boolean);
    expect(new Set(held).size).toBe(held.length);
    for (const [, gift] of Object.entries(g.gifts || {})) expect(gift.ownerId).toBeTruthy();
    expect(t.bots()).toHaveLength(3);                                                    // and they are still here for the finale
  });

  it('a duel with a bot in it is never a room duel: the app\'s games, or a coin toss the room makes', () => {
    const t = room(1, 2, 3);
    expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
    const bot = t.bots()[0], [a] = t.pids;
    // a duel between a person and the bot, by hand: tie-break duels have no app games, so it must be the coin
    const g0 = t.game();
    const withTurn = (turn: Record<string, unknown>) => ({ ...g0, currentTurn: turn }) as unknown as typeof g0;
    const duel = { phase: 'duel', challengerId: a, defenderId: bot, giftId: 'g1', pot: 2, isTiebreak: true };
    expect(duelOptions(withTurn(duel)).map((o) => o.name)).toEqual([COIN_TOSS]);
    const real = duelOptions(withTurn({ ...duel, isTiebreak: false }));   // a real duel: the app's games, and never thumb war
    expect(real.filter((o) => o.kind === 'table')).toEqual([]);
    expect(real.length).toBeGreaterThan(0);
    expect(duelOptions(withTurn({ ...duel, defenderId: t.pids[1] })).some((o) => o.kind === 'table')).toBe(true);   // two people: the room's duels are back
    // and the room tosses it once, by itself
    const toss = hostAuto(withTurn({ ...duel, duelGame: { name: COIN_TOSS, kind: 'table' } })).filter((s) => s.key.startsWith('toss|'));
    expect(toss).toHaveLength(1);
    expect(hostAuto(withTurn({ ...duel, defenderId: t.pids[1], duelGame: { name: 'Thumb war', kind: 'table' } })).filter((s) => s.key.startsWith('toss|'))).toHaveLength(0);
  });

  for (const [gameId, n] of [['nutcracker_knockout', 2], ['gift_conveyor', 4], ['mecha_santa', 4], ['elf_tower_wars', 4], ['reindeer_ring_toss', 3], ['pass_the_gremlin', 3]] as const) {
    it(`bots alone play ${gameId} to a result`, () => {
      const t = room(n);
      expect(t.press(HOST, { type: 'lab_start', gameId, players: t.bots() })).toEqual({ ok: true });
      const v0 = arenaOf(t.game())!.stateVersion;
      t.clock.advance(20_000);
      expect(arenaOf(t.game())!.stateVersion).toBeGreaterThan(v0 + 3);                      // they are pressing things
      t.clock.advance(6 * 60_000);
      const a = arenaOf(t.game())!;
      expect(a.lifecycle).toBe('completed');
      expect(['resolved', 'requires_tiebreaker']).toContain(a.result!.status);
      expect(t.game().phase).toBe('lobby');
      expect(t.press(HOST, { type: 'lab_end' })).toEqual({ ok: true });
      expect(t.game().currentTurn ?? null).toBeNull();
    });
  }

  it('a team game: the room plays a player whose phone has dropped, and stops when they are back', () => {
    const t = room(0, 4);
    const walked = () => (arenaOf(t.game())!.state as { teams: { walker: { pos: number } }[] }).teams.map((x) => x.walker.pos);
    const present = (pid: string, on: boolean) => (t.r as unknown as { setConnected(p: string, on: boolean): void }).setConnected(pid, on);
    for (const pid of t.pids) present(pid, true);
    expect(t.press(HOST, { type: 'lab_start', gameId: 'mecha_santa', players: t.pids })).toEqual({ ok: true });
    t.press(HOST, { type: 'arena_start_now' });                                            // (nobody presses Ready in this test)
    t.clock.advance(12_000);
    expect(arenaOf(t.game())!.lifecycle).toBe('active');
    expect(walked()).toEqual([0, 0]);                                                      // everyone is here and nobody pressed: the room presses nothing for them
    for (const pid of t.pids) present(pid, false);
    t.clock.advance(15_000);
    expect(Math.max(...walked())).toBeGreaterThan(2);                                      // the stand-ins walk the robots on
    for (const pid of t.pids) present(pid, true);
    t.clock.advance(3000);                                                                 // (a step already in the air lands)
    const there = walked();
    t.clock.advance(10_000);
    expect(walked()).toEqual(there);                                                       // back at their phones: it is theirs again
  });

  it('Pass the Gremlin in the lab: when it catches a bystander the bots play on into round 2, to a duel winner', () => {
    let played = 0;
    for (let seed = 1; seed < 40 && played < 3; seed++) {
      const t = room(5, 0, seed * 7);
      expect(t.press(HOST, { type: 'lab_start', gameId: 'pass_the_gremlin', players: t.bots() })).toEqual({ ok: true });
      expect(arenaOf(t.game())!.mode).toBe('party_with_duelists');
      const state = () => arenaOf(t.game())!.state as { out?: string[]; roundNo?: number; stage: string; pool: string[] };
      for (let i = 0; i < 110 && !arenaOf(t.game())!.result && !(state().out || []).length; i++) t.clock.advance(1000);
      if (!(state().out || []).length) continue;                    // a duelist was caught first: over in one round
      const [gone] = state().out!;
      expect(arenaOf(t.game())!.result).toBeUndefined();
      t.clock.advance(6000);                                        // the beat, then the next round starts by itself
      expect(state().roundNo).toBe(2);
      expect(state().pool).not.toContain(gone);
      t.clock.advance(6 * 60_000);
      const a = arenaOf(t.game())!;
      expect(a.lifecycle).toBe('completed');
      expect(t.bots().slice(0, 2)).toContain(a.result!.duel!.winningDuelistId);
      played++;
    }
    expect(played).toBeGreaterThan(0);
  });

  it('the Conveyor: bots deliver toys (they do the work, not just wait for the bell)', () => {
    const t = room(4);
    t.press(HOST, { type: 'lab_start', gameId: 'gift_conveyor', players: t.bots() });
    t.clock.advance(60_000);
    const teams = (arenaOf(t.game())!.state as { teams: { delivered: number }[] }).teams;
    expect(teams[0].delivered + teams[1].delivered).toBeGreaterThan(2);
  });

  it('Whack-an-Elf: bots score about what the people playing do, a host-set level aside, and an idle person does not hold them at nothing', () => {
    const play = (mine: number | null, level?: number) => {
      const t = room(2, 1);
      if (level) expect(t.press(HOST, { type: 'bot_skill', level })).toEqual({ ok: true });
      expect(t.press(HOST, { type: 'lab_start', gameId: 'whack_elf', players: Object.keys(t.game().players!) })).toEqual({ ok: true });
      t.clock.advance(7000 + 3000);
      if (mine != null) expect(t.press(t.pids[0], { type: 'whack', score: mine, final: false })).toEqual({ ok: true });
      t.clock.advance(13_000);
      const mg = t.game().minigame as PartyGame;
      return { bots: t.bots().map((b) => mg.scores![b].score), mine: mg.scores?.[t.pids[0]]?.score ?? 0 };
    };
    const low = play(3), high = play(12);
    expect(low.mine).toBe(3); expect(high.mine).toBe(12);
    for (const b of low.bots) { expect(b).toBeGreaterThanOrEqual(2); expect(b).toBeLessThanOrEqual(4); }
    for (const b of high.bots) { expect(b).toBeGreaterThanOrEqual(10); expect(b).toBeLessThanOrEqual(14); }
    for (const b of play(null).bots) expect(b).toBeGreaterThan(4);        // nobody to go by: the bots play their own game
    for (const b of play(0).bots) expect(b).toBeGreaterThan(4);
    expect(Math.max(...play(3, 5).bots)).toBeGreaterThan(4);               // the host chose Expert: they keep to it
  });

  it('Whack-an-Elf can be tried in the lab: bots score what a person could, the results stay, nothing is won', () => {
    const t = room(2, 1);
    const all = Object.keys(t.game().players!);
    expect(t.press(HOST, { type: 'lab_start', gameId: 'whack_elf', players: all })).toEqual({ ok: true });
    expect(t.game().currentTurn).toMatchObject({ phase: 'minigame_party', lab: { gameId: 'whack_elf' } });
    const mg = () => t.game().minigame as PartyGame;
    expect(mg()).toMatchObject({ type: 'whack_elf', minigameGoal: 'lab', prize: 'none', participants: all });
    t.clock.advance(7000 + 10_000);
    expect(mg().phase).toBe('playing');
    const max = whackBounds(mg().seed).max;
    for (const b of t.bots()) { expect(mg().scores![b].score).toBeGreaterThan(0); expect(mg().scores![b].score).toBeLessThan(max); }
    t.clock.advance(15_000);
    expect(mg().phase).toBe('results');
    for (const b of t.bots()) expect(mg().scores![b].final).toBe(true);
    expect(mg().results!.winners).toEqual([]);
    for (const p of Object.values(t.game().players!)) { expect(p.partyPoints ?? 0).toBe(0); expect(p.chips).toBe(10); }
    t.clock.advance(60_000);
    expect(mg().phase).toBe('results');                                                     // until the host moves on
    expect(t.press(HOST, { type: 'skip_party' })).toMatchObject({ ok: false });
    expect(t.press(HOST, { type: 'lab_start', gameId: 'whack_elf', players: all })).toEqual({ ok: true });   // play again
    expect(mg().phase).toBe('intro');
    expect(t.press(HOST, { type: 'start' })).toMatchObject({ ok: false });                 // not over a practice game
    expect(t.press(HOST, { type: 'lab_end' })).toEqual({ ok: true });
    expect(t.game().minigame ?? null).toBeNull();
  });

  it('Sketch-Off in the lab: bots hand in a real picture and vote', () => {
    const t = room(3);
    expect(t.press(HOST, { type: 'lab_start', gameId: 'sketch_off', players: t.bots().slice(0, 2) })).toMatchObject({ ok: false });   // a vote needs a choice
    expect(t.press(HOST, { type: 'lab_start', gameId: 'sketch_off', players: t.bots() })).toEqual({ ok: true });
    t.clock.advance(7000 + 60_000);
    const mg = () => t.game().minigame as PartyGame;
    for (const b of t.bots()) expect(mg().submissions![b]).toMatch(/^data:image\/png;base64,iVBORw0KGgo/);
    t.clock.advance(40_000);
    expect(mg().phase).toBe('results');
    expect(Object.keys(mg().votes!)).toHaveLength(3);
  });

  it('the bot tick stops when nothing is on, and a restart leaves the bots at the table', () => {
    const t = room(2);
    expect(t.r.nextWakeAt()).toBeNull();
    t.press(HOST, { type: 'lab_start', gameId: 'nutcracker_knockout', players: t.bots() });
    const v = t.r.state.version;
    t.clock.advance(BOT_TICK_MS * 60);
    expect(t.r.state.version).toBeGreaterThan(v);
    t.r.close();
    const again = RoomActor.load('BOTS', t.deps)!;
    for (const id of botIds(again.state.game)) expect(again.state.game.players![id].connected).toBe(true);
  });
});

describe('how well the bots play (the host sets a level, 1 to 5)', () => {
  /** Three bots play Ring Toss at a level, over a few seeds: the points they scored between them. */
  const ringPoints = (level: number) => {
    let points = 0;
    for (const seed of [3, 11, 29]) {
      const t = room(3, 0, seed);
      expect(t.press(HOST, { type: 'bot_skill', level })).toEqual({ ok: true });
      expect(t.press(HOST, { type: 'lab_start', gameId: 'reindeer_ring_toss', players: t.bots() })).toEqual({ ok: true });
      t.clock.advance(7 * 60_000);
      const a = arenaOf(t.game())!;
      expect(a.lifecycle).toBe('completed');
      points += Object.values((a.state as { scores: Record<string, number> }).scores || {}).reduce((x, y) => x + y, 0);
    }
    return points;
  };
  it('Ring Toss: a beginner scores far less than the middle level, and the middle well under an expert', () => {
    const [low, mid, high] = [1, 3, 5].map(ringPoints);
    expect(low).toBeLessThan(mid * 0.6);
    expect(mid).toBeLessThan(high * 0.75);
  });
  it('only the host sets it, to a whole level from 1 to 5; unset is the middle', () => {
    const t = room(1, 1);
    expect(botSkill(t.game())).toBe(3);
    expect(t.press(t.pids[0], { type: 'bot_skill', level: 5 })).toMatchObject({ ok: false });
    for (const level of [0, 6, 2.5]) expect(t.press(HOST, { type: 'bot_skill', level })).toMatchObject({ ok: false });
    expect(t.press(HOST, { type: 'bot_skill', level: 1 })).toEqual({ ok: true });
    expect([botSkill(t.game()), skill01(t.game())]).toEqual([1, 0]);
  });
});
