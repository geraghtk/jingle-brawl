// Uneven teams: the short team's captain chooses, while the instructions are up, between a bot to make up the
// numbers and playing one short. The bot is in that game only: never a player at the table.
import { describe, expect, it } from 'vitest';
import { botMove, botsBusy, FILL_IN_SKILL, fillInId, roomPlayed } from './bots';
import * as G from './duelgame';
import { arenaBegin, arenaDeadline, arenaForReal, arenaOf } from './minigames/runtime';
import { projectGame } from './projection';
import { rng } from './rng';
import { dispatch } from './intents';
import { offers } from './table';
import { apply, NOW, table } from './testkit';
import type { Game, Settings } from './types';

/** p1 (defender) vs p2 (challenger) at a table of `n`, about to play `app` with the instructions on. */
function teamDuel(n: number, app = 'mecha_santa', settings: Settings = {}, seed = 3): Game {
  const g = table(n, { readyCheck: true, duelAppGames: [app], ...settings });
  g.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
  g.players!.p1.giftId = 'gA';
  g.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2, duelGame: { name: app, kind: 'app', app, via: 'picker' } };
  return apply(g, G.startDuelApp(g, { now: NOW, rng: rng(seed) }));
}
const press = (g: Game, who: string, intent: Record<string, unknown>, now = NOW) => {
  const plan = dispatch(g, who, intent as never, { now, rng: rng(9) });
  return plan.error ? { g, error: plan.error } : { g: apply(g, plan), error: undefined };
};
const sizes = (g: Game) => (arenaOf(g)!.config as { teams: { teams: { memberIds: string[] }[] } }).teams.teams.map((t) => t.memberIds.length);

describe('a bot for the short team', () => {
  it('uneven teams: the short team captain is asked, and nobody else', () => {
    const g = teamDuel(5);
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('briefing');
    expect([...sizes(g)].sort()).toEqual([2, 3]);
    const cap = a.fill!.captainId;
    expect(['p1', 'p2']).toContain(cap);
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_fill', bot: true }, { type: 'arena_fill', bot: false }]);
    for (const id of ['p1', 'p2', 'p3', 'p4', 'p5'].filter((x) => x !== cap)) {
      expect(offers(g, id, NOW)).toEqual([{ type: 'arena_ready' }]);
      expect(press(g, id, { type: 'arena_fill', bot: true }).error).toBeTruthy();
    }
    expect(press(g, cap, { type: 'arena_ready' }).error).toBeTruthy();   // the choice first
  });

  it('even teams, or no instructions: nobody is asked', () => {
    expect(arenaOf(teamDuel(4))!.fill).toBeUndefined();
    expect(arenaOf(teamDuel(5, 'mecha_santa', { readyCheck: false }))!.fill).toBeUndefined();
  });

  it('a captain who is a bot, or whose phone has dropped, is not asked: they play one short', () => {
    for (const patch of [{ isBot: true }, { connected: false }]) {
      const g0 = table(5, { readyCheck: true, duelAppGames: ['mecha_santa'], fullBots: true });
      Object.assign(g0.players!.p1, patch); Object.assign(g0.players!.p2, patch);
      g0.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2, duelGame: { name: 'mecha_santa', kind: 'app', app: 'mecha_santa', via: 'picker' } };
      g0.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
      const g = apply(g0, G.startDuelApp(g0, { now: NOW, rng: rng(3) }));
      expect(arenaOf(g)!.fill).toBeUndefined();
    }
  });

  it('"Play one short" leaves the teams as dealt, and the captain can then say Ready', () => {
    const g0 = teamDuel(5);
    const cap = arenaOf(g0)!.fill!.captainId;
    const { g } = press(g0, cap, { type: 'arena_fill', bot: false });
    expect(arenaOf(g)!.fill).toEqual({ captainId: cap, choice: 'short' });
    expect(arenaOf(g)!.participants).toHaveLength(5);
    expect(fillInId(g)).toBeNull();
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_ready' }]);
    expect(press(g, cap, { type: 'arena_fill', bot: true }).error).toBeTruthy();   // chosen once
  });

  for (const app of ['mecha_santa', 'gift_conveyor', 'elf_tower_wars']) {
    it(`${app}: "Add a bot helper" puts a bot on the short team, and it is never a player at the table`, () => {
      const g0 = teamDuel(5, app);
      const cap = arenaOf(g0)!.fill!.captainId;
      const { g, error } = press(g0, cap, { type: 'arena_fill', bot: true });
      expect(error).toBeUndefined();
      const a = arenaOf(g)!, bot = fillInId(g)!;
      expect(bot).toMatch(/^fill_/);
      expect(a.fill).toMatchObject({ captainId: cap, choice: 'bot', bot: { id: bot } });
      expect(a.fill!.bot!.name).toMatch(/^Bot /);
      expect(sizes(g)).toEqual([3, 3]);
      expect(a.participants).toHaveLength(6);
      expect(a.lifecycle).toBe('briefing');
      // the game's own state has the bot on the captain's team
      const teams = (a.state as { teams: { captainId: string; members: string[] }[] }).teams;
      expect(teams.find((t) => t.captainId === cap)!.members).toContain(bot);
      // not at the table: no player record, so no chips, gift, bid or vote
      expect(Object.keys(g.players!).sort()).toEqual(['p1', 'p2', 'p3', 'p4', 'p5']);
      expect(offers(g, bot, NOW)).toEqual([]);
      // the shared screen and the phones draw it as a player while the game is on; the console lists the table only
      expect(projectGame(g, { kind: 'tv' }, NOW).players![bot]).toMatchObject({ name: a.fill!.bot!.name, isBot: true, fillIn: true });
      expect(projectGame(g, { kind: 'phone', pid: 'p3' }, NOW).players![bot]).toMatchObject({ fillIn: true });
      expect(projectGame(g, { kind: 'host' }, NOW).players![bot]).toBeUndefined();
      expect(projectGame(g, { kind: 'host' }, NOW).arenaView!.fill).toMatchObject({ choice: 'bot' });
    });
  }

  it('the room plays the bot to the end of the game, it earns nothing, and it is gone when the duel takes over', () => {
    let helped = 0;
    for (let seed = 1; seed <= 6; seed++) {
      let g = teamDuel(5, 'mecha_santa', {}, seed);
      const cap = arenaOf(g)!.fill!.captainId;
      g = press(g, cap, { type: 'arena_fill', bot: true }).g;
      const bot = fillInId(g)!;
      expect(botsBusy(g, NOW)).toBe(false);                                 // nothing to press while the instructions are up
      for (const id of ['p1', 'p2', 'p3', 'p4', 'p5']) g = press(g, id, { type: 'arena_ready' }).g;
      const goAt = arenaOf(g)!.briefing!.goAt!;
      expect(goAt).toBeGreaterThan(NOW);
      g = apply(g, arenaBegin(g, goAt));
      expect(arenaOf(g)!.lifecycle).toBe('active');
      expect(roomPlayed(g)).toEqual([bot]);
      expect(botsBusy(g, goAt)).toBe(true);
      // everyone's phone drops, so the room plays them all (stand-ins) and the game can run to its end here
      for (const id of Object.keys(g.players!)) g.players![id].connected = false;
      const r = rng(seed * 11);
      let now = goAt, botActed = 0;
      for (let i = 0; i < 6000 && !arenaOf(g)!.result; i++) {
        now += 150;
        for (const d of arenaOf(g)!.deadlines) if (d.at <= now && !arenaOf(g)!.result) { const p = arenaDeadline(g, d.id, { now, rng: r }); if (!p.error) g = apply(g, p); }
        for (const id of roomPlayed(g)) {
          if (arenaOf(g)!.result) break;
          const p = botMove(g, id, { now, rng: r });
          if (p) { g = apply(g, p); if (id === bot) botActed++; }
        }
      }
      const res = arenaOf(g)!.result!;
      expect(res).toBeTruthy();
      expect(botActed).toBeGreaterThan(3);
      expect((res.rewards || []).map((x) => x.playerId)).not.toContain(bot);
      if (res.winners.includes(bot)) { helped++; expect(res.rewards!.length).toBe(res.winners.length - 1); }
      const before = JSON.stringify(Object.keys(g.players!).sort());
      g = apply(g, G.afterArena(g, { now: now + 9000, rng: r }));
      expect(g.arena ?? null).toBeNull();
      expect(fillInId(g)).toBeNull();
      expect(JSON.stringify(Object.keys(g.players!).sort())).toBe(before);
      expect(projectGame(g, { kind: 'tv' }, now).players![bot]).toBeUndefined();
    }
    expect(helped).toBeGreaterThan(0);   // (in some of these games the bot's team won: the reward check above ran)
  });

  it('a fill-in never plays above the middle level, whatever the host set for the lab bots', () => {
    expect(FILL_IN_SKILL).toBe(3);
    const acts = (level: number, who: 'fill' | 'lab') => {
      let g = teamDuel(5, 'gift_conveyor');
      g.botSkill = level;
      const cap = arenaOf(g)!.fill!.captainId;
      g = press(g, cap, { type: 'arena_fill', bot: true }).g;
      const bot = fillInId(g)!;
      if (who === 'lab') { g.players![bot] = { name: 'Bot', chips: 0, isBot: true }; g.arena = { ...arenaOf(g)!, fill: { captainId: cap, choice: 'short' } }; }
      g = apply(g, arenaBegin({ ...g, arena: { ...arenaOf(g)!, briefing: { ready: {}, goAt: NOW } } }, NOW));
      const r = rng(5);
      let n = 0, now = NOW;
      for (let i = 0; i < 400; i++) { now += 150; if (botMove(g, bot, { now, rng: r })) n++; }
      return n;
    };
    expect(acts(5, 'fill')).toBe(acts(3, 'fill'));                 // the host's Expert does not reach the fill-in
    expect(acts(5, 'lab')).toBeGreaterThan(acts(5, 'fill'));      // (a lab bot at Expert is quicker)
    expect(acts(1, 'fill')).toBeLessThan(acts(3, 'fill'));        // a lower setting does
  });

  it('a practice round first: the bot is still on the team when the game starts again for real, and nobody is asked twice', () => {
    let g = teamDuel(5, 'gift_conveyor', { practiceRound: true });
    expect(arenaOf(g)!.practice).toBeTruthy();
    const cap = arenaOf(g)!.fill!.captainId;
    g = press(g, cap, { type: 'arena_fill', bot: true }).g;
    const bot = fillInId(g)!;
    g = apply(g, arenaBegin({ ...g, arena: { ...arenaOf(g)!, briefing: { ready: {}, goAt: NOW } } }, NOW));
    g = apply(g, arenaForReal(g, { now: NOW + 5000, rng: rng(4) }, true));
    const a = arenaOf(g)!;
    expect(a.briefing?.real).toBe(true);
    expect(a.participants).toContain(bot);
    expect(a.fill).toMatchObject({ choice: 'bot', bot: { id: bot } });
    expect(offers(g, cap, NOW + 5000).some((o) => o.type === 'arena_fill')).toBe(false);
  });

  it('the host starting without waiting leaves the choice unmade: one short', () => {
    const g0 = teamDuel(5);
    const cap = arenaOf(g0)!.fill!.captainId;
    const { g } = press(g0, 'host', { type: 'arena_start_now' });
    expect(arenaOf(g)!.briefing!.goAt).toBeTruthy();
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_ready' }]);   // the count is on: no more choosing
    expect(press(g, cap, { type: 'arena_fill', bot: true }).error).toBeTruthy();
    expect(arenaOf(g)!.participants).toHaveLength(5);
  });
});
