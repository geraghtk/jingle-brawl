// Uneven teams: the short team's captain chooses, while the instructions are up, between a bot to make up the
// numbers and playing one short. The bot is in that game only: never a player at the table.
import { describe, expect, it } from 'vitest';
import { BOT_MATCH, BOT_PERSON, botMove, botPlay, botsBusy, FILL_IN_SKILL, fillInId, matched, playsAt, roomPlayed } from './bots';
import * as G from './duelgame';
import { arenaBegin, arenaDeadline, arenaForReal, arenaOf, arenaOffers, startArena } from './minigames/runtime';
import { Tx } from './tx';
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
  it('uneven teams: a bot is on the short team from the start, and only its captain may send it away', () => {
    const g = teamDuel(5);
    const a = arenaOf(g)!;
    expect(a.lifecycle).toBe('briefing');
    expect(sizes(g)).toEqual([3, 3]);
    const cap = a.fill!.captainId;
    expect(['p1', 'p2']).toContain(cap);
    expect(a.fill).toMatchObject({ captainId: cap, choice: 'bot' });
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_fill', bot: false }, { type: 'arena_ready' }]);
    for (const id of ['p1', 'p2', 'p3', 'p4', 'p5'].filter((x) => x !== cap)) {
      expect(offers(g, id, NOW)).toEqual([{ type: 'arena_ready' }]);
      expect(press(g, id, { type: 'arena_fill', bot: false }).error).toBeTruthy();
    }
    expect(press(g, cap, { type: 'arena_ready' }).error).toBeUndefined();   // nothing to choose first
    expect(press(g, cap, { type: 'arena_fill', bot: true }).error).toBeTruthy();   // it is already helping
  });

  it('Elf Snowball Chaos always plays a short team with its bot: its captain is offered no choice, and sending the bot away is refused', () => {
    const g = teamDuel(5, 'elf_tower_wars');
    const a = arenaOf(g)!;
    expect(sizes(g)).toEqual([3, 3]);
    expect(a.fill).toMatchObject({ choice: 'bot', fixed: true });
    const cap = a.fill!.captainId;
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_ready' }]);
    expect(press(g, cap, { type: 'arena_fill', bot: false }).error).toBeTruthy();
    expect(sizes(g)).toEqual([3, 3]);
  });

  it('a bot that keeps the people\'s pace chooses as a middling adult does, however quick or slow the table is', () => {
    const g0 = teamDuel(5), a0 = arenaOf(g0)!, bot = a0.fill!.bot!.id;
    const people = a0.participants.filter((p) => p !== bot);
    const withPresses = (theirs: number, own: number) => ({ ...g0, arena: { ...a0, lifecycle: 'active' as const, pressed: { ...Object.fromEntries(people.map((p) => [p, theirs])), [bot]: own } } });
    const behind = withPresses(40, 4), ahead = withPresses(10, 40), level = withPresses(20, 20);
    expect(matched(behind, bot)).toBe(1);                                   // far behind the people: as quick as it gets,
    expect(botPlay(behind, bot)).toMatchObject({ pace: BOT_MATCH.paceCap, choice: BOT_MATCH.choice });   // but no quicker than the cap, and no expert
    expect(matched(ahead, bot)).toBe(0);                                    // far ahead: it slows right down,
    expect(botPlay(ahead, bot)).toMatchObject({ pace: 0, choice: BOT_MATCH.choice });                     // and does not turn into a beginner
    expect(botPlay(level, bot)).toMatchObject({ pace: 0.5, choice: 0.5, matched: true });
    // a practice bot whose level the host set is that level in both
    const lab = { ...table(3), botSkill: 5, players: { ...table(3).players, p3: { ...table(3).players!.p3, isBot: true } } };
    expect(botPlay(lab, 'p3')).toMatchObject({ pace: 1, choice: 1, matched: false });
  });

  it('in Mecha Santa a bot that plays as the people do has a person\'s hands: its press never lands at once, and some never land', () => {
    const g1 = teamDuel(5, 'mecha_santa', { readyCheck: false }), a1 = arenaOf(g1)!, bot = a1.fill!.bot!.id;
    expect(a1.lifecycle).toBe('active');
    // (the bot is given the first leg, so it has something to press from the first moment)
    type Crewed = { teams: { members: string[]; crew: string[][] }[] };
    const st = a1.state as Crewed;
    const teams = st.teams.map((t) => (t.members.includes(bot) ? { ...t, crew: t.crew.map((c, k) => (k === 0 ? [bot] : c.filter((x) => x !== bot))) } : t));
    const g: Game = { ...g1, arena: { ...a1, state: { ...st, teams } } };
    expect(arenaOffers(g, bot, NOW + 150, rng(1), 0.5).length).toBeGreaterThan(0);
    // forty bots without a memory and forty with: without one, some press on their very first looks; with one, a
    // bot first notices, and its press lands a reaction later at the soonest
    const soonest = BOT_PERSON.react * (1 - BOT_PERSON.spread / 2);
    const first = (seed: number, mind?: Record<string, { due?: number; away?: number }>) => {
      for (let i = 1; i <= 200; i++) if (botMove(g, bot, { now: NOW + i * 150, rng: rng(seed * 1000 + i) }, mind)) return i * 150;
      return Infinity;
    };
    const seeds = Array.from({ length: 40 }, (_, k) => k + 1);
    expect(Math.min(...seeds.map((k) => first(k)))).toBeLessThan(soonest);
    expect(Math.min(...seeds.map((k) => first(k, {})))).toBeGreaterThanOrEqual(soonest);
  });

  it('even teams: no bot, and nothing to choose', () => {
    expect(arenaOf(teamDuel(4))!.fill).toBeUndefined();
  });

  it('no instructions, a captain who is a bot, a captain whose phone has dropped: the bot is there all the same', () => {
    const quick = teamDuel(5, 'mecha_santa', { readyCheck: false });
    expect(arenaOf(quick)!.lifecycle).toBe('active');
    expect(arenaOf(quick)!.fill).toMatchObject({ choice: 'bot' });
    expect(sizes(quick)).toEqual([3, 3]);
    for (const patch of [{ isBot: true }, { connected: false }]) {
      const g0 = table(5, { readyCheck: true, duelAppGames: ['mecha_santa'], fullBots: true });
      Object.assign(g0.players!.p1, patch); Object.assign(g0.players!.p2, patch);
      g0.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2, duelGame: { name: 'mecha_santa', kind: 'app', app: 'mecha_santa', via: 'picker' } };
      g0.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
      const g = apply(g0, G.startDuelApp(g0, { now: NOW, rng: rng(3) }));
      expect(arenaOf(g)!.fill).toMatchObject({ choice: 'bot' });
      expect(sizes(g)).toEqual([3, 3]);
    }
  });

  it('"Play one short instead" sends the bot away and the teams are as dealt; the captain can have it back until the count starts', () => {
    const g0 = teamDuel(5);
    const cap = arenaOf(g0)!.fill!.captainId, was = fillInId(g0)!;
    const { g, error } = press(g0, cap, { type: 'arena_fill', bot: false });
    expect(error).toBeUndefined();
    expect(arenaOf(g)!.fill).toEqual({ captainId: cap, choice: 'short' });
    expect([...arenaOf(g)!.participants].sort()).toEqual(['p1', 'p2', 'p3', 'p4', 'p5']);
    expect([...sizes(g)].sort()).toEqual([2, 3]);
    expect(fillInId(g)).toBeNull();
    const teams = (arenaOf(g)!.state as { teams: { members: string[] }[] }).teams;
    expect(teams.flatMap((t) => t.members)).not.toContain(was);
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_fill', bot: true }, { type: 'arena_ready' }]);
    expect(press(g, cap, { type: 'arena_fill', bot: false }).error).toBeTruthy();
    const back = press(g, cap, { type: 'arena_fill', bot: true });
    expect(back.error).toBeUndefined();
    expect(sizes(back.g)).toEqual([3, 3]);
    expect(fillInId(back.g)).toMatch(/^fill_/);
    // everyone ready: the count is on, and the choice is closed
    let h = back.g;
    for (const id of ['p1', 'p2', 'p3', 'p4', 'p5']) h = press(h, id, { type: 'arena_ready' }).g;
    expect(arenaOf(h)!.briefing!.goAt).toBeGreaterThan(NOW);
    expect(offers(h, cap, NOW)).toEqual([]);
    expect(press(h, cap, { type: 'arena_fill', bot: false }).error).toBeTruthy();
  });

  for (const app of ['mecha_santa', 'gift_conveyor', 'elf_tower_wars']) {
    it(`${app}: the bot is on the short team, and it is never a player at the table`, () => {
      const g = teamDuel(5, app);
      const cap = arenaOf(g)!.fill!.captainId;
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

  /** A Conveyor of five with a bot on the short team, running; `gap`: the people press once every so many ms. */
  const paced = (gap: number, level = 3) => {
    let g = teamDuel(5, 'gift_conveyor');
    g.botSkill = level;
    const cap = arenaOf(g)!.fill!.captainId;
    g = press(g, cap, { type: 'arena_fill', bot: true }).g;
    const bot = fillInId(g)!;
    g = apply(g, arenaBegin({ ...g, arena: { ...arenaOf(g)!, briefing: { ready: {}, goAt: NOW } } }, NOW));
    const people = arenaOf(g)!.participants.filter((p) => p !== bot);
    const r = rng(5);
    let now = NOW, skill = 0, n = 0;
    for (let i = 0; i < 400 && !arenaOf(g)!.result; i++) {
      now += 150;
      for (const d of arenaOf(g)!.deadlines) if (d.at <= now && !arenaOf(g)!.result) { const p = arenaDeadline(g, d.id, { now, rng: r }); if (!p.error) g = apply(g, p); }
      if (arenaOf(g)!.result) break;
      // (the people's presses are counted here as the room counts them: one each, every `gap`)
      if (i % Math.round(gap / 150) === 0) g = { ...g, arena: { ...arenaOf(g)!, pressed: { ...arenaOf(g)!.pressed, ...Object.fromEntries(people.map((p) => [p, (arenaOf(g)!.pressed?.[p] || 0) + 1])) } } };
      const p = botMove(g, bot, { now, rng: r });
      if (p) g = apply(g, p);
      if (i >= 100) { skill += matched(g, bot)!; n++; }
    }
    const pressed = arenaOf(g)!.pressed || {};
    return { bot: pressed[bot] || 0, people: pressed[people[0]] || 0, skill: skill / n };
  };

  it('the room counts each press it takes, by who made it', () => {
    let g = teamDuel(4, 'nutcracker_knockout');
    for (const id of ['p1', 'p2']) g = press(g, id, { type: 'arena_ready' }).g;
    g = apply(g, arenaBegin(g, arenaOf(g)!.briefing!.goAt!));
    let now = arenaOf(g)!.briefing?.goAt ?? NOW;
    for (let i = 0; i < 60 && (arenaOf(g)!.pressed?.p1 ?? 0) < 2; i++) {
      now += 500;
      for (const d of arenaOf(g)!.deadlines) if (d.at <= now) { const p = arenaDeadline(g, d.id, { now, rng: rng(2) }); if (!p.error) g = apply(g, p); }
      const p = dispatch(g, 'p1', { type: 'arena', action: { kind: 'punch', punch: 'jab' } } as never, { now, rng: rng(2) });
      if (!p.error) g = apply(g, p);
    }
    expect(arenaOf(g)!.pressed).toEqual({ p1: 2 });
  });

  it('a bot plays as the people in its game do: quicker and better among quick people, slower among slow ones, whatever the host set', () => {
    expect(matched(teamDuel(4, 'gift_conveyor'), 'p9')).toBe(0.5);          // (nothing to go by yet: a middling guest)
    const quick = paced(3000), slow = paced(8000);                          // (a toy passes a station every few seconds)
    expect(quick.skill).toBeGreaterThan(slow.skill + 0.4);
    expect(quick.bot).toBeGreaterThanOrEqual(slow.bot);
    expect(paced(3000, 5)).toEqual(quick);                                    // the host's Expert does not reach it
    expect(paced(3000, 1)).toEqual(quick);
  });

  it('with no people in the game there is nobody to go by: the host level, and a fill-in no higher than the middle', () => {
    expect(FILL_IN_SKILL).toBe(3);
    const g = table(4);
    for (const id of Object.keys(g.players!)) g.players![id].isBot = true;
    g.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', pot: 2 };
    const tx = new Tx(g);
    expect(startArena(tx, 'gift_conveyor', { mode: 'captain_teams', participants: ['p1', 'p2', 'p3', 'p4'], duelists: ['p1', 'p2'] }, { now: NOW, rng: rng(1) }).error).toBeUndefined();
    const lab = apply(g, tx.plan());
    expect(matched(lab, 'p3')).toBeNull();
    expect(playsAt(lab, 'p3')).toBe(0.5);
    expect(playsAt({ ...lab, botSkill: 5 }, 'p3')).toBe(1);
  });

  it('a practice bot whose level the host set keeps to it, with people in the game too', () => {
    const g = teamDuel(4, 'gift_conveyor');
    g.players!.p4.isBot = true;
    const busy: Game = { ...g, arena: { ...arenaOf(g)!, pressed: { p1: 30, p2: 30, p3: 30 } } };
    expect(playsAt(busy, 'p4')).toBe(1);                                      // left alone: it is behind the people, so it tries harder
    expect(playsAt({ ...busy, botSkill: 1 }, 'p4')).toBe(0);
    expect(playsAt({ ...busy, botSkill: 5 }, 'p4')).toBe(1);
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

  it('the host starting without waiting closes the choice: the bot stays', () => {
    const g0 = teamDuel(5);
    const cap = arenaOf(g0)!.fill!.captainId;
    const { g } = press(g0, 'host', { type: 'arena_start_now' });
    expect(arenaOf(g)!.briefing!.goAt).toBeTruthy();
    expect(offers(g, cap, NOW)).toEqual([{ type: 'arena_ready' }]);   // the count is on: no more choosing
    expect(press(g, cap, { type: 'arena_fill', bot: false }).error).toBeTruthy();
    expect(arenaOf(g)!.participants).toHaveLength(6);
  });
});
