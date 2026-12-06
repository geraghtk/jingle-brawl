// Bots: stand-in players the host adds in the lobby, so one person can try a mini-game in the Game Lab (or
// watch one on the TV with nobody at all) and, since 2026-11-24, play a whole real game against them. The
// room server plays them (`botMove`, on a tick of its clock). In a mini-game a bot presses what the game
// itself says a simulated hand would (`offers()`), at a person's pace and not always right, so every game
// gets a bot without writing one; in the main game it bids, chooses and calls duels (core/botplay.ts).
import { joinPlayer, MAX_PLAYERS } from './actions';
import { botChoices, botTurnMove } from './botplay';
import { BOT_NAMES } from './botPools';
import { doodle } from './doodle';
import { arenaAct, arenaOf, arenaOffers } from './minigames/runtime';
import { GAMES, whackBounds } from './party';
import type { PartyGame } from './party';
import { reportWhack, submitSketch, voteSketch } from './partyflow';
import type { Rng } from './rng';
import { refuse, Tx } from './tx';
import type { Game, Plan, Player, PlayerId } from './types';

/** How often the room server lets its bots look at the game. */
export const BOT_TICK_MS = 150;
export const MAX_BOTS = 8;

/** The chance a bot acts on a tick when it has something to press (its reaction time), per game. */
const PACE: Record<string, number> = { nutcracker_knockout: 0.5, gift_conveyor: 0.3, mecha_santa: 0.4, elf_tower_wars: 0.25, tower_race: 0.3, tower_clash: 0.3, reindeer_ring_toss: 0.12, pass_the_gremlin: 0.12 };
/** Whack-an-Elf: how long the bots wait for a person to score before they play their own game. */
export const WHACK_WAIT_MS = 6000;
/** The Conveyor: how often a bot fits the wrong piece. */
const SLIP = 0.06;

/** How well the bots play a game with no people in it: 1 (a beginner) to 5 (an expert). Until the host sets it,
 *  a bot in a game with people in it plays as they do (`matched`). */
export const BOT_SKILLS = 5;
export const DEFAULT_BOT_SKILL = 3;
export const botSkill = (game: Game) => Math.min(BOT_SKILLS, Math.max(1, Math.round(game.botSkill ?? DEFAULT_BOT_SKILL)));
/** The same as a number from 0 (a beginner) to 1 (an expert). */
export const skill01 = (game: Game) => (botSkill(game) - 1) / (BOT_SKILLS - 1);
/** A bot's reactions at this skill, as a share of the game's own pace: a beginner is slow, an expert quick. */
const quick = (f: number) => 0.45 + 0.75 * f;
/** How often a bot with something to press dithers instead. */
const dither = (f: number) => 0.3 * (1 - f);

export function setBotSkill(game: Game, level: number): Plan {
  if (!Number.isInteger(level) || level < 1 || level > BOT_SKILLS) return refuse('No such level');
  return new Tx(game).set('botSkill', level).plan();
}

export const isBot = (game: Game, id: PlayerId) => !!game.players?.[id]?.isBot;
export const botIds = (game: Game): PlayerId[] => Object.keys(game.players || {}).filter((id) => isBot(game, id));
export const humans = (game: Game): PlayerId[] => Object.keys(game.players || {}).filter((id) => !isBot(game, id));

/** Team games: a player whose phone has dropped out is played by the room until they are back, so their
 *  team is not a pair of hands short (their job is still theirs: the stand-in presses what a simulated hand
 *  would, exactly as a practice bot does). Only while a team game is running; never a duel, a bid or a vote. */
export function standIns(game: Game): PlayerId[] {
  const a = arenaOf(game);
  if (a?.lifecycle !== 'active' || a.mode !== 'captain_teams') return [];
  return a.participants.filter((id) => { const p = game.players?.[id]; return !!p && !p.isBot && p.connected === false; });
}
/** The bot a short team's captain took for the game on now (core/minigames/runtime.ts: `arenaFill`), if any. */
export const fillInId = (game: Game): PlayerId | null => arenaOf(game)?.fill?.bot?.id ?? null;
/** A fill-in with nobody to go by never plays better than this, whatever the host set for the lab's bots. */
export const FILL_IN_SKILL = 3;
/** Everyone the room plays right now: the practice bots, the stand-ins, and a short team's fill-in. */
export const roomPlayed = (game: Game): PlayerId[] => { const f = fillInId(game); return [...botIds(game), ...standIns(game), ...(f ? [f] : [])]; };

/** A bot in a game with people in it plays as the average of those people. The room counts everyone's presses
 *  (`arena.pressed`): a bot that has pressed less than the people have, each, plays quicker and better, one that
 *  has pressed more plays slower and worse, so it settles at their pace. Until the people have pressed
 *  `MATCH_FROM` times each there is nothing to go by, and it plays as a middling guest. */
export const MATCH_FROM = 3;
const MATCH_GAIN = 1.5;
/** How well `id` plays this game, 0 to 1, set by the people playing it; null with no people in it. */
export function matched(game: Game, id: PlayerId): number | null {
  const a = arenaOf(game);
  if (!a) return null;
  const mine = new Set(roomPlayed(game));
  const people = a.participants.filter((p) => !mine.has(p));
  if (!people.length) return null;
  const pressed = a.pressed || {};
  const theirs = people.reduce((s, p) => s + (pressed[p] || 0), 0) / people.length, own = pressed[id] || 0;
  if (theirs < MATCH_FROM) return 0.5;
  return Math.max(0, Math.min(1, 0.5 + (MATCH_GAIN * (theirs - own)) / Math.max(theirs, own)));
}
/** The host has set a level for the practice bots (the Game Lab's slider): they keep to it, people or no people. */
export const levelSet = (game: Game) => game.botSkill != null;
/** How well `id` plays, 0 to 1. A practice bot whose level the host set plays at it. Any other (a short team's
 *  bot, a stand-in for a dropped phone, a practice bot left alone) plays as the people in the game do; with no
 *  people in it, at the host's level (a short team's bot no higher than `FILL_IN_SKILL`). */
export const playsAt = (game: Game, id: PlayerId): number => {
  if (isBot(game, id) && levelSet(game)) return skill01(game);
  return matched(game, id) ?? (id === fillInId(game) ? (Math.min(botSkill(game), FILL_IN_SKILL) - 1) / (BOT_SKILLS - 1) : skill01(game));
};

/** A new bot in the lobby. */
export function addBot(game: Game, ctx: { now: number; rng: Rng }): Plan {
  if (game.phase !== 'lobby') return refuse('Practice bots are for the lobby only');
  if (game.currentTurn) return refuse('Finish the practice game first');
  const bots = botIds(game);
  if (bots.length >= MAX_BOTS) return refuse(`That is enough bots (${MAX_BOTS})`);
  if (Object.keys(game.players || {}).length >= MAX_PLAYERS) return refuse('The room is full');
  const taken = new Set(Object.values(game.players || {}).map((p) => p.name));
  let id = '';
  do id = `bot_${Math.floor(ctx.rng() * 36 ** 6).toString(36).padStart(6, '0')}`; while (game.players?.[id]);
  // the name follows from the id (no second draw from the room's rng), from a spot in the list on to the first one not taken
  const start = parseInt(id.slice(4), 36) % BOT_NAMES.length;
  const name = BOT_NAMES.map((_, i) => `Bot ${BOT_NAMES[(start + i) % BOT_NAMES.length]}`).find((n) => !taken.has(n)) ?? `Bot ${bots.length + 1}`;
  const joined = joinPlayer(game, { playerId: id, name, uid: null, now: ctx.now });
  if (joined.error) return joined;
  const player = { ...(joined.updates[`players/${id}`] as Player), isBot: true, connected: true };
  return new Tx(game).set(`players/${id}`, player).event(`🤖 ${name} joined to practise`, 'gift').plan();
}

/** The bots leave (the host's button). */
export function removeBots(game: Game): Plan {
  if (game.currentTurn) return refuse('Finish the practice game first');
  const bots = botIds(game);
  if (!bots.length) return refuse('No bots here');
  const tx = new Tx(game);
  for (const id of bots) tx.set(`players/${id}`, null);
  return tx.event('🤖 The practice bots left', 'gift').plan();
}

/** Is there anything on that a bot plays (the room server keeps its tick going while there is)? */
export function botsBusy(game: Game, now = 0): boolean {
  if (standIns(game).length) return true;
  if (fillInId(game) && arenaOf(game)?.lifecycle === 'active') return true;
  const bots = botIds(game);
  if (!bots.length) return false;
  // the main game: a bot has a bid, a choice or a call to make (core/botplay.ts)
  if (game.phase !== 'lobby' && game.currentTurn && bots.some((id) => botChoices(game, id, now).length > 0)) return true;
  const a = arenaOf(game);
  if (a?.lifecycle === 'active' && bots.some((id) => a.participants.includes(id))) return true;
  const mg = game.minigame as PartyGame | undefined;
  return !!mg && mg.type in GAMES && (mg.phase === 'playing' || mg.phase === 'voting') && bots.some((id) => mg.participants?.includes(id));
}

/** How good this bot is at this game, 0 to 1 (the same all game long). */
function knack(id: PlayerId, seed: number): number {
  let h = seed | 0;
  for (const ch of id) h = (Math.imul(h, 31) + ch.charCodeAt(0)) | 0;
  return ((h >>> 0) % 1000) / 1000;
}

/** What one bot does on this tick, if anything. */
export function botMove(game: Game, id: PlayerId, ctx: { now: number; rng: Rng }): Plan | null {
  if (!isBot(game, id) && !standIns(game).includes(id) && id !== fillInId(game)) return null;
  const a = arenaOf(game);
  if (a?.lifecycle === 'active' && a.participants.includes(id)) {
    const f = playsAt(game, id);
    if (ctx.rng() >= (PACE[a.gameId] ?? 0.2) * quick(f)) return null;
    const can = arenaOffers(game, id, ctx.now, ctx.rng, f) as { kind?: string; variant?: number }[];
    if (!can.length || ctx.rng() < dither(f)) return null;
    let action = can[Math.floor(ctx.rng() * can.length)];
    if (action.kind === 'fit' && typeof action.variant === 'number' && ctx.rng() < SLIP + 0.3 * (1 - f) ** 2) action = { ...action, variant: (action.variant + 1) % 3 };
    const plan = arenaAct(game, id, { action }, ctx);
    return plan.error ? null : plan;
  }
  const mg = game.minigame as PartyGame | undefined;
  if (!mg || !(mg.type in GAMES) || !mg.participants?.includes(id)) return isBot(game, id) ? botTurnMove(game, id, ctx) : null;   // (the main game)
  if (mg.type === 'whack_elf' && mg.phase === 'playing') {
    const mine = mg.scores?.[id];
    if (mine?.final) return null;
    const over = ctx.now >= mg.phaseEndsAt;
    if (!over && ctx.rng() >= 0.15) return null;
    // a bot gets a steady share of what the pop-ups so far could have scored
    const elapsed = Math.max(0, ctx.now - (mg.playStartAt ?? ctx.now));
    const f = skill01(game);   // (a middling bot: 30 to 70% of what could be scored, by its knack; a beginner 10 to 35%, an expert 50 to 95%)
    const most = whackBounds(mg.seed, elapsed - 1500).max;
    // with people scoring, a bot scores about what they do, each: a little under or over, by its knack. Someone who
    // has scored nothing is nobody to go by: the bots give the people `WHACK_WAIT_MS` to get going (a score never
    // comes down, so a bot that ran ahead would stay ahead), then play their own game
    const here = levelSet(game) ? [] : (mg.participants || []).filter((p) => !isBot(game, p));
    const people = here.filter((p) => (Number(mg.scores?.[p]?.score) || 0) > 0);
    if (here.length && !people.length && !over && elapsed < WHACK_WAIT_MS) return null;
    const theirs = people.reduce((s, p) => s + (Number(mg.scores![p].score) || 0), 0) / (people.length || 1);
    const score = people.length
      ? Math.round(Math.max(0, Math.min(most, theirs * (0.85 + 0.3 * knack(id, mg.seed)))))
      : Math.round(most * (0.1 + 0.4 * f + (0.25 + 0.3 * f) * knack(id, mg.seed)));
    if (!over && score === (mine?.score ?? 0)) return null;
    return reportWhack(game, id, Math.max(score, mine?.score ?? 0), over, ctx.now);
  }
  if (mg.type === 'sketch_off' && mg.phase === 'playing' && !mg.submissions?.[id]) {
    return ctx.now > (mg.playStartAt ?? 0) + 4000 && ctx.rng() < 0.03 ? submitSketch(game, id, doodle(ctx.rng)) : null;
  }
  if (mg.type === 'sketch_off' && mg.phase === 'voting' && !mg.votes?.[id]) {
    const others = Object.keys(mg.submissions || {}).filter((p) => p !== id);
    return others.length && ctx.rng() < 0.05 ? voteSketch(game, id, others[Math.floor(ctx.rng() * others.length)]) : null;
  }
  return null;
}
