// The mini-game runtime: runs any registered game the same way. The running game lives at
// game.arena, which never leaves the server (each screen gets game.arenaView instead, made by the
// game's own projectFor*). Every change is one plan (one commit): an action from a participant,
// a deadline, or the host's pause / resume / cancel / no-contest (logged as overrides).
// When the game ends, handoff() returns to the duel: only a `resolved` result with a nominated
// winning duelist names a winner; anything else gives the duel back to the host to decide.
import type { Rng } from '../rng';
import { refuse, Tx } from '../tx';
import type { Game, Plan, PlayerId } from '../types';
import type { Deadline, GameDefinition, GameResult, Lifecycle, MatchCtx, MatchMode, Transition } from './contracts';
import { BOT_NAMES } from '../botPools';
import { CEREMONY_DELAY_MS } from './ceremony';
import { checkAssignment } from './engines/teams';
import { getDef } from './registry';

export interface ArenaInstance {
  instanceId: string;
  gameId: string;
  defVersion: string;
  mode: MatchMode;
  participants: PlayerId[];
  duelists?: [PlayerId, PlayerId];
  config: unknown;
  lifecycle: Lifecycle;
  stateVersion: number;
  state: unknown;
  deadlines: Deadline[];
  /** While paused: what was left on each deadline. */
  paused?: { at: number; left: Record<string, number> };
  /** Recent action ids: a resent action is answered, not replayed. */
  recent: string[];
  result?: GameResult;
  overrides: { at: number; what: string }[];
  startedAt: number;
  /** How many presses the room has taken from each player in this game (core/bots.ts sets a bot's play by the people's). */
  pressed?: Record<PlayerId, number>;
  /** When the game itself ended (not when the host stopped it): its ending stays on the screens for RESULT_HOLD_MS. */
  endedAt?: number;
  /** Before it starts (lifecycle `briefing`): who has said they are ready, and when the 3, 2, 1 ends. */
  briefing?: { ready: Record<PlayerId, true>; goAt?: number; real?: true };
  /** A practice round (the first time a game comes up in a night): nothing it decides counts, and when its
   *  time is up (`endsAt`, set as it begins) or it ends by itself the same game starts again for real. */
  practice?: { on: true; endsAt?: number };
  /** A team game whose teams are uneven: the short team's captain chooses, while the instructions are up, between
   *  a bot to make up the numbers and playing one short (`arenaFill`). The bot is there unless they say otherwise. */
  fill?: FillIn;
}

/** The short team's captain, what they chose, and the bot if they took one. The bot is in this game only: it is
 *  never a player at the table (no chips, gift, bid or vote), and it goes when the game does. */
/** `fixed`: the game always plays a short team with its bot (`alwaysFill`), so there is nothing to choose. */
export interface FillIn { captainId: PlayerId; choice?: 'bot' | 'short'; bot?: { id: PlayerId; name: string }; fixed?: true }

/** Once everyone is ready: 3, 2, 1 and the game starts. */
export const READY_COUNT_MS = 3000;

/** A practice round lasts this long. */
export const PRACTICE_MS = 25_000;
/** After practice: "now for real", and a count this long. */
export const REAL_COUNT_MS = 4000;
/** A practice that ended by itself is on screen this long before the real game is set up. */
export const PRACTICE_END_MS = 1500;

/** A finished game's ending stays up this long before the duel takes over (the host can move on sooner). */
export const RESULT_HOLD_MS = 8000;

/** What each screen is sent instead of the instance (projection.ts). */
export interface ArenaView {
  instanceId: string; gameId: string; mode: MatchMode; lifecycle: Lifecycle; stateVersion: number;
  /** Paused: the game's clock stands at this moment (a screen that draws from the time uses it as "now"). */
  pausedAt?: number;
  /** The game ended by itself at this moment: its ending is on screen until the duel takes over. */
  endedAt?: number;
  participants: PlayerId[]; duelists?: [PlayerId, PlayerId]; result?: GameResult; view: unknown;
  /** The instructions are up: who is ready so far, and (once everyone is) when the countdown ends. */
  briefing?: { ready: PlayerId[]; goAt?: number; real?: true };
  /** A practice round is on: nothing counts; it ends at `endsAt` and the game starts again for real. */
  practice?: { on: true; endsAt?: number };
  /** Uneven teams: the short team's captain, their choice, and the bot they took (if they did). */
  fill?: FillIn;
  /** Something in the game is open to the table's watchers now (the game's `openTo`, e.g. a vote): a phone sitting
   *  this game out shows the game's own card instead of the watcher's. */
  open?: true;
  /** The game named the duel's winner: what they take when it is handed off (core/stakes.ts, added by the projection). */
  stakes?: import('../stakes').DuelStakes;
  /** The duel is a series (a new crew each round): the round and the score (core/series.ts, added by the projection). */
  series?: import('../series').SeriesView;
  /** The game is settling a tied bid: who is tied, and (once it is over) who goes on (core/tiegame.ts, added by the projection). */
  tie?: import('../tiegame').TieView;
}

const RECENT = 64;
export const arenaOf = (game: Game) => game.arena as ArenaInstance | null | undefined;

function ctxFor(game: Game, a: Pick<ArenaInstance, 'instanceId' | 'mode' | 'participants' | 'duelists'>, now: number, rng: Rng, skill?: number): MatchCtx {
  return { instanceId: a.instanceId, mode: a.mode, participants: a.participants, duelists: a.duelists, now, rng,
    connected: (pid) => game.players?.[pid]?.connected !== false,
    // (read here, not from core/bots.ts, which imports this file)
    skill: skill ?? (Math.min(5, Math.max(1, Math.round(game.botSkill ?? 3))) - 1) / 4 };
}

/** Apply a transition: the new state, deadlines, result, events, one version up. */
function commit(tx: Tx, a: ArenaInstance, tr: Transition<unknown>, now: number, extra: Partial<ArenaInstance> = {}) {
  // a bot filling in on a short team earns nothing: it is not at the table
  const bot = a.fill?.bot?.id;
  if (bot && tr.result?.rewards) tr = { ...tr, result: { ...tr.result, rewards: tr.result.rewards.filter((r) => r.playerId !== bot) } };
  const next: ArenaInstance = {
    ...a, ...extra, state: tr.state, stateVersion: a.stateVersion + 1,
    deadlines: tr.result ? [] : tr.deadlines ?? a.deadlines,
    ...(tr.result ? { result: tr.result, lifecycle: tr.result.status === 'cancelled' ? 'cancelled' : 'completed', endedAt: now } : {}),
  };
  tx.set('arena', next);
  for (const e of tr.events || []) tx.event(e, 'duel');
}

/** Start a game inside the caller's transaction. With duelists (gift stakes) the mode must always resolve them. */
export function startArena(tx: Tx, gameId: string, o: { mode: MatchMode; participants: PlayerId[]; duelists?: [PlayerId, PlayerId]; config?: unknown; briefing?: boolean; practice?: boolean; fill?: PlayerId },
  ctx: { now: number; rng: Rng }): { error?: string } {
  const def = getDef(gameId);
  if (!def) return { error: `no game ${gameId}` };
  if (!def.supportedModes.includes(o.mode)) return { error: `${def.label} can't be played as ${o.mode.replace(/_/g, ' ')}` };
  // uneven teams: a bot makes up the numbers from the start (its captain can send it away while the instructions are up)
  const helped = o.fill ? withBot(tx.game, o.participants, o.config, o.duelists, o.fill, ctx.rng) : null;
  if (helped) o = { ...o, participants: helped.participants, config: helped.config };
  const config = def.validateConfig(o.config ?? {});
  if (o.duelists) {
    const can = def.canAlwaysResolve(o.mode, config, o.participants.length);
    if (!can.ok) return { error: `${def.label} can't settle this duel: ${can.reason}` };
  }
  const instanceId = `${gameId}-${ctx.now.toString(36)}-${Math.floor(ctx.rng() * 1e6).toString(36)}`;
  const base = { instanceId, mode: o.mode, participants: o.participants, duelists: o.duelists };
  const tr = def.createInitialState(ctxFor(tx.game, base, ctx.now, ctx.rng), config);
  const a: ArenaInstance = {
    ...base, gameId, defVersion: def.version, config, lifecycle: 'active', stateVersion: 0, state: tr.state,
    deadlines: tr.deadlines || [], recent: [], overrides: [], startedAt: ctx.now,
    ...(o.practice ? { practice: o.briefing ? { on: true as const } : { on: true as const, endsAt: ctx.now + PRACTICE_MS } } : {}),
    ...(helped ? { fill: { captainId: o.fill!, choice: 'bot' as const, bot: helped.bot, ...(def.alwaysFill ? { fixed: true as const } : {}) } } : {}),
  };
  commit(tx, a, tr, ctx.now);
  if (helped) tx.event(`🤖 ${helped.bot.name} joins ${tx.game.players?.[o.fill!]?.name || 'the short team'}'s team for this game`, 'duel');
  // the instructions first: the game is made but holds still (like a pause) until everyone is ready
  const made = tx.get('arena') as ArenaInstance;
  if (o.briefing && made.lifecycle === 'active') {
    const left = Object.fromEntries(made.deadlines.map((d) => [d.id, Math.max(0, d.at - ctx.now)]));
    const ready = Object.fromEntries(o.participants.filter((id) => tx.game.players?.[id]?.isBot).map((id) => [id, true as const]));
    const waiting: ArenaInstance = { ...made, lifecycle: 'briefing', paused: { at: ctx.now, left }, deadlines: [], briefing: { ready } };
    tx.set('arena', awaited(tx.game, waiting).length ? waiting : { ...waiting, briefing: { ready, goAt: ctx.now + READY_COUNT_MS } });
  }
  tx.set('currentTurn/phase', 'minigame_arena').event(`${def.emoji} ${def.label}!`, 'duel');
  return {};
}

/** Who the room is still waiting for before the game starts (a bot is always ready; a dropped phone is not waited for). */
export function awaited(game: Game, a: ArenaInstance): PlayerId[] {
  if (a.lifecycle !== 'briefing') return [];
  return a.participants.filter((id) => { const p = game.players?.[id]; return !!p && !p.isBot && p.connected !== false && !a.briefing?.ready?.[id]; });
}

/** A participant says they are ready; the last one starts the countdown. */
export function arenaReady(game: Game, who: PlayerId, now: number): Plan {
  const a = arenaOf(game);
  if (a?.lifecycle !== 'briefing') return refuse('The game has started');
  if (!a.participants.includes(who)) return refuse("You're not in this game");
  if (a.briefing?.ready?.[who]) return refuse('Already ready');
  const next: ArenaInstance = { ...a, stateVersion: a.stateVersion + 1, briefing: { ...a.briefing, ready: { ...(a.briefing?.ready || {}), [who]: true } } };
  if (!next.briefing!.goAt && !awaited(game, next).length) next.briefing!.goAt = now + READY_COUNT_MS;
  return new Tx(game).set('arena', next).plan();
}

/** May the short team's captain still change their mind (only while the instructions are up, before the count)? */
export const fillOpen = (a: ArenaInstance | null | undefined): boolean => !!a?.fill && !a.fill.fixed && a.lifecycle === 'briefing' && !a.briefing?.goAt;

/** The teams with a bot on the short team (`captainId`'s): who plays, the settings, and the bot. Null when that
 *  team is not the short one. */
function withBot(game: Game, participants: PlayerId[], config: unknown, duelists: [PlayerId, PlayerId] | undefined, captainId: PlayerId, rng: Rng) {
  const cfg = (config || {}) as { teams?: unknown };
  const deal = checkAssignment(cfg.teams, duelists);
  const mine = deal?.teams.find((t) => t.captainId === captainId), theirs = deal?.teams.find((t) => t.captainId !== captainId);
  if (!deal || !mine || !theirs || mine.memberIds.length >= theirs.memberIds.length) return null;
  let id = '';
  do id = `fill_${Math.floor(rng() * 36 ** 6).toString(36).padStart(6, '0')}`; while (game.players?.[id] || participants.includes(id));
  const taken = new Set(Object.values(game.players || {}).map((p) => p.name));
  const start = parseInt(id.slice(5), 36) % BOT_NAMES.length;
  const name = BOT_NAMES.map((_, i) => `Bot ${BOT_NAMES[(start + i) % BOT_NAMES.length]}`).find((n) => !taken.has(n)) ?? 'Bot Helper';
  const teams = deal.teams.map((t) => (t === mine ? { ...t, memberIds: [...t.memberIds, id] } : t));
  return { participants: [...participants, id], config: { ...cfg, teams: { ...deal, teams } }, bot: { id, name } };
}

/** The short team's captain changes their mind: play one short (the bot goes), or have the bot back. Either way the
 *  game is set up afresh with the teams as they now are (nothing has started: the instructions are still up). */
export function arenaFill(game: Game, who: PlayerId, bot: boolean, ctx: { now: number; rng: Rng }): Plan {
  const a = arenaOf(game);
  const def = getDef(a?.gameId);
  if (!a || !def || !a.fill || a.lifecycle !== 'briefing') return refuse('Nothing to choose');
  if (a.fill.fixed) return refuse('This game is always played with the bot helper');
  if (who !== a.fill.captainId) return refuse('The captain of the short team chooses');
  if (a.briefing?.goAt) return refuse('The game is starting');
  if ((a.fill.choice === 'bot') === bot) return refuse(bot ? 'The bot is already helping' : 'Already one short');
  let participants: PlayerId[], config: unknown, fill: FillIn;
  if (bot) {
    const helped = withBot(game, a.participants, a.config, a.duelists, who, ctx.rng);
    if (!helped) return refuse('Your team is not short');
    ({ participants, config } = helped);
    fill = { captainId: who, choice: 'bot', bot: helped.bot };
  } else {
    const gone = a.fill.bot?.id, cfg = (a.config || {}) as { teams?: unknown };
    const deal = checkAssignment(cfg.teams, a.duelists);
    if (!gone || !deal) return refuse('Nothing to choose');
    participants = a.participants.filter((p) => p !== gone);
    config = { ...cfg, teams: { ...deal, teams: deal.teams.map((t) => ({ ...t, memberIds: t.memberIds.filter((p) => p !== gone) })) } };
    fill = { captainId: who, choice: 'short' };
  }
  const instanceId = `${a.gameId}-${ctx.now.toString(36)}-${Math.floor(ctx.rng() * 1e6).toString(36)}`;
  const base = { instanceId, mode: a.mode, participants, duelists: a.duelists };
  const tr = def.createInitialState(ctxFor(game, base, ctx.now, ctx.rng), config as never);
  const left = Object.fromEntries((tr.deadlines || []).map((d) => [d.id, Math.max(0, d.at - ctx.now)]));
  const next: ArenaInstance = { ...a, ...base, config, state: tr.state, stateVersion: a.stateVersion + 1, deadlines: [], paused: { at: ctx.now, left }, fill };
  const team = `${game.players?.[who]?.name || 'the short team'}'s team`;
  return new Tx(game).set('arena', next).event(bot ? `🤖 ${fill.bot!.name} joins ${team} for this game` : `🤖 ${team} plays one short`, 'duel').plan();
}

/** Start the countdown without waiting any longer: the host's button, and the room's own step when nobody is left to wait for. */
export function arenaCountdown(game: Game, now: number, byHost = false): Plan {
  const a = arenaOf(game);
  if (a?.lifecycle !== 'briefing') return refuse('The game has started');
  if (a.briefing?.goAt) return refuse('Already counting down');
  if (!byHost && awaited(game, a).length) return refuse('Still waiting for someone');
  return new Tx(game).set('arena', { ...a, stateVersion: a.stateVersion + 1, briefing: { ready: a.briefing?.ready || {}, goAt: now + READY_COUNT_MS },
    ...(byHost ? { overrides: [...a.overrides, { at: now, what: 'started without waiting' }] } : {}) }).plan();
}

/** The countdown is over: the game's clock starts now (its times move on by however long the instructions were up). */
export function arenaBegin(game: Game, now: number): Plan {
  const a = arenaOf(game);
  if (a?.lifecycle !== 'briefing' || !a.paused) return refuse('The game has started');
  if (!a.briefing?.goAt || a.briefing.goAt > now) return refuse('Not yet');
  const { paused, briefing: _b, ...rest } = a;
  void _b;
  const def = getDef(a.gameId);
  const state = def?.shiftTime ? def.shiftTime(a.state, Math.max(0, now - paused.at)) : a.state;
  const deadlines = Object.entries(paused.left || {}).map(([id, ms]) => ({ id, at: now + ms }));   // (stored state drops an empty map)
  return new Tx(game).set('arena', { ...rest, state, lifecycle: 'active', deadlines, stateVersion: a.stateVersion + 1, startedAt: now,
    ...(a.practice ? { practice: { on: true as const, endsAt: now + PRACTICE_MS } } : {}) }).plan();
}

/** Practice is over (its time is up, it ended by itself, or the host has seen enough): the same game, the same
 *  people and teams, set up afresh and for real after a short count. Nothing the practice decided is kept. */
export function arenaForReal(game: Game, ctx: { now: number; rng: Rng }, byHost = false): Plan {
  const a = arenaOf(game);
  const def = getDef(a?.gameId);
  if (!a?.practice || !def) return refuse('No practice round is on');
  if (a.lifecycle === 'cancelled' || (a.lifecycle === 'completed' && a.endedAt == null)) return refuse('The host stopped the game');
  const due = a.lifecycle === 'completed' ? ctx.now >= (a.endedAt || 0) + PRACTICE_END_MS : a.lifecycle === 'active' && a.practice.endsAt != null && ctx.now >= a.practice.endsAt;
  if (!due && !byHost) return refuse('Still practising');
  const instanceId = `${a.gameId}-${ctx.now.toString(36)}-${Math.floor(ctx.rng() * 1e6).toString(36)}`;
  const base = { instanceId, mode: a.mode, participants: a.participants, duelists: a.duelists };
  const tr = def.createInitialState(ctxFor(game, base, ctx.now, ctx.rng), a.config as never);
  const left = Object.fromEntries((tr.deadlines || []).map((d) => [d.id, Math.max(0, d.at - ctx.now)]));
  const ready = Object.fromEntries(a.participants.map((id) => [id, true as const]));
  const next: ArenaInstance = {
    ...base, gameId: a.gameId, defVersion: def.version, config: a.config, lifecycle: 'briefing', stateVersion: 0, state: tr.state, deadlines: [],
    paused: { at: ctx.now, left }, briefing: { ready, goAt: ctx.now + REAL_COUNT_MS, real: true }, recent: [],
    overrides: byHost && !due ? [{ at: ctx.now, what: 'practice cut short' }] : [], startedAt: ctx.now,
    ...(a.fill ? { fill: a.fill } : {}),
  };
  return new Tx(game).set('arena', next).event(`${def.emoji} That was practice. Now for real!`, 'duel').plan();
}

/** A participant's action: actor, lifecycle, version and id checked; the game validates the rest. */
export function arenaAct(game: Game, who: PlayerId, msg: { action: unknown; aid?: string; v?: number }, ctx: { now: number; rng: Rng }): Plan {
  const a = arenaOf(game);
  const def = getDef(a?.gameId);
  if (!a || !def) return refuse('No game running');
  const playing = a.participants.includes(who);
  // while the instructions are up: only what the game takes before its start (`beforeStart`, e.g. a rider's look)
  const early = a.lifecycle === 'briefing' && playing && !!def.beforeStart?.(msg.action);
  if (a.lifecycle !== 'active' && !early) return refuse(a.lifecycle === 'paused' ? 'The game is paused' : a.lifecycle === 'briefing' ? 'The game has not started' : 'The game is over');
  // someone at the table who is not playing: only what the game opens to them (`openTo`, e.g. a vote)
  if (!playing && !(game.players?.[who] && def.openTo?.(a.state, msg.action))) return refuse("You're not in this game");
  if (msg.aid && a.recent.includes(msg.aid)) return refuse('Already done');
  if (msg.v != null && msg.v !== a.stateVersion) return refuse('The game moved on: try again');
  const mctx = ctxFor(game, a, ctx.now, ctx.rng);
  const check = def.validateAction(mctx, a.state, who, msg.action);
  if (!check.ok) return refuse(check.error);
  const tx = new Tx(game);
  commit(tx, a, def.reduce(mctx, a.state, who, check.action), ctx.now, { ...(playing && !early ? { pressed: { ...a.pressed, [who]: (a.pressed?.[who] || 0) + 1 } } : {}), ...(msg.aid ? { recent: [...a.recent, msg.aid].slice(-RECENT) } : {}) });
  return tx.plan();
}

/** Is something in the running game open to `who`, a player at the table who is not playing it (the game's `openTo`)? */
export function openToWatcher(game: Game, who: PlayerId): boolean {
  const a = arenaOf(game);
  if (!a || a.lifecycle !== 'active' || a.participants.includes(who) || !game.players?.[who]) return false;
  return !!getDef(a.gameId)?.openTo?.(a.state);
}

/** Can `who` act at all right now (the table offers it)? The game's own checks come with the action. */
export function canAct(game: Game, who: PlayerId): boolean {
  const a = arenaOf(game);
  if (a?.lifecycle === 'briefing') return a.participants.includes(who) && !!getDef(a.gameId)?.beforeStart;
  return !!a && a.lifecycle === 'active' && (a.participants.includes(who) || openToWatcher(game, who));
}

/** Example actions for `who` (the table's offers, the simulator's presses). `skill` (0 to 1): how well this hand
 *  plays, when it is not the host's level for the bots. */
export function arenaOffers(game: Game, who: PlayerId, now: number, rng: Rng, skill?: number): unknown[] {
  const a = arenaOf(game);
  const def = getDef(a?.gameId);
  if (!a || !def || !canAct(game, who)) return [];
  return def.offers(ctxFor(game, a, now, rng, skill), a.state, who);
}

/** A deadline came due (the server's clock): the game decides what happens. */
export function arenaDeadline(game: Game, deadlineId: string, ctx: { now: number; rng: Rng }): Plan {
  const a = arenaOf(game);
  const def = getDef(a?.gameId);
  if (!a || !def || a.lifecycle !== 'active') return refuse('No game running');
  const d = a.deadlines.find((x) => x.id === deadlineId);
  if (!d || d.at > ctx.now) return refuse('Not due');
  const tx = new Tx(game);
  commit(tx, a, def.onDeadline(ctxFor(game, a, ctx.now, ctx.rng), a.state, deadlineId), ctx.now);
  return tx.plan();
}

// --- the host -----------------------------------------------------------------------------------

export function arenaPause(game: Game, now: number): Plan {
  const a = arenaOf(game);
  if (a?.lifecycle !== 'active') return refuse('Nothing to pause');
  const left = Object.fromEntries(a.deadlines.map((d) => [d.id, Math.max(0, d.at - now)]));
  return new Tx(game).set('arena', { ...a, lifecycle: 'paused', paused: { at: now, left }, deadlines: [], stateVersion: a.stateVersion + 1,
    overrides: [...a.overrides, { at: now, what: 'paused' }] }).event('⏸️ The host paused the game', 'duel').plan();
}

export function arenaResume(game: Game, now: number): Plan {
  const a = arenaOf(game);
  if (a?.lifecycle !== 'paused' || !a.paused) return refuse('Not paused');
  const deadlines = Object.entries(a.paused.left).map(([id, ms]) => ({ id, at: now + ms }));
  const { paused: _gone, ...rest } = a;
  void _gone;
  const away = Math.max(0, now - a.paused.at);
  if (rest.practice?.endsAt != null) rest.practice = { on: true, endsAt: rest.practice.endsAt + away };   // practice time stood still too
  // a game settled by the clock keeps times in its state: they move on by the length of the pause too
  const def = getDef(a.gameId);
  const state = def?.shiftTime ? def.shiftTime(a.state, Math.max(0, now - a.paused.at)) : a.state;
  return new Tx(game).set('arena', { ...rest, state, lifecycle: 'active', deadlines, stateVersion: a.stateVersion + 1,
    overrides: [...a.overrides, { at: now, what: 'resumed' }] }).event('▶️ The host resumed the game', 'duel').plan();
}

/** The host ends it with no result: the duel goes back to the host, nothing is won or lost. */
export function arenaStop(game: Game, status: 'cancelled' | 'no_contest', now: number): Plan {
  const a = arenaOf(game);
  if (!a || a.lifecycle === 'completed' || a.lifecycle === 'cancelled') return refuse('Nothing to stop');
  const reason = status === 'cancelled' ? 'the host cancelled the game' : 'the host called it a no contest';
  const result: GameResult = { gameId: a.gameId, instanceId: a.instanceId, status, mode: a.mode, winners: [], losers: [], reason,
    ...(a.duelists ? { duel: { duelists: a.duelists, resolutionReason: reason } } : {}) };
  return new Tx(game).set('arena', { ...a, lifecycle: status === 'cancelled' ? 'cancelled' : 'completed', deadlines: [], result, stateVersion: a.stateVersion + 1,
    overrides: [...a.overrides, { at: now, what: status }] }).event(`⏹️ ${reason[0].toUpperCase()}${reason.slice(1)}`, 'duel').plan();
}

/** The game's reward recommendation, as Party points (the caller's claim guards a second payment). A player named
 *  more than once (a team's point and a medal) is paid the sum. */
export function payRewards(tx: Tx, a: ArenaInstance): void {
  const paid: string[] = [], due = new Map<PlayerId, number>();
  for (const r of a.result?.rewards || []) {
    if (Number.isFinite(r.points) && r.points > 0) due.set(r.playerId, (due.get(r.playerId) || 0) + Math.round(r.points));
  }
  for (const [id, points] of due) {
    const p = tx.game.players?.[id];
    if (p) {
      tx.set(`players/${id}/partyPoints`, (p.partyPoints || 0) + points);
      paid.push(`${p.name || 'Someone'} +${points}`);
    }
  }
  if (paid.length) tx.event(`⭐ Party points: ${paid.join(', ')}`, 'duel');
}

/** The game is over: back to the duel. Only a resolved result with a nominated winning duelist names a winner. */
export function handoff(game: Game, now?: number): Plan {
  const a = arenaOf(game);
  const t = game.currentTurn;
  if (!a?.result || !t) return refuse('The game is not over');
  if (a.practice && a.endedAt != null) return refuse('That was only practice');           // (arenaForReal sets up the real one)
  const tx = new Tx(game).claim('currentTurn/arenaHandedOff', a.instanceId).set('arena', null);
  payRewards(tx, a);
  if (t.phase !== 'minigame_arena') return tx.plan();                       // a standalone round: nothing to settle
  tx.set('currentTurn/phase', 'duel');
  const w = a.result.duel?.winningDuelistId;
  if (a.result.status === 'resolved' && w && a.duelists?.includes(w)) {
    tx.set('currentTurn/duelGameWinner', w);
    // the ceremony has told every screen who won and what they take, so the duel is not announced again
    // (not when the host moved on before it came up, or stopped the game: then the verdict says it)
    if (a.endedAt != null && (now == null || now >= a.endedAt + CEREMONY_DELAY_MS)) tx.set('currentTurn/duelAnnounced', w);
  }
  else tx.set('currentTurn/duelGameOutcome', { status: 'no_contest', reason: a.result.reason || 'the game could not decide' });
  return tx.plan();
}

/** The view a screen gets: the game's own projection for that viewer. */
export function arenaView(a: ArenaInstance, viewer: { kind: 'host' } | { kind: 'tv' } | { kind: 'phone'; pid: PlayerId }, now: number): ArenaView {
  const def = getDef(a.gameId) as GameDefinition;
  // while paused the game's clock stands still at the moment of the pause: the view is as it was then,
  // and says so (`pausedAt`), so a screen that draws from the time (a belt, a punch) holds still too
  const pausedAt = (a.lifecycle === 'paused' || a.lifecycle === 'briefing') && a.paused ? a.paused.at : null;
  const at = pausedAt ?? now;
  const view = !def ? null : viewer.kind === 'host' ? def.projectForHost(a.state, at) : viewer.kind === 'tv' ? def.projectForTv(a.state, at) : def.projectForPlayer(a.state, viewer.pid, at);
  return { instanceId: a.instanceId, gameId: a.gameId, mode: a.mode, lifecycle: a.lifecycle, stateVersion: a.stateVersion, ...(pausedAt != null ? { pausedAt } : {}),
    ...(a.endedAt != null ? { endedAt: a.endedAt } : {}),
    ...(a.lifecycle === 'briefing' ? { briefing: { ready: Object.keys(a.briefing?.ready || {}), ...(a.briefing?.goAt ? { goAt: a.briefing.goAt } : {}), ...(a.briefing?.real ? { real: true as const } : {}) } } : {}),
    ...(a.practice ? { practice: a.practice } : {}), ...(a.fill ? { fill: a.fill } : {}),
    ...(a.lifecycle === 'active' && def?.openTo?.(a.state) ? { open: true as const } : {}),
    participants: a.participants, ...(a.duelists ? { duelists: a.duelists } : {}), ...(a.result ? { result: a.result } : {}), view };
}
