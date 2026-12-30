// Intents: everything a person can ask the game to do, as data. A phone's buttons and the host
// console's buttons are table offers (core/table.ts); the host's Admin tab adds the admin_*
// intents. parseIntent checks an intent that arrived over the network (shape and bounds);
// dispatch turns it into the plan the click runs, refusing anything not on that person's screen.
import * as A from './actions';
import * as Admin from './admin';
import { pickableJudge } from './criticSetup';
import { isCriticVoice } from './criticVoice';
import { admit, turnAway } from './door';
import { isPhoto } from './pledge';
import type { Rng } from './rng';
import { HOST, perform } from './table';
import type { Offer, Who } from './table';
import { refuse } from './tx';
import { MISFIT } from './types';
import type { Game, Plan } from './types';

export type AdminIntent =
  | { type: 'admin_set_chips'; pid: string; chips: number }
  | { type: 'admin_add_gift'; name: string; ownerId: string }          // a player id or 'misfit'
  | { type: 'admin_save_gift'; giftId: string; name?: string; naughtyLevel: number; ownerId: string | null }
  | { type: 'admin_move_misfit'; giftId: string }
  | { type: 'admin_delete_gift'; giftId: string }
  | { type: 'admin_remove_player_gift'; pid: string }
  | { type: 'admin_reset_turn' }
  | { type: 'admin_undo_duel' }
  | { type: 'admin_end_game' }
  | { type: 'admin_play_again' }
  | { type: 'admin_peek_bids' }
  | { type: 'admin_admit'; pid: string }       // the door (core/door.ts): let a waiting name in
  | { type: 'admin_turn_away'; pid: string }
  | { type: 'admin_remove_player'; pid: string };

export type Intent = Offer | AdminIntent;

// --- parsing ------------------------------------------------------------------------------------

type Field = 'list' | 'photo?' | 'about?' | 'id' | 'id?' | 'idOrNull' | 'text' | 'text?' | 'int' | 'int?' | 'bool' | 'bool?' | 'drawing?' | 'path' | 'action' | 'ids' | 'ids?' | 'mode?' | 'draw?' | 'judge?' | 'voice?';
const INT: Record<string, [number, number]> = {
  amount: [0, 999], index: [0, 50], v: [0, 1e9], score: [-1000, 1000], chips: [0, 9999], naughtyLevel: [0, 20], level: [1, 5], minutes: [-1, 240], seed: [-(2 ** 31), 2 ** 32],
};
const SHAPES: Record<Intent['type'], Record<string, Field>> = {
  bid: { amount: 'int' }, keep: {}, gambit: { giftId: 'id' }, fight: {}, yield: {},
  pick_duel: { index: 'int', name: 'text?' }, spin: {}, call_duel: { pick: 'id' },
  reprisal: { giftId: 'id' }, skip_reprisal: {}, keep_gift: { take: 'bool' }, path: { path: 'path' }, steal: { giftId: 'id' }, cancel_steal: {},
  classic_open: {}, classic_steal: { giftId: 'id' }, classic_keep: {}, classic_swap: { giftId: 'id' },
  nobids_defender: { playerId: 'id' }, duel_ready: {}, name_gift: { name: 'text?' }, pledge_gift: { name: 'text', photo: 'photo?', about: 'about?' }, skip_unwrap: {}, whack: { score: 'int?', final: 'bool?' }, party_ready: {}, sketch: { drawing: 'drawing?' }, drawoff_consent: { ok: 'bool' }, sketch_live: { drawing: 'drawing?' },
  vote_sketch: { pick: 'id' }, arena: { action: 'action', aid: 'id?', v: 'int?' },
  start: {}, draw: { giftName: 'text?', seed: 'int?' }, reveal: {}, skip_bidding: {}, start_duel: {}, start_yield_duel: {},
  host_spin: {}, close_voting: {}, start_duel_app: {}, duel_winner: { id: 'id' }, skip_party: {}, endgame: {},
  reveal_auction: {}, skip_auction: {}, auction_duel: {}, complete_drawoff: {}, intro_done: {}, film_play: {}, film_skip: {}, drawoff_go: {}, drawoff_again: {}, drawoff_pick: {}, review_voice: { on: 'bool' }, end: {},
  arena_pause: {}, arena_resume: {}, arena_cancel: {}, arena_no_contest: {}, arena_continue: {}, arena_ready: {}, arena_fill: { bot: 'bool' }, arena_start_now: {}, arena_skip_practice: {},
  cup_open: {}, cup_play: { index: 'int', lineup: 'ids?' },
  practice_start: { gameId: 'id' },
  set_games: { apps: 'list', room: 'list' }, invite_hide: { game: 'text', off: 'bool' },
  bonus_length: { minutes: 'int' }, bonus_now: { gameId: 'id?' }, bonus_cancel: {},
  lab_start: { gameId: 'id', players: 'ids', mode: 'mode?', duelists: 'ids?', draw: 'draw?' }, critic_setup: { judge: 'judge?', voice: 'voice?' }, lab_end: {}, lab_add_bot: {}, lab_remove_bots: {}, bot_skill: { level: 'int' },
  admin_set_chips: { pid: 'id', chips: 'int' }, admin_add_gift: { name: 'text', ownerId: 'id' },
  admin_save_gift: { giftId: 'id', name: 'text?', naughtyLevel: 'int', ownerId: 'idOrNull' },
  admin_move_misfit: { giftId: 'id' }, admin_delete_gift: { giftId: 'id' }, admin_remove_player_gift: { pid: 'id' },
  admin_reset_turn: {}, admin_undo_duel: {}, admin_end_game: {}, admin_play_again: {}, admin_peek_bids: {},
  admin_admit: { pid: 'id' }, admin_turn_away: { pid: 'id' }, admin_remove_player: { pid: 'id' },
};
// an id is a key into players / gifts: never a name every object already has
const ID = /^(?!(?:__proto__|constructor|prototype)$)[A-Za-z0-9_-]{1,64}$/;
const MAX_TEXT = 80;
const MAX_DRAWING = 600_000; // a phone's JPEG/PNG data URL

function fieldOk(kind: Field, key: string, v: unknown): boolean {
  const optional = kind.endsWith('?');
  if (v === undefined) return optional;
  switch (kind.replace('?', '')) {
    case 'id': return typeof v === 'string' && ID.test(v);
    case 'idOrNull': return v === null || (typeof v === 'string' && ID.test(v));
    case 'text': return typeof v === 'string' && v.trim().length > 0 && v.length <= MAX_TEXT;
    case 'int': {
      const [lo, hi] = INT[key] || [-(2 ** 31), 2 ** 31];
      return Number.isInteger(v) && (v as number) >= lo && (v as number) <= hi;
    }
    case 'bool': return typeof v === 'boolean';
    case 'photo': return isPhoto(v);
    case 'about': return typeof v === 'string' && v.length <= 400;
    case 'drawing': return typeof v === 'string' && v.length <= MAX_DRAWING && /^data:(image\/(png|jpeg|webp)(;base64)?)?,/.test(v);
    case 'path': return v === 'steal' || v === 'auction';
    case 'list': return Array.isArray(v) && v.length <= 60 && v.every((x) => typeof x === 'string' && x.trim().length > 0 && x.length <= MAX_TEXT);   // (may be empty: no games of that kind)
    case 'ids': return Array.isArray(v) && v.length >= 1 && v.length <= 50 && v.every((x) => typeof x === 'string' && ID.test(x));
    case 'mode': return typeof v === 'string' && ['direct_duel', 'free_for_all', 'party_with_duelists', 'captain_teams', 'cooperative'].includes(v);
    case 'draw': return v === 'phone' || v === 'paper';
    case 'judge': return pickableJudge(v);
    case 'voice': return v === 'text' || isCriticVoice(v);
    // a mini-game's own action: a small plain object (the game validates what's inside)
    case 'action': return !!v && typeof v === 'object' && !Array.isArray(v) && JSON.stringify(v).length <= 2000;
    default: return false;
  }
}

/** Check an intent that came over the wire: a known type, exactly its fields, each within bounds. */
export function parseIntent(x: unknown): Intent | { error: string } {
  if (!x || typeof x !== 'object' || Array.isArray(x)) return { error: 'not an intent' };
  const o = x as Record<string, unknown>;
  const shape = typeof o.type === 'string' ? SHAPES[o.type as Intent['type']] : undefined;
  if (!shape) return { error: `unknown intent ${String(o.type).slice(0, 40)}` };
  for (const k of Object.keys(o)) if (k !== 'type' && !(k in shape)) return { error: `${o.type}: unexpected ${k.slice(0, 40)}` };
  for (const [k, kind] of Object.entries(shape)) if (!fieldOk(kind, k, o[k])) return { error: `${o.type}: bad ${k}` };
  return o as unknown as Intent;
}

export const isAdmin = (i: Intent): i is AdminIntent => i.type.startsWith('admin_');

// --- dispatch -----------------------------------------------------------------------------------

/** The plan an intent from `who` produces: table offers through perform(), admin intents for the host only. */
export function dispatch(game: Game, who: Who, intent: Intent, ctx: { now: number; rng: Rng }): Plan {
  if (!isAdmin(intent)) return perform(game, who, intent, ctx);
  if (who !== HOST) return refuse('Only the host can do that');
  switch (intent.type) {
    case 'admin_set_chips': return Admin.setChips(game, intent.pid, intent.chips);
    case 'admin_add_gift': return Admin.addGift(game, `gift_${ctx.now}`, intent.name.trim(), intent.ownerId === MISFIT ? MISFIT : intent.ownerId, ctx.now);
    case 'admin_save_gift': return Admin.saveGift(game, intent.giftId, { name: intent.name, naughtyLevel: intent.naughtyLevel, ownerId: intent.ownerId }, ctx.now);
    case 'admin_move_misfit': return Admin.moveGiftToMisfit(game, intent.giftId, ctx.now);
    case 'admin_delete_gift': return Admin.deleteGift(game, intent.giftId);
    case 'admin_remove_player_gift': return Admin.removePlayerGift(game, intent.pid, ctx.now);
    case 'admin_reset_turn': return Admin.resetTurn(game);
    case 'admin_undo_duel': return Admin.undoDuel(game);
    case 'admin_end_game': return A.endGame(game);
    case 'admin_play_again': return A.playAgain(game);
    case 'admin_peek_bids': return Admin.peekBids(game);
    case 'admin_admit': return admit(game, intent.pid, ctx.now);
    case 'admin_turn_away': return turnAway(game, intent.pid);
    case 'admin_remove_player': return Admin.removePlayer(game, intent.pid, ctx.now);
  }
}
