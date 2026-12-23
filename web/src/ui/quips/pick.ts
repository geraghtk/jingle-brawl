// Picking a line from a pool of rotating lines (screenPools.ts, mascotPools.ts), with no DOM.
//
// The line is a pure function of (pool, seed, step), so the shared screen, the console and every
// phone, each working it out for itself from the same game, show the same line for the same moment:
//   - the pool is put in an order by a shuffle seeded by `seed` (a room gets its own order);
//   - `step` moves on by one each time the moment comes round, and walks that order, wrapping at the
//     end, so no line comes up again until the whole pool has been used (any `pool.length`
//     consecutive steps are all different).
// Nothing is remembered, so a screen that reloads mid-turn shows the line it showed.
import type { Game } from '../../core/types';
import { BONUS_CHEEK, SCREEN_LINES, type ScreenSpot } from './screenPools';

/** A small, well-spread 32-bit hash of a string (FNV-1a). */
function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

/** A seeded generator in [0, 1) (mulberry32). */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The order the pool's lines come in for this seed: a permutation of 0..n-1. */
export function orderOf(n: number, seed: string): number[] {
  const order = Array.from({ length: n }, (_, i) => i);
  const next = rng(hash(`${seed}#${n}`));
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
  }
  return order;
}

/** Dev only: `?quip=<index>` forces every pool to that line (`[0]` is the old fixed line), so a
 *  layout can be judged on its longest line. Never read in a production build. */
function forced(): number | null {
  if (!import.meta.env?.DEV || typeof location === 'undefined') return null;
  const raw = new URLSearchParams(location.search).get('quip');
  const n = raw == null ? NaN : parseInt(raw, 10);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

/** The line for this moment. `step` is any integer (negative too). */
export function quip<T extends string>(pool: readonly T[], seed: string, step: number): T {
  if (!pool.length) throw new Error('quip: empty pool');
  const f = forced();
  if (f != null) return pool[f % pool.length]!;
  const i = ((Math.trunc(step) % pool.length) + pool.length) % pool.length;
  return pool[orderOf(pool.length, seed)[i]!]!;
}

export interface Fills { name?: string; chips?: string; n?: number | string }

/** Put a name, an amount or a number in a line's placeholders ({name}, {chips}, {n}). */
export function fill(line: string, f: Fills = {}): string {
  return line
    .replace(/\{name\}/g, f.name ?? '')
    .replace(/\{chips\}/g, f.chips ?? '')
    .replace(/\{n\}/g, f.n == null ? '' : String(f.n));
}

/** "4 chips" / "1 chip": the amount with its word, as {chips} wants it. */
export const chipsText = (n: number) => `${n} chip${n === 1 ? '' : 's'}`;

/** A line with a leading {name}: what follows the name (the name itself is the screen's own styled or fitted element). */
export const afterName = (line: string) => line.replace(/^\{name\}/, '');

/** A closing line said with a "!" where it ends in a full stop (a line that asks a question keeps its mark). */
export const exclaim = (line: string) => line.replace(/\.$/, '!');

// --- the room's seed and the counters a moment steps by ---------------------------------------------

/** The room's seed: when it was made (every screen gets the same value in its view). */
export const roomSeedOf = (game: Pick<Game, 'createdAt'>) => String(game.createdAt ?? 0);

/** Which turn of the night it is: the gifts opened so far, counting the one being named (it is not
 *  in the list until named, and a line must not change when it is). Goes up by exactly one a turn. */
export function turnStep(game: Pick<Game, 'gifts' | 'currentTurn'>): number {
  return Object.keys(game.gifts || {}).length + (game.currentTurn?.phase === 'naming' ? 1 : 0);
}

/** How many duels the night has settled (each puts +1 on both duelists). */
export function duelStep(game: Pick<Game, 'players'>): number {
  let sum = 0;
  for (const p of Object.values(game.players || {})) sum += p.duelsFought || 0;
  return Math.floor(sum / 2);
}

/** Spots that come round once a duel, not once a turn. */
const BY_DUEL: ReadonlySet<ScreenSpot> = new Set<ScreenSpot>([
  'verdictWin', 'verdictLose', 'verdictWinChip', 'verdictLoseChip', 'verdictLoseNoReprisal',
  'gameWon', 'gameLost', 'gameMadeIt', 'tooClose', 'nowForReal', 'thatWasPractice',
  'stealTitle', 'reprisalTitle', 'yieldTitle',
]);

/** The line for a spot on a screen, from the game the screen holds. `salt` adds to the seed (a phone's
 *  own id, for a line nobody else sees); `extra` moves the step on (a second moment of one turn). */
export function screenLine(spot: ScreenSpot, game: Game, salt = '', extra = 0): string {
  const step = (BY_DUEL.has(spot) ? duelStep(game) : turnStep(game)) + extra;
  return quip(SCREEN_LINES[spot], `${roomSeedOf(game)}|${spot}|${salt}`, step);
}

/** The line under BONUS ROUND: another each round. */
export const bonusCheek = (game: Game): string => quip(BONUS_CHEEK, `${roomSeedOf(game)}|bonusCheek|`, game.bonus?.count ?? 0);

/** How long each line stays up while the critic judges. */
export const CRITIC_LINE_MS = 3500;

/** What the critic is doing, for as long as the wait lasts (the drawings going out, the answer coming back): reviewing,
 *  contemplating, critiquing, each with a line of the pool after it, then the rest of the pool. No line comes up
 *  twice until every one has. By the room's clock, so every screen says the same. */
export function criticLine(game: Game, now: number): string {
  const mg = game.minigame as { startedAt?: number; judgingStartedAt?: number } | undefined;
  const beat = Math.max(0, Math.floor((now - (mg?.judgingStartedAt ?? mg?.startedAt ?? now)) / CRITIC_LINE_MS));
  const stages = SCREEN_LINES.drawOffStages, pool = SCREEN_LINES.drawOffJudging;
  const at = beat % (stages.length + pool.length);
  if (at < stages.length * 2 && at % 2 === 0) return stages[at / 2]!;
  return screenLine('drawOffJudging', game, '', at < stages.length * 2 ? (at - 1) / 2 : at - stages.length);
}

/** Every line of a spot, as one pattern, for a test that must not pin the app to a line. */
export function spotPattern(spot: ScreenSpot): RegExp {
  const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(SCREEN_LINES[spot].map((l) => esc(l.replace(/\{name\}/g, '').replace(/\|/g, ' ').trim())).join('|'));
}
