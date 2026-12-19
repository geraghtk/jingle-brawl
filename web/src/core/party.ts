// Party mini-games (Sketch-Off, Whack-an-Elf): the rules. The whole table plays; one
// ranking settles the tie (best-placed tied bidder, two after a yield) and pays party
// points 3/2/1 plus an Elf Bonus chip to the best finisher outside the tie.
import { rng } from './rng';
import { SKETCH_PROMPTS_MORE } from './botPools';
import type { PartyPrize, PlayerId } from './types';

export type PartyType = 'sketch_off' | 'whack_elf';
export type PartyPhase = 'intro' | 'playing' | 'voting' | 'results';

export interface PartyResults {
  ranking: PlayerId[];
  scoreOf: Record<PlayerId, number>;
  points: Record<PlayerId, number>;
  bonus: PlayerId | null;
  winners: PlayerId[];
}

export interface PartyGame {
  type: PartyType;
  phase: PartyPhase;
  seed: number;
  participants: PlayerId[];
  tiedBidders: PlayerId[];
  minigameGoal: 'pick_one' | 'pick_two' | 'duel' | 'lab' | 'bonus';   // bonus = a bonus round (core/bonus.ts): Party points, nothing else
  // // duel = an in-app duel game (duelgame.ts); lab = Game Lab practice (nothing won)
  prize: PartyPrize;
  startedAt: number;
  phaseEndsAt: number;
  /** The intro waits for everyone to press Ready (settings.readyCheck): no clock until they have (`ready`: who has). */
  awaiting?: boolean;
  ready?: Record<PlayerId, true>;
  playStartAt?: number;
  prompt?: string;
  scores?: Record<PlayerId, { score: number; final?: boolean }>;
  submissions?: Record<PlayerId, string>;
  /** Sketch-Off, while drawing: each phone's small snapshot of its pad so far (server only: see `wall`). */
  live?: Record<PlayerId, string>;
  /** Sketch-Off, while drawing, as the TV and the console receive it (core/projection.ts): the drawings
   *  as they grow, in a shuffled order with no names (slot `s00`, `s01`, ...). */
  wall?: Record<string, { img?: string; done?: boolean }>;
  votes?: Record<PlayerId, PlayerId>;
  claims?: Record<string, boolean>;
  results?: PartyResults;
  /** Deciding a duel (`minigameGoal: 'duel'`), with the results in: what the winner takes (core/stakes.ts, added by the projection). */
  stakes?: import('./stakes').DuelStakes;
}

/** `maxPlayers`: the most people it holds, when it has a limit; a bigger table takes turns (core/roster.ts). */
export const GAMES: Record<PartyType, { label: string; emoji: string; introMs: number; playMs: number; voteMs?: number; maxPlayers?: number; rules: string }> = {
  sketch_off: {
    label: 'Sketch-Off', emoji: '✏️', introMs: 7000, playMs: 60000, voteMs: 30000, maxPlayers: 15,
    rules: 'Everyone draws the same prompt. Then everyone votes for their favourite (not your own!).',
  },
  whack_elf: {
    label: 'Whack-an-Elf', emoji: '🔨', introMs: 7000, playMs: 20000,
    rules: 'Tap the elves as they pop up. The faster you tap, the more it scores (up to 3). Golden elves score double. Three in a row is a roll: every hit scores 1 more until you miss one. Tap the Grump and lose 3!',
  },
};
export const METHODS = Object.keys(GAMES) as PartyType[];
export const RESULTS_MS = 9000;
const PLACE_POINTS = [3, 2, 1];

export const SKETCH_PROMPTS = [
  'A reindeer on a skateboard', 'Santa stuck in a chimney', 'A snowman at the beach',
  'An elf lifting weights', 'The Grump doing yoga', 'A penguin opening a present',
  'A gingerbread house on fire', 'Rudolph with a cold', 'A Christmas tree in a tiny car',
  'Mrs Claus riding a motorbike', 'A polar bear ice skating', 'A sleigh with a flat tyre',
  'A cat attacking the wrapping paper', 'Santa on a treadmill', 'A reindeer at the dentist',
  'An elf asleep on the job', 'A snowman with a sunburn', 'The ugliest Christmas sweater ever',
  'A present that is obviously a bike', 'Grandma winning a snowball fight', 'A turkey hiding from the cook',
  'A gift wrapped by a toddler', 'A Christmas tree falling over', 'A penguin delivering presents',
  'A sleigh stuck in traffic', 'A dog wearing antlers and hating it', 'Mistletoe in an awkward place',
  'A stocking that is far too full', 'The Grump at a gift exchange', 'A reindeer singing karaoke',
  'A fruitcake used as a doorstop', 'A gingerbread man running late', 'Carolers nobody asked for',
  'A candle that smells like socks', 'An elf on a coffee break', 'Santa squeezing into his suit',
  ...SKETCH_PROMPTS_MORE,
];

export type WhackKind = 'elf' | 'gold' | 'grump';
export interface WhackPop { at: number; cell: number; kind: WhackKind; upMs: number }

/** Points for a tap `frac` of the way through a pop-up (0 = just appeared): speed pays. */
export function whackPoints(kind: WhackKind, frac: number): number {
  if (kind === 'grump') return -3;
  const speed = frac < 1 / 3 ? 3 : frac < 2 / 3 ? 2 : 1;
  return kind === 'gold' ? speed * 2 : speed;
}

/** Pop-ups for one Whack-an-Elf game (same seed → same sequence on every phone). */
export function whackSequence(seed: number, playMs = GAMES.whack_elf.playMs): WhackPop[] {
  const r = rng(seed);
  const items: WhackPop[] = [];
  const busyUntil = Array(9).fill(0) as number[];
  for (let at = 600; at < playMs - 700; at += 260 + r() * 260) {
    const progress = at / playMs;
    const upMs = Math.round(1000 - 450 * progress); // speeds up as the game goes on
    const free = busyUntil.map((t, cell) => (t <= at ? cell : -1)).filter((c) => c >= 0);
    if (!free.length) continue;
    const cell = free[Math.floor(r() * free.length)];
    const roll = r();
    const kind: WhackKind = roll < 0.1 ? 'gold' : roll < 0.26 ? 'grump' : 'elf';
    busyUntil[cell] = at + upMs + 120;
    items.push({ at: Math.round(at), cell, kind, upMs });
  }
  return items;
}

/** A roll: this many hits in a row (no elf let go, no Grump tapped) and every hit from then on scores a bonus. */
export const WHACK_ROLL = 3;
export const WHACK_ROLL_BONUS = 1;
/** One tap on a pop-up, `frac` of the way through its time up, with `streak` hits in a row before it:
 *  what it scores and the streak after. The Grump costs points and ends the roll. */
export function whackTap(kind: WhackKind, frac: number, streak: number): { points: number; streak: number; roll: boolean } {
  if (kind === 'grump') return { points: whackPoints(kind, frac), streak: 0, roll: false };
  const next = streak + 1, roll = next >= WHACK_ROLL;
  return { points: whackPoints(kind, frac) + (roll ? WHACK_ROLL_BONUS : 0), streak: next, roll };
}

/** A phone's clock may run this far ahead of the room's: a pop-up it already tapped counts. */
export const WHACK_CLOCK_SLACK_MS = 1500;

/** The most (and least) anyone can have scored `elapsedMs` into a Whack-an-Elf game: every elf and
 *  golden elf up so far tapped at its fastest, in one unbroken roll, no Grump (the least: every Grump,
 *  nothing else). The room holds a phone's reported score to this: it can't claim a thousand. */
export function whackBounds(seed: number, elapsedMs = Infinity, playMs = GAMES.whack_elf.playMs): { min: number; max: number } {
  let min = 0, max = 0, streak = 0;
  for (const p of whackSequence(seed, playMs)) {
    if (p.at > elapsedMs + WHACK_CLOCK_SLACK_MS) break;
    if (p.kind === 'grump') { min += whackPoints('grump', 0); continue; }
    const tap = whackTap(p.kind, 0, streak);
    max += tap.points;
    streak = tap.streak;
  }
  return { min, max };
}

/** Sketch-Off's wall of drawings in progress: who is at which easel (a shuffle from the game's seed that
 *  no screen can work back to a name), and a snapshot's size limit (a phone sends about 5 KB). */
export const MAX_LIVE = 40_000;
export const wallOrder = (mg: Pick<PartyGame, 'participants' | 'seed'>): PlayerId[] => rank(mg.participants || [], {}, (mg.seed ^ 0x5eed) >>> 0);
export const wallSlot = (i: number) => `s${String(i).padStart(2, '0')}`;

/** Sketch-Off score = votes received (no self-votes, only for real drawings). */
export function sketchScores(votes: Record<PlayerId, PlayerId> | undefined, submissions: Record<PlayerId, unknown> | undefined) {
  const scoreOf: Record<PlayerId, number> = {};
  for (const pid of Object.keys(submissions || {})) scoreOf[pid] = 0;
  for (const [voter, target] of Object.entries(votes || {})) {
    if (voter !== target && target in scoreOf) scoreOf[target]++;
  }
  return scoreOf;
}

/** Whack-an-Elf score = the latest score each phone reported. */
export function whackScores(scores: PartyGame['scores']) {
  const scoreOf: Record<PlayerId, number> = {};
  for (const [pid, s] of Object.entries(scores || {})) scoreOf[pid] = Number(s?.score) || 0;
  return scoreOf;
}

/** Everyone, best first. Equal scores are ordered by a seeded coin, not by seat. */
export function rank(participants: PlayerId[], scoreOf: Record<PlayerId, number>, seed: number): PlayerId[] {
  const r = rng(seed ^ 0x5eed);
  const coin = Object.fromEntries(participants.map((id) => [id, r()]));
  return [...participants].sort((a, b) =>
    (scoreOf[b] ?? -Infinity) - (scoreOf[a] ?? -Infinity) || coin[a] - coin[b]);
}

/** Tiebreak winners: tied bidders in ranking order — 1 to duel the Opener, 2 after a yield. */
export function tieWinners(ranking: PlayerId[], tiedBidders: PlayerId[], goal: PartyGame['minigameGoal']): PlayerId[] {
  const placed = ranking.filter((id) => tiedBidders.includes(id));
  const missing = tiedBidders.filter((id) => !placed.includes(id));
  return [...placed, ...missing].slice(0, goal === 'pick_two' ? 2 : 1);
}

/** 3/2/1 party points to scorers; the Elf Bonus to the best scorer outside the tie. */
export function rewards(ranking: PlayerId[], scoreOf: Record<PlayerId, number>, tiedBidders: PlayerId[], prize: PartyPrize = 'points_chips') {
  const points: Record<PlayerId, number> = {};
  let bonus: PlayerId | null = null;
  if (prize === 'none') return { points, bonus };
  const scorers = ranking.filter((id) => (scoreOf[id] ?? 0) > 0);
  scorers.slice(0, PLACE_POINTS.length).forEach((id, i) => { points[id] = PLACE_POINTS[i]; });
  if (prize === 'points_chips') bonus = scorers.find((id) => !tiedBidders.includes(id)) ?? null;
  return { points, bonus };
}

export function results(mg: PartyGame): PartyResults {
  const participants = mg.participants || [];
  const scoreOf = mg.type === 'sketch_off' ? sketchScores(mg.votes, mg.submissions) : whackScores(mg.scores);
  const ranking = rank(participants, scoreOf, mg.seed || 1);
  const tied = mg.tiedBidders || [];
  const { points, bonus } = rewards(ranking, scoreOf, tied, mg.prize);
  return { ranking, scoreOf, points, bonus, winners: tieWinners(ranking, tied, mg.minigameGoal) };
}

/** Sketch-Off moves on as soon as every drawing (or every possible vote) is in. */
export function everyoneDone(mg: PartyGame): boolean {
  if (mg.type !== 'sketch_off') return false;
  const n = (mg.participants || []).length;
  if (mg.phase === 'playing') return Object.keys(mg.submissions || {}).length >= n;
  if (mg.phase === 'voting') {
    const drawings = Object.keys(mg.submissions || {});
    const canVote = (mg.participants || []).filter((id) => drawings.some((d) => d !== id));
    return Object.keys(mg.votes || {}).length >= canVote.length;
  }
  return false;
}
