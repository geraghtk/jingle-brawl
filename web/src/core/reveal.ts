// The sealed bids once they are opened, as a list a screen can draw: everyone's bid highest first,
// who is on top, whether the top is a tie. Before the reveal there is nothing to list (a screen's
// view holds other people's bids sealed until then: core/projection.ts), and this says so with null.
import { chipWord, nameList, nameOf } from './names';
import { rankedBids, topTiedBidders } from './rules';
import { sitterOf } from './turn';
import type { Game, PlayerId } from './types';

export { nameList } from './names';

/** The phases in which the table has seen the bids. */
const OPEN_PHASES = new Set(['reveal', 'yield_choice', 'tiebreaker_pending', 'duel_pending', 'yield_pending', 'endgame_reveal']);

export interface BidRow {
  id: PlayerId;
  /** Chips bid; 0 for a pass or for someone who never sent a bid. */
  amount: number;
  /** One of the highest bids (more than one: a tie). */
  top: boolean;
  /** Place among the bids, ties sharing one (1, 1, 3 ...); null for a pass. */
  place: number | null;
  /** The reveal came before they sent anything. */
  missing?: true;
  /** The second-highest bidder under a single top bid: Challenger 2 if the opener yields. */
  runner?: true;
}

export interface RevealedBids {
  rows: BidRow[];
  /** The highest bid (0: nobody bid). */
  top: number;
  /** Who bid it. */
  leaders: PlayerId[];
  tie: boolean;
  /** Whose gift it is (the opener, or the Misfit auction's active player): they do not bid. */
  sitter?: PlayerId;
  /** The second-highest bidder, only when the top bid is not tied (the one the engine would send in: `rankedBids`). */
  runner?: PlayerId;
}

export function revealedBids(game: Game): RevealedBids | null {
  const t = game.currentTurn;
  if (!t || !OPEN_PHASES.has(t.phase)) return null;
  const bids = Object.entries(t.bids || {});
  if (bids.some(([, b]) => b.sealed)) return null;       // a sealed bid is never listed as a pass
  const sitter = sitterOf(t);
  const name = (id: PlayerId) => nameOf(game, id, '');
  const sent = bids.filter(([id]) => id !== sitter)
    .map(([id, b]) => ({ id, amount: Math.max(0, b.amount || 0), at: b.submittedAt ?? 0 }))
    .sort((a, b) => b.amount - a.amount || a.at - b.at || name(a.id).localeCompare(name(b.id)));
  const top = sent.length ? sent[0].amount : 0;
  const tied = sent.filter((r) => top > 0 && r.amount === top).length > 1;
  const runner = tied ? undefined : rankedBids(t).filter(([id]) => id !== sitter)[1]?.[0];
  const rows: BidRow[] = sent.map((r) => ({
    id: r.id, amount: r.amount, top: top > 0 && r.amount === top,
    place: r.amount > 0 ? 1 + sent.filter((o) => o.amount > r.amount).length : null,
    ...(r.id === runner ? { runner: true as const } : {}),
  }));
  for (const id of Object.keys(game.players || {})) {
    if (id !== sitter && !game.players![id].isBot && !rows.some((r) => r.id === id)) rows.push({ id, amount: 0, top: false, place: null, missing: true });
  }
  const leaders = rows.filter((r) => r.top).map((r) => r.id);
  return { rows, top, leaders, tie: leaders.length > 1, ...(sitter ? { sitter } : {}), ...(runner ? { runner } : {}) };
}

/** The bars of the reveal on a big screen go up one at a time: the first after BAR_FIRST_MS, then one every BAR_STEP_MS. */
export const BAR_FIRST_MS = 400, BAR_STEP_MS = 600;
/** When bar `i` (from 0) is up, counted from the moment the chart appears. */
export const barUpAt = (i: number) => BAR_FIRST_MS + i * BAR_STEP_MS;

/** The reveal as a bar chart: a bar for each bid (the highest `maxBars` of them on a screen that must not
 *  overflow), and under it `rest`: the bids that got no bar, then the passes. Someone who sent nothing at
 *  all is in neither (the phone's list says "no bid" for them). */
export function revealChart(r: RevealedBids | null, maxBars = Infinity): { bars: BidRow[]; rest: BidRow[] } {
  const rows = (r?.rows || []).filter((row) => !row.missing);
  const bars = rows.filter((row) => row.amount > 0).slice(0, maxBars);
  return { bars, rest: rows.filter((row) => !bars.includes(row)) };
}

/** What the opened bids mean, for every screen to say in its own words. */
export interface RevealOutcome {
  /** `nobids`: nobody bid. `single`: one challenger (in a Misfit auction: the highest bidder, however many bid).
   *  `second`: a top bid and a runner-up, so the opener may yield. `tie`: `n` share the top bid. */
  kind: 'nobids' | 'single' | 'second' | 'tie';
  /** A Misfit auction (the sitter is the Lottery's active player), not a main-game turn. */
  auction: boolean;
  /** Whose gift it is. */
  sitter?: PlayerId;
  /** The highest bid (0: nobody bid). */
  top: number;
  /** Who bid it (more than one only for `tie`). */
  leaders: PlayerId[];
  /** How many share the top bid (1 unless `tie`, 0 for `nobids`). */
  n: number;
  /** `single` / `second`: who duels the sitter if it comes to a fight. */
  challenger?: PlayerId;
  /** `second`: the runner-up, who fights the challenger if the opener yields. */
  second?: PlayerId;
  /** What happens now, and whose move it is (the duelists' Ready for `duel`). */
  next: 'keep_or_gambit' | 'pick_defender' | 'fight_or_yield' | 'duel';
  waitsFor: PlayerId[];
}

/** Null before the reveal (and for a view that still holds a sealed bid), as revealedBids. */
export function revealOutcome(game: Game): RevealOutcome | null {
  const t = game.currentTurn;
  if (!t || !OPEN_PHASES.has(t.phase)) return null;
  if (Object.values(t.bids || {}).some((b) => b.sealed)) return null;
  const sitter = sitterOf(t);
  const auction = t.phase === 'endgame_reveal';
  const bids = rankedBids(t);
  const base = { auction, ...(sitter ? { sitter } : {}) };
  const sits = sitter ? [sitter] : [];
  if (!bids.length) return { ...base, kind: 'nobids', top: 0, leaders: [], n: 0, next: auction ? 'pick_defender' : 'keep_or_gambit', waitsFor: sits };
  const [[c1, top], second] = bids;
  const tied = topTiedBidders(t);
  // (a Misfit auction has no yield and no tie-break: the first of the highest bidders duels the active player)
  if (auction || !second) return { ...base, kind: 'single', top, leaders: auction ? tied : [c1], n: 1, challenger: c1, next: 'duel', waitsFor: [c1, ...sits] };
  if (tied.length >= 2) return { ...base, kind: 'tie', top, leaders: tied, n: tied.length, next: 'fight_or_yield', waitsFor: sits };
  return { ...base, kind: 'second', top, leaders: [c1], n: 1, challenger: c1, second: second[0], next: 'fight_or_yield', waitsFor: sits };
}

/** The reveal in one plain sentence, from `me`'s seat ("You have the top bid: 4 chips."). */
export function revealSummary(game: Game, r: RevealedBids, me?: PlayerId): string {
  const chips = chipWord(r.top);
  const who = (id: PlayerId) => (id === me ? 'you' : nameOf(game, id));
  if (!r.leaders.length) return 'Nobody bid.';
  if (r.tie) {
    // "you" goes last so the sentence reads "Alice and you"
    const names = [...r.leaders].sort((a, b) => Number(a === me) - Number(b === me)).map(who);
    const kind = r.leaders.length === 2 ? 'A tie' : `A ${r.leaders.length}-way tie`;
    return `${kind} at ${chips}: ${nameList(names)}.`;
  }
  return r.leaders[0] === me ? `You have the top bid: ${chips}.` : `${who(r.leaders[0])} has the top bid: ${chips}.`;
}
