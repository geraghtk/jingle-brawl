// The party's own moments (`party.*` in ui/sfx.ts), worked out from two states of the room: the one a screen showed
// last and the one it shows now. Pure: `usePartySound` (ui/usePartySound.ts) calls it on each change and plays what
// it returns. The shared screen hears the table's moments, a phone only its own player's. A screen's first look at
// the room never sounds (`was` is null): a page opened mid-game does not replay the night.
//
// What each one keys on:
//   join            the shared screen, the lobby: a player id that was not at the table
//   gameStart       the shared screen: the room leaves the lobby
//   bidsOpen        the shared screen: a bidding phase on a new gift (or a new Misfit auction)
//   bidPlaced       a phone: its own sealed bid lands or changes (a pass a little lower)
//   bidsRevealed    the shared screen: a bidding phase gives way to its reveal
//   outbid          a phone, at that reveal: it bid, and someone else bid more (bids are sealed until then)
//   duelCalled      the shared screen: two new duellists face off (a pending duel, a yield duel or the duel itself)
//   yield           the shared screen: the Opener chooses to yield (it stands in for duelCalled then)
//   gambit/reprisal the shared screen: a Grump's Gambit or Reindeer Reprisal duel is set up (they stand in for
//                   duelCalled), or a Reprisal claims a Misfit outright
//   callIn          the shared screen: a new call on the duel (`throttle` keeps a burst from machine-gunning)
//   callsClose      the shared screen: the calls were open (someone still to call) and now are not, the duel on
//   duelWon         the shared screen: a new `lastDuel` (not when a game's ending card already announced it)
//   stolen          the shared screen: the challenger of a Gambit, a Reprisal or a Lottery Steal won the duel, so
//                   took the defender's gift (it stands in for duelWon)
//   lotterySpin     the shared screen: a name is drawn for the Misfit Lottery
//   lotteryResult   the shared screen: a Misfit Lottery duel is settled (it stands in for duelWon)
//   callRight/Wrong a phone: its right or wrong calls went up
//   standingsMove   the shared screen: the order of the Party Score standings changed (once per change, a beat late)
// (Taps on buttons, party.hostTap and party.phoneTap, are not state: ui/usePartySound.ts listens for them.)
import { duelGameStep } from '../core/duelgame';
import { partyStandings } from '../core/scoring';
import type { Game, PlayerId, Turn } from '../core/types';
import { MISFIT } from '../core/types';
import { voteStatus } from '../core/voting';
import type { MomentId } from './sfx';

/** One state of the room as a screen saw it, with the room's clock then (the calls close on a clock). */
export interface Seen { game: Game; now: number }
/** Whose screen: the shared screen, or one player's phone. */
export type Listener = { kind: 'tv' } | { kind: 'phone'; me: PlayerId };
/** A moment to play: its pitch, and how long after the change to play it (ms). */
export interface PartyCue { id: MomentId; pitch?: number; delay?: number }

/** How long the standings wait, so they do not land on top of the verdict that moved them. */
export const STANDINGS_DELAY_MS = 1500;
/** The loser's line on a verdict speaks after the winner's sound, before the standings move. */
export const LOSER_DELAY_MS = 900;
/** The least time between two of the same moment (a burst of calls is one call-in, then another). */
export const THROTTLE_MS: Partial<Record<MomentId, number>> = { 'party.callIn': 700, 'party.join': 400, 'party.bidPlaced': 300 };

const BIDDING = new Set(['bidding', 'endgame_bidding']);
const REVEALS = new Set(['reveal', 'endgame_reveal', 'endgame_nobids']);
const FACE_OFF = new Set(['duel_pending', 'yield_pending', 'duel']);

const turnOf = (g: Game): Turn | null => g.currentTurn ?? null;

/** A bidding phase and what is up for bids: a gift opened, or a Misfit for one player's auction. */
function biddingKey(t: Turn | null): string | null {
  if (!t || !BIDDING.has(t.phase)) return null;
  return t.phase === 'bidding' ? `gift|${t.giftId}` : `misfit|${t.misfitId}|${t.activePlayerId}`;
}

/** The two duellists and the gift, whatever stage the duel is at (pending, picked, its game being played). */
function duelKey(t: Turn | null): string | null {
  if (!t || t.lab) return null;
  let pair: (PlayerId | undefined)[] = [];
  if (t.phase === 'duel_pending') pair = [t.challengerId, t.openerId];
  else if (t.phase === 'yield_pending') pair = [t.yieldC1, t.yieldC2];
  else if (t.phase === 'duel' || t.phase.startsWith('minigame_')) pair = [t.challengerId, t.defenderId];
  if (!pair[0] || !pair[1]) return null;
  return `${[...pair].sort().join('|')}|${t.giftId ?? t.misfitId ?? ''}`;
}

/** Calls are being taken and someone has still to call. */
function callsOpen(s: Seen): boolean {
  const t = turnOf(s.game);
  if (!t || t.phase !== 'duel' || t.isTiebreak || duelGameStep(s.game)) return false;
  const v = voteStatus(s.game, s.now);
  return v.accepting && v.waiting.length > 0;
}

const voteCount = (t: Turn | null) => Object.keys(t?.duelVotes || {}).length;

const lastDuelKey = (g: Game) => {
  const d = g.lastDuel;
  return d ? `${d.winnerId}|${d.loserId}|${typeof d.at === 'number' ? d.at : ''}` : null;
};

/** The standings' order (ids), among the players in both states. */
function order(g: Game, keep: (id: PlayerId) => boolean): string {
  return partyStandings(g.players).map((r) => r.id).filter(keep).join(',');
}

/** The Misfit Lottery's turn: who was drawn, for which Misfit. */
function lotteryKey(t: Turn | null): string | null {
  return t && t.phase.startsWith('endgame_') ? `${t.activePlayerId}|${t.misfitId}` : null;
}

function tvCues(was: Seen, cur: Seen): PartyCue[] {
  const a = was.game, b = cur.game;
  const ta = turnOf(a), tb = turnOf(b);
  const out: PartyCue[] = [];
  const add = (id: MomentId, extra: Omit<PartyCue, 'id'> = {}) => out.push({ id, ...extra });

  // the lobby
  if (b.phase === 'lobby' && a.phase === 'lobby' && Object.keys(b.players || {}).some((id) => !a.players?.[id])) add('party.join');
  if (a.phase === 'lobby' && b.phase !== 'lobby') add('party.gameStart');

  // a turn's bids
  const bidsNow = biddingKey(tb);
  if (bidsNow && bidsNow !== biddingKey(ta)) add('party.bidsOpen');
  if (ta && tb && BIDDING.has(ta.phase) && REVEALS.has(tb.phase)) add('party.bidsRevealed');

  // the Misfit Lottery draws a name
  const lot = lotteryKey(tb);
  if (tb?.phase === 'endgame_choice' && lot && lot !== lotteryKey(ta)) add('party.lotterySpin');

  // the duel is called: a yield, a Gambit or a Reprisal says so in its own voice
  const duelNow = duelKey(tb);
  const yielded = !!tb && tb.openerChoice === 'yield' && ta?.openerChoice !== 'yield' && !tb.lab;
  if (yielded) add('party.yield');
  else if (tb && FACE_OFF.has(tb.phase) && duelNow && duelNow !== duelKey(ta)) {
    add(tb.isGambit ? 'party.gambit' : tb.isReprisal ? 'party.reprisal' : 'party.duelCalled');
  }
  // a Reprisal that claims a Misfit outright (no one to duel): the turn ends with the Misfit in their hands
  if (ta?.phase === 'reprisal' && ta.reprisalPlayerId && tb?.phase !== 'reprisal') {
    const got = b.players?.[ta.reprisalPlayerId]?.giftId;
    if (got && a.gifts?.[got]?.ownerId === MISFIT && b.gifts?.[got]?.ownerId === ta.reprisalPlayerId) add('party.reprisal');
  }

  // the calls
  const sameDuel = !!duelNow && duelNow === duelKey(ta);
  const closed = sameDuel && callsOpen(was) && !callsOpen(cur);
  if (closed) add('party.callsClose');
  else if (sameDuel && voteCount(tb) > voteCount(ta)) add('party.callIn');

  // the verdict
  const verdict = lastDuelKey(b);
  if (verdict && verdict !== lastDuelKey(a)) {
    const d = b.lastDuel!;
    const special = ta && (ta.isGambit || ta.isReprisal || ta.isEndgameSteal) && d.winnerId === ta.challengerId;
    if (special) add('party.stolen');
    else if (ta?.isMisfitDuel) add('party.lotteryResult');
    else if (!d.announced) add('party.duelWon');
    // ...and a beat later, the loser's line under it (what it cost them); not when a game's own ending said it all
    if (!d.announced) add('party.loser', { delay: LOSER_DELAY_MS });
  }

  // the loser of a duel is asked which gift to keep
  if (tb?.phase === 'keep_choice' && ta?.phase !== 'keep_choice') add('party.keep');

  // the standings (not in the lobby, nor once the night is over: the finale has its own)
  if (a.phase !== 'lobby' && b.phase !== 'lobby' && b.phase !== 'ended') {
    const both = (id: PlayerId) => !!a.players?.[id] && !!b.players?.[id];
    if (order(a, both) !== order(b, both)) add('party.standingsMove', { delay: STANDINGS_DELAY_MS });
  }
  // the board goes up between turns (core/standings.ts): a new leader has a voice of their own
  if (b.standings?.at && b.standings.at !== a.standings?.at) {
    const top = (scores: Record<PlayerId, number> | undefined) => { const best = Math.max(0, ...Object.values(scores || {})); return best > 0 ? Object.keys(scores || {}).filter((id) => scores![id] === best).sort().join(',') : ''; };
    add(top(b.standings.now) && top(b.standings.now) !== top(b.standings.was) ? 'party.leader' : 'party.board');
  }
  // a gift lands on the Misfit pile (a Reprisal that claimed a Misfit has already spoken: one voice for one moment)
  if (!out.some((c) => c.id === 'party.reprisal') && Object.entries(b.gifts || {}).some(([id, g]) => g.ownerId === MISFIT && a.gifts?.[id] && a.gifts[id].ownerId !== MISFIT)) add('party.misfit');
  return out;
}

function phoneCues(was: Seen, cur: Seen, me: PlayerId): PartyCue[] {
  const a = was.game, b = cur.game;
  const ta = turnOf(a), tb = turnOf(b);
  const out: PartyCue[] = [];

  // my own bid lands (on the same gift: a new turn's empty bids are not a bid)
  const mine = tb?.bids?.[me];
  if (mine != null && biddingKey(tb) && biddingKey(tb) === biddingKey(ta)) {
    const before = ta?.bids?.[me];
    if (before == null || before.amount !== mine.amount || before.submittedAt !== mine.submittedAt) {
      out.push({ id: 'party.bidPlaced', ...(mine.amount > 0 ? {} : { pitch: 0.85 }) });
    }
  }
  // the reveal: someone bid more than I did
  if (ta && tb && BIDDING.has(ta.phase) && REVEALS.has(tb.phase)) {
    const bid = tb.bids?.[me]?.amount || 0;
    if (bid > 0 && Object.entries(tb.bids || {}).some(([id, x]) => id !== me && (x?.amount || 0) > bid)) out.push({ id: 'party.outbid' });
  }
  // my calls settle
  const pa = a.players?.[me], pb = b.players?.[me];
  if (pa && pb) {
    if ((pb.votingWins || 0) > (pa.votingWins || 0)) out.push({ id: 'party.callRight' });
    else if ((pb.votingLosses || 0) > (pa.votingLosses || 0)) out.push({ id: 'party.callWrong' });
  }
  return out;
}

/** The party moments to play on one screen as the room goes from `was` to `cur`. Null `was` (the first look): none. */
export function partySounds(was: Seen | null, cur: Seen, who: Listener): PartyCue[] {
  if (!was) return [];
  return who.kind === 'tv' ? tvCues(was, cur) : phoneCues(was, cur, who.me);
}

/** Drop a moment heard less than its `THROTTLE_MS` ago; `last` (moment to time heard) is updated for what passes. */
export function throttle(cues: PartyCue[], last: Partial<Record<MomentId, number>>, at: number): PartyCue[] {
  return cues.filter((c) => {
    const gap = THROTTLE_MS[c.id] ?? 0;
    const prev = last[c.id];
    if (prev != null && at - prev < gap) return false;
    last[c.id] = at;
    return true;
  });
}

/** A button press the tap sound should leave alone: inside a game's own card (`.ap`, the Whack-an-Elf grid), which
 *  sound their own presses, or marked `data-own-sound`. */
export const OWN_SOUND = '.ap, .whack-grid, [data-own-sound]';

/** What a click lands on, as far as the tap needs it (an Element). */
export interface Tappable { closest?: (selector: string) => Tappable | null; disabled?: boolean }

/** Does a click here sound a tap? On a button (or inside one) that is enabled, and not in a card that sounds its own. */
export function tapsOn(target: Tappable | null): boolean {
  const button = typeof target?.closest === 'function' ? target.closest('button') : null;
  if (!button || button.disabled) return false;
  return !button.closest?.(OWN_SOUND);
}
