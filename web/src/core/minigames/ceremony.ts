// How a finished mini-game is announced: the same words and the same list on every screen, for every
// game, worked out from its GameResult alone (ui/Ceremony.tsx draws it). It decides nothing: the
// result is the game's, the points are paid by handoff().
import type { PlayerId } from '../types';
import type { GameResult } from './contracts';
import type { PartyGame } from '../party';

/** The game's own ending plays for this long before the ceremony comes up over it. */
export const CEREMONY_DELAY_MS = 1800;

export interface CeremonyRow {
  id: PlayerId; points: number; score?: number; rank?: number;
  /** A note beside a score ("tied", "+1 chip Elf Bonus"). */
  tag?: string;
}
export interface Ceremony {
  /** `win`: someone won; `level`: nobody could be picked; `over`: it ended without a winner (a free-for-all with one loser). */
  tone: 'win' | 'level' | 'over';
  headline: string;
  sub: string;
  /** The people the moment belongs to (the winner, the winning team), captain first. */
  stars: CeremonyRow[];
  /** Everyone else who earned Party points (a bystander who never got caught, the best of the rest). */
  also: CeremonyRow[];
  /** The scores, best first, when the game has any (never more than `SCORES`). */
  scores: CeremonyRow[];
  /** What a score counts, one and many (["vote", "votes"]); none: a bare number. */
  unit?: [string, string];
  /** One line of the game's own, from its result (`metrics.line`: "Funniest build: Sir Beep the Bear"). */
  note?: string;
  /** The medallists, gold first, when the game names them (`result.podium`). They are not listed in `also` or `scores` again. */
  podium?: PodiumRow[];
}

export type Medal = 'gold' | 'silver' | 'bronze';
export const MEDALS: readonly Medal[] = ['gold', 'silver', 'bronze'];
export interface PodiumRow {
  id: PlayerId; medal: Medal;
  /** The Party points they earned (none in practice). */
  points?: number;
  /** The game's note for them (`metrics.podiumTags`: a race time). */
  tag?: string;
}

/** The game's own line for its ending: a short string in the result's `metrics.line`, if it has one. */
export const noteOf = (r: GameResult): string | undefined => {
  const line = r.metrics?.line;
  return typeof line === 'string' && line.trim() ? line.trim().slice(0, 80) : undefined;
};

const SCORES = 5;
const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const list = (names: string[]) => (names.length <= 1 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);

/** What to announce for `r` (null: nothing, e.g. the host cancelled it). `practice`: a Game Lab round, where no points are paid. */
export function ceremonyFor(r: GameResult | null | undefined, name: (id: PlayerId) => string, practice = false): Ceremony | null {
  const c = ceremonyOf(r, name, practice);
  const note = c && r ? noteOf(r) : undefined;
  return c && note ? { ...c, note } : c;
}

/** The game's note for each medallist (`metrics.podiumTags`), short strings only. */
const podiumTagsOf = (r: GameResult): Record<PlayerId, string> => {
  const t = r.metrics?.podiumTags;
  if (!t || typeof t !== 'object' || Array.isArray(t)) return {};
  const out: Record<PlayerId, string> = {};
  for (const [id, v] of Object.entries(t as Record<string, unknown>)) if (typeof v === 'string' && v.trim()) out[id] = v.trim().slice(0, 24);
  return out;
};

function ceremonyOf(r: GameResult | null | undefined, name: (id: PlayerId) => string, practice: boolean): Ceremony | null {
  if (!r || r.status === 'cancelled') return null;
  const pts: Record<PlayerId, number> = {};
  if (!practice) for (const w of r.rewards || []) if (w.points > 0) pts[w.playerId] = (pts[w.playerId] || 0) + Math.round(w.points);
  const score: Record<PlayerId, number> = {}, rank: Record<PlayerId, number> = {};
  for (const p of r.performance || []) if (p.score != null) score[p.playerId] = p.score;
  for (const p of r.placements || []) rank[p.playerId] = p.rank;
  const row = (id: PlayerId): CeremonyRow => ({ id, points: pts[id] || 0, ...(score[id] != null ? { score: score[id] } : {}), ...(rank[id] != null ? { rank: rank[id] } : {}) });
  const scored = Object.keys(score).sort((a, b) => (rank[a] ?? 99) - (rank[b] ?? 99) || score[b] - score[a]);
  // the medallists, when the game names them: the rest of the card leaves them out (they are on the podium)
  const tags = podiumTagsOf(r);
  const podiumIds = [...new Set((Array.isArray(r.podium) ? r.podium : []).filter((id) => typeof id === 'string' && id))].slice(0, MEDALS.length);
  const podium: PodiumRow[] = podiumIds.map((id, i) => ({ id, medal: MEDALS[i], ...(pts[id] ? { points: pts[id] } : {}), ...(tags[id] ? { tag: tags[id] } : {}) }));
  const onPodium = (id: PlayerId) => podiumIds.includes(id);
  // (two scores are the duel itself, said already in the headline; a board of noughts says nothing)
  const scores = !(scored.length > 2 && scored.some((id) => score[id] > 0)) ? []
    : !podium.length ? scored.slice(0, SCORES).map(row)
    // the rest of the table under the podium, keeping their places (4th, 5th ...)
    : scored.map((id, i) => ({ ...row(id), rank: rank[id] ?? i + 1 })).filter((x) => !onPodium(x.id)).slice(0, SCORES);
  const c = ceremonyIn(r, name, pts, row, scores);
  return c && podium.length ? { ...c, also: c.also.filter((x) => !onPodium(x.id)), podium } : c;
}

function ceremonyIn(r: GameResult, name: (id: PlayerId) => string, pts: Record<PlayerId, number>, row: (id: PlayerId) => CeremonyRow, scores: CeremonyRow[]): Ceremony {
  // a reason that tells what the loser did ("holding the Gremlin when it went berserk") is said of the loser, by name
  const about = r.duel?.losingDuelistId ?? (r.losers.length === 1 ? r.losers[0] : undefined);
  const why = r.duel?.resolutionReason || r.reason || '';
  const reason = about && /^holding\b/i.test(why) ? `${name(about)} was ${why}` : cap(why);

  if (r.status === 'no_contest') return { tone: 'level', headline: 'No contest', sub: reason, stars: [], also: [], scores };
  if (r.status === 'requires_tiebreaker') return { tone: 'level', headline: 'Too close to call!', sub: r.duel ? 'The host decides the duel.' : reason, stars: [], also: Object.keys(pts).map(row), scores };

  const lead = r.duel?.winningDuelistId;
  const winners = [...(lead && r.winners.includes(lead) ? [lead] : []), ...r.winners.filter((id) => id !== lead)];
  const also = Object.keys(pts).filter((id) => !winners.includes(id)).sort((a, b) => pts[b] - pts[a]).map(row);
  if (!winners.length) {
    const out = r.losers.length === 1 ? name(r.losers[0]) : '';
    return { tone: 'over', headline: out ? `${out} is out!` : 'Game over!', sub: reason, stars: [], also, scores };
  }
  const headline = r.mode === 'captain_teams' && winners.length > 1 ? `${name(winners[0])}'s team wins!`
    : winners.length === 1 ? (r.mode === 'party_with_duelists' ? `${name(winners[0])} wins the duel!` : `${name(winners[0])} wins!`)
    : winners.length <= 3 ? `${list(winners.map(name))} win!` : 'A tie at the top!';
  return { tone: 'win', headline, sub: reason, stars: winners.map(row), also, scores };
}

/** A round of a series (core/series.ts): the round's winner and the score so far, or, when the series is won, the duel's. */
export function withSeries(c: Ceremony, s: { round: number; of: number; toWin: number; wins: Record<PlayerId, number>; over: boolean },
  duelists: [PlayerId, PlayerId], name: (id: PlayerId) => string): Ceremony {
  const lead = c.stars[0]?.id;
  if (c.tone !== 'win' || !lead) return c;
  const score = `${name(duelists[0])} ${s.wins[duelists[0]] || 0}, ${name(duelists[1])} ${s.wins[duelists[1]] || 0}`;
  if (s.over) return { ...c, headline: `${name(lead)}'s team wins the duel!`, sub: `Best of ${s.of}: ${score}.` };
  return { ...c, headline: `Round ${s.round} to ${name(lead)}'s team!`, sub: `${score}. First to ${s.toWin} wins the duel. New crews for round ${s.round + 1}!` };
}

/** A tied bid's game (core/tiegame.ts): who won the tie and what comes next, in a party game's words. Nothing to
 *  say yet when the game could not decide (the table plays another). */
export function withTie(c: Ceremony, tie: { goal: 'pick_one' | 'pick_two'; winners: PlayerId[] }, name: (id: PlayerId) => string, next: { opener?: string; gift?: string } = {}): Ceremony {
  const w = tie.winners;
  if (!w.length) return { ...c, tone: 'level', headline: 'Too close to call!', sub: 'One more game settles the tie.', stars: [] };
  const forGift = next.gift ? ` for ${next.gift}` : ' for the gift';
  const row = (id: PlayerId): CeremonyRow => [...c.stars, ...c.also, ...c.scores].find((r) => r.id === id) ?? { id, points: 0 };
  const also = [...c.stars, ...c.also].filter((r) => !w.includes(r.id) && r.points > 0);
  if (tie.goal === 'pick_two') return { ...c, tone: 'win', headline: `${list(w.map(name))} win the tie!`, sub: `Now they duel each other${forGift}.`, stars: w.map(row), also };
  return { ...c, tone: 'win', headline: `${name(w[0])} wins the tie!`, sub: `Next: a duel with ${next.opener || 'the Opener'}${forGift}.`, stars: w.map(row), also };
}

/** How it went for the person holding this phone. */
export function myEnding(r: GameResult | null | undefined, me: PlayerId, participants: PlayerId[]): 'won' | 'lost' | 'safe' | 'level' | 'watched' {
  if (!r || !participants.includes(me)) return 'watched';
  if (r.status !== 'resolved') return 'level';
  if (r.winners.includes(me)) return 'won';
  if (r.losers.includes(me)) return 'lost';
  return r.winners.length ? 'lost' : 'safe';       // nobody won and it was not me who lost
}

/** The medal this phone's player took, if the game named one for them. */
export const myMedal = (c: Ceremony | null | undefined, me: PlayerId | undefined): Medal | undefined =>
  me ? c?.podium?.find((p) => p.id === me)?.medal : undefined;

/** A medallist's phone says the medal instead of its usual line (undefined: the usual line). */
export function medalLine(c: Ceremony | null | undefined, me: PlayerId | undefined): string | undefined {
  const m = myMedal(c, me);
  return m ? `You took ${m}!` : undefined;
}

/** Whether Party points land on this card (the shared screen chimes for them), a medallist's included. */
export const pointsLand = (c: Ceremony | null | undefined): boolean =>
  !!c && [...c.stars, ...c.also, ...(c.podium || [])].some((r) => (r.points || 0) > 0);

/** Whether this phone has something to cheer (it buzzes): its player won, or took a medal. */
export const cheers = (c: Ceremony | null | undefined, mine: string, me: PlayerId | undefined): boolean =>
  mine === 'won' || !!myMedal(c, me);

/** A party game's results (Sketch-Off, Whack-an-Elf) as the same ceremony: who won the tie (or the duel) and
 *  goes on to duel, the Party points, everyone's score. `next`: who the tie's winner now duels and for what,
 *  when the screen knows. Null until the results are in. */
export function partyCeremony(mg: PartyGame | null | undefined, name: (id: PlayerId) => string, next: { opener?: string; gift?: string } = {}): Ceremony | null {
  const r = mg?.results;
  if (!mg || !r) return null;
  const goal = mg.minigameGoal, tied = mg.tiedBidders || [], winners = r.winners || [], ranking = r.ranking || [];
  const pts = (id: PlayerId) => (goal === 'lab' ? 0 : Math.round(r.points?.[id] || 0));
  const row = (id: PlayerId, i?: number): CeremonyRow => {
    const s = r.scoreOf?.[id];
    const tag = goal === 'lab' ? '' : [r.bonus === id ? '+1 chip Elf Bonus' : '', goal !== 'duel' && tied.includes(id) && !winners.includes(id) ? 'tied' : ''].filter(Boolean).join(' · ');
    return { id, points: pts(id), ...(s != null ? { score: s } : {}), ...(i != null ? { rank: i + 1 } : {}), ...(tag ? { tag } : {}) };
  };
  const scores = ranking.map((id, i) => row(id, i));
  const unit: [string, string] = mg.type === 'sketch_off' ? ['vote', 'votes'] : ['pt', 'pts'];
  const base = { also: [] as CeremonyRow[], scores, unit };
  if (goal === 'bonus') {   // a bonus round: whoever came top, and the Party points it paid
    const top = ranking[0];
    const any = top != null && (r.scoreOf?.[top] ?? 0) > 0;
    return any ? { tone: 'win', headline: `${name(top)} takes the bonus round!`, sub: 'Party points only: every gift stays where it is.', stars: [row(top)], ...base }
      : { tone: 'over', headline: 'Nobody scored!', sub: 'No Party points this round.', stars: [], ...base };
  }
  if (goal === 'lab') {
    const top = ranking[0];
    const any = top != null && (r.scoreOf?.[top] ?? 0) > 0;
    return any ? { tone: 'win', headline: `${name(top)} comes top!`, sub: '', stars: [row(top)], ...base }
      : { tone: 'over', headline: 'Nobody scored!', sub: '', stars: [], ...base };
  }
  if (!winners.length) return { tone: 'level', headline: 'Too close to call!', sub: '', stars: [], ...base };
  const stars = winners.map((id) => row(id));
  const forGift = next.gift ? ` for ${next.gift}` : ' for the gift';
  if (goal === 'duel') return { tone: 'win', headline: `${name(winners[0])} wins the duel!`, sub: '', stars, ...base };
  if (goal === 'pick_two') return { tone: 'win', headline: `${list(winners.map(name))} win the tie!`, sub: `Now they duel each other${forGift}.`, stars, ...base };
  return { tone: 'win', headline: `${name(winners[0])} wins the tie!`, sub: `Next: a duel with ${next.opener || 'the Opener'}${forGift}.`, stars, ...base };
}

/** How a party game went for the person holding this phone. */
export function myPartyEnding(mg: PartyGame | null | undefined, me: PlayerId): 'won' | 'lost' | 'watched' {
  const r = mg?.results;
  if (!mg || !r) return 'watched';
  if (mg.minigameGoal === 'lab' || mg.minigameGoal === 'bonus') return r.ranking?.[0] === me && (r.scoreOf?.[me] ?? 0) > 0 ? 'won' : 'watched';
  if ((r.winners || []).includes(me)) return 'won';
  return (mg.tiedBidders || []).includes(me) ? 'lost' : 'watched';       // the rest played for Party points
}
