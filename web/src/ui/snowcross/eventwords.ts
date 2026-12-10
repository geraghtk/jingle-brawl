// North Pole Snowboard Cross, the team knockout in words: the heading of a heat, what is at stake in it, what a
// row of the bracket says about a rider, and the lines under a heat's result. Every word is worked out from the
// view (core/minigames/snowcross/view.ts) and its plan, so no screen states a rule the plan could contradict.
// Pure: no DOM. The shared screen and the phones say the same thing by reading it here.
import { placed } from '../../core/minigames/snowcross/bracket';
import type { BracketPlan, HeatLine, RoundName } from '../../core/minigames/snowcross/bracket';
import { metres } from '../../core/minigames/snowcross/event';
import { ROUND_LABEL } from '../../core/minigames/snowcross/view';
import type { SnowcrossEventView } from '../../core/minigames/snowcross/view';
import { nameList } from '../../core/names';
import type { PlayerId } from '../../core/types';

const PLACES = ['1st', '2nd', '3rd', '4th'];
/** "1st" to "4th" (a heat holds four at most). */
export const placeWord = (place: number): string => PLACES[place - 1] ?? `${place}th`;
/** A race time as the screens say it: "58.2 s". */
export const timeText = (ms: number): string => `${(ms / 1000).toFixed(1)} s`;
const COUNT = ['no', 'one', 'two', 'three', 'four'];
/** The medals, in podium order. */
export const MEDAL_WORDS = ['gold', 'silver', 'bronze'] as const;

/** A team is its captain's: "Team Ali". */
export const teamTitle = (captainName: string): string => `Team ${captainName}`;

/** The heading of a column of the bracket: "Round one", "Semi-finals", "The final". */
export function roundTitle(name: RoundName, heats = 1): string {
  return name === 'final' ? 'The final' : name === 'semi' && heats > 1 ? 'Semi-finals' : ROUND_LABEL[name];
}
/** A heat's own name inside its round: "Heat 2", "Semi-final 1", "The final". */
export function heatName(name: RoundName, heatNo: number, heatsInRound = 2): string {
  if (name === 'final') return 'The final';
  if (heatsInRound <= 1) return ROUND_LABEL[name];
  return name === 'semi' ? `${ROUND_LABEL.semi} ${heatNo}` : `Heat ${heatNo}`;
}
/** The heading of the heat on deck or on the hill: "Round one · Heat 2 of 3", "Semi-final 1 of 2", "The final". */
export function heatTitle(name: RoundName | null, heatNo: number, heatsInRound: number): string {
  if (!name) return '';
  if (name === 'final') return 'The final';
  if (heatsInRound <= 1) return ROUND_LABEL[name];
  return name === 'semi' ? `${ROUND_LABEL.semi} ${heatNo} of ${heatsInRound}` : `${ROUND_LABEL[name]} · Heat ${heatNo} of ${heatsInRound}`;
}

/** What a heat of round `round` is ridden for, from the plan: how many of it go on and where to, and whether the
 *  round has places for fastest losers. The last round is for gold and the duel. */
export function stakeLine(plan: BracketPlan, round: number): string {
  const r = plan.rounds[round], next = plan.rounds[round + 1];
  if (!r) return '';
  if (!next) return 'For gold, and the duel';
  const k = r.fastestLosers;
  const top = r.through > 1 ? `Top ${COUNT[r.through] ?? r.through}` : '';
  const win = top ? `${top} ${next.name === 'final' ? 'ride for gold' : 'go through'}` : next.name === 'final' ? 'Winner rides for gold' : 'Winner goes through';
  if (k <= 0) return win;
  return `${win}. ${k === 1 ? 'Fastest loser too.' : `The ${COUNT[k] ?? k} fastest losers too.`}`;
}

/** How a row of the bracket stands. `waiting`, `on_deck`, `riding`: not ridden yet. `through`: took one of the
 *  heat's places to go on (its winner, or its runner-up where the top two do). `lucky`: goes on as a fastest loser. `holding`: holds a fastest-loser place while the round is still
 *  being ridden. `out`: knocked out. `dns`: did not start. `gold`, `silver`, `bronze`: a medal. `done`: ridden,
 *  and nothing more to say. */
export type RowState = 'waiting' | 'on_deck' | 'riding' | 'through' | 'lucky' | 'holding' | 'out' | 'dns' | 'gold' | 'silver' | 'bronze' | 'done';
export interface RowOutcome {
  state: RowState;
  /** The ride: a time ("58.2 s") for a finisher, metres ridden ("212 m") for one who did not finish, else empty. */
  time: string;
  /** The outcome in words: "through", "fastest loser", "out", "did not start", a medal, or empty (nothing yet). */
  tag: string;
}
export const OUTCOME_WORDS: Record<RowState, string> = {
  waiting: '', on_deck: '', riding: '', done: '', through: 'through', lucky: 'fastest loser', holding: 'fastest loser',
  out: 'out', dns: 'did not start', gold: 'gold', silver: 'silver', bronze: 'bronze',
};

const seeded = (event: SnowcrossEventView, round: number) => !!event.rounds[round]?.heats.some((h) => h.riders.length > 0);
/** Did `id` go on from round `round`? Known once the round after it is seeded. */
const wentOn = (event: SnowcrossEventView, round: number, id: PlayerId) => !!event.rounds[round + 1]?.heats.some((h) => h.riders.includes(id));
const rideText = (l: HeatLine): string => (l.ms != null ? timeText(l.ms) : !l.dns && l.m >= 1 ? metres(l.m) : '');

/** What the bracket says about rider `id` in heat `heat` of round `round`. */
export function rowOutcome(event: SnowcrossEventView, round: number, heat: number, id: PlayerId): RowOutcome {
  const r = event.rounds[round], h = r?.heats[heat];
  const as = (state: RowState, time = ''): RowOutcome => ({ state, time, tag: OUTCOME_WORDS[state] });
  if (!r || !h) return as('waiting');
  const line = h.lines?.find((l) => l.id === id);
  if (h.state !== 'done' || !line) return h.dns?.includes(id) ? as('dns') : as(h.state === 'done' ? 'done' : h.state);
  const time = rideText(line);
  const medal = event.podium ? event.podium.indexOf(id) : -1;
  const last = round === event.rounds.length - 1;
  if (last) return as(medal >= 0 && medal < 3 ? MEDAL_WORDS[medal] : line.dns ? 'dns' : event.podium ? 'out' : 'done', time);
  // (bronze is won in an earlier round: the faster losing semi-finalist, or round one's fastest loser)
  if (medal === 2 && !wentOn(event, round, id)) return as('bronze', time);
  const top = placed(event.plan.rounds[round] ?? { through: 1 }, line);
  if (seeded(event, round + 1)) return as(wentOn(event, round, id) ? (top ? 'through' : 'lucky') : line.dns ? 'dns' : 'out', time);
  if (top) return as('through', time);
  if (event.bestOfRest.includes(id)) return as('holding', time);
  return as(line.dns ? 'dns' : 'out', time);
}

/** The lines under a heat's result, truest first: who rides on (as many as the plan sends on from a heat; a
 *  walkover said plainly), and who holds or has
 *  taken a fastest-loser place. `nameOf` gives a rider's name. Empty for a heat that has no result. */
export function resultNotes(event: SnowcrossEventView, round: number, heat: number, nameOf: (id: PlayerId) => string): string[] {
  const r = event.rounds[round], h = r?.heats[heat], lines = h?.lines;
  if (!r || !h || !lines?.length) return [];
  const out: string[] = [];
  const last = round === event.rounds.length - 1, forGold = event.plan.rounds[round + 1]?.name === 'final';
  const first = lines[0], won = first && !first.dns ? first.id : null;
  if (last) {
    if (won) out.push(`${nameOf(won)} takes gold`);
    return out;
  }
  const plan = event.plan.rounds[round] ?? { through: 1 };
  const on = lines.filter((l) => placed(plan, l)).map((l) => nameOf(l.id));
  if (won && h.walkover) out.push(`${nameOf(won)} rides alone ${forGold ? 'and is into the final' : 'and goes through'}`);
  else if (on.length) out.push(`${nameList(on)} ${forGold ? (on.length === 1 ? 'rides for gold' : 'ride for gold') : on.length === 1 ? 'goes through' : 'go through'}`);
  else out.push('Nobody started');
  if (seeded(event, round + 1)) {
    const lucky = r.heats.flatMap((x) => x.lines || []).filter((l) => !placed(plan, l) && wentOn(event, round, l.id)).map((l) => nameOf(l.id));
    if (lucky.length) out.push(`${nameList(lucky)} ${lucky.length === 1 ? 'goes through as the fastest loser' : 'go through as the fastest losers'}`);
  } else if (event.bestOfRest.length) {
    out.push(`${event.bestOfRest.length === 1 ? 'Fastest loser so far' : 'Fastest losers so far'}: ${nameList(event.bestOfRest.map(nameOf))}`);
  }
  return out;
}

/** The fastest-loser places of round `round` as the plan has them (0: the round has none). */
export const fastestLoserPlaces = (plan: BracketPlan, round: number): number => plan.rounds[round]?.fastestLosers || 0;
/** The heading of the strip that shows who holds them: "Best of the rest: one more goes through". */
export const bestOfRestTitle = (places: number): string => (places === 1 ? 'Best of the rest: one more goes through' : `Best of the rest: ${COUNT[places] ?? places} more go through`);

/** What comes after the heat on deck, for the riders who should be getting ready: the names of the next heat,
 *  or (when that heat is not drawn yet) the round to come, or the podium after the final. */
export function thenLine(event: SnowcrossEventView, nameOf: (id: PlayerId) => string): string {
  if (!event.at) return '';
  if (event.next.length) return `Then: ${nameList(event.next.map(nameOf))}`;
  const round = event.rounds[event.at.round], after = event.rounds[event.at.round + 1];
  if (round && event.at.heat < round.heats.length - 1) return `Then: ${heatName(round.name, event.at.heat + 2, round.heats.length).toLowerCase()}`;
  if (after) return `Then: ${after.name === 'final' ? 'the final' : after.heats.length > 1 ? 'the semi-finals' : roundTitle(after.name, after.heats.length).toLowerCase()}`;
  return 'Then: the podium';
}
