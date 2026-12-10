// What a phone says in North Pole Snowboard Cross's team knockout: which card a phone shows, and every line on it,
// as pure functions of the view (core/minigames/snowcross/view.ts). One place owns the copy, so it can be tested for
// every status, round and plan. The cards themselves are player/SnowcrossEventCard.tsx.
import type { PlayerId } from '../../core/types';
import { placed } from '../../core/minigames/snowcross/bracket';
import type { BracketPlan, RoundName } from '../../core/minigames/snowcross/bracket';
import { ROUND_LABEL } from '../../core/minigames/snowcross/view';
import type { EventHeatView, SnowcrossEventView, SnowcrossView } from '../../core/minigames/snowcross/view';
import { heatTitle, teamTitle } from './eventwords';

type Namer = (id: PlayerId) => string;

/** Which card a phone shows in the knockout.
 *  `ride`     on the hill (the controller)
 *  `on_deck`  called for the heat about to start
 *  `next`     in the heat after the one now on
 *  `waiting`  their heat is further off (or not drawn yet)
 *  `holding`  lost a heat, holds a fastest-loser place while the round is still ridden
 *  `missed`   their heat is on the hill without them (their phone was not there at the call)
 *  `result`   their heat has just been ridden (the result stage)
 *  `through`, `lucky`, `out` as the status says
 *  `done`     the event is over (the shared ending has the podium)
 *  `watch`    not an entrant */
export type CardKind = 'ride' | 'on_deck' | 'next' | 'waiting' | 'holding' | 'missed' | 'result' | 'through' | 'lucky' | 'out' | 'done' | 'watch';

const NUM = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
/** A small count in words ("two"), a big one in figures. */
export const numWord = (n: number) => NUM[n] ?? String(n);
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
/** "1 race", "3 races"; in words with `words`. */
export function count(n: number, one: string, many = `${one}s`, words = false): string {
  return `${words ? numWord(n) : n} ${n === 1 ? one : many}`;
}
export function ordinal(n: number): string {
  const t = n % 100, u = n % 10;
  return `${n}${t >= 11 && t <= 13 ? 'th' : u === 1 ? 'st' : u === 2 ? 'nd' : u === 3 ? 'rd' : 'th'}`;
}
export const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
export const metresOf = (m: number) => `${Math.max(1, Math.round(m))} m`;
/** "Ali", "Ali and Bo", "Ali, Bo and Cy" (or "or"). */
export function listOf(names: string[], join = 'and'): string {
  return names.length <= 1 ? names[0] || '' : `${names.slice(0, -1).join(', ')} ${join} ${names[names.length - 1]}`;
}

/** "Round one, heat 2", "Semi-final 1", "The final". */
export function heatName(ev: SnowcrossEventView, round: number, heat: number): string {
  const name = ev.plan.rounds[round]?.name ?? ev.rounds[round]?.name;
  return name === 'final' ? 'The final' : name === 'semi' ? `${ROUND_LABEL.semi} ${heat + 1}` : `${ROUND_LABEL.round1}, heat ${heat + 1}`;
}
/** The heat on deck, on the hill or just ridden ('' once the event is over). */
export const heatOn = (ev: SnowcrossEventView) => (ev.at ? heatName(ev, ev.at.round, ev.at.heat) : '');
/** The same as the shared screen heads it ("Round one · Heat 2 of 3"), for the phone's top bar. */
export const heatHeading = (ev: SnowcrossEventView) => heatTitle(ev.roundName, ev.heatNo, ev.heatsInRound);
/** "Race 3 of 9": the heat on now among all the event's races. */
export function raceNo(ev: SnowcrossEventView): string {
  if (!ev.at || !ev.plan.races) return '';
  const n = ev.plan.rounds.slice(0, ev.at.round).reduce((s, r) => s + r.heats.length, 0) + ev.at.heat + 1;
  return `Race ${n} of ${ev.plan.races}`;
}
const heatOf = (ev: SnowcrossEventView, at: { round: number; heat: number } | null | undefined): EventHeatView | undefined =>
  (at ? ev.rounds[at.round]?.heats[at.heat] : undefined);

/** The round after `round` as a goal: "the final", "the semi-finals". */
function goalAfter(ev: SnowcrossEventView, round: number): string {
  const next = ev.plan.rounds[round + 1]?.name;
  return next === 'final' ? 'the final' : next === 'semi' ? 'the semi-finals' : 'the podium';
}
const roundIndex = (ev: SnowcrossEventView, name: RoundName) => Math.max(0, ev.plan.rounds.findIndex((r) => r.name === name));
/** A round as the middle of a sentence: "round one", "the semi-finals", "the final". */
function roundPhrase(name: RoundName | null | undefined): string {
  return name === 'final' ? 'the final' : name === 'semi' ? 'the semi-finals' : 'round one';
}
/** Where a heat was ridden, in a sentence: "your heat", "your semi-final", "the final". */
const inHeat = (name: RoundName) => (name === 'final' ? 'the final' : name === 'semi' ? 'your semi-final' : 'your heat');

/** What a ride in `round` is for, in one short true line. */
export function stakeLine(ev: SnowcrossEventView, round: number): string {
  const r = ev.plan.rounds[round];
  if (!r) return '';
  if (r.name === 'final') return 'The final: win it and your team takes the duel.';
  if (r.name === 'semi') return 'Win and you ride the final for gold.';
  const k = r.fastestLosers;
  const extra = k === 1 ? ' The fastest loser goes through too.' : k > 1 ? ` The ${numWord(k)} fastest losers go through too.` : '';
  return `${r.through > 1 ? `Finish in the top ${numWord(r.through)}` : 'Win your heat'} to reach ${goalAfter(ev, round)}.${extra}`;
}

/** Everyone else in a heat. */
export const rivalsIn = (heat: EventHeatView | undefined, me: PlayerId) => (heat?.riders || []).filter((id) => id && id !== me);
/** "Against Ali", "Against Ali and Bo" ('' when nobody is drawn yet). */
export function against(ids: PlayerId[], name: Namer): string {
  return ids.length ? `Against ${listOf(ids.map(name))}` : '';
}

/** This rider's last ride, as the bracket has it: its round, the line and whether it was a walkover. */
export function lastRide(ev: SnowcrossEventView, me: PlayerId) {
  for (let r = ev.rounds.length - 1; r >= 0; r--) {
    const heats = ev.rounds[r].heats;
    for (let h = heats.length - 1; h >= 0; h--) {
      const line = heats[h].lines?.find((l) => l.id === me);
      if (line) return { round: ev.rounds[r].name, roundAt: r, heatAt: h, line, walkover: !!heats[h].walkover };
    }
  }
  return undefined;
}

/** How the last ride went, in a sentence. */
export function rideLine(ev: SnowcrossEventView, me: PlayerId): string {
  const ride = lastRide(ev, me);
  if (!ride) return '';
  const { line, round, walkover } = ride, where = inHeat(round);
  if (line.dns) return 'You did not start: your phone was not here at the call.';
  if (walkover && line.place === 1) return 'You went through on a walkover.';
  if (line.place === 1) return line.ms != null ? `You won ${where} in ${seconds(line.ms)}.` : `You won ${where}: furthest down when time was called.`;
  return line.ms != null ? `${ordinal(line.place)} in ${where} in ${seconds(line.ms)}.` : `${ordinal(line.place)} in ${where}, ${metresOf(line.m)} down when time was called.`;
}

/** Heats of `round` still to be ridden (the one on the hill counts). */
export const heatsLeft = (ev: SnowcrossEventView, round: number) => (ev.rounds[round]?.heats || []).filter((h) => h.state !== 'done').length;

/** "Two heats to go in round one: a faster loser could still knock you out." */
function holdingLine(ev: SnowcrossEventView, round: number): string {
  const n = heatsLeft(ev, round);
  const left = n ? `${cap(count(n, 'heat', 'heats', true))} to go in ${roundPhrase(ev.plan.rounds[round]?.name)}` : `${cap(roundPhrase(ev.plan.rounds[round]?.name))} is nearly in`;
  return `${left}: a faster loser could still knock you out.`;
}

/** What comes next for a rider who is through. */
function nextRideLine(v: SnowcrossView, me: PlayerId): string {
  const ev = v.event!, my = v.my;
  if (my?.heat && my.racesAway != null) {
    const name = heatName(ev, my.heat.round, my.heat.heat);
    return my.racesAway <= 1 ? `You ride ${name.charAt(0).toLowerCase()}${name.slice(1)} next.` : `Your next ride: ${name}, ${count(my.racesAway, 'race')} from now.`;
  }
  const ride = lastRide(ev, me);
  const round = ride ? ride.roundAt : ev.at?.round ?? 0, goal = goalAfter(ev, round);
  const drawn = goal === 'the semi-finals' ? 'are' : 'is';
  return `${cap(goal)} ${drawn} drawn once ${roundPhrase(ev.plan.rounds[round]?.name)} is in.`;
}

/** Which of my team is still in, for someone to shout for. */
export function teamLine(ev: SnowcrossEventView, me: PlayerId, name: Namer): string {
  const team = ev.teams.find((t) => t.memberIds.includes(me));
  const left = (team?.memberIds || []).filter((id) => id !== me && !ev.out.includes(id));
  if (!left.length) return 'Nobody from your team is left in.';
  return `Your team still wins if ${listOf(left.map(name), 'or')} takes the final. Shout for them!`;
}

/** "Team Ali", as the shared screen says it (eventwords.ts). */
export function teamName(ev: SnowcrossEventView, teamId: 'A' | 'B', name: Namer): string {
  const t = ev.teams.find((x) => x.teamId === teamId);
  return t ? teamTitle(name(t.captainId)) : `Team ${teamId}`;
}

/** Did `me` ride the heat that has just been ridden (the result stage)? */
export function justRode(v: SnowcrossView, me: PlayerId): boolean {
  const h = v.event && heatOf(v.event, v.event.at);
  return v.stage === 'result' && !!h && h.state === 'done' && h.riders.includes(me);
}

/** The card for this phone, from the view alone. */
export function cardOf(v: SnowcrossView, me: PlayerId): CardKind {
  const ev = v.event;
  if (!ev || v.stage === 'done') return 'done';
  const my = v.my;
  if (!my) return 'watch';
  if (my.status === 'riding') return 'ride';
  if (justRode(v, me)) return 'result';
  if (my.status === 'waiting') {
    if (ev.bestOfRest.includes(me)) return 'holding';
    const h = heatOf(ev, ev.at);
    if ((v.stage === 'gate' || v.stage === 'racing') && h?.riders.includes(me) && !v.order.includes(me)) return 'missed';
    return 'waiting';
  }
  return my.status;
}

export interface PhoneWords {
  card: CardKind;
  /** The headline. */
  head: string;
  /** The line under it. */
  sub: string;
  /** What is next, or what to do meanwhile. */
  next: string;
  /** What the coming (or current) ride is for. */
  stake: string;
}

/** A line for the heat now on, to send eyes up. */
function watchLine(v: SnowcrossView): string {
  const ev = v.event!, on = heatOn(ev);
  if (!on) return 'Watch the shared screen.';
  if (v.stage === 'board') return `${on} is being called: watch it on the shared screen.`;
  if (v.stage === 'result') return `${on} is in: the result is on the shared screen.`;
  return `${on} is on the hill: watch the shared screen.`;
}

/** Every line of a phone's card in the knockout. */
export function phoneWords(v: SnowcrossView, me: PlayerId, name: Namer): PhoneWords {
  const card = cardOf(v, me);
  const ev = v.event;
  const out: PhoneWords = { card, head: '', sub: '', next: '', stake: '' };
  if (!ev) return out;
  const my = v.my, now = heatOf(ev, ev.at);
  const mine = my?.heat ? heatOf(ev, my.heat) : undefined;
  const ride = lastRide(ev, me);
  switch (card) {
    case 'ride': {
      const rivals = v.order.filter((id) => id && id !== me);
      out.head = rivals.length === 1 ? `You vs ${name(rivals[0])}` : heatOn(ev);
      out.stake = ev.at ? stakeLine(ev, ev.at.round) : '';
      break;
    }
    case 'on_deck':
      out.head = 'You ride next';
      out.sub = [heatOn(ev), against(rivalsIn(now, me), name)].filter(Boolean).join('. ') + '.';
      out.next = 'Hold your phone level: the gate drops soon after the call.';
      out.stake = ev.at ? stakeLine(ev, ev.at.round) : '';
      break;
    case 'next': {
      out.head = v.stage === 'result' ? 'You ride next' : 'You ride after this race';
      const where = my?.heat ? heatName(ev, my.heat.round, my.heat.heat) : '';
      out.sub = [where, against(rivalsIn(mine, me), name)].filter(Boolean).join('. ') + (where ? '.' : '');
      out.next = watchLine(v);
      out.stake = my?.heat ? stakeLine(ev, my.heat.round) : '';
      break;
    }
    case 'waiting':
      if (my?.heat && my.racesAway != null) {
        out.head = `${count(my.racesAway, 'race')} away`;
        const vs = against(rivalsIn(mine, me), name);
        out.sub = `Your heat: ${heatName(ev, my.heat.round, my.heat.heat)}${vs ? `, ${vs.charAt(0).toLowerCase()}${vs.slice(1)}` : ''}.`;
        out.stake = stakeLine(ev, my.heat.round);
      } else {
        out.head = 'Your heat is not drawn yet';
        out.sub = `It is drawn once ${roundPhrase(ev.roundName)} is in.`;
      }
      out.next = watchLine(v);
      break;
    case 'holding': {
      const round = ride ? ride.roundAt : ev.at?.round ?? 0;
      out.head = 'Fastest loser, as it stands';
      out.sub = rideLine(ev, me);
      out.next = holdingLine(ev, round);
      break;
    }
    case 'missed':
      out.head = 'You missed the gate';
      out.sub = 'Your phone was not here when your heat was called, so it went without you.';
      out.next = watchLine(v);
      break;
    case 'result': {
      const line = ride?.line;
      const where = inHeat(ride?.round ?? 'round1');
      // (a place below first that goes through by the plan says so at once: "2nd in your heat: through!")
      const on = !!line && line.place > 1 && placed(ev.plan.rounds[ride!.roundAt] ?? { through: 1 }, line) && ev.through.includes(me);
      out.head = !line ? 'Your heat is in' : line.dns ? 'You did not start' : line.place === 1 ? (ride!.walkover ? 'Through on a walkover' : `You won ${where}!`) : `${ordinal(line.place)} in ${where}${on ? ': through!' : ''}`;
      out.sub = !line || line.dns || ride!.walkover ? '' : line.ms != null ? `Over the line in ${seconds(line.ms)}.` : `${metresOf(line.m)} down the hill when time was called.`;
      const round = ride ? ride.roundAt : 0;
      if (my?.status === 'out' || ev.out.includes(me)) { out.next = `That is you out. ${teamLine(ev, me, name)}`; break; }
      if (ev.bestOfRest.includes(me)) { out.next = `Fastest loser as it stands. ${holdingLine(ev, round)}`; break; }
      if (ev.lucky.includes(me)) out.next = `Through to ${goalAfter(ev, round)} as a fastest loser.`;
      else if (ev.through.includes(me)) out.next = `Through to ${goalAfter(ev, round)}.`;
      else out.next = 'Waiting on the rest of the round.';
      if (my?.status === 'next') out.next += ' You ride again next race.';
      break;
    }
    case 'through':
    case 'lucky': {
      const round = ride ? ride.roundAt : roundIndex(ev, my?.last?.round ?? 'round1');
      out.head = card === 'lucky' ? 'Through as a fastest loser!' : `Through to ${goalAfter(ev, round)}!`;
      out.sub = card === 'lucky' ? `${rideLine(ev, me)} Fast enough.` : rideLine(ev, me);
      out.next = nextRideLine(v, me);
      out.stake = my?.heat ? stakeLine(ev, my.heat.round) : '';
      break;
    }
    case 'out':
      out.head = outLine(my?.outIn ?? ride?.round ?? 'round1');
      out.sub = rideLine(ev, me);
      out.next = teamLine(ev, me, name);
      out.stake = bronzeLine(ev, my?.outIn ?? ride?.round ?? 'round1');
      break;
    case 'done':
      out.head = 'The knockout is over';
      out.sub = 'The podium is on the shared screen.';
      break;
    case 'watch':
      out.head = 'The snowboard knockout';
      out.sub = heatOn(ev) ? `${v.stage === 'board' ? 'Called to the gate' : v.stage === 'result' ? 'Just ridden' : 'On the hill'}: ${heatOn(ev)}.` : '';
      out.next = 'Watch it on the shared screen.';
      break;
  }
  return out;
}

/** The briefing's lines for the team knockout, for this field's plan (the duel keeps Briefing.tsx's PREVIEW_HOW_TO):
 *  the event, who goes through from a heat of round one (its winner or its top two, and fastest losers only where
 *  the plan has places for them), what the final is worth, then how to ride. */
export function knockoutHowTo(plan: BracketPlan): string[] {
  const first = plan.rounds[0];
  const k = plan.rounds.reduce((s, r) => s + (r.fastestLosers || 0), 0);
  const more = k === 1 ? ' The fastest loser goes through too.' : k > 1 ? ` The ${numWord(k)} fastest losers go through too.` : '';
  const how = !first || first.name === 'final' ? 'One race with everyone in it: the first over the line wins it.'
    : first.through > 1 ? `Top ${numWord(first.through)} of each heat reach ${plan.rounds[1]?.name === 'semi' ? 'the semi-finals' : 'the final'}.${more || ' The rest are out.'}`
    : `Win your heat to go through.${more || ' Lose it and you are out.'}`;
  const sizes = plan.rounds.flatMap((r) => r.heats), lo = Math.min(...sizes), hi = Math.max(...sizes);
  const field = !first || first.name === 'final' ? 'Everyone rides one race, on the shared screen.'
    : `Heats of ${lo === hi ? numWord(hi) : `${numWord(lo)} to ${numWord(hi)}`}, called on the shared screen.`;
  return [
    `Two teams, one hill. ${field}`,
    how,
    'The winner of the final takes the duel for their team. Medals earn Party points.',
    'Tilt your phone to steer, or slide your thumb. Press Jump at the lip of a jump.',
  ];
}

/** Bronze is still open to a rider out in this round ('' when it is not): the faster beaten semi-finalist, or with
 *  no semi-finals the fastest loser of round one (bracket.ts `podium`). */
export function bronzeLine(ev: SnowcrossEventView, round: RoundName): string {
  const semis = ev.plan.rounds.some((r) => r.name === 'semi');
  if (round === 'semi') return 'The faster of the two beaten semi-finalists takes bronze.';
  if (round === 'round1' && !semis) return 'The fastest loser of round one takes bronze.';
  return '';
}

/** "Out in round one", "Out in the semi-final", "Out in the final". */
export function outLine(round: RoundName): string {
  return round === 'final' ? 'Out in the final' : round === 'semi' ? `Out in the ${ROUND_LABEL.semi.toLowerCase()}` : `Out in ${ROUND_LABEL.round1.toLowerCase()}`;
}

/** Should this phone tell the room its look now? Only a look chosen on this page (a page opened afresh must not undo
 *  the room's), only when the room's copy differs, never on a ride or once the event is over (the room refuses
 *  those), and each look once (`sent`: the last one told), so a refusal is not retried on every render. */
export function lookToSend(o: { card: CardKind; picked: boolean; mine: string; room: string; sent: string }): boolean {
  if (!o.picked || o.card === 'ride' || o.card === 'done' || o.card === 'watch') return false;
  return o.mine !== o.room && o.mine !== o.sent;
}
