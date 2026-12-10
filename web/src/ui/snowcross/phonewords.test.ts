// The words on a phone in the snowboard knockout: the card each status gets, and every line on it, for every round,
// plans with and without fastest losers and with and without semi-finals, counts of one and many, and the house
// rules (no em dash, never "TV").
import { describe, expect, it } from 'vitest';
import { planFor } from '../../core/minigames/snowcross/bracket';
import type { BracketPlan, HeatLine } from '../../core/minigames/snowcross/bracket';
import { snowcrossView } from '../../core/minigames/snowcross/view';
import type { EventHeatView, MyEventView, SnowcrossEventView, SnowcrossView, Stage } from '../../core/minigames/snowcross/view';
import {
  bronzeLine, cardOf, count, heatHeading, heatName, heatsLeft, knockoutHowTo, listOf, lookToSend, ordinal, outLine, phoneWords, raceNo,
  rideLine, stakeLine, teamLine, teamName,
} from './phonewords';
import type { CardKind, PhoneWords } from './phonewords';

const NAMES: Record<string, string> = { a1: 'Ali', a2: 'Bo', a3: 'Cy', b1: 'Dee', b2: 'Eve', b3: 'Fox', a4: 'Gus', b4: 'Hal' };
const name = (id: string) => NAMES[id] || id;
const seen: string[] = [];
const said = (w: PhoneWords) => { seen.push(w.head, w.sub, w.next, w.stake); return w; };

/** A knockout of `n` riders (teams a1.. and b1..), every heat waiting; `heats` fills some in, keyed "round.heat". */
function event(n: number, heats: Record<string, Partial<EventHeatView>> = {}, more: Partial<SnowcrossEventView> = {}, plan: BracketPlan = planFor(n)): SnowcrossEventView {
  const a = Array.from({ length: Math.ceil(n / 2) }, (_, i) => `a${i + 1}`), b = Array.from({ length: Math.floor(n / 2) }, (_, i) => `b${i + 1}`);
  return {
    teams: [{ teamId: 'A', captainId: 'a1', memberIds: a }, { teamId: 'B', captainId: 'b1', memberIds: b }],
    teamOf: Object.fromEntries([...a.map((id) => [id, 'A']), ...b.map((id) => [id, 'B'])]),
    plan,
    rounds: plan.rounds.map((r, i) => ({ name: r.name, heats: r.heats.map((_, k): EventHeatView => ({ riders: [], state: 'waiting', ...heats[`${i}.${k}`] })) })),
    at: { round: 0, heat: 0 }, roundName: plan.rounds[0].name, heatNo: 1, heatsInRound: plan.rounds[0].heats.length,
    next: [], lucky: [], bestOfRest: [], through: [], out: [], outIn: {}, allLooks: {},
    ...more,
  };
}
function view(ev: SnowcrossEventView, stage: Stage, my?: MyEventView, order: string[] = []): SnowcrossView {
  return snowcrossView({ stage, stageEndsAt: 0, seed: 1, order, looks: [], length: 900, race: { asOf: 0, r: order.map(() => ({ s: 0, x: 0, th: 0, v: 0, steer: 0 })), events: [], n: 0 }, pops: [], event: ev, ...(my ? { my } : {}) });
}
/** Three pairs and a fastest-loser place: a plan no field is given, kept so the words are shown to follow the plan. */
const PAIRS: BracketPlan = { races: 6, rounds: [{ name: 'round1', heats: [2, 2, 2], through: 1, fastestLosers: 1 }, { name: 'semi', heats: [2, 2], through: 1, fastestLosers: 0 }, { name: 'final', heats: [2], through: 1, fastestLosers: 0 }] };
const pairs = (heats: Record<string, Partial<EventHeatView>> = {}, more: Partial<SnowcrossEventView> = {}) => event(6, heats, more, PAIRS);
const line = (id: string, place: number, ms?: number, m = 900, dns = false): HeatLine => ({ id, place, m, ...(ms != null ? { ms } : {}), ...(dns ? { dns: true as const } : {}) });

describe('the small words', () => {
  it('counts, places and lists', () => {
    expect(count(1, 'race')).toBe('1 race');
    expect(count(3, 'race')).toBe('3 races');
    expect(count(1, 'heat', 'heats', true)).toBe('one heat');
    expect(count(2, 'heat', 'heats', true)).toBe('two heats');
    expect([1, 2, 3, 4, 11, 12, 13, 21].map(ordinal)).toEqual(['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st']);
    expect(listOf(['Ali'])).toBe('Ali');
    expect(listOf(['Ali', 'Bo'])).toBe('Ali and Bo');
    expect(listOf(['Ali', 'Bo', 'Cy'], 'or')).toBe('Ali, Bo or Cy');
  });
  it('heats are named as the room names them, and the race number counts across rounds', () => {
    const ev = pairs();
    expect(heatName(ev, 0, 1)).toBe('Round one, heat 2');
    expect(heatName(ev, 1, 0)).toBe('Semi-final 1');
    expect(heatName(ev, 2, 0)).toBe('The final');
    expect(raceNo({ ...ev, at: { round: 1, heat: 1 } })).toBe('Race 5 of 6');
    expect(raceNo({ ...ev, at: null })).toBe('');
    expect(heatHeading({ ...ev, roundName: 'round1', heatNo: 2, heatsInRound: 3 })).toContain('Heat 2 of 3');
    expect(teamName(ev, 'B', name)).toBe('Team Dee');
  });
  it('out in each round', () => {
    expect(outLine('round1')).toBe('Out in round one');
    expect(outLine('semi')).toBe('Out in the semi-final');
    expect(outLine('final')).toBe('Out in the final');
  });
});

describe('what a ride is for', () => {
  it('where the top two of a heat go on (six, seven and eight riders)', () => {
    for (const n of [6, 7, 8]) {
      const ev = event(n);
      expect(ev.plan.rounds.map((r) => r.name)).toEqual(['round1', 'semi', 'final']);
      expect(stakeLine(ev, 0), String(n)).toBe('Finish in the top two to reach the semi-finals.');
      expect(stakeLine(ev, 1)).toBe('Win and you ride the final for gold.');
      expect(stakeLine(ev, 2)).toBe('The final: win it and your team takes the duel.');
    }
  });
  it('with semi-finals and a fastest-loser place (nine to twelve riders)', () => {
    for (const n of [9, 12]) expect(stakeLine(event(n), 0), String(n)).toBe('Win your heat to reach the semi-finals. The fastest loser goes through too.');
    expect(stakeLine(pairs(), 0)).toBe('Win your heat to reach the semi-finals. The fastest loser goes through too.');
  });
  it('with semi-finals and no fastest losers (thirteen to sixteen riders)', () => {
    expect(stakeLine(event(16), 0)).toBe('Win your heat to reach the semi-finals.');
  });
  it('with no semi-finals (four riders), with two fastest-loser places, and a final only', () => {
    expect(stakeLine(event(4), 0)).toBe('Win your heat to reach the final.');
    const two: BracketPlan = { ...PAIRS, races: 5, rounds: [{ name: 'round1', heats: [3, 3], through: 1, fastestLosers: 2 }, ...PAIRS.rounds.slice(1)] };
    expect(stakeLine(event(6, {}, {}, two), 0)).toBe('Win your heat to reach the semi-finals. The two fastest losers go through too.');
    // the top two straight into a final: a plan decides, not the size of the field
    const short: BracketPlan = { races: 3, rounds: [{ name: 'round1', heats: [3, 3], through: 2, fastestLosers: 0 }, { name: 'final', heats: [4], through: 1, fastestLosers: 0 }] };
    expect(stakeLine(event(6, {}, {}, short), 0)).toBe('Finish in the top two to reach the final.');
    expect(stakeLine(event(3), 0)).toBe('The final: win it and your team takes the duel.');
  });
});

describe('the card for each status', () => {
  const ev = pairs({ '0.0': { riders: ['a1', 'b3'], state: 'on_deck' }, '0.1': { riders: ['a2', 'b2'] }, '0.2': { riders: ['a3', 'b1'] } }, { next: ['a2', 'b2'] });
  const cases: [string, SnowcrossView, string, CardKind][] = [
    ['riding', view(ev, 'racing', { status: 'riding', team: 'A' }, ['a1', 'b3']), 'a1', 'ride'],
    ['on deck', view(ev, 'board', { status: 'on_deck', team: 'A', heat: { round: 0, heat: 0 }, racesAway: 0 }, ['a1', 'b3']), 'a1', 'on_deck'],
    ['next', view(ev, 'board', { status: 'next', team: 'A', heat: { round: 0, heat: 1 }, racesAway: 1 }, ['a1', 'b3']), 'a2', 'next'],
    ['waiting', view(ev, 'board', { status: 'waiting', team: 'A', heat: { round: 0, heat: 2 }, racesAway: 2 }, ['a1', 'b3']), 'a3', 'waiting'],
    ['not an entrant', view(ev, 'board', undefined, ['a1', 'b3']), 'zz', 'watch'],
    ['over', view(ev, 'done', { status: 'through', team: 'A' }), 'a1', 'done'],
  ];
  for (const [what, v, me, card] of cases) it(what, () => { expect(cardOf(v, me)).toBe(card); said(phoneWords(v, me, name)); });

  it('a rider whose heat is on the hill without them missed the gate', () => {
    const on = pairs({ '0.0': { riders: ['a1', 'b3'], state: 'riding', dns: ['b3'] } });
    const v = view(on, 'racing', { status: 'waiting', team: 'B', heat: { round: 0, heat: 0 }, racesAway: 0 }, ['a1']);
    expect(cardOf(v, 'b3')).toBe('missed');
    expect(said(phoneWords(v, 'b3', name)).head).toBe('You missed the gate');
  });
  it('a loser holding a fastest-loser place, and how many heats are left', () => {
    const held = pairs({ '0.0': { riders: ['a1', 'b3'], state: 'done', lines: [line('a1', 1, 40000), line('b3', 2, 41500)] }, '0.1': { riders: ['a2', 'b2'], state: 'on_deck' }, '0.2': { riders: ['a3', 'b1'] } },
      { at: { round: 0, heat: 1 }, heatNo: 2, bestOfRest: ['b3'], through: ['a1'] });
    const v = view(held, 'board', { status: 'waiting', team: 'B', last: { round: 'round1', place: 2, ms: 41500 } }, ['a2', 'b2']);
    expect(cardOf(v, 'b3')).toBe('holding');
    const w = said(phoneWords(v, 'b3', name));
    expect(w.head).toBe('Fastest loser, as it stands');
    expect(w.sub).toBe('2nd in your heat in 41.5 s.');
    expect(w.next).toBe('Two heats to go in round one: a faster loser could still knock you out.');
    const one = { ...held, rounds: held.rounds.map((r, i) => (i ? r : { ...r, heats: r.heats.map((h, k) => (k === 1 ? { ...h, state: 'done' as const, lines: [line('a2', 1, 39000), line('b2', 2, 45000)] } : h)) })) };
    expect(heatsLeft(one, 0)).toBe(1);
    expect(said(phoneWords(view(one, 'board', v.my, ['a3', 'b1']), 'b3', name)).next).toBe('One heat to go in round one: a faster loser could still knock you out.');
  });
});

describe('every line of every card', () => {
  const r1 = { '0.0': { riders: ['a1', 'b3'], state: 'done' as const, lines: [line('a1', 1, 40000), line('b3', 2, undefined, 612)] }, '0.1': { riders: ['a2', 'b2'], state: 'done' as const, lines: [line('a2', 1, 39000), line('b2', 2, 41000)] }, '0.2': { riders: ['a3', 'b1'], state: 'done' as const, lines: [line('b1', 1, 38000), line('a3', 2, 40500)] } };
  // round one is in: a1, a2, b1 won, b2 is the fastest loser; the semis are drawn
  const drawn = pairs({ ...r1, '1.0': { riders: ['b1', 'b2'] }, '1.1': { riders: ['a2', 'a1'] } },
    { at: { round: 0, heat: 2 }, heatNo: 3, through: ['a1', 'a2', 'b1', 'b2'], lucky: ['b2'], out: ['b3', 'a3'], outIn: { b3: 'round1', a3: 'round1' }, next: ['b1', 'b2'] });

  it('on deck: the call, the heat, the rivals, what it is for', () => {
    const ev = pairs({ '0.0': { riders: ['a1', 'b3'], state: 'on_deck' } });
    const w = said(phoneWords(view(ev, 'board', { status: 'on_deck', team: 'A', heat: { round: 0, heat: 0 }, racesAway: 0 }, ['a1', 'b3']), 'a1', name));
    expect(w).toMatchObject({ card: 'on_deck', head: 'You ride next', sub: 'Round one, heat 1. Against Fox.' });
    expect(w.stake).toContain('fastest loser');
  });
  it('the heat after: who against, and eyes on the race now', () => {
    const ev = pairs({ '0.0': { riders: ['a1', 'b3'], state: 'riding' }, '0.1': { riders: ['a2', 'b2'] } }, { next: ['a2', 'b2'] });
    const w = said(phoneWords(view(ev, 'racing', { status: 'next', team: 'A', heat: { round: 0, heat: 1 }, racesAway: 1 }, ['a1', 'b3']), 'a2', name));
    expect(w).toMatchObject({ head: 'You ride after this race', sub: 'Round one, heat 2. Against Eve.' });
    expect(w.next).toBe('Round one, heat 1 is on the hill: watch the shared screen.');
    expect(said(phoneWords(view(ev, 'result', { status: 'next', team: 'A', heat: { round: 0, heat: 1 }, racesAway: 1 }), 'a2', name)).head).toBe('You ride next');
  });
  it('waiting: races away (never "1 races"), or a heat not drawn yet', () => {
    const ev = pairs({ '0.2': { riders: ['a3', 'b1'] } });
    const w = said(phoneWords(view(ev, 'board', { status: 'waiting', team: 'A', heat: { round: 0, heat: 2 }, racesAway: 2 }), 'a3', name));
    expect(w.head).toBe('2 races away');
    expect(w.sub).toBe('Your heat: Round one, heat 3, against Dee.');
    expect(w.next).toBe('Round one, heat 1 is being called: watch it on the shared screen.');
    const nd = said(phoneWords(view(ev, 'board', { status: 'waiting', team: 'A' }), 'a3', name));
    expect(nd.head).toBe('Your heat is not drawn yet');
    expect(nd.sub).toBe('It is drawn once round one is in.');
    expect(seen.some((s) => /\b1 races\b|\b1 heats\b/.test(s))).toBe(false);
  });
  it('through: how they won and what is next', () => {
    const w = said(phoneWords(view(drawn, 'result', { status: 'through', team: 'A', heat: { round: 1, heat: 1 }, racesAway: 2, last: { round: 'round1', place: 1, ms: 40000 } }), 'a1', name));
    expect(w).toMatchObject({ card: 'through', head: 'Through to the semi-finals!', sub: 'You won your heat in 40.0 s.', next: 'Your next ride: Semi-final 2, 2 races from now.' });
    expect(w.stake).toBe('Win and you ride the final for gold.');
    // a heat winner before the round is in: the next round is not drawn yet
    const early = pairs({ '0.0': r1['0.0'], '0.1': { riders: ['a2', 'b2'], state: 'on_deck' } }, { at: { round: 0, heat: 1 }, through: ['a1'], bestOfRest: ['b3'] });
    expect(said(phoneWords(view(early, 'board', { status: 'through', team: 'A', last: { round: 'round1', place: 1, ms: 40000 } }), 'a1', name)).next).toBe('The semi-finals are drawn once round one is in.');
    // no semi-finals: through to the final
    const four = event(4, { '0.0': { riders: ['a1', 'b2'], state: 'done', lines: [line('a1', 1, 40000), line('b2', 2, 42000)] } }, { at: { round: 0, heat: 1 }, through: ['a1'] });
    const f = said(phoneWords(view(four, 'board', { status: 'through', team: 'A', last: { round: 'round1', place: 1, ms: 40000 } }), 'a1', name));
    expect(f.head).toBe('Through to the final!');
    expect(f.next).toBe('The final is drawn once round one is in.');
  });
  it('through as a fastest loser, and a walkover', () => {
    const w = said(phoneWords(view(drawn, 'result', { status: 'lucky', team: 'B', heat: { round: 1, heat: 0 }, racesAway: 3, last: { round: 'round1', place: 2, ms: 41000 } }), 'b2', name));
    expect(w).toMatchObject({ card: 'lucky', head: 'Through as a fastest loser!', sub: '2nd in your heat in 41.0 s. Fast enough.' });
    const wo = event(4, { '0.0': { riders: ['a1', 'b2'], state: 'done', walkover: true, lines: [line('a1', 1, undefined, 0), line('b2', 2, undefined, 0, true)] } });
    expect(rideLine(wo, 'a1')).toBe('You went through on a walkover.');
    expect(rideLine(wo, 'b2')).toBe('You did not start: your phone was not here at the call.');
  });
  it('out: the round, the ride, who of the team is still in, and bronze where it is still open', () => {
    const w = said(phoneWords(view(drawn, 'board', { status: 'out', team: 'B', outIn: 'round1', last: { round: 'round1', place: 2 } }), 'b3', name));
    expect(w).toMatchObject({ card: 'out', head: 'Out in round one', sub: '2nd in your heat, 612 m down when time was called.' });
    expect(w.next).toBe('Your team still wins if Dee or Eve takes the final. Shout for them!');
    expect(w.stake).toBe('');
    const semis = pairs({ ...r1, '1.0': { riders: ['b1', 'b2'], state: 'done', lines: [line('b1', 1, 37000), line('b2', 2, 38000)] } }, { out: ['b3', 'a3', 'b2'] });
    expect(teamLine(semis, 'b2', name)).toBe('Your team still wins if Dee takes the final. Shout for them!');
    const w2 = said(phoneWords(view(semis, 'board', { status: 'out', team: 'B', outIn: 'semi', last: { round: 'semi', place: 2, ms: 38000 } }), 'b2', name));
    expect(w2.head).toBe('Out in the semi-final');
    expect(w2.sub).toBe('2nd in your semi-final in 38.0 s.');
    expect(w2.stake).toBe('The faster of the two beaten semi-finalists takes bronze.');
    expect(teamLine({ ...semis, out: ['b1', 'b2', 'b3'] }, 'b2', name)).toBe('Nobody from your team is left in.');
    expect(bronzeLine(event(4), 'round1')).toBe('The fastest loser of round one takes bronze.');
    expect(bronzeLine(pairs(), 'round1')).toBe('');
  });
  it('the result just after their heat: place, time or metres, and only what the view says about through or out', () => {
    const at = { at: { round: 0, heat: 0 }, heatNo: 1 };
    const one = pairs({ '0.0': r1['0.0'], '0.1': { riders: ['a2', 'b2'] }, '0.2': { riders: ['a3', 'b1'] } }, { ...at, through: ['a1'], bestOfRest: ['b3'] });
    const won = view(one, 'result', { status: 'through', team: 'A', last: { round: 'round1', place: 1, ms: 40000 } });
    expect(cardOf(won, 'a1')).toBe('result');
    expect(said(phoneWords(won, 'a1', name))).toMatchObject({ head: 'You won your heat!', sub: 'Over the line in 40.0 s.', next: 'Through to the semi-finals.' });
    const lost = view(one, 'result', { status: 'waiting', team: 'B', last: { round: 'round1', place: 2 } });
    expect(cardOf(lost, 'b3')).toBe('result');
    const l = said(phoneWords(lost, 'b3', name));
    expect(l.head).toBe('2nd in your heat');
    expect(l.sub).toBe('612 m down the hill when time was called.');
    expect(l.next).toBe('Fastest loser as it stands. Two heats to go in round one: a faster loser could still knock you out.');
    expect(l.next).not.toMatch(/That is you out/);
    // not holding a place and not out yet: waiting on the rest
    const unsure = view({ ...one, bestOfRest: [] }, 'result', { status: 'waiting', team: 'B', last: { round: 'round1', place: 2 } });
    expect(said(phoneWords(unsure, 'b3', name)).next).toBe('Waiting on the rest of the round.');
    // out as the view says so
    const gone = view({ ...one, bestOfRest: [], out: ['b3'], outIn: { b3: 'round1' } }, 'result', { status: 'out', team: 'B', outIn: 'round1', last: { round: 'round1', place: 2 } });
    expect(said(phoneWords(gone, 'b3', name)).next).toMatch(/^That is you out\. Your team still wins if Dee or Eve takes the final/);
    // the last heat of round one, a winner who rides the first semi straight after
    const last = view({ ...drawn }, 'result', { status: 'next', team: 'B', heat: { round: 1, heat: 0 }, racesAway: 1, last: { round: 'round1', place: 1, ms: 38000 } });
    expect(cardOf(last, 'b1')).toBe('result');
    expect(said(phoneWords(last, 'b1', name)).next).toBe('Through to the semi-finals. You ride again next race.');
    const lucky = view({ ...drawn }, 'result', { status: 'lucky', team: 'B', heat: { round: 1, heat: 0 }, racesAway: 1, last: { round: 'round1', place: 2, ms: 41000 } });
    expect(said(phoneWords({ ...lucky, event: { ...drawn, at: { round: 0, heat: 1 } } }, 'b2', name)).next).toBe('Through to the semi-finals as a fastest loser.');
  });
  describe('where the top two of a heat go on (six riders: two heats of three)', () => {
    const heat1 = { riders: ['a1', 'b3', 'a2'], state: 'done' as const, lines: [line('a1', 1, 40000), line('b3', 2, 41500), line('a2', 3, undefined, 612)] };
    const one = event(6, { '0.0': heat1, '0.1': { riders: ['a3', 'b1', 'b2'] } }, { at: { round: 0, heat: 0 }, heatNo: 1, through: ['a1', 'b3'], out: ['a2'], outIn: { a2: 'round1' }, next: ['a3', 'b1', 'b2'] });
    it('the result: second is through and is told so at once; third is out', () => {
      const second = view(one, 'result', { status: 'through', team: 'B', last: { round: 'round1', place: 2, ms: 41500 } });
      expect(cardOf(second, 'b3')).toBe('result');
      expect(said(phoneWords(second, 'b3', name))).toMatchObject({ head: '2nd in your heat: through!', sub: 'Over the line in 41.5 s.', next: 'Through to the semi-finals.' });
      const first = view(one, 'result', { status: 'through', team: 'A', last: { round: 'round1', place: 1, ms: 40000 } });
      expect(said(phoneWords(first, 'a1', name))).toMatchObject({ head: 'You won your heat!', next: 'Through to the semi-finals.' });
      const third = said(phoneWords(view(one, 'result', { status: 'out', team: 'A', outIn: 'round1', last: { round: 'round1', place: 3 } }), 'a2', name));
      expect(third.head).toBe('3rd in your heat');
      expect(third.sub).toBe('612 m down the hill when time was called.');
      expect(third.next).toMatch(/^That is you out\. Your team still wins if Ali or Cy takes the final/);
    });
    it('the same second place is not through where the plan sends only the winner on', () => {
      const lone = { ...one, plan: PAIRS, through: ['a1'], bestOfRest: ['b3'] };
      const w = said(phoneWords(view(lone, 'result', { status: 'waiting', team: 'B', last: { round: 'round1', place: 2, ms: 41500 } }), 'b3', name));
      expect(w.head).toBe('2nd in your heat');
      expect(w.next).toMatch(/^Fastest loser as it stands\./);
    });
    it('while the other heat is ridden: through, with the place and what comes next', () => {
      const later = { ...one, at: { round: 0, heat: 1 }, heatNo: 2, next: [] };
      const v = view(later, 'racing', { status: 'through', team: 'B', last: { round: 'round1', place: 2, ms: 41500 } }, ['a3', 'b1', 'b2']);
      expect(cardOf(v, 'b3')).toBe('through');
      expect(said(phoneWords(v, 'b3', name))).toMatchObject({ head: 'Through to the semi-finals!', sub: '2nd in your heat in 41.5 s.', next: 'The semi-finals are drawn once round one is in.' });
      const out = said(phoneWords(view(later, 'racing', { status: 'out', team: 'A', outIn: 'round1', last: { round: 'round1', place: 3 } }, ['a3', 'b1', 'b2']), 'a2', name));
      expect(out).toMatchObject({ card: 'out', head: 'Out in round one', sub: '3rd in your heat, 612 m down when time was called.', stake: '' });
    });
    it('on deck and on the hill: what the heat is for', () => {
      const ev = event(6, { '0.0': { riders: ['a1', 'b3', 'a2'], state: 'on_deck' } });
      const w = said(phoneWords(view(ev, 'board', { status: 'on_deck', team: 'A', heat: { round: 0, heat: 0 }, racesAway: 0 }, ['a1', 'b3', 'a2']), 'a1', name));
      expect(w).toMatchObject({ head: 'You ride next', sub: 'Round one, heat 1. Against Fox and Bo.', stake: 'Finish in the top two to reach the semi-finals.' });
      const riding = said(phoneWords(view({ ...ev, rounds: ev.rounds }, 'racing', { status: 'riding', team: 'A' }, ['a1', 'b3', 'a2']), 'a1', name));
      expect(riding).toMatchObject({ head: 'Round one, heat 1', stake: 'Finish in the top two to reach the semi-finals.' });
      expect(raceNo({ ...ev, at: { round: 1, heat: 1 } })).toBe('Race 4 of 5');
    });
    it('a place a heat left over: third goes through as a fastest loser, and is not told "through" by place', () => {
      const walk = { riders: ['a1', 'b3', 'a2'], state: 'done' as const, walkover: true, lines: [line('a1', 1, undefined, 0), line('b3', 2, undefined, 0, true), line('a2', 3, undefined, 0, true)] };
      const heat2 = { riders: ['a3', 'b1', 'b2'], state: 'done' as const, lines: [line('b1', 1, 38000), line('a3', 2, 39000), line('b2', 3, 39500)] };
      const ev = event(6, { '0.0': walk, '0.1': heat2, '1.0': { riders: ['b1', 'b2'] }, '1.1': { riders: ['a3', 'a1'] } },
        { at: { round: 0, heat: 1 }, heatNo: 2, through: ['a1', 'b1', 'a3', 'b2'], lucky: ['b2'], out: ['b3', 'a2'], outIn: { b3: 'round1', a2: 'round1' }, next: ['b1', 'b2'] });
      const w = said(phoneWords(view(ev, 'result', { status: 'next', team: 'B', heat: { round: 1, heat: 0 }, racesAway: 1, last: { round: 'round1', place: 3, ms: 39500 } }), 'b2', name));
      expect(w).toMatchObject({ card: 'result', head: '3rd in your heat', next: 'Through to the semi-finals as a fastest loser. You ride again next race.' });
      // second on the sheet without starting: out, and never "through"
      const gone = said(phoneWords(view(ev, 'result', { status: 'out', team: 'B', outIn: 'round1', last: { round: 'round1', place: 2, dns: true } }), 'b3', name));
      expect(gone.head).toBe('Out in round one');
      expect(gone.sub).toBe('You did not start: your phone was not here at the call.');
    });
  });
  it('riding: one rival by name, a bigger heat by its name, and the stake', () => {
    const two = pairs({ '0.0': { riders: ['a1', 'b3'], state: 'riding' } });
    expect(said(phoneWords(view(two, 'racing', { status: 'riding', team: 'A' }, ['a1', 'b3']), 'a1', name))).toMatchObject({ head: 'You vs Fox' });
    const four = event(12, { '0.1': { riders: ['a1', 'b1', 'a2', 'b2'], state: 'riding' } }, { at: { round: 0, heat: 1 }, heatNo: 2 });
    const w = said(phoneWords(view(four, 'gate', { status: 'riding', team: 'A' }, ['a1', 'b1', 'a2', 'b2']), 'a2', name));
    expect(w.head).toBe('Round one, heat 2');
    expect(w.stake).toBe('Win your heat to reach the semi-finals. The fastest loser goes through too.');
    const fin = pairs({}, { at: { round: 2, heat: 0 }, roundName: 'final' });
    expect(said(phoneWords(view(fin, 'racing', { status: 'riding', team: 'A' }, ['a1', 'b1']), 'a1', name)).stake).toBe('The final: win it and your team takes the duel.');
  });
  it('done and watching', () => {
    expect(said(phoneWords(view(drawn, 'done', { status: 'out', team: 'B' }), 'b3', name))).toMatchObject({ card: 'done', head: 'The knockout is over', sub: 'The podium is on the shared screen.' });
    expect(said(phoneWords(view(drawn, 'racing', undefined, ['a3', 'b1']), 'late', name))).toMatchObject({ card: 'watch', sub: 'On the hill: Round one, heat 3.', next: 'Watch it on the shared screen.' });
  });
  it('nothing a phone says has an em dash or calls the shared screen "TV"', () => {
    expect(seen.length).toBeGreaterThan(40);
    for (const s of seen) {
      expect(s, s).not.toMatch(/—|\s–\s/);
      expect(s, s).not.toMatch(/\bTV\b/);
    }
  });
});

describe('the briefing for the knockout', () => {
  const plans = Array.from({ length: 15 }, (_, i) => i + 2).map((n) => [n, planFor(n)] as const);
  it('four short lines (two rows each on the shared screen, so the card fits the picture): the event, how a heat is won, the final, how to ride', () => {
    for (const [n, plan] of plans) {
      const lines = knockoutHowTo(plan);
      expect(lines, String(n)).toHaveLength(4);
      for (const l of lines) {
        expect(l.length, l).toBeLessThanOrEqual(82);
        expect(l, l).not.toMatch(/—|\s–\s|\bTV\b/);
      }
      expect(lines.join(' ')).toContain('shared screen');
      expect(lines.join(' ')).toMatch(/Tilt your phone to steer, or slide your thumb/);
      expect(lines.join(' ')).toContain('Jump');
      expect(lines.join(' ')).toContain('takes the duel for their team');
      expect(lines.join(' ')).toContain('Party points');
    }
  });
  it('who goes through from a heat is read from the plan: its winner or its top two, and fastest losers only where there are places for them', () => {
    for (const n of [6, 7, 8]) expect(knockoutHowTo(planFor(n))[1], String(n)).toBe('Top two of each heat reach the semi-finals. The rest are out.');
    for (const n of [9, 10, 12]) expect(knockoutHowTo(planFor(n))[1], String(n)).toBe('Win your heat to go through. The fastest loser goes through too.');
    expect(knockoutHowTo(PAIRS)[1]).toBe('Win your heat to go through. The fastest loser goes through too.');
    expect(knockoutHowTo(planFor(16))[1]).toBe('Win your heat to go through. Lose it and you are out.');
    expect(knockoutHowTo(planFor(4))[1]).toBe('Win your heat to go through. Lose it and you are out.');
    // the longest it can be, with places for two fastest losers as well: still inside the card's two rows
    const long = knockoutHowTo({ races: 5, rounds: [{ name: 'round1', heats: [4, 4, 4], through: 2, fastestLosers: 2 }, { name: 'semi', heats: [4, 4], through: 1, fastestLosers: 0 }, PAIRS.rounds[2]] })[1];
    expect(long).toBe('Top two of each heat reach the semi-finals. The two fastest losers go through too.');
    expect(long.length).toBeLessThanOrEqual(82);
    expect(knockoutHowTo({ races: 3, rounds: [{ name: 'round1', heats: [3, 3], through: 2, fastestLosers: 0 }, { ...PAIRS.rounds[2], heats: [4] }] })[1]).toBe('Top two of each heat reach the final. The rest are out.');
    expect(knockoutHowTo(planFor(3))[1]).toBe('One race with everyone in it: the first over the line wins it.');
    expect(knockoutHowTo(planFor(3))[0]).toBe('Two teams, one hill. Everyone rides one race, on the shared screen.');
    expect(knockoutHowTo(planFor(4))[0]).toBe('Two teams, one hill. Heats of two, called on the shared screen.');
    expect(knockoutHowTo(planFor(8))[0]).toBe('Two teams, one hill. Heats of two to four, called on the shared screen.');
    expect(knockoutHowTo(planFor(12))[0]).toContain('Heats of two to four,');
  });
});

describe('telling the room the look', () => {
  const base = { card: 'waiting' as CardKind, picked: true, mine: 'x|penguin', room: 'x|elf', sent: '' };
  it('a look chosen here that the room does not have, once', () => {
    expect(lookToSend(base)).toBe(true);
    expect(lookToSend({ ...base, sent: 'x|penguin' })).toBe(false);
    expect(lookToSend({ ...base, room: 'x|penguin' })).toBe(false);
  });
  it('never one not chosen on this page, never on a ride, once it is over, or from a phone not in it', () => {
    expect(lookToSend({ ...base, picked: false })).toBe(false);
    for (const card of ['ride', 'done', 'watch'] as CardKind[]) expect(lookToSend({ ...base, card }), card).toBe(false);
    for (const card of ['on_deck', 'next', 'through', 'lucky', 'out', 'result', 'holding', 'missed'] as CardKind[]) expect(lookToSend({ ...base, card }), card).toBe(true);
  });
});
