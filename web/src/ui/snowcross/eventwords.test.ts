// The knockout in words, for every field from 2 to 16 riders: the heading of each heat, what is at stake in it
// (from the plan, never from a rule written down twice), what a row of the bracket says, and the lines under a
// result. Nothing a player reads has an em dash in it.
import { describe, expect, it } from 'vitest';
import { planFor } from '../../core/minigames/snowcross/bracket';
import type { BracketPlan, HeatLine } from '../../core/minigames/snowcross/bracket';
import type { EventHeatView, SnowcrossEventView } from '../../core/minigames/snowcross/view';
import { bestOfRestTitle, fastestLoserPlaces, heatName, heatTitle, OUTCOME_WORDS, placeWord, resultNotes, roundTitle, rowOutcome, stakeLine, teamTitle, thenLine, timeText } from './eventwords';

const DASH = /[—–]/;
const plans: [string, BracketPlan][] = [];
for (let n = 2; n <= 16; n++) plans.push([`${n} riders`, planFor(n)]);
const SEMI = { name: 'semi' as const, heats: [2, 2], through: 1, fastestLosers: 0 }, FINAL = { name: 'final' as const, heats: [2], through: 1, fastestLosers: 0 };
/** Plans no field is given, to show that the words follow the plan: three pairs with a fastest-loser place, the
 *  top two with one, and the top two of two heats straight into a final of four. */
const PAIRS: BracketPlan = { races: 6, rounds: [{ name: 'round1', heats: [2, 2, 2], through: 1, fastestLosers: 1 }, SEMI, FINAL] };
const TWO_AND_ONE: BracketPlan = { races: 4, rounds: [{ name: 'round1', heats: [4, 4, 4], through: 2, fastestLosers: 2 }, { ...SEMI, heats: [4, 4], through: 1 }, FINAL] };
const TWO_TO_FINAL: BracketPlan = { races: 3, rounds: [{ name: 'round1', heats: [3, 3], through: 2, fastestLosers: 0 }, { ...FINAL, heats: [4] }] };
plans.push(['three pairs and a fastest loser', PAIRS], ['the top two and two fastest losers', TWO_AND_ONE], ['the top two into a final of four', TWO_TO_FINAL]);

/** A knockout view of `n` riders (r1..rn; odd ones team A) with these heats, by "round.heat". */
function knockout(n: number, heats: Record<string, Partial<EventHeatView>> = {}, more: Partial<SnowcrossEventView> = {}, plan: BracketPlan = planFor(n)): SnowcrossEventView {
  const ids = Array.from({ length: n }, (_, i) => `r${i + 1}`);
  return {
    teams: [{ teamId: 'A', captainId: 'r1', memberIds: ids.filter((_, i) => i % 2 === 0) }, { teamId: 'B', captainId: 'r2', memberIds: ids.filter((_, i) => i % 2 === 1) }],
    teamOf: Object.fromEntries(ids.map((id, i) => [id, i % 2 === 0 ? 'A' : 'B'])),
    plan, rounds: plan.rounds.map((r, i) => ({ name: r.name, heats: r.heats.map((_, k): EventHeatView => ({ riders: [], state: 'waiting', ...heats[`${i}.${k}`] })) })),
    at: { round: 0, heat: 0 }, roundName: plan.rounds[0].name, heatNo: 1, heatsInRound: plan.rounds[0].heats.length,
    next: [], lucky: [], bestOfRest: [], through: [], out: [], outIn: {}, allLooks: {}, ...more,
  };
}
const line = (id: string, place: number, ms?: number, m = 900): HeatLine => ({ id, place, m, ...(ms != null ? { ms } : {}) });
const NAME = (id: string) => id.toUpperCase();

describe('the heading of a heat', () => {
  it('says the round, the heat and how many the round has', () => {
    expect(heatTitle('round1', 2, 3)).toBe('Round one · Heat 2 of 3');
    expect(heatTitle('semi', 1, 2)).toBe('Semi-final 1 of 2');
    expect(heatTitle('final', 1, 1)).toBe('The final');
    expect(heatTitle(null, 0, 0)).toBe('');
  });
  it('a box of the bracket has the short name', () => {
    expect(heatName('round1', 3, 4)).toBe('Heat 3');
    expect(heatName('semi', 2, 2)).toBe('Semi-final 2');
    expect(heatName('final', 1, 1)).toBe('The final');
    expect([roundTitle('round1', 4), roundTitle('semi', 2), roundTitle('final')]).toEqual(['Round one', 'Semi-finals', 'The final']);
  });
  it.each(plans)('%s: every heat of every round has a heading, with no dash', (_label, plan) => {
    plan.rounds.forEach((r) => r.heats.forEach((_, k) => {
      const t = heatTitle(r.name, k + 1, r.heats.length);
      expect(t.length).toBeGreaterThan(5);
      expect(t).not.toMatch(DASH);
      if (r.heats.length > 1) expect(t).toContain(`${k + 1} of ${r.heats.length}`);
    }));
  });
});

describe('what is at stake, from the plan', () => {
  it('the lines the owner asked for', () => {
    for (const n of [6, 7, 8]) expect(stakeLine(planFor(n), 0), String(n)).toBe('Top two go through');
    for (const n of [9, 10, 11, 12]) expect(stakeLine(planFor(n), 0), String(n)).toBe('Winner goes through. Fastest loser too.');
    for (const n of [13, 16]) expect(stakeLine(planFor(n), 0), String(n)).toBe('Winner goes through');
    for (const n of [4, 5]) expect(stakeLine(planFor(n), 0), String(n)).toBe('Winner rides for gold');
    expect(stakeLine(planFor(6), 1)).toBe('Winner rides for gold');
    expect(stakeLine(planFor(6), 2)).toBe('For gold, and the duel');
  });
  it('how many go through is read from the plan, not from the size of the field', () => {
    expect(stakeLine(PAIRS, 0)).toBe('Winner goes through. Fastest loser too.');
    expect(stakeLine(TWO_AND_ONE, 0)).toBe('Top two go through. The two fastest losers too.');
    expect(stakeLine(TWO_TO_FINAL, 0)).toBe('Top two ride for gold');
  });
  it.each(plans)('%s: every round says only what its plan does', (_label, plan) => {
    plan.rounds.forEach((r, i) => {
      const said = stakeLine(plan, i), next = plan.rounds[i + 1];
      expect(said).not.toMatch(DASH);
      // the last round is for gold; a round into the final sends its winner to ride for it; any other sends them through
      if (!next) expect(said).toBe('For gold, and the duel');
      else expect(said.startsWith(`${r.through > 1 ? 'Top two' : 'Winner'} ${next.name === 'final' ? (r.through > 1 ? 'ride for gold' : 'rides for gold') : r.through > 1 ? 'go through' : 'goes through'}`)).toBe(true);
      // fastest losers are promised exactly when the plan has places for them
      expect(/fastest loser/i.test(said)).toBe(r.fastestLosers > 0);
      // and the places add up: each heat's places to go through, plus fastest losers, fill the next round
      if (next) expect(r.heats.length * r.through + r.fastestLosers).toBe(next.heats.reduce((s, x) => s + x, 0));
      expect(fastestLoserPlaces(plan, i)).toBe(r.fastestLosers);
    });
  });
  it('a plan with more than one fastest-loser place says how many (a plan, not a rule, decides)', () => {
    const plan: BracketPlan = { races: 5, rounds: [{ name: 'round1', heats: [4, 4], through: 1, fastestLosers: 2 }, SEMI, FINAL] };
    expect(stakeLine(plan, 0)).toBe('Winner goes through. The two fastest losers too.');
    expect(bestOfRestTitle(2)).toBe('Best of the rest: two more go through');
    expect(bestOfRestTitle(1)).toBe('Best of the rest: one more goes through');
  });
  it('a round past the plan says nothing', () => {
    expect(stakeLine(planFor(4), 7)).toBe('');
  });
});

describe('small words', () => {
  it('places, times and teams', () => {
    expect([1, 2, 3, 4].map(placeWord)).toEqual(['1st', '2nd', '3rd', '4th']);
    expect(timeText(58234)).toBe('58.2 s');
    expect(timeText(60000)).toBe('60.0 s');
    expect(teamTitle('Bot Sprinkle')).toBe('Team Bot Sprinkle');
  });
  it('no outcome word has a dash', () => {
    for (const w of Object.values(OUTCOME_WORDS)) expect(w).not.toMatch(DASH);
  });
});

describe('a row of the bracket', () => {
  it('a heat not ridden says nothing yet; a rider who was not at the gate did not start', () => {
    const e = knockout(9, { '0.0': { riders: ['r1', 'r2', 'r3'], state: 'on_deck' }, '0.1': { riders: ['r4', 'r5', 'r6'], state: 'riding', dns: ['r6'] } });
    expect(rowOutcome(e, 0, 0, 'r1')).toEqual({ state: 'on_deck', time: '', tag: '' });
    expect(rowOutcome(e, 0, 1, 'r4')).toEqual({ state: 'riding', time: '', tag: '' });
    expect(rowOutcome(e, 0, 1, 'r6')).toEqual({ state: 'dns', time: '', tag: 'did not start' });
    expect(rowOutcome(e, 0, 2, 'r7')).toEqual({ state: 'waiting', time: '', tag: '' });
  });
  it('while the round is being ridden: the winner is through, the fastest loser holds on, the rest are out', () => {
    const e = knockout(9, {
      '0.0': { riders: ['r1', 'r2', 'r3'], state: 'done', lines: [line('r2', 1, 58200), line('r1', 2, 59900), line('r3', 3, undefined, 412.4)] },
      '0.1': { riders: ['r4', 'r5', 'r6'], state: 'on_deck' },
    }, { at: { round: 0, heat: 1 }, bestOfRest: ['r1'], through: ['r2'], out: ['r3'], outIn: { r3: 'round1' } });
    expect(rowOutcome(e, 0, 0, 'r2')).toEqual({ state: 'through', time: '58.2 s', tag: 'through' });
    expect(rowOutcome(e, 0, 0, 'r1')).toEqual({ state: 'holding', time: '59.9 s', tag: 'fastest loser' });
    expect(rowOutcome(e, 0, 0, 'r3')).toEqual({ state: 'out', time: '412 m', tag: 'out' });
  });
  it('where the top two go on: second is through as soon as the heat is in, third is out', () => {
    const e = knockout(6, {
      '0.0': { riders: ['r1', 'r2', 'r3'], state: 'done', lines: [line('r2', 1, 58200), line('r1', 2, 59900), line('r3', 3, undefined, 412.4)] },
      '0.1': { riders: ['r4', 'r5', 'r6'], state: 'on_deck' },
    }, { at: { round: 0, heat: 1 }, through: ['r2', 'r1'], out: ['r3'], outIn: { r3: 'round1' } });
    expect(rowOutcome(e, 0, 0, 'r2')).toEqual({ state: 'through', time: '58.2 s', tag: 'through' });
    expect(rowOutcome(e, 0, 0, 'r1')).toEqual({ state: 'through', time: '59.9 s', tag: 'through' });
    expect(rowOutcome(e, 0, 0, 'r3')).toEqual({ state: 'out', time: '412 m', tag: 'out' });
    // the same heat under a plan that sends only its winner on: second is out
    expect(rowOutcome({ ...e, plan: TWO_TO_FINAL, rounds: e.rounds.slice(0, 2) }, 0, 0, 'r1').state).toBe('through');
    expect(rowOutcome({ ...e, plan: PAIRS }, 0, 0, 'r1').state).toBe('out');
  });
  it('where the top two go on and the semi-finals are drawn: second is through, never a "fastest loser"; a place nobody took is one', () => {
    const drawn = { '1.0': { riders: ['r2', 'r5'], state: 'on_deck' as const }, '1.1': { riders: ['r4', 'r1'], state: 'waiting' as const } };
    const e = knockout(6, {
      '0.0': { riders: ['r1', 'r2', 'r3'], state: 'done', lines: [line('r2', 1, 58200), line('r1', 2, 59900), line('r3', 3, 61000)] },
      '0.1': { riders: ['r4', 'r5', 'r6'], state: 'done', lines: [line('r4', 1, 57000), line('r5', 2, 60000), line('r6', 3, 60500)] }, ...drawn,
    }, { at: { round: 1, heat: 0 }, roundName: 'semi', through: ['r2', 'r1', 'r4', 'r5'], out: ['r3', 'r6'] });
    expect(['r2', 'r1', 'r3'].map((id) => rowOutcome(e, 0, 0, id).state)).toEqual(['through', 'through', 'out']);
    expect(['r4', 'r5', 'r6'].map((id) => rowOutcome(e, 0, 1, id).tag)).toEqual(['through', 'through', 'out']);
    // one of three started the first heat: its spare place went to the third of the other heat
    const spare = knockout(6, {
      '0.0': { riders: ['r1', 'r2', 'r3'], state: 'done', walkover: true, lines: [line('r2', 1, undefined, 0), { id: 'r1', place: 2, m: 0, dns: true }, { id: 'r3', place: 3, m: 0, dns: true }] },
      '0.1': { riders: ['r4', 'r5', 'r6'], state: 'done', lines: [line('r4', 1, 57000), line('r5', 2, 60000), line('r6', 3, 60500)] },
      '1.0': { riders: ['r4', 'r6'], state: 'on_deck' }, '1.1': { riders: ['r5', 'r2'], state: 'waiting' },
    }, { at: { round: 1, heat: 0 }, roundName: 'semi', lucky: ['r6'], through: ['r2', 'r4', 'r5', 'r6'], out: ['r1', 'r3'] });
    expect(rowOutcome(spare, 0, 1, 'r6')).toEqual({ state: 'lucky', time: '60.5 s', tag: 'fastest loser' });
    expect(rowOutcome(spare, 0, 0, 'r1')).toEqual({ state: 'dns', time: '', tag: 'did not start' });   // (second on the sheet, and not through)
    expect(resultNotes(spare, 0, 0, NAME)).toEqual(['R2 rides alone and goes through', 'R6 goes through as the fastest loser']);
    expect(resultNotes(spare, 0, 1, NAME)).toEqual(['R4 and R5 go through', 'R6 goes through as the fastest loser']);
  });
  it('once the next round is drawn: who rides in it went through, as a winner or as a fastest loser', () => {
    const e = knockout(6, {
      '0.0': { riders: ['r1', 'r2'], state: 'done', lines: [line('r1', 1, 57000), line('r2', 2, 57500)] },
      '0.1': { riders: ['r3', 'r4'], state: 'done', lines: [line('r4', 1, 60000), line('r3', 2, 61000)] },
      '0.2': { riders: ['r5', 'r6'], state: 'done', lines: [line('r5', 1, 59000), { id: 'r6', place: 2, m: 0, dns: true }] },
      '1.0': { riders: ['r1', 'r4'], state: 'on_deck' }, '1.1': { riders: ['r5', 'r2'], state: 'waiting' },
    }, { at: { round: 1, heat: 0 }, roundName: 'semi', heatsInRound: 2, lucky: ['r2'], through: ['r1', 'r4', 'r5', 'r2'], out: ['r3', 'r6'] }, PAIRS);
    expect(rowOutcome(e, 0, 0, 'r1').state).toBe('through');
    expect(rowOutcome(e, 0, 0, 'r2')).toEqual({ state: 'lucky', time: '57.5 s', tag: 'fastest loser' });
    expect(rowOutcome(e, 0, 1, 'r3')).toEqual({ state: 'out', time: '61.0 s', tag: 'out' });
    expect(rowOutcome(e, 0, 2, 'r6')).toEqual({ state: 'dns', time: '', tag: 'did not start' });
    expect(rowOutcome(e, 1, 0, 'r1')).toEqual({ state: 'on_deck', time: '', tag: '' });
  });
  it('after the final: gold and silver in the final, bronze where it was won', () => {
    const e = knockout(6, {
      '0.0': { riders: ['r1', 'r2'], state: 'done', lines: [line('r1', 1, 57000), line('r2', 2, 57500)] },
      '0.1': { riders: ['r3', 'r4'], state: 'done', lines: [line('r4', 1, 60000), line('r3', 2, 61000)] },
      '0.2': { riders: ['r5', 'r6'], state: 'done', lines: [line('r5', 1, 59000), line('r6', 2, 62000)] },
      '1.0': { riders: ['r1', 'r4'], state: 'done', lines: [line('r1', 1, 56000), line('r4', 2, 58000)] },
      '1.1': { riders: ['r5', 'r2'], state: 'done', lines: [line('r2', 1, 56500), line('r5', 2, 59000)] },
      '2.0': { riders: ['r1', 'r2'], state: 'done', lines: [line('r2', 1, 55000), line('r1', 2, 55400)] },
    }, { at: null, roundName: null, heatNo: 0, heatsInRound: 0, podium: ['r2', 'r1', 'r4'], winnerTeam: 'B' }, PAIRS);
    expect(rowOutcome(e, 2, 0, 'r2')).toEqual({ state: 'gold', time: '55.0 s', tag: 'gold' });
    expect(rowOutcome(e, 2, 0, 'r1')).toEqual({ state: 'silver', time: '55.4 s', tag: 'silver' });
    expect(rowOutcome(e, 1, 0, 'r4')).toEqual({ state: 'bronze', time: '58.0 s', tag: 'bronze' });
    expect(rowOutcome(e, 1, 1, 'r5').state).toBe('out');
    expect(rowOutcome(e, 1, 1, 'r2').state).toBe('through');
  });
  it('a heat or a round that is not there is nothing yet', () => {
    expect(rowOutcome(knockout(4), 5, 0, 'r1').state).toBe('waiting');
  });
});

describe('the lines under a result', () => {
  it('the winner goes through; the fastest loser so far is named while the round is ridden', () => {
    const e = knockout(9, { '0.0': { riders: ['r1', 'r2', 'r3'], state: 'done', lines: [line('r2', 1, 58200), line('r1', 2, 59900), line('r3', 3)] } }, { bestOfRest: ['r1'] });
    expect(resultNotes(e, 0, 0, NAME)).toEqual(['R2 goes through', 'Fastest loser so far: R1']);
  });
  it('where the top two go on, both are named; a rider who did not start is not one of them', () => {
    const e = knockout(8, { '0.0': { riders: ['r1', 'r2', 'r3', 'r4'], state: 'done', lines: [line('r2', 1, 58200), line('r1', 2, 59900), line('r3', 3, 60100), line('r4', 4)] } });
    expect(resultNotes(e, 0, 0, NAME)).toEqual(['R2 and R1 go through']);
    const short = knockout(8, { '0.0': { riders: ['r1', 'r2', 'r3', 'r4'], state: 'done', lines: [line('r2', 1, 58200), line('r1', 2, undefined, 300), { id: 'r3', place: 3, m: 0, dns: true }, { id: 'r4', place: 4, m: 0, dns: true }] } });
    expect(resultNotes(short, 0, 0, NAME)).toEqual(['R2 and R1 go through']);
    // the plan decides: the same heat under a plan that sends one on, and under one that sends two to the final
    expect(resultNotes({ ...e, plan: planFor(16) }, 0, 0, NAME)).toEqual(['R2 goes through']);
    expect(resultNotes({ ...e, plan: TWO_TO_FINAL, rounds: e.rounds.slice(0, 2) }, 0, 0, NAME)).toEqual(['R2 and R1 ride for gold']);
  });
  it('a walkover is said plainly', () => {
    const e = knockout(16, { '0.0': { riders: ['r1', 'r2'], state: 'done', walkover: true, lines: [line('r1', 1, undefined, 0), { id: 'r2', place: 2, m: 0, dns: true }] } });
    expect(resultNotes(e, 0, 0, NAME)).toEqual(['R1 rides alone and goes through']);
  });
  it('a semi-final sends its winner to ride for gold; round one of four riders too', () => {
    const semi = knockout(8, { '1.0': { riders: ['r1', 'r2'], state: 'done', lines: [line('r1', 1, 57000), line('r2', 2, 58000)] } }, { at: { round: 1, heat: 0 } });
    expect(resultNotes(semi, 1, 0, NAME)).toEqual(['R1 rides for gold']);
    const four = knockout(4, { '0.0': { riders: ['r1', 'r2'], state: 'done', walkover: true, lines: [line('r2', 1, undefined, 0), { id: 'r1', place: 2, m: 0, dns: true }] } });
    expect(resultNotes(four, 0, 0, NAME)).toEqual(['R2 rides alone and is into the final']);
  });
  it('the round is in: who took the fastest-loser place', () => {
    const e = knockout(6, {
      '0.0': { riders: ['r1', 'r2'], state: 'done', lines: [line('r1', 1, 57000), line('r2', 2, 57500)] },
      '0.1': { riders: ['r3', 'r4'], state: 'done', lines: [line('r4', 1, 60000), line('r3', 2, 61000)] },
      '0.2': { riders: ['r5', 'r6'], state: 'done', lines: [line('r5', 1, 59000), line('r6', 2, 62000)] },
      '1.0': { riders: ['r1', 'r4'], state: 'waiting' }, '1.1': { riders: ['r5', 'r2'], state: 'waiting' },
    }, { at: { round: 0, heat: 2 }, lucky: ['r2'] }, PAIRS);
    expect(resultNotes(e, 0, 2, NAME)).toEqual(['R5 goes through', 'R2 goes through as the fastest loser']);
  });
  it('a heat with no result has no lines', () => {
    expect(resultNotes(knockout(6), 0, 0, NAME)).toEqual([]);
  });
});

describe('who gets ready next', () => {
  it('names the heat after the one on deck', () => {
    expect(thenLine(knockout(8, {}, { next: ['r3', 'r4'] }), NAME)).toBe('Then: R3 and R4');
    expect(thenLine(knockout(12, {}, { next: ['r3', 'r4', 'r5', 'r6'] }), NAME)).toBe('Then: R3, R4, R5 and R6');
  });
  it('when the next heat is not drawn yet, names the round to come; after the final, the podium', () => {
    expect(thenLine(knockout(8, {}, { at: { round: 0, heat: 1 } }), NAME)).toBe('Then: the semi-finals');
    expect(thenLine(knockout(8, {}, { at: { round: 0, heat: 0 } }), NAME)).toBe('Then: heat 2');
    expect(thenLine(knockout(8, {}, { at: { round: 1, heat: 1 } }), NAME)).toBe('Then: the final');
    expect(thenLine(knockout(4, {}, { at: { round: 0, heat: 1 } }), NAME)).toBe('Then: the final');
    expect(thenLine(knockout(8, {}, { at: { round: 2, heat: 0 } }), NAME)).toBe('Then: the podium');
    expect(thenLine(knockout(8, {}, { at: null }), NAME)).toBe('');
  });
});
