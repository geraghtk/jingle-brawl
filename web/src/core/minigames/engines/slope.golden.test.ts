// Two riders, pinned: the same course and the same presses must stay the same race to the last digit kept here,
// whatever the engine learns to do with more riders. Each line is one course ridden by a scripted pair of hands.
import { describe, expect, it } from 'vitest';
import { rng } from '../../rng';
import { courseOf } from '../snowcross/course';
import { advance, canPop, DEFAULT_SLOPE as P, jumpFor, msToLip, newRace, pop, steer } from './slope';
import type { Race } from './slope';

const round = (_k: string, v: unknown) => (typeof v === 'number' ? Math.round(v * 1e6) / 1e6 : v);
function hash(text: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, '0');
}
/** One race on course `seed`: leans and presses from the seed's dice, a press near every lip, a pair kept close. */
function scripted(seed: number): { mid: string; end: string; done: [number | null, number | null]; events: number } {
  const c = courseOf(seed), dice = rng(seed * 7 + 1);
  let race: Race = newRace(0, P), mid = '';
  for (let t = 130; t <= 150_000 && !(race.r[0].done && race.r[1].done); t += 130) {
    race = advance(race, t, c, P);
    for (const i of [0, 1] as const) {
      if (dice() < 0.3) race = steer(race, i, Math.floor(dice() * 7) - 3);
      const j = jumpFor(race, i, c);
      const near = j >= 0 && Math.abs(msToLip(race, i, j, t, c)) < 200 + 300 * dice();
      if ((near || dice() < 0.02) && canPop(race, i, t)) race = pop(race, i, t, c, P);
    }
    if (t === 130 * 150) mid = hash(JSON.stringify(race, round));
  }
  return { mid, end: hash(JSON.stringify(race, round)), done: [race.r[0].done ?? null, race.r[1].done ?? null], events: race.n };
}

const GOLD: Record<number, ReturnType<typeof scripted>> = {
  1: { mid: '886dea2e', end: '8a184803', done: [123888, 107615], events: 120 },
  2: { mid: 'f971ee6e', end: '7dcd86c9', done: [127421, 135169], events: 248 },
  3: { mid: '5220424e', end: 'beb531ed', done: [133980, 128619], events: 177 },
  5: { mid: '3125fed2', end: '6273de8e', done: [122824, 110208], events: 169 },
  8: { mid: 'e45c6a0d', end: '68d08282', done: [128193, 114583], events: 241 },
  13: { mid: 'd65bff5f', end: '8d6a4878', done: [121367, 129006], events: 329 },
};

describe('the slope engine, two riders, pinned', () => {
  for (const seed of [1, 2, 3, 5, 8, 13]) {
    it(`course ${seed} with its scripted hands is the race it has always been`, () => {
      expect(scripted(seed)).toEqual(GOLD[seed]);
    });
  }
});
