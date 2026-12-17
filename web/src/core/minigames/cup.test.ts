import { expect, it } from 'vitest';
import { dispatch } from '../intents';
import { apply, table, NOW } from '../testkit';
import { rng } from '../rng';
import { hostAuto } from '../hostauto';
import { cupGames, cupRoster, scoreCup } from './cup';
import type { Game } from '../types';

const ctx = { now: NOW, rng: rng(7) };
const lobby = (): Game => ({ ...table(3), phase: 'lobby', settings: { practiceOnly: true }, cup: { host: 'p1', phase: 'lobby', round: 0 } });
const start = (g: Game, index: number, who = 'p1') => dispatch(g, who, { type: 'cup_play', index, lineup: ['whack_elf', 'gift_conveyor', 'whack_elf'] }, ctx);

it('locks the lineup and roster, awards tied places once, and finishes after three rounds', () => {
  let g = lobby();
  expect(start(g, 0, 'p2').error).toBeTruthy();
  g = apply(g, start(g, 0));
  expect(start(g, 0).error).toBeTruthy();
  for (let round = 1; round <= 3; round++) {
    if (round === 2) {
      Object.assign(g.arena!, { lifecycle: 'completed', result: { mode: 'captain_teams', status: 'resolved', winners: ['p1','p2'] } });
    } else {
      Object.assign(g.minigame!, { phase: 'results', results: { scoreOf: { p1: 5, p2: 5, p3: 1 } } });
    }
    const step = hostAuto(g).find(s => s.key === 'cup-score-' + round)!;
    g = apply(g, step.run(g, ctx));
    expect(g.currentTurn).toBeFalsy();
    expect(scoreCup(g).error).toBeTruthy();
    expect(start(g, round - 1).error).toBeTruthy();
    if (round < 3) g = apply(g, start(g, round));
  }
  expect(g.cup).toMatchObject({ phase: 'finished', scores: { p1: 9, p2: 9, p3: 4 } });
  expect(start(g, 3).error).toBeTruthy();
});

it('fits the lineup to the group, and a cup is for people: no bot is seated, and one person alone cannot start', () => {
  const g = lobby();
  g.players!.p2.connected = false;
  expect(cupRoster(g)).toEqual(['p1','p2','p3']);
  g.players!.p2.isBot = true;
  g.players!.p3.isBot = true;
  expect(cupRoster(g)).toEqual(['p1']);
  expect(start(g, 0).error).toMatch(/two players/);
  expect(cupGames(2).map(d => d.id)).toContain('nutcracker_knockout');
  expect(cupGames(3).map(d => d.id)).not.toContain('nutcracker_knockout');
});

it('the host picks how many rounds: one to eight, and the cup ends after the last of them', () => {
  const play = (g: Game, index: number, lineup?: string[]) => dispatch(g, 'p1', { type: 'cup_play', index, ...(lineup ? { lineup } : {}) }, ctx);
  expect(play(lobby(), 0, []).error).toBeTruthy();
  expect(play(lobby(), 0, Array(9).fill('whack_elf')).error).toBeTruthy();
  for (const n of [1, 2, 5, 8]) {
    let g = apply(lobby(), play(lobby(), 0, Array(n).fill('whack_elf')));
    for (let round = 1; round <= n; round++) {
      Object.assign(g.minigame!, { phase: 'results', results: { scoreOf: { p1: 3, p2: 2, p3: 1 } } });
      g = apply(g, hostAuto(g).find(s => s.key === 'cup-score-' + round)!.run(g, ctx));
      expect(g.cup!.phase).toBe(round === n ? 'finished' : 'standings');
      if (round < n) g = apply(g, play(g, round));
    }
    expect(g.cup!.scores).toEqual({ p1: 3 * n, p2: 2 * n, p3: n });
  }
});
