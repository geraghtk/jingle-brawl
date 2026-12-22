// The board between turns and the opening word (core/standings.ts).
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { hostAuto } from './hostauto';
import { endIntro, INTRO_MS, introUp, leaderOf, showStandings, standingRows, standingsDue, STANDINGS_MS, standingsUp } from './standings';
import { HOST, offers, perform } from './table';
import { apply, ctx, NOW, table } from './testkit';
import type { Game } from './types';

/** A game between turns with gifts still to open, so the next thing is a draw. */
const mid = (n: number, settings = {}): Game => {
  const g = table(n, { autoDraw: true, gameLength: 'off', ...settings });
  g.gifts = { g1: { name: 'A', ownerId: null as unknown as string, broughtBy: 'p1' } as never, g2: { name: 'B', ownerId: null as unknown as string, broughtBy: 'p2' } as never };
  return g;
};
const score = (g: Game, id: string, partyPoints: number): Game => ({ ...g, players: { ...g.players, [id]: { ...g.players![id], partyPoints } } });
const steps = (g: Game) => hostAuto(g).map((s) => s.key.split('|')[0]);

describe('the board between turns', () => {
  it('nothing to show while nobody has a point: the next name is drawn at once', () => {
    const g = mid(4);
    expect(standingsDue(g)).toBe(false);
    expect(steps(g)).toContain('autodraw');
    expect(steps(g)).not.toContain('standings');
  });

  it('a score changed: the board goes up first with who gained what, the next name waits for it, and it is not shown twice', () => {
    let g = score(score(mid(4), 'p2', 3), 'p3', 1);
    expect(standingsDue(g)).toBe(true);
    expect(steps(g)).toContain('standings');
    expect(steps(g)).not.toContain('autodraw');                       // the draw waits for the board
    g = apply(g, hostAuto(g).find((s) => s.key.startsWith('standings'))!.run(g, ctx()));
    expect(g.standings).toEqual({ at: NOW, now: { p2: 3, p3: 1 } });   // (no scores before: nothing is kept for "was")
    expect(standingsUp(g, NOW + STANDINGS_MS - 1)).toBe(true);
    expect(standingsUp(g, NOW + STANDINGS_MS)).toBe(false);
    expect(standingsDue(g)).toBe(false);
    expect(steps(g)).not.toContain('standings');
    expect(hostAuto(g).find((s) => s.key.startsWith('autodraw'))!.at).toBe(NOW + STANDINGS_MS);
    expect(standingRows(g).map((r) => [r.id, r.place, r.gained, r.moved])).toEqual([['p2', 1, 3, 0], ['p3', 2, 1, 0], ['p1', 3, 0, 0], ['p4', 3, 0, 0]]);
    expect(showStandings(g, NOW).error).toBeTruthy();
  });

  it('the next time, it says who climbed and who fell since', () => {
    let g = score(score(mid(4), 'p2', 3), 'p3', 1);
    g = apply(g, showStandings(g, NOW));
    g = score(score(g, 'p3', 5), 'p4', 2);                            // p3 passes p2, p4 comes off the bottom
    g = apply(g, showStandings(g, NOW + 60_000));
    expect(g.standings).toEqual({ at: NOW + 60_000, was: { p2: 3, p3: 1 }, now: { p2: 3, p3: 5, p4: 2 } });
    expect(standingRows(g).map((r) => [r.id, r.place, r.gained, r.moved])).toEqual([['p3', 1, 4, 1], ['p2', 2, 0, -1], ['p4', 3, 2, 0], ['p1', 4, 0, -1]]);
  });

  it('not at the very end (the ceremony has the standings), not in a plain classic game, not during a turn', () => {
    const held = table(2, { autoDraw: true });
    held.gifts = { g1: { name: 'A', ownerId: 'p1' } as never, g2: { name: 'B', ownerId: 'p2' } as never };
    held.players!.p1.giftId = 'g1'; held.players!.p2.giftId = 'g2';
    const done = score(held, 'p1', 2);
    expect(steps(done)).not.toContain('standings');
    expect(steps(done)).toContain('autoend');
    expect(standingsDue(score(mid(4, { style: 'classic' }), 'p1', 2))).toBe(false);
    expect(standingsDue({ ...score(mid(4), 'p1', 2), currentTurn: { phase: 'bidding' } as never })).toBe(false);
  });

  it('who leads, for the corner of the shared screen: nobody until somebody has a point, everyone level at the top', () => {
    expect(leaderOf(mid(3))).toBeNull();
    expect(leaderOf(score(mid(3), 'p2', 2))).toEqual({ ids: ['p2'], score: 2 });
    expect(leaderOf(score(score(mid(3), 'p2', 2), 'p3', 2))).toEqual({ ids: ['p2', 'p3'], score: 2 });
    expect(leaderOf({ ...score(mid(3), 'p2', 2), phase: 'lobby' })).toBeNull();
    expect(leaderOf(score(mid(3, { style: 'classic' }), 'p2', 2))).toBeNull();
  });
});

describe('the opening word', () => {
  const lobby = (settings = {}): Game => ({ ...mid(3, settings), phase: 'lobby' });
  it('goes up when the game starts and holds the first draw until the host presses Continue', () => {
    let g = apply(lobby(), A.startGame(lobby()));
    expect(g.intro).toBe(NOW);
    expect(introUp(g, NOW + 1000)).toBe(true);
    expect(hostAuto(g).find((s) => s.key.startsWith('autodraw'))!.at).toBe(NOW + INTRO_MS);
    expect(offers(g, HOST, NOW)).toContainEqual({ type: 'intro_done' });
    expect(offers(g, 'p1', NOW)).not.toContainEqual({ type: 'intro_done' });
    g = apply(g, perform(g, HOST, { type: 'intro_done' }, ctx()));
    expect(g.intro ?? null).toBeNull();
    expect(introUp(g, NOW + 1000)).toBe(false);
    expect(hostAuto(g).find((s) => s.key.startsWith('autodraw'))!.at).toBe(0);
    expect(offers(g, HOST, NOW)).not.toContainEqual({ type: 'intro_done' });
    expect(endIntro(g).error).toBeTruthy();
  });

  it('never holds a party up: it ends by itself after a minute', () => {
    let g = apply(lobby(), A.startGame(lobby()));
    const step = hostAuto(g).find((s) => s.key.startsWith('intro'))!;
    expect(step.at).toBe(NOW + INTRO_MS);
    expect(introUp(g, NOW + INTRO_MS)).toBe(false);
    g = apply(g, step.run(g, { ...ctx(), now: NOW + INTRO_MS }));
    expect(g.intro ?? null).toBeNull();
  });

  it('a plain classic game keeps no score, so it has no opening word', () => {
    const g = apply(lobby({ style: 'classic' }), A.startGame(lobby({ style: 'classic' })));
    expect(g.intro ?? null).toBeNull();
  });
});
