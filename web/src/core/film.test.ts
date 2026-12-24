// The how-to-play film (core/film.ts): after Start or from the lobby, and never in the way of the game.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { endFilm, FILM_LATE_MS, FILM_MS, FILM_WAIT_MS, filmDiffers, filmUp, reportFilm } from './film';
import { hostAuto } from './hostauto';
import { sanitizeSettings, config } from './settings';
import { HOST, isOffered, offers, perform } from './table';
import { apply, ctx, NOW, table } from './testkit';
import type { Game } from './types';

const lobby = (settings = {}): Game => ({ ...table(3, { autoDraw: true, openingFilm: true, ...settings }), phase: 'lobby' });
const start = (g: Game) => apply(g, A.startGame(g));
const types = (g: Game, who = HOST) => offers(g, who, NOW).map((o) => o.type);
const rolling = (g: Game) => apply(g, reportFilm(g, 'rolling', NOW));

describe('the how-to-play film', () => {
  it('plays after Start: the opening word and the first draw wait for it, and nothing else is due', () => {
    let g = start(lobby());
    expect(filmUp(g)).toBe(true);
    expect(g.intro ?? null).toBeNull();
    expect(hostAuto(g).map((s) => s.key.split('|')[0])).toEqual(['film']);
    expect(types(g)).toEqual(['film_skip', 'end']);
    expect(types(g, 'p1')).toEqual([]);
    g = apply(g, perform(g, HOST, { type: 'film_skip' }, ctx()));
    expect(filmUp(g)).toBe(false);
    expect(g.intro).toBe(NOW);
    expect(g.filmSeen).toBe(true);
    expect(types(g)).toContain('intro_done');
  });

  it('nobody can play it: the room goes on by itself after a few seconds', () => {
    let g = start(lobby());
    const [step] = hostAuto(g);
    expect(step.at).toBe(NOW + FILM_WAIT_MS);
    g = apply(g, step.run(g, ctx()));
    expect(g.film ?? null).toBeNull();
    expect(g.intro).toBe(NOW);
    expect(g.filmSeen).toBeFalsy();
  });

  it('a shared screen starts the clock once, and can only end it at its end', () => {
    let g = rolling(start(lobby()));
    expect(hostAuto(g)[0].at).toBe(NOW + FILM_MS + FILM_LATE_MS);
    expect(reportFilm(g, 'rolling', NOW + 5000).error).toBeTruthy();
    expect(reportFilm(g, 'over', NOW + 60_000).error).toBeTruthy();
    g = apply(g, reportFilm(g, 'over', NOW + FILM_MS));
    expect(g.film ?? null).toBeNull();
    expect(g.filmSeen).toBe(true);
    expect(reportFilm(g, 'over', NOW).error).toBeTruthy();
  });

  it('its three minutes are not counted as play', () => {
    const g = { ...rolling(start(lobby())), startedAt: NOW - FILM_MS };
    expect(apply(g, endFilm(g, 'over')).startedAt).toBe(NOW);
  });

  it('the lobby: the host plays it whether or not it is set for the start; watched to the end, Start does not repeat it', () => {
    let g = lobby({ openingFilm: false });
    expect(isOffered(g, HOST, { type: 'film_play' }, NOW)).toBe(true);
    expect(isOffered(g, 'p1', { type: 'film_play' }, NOW)).toBe(false);
    g = lobby();
    g = rolling(apply(g, perform(g, HOST, { type: 'film_play' }, ctx())));
    expect(isOffered(g, HOST, { type: 'film_play' }, NOW)).toBe(false);
    expect(types(g)).toEqual(['film_skip', 'start']);
    const seen = apply(g, reportFilm(g, 'over', NOW + FILM_MS));
    expect(seen.intro ?? null).toBeNull();
    expect(start(seen).film ?? null).toBeNull();
    expect(start(seen).intro).toBe(NOW);
    // stopped part way: guests who arrive later still get it
    expect(filmUp(start(apply(g, perform(g, HOST, { type: 'film_skip' }, ctx()))))).toBe(true);
    // Start pressed while it plays: straight on
    expect(start(g).film ?? null).toBeNull();
    expect(start(g).intro).toBe(NOW);
  });

  it('is not for a classic game or a practice room, nor a game made without the setting', () => {
    for (const s of [{ style: 'classic' as const }, { style: 'classic_duels' as const }, { practiceOnly: true }]) {
      expect(filmUp(start(lobby(s)))).toBe(false);
      expect(isOffered(lobby(s), HOST, { type: 'film_play' }, NOW)).toBe(false);
    }
    expect(filmUp(start(lobby({ openingFilm: undefined })))).toBe(false);
    expect(config(sanitizeSettings({ openingFilm: true })).openingFilm).toBe(true);
    expect(sanitizeSettings({ openingFilm: 'yes' }).openingFilm).toBeUndefined();
  });

  it('a game played again with the same people does not show it twice', () => {
    let g: Game = { ...rolling(start(lobby())) };
    g = apply(g, endFilm(g, 'over'));
    g = { ...g, phase: 'ended' };
    g = apply(g, A.playAgain(g));
    expect(filmUp(start(g))).toBe(false);
  });

  it('says where the house rules are not the ones in the film', () => {
    expect(filmDiffers(lobby())).toEqual([]);
    expect(filmDiffers(lobby({ maxBid: 5, baseCost: 2, maxWinnerPayout: 1, maxReprisalDepth: 0 }))).toEqual([
      'Bid up to 5 chips', 'A Naughty 3 gift costs 5 chips to challenge for', 'The winner takes 1 chip at most', 'No Reindeer Reprisals']);
  });
});
