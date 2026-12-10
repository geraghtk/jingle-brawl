// Prototype games (`preview` on a GameDefinition) are behind a switch only the server can set (settings
// `previewGames`): they are not among the registered games, so no list of games has them; a room's creator
// cannot ask for the switch; the Game Lab refuses one without it and starts it with it; and a prototype
// is never a duel's game or a tie's, whatever the room's settings say. North Pole Snowboard Cross is the app's one
// prototype; the switch is proved with a test-only one (testgames/previewGame.ts).
import { beforeAll, describe, expect, it } from 'vitest';
import { duelApps, duelOptions, startDuelApp, tableGames } from '../duelgame';
import { rng } from '../rng';
import { config, DEFAULTS, sanitizeSettings } from '../settings';
import { HOST, perform } from '../table';
import { apply, NOW, table } from '../testkit';
import { tieGames } from '../tiegame';
import type { Game, Settings } from '../types';
import { labGames, previewsOn } from './lab';
import { getDef, isPreview, previewGames, register, registered } from './registry';
import { arenaOf } from './runtime';
import { previewGame } from './testgames/previewGame';

const PROTO = previewGame.id;
const ctx = (now = NOW) => ({ now, rng: rng(7) });
const lobby = (n: number, settings: Settings = {}): Game => ({ ...table(n, settings), phase: 'lobby' });
const lab = (g: Game, gameId: string) => perform(g, HOST, { type: 'lab_start', gameId, players: Object.keys(g.players!) }, ctx());

describe('the prototypes of the app', () => {
  it('every game the app registers is one players get; the one prototype is not among them', () => {
    expect(previewGames().map((d) => d.id)).toEqual(['north_pole_snowboard_cross']);
    expect(registered().map((d) => d.id)).not.toContain('north_pole_snowboard_cross');
    expect(registered().map((d) => d.id)).toContain('elf_tower_wars');
    expect(isPreview('elf_tower_wars')).toBe(false);
    expect(registered()).toHaveLength(6);
  });
});

describe('prototype games are behind the server\'s switch', () => {
  beforeAll(() => register(previewGame));

  it('they are not registered games (so Setup, the wheel, the duel lists and the rule pages never see them), but the runtime finds them', () => {
    expect(registered().map((d) => d.id)).not.toContain(PROTO);
    expect(getDef(PROTO)).toMatchObject({ id: PROTO, preview: true });
    expect(isPreview(PROTO)).toBe(true);
    expect(previewGames().map((d) => d.id)).toEqual(['north_pole_snowboard_cross', PROTO]);
    expect(registered().some((d) => d.preview)).toBe(false);
    expect(registered()).toHaveLength(6);
  });

  it('the switch is off unless the server set it, and a room\'s creator cannot ask for it', () => {
    expect(DEFAULTS.previewGames).toBe(false);
    expect(config(undefined).previewGames).toBe(false);
    expect(config({ previewGames: true }).previewGames).toBe(true);
    expect(sanitizeSettings({ previewGames: true, publicChips: true })).toEqual({ publicChips: true });
    expect(sanitizeSettings({ previewGames: 'yes' })).toEqual({});
  });

  it('the Game Lab lists them, marked, only with the switch', () => {
    expect(labGames().some((d) => d.id === PROTO)).toBe(false);
    expect(labGames(previewsOn(lobby(4))).some((d) => d.id === PROTO)).toBe(false);
    const on = labGames(previewsOn(lobby(4, { previewGames: true })));
    expect(on.filter((d) => d.preview).map((d) => d.id)).toEqual(['north_pole_snowboard_cross', PROTO]);
    expect(on.filter((d) => !d.preview).map((d) => d.id)).toEqual(labGames().map((d) => d.id));
  });

  it('the Game Lab refuses one without the switch and starts it with it', () => {
    const off = lobby(4);
    expect(lab(off, PROTO).error).toBe('No such game');
    const g0 = lobby(4, { previewGames: true, readyCheck: false });
    const plan = lab(g0, PROTO);
    expect(plan.error).toBeUndefined();
    const g = apply(g0, plan);
    expect(arenaOf(g)).toMatchObject({ gameId: PROTO, lifecycle: 'active', duelists: ['p1', 'p2'] });
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', lab: { gameId: PROTO } });
  });

  it('they are never a duel option or a tie\'s game, even ticked in a room with the switch on', () => {
    for (const settings of [{ duelAppGames: [PROTO, 'gift_conveyor'] }, { duelAppGames: [PROTO, 'gift_conveyor'], previewGames: true }] as Settings[]) {
      const g = table(6, settings);
      g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
      expect(duelApps(g)).toEqual(['gift_conveyor']);
      expect(duelOptions(g).filter((o) => o.kind === 'app').map((o) => o.app)).toEqual(['gift_conveyor']);
      expect(tieGames(g, ['p1', 'p2'], 'pick_one')).toEqual(['gift_conveyor']);
    }
    for (const mode of ['teams', 'all'] as const) expect(tableGames(mode, 8)).not.toContain(PROTO);
    // and a duel that somehow names one does not start it
    const g = table(6, { previewGames: true, voteWindow: 0 });
    g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2, duelGame: { name: previewGame.label, kind: 'app', app: PROTO, via: 'picker' } };
    expect(startDuelApp(g, ctx()).error).toMatch(/prototype/);
  });
});
