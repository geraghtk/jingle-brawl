// Prototype games (`preview` on a GameDefinition) are behind a switch only the server can set (settings
// `previewGames`): they are not among the registered games, so no list of games has them; a room's creator
// cannot ask for the switch; the Game Lab refuses one without it and starts it with it; and a prototype
// is never a duel's game or a tie's, whatever the room's settings say.
import { describe, expect, it } from 'vitest';
import { duelApps, duelOptions, startDuelApp, tableGames } from '../duelgame';
import { rng } from '../rng';
import { config, DEFAULTS, sanitizeSettings } from '../settings';
import { HOST, perform } from '../table';
import { apply, NOW, table } from '../testkit';
import { tieGames } from '../tiegame';
import type { Game, Settings } from '../types';
import { labGames, previewsOn } from './lab';
import { getDef, isPreview, previewGames, registered } from './registry';
import { arenaOf } from './runtime';

const PROTOS = ['tower_race', 'tower_clash'];
const ctx = (now = NOW) => ({ now, rng: rng(7) });
const lobby = (n: number, settings: Settings = {}): Game => ({ ...table(n, settings), phase: 'lobby' });
const lab = (g: Game, gameId: string) => perform(g, HOST, { type: 'lab_start', gameId, players: Object.keys(g.players!) }, ctx());

describe('prototype games are behind the server\'s switch', () => {
  it('they are not registered games (so Setup, the wheel, the duel lists and the rule pages never see them), but the runtime finds them', () => {
    const ids = registered().map((d) => d.id);
    for (const id of PROTOS) {
      expect(ids).not.toContain(id);
      expect(getDef(id)).toMatchObject({ id, preview: true });
      expect(isPreview(id)).toBe(true);
    }
    expect(previewGames().map((d) => d.id).sort()).toEqual([...PROTOS].sort());
    expect(registered().some((d) => d.preview)).toBe(false);
    expect(isPreview('elf_tower_wars')).toBe(false);
    expect(ids).toContain('elf_tower_wars');                         // today's game is still what players get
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
    expect(labGames().some((d) => PROTOS.includes(d.id))).toBe(false);
    expect(labGames(previewsOn(lobby(4))).some((d) => PROTOS.includes(d.id))).toBe(false);
    const on = labGames(previewsOn(lobby(4, { previewGames: true })));
    expect(on.filter((d) => d.preview).map((d) => d.id).sort()).toEqual([...PROTOS].sort());
    expect(on.filter((d) => !d.preview).map((d) => d.id)).toEqual(labGames().map((d) => d.id));
  });

  it.each(PROTOS)('the Game Lab refuses %s without the switch and starts it with it', (id) => {
    const off = lobby(4);
    expect(lab(off, id).error).toBe('No such game');
    const g0 = lobby(4, { previewGames: true, readyCheck: false });
    const plan = lab(g0, id);
    expect(plan.error).toBeUndefined();
    const g = apply(g0, plan);
    expect(arenaOf(g)).toMatchObject({ gameId: id, mode: 'captain_teams', lifecycle: 'active', duelists: ['p1', 'p2'] });
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_arena', lab: { gameId: id } });
  });

  it('they are never a duel option or a tie\'s game, even ticked in a room with the switch on', () => {
    for (const settings of [{ duelAppGames: [...PROTOS, 'gift_conveyor'] }, { duelAppGames: [...PROTOS, 'gift_conveyor'], previewGames: true }] as Settings[]) {
      const g = table(6, settings);
      g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
      expect(duelApps(g)).toEqual(['gift_conveyor']);
      expect(duelOptions(g).filter((o) => o.kind === 'app').map((o) => o.app)).toEqual(['gift_conveyor']);
      expect(tieGames(g, ['p1', 'p2'], 'pick_one')).toEqual(['gift_conveyor']);
    }
    for (const mode of ['teams', 'all'] as const) for (const id of PROTOS) expect(tableGames(mode, 8)).not.toContain(id);
    // and a duel that somehow names one does not start it
    const g = table(6, { previewGames: true, voteWindow: 0 });
    g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2, duelGame: { name: 'Elf Tower Wars: two paths', kind: 'app', app: 'tower_race', via: 'picker' } };
    expect(startDuelApp(g, ctx()).error).toMatch(/prototype/);
  });
});
