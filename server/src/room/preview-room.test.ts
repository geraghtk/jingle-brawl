// The prototype games' switch (`previewGames`) is the server's: a room is made with it only on a server whose
// operator turned it on (JB_PREVIEW_GAMES=1, or the debug API), whatever the room's creator asks for; and only
// such a room's Game Lab starts a prototype.
import { describe, expect, it } from 'vitest';
import { arenaOf } from '../../../web/src/core/minigames/runtime';
import { config } from '../../../web/src/core/settings';
import { HOST } from '../../../web/src/core/table';
import type { Settings } from '../../../web/src/core/types';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { Rooms } from './rooms';

function boot(opts: { previewGames?: boolean }, asked: Settings = {}) {
  const clock = new FakeClock();
  const rooms = new Rooms(new MemoryStore(), clock, { secret: 'test', ...opts });
  const room = rooms.get(rooms.create(asked).code)!;
  let id = 0;
  const press = (intent: unknown) => room.handle(HOST, `a${++id}`, intent);
  const pids = ['Ada', 'Bo', 'Cy', 'Di'].map((name) => { const j = room.join({ name }); if (!('pid' in j)) throw new Error('no seat'); return j.pid; });
  return { rooms, room, press, pids, clock };
}

describe('prototype games in a room', () => {
  it('a server without the switch: a room cannot ask for it, and its Game Lab has no such game', () => {
    const t = boot({}, { previewGames: true, readyCheck: false } as Settings);
    expect(config(t.room.state.game.settings).previewGames).toBe(false);
    expect(t.room.state.game.settings?.previewGames).toBeUndefined();
    for (const gameId of ['tower_race', 'tower_clash']) expect(t.press({ type: 'lab_start', gameId, players: t.pids })).toMatchObject({ ok: false });
    expect(arenaOf(t.room.state.game)).toBeFalsy();
    t.rooms.close();
  });

  it('a server with the switch: its rooms carry it, and the Game Lab starts a prototype', () => {
    const t = boot({ previewGames: true }, { readyCheck: false });
    expect(config(t.room.state.game.settings).previewGames).toBe(true);
    expect(t.press({ type: 'lab_start', gameId: 'tower_clash', players: t.pids })).toEqual({ ok: true });
    expect(arenaOf(t.room.state.game)).toMatchObject({ gameId: 'tower_clash', mode: 'captain_teams' });
    t.rooms.close();
  });

  it.each(['tower_race', 'tower_clash'])('bots alone play %s to a result in a real room: the room presses for them', (gameId) => {
    const t = boot({ previewGames: true }, { readyCheck: false });
    for (let i = 0; i < 4; i++) expect(t.press({ type: 'lab_add_bot' })).toEqual({ ok: true });
    const bots = Object.keys(t.room.state.game.players!).filter((id) => t.room.state.game.players![id].isBot);
    expect(t.press({ type: 'lab_start', gameId, players: bots })).toEqual({ ok: true });
    const v0 = arenaOf(t.room.state.game)!.stateVersion;
    t.clock.advance(20_000);
    expect(arenaOf(t.room.state.game)!.stateVersion).toBeGreaterThan(v0 + 3);              // they are pressing things
    t.clock.advance(3 * 60_000);
    const a = arenaOf(t.room.state.game)!;
    expect(a.lifecycle).toBe('completed');
    expect(['resolved', 'requires_tiebreaker']).toContain(a.result!.status);
    expect(t.room.state.game.phase).toBe('lobby');
    t.rooms.close();
  });
});
