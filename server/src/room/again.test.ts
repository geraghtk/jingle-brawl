// A guest who is already in the lobby comes back on another device: the room asks before it does anything, and the
// host decides (web/src/core/door.ts). Somebody else with the same name can still walk in.
import { afterEach, describe, expect, it } from 'vitest';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { Rooms } from './rooms';
import type { Game } from '../../../web/src/core/types';

let rooms: Rooms;
afterEach(() => rooms?.close());
const boot = () => { rooms = new Rooms(new MemoryStore(), new FakeClock(), { secret: 'test' }); const room = rooms.get(rooms.create({}).code)!; return room; };
const game = (room: unknown) => (room as { game: Game }).game;

describe('a name already seated in the lobby', () => {
  it('is asked about first, and nothing happens', () => {
    const room = boot();
    const first = room.join({ name: 'Ada' }) as { pid: string };
    const second = room.join({ name: ' ada ' });
    expect(second).toMatchObject({ taken: true });
    expect(Object.keys(game(room).players || {})).toEqual([first.pid]);
    expect(game(room).knocks ?? {}).toEqual({});
  });
  it('"that is me": they wait for the host, who lets them take the seat', () => {
    const room = boot();
    const first = room.join({ name: 'Ada' }) as { pid: string };
    const back = room.join({ name: 'Ada', again: true }) as { pid: string; waiting?: true };
    expect(back.waiting).toBe(true);
    expect(game(room).knocks![back.pid]).toMatchObject({ name: 'Ada', claims: first.pid });
    expect(room.handle('host', 'a1', { type: 'admin_admit', pid: back.pid }).ok).toBe(true);
    expect(Object.keys(game(room).players || {})).toEqual([back.pid]);
    expect(room.hasPlayer(first.pid)).toBe(false);
  });
  it('"I am someone else": a second player of that name walks in', () => {
    const room = boot();
    room.join({ name: 'Ada' });
    const other = room.join({ name: 'Ada', another: true }) as { pid: string; waiting?: true };
    expect(other.waiting).toBeUndefined();
    expect(Object.values(game(room).players || {}).map((p) => p.name)).toEqual(['Ada', 'Ada']);
  });
  it('once the game is on there is no question: a new name waits at the door as before', () => {
    const room = boot();
    room.join({ name: 'Ada' }); room.join({ name: 'Bo' });
    room.debugWrite({ phase: 'main' });
    const late = room.join({ name: 'Ada' }) as { pid: string; waiting?: true };
    expect(late.waiting).toBe(true);
    expect(game(room).knocks![late.pid].claims).toBeUndefined();
  });
});
