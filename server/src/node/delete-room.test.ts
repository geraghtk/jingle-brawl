// The host's "Delete this room now": the room, its event log and its remembered presses leave the store at
// once, every screen is told it is gone (an error that stops it reconnecting), its old tokens open nothing,
// and nobody but the host can ask for it.
import { afterEach, describe, expect, it } from 'vitest';
import WebSocket from 'ws';
import type { AddressInfo } from 'node:net';
import { PROTOCOL, ROOM_DELETED } from '../../../web/src/net/protocol';
import type { CreateRoomRes, JoinRes, ServerMsg } from '../../../web/src/net/protocol';
import { Rooms } from '../room/rooms';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { createAppServer } from './http';

let close: (() => void) | null = null;
afterEach(() => { close?.(); close = null; });

async function screen(base: string, room: string, token?: string, welcome = true) {
  const ws = new WebSocket(`${base.replace('http', 'ws')}/ws`);
  await new Promise((r) => ws.once('open', r));
  const frames: ServerMsg[] = [];
  let closed = false;
  ws.on('message', (d) => frames.push(JSON.parse(String(d))));
  ws.on('close', () => { closed = true; });
  ws.send(JSON.stringify({ t: 'hello', v: PROTOCOL, room, token }));
  const next = async (t: ServerMsg['t'], match: (m: ServerMsg) => boolean = () => true) => {
    for (let i = 0; i < 100; i++) { const f = frames.find((m) => m.t === t && match(m)); if (f) return f; await new Promise((r) => setTimeout(r, 10)); }
    throw new Error(`no ${t}`);
  };
  if (welcome) await next('welcome');
  return { ws, frames, next, closed: () => closed };
}

async function server() {
  const store = new MemoryStore();
  const rooms = new Rooms(store, new FakeClock(), { secret: 'test' });
  const app = createAppServer({ rooms, staticDir: null, limits: false });
  await new Promise<void>((r) => app.server.listen(0, '127.0.0.1', () => r()));
  const base = `http://127.0.0.1:${(app.server.address() as AddressInfo).port}`;
  close = () => { app.close(); rooms.close(); };
  const post = async <T>(path: string, body: unknown) => (await fetch(base + path, { method: 'POST', body: JSON.stringify(body) })).json() as Promise<T>;
  return { store, rooms, base, post };
}

describe('the host deletes the room now', () => {
  it('only the host can: a phone and the shared screen asking change nothing', async () => {
    const { store, base, post } = await server();
    const { code } = await post<CreateRoomRes>('/api/rooms', {});
    const ada = await post<JoinRes>(`/api/rooms/${code}/join`, { name: 'Ada' });
    const phone = await screen(base, code, ada.token);
    phone.ws.send(JSON.stringify({ t: 'delete_room' }));
    expect(await phone.next('error')).toMatchObject({ error: 'only the host can delete the room' });
    const tv = await screen(base, code);
    tv.ws.send(JSON.stringify({ t: 'delete_room' }));
    await tv.next('error');
    expect(store.load(code)).not.toBeNull();
    expect(((await (await fetch(`${base}/api/rooms/${code}/lobby`)).json()) as { exists: boolean }).exists).toBe(true);
    for (const s of [phone, tv]) s.ws.close();
  });

  it('the rows are gone at once, every screen is told, and the old tokens open nothing afterwards', async () => {
    const { store, base, post } = await server();
    const { code, token } = await post<CreateRoomRes>('/api/rooms', {});
    const ada = await post<JoinRes>(`/api/rooms/${code}/join`, { name: 'Ada' });
    const phone = await screen(base, code, ada.token);
    const tv = await screen(base, code);
    const host = await screen(base, code, token);
    phone.ws.send(JSON.stringify({ t: 'intent', id: 'press-1', intent: { type: 'lab_add_bot' } }));   // (a press it would remember)
    await phone.next('ack');
    expect(store.events(code, 0, 1e9).length).toBeGreaterThan(0);

    host.ws.send(JSON.stringify({ t: 'delete_room' }));
    for (const s of [phone, tv, host]) expect(await s.next('error', (m) => m.t === 'error' && !!m.fatal)).toMatchObject({ error: ROOM_DELETED, fatal: true });
    expect(store.load(code)).toBeNull();
    expect(store.events(code, 0, 1e9)).toEqual([]);
    expect(store.recallAction(code, 'press-1')).toBeNull();
    expect(store.meta(`origin:${code}`)).toBeNull();
    for (let i = 0; i < 50 && ![phone, tv, host].every((s) => s.closed()); i++) await new Promise((r) => setTimeout(r, 10));
    expect([phone, tv, host].every((s) => s.closed())).toBe(true);
    expect(((await (await fetch(`${base}/api/rooms/${code}/lobby`)).json()) as { exists: boolean }).exists).toBe(false);

    // a phone that comes back with its old token, the host's console, and a shared screen that was between
    // connections when the room went: refused, with the same goodbye (not "no such room")
    for (const t of [ada.token, token, undefined]) {
      const again = await screen(base, code, t, false);
      expect(await again.next('error')).toMatchObject({ fatal: true, error: ROOM_DELETED });
      again.ws.close();
    }
    // a code that never was a room is still just that
    const never = await screen(base, 'ZZZZZ9', undefined, false);
    expect(await never.next('error')).toMatchObject({ fatal: true, error: 'no such room' });
    never.ws.close();
  });
});
