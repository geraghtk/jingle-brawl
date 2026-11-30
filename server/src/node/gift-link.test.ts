// POST /api/rooms/:code/gift-link: a player on a video-call night asks the room server to read their gift from a
// shop's page. Only a seat in that room may ask, only in its lobby, only so often; the link is in no log line.
import { afterEach, describe, expect, it } from 'vitest';
import type { AddressInfo } from 'node:net';
import type { CreateRoomRes, JoinRes } from '../../../web/src/net/protocol';
import { FAKE_BLOCKED_LINK, FAKE_GIFT_LINK, fakeGiftLinks } from '../link/gift';
import { Rooms } from '../room/rooms';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { createAppServer } from './http';
import type { ServerOpts } from './http';
import { jsonLogger } from './log';

let close: (() => void) | null = null;
afterEach(() => { close?.(); close = null; });

async function boot(settings: Record<string, unknown> = { giftsAhead: true }, opts: Partial<ServerOpts> = {}) {
  const lines: string[] = [];
  const rooms = new Rooms(new MemoryStore(), new FakeClock(), { secret: 'test' });
  const asked: string[] = [];
  const app = createAppServer({ rooms, staticDir: null, limits: false, log: jsonLogger((l) => lines.push(l), () => 0),
    giftLinks: (url) => { asked.push(url); return fakeGiftLinks(url); }, ...opts });
  await new Promise<void>((r) => app.server.listen(0, '127.0.0.1', () => r()));
  const base = `http://127.0.0.1:${(app.server.address() as AddressInfo).port}`;
  close = () => { app.close(); rooms.close(); };
  const post = async <T>(path: string, body: unknown) => { const res = await fetch(`${base}${path}`, { method: 'POST', body: JSON.stringify(body) }); return { status: res.status, body: (await res.json()) as T }; };
  const made = (await post<CreateRoomRes>('/api/rooms', { settings })).body;
  const ada = (await post<JoinRes>(`/api/rooms/${made.code}/join`, { name: 'Ada' })).body;
  const read = (body: unknown, code = made.code) => post<Record<string, unknown>>(`/api/rooms/${code}/gift-link`, body);
  return { base, rooms, lines, asked, made, ada, read, post };
}

describe('POST /api/rooms/:code/gift-link', () => {
  it('a player in the lobby gets the gift the page describes; a shop that says no is said so', async () => {
    const { ada, read, asked } = await boot();
    expect((await read({ token: ada.token, url: FAKE_GIFT_LINK })).body).toMatchObject({ ok: true, name: 'Fuzzy Socks, 3 pairs', about: 'Warm. Loud. Yours.' });
    expect((await read({ token: ada.token, url: FAKE_BLOCKED_LINK })).body).toEqual({ ok: false, error: 'That shop would not let us read its page' });
    expect((await read({ token: ada.token, url: '   ' })).body).toEqual({ ok: false, error: 'Paste a link first' });
    expect((await read({ token: ada.token, url: 7 })).body).toMatchObject({ ok: false });
    expect(asked).toEqual([FAKE_GIFT_LINK, FAKE_BLOCKED_LINK]);
  });

  it('only a seat in this room may ask: not a stranger, not the host, not a player of another room', async () => {
    const { ada, made, read, post, asked } = await boot();
    const other = (await post<CreateRoomRes>('/api/rooms', { settings: { giftsAhead: true } })).body;
    const bo = (await post<JoinRes>(`/api/rooms/${other.code}/join`, { name: 'Bo' })).body;
    for (const token of [undefined, '', 'nonsense', made.token, bo.token, `${ada.token}x`, { a: 1 }]) {
      const r = await read({ token, url: FAKE_GIFT_LINK });
      expect([r.status, r.body], String(token).slice(0, 12)).toEqual([403, { ok: false, error: 'Only a player in this game can do that' }]);
    }
    expect((await read({ token: ada.token, url: FAKE_GIFT_LINK }, 'ZZZZ')).status).toBe(403);
    expect(asked).toEqual([]);                                                // nothing was fetched for any of them
  });

  it('only while gifts are being entered: not on a room night, not once the night has started', async () => {
    const room = await boot({});
    expect((await room.read({ token: room.ada.token, url: FAKE_GIFT_LINK })).body).toEqual({ ok: false, error: 'Gifts are not being entered now' });
    expect(room.asked).toEqual([]);
    close?.(); close = null;
    const t = await boot();
    t.rooms.get(t.made.code)!.debugWrite({ phase: 'main' });
    expect((await t.read({ token: t.ada.token, url: FAKE_GIFT_LINK })).body).toEqual({ ok: false, error: 'Gifts are not being entered now' });
    expect(t.asked).toEqual([]);
  });

  it('is limited per address, and the link is in no log line', async () => {
    const { ada, read, lines, base } = await boot({ giftsAhead: true }, { limits: { link: { burst: 2, perMinute: 1 } } });
    const secret = 'https://shop.test/a-surprise-for-bo?ref=ada';
    expect((await read({ token: ada.token, url: secret })).status).toBe(200);
    expect((await read({ token: ada.token, url: secret })).status).toBe(200);
    expect((await read({ token: ada.token, url: secret })).status).toBe(429);
    expect(lines.join('\n')).not.toContain('a-surprise-for-bo');
    expect(await (await fetch(`${base}/metrics`)).text()).not.toContain('a-surprise-for-bo');
  });

  it('a server with no reader says so (and fetches nothing)', async () => {
    const { ada, read } = await boot({ giftsAhead: true }, { giftLinks: undefined });
    expect((await read({ token: ada.token, url: FAKE_GIFT_LINK })).body).toEqual({ ok: false, error: 'Links cannot be read on this server' });
  });
});
