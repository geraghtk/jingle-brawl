// The contact page's form (POST /api/feedback): a message is checked, kept in the store and never logged; only
// the operator's token reads the inbox; one address cannot flood it; old messages go when a new one arrives.
import { afterEach, describe, expect, it } from 'vitest';
import { mkdtempSync, rmSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Rooms } from '../room/rooms';
import { SqliteStore } from '../store/sqlite';
import { FEEDBACK_KEEP_MS, FEEDBACK_MAX, MemoryStore } from '../store/store';
import type { Store } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { createAppServer, feedbackOf, FEEDBACK_TEXT_MAX } from './http';
import type { ServerOpts } from './http';
import type { Logger } from './log';

let close: (() => void) | null = null;
afterEach(() => { close?.(); close = null; });

async function boot(opts: Partial<ServerOpts> = {}) {
  const clock = new FakeClock();
  const store = new MemoryStore();
  const rooms = new Rooms(store, clock, { secret: 'test' });
  const app = createAppServer({ rooms, staticDir: null, feedbackToken: 'inbox-key', ...opts });
  await new Promise<void>((r) => app.server.listen(0, '127.0.0.1', () => r()));
  const base = `http://127.0.0.1:${(app.server.address() as AddressInfo).port}`;
  close = () => { app.close(); rooms.close(); };
  return { clock, base, store };
}
const send = (base: string, body: unknown) => fetch(`${base}/api/feedback`, { method: 'POST', body: JSON.stringify(body) });
const inbox = async (base: string, key = 'inbox-key') => fetch(`${base}/api/feedback`, { headers: { Authorization: `Bearer ${key}` } });

describe('a message, checked', () => {
  it('keeps the kind, the text and an address that looks like one', () => {
    expect(feedbackOf({ kind: 'bug', text: '  The wheel stuck.  ', reply: ' a@b.co ' })).toEqual({ ok: true, kind: 'bug', text: 'The wheel stuck.', reply: 'a@b.co' });
    expect(feedbackOf({ kind: 'nonsense', text: 'Hi' })).toEqual({ ok: true, kind: 'other', text: 'Hi' });
    expect(feedbackOf({ text: 'a\u0000b\u0007c\nd' })).toMatchObject({ text: 'abc\nd' });
  });
  it('refuses an empty one, a long one and a bad address, in words the page can show', () => {
    for (const b of [null, [], 'x', {}, { text: '   ' }, { text: 7 }]) expect(feedbackOf(b)).toEqual({ ok: false, error: 'Write a message first.' });
    expect(feedbackOf({ text: 'x'.repeat(FEEDBACK_TEXT_MAX) })).toMatchObject({ ok: true });
    expect(feedbackOf({ text: 'x'.repeat(FEEDBACK_TEXT_MAX + 1) })).toMatchObject({ ok: false });
    for (const reply of ['nope', 'a@b', 'a b@c.de', `${'a'.repeat(120)}@b.co`]) expect(feedbackOf({ text: 'Hi', reply })).toMatchObject({ ok: false, error: expect.stringContaining('email') });
  });
  it('marks a message whose hidden field was filled (a robot)', () => {
    expect(feedbackOf({ text: 'Buy pills', website: 'http://x' })).toMatchObject({ ok: true, drop: true });
  });
});

describe('POST /api/feedback', () => {
  it('keeps a message; only the token reads the inbox, newest first', async () => {
    const { base, clock } = await boot();
    expect((await send(base, { kind: 'idea', text: 'More hats.' })).status).toBe(200);
    clock.advance(1000);
    expect(await (await send(base, { kind: 'bug', text: 'It broke.', reply: 'me@example.org' })).json()).toEqual({ ok: true });
    expect((await fetch(`${base}/api/feedback`)).status).toBe(404);
    expect((await inbox(base, 'wrong')).status).toBe(404);
    const { messages } = (await (await inbox(base)).json()) as { messages: { kind: string; text: string; reply?: string; at: number }[] };
    expect(messages.map((m) => [m.kind, m.text, m.reply])).toEqual([['bug', 'It broke.', 'me@example.org'], ['idea', 'More hats.', undefined]]);
    expect(messages[0]!.at - messages[1]!.at).toBe(1000);
  });
  it('with no token set, nobody reads the inbox', async () => {
    const { base } = await boot({ feedbackToken: undefined });
    await send(base, { text: 'Hello' });
    expect((await inbox(base, '')).status).toBe(404);
    expect((await inbox(base, 'undefined')).status).toBe(404);
  });
  it('answers a bad message with 400 and the reason, and keeps nothing', async () => {
    const { base, store } = await boot();
    const res = await send(base, { text: '' });
    expect(res.status).toBe(400);
    expect(await res.json()).toEqual({ error: 'Write a message first.' });
    expect(store.feedback()).toEqual([]);
  });
  it('thanks a robot and keeps nothing', async () => {
    const { base, store } = await boot();
    expect((await send(base, { text: 'Buy pills', website: 'x' })).status).toBe(200);
    expect(store.feedback()).toEqual([]);
  });
  it('one address gets three in a row, then waits', async () => {
    const { base, clock, store } = await boot({ limits: {} });
    for (let i = 0; i < 3; i++) expect((await send(base, { text: `n${i}` })).status).toBe(200);
    const res = await send(base, { text: 'n3' });
    expect(res.status).toBe(429);
    expect(Number(res.headers.get('retry-after'))).toBeGreaterThan(0);
    expect(store.feedback()).toHaveLength(3);
    clock.advance(5 * 60 * 1000);
    expect((await send(base, { text: 'n4' })).status).toBe(200);
  });
  it('never logs what was written', async () => {
    const lines: string[] = [];
    const rec = (...a: unknown[]) => { lines.push(JSON.stringify(a)); };
    const { base } = await boot({ log: { info: rec, warn: rec, error: rec } as unknown as Logger });
    await send(base, { text: 'SECRET-WORDS', reply: 'private@example.org' });
    await send(base, { text: '' });
    expect(lines.join('\n')).not.toMatch(/SECRET-WORDS|private@example\.org/);
  });
});

describe.each([
  ['memory', () => ({ store: new MemoryStore() as Store, done: () => {} })],
  ['sqlite', () => {
    const dir = mkdtempSync(join(tmpdir(), 'jb-fb-'));
    const store = new SqliteStore(join(dir, 'rooms.db'));
    return { store: store as Store, done: () => { store.close(); rmSync(dir, { recursive: true, force: true }); } };
  }],
])('the inbox in %s', (_name, make) => {
  it('drops messages older than six months when a new one arrives', () => {
    const { store, done } = make();
    try {
      expect(store.addFeedback({ at: 1000, kind: 'idea', text: 'old' })).toBe(true);
      expect(store.addFeedback({ at: 2000, kind: 'bug', text: 'newer', reply: 'a@b.co' })).toBe(true);
      expect(store.feedback().map((m) => m.text)).toEqual(['newer', 'old']);
      expect(store.addFeedback({ at: 1500 + FEEDBACK_KEEP_MS, kind: 'other', text: 'now' })).toBe(true);
      expect(store.feedback().map((m) => [m.text, m.reply])).toEqual([['now', undefined], ['newer', 'a@b.co']]);
      expect(store.feedback(1)).toHaveLength(1);
    } finally { done(); }
  });
  it('refuses a message when it is full', () => {
    const { store, done } = make();
    try {
      for (let i = 0; i < FEEDBACK_MAX; i++) store.addFeedback({ at: 1, kind: 'other', text: 'x' });
      expect(store.addFeedback({ at: 2, kind: 'other', text: 'one too many' })).toBe(false);
      expect(store.feedback(1)[0]!.text).toBe('x');
    } finally { done(); }
  });
});
