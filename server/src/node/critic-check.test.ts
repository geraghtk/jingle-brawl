// Setup checks an AI critic key where it is typed (POST /api/critic-check), before any room exists. The room server
// asks the provider once: the key is kept nowhere, logged nowhere, and never comes back in the answer.
import { afterEach, describe, expect, it } from 'vitest';
import type { AddressInfo } from 'node:net';
import { checkKeyWith, FAKE_REFUSED_KEY, fakeCritic } from '../critic/critic';
import type { Critic } from '../critic/critic';
import { criticSource } from '../critic/source';
import { Rooms } from '../room/rooms';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { createAppServer } from './http';
import type { ServerOpts } from './http';
import { jsonLogger } from './log';

let close: (() => void) | null = null;
afterEach(() => { close?.(); close = null; });

const KEY = 'sk-SECRET-key-abcdef123456';

async function boot(opts: Partial<ServerOpts> = {}, critics = criticSource({ JB_FAKE_CRITIC: '1' } as NodeJS.ProcessEnv)) {
  const lines: string[] = [];
  const rooms = new Rooms(new MemoryStore(), new FakeClock(), { secret: 'test', critics });
  const app = createAppServer({ rooms, staticDir: null, log: jsonLogger((l) => lines.push(l), () => 0), ...opts });
  await new Promise<void>((r) => app.server.listen(0, '127.0.0.1', () => r()));
  const base = `http://127.0.0.1:${(app.server.address() as AddressInfo).port}`;
  close = () => { app.close(); rooms.close(); };
  const check = async (body: unknown) => {
    const res = await fetch(`${base}/api/critic-check`, { method: 'POST', body: JSON.stringify(body) });
    return { status: res.status, text: await res.text() };
  };
  return { base, lines, check, rooms };
}

describe('POST /api/critic-check', () => {
  it('a key the provider accepts is ok; one it refuses says so; no room is made either way', async () => {
    const { check, rooms } = await boot();
    expect(JSON.parse((await check({ backend: 'openai', key: KEY })).text)).toEqual({ ok: true });
    const bad = await check({ backend: 'anthropic', key: FAKE_REFUSED_KEY });
    expect(bad.status).toBe(200);
    expect(JSON.parse(bad.text)).toEqual({ ok: false, refused: true, error: 'The fake critic refused that key' });
    expect(rooms.size).toBe(0);
  });

  it('only a critic that takes a key is asked: never the local one, the operator endpoint, or a made-up name', async () => {
    const { check } = await boot({ limits: false });
    for (const backend of ['local', 'custom', 'http://evil.example/v1', '', null, 7]) {
      expect(JSON.parse((await check({ backend, key: KEY })).text), String(backend)).toEqual({ ok: false, refused: false, error: 'That critic does not take a key' });
    }
    expect(JSON.parse((await check({ backend: 'openai', key: '   ' })).text)).toMatchObject({ ok: false, refused: true });
    expect(JSON.parse((await check({ backend: 'openai', key: { a: 1 } })).text)).toMatchObject({ ok: false });
    expect(JSON.parse((await check(null)).text)).toMatchObject({ ok: false });
  });

  it('the key is in no log line and no answer, even when the provider repeats it back', async () => {
    const echo: Critic = { ...fakeCritic(), async check() { throw new Error(`Incorrect API key provided: ${KEY}`); } };
    const { check, lines, base } = await boot({}, { make: () => echo, fallback: () => null });
    const out = await check({ backend: 'openai', key: KEY });
    expect(out.text).not.toContain(KEY);
    expect(JSON.parse(out.text)).toEqual({ ok: false, refused: false, error: 'Incorrect API key provided: ***' });
    expect(lines.join('\n')).not.toContain(KEY);
    expect(await (await fetch(`${base}/metrics`)).text()).not.toContain(KEY);
  });

  it('is limited per address: each check is a call to the provider', async () => {
    const { check } = await boot({ limits: { critic: { burst: 2, perMinute: 1 } } });
    expect((await check({ backend: 'openai', key: KEY })).status).toBe(200);
    expect((await check({ backend: 'openai', key: KEY })).status).toBe(200);
    expect((await check({ backend: 'openai', key: KEY })).status).toBe(429);
  });

  it('a check that cannot be made (the provider is down) is not a refusal', async () => {
    const down = await checkKeyWith(() => ({ ...fakeCritic(), async check() { throw new Error('OpenAI: 503'); } }), KEY);
    expect(down).toEqual({ ok: false, refused: false, error: 'OpenAI: 503' });
    const no = await checkKeyWith(() => ({ ...fakeCritic(), async check() { throw new Error('OpenAI refused that key'); } }), KEY);
    expect(no).toMatchObject({ ok: false, refused: true });
  });
});
