// AI Art Critic in a room: the host's own key goes to the room's memory only, judges the duel, and
// is forgotten when the game ends. It never reaches the log, the store, or any screen.
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { DrawOff } from '../../../web/src/core/drawoff';
import { HOST } from '../../../web/src/core/table';
import type { Settings } from '../../../web/src/core/types';
import type { ServerMsg } from '../../../web/src/net/protocol';
import type { Critic } from '../critic/critic';
import { criticSource } from '../critic/source';
import { MemoryStore } from '../store/store';
import { FakeClock } from '../testing/fakeClock';
import { RoomActor } from './actor';
import type { Conn, CriticSource } from './actor';

const KEY = 'sk-SECRET-key-123456';

function spyCritics(opts: { badKey?: boolean; verdict?: (winner: string, names: string[]) => string } = {}) {
  const keys: string[] = [];
  /** Everything the room handed the critic, call by call. */
  const given: unknown[] = [];
  const source: CriticSource = {
    make(_provider, key) {
      keys.push(key);
      const c: Critic = {
        backend: 'openai',
        async check() { if (opts.badKey) throw new Error(`Incorrect API key provided: ${key}`); },
        async judge(image, prompt) { given.push({ judge: [image, prompt] }); return { rating: image.length % 101, description: 'a doodle', critique: 'Brave.', backend: 'openai', model: 'm' }; },
        async verdict(prompt, winner, entries) {
          given.push({ verdict: [prompt, winner, entries] });
          return opts.verdict ? opts.verdict(winner, entries.map((e) => e.name)) : `${winner} wins!`;
        },
      };
      return c;
    },
    fallback: () => null,
  };
  return { source, keys, given };
}

const flush = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0)); };

function setup(critics: CriticSource, settings: Settings = {}) {
  const store = new MemoryStore();
  const clock = new FakeClock();
  let s = 1;
  const room = RoomActor.create('DRAW', { duelPick: 'wheel', duelGames: [], duelAppGames: ['draw_off'], voteWindow: 0, aiCriticBackend: 'openai', ...settings },
    { store, clock, seed: () => s++, critics })!;
  const sent: ServerMsg[] = [];
  const screen = (viewer: Conn['viewer']) => { const conn: Conn = { viewer, send: (m) => sent.push(JSON.parse(JSON.stringify(m))) }; room.attach(conn); return conn; };
  const host = screen({ kind: 'host' });
  const pids = ['Ada', 'Bo', 'Cy'].map((name) => { const r = room.join({ name }); if ('error' in r) throw new Error(r.error); screen({ kind: 'phone', pid: r.pid }); return r.pid; });
  screen({ kind: 'tv' });
  let n = 0;
  const press = (who: string, intent: unknown) => room.handle(who, `a${++n}`, intent);
  return { store, clock, room, host, pids, sent, press, game: () => room.state.game };
}

/** Into a Draw Off duel between the first two players (the wheel picks it: the only option). */
function intoDrawOff(t: ReturnType<typeof setup>, asked = true) {
  expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
  t.room.debugWrite({ currentTurn: { phase: 'duel', challengerId: t.pids[0], defenderId: t.pids[1], pot: 2 } });
  t.clock.advance(10_000);                                          // the wheel spins and stops
  expect(t.game().currentTurn?.duelGame?.app).toBe('draw_off');
  expect(t.game().currentTurn?.duelAppStartedAt).toBeDefined();          // (it starts by itself once the duel is known)
  const mg = () => t.game().minigame as DrawOff;
  expect(mg().phase).toBe(asked ? 'consent' : 'prompt_reveal');      // a company's critic: each duellist is asked first
  if (asked) for (const p of [t.pids[0], t.pids[1]]) expect(t.press(p, { type: 'drawoff_consent', ok: true })).toEqual({ ok: true });
  t.clock.advance(mg().promptRevealEndTime - t.clock.now());
  expect(mg().phase).toBe('drawing');
  t.press(t.pids[0], { type: 'sketch', drawing: `data:image/jpeg;base64,${'A'.repeat(60)}` });   // scores 83 (length mod 101)
  t.press(t.pids[1], { type: 'sketch', drawing: `data:image/jpeg;base64,${'B'.repeat(10)}` });   // scores 33
  t.clock.advance(0);
  return mg;
}

describe('AI Art Critic in a room', () => {
  it("the host's key judges the duel; it never reaches the log, the store or any screen; it's forgotten at the end", async () => {
    const { source, keys } = spyCritics();
    const t = setup(source);
    t.room.setCriticKey(KEY);
    await flush();
    expect(t.sent.filter((m) => m.t === 'critic').at(-1)).toMatchObject({ ready: true, backend: 'openai' });
    const mg = intoDrawOff(t);
    await flush();                                                  // the critic answers
    expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]] });
    t.clock.advance(60_000);                                        // the review stays up to be read
    expect(mg()).toMatchObject({ phase: 'results' });
    expect(t.press(t.pids[1], { type: 'complete_drawoff' })).toEqual({ ok: true });   // a duellist has read it
    t.clock.advance(60_000);                                        // the duel resolves
    expect(t.game().lastDuel).toMatchObject({ winnerId: t.pids[0] });
    expect(keys).toEqual([KEY]);
    expect(JSON.stringify(t.sent)).not.toContain(KEY);
    expect(JSON.stringify(t.store.events('DRAW', 0, 1e9))).not.toContain(KEY);
    expect(JSON.stringify(t.store.load('DRAW'))).not.toContain(KEY);
    t.press(HOST, { type: 'admin_end_game' });
    expect(t.game().phase).toBe('ended');
    expect(t.sent.filter((m) => m.t === 'critic').at(-1)).toMatchObject({ ready: false });
  });

  it('no key: the critic step ends in "no contest" at once, and the host picks the winner', async () => {
    const t = setup(spyCritics().source);
    const mg = intoDrawOff(t);
    await flush();
    expect(mg()).toMatchObject({ phase: 'results', winners: [], failed: 'no AI critic key' });
    t.clock.advance(60_000);
    expect(t.game().currentTurn?.duelGameOutcome?.status).toBe('no_contest');
    expect(t.game().lastDuel ?? null).toBeNull();
    expect(t.press(HOST, { type: 'duel_winner', id: t.pids[1] })).toEqual({ ok: true });
    expect(t.game().lastDuel).toMatchObject({ winnerId: t.pids[1] });
  });

  it("a refused key is reported without the key in the message", async () => {
    const t = setup(spyCritics({ badKey: true }).source);
    t.room.setCriticKey(KEY);
    await flush();
    const status = t.sent.filter((m) => m.t === 'critic').at(-1) as Extract<ServerMsg, { t: 'critic' }>;
    expect(status.ready).toBe(false);
    expect(status.error).toContain('***');
    expect(JSON.stringify(t.sent)).not.toContain(KEY);
  });

  it('no player name reaches the critic; the verdict on the screens carries the real names', async () => {
    // a critic that names both duellists (as the prompt asks it to name the winner)
    const { source, given } = spyCritics({ verdict: (winner, names) => `${winner} edges it! ${names.join(' and ')} both tried, but PLAYER A's lines were bolder.` });
    const t = setup(source);
    t.room.setCriticKey(KEY);
    await flush();
    const mg = intoDrawOff(t);
    await flush();
    expect(given.length).toBe(3);                                   // two drawings scored, one verdict
    const handed = JSON.stringify(given);
    for (const name of ['Ada', 'Bo', 'Cy']) expect(handed).not.toContain(name);
    expect(handed).toContain('Player A');
    expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]] });
    expect(mg().wittyVerdict).toBe("Ada edges it! Ada and Bo both tried, but Ada's lines were bolder.");
  });

  it('a duellist says no on their phone: no drawing is sent, nobody wins it, and the duel goes back to the room', async () => {
    const { source, given } = spyCritics();
    const t = setup(source);
    t.room.setCriticKey(KEY);
    await flush();
    expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
    t.room.debugWrite({ currentTurn: { phase: 'duel', challengerId: t.pids[0], defenderId: t.pids[1], pot: 2 } });
    t.clock.advance(10_000);
    expect((t.game().minigame as DrawOff).phase).toBe('consent');
    expect(t.press(t.pids[2], { type: 'drawoff_consent', ok: true }).ok).toBe(false);   // not a duellist
    expect(t.press(t.pids[1], { type: 'drawoff_consent', ok: false })).toEqual({ ok: true });
    t.clock.advance(60_000);
    await flush();
    expect(t.game().minigame ?? null).toBeNull();
    expect(t.game().currentTurn).toMatchObject({ phase: 'duel', drawOffDeclined: t.pids[1], duelGameOutcome: { status: 'no_contest' } });
    expect(given).toEqual([]);
    expect(t.game().lastDuel ?? null).toBeNull();
  });

  it('the critic changed after the duellists said yes (another company): nothing is sent, and the host picks', async () => {
    const { source, given } = spyCritics();
    const t = setup(source);
    t.room.setCriticKey(KEY);
    await flush();
    expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
    t.room.debugWrite({ currentTurn: { phase: 'duel', challengerId: t.pids[0], defenderId: t.pids[1], pot: 2 } });
    t.clock.advance(10_000);
    for (const p of [t.pids[0], t.pids[1]]) t.press(p, { type: 'drawoff_consent', ok: true });
    t.room.debugWrite({ 'settings/aiCriticBackend': 'gemini' });   // (they agreed to OpenAI)
    const mg = () => t.game().minigame as DrawOff;
    t.clock.advance(mg().promptRevealEndTime - t.clock.now());
    t.press(t.pids[0], { type: 'sketch', drawing: `data:image/jpeg;base64,${'A'.repeat(60)}` });
    t.press(t.pids[1], { type: 'sketch', drawing: `data:image/jpeg;base64,${'B'.repeat(10)}` });
    t.clock.advance(0);
    await flush();
    expect(mg()).toMatchObject({ phase: 'results', winners: [], failed: 'the AI critic changed after the duellists were asked' });
    expect(given).toEqual([]);
  });

  it('only the host is told about the critic', async () => {
    const t = setup(spyCritics().source);
    t.room.setCriticKey(KEY);
    await flush();
    const critics = t.sent.filter((m) => m.t === 'critic').length;
    expect(critics).toBeGreaterThan(0);
    // every critic message went to the host connection only (the host is the only one counted here)
    const t2 = setup(spyCritics().source);
    const phoneMsgs: ServerMsg[] = [];
    t2.room.attach({ viewer: { kind: 'phone', pid: t2.pids[0] }, send: (m) => phoneMsgs.push(m) });
    t2.room.setCriticKey(KEY);
    await flush();
    expect(phoneMsgs.some((m) => m.t === 'critic')).toBe(false);
  });
});

describe('AI Art Critic in a room: the other providers', () => {
  afterEach(() => vi.unstubAllGlobals());
  const slow = async () => { for (let i = 0; i < 40; i++) await new Promise((r) => setTimeout(r, 0)); };

  it("Claude judges through Anthropic's API: the host's key in its header only, the drawings as images, no name, the right winner", async () => {
    const KEY_ANT = 'sk-ant-api03-SECRET-abcdef';
    const calls: { url: string; headers: Record<string, string>; body: string }[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
      calls.push({ url, headers: init.headers as Record<string, string>, body: String(init.body ?? '') });
      if (url.endsWith('/models?limit=1')) return new Response('{"data":[]}', { status: 200 });
      const body = JSON.parse(String(init.body));
      const img = body.messages[0].content.find((b: { type: string }) => b.type === 'image');
      // the longer drawing (Ada's) scores higher; the verdict names "Player A"
      const text = img ? `DESCRIPTION: a doodle\nSCORE: ${img.source.data.length > 40 ? 90 : 20}\nCRITIQUE: Brave.` : 'Player A takes it with flair.';
      return new Response(JSON.stringify({ content: [{ type: 'text', text }], stop_reason: 'end_turn' }), { status: 200 });
    }));
    const t = setup(criticSource({}), { aiCriticBackend: 'anthropic' });
    t.room.setCriticKey(KEY_ANT);
    await slow();
    expect(t.sent.filter((m) => m.t === 'critic').at(-1)).toMatchObject({ ready: true, backend: 'anthropic' });
    const mg = intoDrawOff(t);
    expect(mg().sentTo).toBe('anthropic');
    await slow();
    expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]], wittyVerdict: 'Ada takes it with flair.' });
    const judged = calls.filter((c) => c.url === 'https://api.anthropic.com/v1/messages');
    expect(judged).toHaveLength(3);                                   // two drawings, one verdict
    for (const c of judged) {
      expect(c.headers['x-api-key']).toBe(KEY_ANT);
      expect(c.body).not.toContain(KEY_ANT);
      for (const name of ['Ada', 'Bo', 'Cy']) expect(c.body).not.toContain(name);
    }
    expect(calls.every((c) => c.url.startsWith('https://api.anthropic.com/v1/'))).toBe(true);
    expect(JSON.stringify(t.sent)).not.toContain(KEY_ANT);
    expect(JSON.stringify(t.store.events('DRAW', 0, 1e9))).not.toContain(KEY_ANT);
  });

  it("the operator's endpoint on this machine: the server says so in the room's settings, nobody is asked, and a request cannot claim it", async () => {
    const env = { JB_FAKE_CRITIC: '1', JB_CRITIC_COMPAT_URL: 'http://127.0.0.1:11434/v1', JB_CRITIC_COMPAT_MODEL: 'llava', JB_CRITIC_COMPAT_NAME: 'the house Ollama' };
    const t = setup(criticSource(env), { aiCriticBackend: 'custom' });
    expect(t.game().settings?.aiCriticCustom).toEqual({ name: 'the house Ollama', local: true });
    const mg = intoDrawOff(t, false);
    expect(mg().sentTo).toBeUndefined();
    await slow();
    expect(mg().phase).toBe('results');
    // nor can a request say it: a server without the endpoint, handed a claim that it is local, keeps no such claim
    const t2 = setup(criticSource({ JB_FAKE_CRITIC: '1' }), { aiCriticBackend: 'custom', aiCriticCustom: { name: 'x', local: true } });
    expect(t2.game().settings?.aiCriticCustom).toBeUndefined();
    expect(intoDrawOff(t2)().sentTo).toBe('custom');                // so the duellists are asked
  });

  it("the operator's endpoint changed under a room (a restart with another address): nothing is sent", async () => {
    const { source, given } = spyCritics();
    let local = true;                                               // what the server's environment says right now
    const t = setup({ ...source, offer: () => ({ custom: { name: "this server's AI", local } }), fallback: () => source.make('openai', 'k') }, { aiCriticBackend: 'custom' });
    expect(t.game().settings?.aiCriticCustom).toMatchObject({ local: true });
    local = false;                                                  // now it leaves the server, and nobody was asked
    const mg = intoDrawOff(t, false);
    await slow();
    expect(mg()).toMatchObject({ phase: 'results', winners: [], failed: 'the AI critic changed after the duellists were asked' });
    expect(given).toEqual([]);
  });
});
