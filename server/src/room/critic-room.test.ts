// AI Art Critic in a room: the host's own key goes to the room's memory only, judges the duel, and
// is forgotten when the game ends. It never reaches the log, the store, or any screen.
import { VOICE_WAIT_MS } from '../../../web/src/core/criticVoice';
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

  describe('the judge and the voice, changed from the console', () => {
    it("another company's critic never gets the first one's key, and the voice changes with the key kept", async () => {
      const made: [string, string][] = [], spoken: [string, string][] = [];
      const { source } = spyCritics();
      const make = source.make;
      source.make = (p, k) => { made.push([p, k]); return make(p, k); };
      source.speaker = (voice, key) => { spoken.push([voice, key]); return { check: async () => {}, say: async () => ({ audio: Buffer.from('s'), type: 'audio/mpeg' }) }; };
      const t = setup(source);
      t.room.setCriticKey(KEY);
      await flush();
      expect(t.game().criticGiven).toBe(true);
      expect(t.press(t.pids[0], { type: 'critic_setup', judge: 'gemini' })).toMatchObject({ ok: false });
      const said = t.sent.length;
      expect(t.press(HOST, { type: 'critic_setup', judge: 'gemini' })).toEqual({ ok: true });
      // the console hears the new critic's name before it hears there is no key, so it does not send the old one
      const after = t.sent.slice(said).map((m) => m.t);
      expect(after.indexOf('critic')).toBeGreaterThan(after.indexOf('state') === -1 ? after.indexOf('patch') : after.indexOf('state'));
      expect(t.sent.filter((m) => m.t === 'critic').at(-1)).toEqual({ t: 'critic', ready: false });
      expect(t.game().criticGiven ?? null).toBeNull();
      expect(made).toEqual([['openai', KEY]]);
      t.press(HOST, { type: 'critic_setup', voice: 'zara' });
      t.room.setVoiceKey('xi-k');
      t.press(HOST, { type: 'critic_setup', voice: 'giles' });
      await flush();
      expect(spoken).toEqual([['zara', 'xi-k'], ['giles', 'xi-k']]);
      expect(t.sent.filter((m) => m.t === 'voice').at(-1)).toEqual({ t: 'voice', ready: true, given: true });
      t.press(HOST, { type: 'critic_setup', voice: 'text' });
      expect(t.sent.filter((m) => m.t === 'voice').at(-1)).toEqual({ t: 'voice', ready: false, given: false });
      t.press(HOST, { type: 'critic_setup', voice: 'zara' });                // (forgotten with the tick)
      expect(spoken).toHaveLength(2);
      expect(JSON.stringify([t.sent, t.store.events('DRAW', 0, 1e9)])).not.toContain('xi-k');
    });

    it('the Game Lab tests the critic with nothing at stake: judged, kept up, and back to the lobby', async () => {
      const t = setup(spyCritics().source, { duelAppGames: [] });
      t.room.setCriticKey(KEY);
      await flush();
      expect(t.press(HOST, { type: 'lab_start', gameId: 'draw_off', players: t.pids, duelists: [t.pids[1], t.pids[2]], draw: 'phone' })).toEqual({ ok: true });
      const mg = () => t.game().minigame as DrawOff;
      expect(mg()).toMatchObject({ phase: 'consent', participants: [t.pids[1], t.pids[2]] });
      for (const p of [t.pids[1], t.pids[2]]) expect(t.press(p, { type: 'drawoff_consent', ok: true })).toEqual({ ok: true });
      t.clock.advance(mg().promptRevealEndTime - t.clock.now());
      t.press(t.pids[1], { type: 'sketch', drawing: `data:image/jpeg;base64,${'A'.repeat(60)}` });
      t.press(t.pids[2], { type: 'sketch', drawing: `data:image/jpeg;base64,${'B'.repeat(10)}` });
      t.clock.advance(0);
      await flush();
      expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[1]] });
      expect(t.press(t.pids[1], { type: 'complete_drawoff' })).toMatchObject({ ok: false });
      t.clock.advance(10 * 60_000);
      expect(mg().phase).toBe('results');                                     // (nobody is moved on from it)
      expect(t.press(HOST, { type: 'lab_end' })).toEqual({ ok: true });
      expect(t.game()).toMatchObject({ phase: 'lobby' });
      expect(t.game().currentTurn ?? null).toBeNull();
      expect(t.game().lastDuel ?? null).toBeNull();
    });
  });

  describe('the review read aloud', () => {
    const VOICE_KEY = 'xi-SECRET-voice-key';
    function voiced(opts: { fail?: string } = {}) {
      const { source } = spyCritics({ verdict: (winner) => `${winner} edges it!` });
      const said: string[] = [];
      source.speaker = () => ({ check: async () => {}, say: async (text) => { said.push(text); if (opts.fail) throw new Error(opts.fail); return { audio: Buffer.from('snd'), type: 'audio/mpeg' }; } });
      return { source, said, t: setup(source, { criticVoice: 'hale' }) };
    }
    const lastVoice = (t: ReturnType<typeof setup>) => t.sent.filter((m) => m.t === 'voice').at(-1);

    it('is made once, played by the shared screen, replayed and stopped by the host, and names nobody', async () => {
      const { t, said } = voiced();
      t.room.setCriticKey(KEY); t.room.setVoiceKey(VOICE_KEY);
      await flush();
      expect(lastVoice(t)).toEqual({ t: 'voice', ready: true, given: true });
      const mg = intoDrawOff(t);
      await flush();
      expect(said).toHaveLength(1);
      expect(said[0]).toContain('The artist on the left edges it!');
      expect(said[0]).not.toMatch(/Ada|Bo\b|Player/);
      const id = mg().voice!.id!;
      expect(mg().voice).toMatchObject({ state: 'ready' });
      expect(t.room.reviewSound(id)?.audio.toString()).toBe('snd');
      expect(t.room.reviewSound('guess')).toBeNull();
      const phone: ServerMsg[] = [];
      t.room.attach({ viewer: { kind: 'phone', pid: t.pids[0] }, send: (m) => phone.push(m) });
      expect(JSON.stringify(phone)).not.toContain(id);
      expect(t.press(HOST, { type: 'review_voice', on: false })).toEqual({ ok: true });
      expect(mg().voice?.stopped).toBe(true);
      expect(t.press(HOST, { type: 'review_voice', on: true })).toEqual({ ok: true });
      expect(mg().voice?.stopped ?? null).toBeNull();
      expect(t.press(t.pids[0], { type: 'review_voice', on: true })).toMatchObject({ ok: false });
      expect(said).toHaveLength(1);                                 // (a replay costs nothing)
      t.press(HOST, { type: 'complete_drawoff' });
      expect(t.room.reviewSound(id)).toBeNull();
      expect(JSON.stringify([t.sent, t.store.events('DRAW', 0, 1e9), t.store.load('DRAW')])).not.toContain(VOICE_KEY);
      t.press(HOST, { type: 'admin_end_game' });
      expect(lastVoice(t)).toMatchObject({ given: false });
    });

    /** A voice that answers when the test says so. */
    function slow() {
      const x = voiced();
      const answer: (() => void)[] = [];
      x.source.speaker = () => ({ check: async () => {}, say: () => new Promise((r) => { answer.push(() => r({ audio: Buffer.from(`snd${answer.length}`), type: 'audio/mpeg' })); }) });
      return { t: x.t, answer };
    }

    it('nothing of the verdict is on any screen until the voice is ready to say it', async () => {
      const { t, answer } = slow();
      t.room.setCriticKey(KEY); t.room.setVoiceKey(VOICE_KEY);
      await flush();
      const mg = intoDrawOff(t);
      await flush();
      expect(answer).toHaveLength(1);                               // (judged, and being spoken)
      t.clock.advance(20_000);
      await flush();
      expect(mg().phase).toBe('judging');
      expect(mg().scores ?? mg().winners ?? mg().wittyVerdict ?? null).toBeNull();
      expect(JSON.stringify(t.sent)).not.toContain('edges it');
      answer[0]();
      await flush();
      expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]], voice: { state: 'ready', at: t.clock.now() } });
      expect(t.room.reviewSound(mg().voice!.id!)).not.toBeNull();
      t.clock.advance(60_000);                                      // (the wait it did not need changes nothing)
      await flush();
      expect(mg().voice?.state).toBe('ready');
    });

    it('a voice that takes too long does not hold up the party: the review goes up, and the voice starts when it comes', async () => {
      const { t, answer } = slow();
      t.room.setCriticKey(KEY); t.room.setVoiceKey(VOICE_KEY);
      await flush();
      const mg = intoDrawOff(t);
      await flush();
      t.clock.advance(VOICE_WAIT_MS);
      await flush();
      expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]], voice: { state: 'making' } });
      answer[0]();
      await flush();
      expect(mg().voice).toMatchObject({ state: 'ready' });
      expect(t.room.reviewSound(mg().voice!.id!)).not.toBeNull();
    });

    it('a reading that comes when its review is gone is dropped', async () => {
      const { t, answer } = slow();
      t.room.setCriticKey(KEY); t.room.setVoiceKey(VOICE_KEY);
      await flush();
      const mg = intoDrawOff(t);
      await flush();
      t.clock.advance(VOICE_WAIT_MS);
      await flush();
      expect(mg().phase).toBe('results');
      expect(t.press(HOST, { type: 'complete_drawoff' })).toEqual({ ok: true });
      const seq = t.sent.length;
      answer[0]();
      await flush();
      expect(t.game().minigame ?? null).toBeNull();
      expect(t.sent).toHaveLength(seq);
    });

    it('a voice that fails leaves the words on the screen, and the host is told why', async () => {
      const { t } = voiced({ fail: 'out of credits' });
      t.room.setCriticKey(KEY); t.room.setVoiceKey(VOICE_KEY);
      await flush();
      const mg = intoDrawOff(t);
      await flush();
      expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]], voice: { state: 'failed' } });
      expect(lastVoice(t)).toMatchObject({ error: 'out of credits' });
    });

    it('with no ElevenLabs key a player reads it', async () => {
      const { t, said } = voiced();
      t.room.setCriticKey(KEY);
      await flush();
      const mg = intoDrawOff(t);
      await flush();
      expect(mg().phase).toBe('results');
      expect(mg().voice ?? null).toBeNull();
      expect(said).toHaveLength(0);
    });
  });

  describe('a critic that stops working', () => {
    /** A critic that can be broken and mended between calls. */
    function moody() {
      const s = { check: '', judge: '', checks: 0, judged: 0 };
      const source: CriticSource = { fallback: () => null, make: (_p, key) => ({
        backend: 'openai',
        async check() { s.checks++; if (key === 'sk-bad' || s.check) throw new Error(s.check || `refused ${key}`); },
        async judge(image) { s.judged++; if (s.judge && key !== 'sk-new') throw new Error(s.judge); return { rating: image.length % 101, description: 'd', critique: 'c', backend: 'openai', model: 'm' }; },
        async verdict(_p2, w) { return `${w} wins!`; },
      }) };
      return { s, source };
    }
    const status = (t: ReturnType<typeof setup>) => t.sent.filter((m) => m.t === 'critic').at(-1);
    async function stuck() {
      const { s, source } = moody();
      const t = setup(source);
      t.room.setCriticKey(KEY);
      await flush();
      s.judge = `credit balance too low for ${KEY}`;
      const mg = intoDrawOff(t);
      await flush();
      expect(mg()).toMatchObject({ phase: 'stuck', trouble: expect.stringContaining('credit balance too low') });
      return { s, t, mg };
    }

    it('keeps the drawings and says why to the host alone; a new key judges the same drawings', async () => {
      const { t, mg } = await stuck();
      const kept = { ...mg().submissions };
      expect(Object.keys(kept)).toHaveLength(2);
      expect(status(t)).toMatchObject({ ready: false, error: expect.stringContaining('credit balance') });
      expect(JSON.stringify(t.sent)).not.toContain(KEY);
      const other: ServerMsg[] = [];
      t.room.attach({ viewer: { kind: 'tv' }, send: (m) => other.push(m) });
      t.room.attach({ viewer: { kind: 'phone', pid: t.pids[0] }, send: (m) => other.push(m) });
      expect(JSON.stringify(other)).toContain('stuck');
      expect(JSON.stringify(other)).not.toContain('credit balance');
      t.room.setCriticKey('sk-bad');                                // a refused one changes nothing
      await flush();
      expect(mg().phase).toBe('stuck');
      expect(status(t)).toMatchObject({ ready: false, error: expect.not.stringContaining('sk-bad') });
      t.room.setCriticKey('sk-new');
      await flush();
      expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]], submissions: kept });
      expect(mg().trouble ?? null).toBeNull();
      expect(status(t)).toMatchObject({ ready: true });
    });

    it('try again: still down, it waits again; back up, it judges', async () => {
      const { s, t, mg } = await stuck();
      expect(t.press(t.pids[0], { type: 'drawoff_again' })).toMatchObject({ ok: false });   // (the host's button)
      expect(t.press(HOST, { type: 'drawoff_again' })).toEqual({ ok: true });
      await flush();
      expect(mg()).toMatchObject({ phase: 'stuck', tries: 1 });
      s.judge = '';
      expect(t.press(HOST, { type: 'drawoff_again' })).toEqual({ ok: true });
      await flush();
      expect(mg()).toMatchObject({ phase: 'results', winners: [t.pids[0]] });
      expect(status(t)).toMatchObject({ ready: true });
    });

    it('the host can pick instead, and does when nobody touches it for three minutes', async () => {
      const a = await stuck();
      expect(a.t.press(HOST, { type: 'drawoff_pick' })).toEqual({ ok: true });
      expect(a.t.game().currentTurn?.duelGameOutcome?.status).toBe('no_contest');
      expect(a.t.press(HOST, { type: 'duel_winner', id: a.t.pids[1] })).toEqual({ ok: true });
      const b = await stuck();
      b.t.clock.advance(170_000);
      expect(b.mg().phase).toBe('stuck');
      b.t.room.setCriticKey('sk-bad');                              // (typing a key buys as long again)
      await flush();
      b.t.clock.advance(170_000);
      expect(b.mg().phase).toBe('stuck');
      b.t.clock.advance(20_000);
      expect(b.t.game().currentTurn?.duelGameOutcome?.status).toBe('no_contest');
    });

    it('the key is checked as the duel begins, so the host hears of a dead one while they draw, and can mend it unseen', async () => {
      const { s, source } = moody();
      const t = setup(source);
      t.room.setCriticKey(KEY);
      await flush();
      expect(t.press(HOST, { type: 'start' })).toEqual({ ok: true });
      s.check = 'OpenAI refused that key';
      t.room.debugWrite({ currentTurn: { phase: 'duel', challengerId: t.pids[0], defenderId: t.pids[1], pot: 2 } });
      t.clock.advance(10_000);
      await flush();
      expect((t.game().minigame as DrawOff).phase).toBe('consent');
      expect(status(t)).toMatchObject({ ready: false, error: 'OpenAI refused that key' });
      expect(s.checks).toBe(2);                                     // (once when given, once for the duel)
      s.check = '';
      t.room.setCriticKey('sk-new');
      await flush();
      expect(status(t)).toMatchObject({ ready: true });
      expect((t.game().minigame as DrawOff).phase).toBe('consent');
    });

    it('a key that worked and was lost (a restart) waits for the host; one they told the room to forget does not', async () => {
      for (const forgotten of [false, true]) {
        const { source } = moody();
        const t = setup(source);
        t.room.setCriticKey(KEY);
        await flush();
        if (forgotten) t.room.setCriticKey(null);
        else (t.room as unknown as { critic: null }).critic = null;
        const mg = intoDrawOff(t);
        await flush();
        expect(mg().phase).toBe(forgotten ? 'results' : 'stuck');
      }
    });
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
