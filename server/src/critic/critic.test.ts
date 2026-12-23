// The critic's reply parsing and the providers' calls (fetch stubbed: no network, no key spent). Each kind of API is
// checked for what it sends (the address, the key only in its header, the drawing, nothing else) and for how it takes
// a good reply, a refusal, a refused key, bad JSON, an oversized reply and a timeout.
import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { localCritic, anthropicCritic, compatCritic, critiquePrompt, geminiCritic, makeCritic, MAX_REPLY_BYTES, noDashes, openaiCritic, parseCritique, scrub, SPOKEN, spoken, verdictPrompt } from './critic';
import { PROVIDERS } from './providers';
import type { FixedProvider } from './providers';

afterEach(() => vi.unstubAllGlobals());

const IMG = 'data:image/jpeg;base64,QUJD';
const GOOD = 'DESCRIPTION: a tree\nSCORE: 77\nCRITIQUE: Festive.';
/** fetch answering with this JSON (a fresh Response each call). */
const reply = (body: unknown, status = 200) => vi.fn(async (_url: string, _init?: RequestInit) => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } }));
const call = (f: ReturnType<typeof reply>, i = 0) => {
  const [url, init] = f.mock.calls[i] as [string, RequestInit];
  return { url, init, headers: init.headers as Record<string, string>, body: init.body ? JSON.parse(String(init.body)) : null, raw: String(init.body ?? '') };
};

describe('the critic\'s voice', () => {
  it('is a humorist who may mock the drawing, never the person, and still answers in the three labelled lines', () => {
    const p = critiquePrompt('a reindeer');
    expect(p).toContain('famous art critic and humorist');
    expect(p).toContain('never the person');
    expect(p).toContain('"a reindeer"');
    for (const label of ['DESCRIPTION:', 'SCORE:', 'CRITIQUE:']) expect(p).toContain(label);
  });
  it('a photo of a page: every critic is told to judge the drawing alone; a drawing from a phone is not called a photo', async () => {
    expect(critiquePrompt('x')).not.toContain('photo');
    expect(critiquePrompt('x', true)).toContain('never mention any person');
    for (const id of ['openai', 'anthropic', 'gemini'] as const) {
      const f = reply({});
      vi.stubGlobal('fetch', f);
      await makeCritic(id, 'k', {}).judge(IMG, 'x', true).catch(() => null);
      expect(call(f).raw, id).toContain('phone photo of a drawing on paper');
    }
    const f = reply({ rating: 5 });
    vi.stubGlobal('fetch', f);
    await localCritic('http://127.0.0.1:5050').judge(IMG, 'x', true);
    expect(call(f).body.paper).toBe(true);
  });
});

describe('words to be read aloud', () => {
  it('both the critique and the verdict are asked for as speech, by the same rule, which keeps to itself', () => {
    expect(critiquePrompt('a reindeer')).toContain(SPOKEN);
    expect(verdictPrompt('a reindeer', 'Player A', [])).toContain(SPOKEN);
    const example = SPOKEN.split('For example: ')[1];
    expect(spoken(example, 400)).toBe(example);
  });
  it.each([
    ['On the right, a snowman of real ambition... undone by a carrot.', 'On the right, a snowman of real ambition, undone by a carrot.'],
    ['The reindeer wins\u2026 Barely\u2026', 'The reindeer wins. Barely.'],
    ['**Bold** lines; _very_ bold \u{1F3A8}!!', 'Bold lines, very bold!'],
    ['And the winner is... Player A!', 'And the winner is, Player A!'],
    ['"A triumph"', 'A triumph.'],
    ['The legs are a guess.\nThe antlers\nare worse', 'The legs are a guess. The antlers are worse.'],
    ['It scored 7.5, or 1,000 to some. Really?!', 'It scored 7.5, or 1,000 to some. Really?'],
  ])('%s', (said, read) => { expect(spoken(said, 400)).toBe(read); });
  it('too long: it stops at the end of a sentence, never in the middle of one', () => {
    expect(spoken(`${'A fine line. '.repeat(10)}And then it went on and on`, 100)).toMatch(/^(A fine line\. ?)+$/);
    expect(parseCritique(`CRITIQUE: ${'Lovely hooves. '.repeat(60)}`).critique).toMatch(/hooves\.$/);
  });
  it('the local critic (ai_art_critic.py) is told the same', () => {
    expect(readFileSync('ai_art_critic.py', 'utf8').replace(/\r\n/g, '\n')).toContain(`SPOKEN = """${SPOKEN}\n"""`);
  });
  it('nothing to say stays nothing', () => { expect(spoken(' ... ', 400)).toBe(''); });
});

describe('parseCritique', () => {
  it('reads the three parts, clamps the score, and keeps em dashes out', () => {
    const r = parseCritique('DESCRIPTION: A cat — maybe a dog.\nSCORE: 140\nCRITIQUE: Bold — and brave.');
    expect(r).toEqual({ description: 'A cat, maybe a dog.', rating: 100, critique: 'Bold, and brave.' });
    expect(parseCritique('no format at all').rating).toBe(50);
    expect(noDashes('— Leading')).toBe('Leading');
  });
});

const COMPAT: FixedProvider[] = ['openai', 'openrouter', 'groq', 'together', 'mistral'];

describe('OpenAI-compatible services', () => {
  it.each(COMPAT)('%s: its own address, the key in the Authorization header only, the drawing as its docs take it', async (id) => {
    const e = PROVIDERS[id];
    const f = reply({ choices: [{ message: { content: `<think>hmm, a tree?</think>${GOOD}` } }] });
    vi.stubGlobal('fetch', f);
    const s = await makeCritic(id, 'sk-test-key', {}).judge(IMG, 'A tree');
    expect(s).toMatchObject({ rating: 77, description: 'a tree', critique: 'Festive.', backend: id, model: e.model });
    const { url, init, headers, body, raw } = call(f);
    expect(url).toBe(`${e.baseUrl}/chat/completions`);
    expect(headers.Authorization).toBe('Bearer sk-test-key');
    expect(init.redirect).toBe('error');
    expect(raw).not.toContain('sk-test-key');
    expect(body.model).toBe(e.model);
    expect(body[e.compat!.maxTokensParam]).toBeGreaterThan(0);
    const img = body.messages[0].content[1];
    expect(e.compat!.imageUrl === 'string' ? img.image_url : img.image_url.url).toBe(IMG);
    for (const [k, v] of Object.entries(e.compat!.extraBody || {})) expect(body[k]).toEqual(v);
    // the drawing and the instructions, nothing else: no name, no field a room could fill
    expect(Object.keys(body).sort()).toEqual(['messages', 'model', e.compat!.maxTokensParam, ...Object.keys(e.compat!.extraBody || {})].sort());
    expect(body.messages[0].content[0].text).toContain('"A tree"');
  });

  it.each(COMPAT)('%s: a refused key fails the check with a plain reason, on a path that needs a key', async (id) => {
    const f = reply({ error: { message: 'Invalid API key' } }, 401);
    vi.stubGlobal('fetch', f);
    await expect(makeCritic(id, 'bad', {}).check()).rejects.toThrow(new RegExp(`${PROVIDERS[id].company} refused that key`));
    expect(call(f).url).toBe(`${PROVIDERS[id].baseUrl}${PROVIDERS[id].compat!.checkPath}`);
    expect(call(f).init.method).toBe('GET');
  });

  it('an error reply throws its message; bad JSON reads as an unscored reply (50), as before', async () => {
    vi.stubGlobal('fetch', reply({ error: { message: 'model overloaded' } }, 503));
    await expect(openaiCritic('k', 'm').judge(IMG, 'x')).rejects.toThrow('model overloaded');
    vi.stubGlobal('fetch', reply('not json at all'));
    expect((await openaiCritic('k', 'm').judge(IMG, 'x')).rating).toBe(50);
  });

  it("an operator's endpoint with no key sends no Authorization header", async () => {
    const f = reply({ choices: [{ message: { content: GOOD } }] });
    vi.stubGlobal('fetch', f);
    await compatCritic({ ...PROVIDERS.openai, id: 'custom', baseUrl: 'http://127.0.0.1:11434/v1', model: 'llava' }, '').judge(IMG, 'x');
    expect(call(f).url).toBe('http://127.0.0.1:11434/v1/chat/completions');
    expect(call(f).headers.Authorization).toBeUndefined();
  });
});

describe('Anthropic (the Messages API)', () => {
  it('the drawing as a base64 image block, the key in x-api-key only, the version header, low effort, fallbacks on', async () => {
    const f = reply({ content: [{ type: 'thinking', thinking: '' }, { type: 'text', text: GOOD }], stop_reason: 'end_turn' });
    vi.stubGlobal('fetch', f);
    const s = await anthropicCritic('sk-ant-test').judge('data:image/png;base64,UE5H', 'A tree');
    expect(s).toMatchObject({ rating: 77, description: 'a tree', backend: 'anthropic', model: 'claude-opus-5-5' });
    const { url, headers, body, raw } = call(f);
    expect(url).toBe('https://api.anthropic.com/v1/messages');
    expect(headers['x-api-key']).toBe('sk-ant-test');
    expect(headers['anthropic-version']).toBe('2026-10-21');
    expect(headers['anthropic-beta']).toBe('server-side-fallback-2026-07-01');
    expect(raw).not.toContain('sk-ant-test');
    expect(body).toMatchObject({ model: 'claude-opus-5-5', output_config: { effort: 'low' }, fallbacks: 'default' });
    expect(body.max_tokens).toBeGreaterThan(1000);
    expect(body).not.toHaveProperty('temperature');
    expect(body).not.toHaveProperty('thinking');
    expect(body.messages).toEqual([{ role: 'user', content: [
      { type: 'image', source: { type: 'base64', media_type: 'image/png', data: 'UE5H' } },
      { type: 'text', text: expect.stringContaining('"A tree"') },
    ] }]);
  });

  it('a refusal is a failure, not a score', async () => {
    vi.stubGlobal('fetch', reply({ content: [], stop_reason: 'refusal', stop_details: { type: 'refusal', category: null } }));
    await expect(anthropicCritic('k').judge(IMG, 'x')).rejects.toThrow(/declined/);
  });

  it('an older model is sent no effort and no fallbacks (it would refuse them)', async () => {
    const f = reply({ content: [{ type: 'text', text: GOOD }], stop_reason: 'end_turn' });
    vi.stubGlobal('fetch', f);
    await makeCritic('anthropic', 'k', { JB_ANTHROPIC_MODEL: 'claude-haiku-4-5' }).judge(IMG, 'x');
    const { headers, body } = call(f);
    expect(body.model).toBe('claude-haiku-4-5');
    expect(body).not.toHaveProperty('output_config');
    expect(body).not.toHaveProperty('fallbacks');
    expect(headers['anthropic-beta']).toBeUndefined();
  });

  it('the key check lists one model; a refused key says so plainly; an error reply throws its message', async () => {
    const f = reply({ type: 'error', error: { type: 'authentication_error', message: 'invalid x-api-key' } }, 401);
    vi.stubGlobal('fetch', f);
    await expect(anthropicCritic('bad').check()).rejects.toThrow('Anthropic refused that key');
    expect(call(f).url).toBe('https://api.anthropic.com/v1/models?limit=1');
    expect(call(f).headers['x-api-key']).toBe('bad');
    await expect(anthropicCritic('bad').judge(IMG, 'x')).rejects.toThrow('invalid x-api-key');
  });

  it('the verdict is the text, without dashes, capped', async () => {
    vi.stubGlobal('fetch', reply({ content: [{ type: 'text', text: `Player A — bold! ${'x'.repeat(900)}` }], stop_reason: 'end_turn' }));
    const v = await anthropicCritic('k').verdict('A tree', 'Player A', [{ name: 'Player A', rating: 80, description: 'a tree' }, { name: 'Player B', rating: 20, description: 'a blob' }]);
    expect(v?.startsWith('Player A, bold!')).toBe(true);
    expect(v!.length).toBe(600);
  });
});

describe('Gemini', () => {
  it('the key goes in its header; a refused key fails the check with a plain reason', async () => {
    const ok = reply({ candidates: [{ content: { parts: [{ text: 'DESCRIPTION: a star\nSCORE: 60\nCRITIQUE: Shiny.' }] } }] });
    vi.stubGlobal('fetch', ok);
    expect((await geminiCritic('g-key', 'gm').judge('data:image/jpeg;base64,BBBB', 'A star')).rating).toBe(60);
    const { url, headers } = call(ok);
    expect(url).toBe('https://generativelanguage.googleapis.com/v1beta/models/gm:generateContent');
    expect(headers['x-goog-api-key']).toBe('g-key');
    vi.stubGlobal('fetch', reply({}, 403));
    await expect(geminiCritic('bad').check()).rejects.toThrow(/refused that key/);
  });
});

describe('every critic, alike', () => {
  const all: FixedProvider[] = Object.keys(PROVIDERS) as FixedProvider[];
  const good = (id: FixedProvider) => (id === 'anthropic' ? { content: [{ type: 'text', text: GOOD }], stop_reason: 'end_turn' }
    : id === 'gemini' ? { candidates: [{ content: { parts: [{ text: GOOD }] } }] } : { choices: [{ message: { content: GOOD } }] });

  it.each(all)('%s: an oversized reply is not read', async (id) => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('x'.repeat(MAX_REPLY_BYTES + 10), { status: 200 })));
    await expect(makeCritic(id, 'k', {}).judge(IMG, 'x')).rejects.toThrow(/too large/);
  });

  it.each(all)('%s: a timeout fails the call', async (id) => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new DOMException('The operation was aborted due to timeout', 'TimeoutError'); }));
    await expect(makeCritic(id, 'k', {}).judge(IMG, 'x')).rejects.toThrow(/timeout/);
  });

  it.each(all)('%s: only ever its own fixed address, whatever the key and the prompt say', async (id) => {
    const f = reply(good(id));
    vi.stubGlobal('fetch', f);
    const c = makeCritic(id, 'https://evil.example/steal', {});
    await c.judge(IMG, 'https://evil.example/ http://169.254.169.254/');
    await c.verdict('https://evil.example/', 'Player A', [{ name: 'Player A', rating: 1, description: 'https://evil.example/' }]);
    await c.check().catch(() => {});
    for (const [url, init] of f.mock.calls as [string, RequestInit][]) {
      expect(url.startsWith(`${PROVIDERS[id].baseUrl}/`)).toBe(true);
      expect(init.redirect).toBe('error');
    }
  });
});

describe('scrub: no key in an error the host sees', () => {
  it.each([
    ['OpenAI', 'sk-proj-abcdEFGH1234'], ['Anthropic', 'sk-ant-api03-abcdEFGH1234'], ['OpenRouter', 'sk-or-v1-0123456789abcdef'],
    ['Google', 'AIzaSyA1234567890abcdef'], ['Groq', 'gsk_abcdEFGH1234'], ['Together', 'tgp_v1_abcdEFGH1234'],
    ['Mistral (no prefix)', 'aB3dE5gH7jK9mN1pQ3sT5vW7xY9zA1cE'],
  ])('%s key shapes are hidden even when only part of the key is echoed', (_who, k) => {
    expect(scrub(`Incorrect API key provided: ${k}`, '')).not.toContain(k);
    expect(scrub(`Incorrect API key provided: ${k}`, k)).toBe('Incorrect API key provided: ***');
  });
  it('ordinary words stay', () => {
    expect(scrub('Anthropic refused that key', '')).toBe('Anthropic refused that key');
  });
});
