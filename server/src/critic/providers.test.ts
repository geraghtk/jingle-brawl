// The critics' addresses: a fixed list of https hosts, named as the screens name them, and the operator's own endpoint
// read from the environment (refused at startup when it is wrong). No room can add an address.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { CRITIC_IDS, CRITICS } from '../../../web/src/core/critics';
import { sanitizeSettings } from '../../../web/src/core/settings';
import { makeCritic } from './critic';
import { operatorCritic, PROVIDERS } from './providers';
import { criticSource } from './source';

afterEach(() => vi.unstubAllGlobals());

const HOSTS: Record<string, string> = {
  anthropic: 'api.anthropic.com', openai: 'api.openai.com', gemini: 'generativelanguage.googleapis.com', openrouter: 'openrouter.ai',
  groq: 'api.groq.com', together: 'api.together.ai', mistral: 'api.mistral.ai',
};

describe('the fixed providers', () => {
  it('every one is https on the host its company runs, and every company critic on the screens has one', () => {
    expect(Object.keys(PROVIDERS).sort()).toEqual(CRITIC_IDS.filter((id) => id !== 'local' && id !== 'custom').sort());
    for (const [id, e] of Object.entries(PROVIDERS)) {
      const u = new URL(e.baseUrl);
      expect(u.protocol, id).toBe('https:');
      expect(u.hostname, id).toBe(HOSTS[id]);
      expect(u.search + u.hash, id).toBe('');
    }
  });

  it('names each company as the screens do (one list, in core), with its own key and model variables', () => {
    for (const [id, e] of Object.entries(PROVIDERS)) {
      expect(e.company).toBe(CRITICS[id as keyof typeof CRITICS].company);
      expect(e.kind).toBe(CRITICS[id as keyof typeof CRITICS].kind);
      expect(e.keyEnv).toMatch(/^JB_[A-Z]+_KEY$/);
      expect(e.model.length).toBeGreaterThan(0);
    }
    const keys = Object.values(PROVIDERS).map((e) => e.keyEnv);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it('a room picks an id, never an address: an unknown id is no critic, and the operator endpoint is not made from a key', () => {
    expect(sanitizeSettings({ aiCriticBackend: 'https://evil.example/v1' }).aiCriticBackend).toBeUndefined();
    expect(() => makeCritic('custom', 'http://evil.example/v1')).toThrow();
    expect(() => makeCritic('local', 'http://evil.example/')).toThrow();
  });
});

describe("the operator's own endpoint (JB_CRITIC_COMPAT_*)", () => {
  it('is off unless its address is set', () => {
    expect(operatorCritic({})).toBeNull();
  });

  it.each([
    ['ftp://127.0.0.1/v1', /http:\/\/ or https:\/\//],
    ['not a url', /not a web address/],
    ['http://user:pw@127.0.0.1/v1', /user name or password/],
    ['http://127.0.0.1/v1?x=1', /base address only/],
  ])('refuses %s with what to fix', (url, why) => {
    expect(() => operatorCritic({ JB_CRITIC_COMPAT_URL: url, JB_CRITIC_COMPAT_MODEL: 'llava' })).toThrow(why);
  });

  it('needs a model', () => {
    expect(() => operatorCritic({ JB_CRITIC_COMPAT_URL: 'http://127.0.0.1:11434/v1' })).toThrow(/JB_CRITIC_COMPAT_MODEL/);
  });

  it.each([
    ['http://localhost:11434/v1', true], ['http://127.0.0.1:1234/v1', true], ['http://[::1]:11434/v1', true],
    ['http://192.168.1.20:11434/v1', false], ['https://gateway.example.com/v1', false],
  ])('%s is on this machine: %s', (url, local) => {
    const o = operatorCritic({ JB_CRITIC_COMPAT_URL: url, JB_CRITIC_COMPAT_MODEL: 'llava' })!;
    expect(o.local).toBe(local);
    expect(o.name).toBe("this server's AI");
    expect(o.entry.baseUrl.endsWith('/v1')).toBe(true);
  });

  it('takes its name and key from the environment; the source offers it, and judges with it', async () => {
    const env = { JB_CRITIC_COMPAT_URL: 'https://gateway.example.com/v1/', JB_CRITIC_COMPAT_MODEL: 'vision-1', JB_CRITIC_COMPAT_KEY: 'op-key', JB_CRITIC_COMPAT_NAME: 'Our gateway' };
    const src = criticSource(env);
    expect(src.offer?.()).toEqual({ custom: { name: 'Our gateway', local: false } });
    const f = vi.fn(async () => new Response(JSON.stringify({ choices: [{ message: { content: 'SCORE: 70' } }] })));
    vi.stubGlobal('fetch', f);
    const c = src.fallback('custom')!;
    expect((await c.judge('data:image/jpeg;base64,QQ', 'x')).rating).toBe(70);
    const [url, init] = f.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('https://gateway.example.com/v1/chat/completions');
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer op-key');
  });

  it('a wrong address stops the source being made (the server refuses to start)', () => {
    expect(() => criticSource({ JB_CRITIC_COMPAT_URL: 'file:///etc/passwd', JB_CRITIC_COMPAT_MODEL: 'x' })).toThrow();
  });

  it('without it, nothing extra is offered and custom has no critic', () => {
    const src = criticSource({});
    expect(src.offer?.()).toEqual({});
    expect(src.fallback('custom')).toBeNull();
  });
});

describe('server default keys', () => {
  it.each(Object.entries(PROVIDERS))('%s: its own variable gives rooms a default critic', (id, e) => {
    expect(criticSource({}).fallback(id as keyof typeof PROVIDERS)).toBeNull();
    expect(criticSource({ [e.keyEnv]: 'k' }).fallback(id as keyof typeof PROVIDERS)?.backend).toBe(id);
  });
  it('the fake critic (JB_FAKE_CRITIC=1) still answers for every provider', () => {
    const src = criticSource({ JB_FAKE_CRITIC: '1' });
    for (const id of CRITIC_IDS) expect(src.fallback(id)?.backend).toBe('fake');
  });
});
