// The judge of an AI Art Critic duel, called by the room server. Each room brings its own
// key (BYO): it is handed in here and never stored. One adapter per kind of API (providers.ts lists who is
// behind each): Anthropic's Messages API, Gemini, the OpenAI-style chat completions that OpenAI, OpenRouter,
// Groq, Together AI, Mistral AI and an operator's own endpoint speak, the local critic (ai_art_critic.py,
// Ollama) and a fake one for tests. The winner is always the higher score; the witty verdict is flavour and
// can't overrule it.
import type { CriticId } from '../../../web/src/core/critics';
import { isFixedProvider, PROVIDERS, withModel } from './providers';
import type { ProviderEntry } from './providers';

export interface Score { rating: number; description: string; critique: string; backend: string; model: string }
export interface Critic {
  readonly backend: string;
  /** Throws if the key (or the local critic) doesn't work: called once when the key is given. */
  check(): Promise<void>;
  judge(image: string, prompt: string): Promise<Score>;
  /** A witty line about the two drawings, naming the winner already decided (null if it can't). */
  verdict(prompt: string, winner: string, entries: { name: string; rating: number; description: string }[]): Promise<string | null>;
}
export type Provider = CriticId;

const TIMEOUT_MS = 45_000;
/** A judging reply is a few hundred words: anything far bigger is not a reply to read. */
export const MAX_REPLY_BYTES = 512 * 1024;
export const critiquePrompt = (word: string) => `You are a famous art critic and humorist, judging a drawing game at a white elephant gift exchange.
Look at this drawing. It may be a quick sketch on a phone.

1. Describe in detail what you see: shapes, objects, figures, colors, composition. What does the drawing depict?
2. The intended subject was: "${word.slice(0, 200)}". Rate how well the drawing matches this from 0-100.
3. Give a one-sentence critique of at most 30 words. Be funny, and feel free to mock the drawing, especially if it looks like something a young child would create. Tease the drawing, never the person.

Do not use em dashes; use commas, colons or full stops instead.

Format your response EXACTLY as:
DESCRIPTION: [your detailed description]
SCORE: [number 0-100]
CRITIQUE: [one sentence]`;

const verdictPrompt = (word: string, winner: string, entries: { name: string; rating: number; description: string }[]) =>
  `You are a famous art critic and humorist judging a two-person drawing duel at a white elephant gift exchange. The prompt was "${word.slice(0, 200)}".
${entries.map((e) => `${e.name} (score ${e.rating}/100): ${e.description.slice(0, 400)}`).join('\n')}
The winner is ${winner}. In at most three sentences and 60 words, build a little tension, announce ${winner} as the winner with dramatic flair, and say why they won.
Be funny and tease both drawings, never the people. Do not use em dashes.`;

/** No em dashes in anything players see (models use them anyway). */
const EM = String.fromCharCode(0x2014), EN = String.fromCharCode(0x2013); // (not literal: copy.test checks this file)
export const noDashes = (text: string) => text
  .replace(new RegExp(`(^|\\n)[ \\t]*[${EM}${EN}][ \\t]*`, 'g'), '$1')
  .replace(new RegExp(`[ \\t]*${EM}[ \\t]*|[ \\t]+${EN}[ \\t]+`, 'g'), ', ')
  .replace(/,\s*([,.!?;:])/g, '$1');

/** The DESCRIPTION / SCORE / CRITIQUE reply. */
export function parseCritique(text: string): Omit<Score, 'backend' | 'model'> {
  const description = noDashes((text.match(/DESCRIPTION:\s*([\s\S]+?)(?=SCORE:|$)/)?.[1] || '').trim()).slice(0, 1000);
  const score = text.match(/SCORE:\s*(\d{1,3})/i);
  const rating = score ? Math.min(100, Math.max(0, parseInt(score[1], 10))) : 50;
  const critique = noDashes((text.match(/CRITIQUE:\s*([\s\S]+)/)?.[1] || text).trim()).slice(0, 400);
  return { description, rating, critique };
}

const split = (dataUrl: string) => {
  const m = /^data:(image\/[a-z]+);base64,(.+)$/.exec(dataUrl);
  if (!m) throw new Error('not an image');
  return { mime: m[1], data: m[2] };
};

/** A reply's body as JSON, read no further than MAX_REPLY_BYTES ({} when it is not JSON). */
export async function readCapped(res: Response): Promise<unknown> {
  if (Number(res.headers?.get('content-length')) > MAX_REPLY_BYTES) { await res.body?.cancel().catch(() => {}); throw new Error('the reply was too large'); }
  let text = '';
  const reader = res.body?.getReader();
  if (reader) {
    const dec = new TextDecoder();
    let size = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > MAX_REPLY_BYTES) { await reader.cancel().catch(() => {}); throw new Error('the reply was too large'); }
      text += dec.decode(value, { stream: true });
    }
    text += dec.decode();
  }
  try { return JSON.parse(text); } catch { return {}; }
}

/** One request to a provider: a timeout, no redirects (the request stays on the host it was sent to), a capped reply.
 *  A refusal's message is the provider's own; the room scrubs any key from it before anyone sees it. */
async function request(url: string, init: { method?: 'GET' | 'POST'; headers: Record<string, string>; body?: unknown }): Promise<{ ok: boolean; status: number; data: unknown }> {
  const res = await fetch(url, {
    method: init.method || 'POST', redirect: 'error', signal: AbortSignal.timeout(TIMEOUT_MS),
    headers: init.body === undefined ? init.headers : { 'Content-Type': 'application/json', ...init.headers },
    ...(init.body === undefined ? {} : { body: JSON.stringify(init.body) }),
  });
  if (init.method === 'GET') { await res.body?.cancel().catch(() => {}); return { ok: res.ok, status: res.status, data: null }; }
  return { ok: res.ok, status: res.status, data: await readCapped(res) };
}

async function post(url: string, headers: Record<string, string>, body: unknown): Promise<unknown> {
  const { ok, status, data } = await request(url, { headers, body });
  if (!ok) {
    const err = (data as { error?: { message?: unknown } | string } | null)?.error;
    const msg = typeof err === 'string' ? err : typeof err?.message === 'string' ? err.message : `HTTP ${status}`;
    throw new Error(msg.slice(0, 300));
  }
  return data;
}

/** Fails the key check with a plain reason: refused (401/403, and 400 for Google), or the status. */
async function checkKey(url: string, headers: Record<string, string>, company: string, refused = [401, 403]): Promise<void> {
  const { ok, status } = await request(url, { method: 'GET', headers });
  if (!ok) throw new Error(refused.includes(status) ? `${company} refused that key` : `${company}: ${status}`);
}

/** A thinking model's reasoning, when a service leaves it in the reply. */
const withoutThinking = (text: string) => text.replace(/<think>[\s\S]*?<\/think>/gi, '').trim();

/** The OpenAI-style chat completions API: OpenAI, OpenRouter, Groq, Together AI, Mistral AI, an operator's endpoint.
 *  What differs between them is in the entry (providers.ts), never in a room's request. */
export function compatCritic(e: ProviderEntry, key: string): Critic {
  const c = e.compat;
  if (!c) throw new Error(`${e.id} is not an OpenAI-compatible service`);
  const auth: Record<string, string> = key ? { Authorization: `Bearer ${key}` } : {};
  const ask = async (content: unknown[]) => {
    const r = await post(`${e.baseUrl}/chat/completions`, auth, { model: e.model, messages: [{ role: 'user', content }], [c.maxTokensParam]: 2000, ...(c.extraBody || {}) }) as
      { choices?: { message?: { content?: unknown } }[] };
    const said = r.choices?.[0]?.message?.content;
    return withoutThinking(typeof said === 'string' ? said : '');
  };
  return {
    backend: e.id,
    async check() { await checkKey(`${e.baseUrl}${c.checkPath}`, auth, e.company); },
    async judge(image, prompt) {
      split(image);                                          // (only ever a drawing)
      const img = c.imageUrl === 'string' ? { type: 'image_url', image_url: image } : { type: 'image_url', image_url: { url: image } };
      const text = await ask([{ type: 'text', text: critiquePrompt(prompt) }, img]);
      return { ...parseCritique(text), backend: e.id, model: e.model };
    },
    async verdict(prompt, winner, entries) {
      return noDashes(await ask([{ type: 'text', text: verdictPrompt(prompt, winner, entries) }])).slice(0, 600) || null;
    },
  };
}

export const openaiCritic = (key: string, model = withModel(PROVIDERS.openai).model): Critic => compatCritic({ ...PROVIDERS.openai, model }, key);

/** The API version every request names (the Messages API's required header). */
export const ANTHROPIC_VERSION = '2026-10-21';
/** Models that take server-side fallbacks: a classifier's refusal is answered by another model in the same call. */
const TAKES_FALLBACKS = /^claude-(opus-5(-5)?|sonnet-5-5|fable-5-[12])$/;
/** Models that take an effort level. */
const TAKES_EFFORT = /^claude-(opus|sonnet|haiku|fable|mythos)-5/;

/** Anthropic's Messages API: the drawing as a base64 image block, then the same instructions as every critic. */
export function anthropicCritic(key: string, model = withModel(PROVIDERS.anthropic).model, e: ProviderEntry = PROVIDERS.anthropic): Critic {
  const fallbacks = TAKES_FALLBACKS.test(model);
  const headers: Record<string, string> = { 'x-api-key': key, 'anthropic-version': ANTHROPIC_VERSION,
    ...(fallbacks ? { 'anthropic-beta': 'server-side-fallback-2026-07-01' } : {}) };
  const ask = async (content: unknown[]) => {
    // a short task: low effort (thinking is always on for the current models), with room to think before the reply
    const r = await post(`${e.baseUrl}/messages`, headers, {
      model, max_tokens: 8000, messages: [{ role: 'user', content }],
      ...(TAKES_EFFORT.test(model) ? { output_config: { effort: 'low' } } : {}),
      ...(fallbacks ? { fallbacks: 'default' } : {}),
    }) as { content?: { type?: string; text?: unknown }[]; stop_reason?: string };
    if (r.stop_reason === 'refusal') throw new Error('Anthropic declined to judge this drawing');
    return (r.content || []).filter((b) => b.type === 'text' && typeof b.text === 'string').map((b) => b.text as string).join('');
  };
  return {
    backend: 'anthropic',
    async check() { await checkKey(`${e.baseUrl}/models?limit=1`, { 'x-api-key': key, 'anthropic-version': ANTHROPIC_VERSION }, 'Anthropic'); },
    async judge(image, prompt) {
      const { mime, data } = split(image);
      const text = await ask([{ type: 'image', source: { type: 'base64', media_type: mime, data } }, { type: 'text', text: critiquePrompt(prompt) }]);
      return { ...parseCritique(text), backend: 'anthropic', model };
    },
    async verdict(prompt, winner, entries) {
      return noDashes(await ask([{ type: 'text', text: verdictPrompt(prompt, winner, entries) }])).slice(0, 600) || null;
    },
  };
}

export function geminiCritic(key: string, model = withModel(PROVIDERS.gemini).model): Critic {
  const base = PROVIDERS.gemini.baseUrl;
  const auth = { 'x-goog-api-key': key };
  const ask = async (parts: unknown[]) => {
    const r = await post(`${base}/models/${encodeURIComponent(model)}:generateContent`, auth, { contents: [{ parts }] }) as
      { candidates?: { content?: { parts?: { text?: string }[] } }[] };
    return (r.candidates?.[0]?.content?.parts || []).map((p) => p.text || '').join('');
  };
  return {
    backend: 'gemini',
    async check() { await checkKey(`${base}/models?pageSize=1`, auth, 'Google', [400, 401, 403]); },
    async judge(image, prompt) {
      const { mime, data } = split(image);
      const text = await ask([{ text: critiquePrompt(prompt) }, { inline_data: { mime_type: mime, data } }]);
      return { ...parseCritique(text), backend: 'gemini', model };
    },
    async verdict(prompt, winner, entries) {
      return noDashes(await ask([{ text: verdictPrompt(prompt, winner, entries) }])).slice(0, 600) || null;
    },
  };
}

/** The local critic (python ai_art_critic.py, Ollama), same contract as before. */
export function localCritic(url: string): Critic {
  const base = url.replace(/\/$/, '');
  return {
    backend: 'local',
    async check() {
      const res = await fetch(`${base}/health`, { signal: AbortSignal.timeout(5000) });
      if (!res.ok) throw new Error('the local critic is not answering');
    },
    async judge(image, prompt) {
      const d = await post(`${base}/critique`, {}, { image, secretWord: prompt }) as Partial<Score> & { rating?: number };
      return { rating: Math.min(100, Math.max(0, Number(d.rating) || 0)), description: noDashes(String(d.description || '')), critique: noDashes(String(d.critique || '')),
        backend: String(d.backend || 'local'), model: String(d.model || '') };
    },
    async verdict(prompt, winner, entries) {
      const scores = Object.fromEntries(entries.map((e, i) => [`p${i}`, { ...e }]));
      const d = await post(`${base}/witty-verdict`, {}, { prompt, scores }).catch(() => null) as { wittyVerdict?: string } | null;
      return d?.wittyVerdict ? noDashes(d.wittyVerdict).slice(0, 600) : `${winner} takes it!`;
    },
  };
}

/** The one key the fake critic refuses (so a test can see a refused key without a network). */
export const FAKE_REFUSED_KEY = 'sk-refuse-me';
/** Tests: a drawing's score is its length (so a test can choose the winner), no network. */
export function fakeCritic(key = ''): Critic {
  return {
    backend: 'fake',
    async check() { if (key === FAKE_REFUSED_KEY) throw new Error('The fake critic refused that key'); },
    async judge(image) { return { rating: image.length % 101, description: 'a drawing', critique: 'Bold lines.', backend: 'fake', model: 'fake' }; },
    async verdict(_p, winner) { return `${winner} wins it, by a whisker.`; },
  };
}

/** What the critic calls each duellist instead of their name, in the order they are listed. */
export function criticAliases(ids: string[]): Record<string, string> {
  return Object.fromEntries(ids.map((id, i) => [id, `Player ${String.fromCharCode(65 + i)}`]));
}

/** The critic's text with each stand-in ("Player A") replaced by the real name: whole words only, in any case. */
export function withNames(text: string, pairs: [alias: string, name: string][]): string {
  if (!pairs.length) return text;
  const pattern = (alias: string) => alias.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/\s+/g, '\\s+');
  // one pass, so a name that looks like another stand-in is never replaced again
  const re = new RegExp(`\\b(?:${pairs.map(([a]) => `(${pattern(a)})`).join('|')})\\b`, 'gi');
  return text.replace(re, (...m) => pairs[m.slice(1, pairs.length + 1).findIndex((g) => g != null)]?.[1] ?? m[0]);
}

/** A critic for one of the fixed providers with a key (the host's own, or the server's default). The local critic
 *  and the operator's endpoint come from the server's environment instead (source.ts). */
export function makeCritic(provider: Provider, key: string, env: NodeJS.ProcessEnv = process.env): Critic {
  if (!isFixedProvider(provider)) throw new Error('that critic is set up by the server, not with a key');
  const e = withModel(PROVIDERS[provider], env);
  if (e.kind === 'anthropic') return anthropicCritic(key, e.model, e);
  if (e.kind === 'gemini') return geminiCritic(key, e.model);
  return compatCritic(e, key);
}

/** Is this key good for this provider, asked once of the provider itself (Setup asks as the key is typed, before any
 *  room exists). `refused`: the provider said no to the key; otherwise the check itself could not be made. The key
 *  is used for this one request and kept nowhere. */
export type KeyCheck = { ok: true } | { ok: false; refused: boolean; error: string };
export async function checkKeyWith(make: (key: string) => Critic, key: string): Promise<KeyCheck> {
  const k = key.trim().slice(0, 300);
  if (!k) return { ok: false, refused: true, error: 'No key given' };
  try { await make(k).check(); return { ok: true }; }
  catch (e) {
    const error = scrub((e as Error).message, k);
    return { ok: false, refused: /refused that key/i.test(error), error };
  }
}

/** An error to show the host, without any key in it (providers echo part of a bad key back). The key itself goes,
 *  then anything shaped like one: OpenAI / Anthropic / OpenRouter (sk-...), Google (AIza...), Groq (gsk_...),
 *  Together (tgp_...), and any long unbroken token (Mistral's keys have no prefix). */
export function scrub(message: string, key: string): string {
  let m = String(message || 'error').slice(0, 160);
  if (key) m = m.split(key).join('***');
  return m.replace(/(sk-[A-Za-z0-9_-]{4,}|AIza[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9_-]{4,}|tgp_[A-Za-z0-9_-]{4,}|[A-Za-z0-9_-]{32,})/g, '***');
}
