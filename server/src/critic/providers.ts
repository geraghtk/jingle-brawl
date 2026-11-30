// Where each AI Art Critic critic lives: the fixed addresses and default models the room server may call. The ids and
// the company names players are told come from web/src/core/critics.ts (one list); this file adds what only the
// server needs. A room picks an id, never an address: the only address that is not on this list is the operator's
// own endpoint, read from the server's environment at startup (`operatorCritic`).
import { CRITICS, CUSTOM_CRITIC_NAME } from '../../../web/src/core/critics';
import type { CriticId, CustomCritic } from '../../../web/src/core/critics';

export interface ProviderEntry {
  id: CriticId;
  /** What players are told (from core). */
  company: string;
  kind: (typeof CRITICS)[CriticId]['kind'];
  /** Every request goes under this (https, a fixed host). */
  baseUrl: string;
  model: string;
  /** A server-wide default key for rooms that bring none (your own parties). */
  keyEnv: string;
  /** Overrides the model (they churn). */
  modelEnv: string;
  /** OpenAI-compatible only: what this service calls the reply's length cap, how it takes an image, how a key is
   *  checked, and anything else its docs ask for. */
  compat?: {
    maxTokensParam: 'max_tokens' | 'max_completion_tokens';
    /** 'object': { image_url: { url } } (OpenAI's shape); 'string': { image_url: "data:..." } (Mistral's). */
    imageUrl: 'object' | 'string';
    /** A GET under baseUrl that needs a valid key (a public model list would pass any key). */
    checkPath: string;
    extraBody?: Record<string, unknown>;
  };
}

const entry = (id: CriticId, e: Omit<ProviderEntry, 'id' | 'company' | 'kind'>): ProviderEntry => ({ id, company: CRITICS[id].company, kind: CRITICS[id].kind, ...e });

/** The fixed providers (not the local critic, nor the operator's endpoint: both come from the environment). */
export const PROVIDERS = {
  anthropic: entry('anthropic', { baseUrl: 'https://api.anthropic.com/v1', model: 'claude-opus-5-5', keyEnv: 'JB_ANTHROPIC_KEY', modelEnv: 'JB_ANTHROPIC_MODEL' }),
  openai: entry('openai', { baseUrl: 'https://api.openai.com/v1', model: 'gpt-5.2', keyEnv: 'JB_OPENAI_KEY', modelEnv: 'OPENAI_VISION_MODEL',
    compat: { maxTokensParam: 'max_completion_tokens', imageUrl: 'object', checkPath: '/models' } }),
  gemini: entry('gemini', { baseUrl: 'https://generativelanguage.googleapis.com/v1beta', model: 'gemini-3.8-flash', keyEnv: 'JB_GEMINI_KEY', modelEnv: 'GEMINI_MODEL' }),
  // its model list is public, so the key is checked on /key (the key's own details)
  openrouter: entry('openrouter', { baseUrl: 'https://openrouter.ai/api/v1', model: 'google/gemini-3-flash-preview', keyEnv: 'JB_OPENROUTER_KEY', modelEnv: 'JB_OPENROUTER_MODEL',
    compat: { maxTokensParam: 'max_tokens', imageUrl: 'object', checkPath: '/key' } }),
  // its vision model thinks first: the reasoning is kept out of the reply
  groq: entry('groq', { baseUrl: 'https://api.groq.com/openai/v1', model: 'qwen/qwen3.8-27b', keyEnv: 'JB_GROQ_KEY', modelEnv: 'JB_GROQ_MODEL',
    compat: { maxTokensParam: 'max_completion_tokens', imageUrl: 'object', checkPath: '/models', extraBody: { reasoning_format: 'hidden' } } }),
  together: entry('together', { baseUrl: 'https://api.together.ai/v1', model: 'moonshotai/Kimi-K3', keyEnv: 'JB_TOGETHER_KEY', modelEnv: 'JB_TOGETHER_MODEL',
    compat: { maxTokensParam: 'max_tokens', imageUrl: 'object', checkPath: '/models' } }),
  mistral: entry('mistral', { baseUrl: 'https://api.mistral.ai/v1', model: 'mistral-small-latest', keyEnv: 'JB_MISTRAL_KEY', modelEnv: 'JB_MISTRAL_MODEL',
    compat: { maxTokensParam: 'max_tokens', imageUrl: 'string', checkPath: '/models' } }),
} satisfies Partial<Record<CriticId, ProviderEntry>>;

export type FixedProvider = keyof typeof PROVIDERS;
export const isFixedProvider = (id: string): id is FixedProvider => Object.prototype.hasOwnProperty.call(PROVIDERS, id);

/** An entry with the environment's model override laid on it. */
export function withModel(e: ProviderEntry, env: NodeJS.ProcessEnv = process.env): ProviderEntry {
  const m = env[e.modelEnv]?.trim();
  return m ? { ...e, model: m.slice(0, 200) } : e;
}

/** The operator's own OpenAI-compatible endpoint (self-hosting: Ollama, LM Studio, a gateway), from the environment. */
export interface OperatorCritic extends CustomCritic { entry: ProviderEntry; key: string }

const LOCAL_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]', '::1']);

/** Reads JB_CRITIC_COMPAT_URL / _MODEL / _KEY / _NAME. None set: null. Set but wrong: throws, with what to fix, so
 *  the server refuses to start rather than run with a critic that cannot work. */
export function operatorCritic(env: NodeJS.ProcessEnv = process.env): OperatorCritic | null {
  const raw = env.JB_CRITIC_COMPAT_URL?.trim();
  if (!raw) return null;
  let url: URL;
  try { url = new URL(raw); } catch { throw new Error('JB_CRITIC_COMPAT_URL is not a web address (for example http://127.0.0.1:11434/v1)'); }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new Error('JB_CRITIC_COMPAT_URL must start with http:// or https://');
  if (url.username || url.password) throw new Error('JB_CRITIC_COMPAT_URL must not carry a user name or password: put a key in JB_CRITIC_COMPAT_KEY');
  if (url.search || url.hash) throw new Error('JB_CRITIC_COMPAT_URL must be the base address only (no ? or #), for example http://127.0.0.1:11434/v1');
  const model = env.JB_CRITIC_COMPAT_MODEL?.trim();
  if (!model) throw new Error('JB_CRITIC_COMPAT_MODEL must name a vision model when JB_CRITIC_COMPAT_URL is set');
  const name = (env.JB_CRITIC_COMPAT_NAME?.trim() || CUSTOM_CRITIC_NAME).slice(0, 60);
  const baseUrl = url.href.replace(/\/+$/, '');
  return {
    name, local: LOCAL_HOSTS.has(url.hostname.toLowerCase()), key: env.JB_CRITIC_COMPAT_KEY?.trim() || '',
    entry: { id: 'custom', company: name, kind: 'openai-compatible', baseUrl, model: model.slice(0, 200), keyEnv: 'JB_CRITIC_COMPAT_KEY', modelEnv: 'JB_CRITIC_COMPAT_MODEL',
      compat: { maxTokensParam: 'max_tokens', imageUrl: 'object', checkPath: '/models' } },
  };
}
