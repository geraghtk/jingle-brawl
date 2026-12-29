// Where a room's AI critic comes from on this server: the host's own key (BYO), else a default from the
// environment (the provider's JB_<NAME>_KEY, providers.ts, for your own parties), else the local critic
// (JB_CRITIC_URL, default http://127.0.0.1:5050), or the operator's own OpenAI-compatible endpoint
// (JB_CRITIC_COMPAT_URL + _MODEL, optional _KEY and _NAME). JB_FAKE_CRITIC=1: the fake one (tests).
// Every address is the server's to set, never a room's (no fetching URLs a host typed).
import type { CustomCritic } from '../../../web/src/core/critics';
import type { CriticSource } from '../room/actor';
import { compatCritic, fakeCritic, localCritic, makeCritic } from './critic';
import { elevenSpeaker, fakeSpeaker } from './voice';
import { isFixedProvider, operatorCritic, PROVIDERS } from './providers';

/** Throws (with what to fix) when the operator's endpoint is set up wrongly: called once at startup. */
export function criticSource(env: NodeJS.ProcessEnv = process.env): CriticSource {
  const own = operatorCritic(env);
  const offer = (): { custom?: CustomCritic } => (own ? { custom: { name: own.name, local: own.local } } : {});
  if (env.JB_FAKE_CRITIC === '1') return { make: (_provider, key) => fakeCritic(key), fallback: () => fakeCritic(), offer, speaker: (_voice, key) => fakeSpeaker(key) };
  return {
    make: (provider, key) => makeCritic(provider, key, env),
    fallback(provider) {
      if (provider === 'local') return localCritic(env.JB_CRITIC_URL || 'http://127.0.0.1:5050');
      if (provider === 'custom') return own ? compatCritic(own.entry, own.key) : null;
      if (!isFixedProvider(provider)) return null;
      const key = env[PROVIDERS[provider].keyEnv]?.trim();
      return key ? makeCritic(provider, key, env) : null;
    },
    offer,
    speaker: elevenSpeaker,
  };
}
