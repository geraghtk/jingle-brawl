// The voice that reads AI Art Critic's review: ElevenLabs, with the host's own key. Only the review's words are sent
// (no drawing, no name), to one fixed address. The key is held as the critic's is: in memory, never logged or stored.
import { CRITIC_VOICES } from '../../../web/src/core/criticVoice';
import type { CriticVoice } from '../../../web/src/core/criticVoice';
import { FAKE_REFUSED_KEY, FAKE_SPENT_KEY, scrub } from './critic';
import type { KeyCheck } from './critic';

export interface Sound { audio: Buffer; type: string }
export interface Speaker {
  /** Fails, with a plain reason, when this key cannot speak with this voice. */
  check(): Promise<void>;
  say(text: string): Promise<Sound>;
}

const BASE = 'https://api.elevenlabs.io/v1/text-to-speech';
/** Tried in this order: an account or an endpoint without the newest falls to the next. */
const MODELS = ['eleven_v4', 'eleven_v3', 'eleven_multilingual_v2'];
const TIMEOUT_MS = 45_000, MAX_AUDIO = 6_000_000;

/** A reason the key itself will not do (the host has to change something), not a passing fault. */
export class VoiceRefused extends Error {}

async function readAudio(res: Response): Promise<Buffer> {
  const parts: Uint8Array[] = [];
  let size = 0;
  const reader = res.body?.getReader();
  for (;;) {
    const r = await reader?.read();
    if (!r || r.done) break;
    size += r.value.byteLength;
    if (size > MAX_AUDIO) { await reader!.cancel().catch(() => {}); throw new Error('the recording was too large'); }
    parts.push(r.value);
  }
  if (!size) throw new Error('ElevenLabs sent no sound');
  return Buffer.concat(parts);
}

/** What went wrong, in words a host can act on. */
async function problem(res: Response): Promise<Error> {
  const raw = (await res.text().catch(() => '')).slice(0, 4000);
  let d: { code?: unknown; status?: unknown; message?: unknown } = {};
  try { const detail = (JSON.parse(raw) as { detail?: unknown }).detail; if (detail && typeof detail === 'object' && !Array.isArray(detail)) d = detail; } catch { /* not JSON */ }
  const code = `${d.code ?? ''} ${d.status ?? ''}`, says = typeof d.message === 'string' ? d.message.slice(0, 200) : '';
  if (/invalid_api_key|missing_api_key/.test(code)) return new VoiceRefused('ElevenLabs refused that key');
  if (/missing_permission/.test(code)) return new VoiceRefused('that key is not allowed to make speech: give it access to Text to Speech at ElevenLabs');
  if (/insufficient_credits|quota_exceeded/.test(code)) return new VoiceRefused('that ElevenLabs account is out of credits');
  if (/subscription_required|voice_access_denied|paid_plan|payment_required/.test(code) || res.status === 402) return new VoiceRefused('this voice needs a paid ElevenLabs plan');
  if (res.status === 401 || res.status === 403) return new VoiceRefused(says ? `ElevenLabs refused that key: ${says}` : 'ElevenLabs refused that key');
  if (res.status === 429) return new Error('ElevenLabs is busy');
  return new Error(says ? `ElevenLabs: ${says}` : `ElevenLabs: ${res.status}`);
}

export function elevenSpeaker(voice: CriticVoice, key: string): Speaker {
  let from = 0;                                   // the first model known to work here
  const ask = async (text: string): Promise<Sound> => {
    for (let i = from; ; i++) {
      const res = await fetch(`${BASE}/${CRITIC_VOICES[voice].id}?output_format=mp3_44100_64`, {
        method: 'POST', redirect: 'error', signal: AbortSignal.timeout(TIMEOUT_MS),
        headers: { 'xi-api-key': key, 'Content-Type': 'application/json' }, body: JSON.stringify({ text, model_id: MODELS[i] }),
      });
      if (res.ok) { from = i; return { audio: await readAudio(res), type: 'audio/mpeg' }; }
      if (![400, 404, 422].includes(res.status) || i === MODELS.length - 1) throw await problem(res);
      await res.body?.cancel().catch(() => {});
    }
  };
  const say = (text: string) => ask(text).catch((e: Error) => {
    if (e.name === 'TimeoutError') throw new Error('ElevenLabs took too long to answer');
    throw e instanceof TypeError ? new Error('ElevenLabs could not be reached') : e;
  });
  // one short word, really spoken: nothing less shows that the key, its permissions, its plan and this voice all work
  return { say, async check() { await say('Hmm.'); } };
}

/** Tests: a second of a quiet tone, and the same two bad keys as the fake critic. */
export function fakeSpeaker(key: string): Speaker {
  const rate = 8000, wav = Buffer.alloc(44 + rate * 2);
  wav.write('RIFF', 0); wav.writeUInt32LE(36 + rate * 2, 4); wav.write('WAVEfmt ', 8); wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24); wav.writeUInt32LE(rate * 2, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(rate * 2, 40);
  for (let i = 0; i < rate; i++) wav.writeInt16LE(Math.round(3000 * Math.sin((i / rate) * 2 * Math.PI * 220)), 44 + i * 2);
  return {
    async check() { if (key === FAKE_REFUSED_KEY) throw new VoiceRefused('ElevenLabs refused that key'); },
    async say() { if (key === FAKE_SPENT_KEY) throw new VoiceRefused('that ElevenLabs account is out of credits'); return { audio: wav, type: 'audio/wav' }; },
  };
}

/** Setup's check of a key as it is typed. */
export async function checkSpeaker(make: (key: string) => Speaker, key: string): Promise<KeyCheck> {
  const k = key.trim().slice(0, 300);
  if (!k) return { ok: false, refused: true, error: 'No key given' };
  try { await make(k).check(); return { ok: true }; } catch (e) { return { ok: false, refused: e instanceof VoiceRefused, error: scrub((e as Error).message, k) }; }
}
