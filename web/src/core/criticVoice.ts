// Who reads AI Art Critic's review out: a player, from the shared screen's words, or a voice from ElevenLabs with the
// host's own key (held in the room server's memory, as the critic's is). This module is the pure part: the voices, what
// is said, and the state the screens follow. The room server makes the sound (server/src/critic/voice.ts).
import type { DrawOff, DrawOffScore } from './drawoff';
import { refuse, Tx } from './tx';
import type { Game, Plan, PlayerId, Settings } from './types';

/** The voices a host may pick: ElevenLabs library voices, by their fixed ids. */
export const CRITIC_VOICES = {
  zara: { id: '3JAKMU02E7A7EJ2c1wSw', name: 'Zara', about: 'British, haughty' },
  giles: { id: 'Qnp3tqhQHIbPOCt45v0T', name: 'Giles', about: 'British, dry and world-weary' },
  hale: { id: 'dXtC3XhB9GtPusIpNtQx', name: 'Hale', about: 'American, smooth (the voice of our film)' },
} as const;
export type CriticVoice = keyof typeof CRITIC_VOICES;
/** The voice a host with a key starts from. */
export const FIRST_VOICE: CriticVoice = 'zara';
export const isCriticVoice = (v: unknown): v is CriticVoice => typeof v === 'string' && Object.hasOwn(CRITIC_VOICES, v);
export const criticVoice = (settings: Settings | undefined): CriticVoice | null => (isCriticVoice(settings?.criticVoice) ? settings.criticVoice : null);

/** The reading of this duel's review. making: the review is up and the voice is late (VOICE_WAIT_MS). ready: the shared screen plays `id` from `at`
 *  (a replay is a new `at`). failed: somebody reads it out. */
export interface ReviewVoice { state: 'making' | 'ready' | 'failed'; id?: string; at?: number; stopped?: true | null }

/** The verdict waits for its reading, so the words and the voice arrive together; but no longer than this. Past it the
 *  review goes up as it is, and the voice starts whenever it comes. */
export const VOICE_WAIT_MS = 30_000;

/** Longest text sent to the voice (the review's own limits come to less). */
export const MAX_SPOKEN = 2000;

/** What is said: the winner's drawing (on the left of the shared screen), the other one, the verdict. Nobody's name is
 *  in it: `verdict` comes with the critic's stand-ins already turned into "the artist on the left" and "on the right". */
export function reviewScript(winner: DrawOffScore, other: DrawOffScore, verdict: string | null): string {
  const one = (side: string, s: DrawOffScore) => [`On the ${side}.`, s.critique?.trim(), `${s.rating} out of a hundred.`].filter(Boolean).join(' ');
  const said = verdict?.trim().replace(/(^|[.!?]["”’]?\s+)([a-z])/g, (_m, gap: string, c: string) => gap + c.toUpperCase());
  return [one('left', winner), `And ${one('right', other).replace(/^O/, 'o')}`, said].filter(Boolean).join('\n\n').slice(0, MAX_SPOKEN);
}
export const SIDES = ['the artist on the left', 'the artist on the right'] as const;

const reviewUp = (game: Game, startedAt?: number): DrawOff | null => {
  const mg = game.minigame as DrawOff | undefined;
  return mg?.type === 'draw_off' && mg.phase === 'results' && (startedAt == null || mg.startedAt === startedAt) ? mg : null;
};

/** A late voice is made (`id`: what the shared screen asks the room server for), or could not be. */
export function voiceMade(game: Game, startedAt: number, id: string | null, now: number): Plan {
  if (reviewUp(game, startedAt)?.voice?.state !== 'making') return refuse('No reading is being made');
  return new Tx(game).set('minigame/voice', id ? { state: 'ready', id, at: now } : { state: 'failed' }).plan();
}

/** The host: read it again, or stop. */
export function readReview(game: Game, on: boolean, now: number): Plan {
  if (reviewUp(game)?.voice?.state !== 'ready') return refuse('There is no reading to play');
  return new Tx(game).set('minigame/voice/stopped', on ? null : true).set('minigame/voice/at', now).plan();
}

/** Is a voice reading (or about to)? The music keeps quiet for it. */
export const voiceUp = (mg: { voice?: ReviewVoice | null; winners?: PlayerId[] }) => !!mg.voice && mg.voice.state !== 'failed' && !mg.voice.stopped;
