// The voice that reads AI Art Critic's review: what is sent to ElevenLabs, and what a host is told when it will not work.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { reviewScript, SIDES } from '../../../web/src/core/criticVoice';
import { withNames } from './critic';
import { checkSpeaker, elevenSpeaker } from './voice';

const KEY = 'xi-SECRET-key-abcdefghijklmnopqrstuvwxyz123456';
afterEach(() => { vi.unstubAllGlobals(); });
const calls: { url: string; init: RequestInit }[] = [];
const answer = (...replies: (() => Response)[]) => { calls.length = 0; vi.stubGlobal('fetch', async (url: string, init: RequestInit) => { calls.push({ url, init }); return (replies[calls.length - 1] ?? replies.at(-1)!)(); }); };
const no = (status: number, code: string, message = 'x') => () => new Response(JSON.stringify({ detail: { code, message } }), { status });
const ok = () => new Response(new Uint8Array([1, 2, 3]));

describe('the review, spoken', () => {
  it('goes to the one address with the key in its header, and nothing but the words', async () => {
    answer(ok);
    expect((await elevenSpeaker('hale', KEY).say('Bold.')).audio).toHaveLength(3);
    expect(calls[0].url).toMatch(/^https:\/\/api\.elevenlabs\.io\/v1\/text-to-speech\/dXtC3XhB9GtPusIpNtQx\?/);
    expect(calls[0].url).not.toContain(KEY);
    expect((calls[0].init.headers as Record<string, string>)['xi-api-key']).toBe(KEY);
    expect(JSON.parse(calls[0].init.body as string)).toEqual({ text: 'Bold.', model_id: 'eleven_v4' });
  });

  it('a model this endpoint does not take gives way to the next, which is remembered', async () => {
    answer(no(400, 'model_not_supported'), ok);
    const s = elevenSpeaker('giles', KEY);
    await s.check();
    await s.say('Again.');
    expect(calls.map((c) => JSON.parse(c.init.body as string).model_id)).toEqual(['eleven_v4', 'eleven_v3', 'eleven_v3']);
  });

  it.each([[401, 'invalid_api_key', /refused that key/], [401, 'missing_permissions', /Text to Speech/], [402, 'insufficient_credits', /out of credits/], [403, 'subscription_required', /paid ElevenLabs plan/]] as const)(
    '%i %s: the host is told what to change', async (status, code, words) => {
      answer(no(status, code));
      expect(await checkSpeaker((k) => elevenSpeaker('hale', k), KEY)).toMatchObject({ ok: false, refused: true, error: expect.stringMatching(words) });
    });

  it('a passing fault is not a refusal, and no error carries the key', async () => {
    answer(no(500, 'oops', `failed for ${KEY}`));
    const r = await checkSpeaker((k) => elevenSpeaker('hale', k), KEY);
    expect(r).toMatchObject({ ok: false, refused: false });
    expect(JSON.stringify(r)).not.toContain(KEY);
  });

  it('an ElevenLabs that never answers, or cannot be reached, is said in plain words', async () => {
    const fails = (e: Error) => vi.stubGlobal('fetch', async () => { throw e; });
    fails(new DOMException('The operation was aborted due to timeout', 'TimeoutError') as unknown as Error);
    await expect(elevenSpeaker('zara', KEY).say('Hm.')).rejects.toThrow('ElevenLabs took too long to answer');
    fails(new TypeError('fetch failed'));
    await expect(elevenSpeaker('zara', KEY).say('Hm.')).rejects.toThrow('ElevenLabs could not be reached');
  });

  it('the script says where each drawing is, never who drew it', () => {
    const verdict = withNames("Player A wins. player B's cow is a sofa.", [['Player A', SIDES[0]], ['Player B', SIDES[1]]]);
    expect(reviewScript({ rating: 80, critique: 'Brave.' }, { rating: 12, critique: 'Oh dear.' }, verdict))
      .toBe("On the left. Brave. 80 out of a hundred.\n\nAnd on the right. Oh dear. 12 out of a hundred.\n\nThe artist on the left wins. The artist on the right's cow is a sofa.");
  });
});
