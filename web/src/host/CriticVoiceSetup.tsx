// Setup: who reads AI Art Critic's review out. A player does unless the host picks a voice and gives an ElevenLabs key,
// which is checked where it is typed and goes to the room server's memory only, as the critic's key does.
import { useRef, useState } from 'react';
import { CRITIC_VOICES, isCriticVoice } from '../core/criticVoice';
import type { CriticVoice } from '../core/criticVoice';
import { checkVoiceKey } from '../net/api';

type Check = { s: 'idle' | 'checking' | 'ok' } | { s: 'bad' | 'unsure'; error: string };

export interface VoiceChoice { voice: CriticVoice | 'text'; setVoice: (v: CriticVoice | 'text') => void; key: string; setKey: (k: string) => void; now: Check; check: () => Promise<Check> }

export function useVoiceChoice(): VoiceChoice {
  const [voice, setVoice] = useState<CriticVoice | 'text'>('text');
  const [key, setKey] = useState('');
  const [last, setLast] = useState<{ of: string; r: Check } | null>(null);
  const asking = useRef<{ of: string; answer: Promise<Check> } | null>(null);
  const of = `${voice}|${key.trim()}`;
  const now: Check = last?.of === of ? last.r : { s: 'idle' };
  const check = async (): Promise<Check> => {
    if (voice === 'text' || !key.trim()) return { s: 'idle' };
    if (now.s === 'ok' || now.s === 'bad') return now;                     // (asked already: each check speaks a word)
    if (asking.current?.of === of) return asking.current.answer;
    setLast({ of, r: { s: 'checking' } });
    const answer = checkVoiceKey(voice, key.trim())
      .then((r): Check => (r.ok ? { s: 'ok' } : { s: r.refused ? 'bad' : 'unsure', error: r.error }))
      .catch((e): Check => ({ s: 'unsure', error: (e as Error).message }));
    asking.current = { of, answer };
    const r = await answer;
    if (asking.current?.of === of) { asking.current = null; setLast({ of, r }); }
    return r;
  };
  return { voice, setVoice, key, setKey, now, check };
}

export function CriticVoiceSetup({ v }: { v: VoiceChoice }) {
  const { voice, key, now } = v;
  return (
    <div id="critic-voice-setting" className="form-group ai-critic-setting">
      <label className="label" htmlFor="setting-critic-voice">Who reads the review out</label>
      <select id="setting-critic-voice" className="select" value={voice} onChange={(e) => v.setVoice(isCriticVoice(e.target.value) ? e.target.value : 'text')}>
        <option value="text">A player, from the shared screen</option>
        <optgroup label="ElevenLabs, your API key">
          {(Object.keys(CRITIC_VOICES) as CriticVoice[]).map((id) => <option key={id} value={id}>{CRITIC_VOICES[id].label}</option>)}
        </optgroup>
      </select>
      {voice === 'text' ? <div className="hint">The critic's words come up on the shared screen, for somebody to perform.</div> : <>
        <div className="ai-key-row">
          <input type="password" id="setting-critic-voice-key" className="input" autoComplete="off" placeholder="Your ElevenLabs API key" aria-label="ElevenLabs API key"
            aria-describedby="critic-voice-key-status" aria-invalid={now.s === 'bad'} value={key} onChange={(e) => v.setKey(e.target.value)} onBlur={() => { void v.check(); }} />
          <button type="button" className="btn btn-secondary" data-testid="critic-voice-key-check" disabled={!key.trim() || now.s === 'checking'} onClick={() => { void v.check(); }}>Check key</button>
        </div>
        <p id="critic-voice-key-status" className={`ai-key-status ai-key-${now.s}`} role="status" data-testid="critic-voice-key-status">
          {now.s === 'checking' ? 'Asking ElevenLabs…'
            : now.s === 'ok' ? '✓ This voice works with your key.'
            : now.s === 'bad' ? `✗ It will not work: ${now.error}. Put it right, or let a player read.`
            : now.s === 'unsure' ? `Could not check the key just now (${now.error}). You can still create the game: it is checked again there.`
            : key.trim() ? 'Not checked yet.' : 'No key: a player reads the review out.'}
        </p>
        <div className="hint">Needs a paid ElevenLabs plan. The critic's words are sent there to be spoken: no drawing, no names. Your key is kept in the game server's memory for this game only. Each review, and a one-word check, uses your credits.</div>
      </>}
    </div>
  );
}
