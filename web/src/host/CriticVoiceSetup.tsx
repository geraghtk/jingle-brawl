// Setup: who reads AI Art Critic's review out. A player does unless the host has an ElevenLabs key: then they give it and pick a voice. It
// is checked where it is typed and goes to the room server's memory only, as the critic's key does.
import { useEffect, useRef, useState } from 'react';
import { CRITIC_VOICES, FIRST_VOICE } from '../core/criticVoice';
import type { CriticVoice } from '../core/criticVoice';
import { checkVoiceKey } from '../net/api';

type Check = { s: 'idle' | 'checking' | 'ok' } | { s: 'bad' | 'unsure'; error: string };

export interface VoiceChoice { on: boolean; setOn: (on: boolean) => void; voice: CriticVoice; setVoice: (v: CriticVoice) => void; key: string; setKey: (k: string) => void; now: Check; check: () => Promise<Check> }

export function useVoiceChoice(): VoiceChoice {
  const [on, setOn] = useState(false);
  const [voice, setVoice] = useState<CriticVoice>(FIRST_VOICE);
  const [key, setKey] = useState('');
  const [last, setLast] = useState<{ of: string; r: Check } | null>(null);
  const asking = useRef<{ of: string; answer: Promise<Check> } | null>(null);
  const of = `${voice}|${key.trim()}`;
  const now: Check = last?.of === of ? last.r : { s: 'idle' };
  const check = async (): Promise<Check> => {
    if (!on || !key.trim()) return { s: 'idle' };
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
  return { on, setOn, voice, setVoice, key, setKey, now, check };
}

/** The three voices, each with a recorded line to hear (no key, nobody's credits). */
export function VoiceOptions({ id, voice, onPick }: { id: string; voice: CriticVoice; onPick: (v: CriticVoice) => void }) {
  const [playing, setPlaying] = useState<CriticVoice | null>(null);
  const sound = useRef<HTMLAudioElement | null>(null);
  const stop = () => { sound.current?.pause(); sound.current = null; setPlaying(null); };
  useEffect(() => () => { sound.current?.pause(); }, []);
  const hear = (v: CriticVoice) => {
    const again = playing === v;
    stop();
    if (again) return;
    const a = new Audio(`/voice/${v}.mp3`);
    const over = () => { if (sound.current === a) stop(); };
    a.onended = over; a.onerror = over;
    sound.current = a; setPlaying(v);
    a.play().catch(over);
  };
  return (
    <fieldset className="critic-voices">
      <legend>The voice</legend>
      {(Object.keys(CRITIC_VOICES) as CriticVoice[]).map((v) => (
        <div key={v} className={`critic-voice${v === voice ? ' on' : ''}`}>
          <label><input type="radio" name={id} id={`${id}-${v}`} checked={v === voice} onChange={() => onPick(v)} /> <span><b>{CRITIC_VOICES[v].name}</b> {CRITIC_VOICES[v].about}</span></label>
          <button type="button" className="btn btn-secondary" data-testid={`${id}-hear-${v}`} aria-label={playing === v ? `Stop ${CRITIC_VOICES[v].name}` : `Hear ${CRITIC_VOICES[v].name}`} onClick={() => hear(v)}>{playing === v ? 'Stop' : 'Hear it'}</button>
        </div>
      ))}
    </fieldset>
  );
}

export function CriticVoiceSetup({ v }: { v: VoiceChoice }) {
  const { on, voice, key, now } = v;
  return (
    <div id="critic-voice-setting" className="form-group ai-critic-setting">
      <div className="label">Who reads the review out</div>
      <div className="hint" data-testid="critic-voice-who">{on && key.trim() ? `${CRITIC_VOICES[voice].name}, on the shared screen.` : 'A player, from the shared screen: the critic\'s words come up there for somebody to perform.'}</div>
      <label className="critic-voice-tick"><input type="checkbox" id="setting-critic-voice-on" checked={on} onChange={(e) => v.setOn(e.target.checked)} /> Have an ElevenLabs key?</label>
      {on && <>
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
        <VoiceOptions id="setting-critic-voice" voice={voice} onPick={v.setVoice} />
        <div className="hint">Needs a paid ElevenLabs plan. The critic's words are sent there to be spoken: no drawing, no names. Your key is kept in the game server's memory for this game only. Each review, and a one-word check, uses your credits.</div>
      </>}
    </div>
  );
}
