// AI Art Critic on the console: is its judge ready, the host's own key, and who reads the review out. The same block is
// in the sidebar's card and in the Game Lab's test. Keys go to the room's memory only, never into the game.
import { useState } from 'react';
import { CRITIC_VOICES, criticVoice, FIRST_VOICE } from '../core/criticVoice';
import { CRITIC_IDS, criticCompanyName, criticIdOf, criticInfo, isCriticId } from '../core/critics';
import type { CriticId } from '../core/critics';
import type { CriticVoice } from '../core/criticVoice';
import { pickableJudge } from '../core/criticSetup';
import { VoiceOptions } from './CriticVoiceSetup';
import { useHost } from './HostContext';
import { Icon } from '../ui/icons';

/** One key: asked for when the room holds none that works. When it does, the box is away and this says there is nothing to
 *  enter (the key was given in Setup, or here), with a way to change it. */
function KeyRow({ id, company, held, ready, server, onUse, onForget }: { server?: boolean; id: string; company: string; held: boolean; ready: boolean; onUse(key: string): void; onForget(): void }) {
  const [key, setKey] = useState('');
  const [changing, setChanging] = useState(false);
  const use = () => { if (!key.trim()) return; onUse(key.trim()); setKey(''); setChanging(false); };
  if (held && !changing) {
    return (
      <div className="critic-controls-held" data-testid={`${id}-held`}>
        <span><Icon name="check" /> {ready && server ? <><b>This server has its own {company} key.</b> Nothing to enter.</> : ready ? <><b>Your {company} key is already in.</b> Nothing to enter.</> : <b>Checking your {company} key…</b>}</span>
        <button type="button" className="btn btn-secondary" data-testid={`${id}-change`} onClick={() => setChanging(true)}>{server ? 'Use mine' : 'Change'}</button>
        {!server && <button type="button" className="btn btn-secondary" data-testid={`${id}-forget`} onClick={onForget}>Forget</button>}
      </div>
    );
  }
  return (
    <div className="critic-controls-key">
      <input type="password" className="input" autoComplete="off" data-testid={id} placeholder={`Your ${company} key`} aria-label={`${company} API key`}
        value={key} onChange={(e) => setKey(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') use(); }} />
      <button type="button" className="btn btn-primary" data-testid={`${id}-use`} disabled={!key.trim()} onClick={use}>Use</button>
      {held && <button type="button" className="btn btn-secondary" onClick={() => { setKey(''); setChanging(false); }}>Keep the old one</button>}
    </div>
  );
}

export function CriticControls({ pickJudge = false }: { pickJudge?: boolean }) {
  const { game, client, send } = useHost();
  // (a press shows at once; the room's answer follows, and is what counts)
  const [pressed, setPressed] = useState<'text' | CriticVoice | null>(null);
  const chosen = pressed ?? criticVoice(game.settings) ?? 'text';
  const reads = chosen === 'text' ? null : chosen, v = client.voice, c = client.critic;
  const backend = criticIdOf(game.settings?.aiCriticBackend);
  const readyName = (b: string | undefined) => (b && isCriticId(b) ? criticCompanyName(b, game.settings?.aiCriticCustom) : b);
  const pick = async (voice: 'text' | CriticVoice) => {
    setPressed(voice);
    if (voice === 'text') client.setVoiceKey(null);
    await send({ type: 'critic_setup', voice });
    setPressed(null);
  };
  return (
    <div className="critic-controls">
      {pickJudge && (
        <label className="critic-controls-judge">
          <span>Who judges</span>
          <select className="select" data-testid="critic-judge" value={backend ?? ''} onChange={(e) => { void send({ type: 'critic_setup', judge: e.target.value as CriticId }); }}>
            {!backend && <option value="" disabled>Pick an AI critic</option>}
            {CRITIC_IDS.filter((id) => pickableJudge(id) || id === backend).map((id) => <option key={id} value={id}>{criticInfo(id).label}{criticInfo(id).takesKey ? ', your API key' : ''}</option>)}
          </select>
        </label>
      )}
      {backend && <div data-testid="critic-status" className="critic-controls-status">
        {c?.ready ? <>Ready ({readyName(c.backend)})</> : c?.error ? <>Not working: {c.error}</> : c?.backend ? 'Checking the key…' : 'No key: AI Art Critic falls back to you picking the winner'}
      </div>}
      {backend && criticInfo(backend).takesKey && (
        <KeyRow key={backend} id="critic-key" company={criticCompanyName(backend)} held={!!c && !c.error && (c.ready || !!c.backend)} ready={!!c?.ready} server={c?.server}
          onUse={(k) => client.setCriticKey(k)} onForget={() => client.setCriticKey(null)} />
      )}
      <div data-testid="voice-status" className="critic-controls-status">
        Reads the review: {!reads ? 'a player, from the shared screen' : v?.error ? <>a player. The voice is not working: {v.error}{v.ready ? '. It is tried again at the next review' : ''}</> : v?.ready ? `${CRITIC_VOICES[reads].name} (ElevenLabs)` : v?.given ? 'checking the ElevenLabs key…' : 'a player, until there is an ElevenLabs key'}
      </div>
      <label className="critic-voice-tick"><input type="checkbox" data-testid="voice-on" checked={!!reads} onChange={(e) => { void pick(e.target.checked ? FIRST_VOICE : 'text'); }} /> Have an ElevenLabs key?</label>
      {reads && <>
        <KeyRow id="voice-key" company="ElevenLabs" held={!!v?.given && (!v.error || v.ready)} ready={!!v?.ready} onUse={(k) => client.setVoiceKey(k)} onForget={() => client.setVoiceKey(null)} />
        <VoiceOptions id="console-voice" voice={reads} onPick={(voice) => { void pick(voice); }} />
      </>}
    </div>
  );
}
