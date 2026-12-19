// The console's side of the invitation (core/invite.ts), for a game made ahead: which games the guests have tagged
// and who tagged them, and the game list to change before the start. Nothing changes until the host saves.
import { useState } from 'react';
import { waitingFor } from '../core/ahead';
import { catalogue } from '../core/invite';
import { useHost } from './HostContext';

export function GamesPollCard() {
  const { game, send, tv } = useHost();
  // the host's ticks not yet saved (null: as the game has them)
  const [draft, setDraft] = useState<Set<string> | null>(null);
  const [more, setMore] = useState(false);
  if (tv || waitingFor(game) == null) return null;
  const all = catalogue(game, true);
  if (!all.length) return null;
  const who: Record<string, string[]> = {};
  for (const [pid, keys] of Object.entries(game.likes || {})) {
    const name = game.players?.[pid]?.name;
    if (name) for (const k of new Set(Object.values(keys || {}))) (who[k] ||= []).push(name);
  }
  const votes = (k: string) => who[k]?.length || 0;
  const on = draft ?? new Set(all.filter((g) => g.on).map((g) => g.key));
  const ranked = [...all].sort((a, b) => votes(b.key) - votes(a.key) || Number(b.on) - Number(a.on) || 0);
  // the ones that matter first: tagged by somebody, or in the game; the rest behind "Show every game"
  const shown = more ? ranked : ranked.filter((g) => votes(g.key) > 0 || g.on || on.has(g.key));
  const toggle = (key: string) => setDraft(() => { const next = new Set(on); if (next.has(key)) next.delete(key); else next.add(key); return next; });
  const changed = draft != null && (draft.size !== all.filter((g) => g.on).length || all.some((g) => g.on !== draft.has(g.key)));
  const save = async () => {
    const apps = all.filter((g) => g.kind === 'app' && on.has(g.key)).map((g) => g.key);
    const room = all.filter((g) => g.kind === 'room' && on.has(g.key)).map((g) => g.label);
    if (await send({ type: 'set_games', apps, room })) setDraft(null);   // (refused: the ticks stay as the host left them, and the console says why)
  };
  const tagged = Object.keys(who).length;
  return (
    <div className="card games-poll" data-testid="games-poll">
      <div className="card-title">What your guests fancy</div>
      <p className="ahead-line">{tagged ? 'Guests tag the games they would like on the invitation. Tick the ones to play and save: nothing changes until you do.' : 'Nobody has tagged a game yet. Guests do that on the invitation, once they have joined.'}</p>
      <ul className="gpc-list">
        {shown.map((g) => (
          <li key={g.key} className={`gpc-row${g.off ? ' off' : ''}`} data-testid={`gpc-${g.key}`}>
            <label className="gpc-tick">
              <input type="checkbox" checked={on.has(g.key)} onChange={() => toggle(g.key)} data-testid={`gpc-on-${g.key}`} />
              <span className="gpc-name">{g.label}<small>{g.kind === 'app' ? 'on phones' : 'in the room'}</small></span>
            </label>
            <span className="gpc-votes" data-testid={`gpc-votes-${g.key}`} title={(who[g.key] || []).join(', ')}>{votes(g.key)}</span>
            <span className="gpc-who">{(who[g.key] || []).join(', ')}</span>
            <button type="button" className="sg-link gpc-hide" data-testid={`gpc-hide-${g.key}`} onClick={() => send({ type: 'invite_hide', game: g.key, off: !g.off })}>{g.off ? 'Show on the invitation' : 'Hide from the invitation'}</button>
          </li>
        ))}
      </ul>
      <div className="gpc-foot">
        <button type="button" className="btn btn-secondary" data-testid="gpc-more" aria-expanded={more} onClick={() => setMore((x) => !x)}>{more ? 'Show fewer' : `Show every game (${all.length})`}</button>
        <button type="button" className="btn btn-primary" data-testid="gpc-save" disabled={!changed} onClick={save}>Save the games</button>
        {changed && <button type="button" className="btn btn-secondary" data-testid="gpc-reset" onClick={() => setDraft(null)}>Undo my changes</button>}
      </div>
    </div>
  );
}
