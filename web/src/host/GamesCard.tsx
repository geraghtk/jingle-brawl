// The console's game list for a game made ahead (core/invite.ts): which games are in, to change before the start,
// and which of them the invitation shows. Nothing changes until the host saves.
import { useState } from 'react';
import { waitingFor } from '../core/ahead';
import { catalogue } from '../core/invite';
import { useHost } from './HostContext';

export function GamesCard() {
  const { game, send, tv } = useHost();
  // the host's ticks not yet saved (null: as the game has them)
  const [draft, setDraft] = useState<Set<string> | null>(null);
  const [more, setMore] = useState(false);
  if (tv || waitingFor(game) == null) return null;
  const all = catalogue(game, true);
  if (!all.length) return null;
  const on = draft ?? new Set(all.filter((g) => g.on).map((g) => g.key));
  // the ones in the game first; the rest behind "Show every game"
  const shown = more ? all : all.filter((g) => g.on || on.has(g.key));
  const toggle = (key: string) => setDraft(() => { const next = new Set(on); if (next.has(key)) next.delete(key); else next.add(key); return next; });
  const changed = draft != null && (draft.size !== all.filter((g) => g.on).length || all.some((g) => g.on !== draft.has(g.key)));
  const save = async () => {
    const apps = all.filter((g) => g.kind === 'app' && on.has(g.key)).map((g) => g.key);
    const room = all.filter((g) => g.kind === 'room' && on.has(g.key)).map((g) => g.label);
    if (await send({ type: 'set_games', apps, room })) setDraft(null);   // (refused: the ticks stay as the host left them, and the console says why)
  };
  return (
    <div className="card games-poll" data-testid="games-poll">
      <div className="card-title">The games</div>
      <p className="ahead-line">Tick the ones to play and save: nothing changes until you do. Your guests see the list on their invitation.</p>
      <ul className="gpc-list">
        {shown.map((g) => (
          <li key={g.key} className={`gpc-row${g.off ? ' off' : ''}`} data-testid={`gpc-${g.key}`}>
            <label className="gpc-tick">
              <input type="checkbox" checked={on.has(g.key)} onChange={() => toggle(g.key)} data-testid={`gpc-on-${g.key}`} />
              <span className="gpc-name">{g.label}<small>{g.kind === 'app' ? 'on phones' : 'in the room'}</small></span>
            </label>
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
