// The Game Lab's picker (the lobby's controls): which mini-game, who plays, how (the modes this game
// supports with that many players), and the two duelists or captains where the mode has them.
// Practice only: nothing is won or lost (core/minigames/lab.ts).
import { useEffect, useRef, useState } from 'react';
import type { MatchMode } from '../core/minigames/contracts';
import { CRITIC_TEST, defaultLabMode, isPartyGame, labGames, labModes, NEEDS_DUELISTS, partyFits, previewsOn } from '../core/minigames/lab';
import { getDef } from '../core/minigames/registry';
import { BOT_SKILLS, botSkill, levelSet } from '../core/bots';
import { Glyphs } from '../ui/icons';
import { CriticControls } from './CriticControls';
import { useHost } from './HostContext';

const MODE_NAMES: Record<MatchMode, string> = {
  direct_duel: 'Head to head (two duelists)',
  party_with_duelists: 'Everyone plays, two duelists',
  free_for_all: 'Free for all (practice, no duel)',
  captain_teams: 'Two captains, two teams',
  cooperative: 'Everyone together',
};
const field = { width: '100%', padding: '0.6rem', borderRadius: 8, border: '1px solid var(--border)', background: 'var(--bg-card-hover)' };

/** The bots' five levels (core/bots.ts), in words. */
const SKILL_WORDS = ['Beginner', 'Casual', 'Decent', 'Good', 'Expert'];

export function LabModal({ onClose }: { onClose: () => void }) {
  const { game, send, cfg } = useHost();
  const games = labGames(previewsOn(game));   // (the prototypes only where the server allows them)
  const everyone = Object.entries(game.players || {}).filter(([, p]) => p.connected !== false);
  const [gameId, setGameId] = useState(games.find((d) => d.id === 'reindeer_ring_toss')?.id ?? games[0]?.id ?? '');
  const [picked, setPlayers] = useState<string[]>(everyone.map(([id]) => id));
  // someone who arrives while this is open (a bot just added, a phone joining) is in; someone who left is out
  const known = useRef(new Set(everyone.map(([id]) => id)));
  const here = everyone.map(([id]) => id).join(',');
  useEffect(() => {
    const fresh = here.split(',').filter((id) => id && !known.current.has(id));
    fresh.forEach((id) => known.current.add(id));
    if (fresh.length) setPlayers((ps) => [...ps, ...fresh]);
  }, [here]);
  const players = picked.filter((id) => everyone.some(([e]) => e === id));
  const bots = everyone.filter(([, p]) => p.isBot).length;
  // (until the host chooses a level the bots play as the people in the game do: core/bots.ts `matched`)
  const skillWord = levelSet(game) ? SKILL_WORDS[botSkill(game) - 1] : 'Matched';
  const info = games.find((d) => d.id === gameId);
  const critic = gameId === CRITIC_TEST;   // the test of AI Art Critic: not a mini-game, so not among labGames
  const [draw, setDraw] = useState<'phone' | 'paper'>(cfg.criticDraw);
  const party = isPartyGame(gameId);
  const def = party || critic ? undefined : getDef(gameId);
  const modes = def ? labModes(def, players.length) : [];
  const [modePick, setMode] = useState<MatchMode | ''>('');
  const mode = modePick && modes.includes(modePick) ? modePick : def ? defaultLabMode(def, players.length) : undefined;
  const [duelPick, setDuel] = useState<string[] | null>(null);
  const duelists = duelPick && duelPick.every((id) => players.includes(id)) ? duelPick : [players[0], players[1]];   // default: the first two
  const needsDuel = critic || !!mode && NEEDS_DUELISTS.includes(mode);
  const toggle = (id: string) => setPlayers((ps) => (ps.includes(id) ? ps.filter((x) => x !== id) : [...ps, id]));
  const ok = critic ? players.length >= 2 && duelists[0] !== duelists[1] && duelists.every(Boolean) : party ? isPartyGame(gameId) && partyFits(gameId, players.length) : !!def && !!mode && (!needsDuel || (duelists[0] !== duelists[1] && duelists.every(Boolean)));
  const start = async () => {
    if (!ok) return;
    if (await send(critic ? { type: 'lab_start', gameId, players, duelists, draw } : party ? { type: 'lab_start', gameId, players } : { type: 'lab_start', gameId, players, mode, ...(needsDuel ? { duelists } : {}) })) onClose();
  };
  return (
    <div className="lab-modal" data-testid="lab-modal" style={{ textAlign: 'left' }}>
      <h2><Glyphs>🧪 Game Lab</Glyphs></h2>
      <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>Try a mini-game on the real phones and the shared screen. Practice only: no gifts, chips or points change hands.</p>
      <label style={{ display: 'block', margin: '0.75rem 0 0.35rem', fontWeight: 700 }} htmlFor="lab-game">Game</label>
      <select id="lab-game" data-testid="lab-game" value={gameId} onChange={(e) => setGameId(e.target.value)} style={field}>
        {games.map((d) => <option key={d.id} value={d.id} data-preview={d.preview ? 'true' : undefined}>{`${d.emoji} ${d.label}${d.preview ? ' (Prototype)' : ''}`}</option>)}
        <option value={CRITIC_TEST}>🎨 Test the AI critic</option>
      </select>
      {info?.preview && <div className="hint" role="note" data-testid="lab-prototype" style={{ marginTop: 4, fontWeight: 700 }}>Prototype: a game still being made, here to try the rules. It may be unfinished.</div>}
      {critic && <div className="hint" style={{ marginTop: 4 }}>Two people draw the same thing, then your AI critic judges and the review is read out, as in a real AI Art Critic duel. A good way to check your keys, the camera and the voice before the party. Keys you gave in Setup are used here too. It uses a little of your credit.</div>}
      {info && <div className="hint" style={{ marginTop: 4 }}>{info.rules}</div>}

      <div style={{ margin: '0.75rem 0 0.35rem', fontWeight: 700 }}>Who plays</div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.25rem 1rem' }}>
        {everyone.map(([id, p]) => (
          <label key={id} style={{ display: 'flex', gap: 6, alignItems: 'center', cursor: 'pointer' }}>
            <input type="checkbox" data-testid={`lab-player-${p.name}`} checked={players.includes(id)} onChange={() => toggle(id)} />{p.name}
          </label>
        ))}
        {!everyone.length && <span className="hint">Nobody has joined yet. Add a bot or two to watch a game on the shared screen.</span>}
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', alignItems: 'center', marginTop: '0.5rem' }}>
        <button type="button" className="btn btn-secondary" data-testid="lab-add-bot" style={{ padding: '0.4rem 0.8rem' }} onClick={() => send({ type: 'lab_add_bot' })}><Glyphs>🤖 Add a practice bot</Glyphs></button>
        {bots > 0 && <button type="button" className="btn btn-secondary" data-testid="lab-remove-bots" style={{ padding: '0.4rem 0.8rem' }} onClick={() => send({ type: 'lab_remove_bots' })}>Remove the bots</button>}
        <span className="hint" style={{ flex: '1 1 12rem' }}>Bots let you try a game on your own.{cfg.fullBots ? ' Start the real game and they stay and play it too.' : ' They leave when you start the game.'}</span>
      </div>
      {bots > 0 && (
        <label className="lab-skill" data-testid="lab-skill">
          <span className="lab-skill-k">How good are the bots?</span>
          <input type="range" min={1} max={BOT_SKILLS} step={1} value={botSkill(game)} data-testid="lab-skill-range" aria-valuetext={skillWord}
            onChange={(e) => send({ type: 'bot_skill', level: Number(e.target.value) })} />
          <span className="lab-skill-v" data-testid="lab-skill-word">{skillWord}</span>
          {!levelSet(game) && <span className="hint lab-skill-note" data-testid="lab-skill-note">They play as well as the people in the game, until you choose a level.</span>}
        </label>
      )}

      <label style={{ display: 'block', margin: '0.75rem 0 0.35rem', fontWeight: 700 }} htmlFor="lab-mode">How</label>
      {critic ? <>
        <select id="lab-mode" data-testid="lab-draw" value={draw} onChange={(e) => setDraw(e.target.value === 'paper' ? 'paper' : 'phone')} style={field}>
          <option value="phone">They draw on their phones</option>
          <option value="paper">They draw on real paper, then photograph it</option>
        </select>
        {players.length < 2 && <div className="hint" role="alert">It takes two artists. On your own? Add a practice bot: it draws too.</div>}
      </> : party ? (
        isPartyGame(gameId) && partyFits(gameId, players.length)
          ? <div className="hint">Everyone picked plays, each on their own phone.</div>
          : <div className="hint" role="alert">{info?.label} needs more players (add a bot).</div>
      ) : modes.length ? (
        <select id="lab-mode" data-testid="lab-mode" value={mode} onChange={(e) => setMode(e.target.value as MatchMode)} style={field}>
          {modes.map((m) => <option key={m} value={m}>{MODE_NAMES[m]}</option>)}
        </select>
      ) : <div className="hint" role="alert">{info?.label} can't be played with {players.length} {players.length === 1 ? 'player' : 'players'}.</div>}

      {needsDuel && players.length > 0 && (
        <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.75rem' }}>
          {[0, 1].map((i) => (
            <label key={i} style={{ flex: 1 }}>
              <span style={{ display: 'block', fontWeight: 700, marginBottom: 4 }}>{critic ? `Artist ${i + 1}` : mode === 'captain_teams' ? `Captain ${i ? 'B' : 'A'}` : `Duelist ${i + 1}`}</span>
              <select data-testid={`lab-duelist-${i}`} value={duelists[i]} onChange={(e) => { const n = [...duelists]; n[i] = e.target.value; setDuel(n); }} style={field}>
                {players.map((id) => <option key={id} value={id}>{game.players?.[id]?.name}</option>)}
              </select>
            </label>
          ))}
        </div>
      )}
      {needsDuel && players.length > 1 && duelists[0] === duelists[1] && <div className="hint" role="alert">Pick two different players.</div>}

      {critic && <div className="lab-critic"><CriticControls pickJudge /></div>}

      <div style={{ display: 'flex', gap: '0.5rem', marginTop: '1.25rem' }}>
        <button className="btn btn-primary" data-testid="lab-start" disabled={!ok} onClick={start}>▶ Start practice</button>
        <button className="btn btn-secondary" onClick={onClose}>Cancel</button>
      </div>
    </div>
  );
}
