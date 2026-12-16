// The host's console: top strip, turn panel, players / gifts / records, and the sidebar. The TV (tv.html)
// gets its own stage for the main game instead (host/TvStage.tsx); the overlays below are shared.
import { keepsScore } from '../core/classic';
import { Door } from './Door';
import { useState } from 'react';
import { ArenaFull } from './ArenaFull';
import { PartyFull, partyGameOn } from './WhackStage';
import type { ReactNode } from 'react';
import { giftless, wrappedGifts } from '../core/rules';
import { partyStandings } from '../core/scoring';
import { minCost } from '../core/settings';
import type { Game } from '../core/types';
import { Avatar, avatarColor } from '../ui/avatar';
import { Recap } from '../ui/Recap';
import { finaleDue } from '../ui/clock';
import { useServerNow } from '../net/hooks';
import { HandoverStrip } from './HandoverStrip';
import { playsIn } from '../net/seats';
import { DuelModal } from './DuelModal';
import { DuelVerdict } from './DuelVerdict';
import { useHost } from './HostContext';
import { Modal, ModalCtx } from './Modal';
import { Sidebar } from './Sidebar';
import { TurnPanel } from './TurnPanel';
import { TvStage } from './TvStage';
import { useHostAutomation } from './useHostAutomation';
import { Icon } from '../ui/icons';
import { GiftBox, NaughtyDots, naughtyOf } from '../ui/GiftBox';
import { callWorthWords } from '../ui/notes';
import { SoundToggle } from '../ui/SoundToggle';
import { usePartySound, useTapSound } from '../ui/usePartySound';

/** The night's finale, once the last duel's verdict has had its moment: the show on the shared screen; on the console
 *  the recap as a card to open (and save as a picture), beside the final tally in the turn panel. */
function Finale() {
  const { game, tv } = useHost();
  const now = useServerNow(500);
  return finaleDue(game, now) && keepsScore(game) ? <Recap game={game} where={tv ? 'tv' : 'console'} /> : null;   // (plain classic keeps no score: no podium, only who got what)
}

/** The shared screen hears the table's party moments (ui/partySound.ts); the console hears only its own button taps.
 *  Its own component: the room's clock ticks here, not in the whole screen. */
function TvPartySound() {
  const { game } = useHost();
  usePartySound(game, { kind: 'tv' });
  return null;
}
function ConsoleTaps() {
  useTapSound('party.hostTap');
  return null;
}

/** The turn's state in words a guest would use (the strip's Phase cell). */
const PHASE_WORDS: Record<string, string> = {
  main: 'Between turns', ended: 'Game over', endgame: 'Misfit Lottery', bidding: 'Sealed bids', reveal: 'Bids revealed', yield_choice: 'Fight or yield', duel_pending: 'Duel coming',
  yield_pending: 'Yield duel coming', tiebreaker_pending: 'A tie', duel: 'Duel', reprisal: 'Reprisal', minigame_party: 'Party game', minigame_draw_off: 'AI Art Critic', minigame_arena: 'Mini-game',
  classic_choice: 'Open or steal', classic_final: 'The last swap',
  endgame_choice: 'Steal or auction', endgame_steal_select: 'Picking a gift to steal', endgame_bidding: 'Auction bids', endgame_reveal: 'Auction revealed', endgame_nobids: 'No bids',
};

/** The console inside the host's phone (the Host tab next to their own game): player.html frames it. */
const EMBEDDED = new URLSearchParams(location.search).get('embedded') === '1';

export function GameScreen({ onExit }: { onExit: () => void }) {
  const [modal, setModal] = useState<ReactNode | null>(null);
  const { game, tv } = useHost();
  useHostAutomation();
  // the games, the duel and its verdict are the shared screen's; the console is for the host's duties (NowPlaying.tsx)
  const arenaOn = game.currentTurn?.phase === 'minigame_arena' && !!game.arenaView;
  const partyOn = partyGameOn(game);                              // Whack-an-Elf and Sketch-Off fill the screen like a runtime game
  return (
    <ModalCtx.Provider value={setModal}>
      {tv ? <div id="game-screen" className="tv-screen"><TvStage /></div> : (
      <div id="game-screen">
        <Strip />
        <div className="container">
          <div className="main-area">
            <Door />
            <TurnPanel />
            <HandoverStrip />
            {/* the mascots' own place (ui/mascots.ts): in the page's flow, so a bubble never lies over a control */}
            <div data-mascot-slot="console" />
            <PartyScoreCard />
            <PlayersCard />
            <GiftsCard />
            <Records />
          </div>
          <Sidebar onExit={onExit} />
        </div>
      </div>
      )}
      <Modal content={modal} onClose={() => setModal(null)} />
      {tv ? <TvPartySound /> : <ConsoleTaps />}
      {tv && <DuelModal />}
      {tv && <DuelVerdict />}
      {tv && <HandoverStrip />}
      <Finale />
      <div className="coin-animation-container" id="coin-animation-container" />
      {tv && (arenaOn ? <ArenaFull /> : partyOn ? <PartyFull /> : null)}
    </ModalCtx.Provider>
  );
}

function Strip() {
  const { game, room, tv } = useHost();
  const raw = (game.currentTurn?.phase || game.phase || 'lobby').replace(/_/g, ' ');
  const pot = game.currentTurn?.pot || 0;
  const inDuel = (game.currentTurn?.phase || '').includes('duel');
  return (
    <div className="f6-strip host-strip">
      <div className="cell brand-cell"><img src="ydmark.png" alt="" /><span className="brand-name f6-disp">YuleDuel</span></div>
      <div className="cell"><span className="k">Phase</span><span className="v f6-num" id="strip-phase">{PHASE_WORDS[raw.toLowerCase().replace(/ /g, '_')] || raw.charAt(0).toUpperCase() + raw.slice(1).toLowerCase()}</span></div>
      <div className="cell minor"><span className="k">Players</span><span className="v f6-num"><span id="connected-count">{Object.keys(game.players || {}).length}</span></span></div>
      <div className="cell minor"><span className="k">Gifts left</span><span className="v f6-num" id="strip-gifts">{wrappedGifts(game)}</span></div>
      <div className={`cell pot-cell${inDuel && pot > 0 ? '' : ' hidden'}`} id="strip-pot-cell"><span className="k">Pot</span><span className="v f6-num" id="strip-pot">{pot} ◆</span></div>
      {!EMBEDDED && <SoundToggle />}
      <div className="cell room-cell"><span className="k">Room code</span><span className="v f6-num" id="strip-room">{room}</span></div>
      {!tv && !EMBEDDED && (playsIn(room)
        ? <span className="cell seat-cell"><a className="seat-switch" href="player.html?rejoin=1&tab=game" data-testid="to-player">🎮 My player screen</a></span>
        : <span className="cell seat-cell"><a className={`seat-switch${game.phase === 'lobby' ? ' mo-nudge' : ''}`} href={`player.html?room=${room}`} data-testid="join-as-player">🎮 Join as a player too</a></span>)}
    </div>
  );
}

function PlayersCard() {
  const { game, cfg } = useHost();
  if (game.phase === 'lobby') return null;
  const players = Object.entries(game.players || {});
  return (
    <div className="card" id="card-players">
      <div className="card-title">Players</div>
      <div className="players-grid" id="players-grid">
        {players.length === 0
          ? <div style={{ color: 'var(--text-muted)', gridColumn: '1/-1', textAlign: 'center', padding: '2rem' }}>Waiting for players to join...</div>
          : players.map(([id, p]) => (
            <div key={id} className={`player-card ${game.currentTurn?.activePlayerId === id ? 'active' : ''}`} data-player-id={id}>
              <Avatar name={p.name} avatar={p.avatar} size={34} />
              <div className="who"><div className="nm">{p.name}</div><div className={`sub${p.giftId ? ' gift' : ''}`}>{p.giftId ? 'Has gift' : 'In bag'}</div></div>
              {cfg.publicChips && <span className="roster-chips"><span className="f6-coin" /> {p.chips}</span>}
            </div>
          ))}
      </div>
    </div>
  );
}

function GiftsCard() {
  const { game, cfg } = useHost();
  const gifts = Object.entries(game.gifts || {}).sort(([, a], [, b]) => {
    const am = a.ownerId === 'misfit', bm = b.ownerId === 'misfit';
    if (am !== bm) return am ? 1 : -1;
    return am ? (a.misfitOrder || 0) - (b.misfitOrder || 0) : 0;
  });
  if (!gifts.length) return null;
  return (
    <div className="card" id="card-gifts">
      <div className="card-title">Gifts</div>
      <div className="gifts-grid" id="gifts-grid">
        {gifts.map(([id, g]) => {
          const misfit = g.ownerId === 'misfit';
          const lvl = naughtyOf(g.naughtyLevel);
          const cost = minCost(cfg, g.naughtyLevel);
          return (
            <div key={id} className={`gift-card ${misfit ? 'misfit' : ''} ${game.currentTurn?.giftId === id ? 'contested' : ''}`}>
              <GiftBox mini color={avatarColor(g.name)} />
              <div className="gift-lines">
                <div className="gift-name">{g.name}</div>
                <div className="gift-owner">{misfit ? <><Icon name="teddy" /> Misfit pile</> : game.players?.[g.ownerId]?.name || 'Unknown'} · min {cost} chip{cost > 1 ? 's' : ''}</div>
              </div>
              <span className="f6-chip naughty-meter" title={`Naughty ${lvl}`}><NaughtyDots level={lvl} /></span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** The overall leaderboard: Party Score (party points + correct duel calls + duels fought); the top is the Party MVP. */
function PartyScoreCard() {
  const { game } = useHost();
  if (game.phase === 'lobby' || game.phase === 'ended' || !keepsScore(game)) return null;   // (plain classic keeps no score)
  const table = partyStandings(game.players);
  if (!table.length) return null;
  const leader = table[0].score > 0;
  return (
    <div className="card" id="card-party-score">
      <div className="card-title">Party Score</div>
      <div className="f6-cap" style={{ marginBottom: 10 }}>Party games + correct duel calls + duels fought. Top score is the Party MVP.</div>
      <div className="f6-rows">
        {table.map((r) => (
          <div key={r.id} className={`f6-row${leader && r.place === 1 ? ' top' : ''}`} data-player-id={r.id}>
            <span className="rank f6-num">{String(r.place).padStart(2, '0')}</span>
            <Avatar name={r.name} avatar={game.players?.[r.id]?.avatar} />
            <div className="who">
              <div className="nm">{r.name}{leader && r.place === 1 && <> <Icon name="crown" /></>}</div>
              <div className="sub">{r.points} party pt{r.points === 1 ? '' : 's'} · {r.calls} correct call{r.calls === 1 ? '' : 's'} · {r.duels} duel{r.duels === 1 ? '' : 's'}</div>
            </div>
            <div className="stat"><div className="big">{r.score}</div><div className="small">score</div></div>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Duel records (who's good at duelling) + the betting leaderboard (who calls duels right). */
function Records() {
  const { game } = useHost();
  if (game.phase === 'lobby') return null;
  const duels = rows(game, 'duelWins', 'duelLosses').sort((a, b) => (Math.abs(b.ratio - a.ratio) > 0.1 ? b.ratio - a.ratio : b.total - a.total));
  const votes = rows(game, 'votingWins', 'votingLosses').map((r) => ({ ...r, weighted: r.ratio * (Math.log(r.total + 1) / Math.log(10)) + (r.w - r.l) * 0.1 }))
    .sort((a, b) => (Math.abs(b.weighted - a.weighted) > 0.01 ? b.weighted - a.weighted : Math.abs(b.ratio - a.ratio) > 0.1 ? b.ratio - a.ratio : b.total - a.total));
  if (!duels.length && !votes.length) return null;
  const list = (rs: ReturnType<typeof rows>, sub: (r: ReturnType<typeof rows>[0]) => string, label: string, crown = false) => (
    <div className="f6-rows">
      {rs.map((r, i) => (
        <div key={r.id} className={`f6-row${i === 0 ? ' top' : ''}`}>
          <span className="rank f6-num">{String(i + 1).padStart(2, '0')}</span>
          <Avatar name={r.name} avatar={game.players?.[r.id]?.avatar} />
          <div className="who"><div className="nm">{r.name}{crown && i === 0 && <> <Icon name="crown" /></>}</div><div className="sub">{sub(r)}</div></div>
          <div className="stat"><div className="big" style={{ color: r.ratio >= 50 ? 'var(--accent2)' : 'var(--accent)' }}>{r.ratio}%</div><div className="small">{label}</div></div>
        </div>
      ))}
    </div>
  );
  return (
    <div className="card-duo" id="card-duo">
      {duels.length > 0 && (
        <div className="card" id="card-duel-records">
          <div className="card-title">Duel records</div>
          <div className="f6-cap" style={{ marginBottom: 10 }}>Use this when voting on duel winners</div>
          <div id="player-performance-container">{list(duels, (r) => `${r.w}W, ${r.l}L · ${r.total} duel${r.total > 1 ? 's' : ''}`, 'win rate')}</div>
        </div>
      )}
      {votes.length > 0 && (
        <div className="card" id="card-betting">
          <div className="card-title">Betting leaderboard</div>
          <div id="voting-leaderboard-container">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8, marginBottom: 10 }}>
              <span className="f6-chip tint"><Icon name="medal" /> Each correct call = {callWorthWords(Object.keys(game.players || {}).length)} of Party Score</span>
              <span className="f6-cap" style={{ fontSize: 9 }}>win % × participation</span>
            </div>
            {list(votes, (r) => `${r.w}–${r.l} record · ${r.total} vote${r.total > 1 ? 's' : ''}`, 'correct', true)}
          </div>
        </div>
      )}
    </div>
  );
}

function rows(game: Game, winKey: 'duelWins' | 'votingWins', lossKey: 'duelLosses' | 'votingLosses') {
  return Object.entries(game.players || {}).map(([id, p]) => {
    const w = p[winKey] || 0, l = p[lossKey] || 0, total = w + l;
    return { id, name: p.name, w, l, total, ratio: total ? parseFloat(((w / total) * 100).toFixed(1)) : 0 };
  }).filter((r) => r.total > 0);
}

export { giftless };
