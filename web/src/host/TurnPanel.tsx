// The console's turn panel: what is happening now, in words, and the host's buttons for it. A game, a duel or an
// unwrap is shown on the shared screen; here it is a status card (NowPlaying.tsx).
import { AheadCard } from './AheadCard';
import { FilmCard, PlayFilmLine } from './Film';
import { filmUp } from '../core/film';
import { GamesCard } from './GamesCard';
import { waitingFor } from '../core/ahead';
import { criticCompanyName, criticIdOf, criticInfo, needsCriticKey } from '../core/critics';
import { isClassic, stealable, styleOf, swappable, usesChips } from '../core/classic';
import { giftsAhead, missingPledges } from '../core/pledge';
import { MAX_BOTS } from '../core/bots';
import { canStart } from '../core/botplay';
import { ArenaNow, DuelButtons, DuelNow, LastDuelLine, PartyNow } from './NowPlaying';
import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import type { DrawOff } from '../core/drawoff';
import { consentLine, criticPlace, STUCK_MS } from '../core/drawoff';
import { arenaBadge, auctionLine, drawOffDone, partyBadge, partyInfo, tiebreakLabel } from '../core/labels';
import type { PartyGame } from '../core/party';
import { barUpAt, revealChart, revealedBids, revealOutcome } from '../core/reveal';
import { gambitTargets, reprisalTargets, stealTargets } from '../core/rules';
import { betweenTurns, bidProgress, giftOnTable, MYSTERY_GIFT } from '../core/turn';
import { minCost } from '../core/settings';
import { partyMvps, partyScore } from '../core/scoring';
import type { Game, Turn } from '../core/types';
import { chipWord, nameOf } from '../core/names';
import { sharedScreenUrl, useJoinUrl } from '../net/lan';
import { useQrSvg } from '../ui/qr';
import { overheardFor } from '../ui/overheard';
import { GiftBox, naughtyWord } from '../ui/GiftBox';
import { useServerNow } from '../net/hooks';
import { CriticLine } from '../ui/CriticLine';
import { secsLeft } from '../ui/clock';
import { Avatar, avatarColor } from '../ui/avatar';
import { FitName } from '../ui/FittedName';
import { useHost } from './HostContext';
import '../ui/motion.css';
import { duelAppInfo } from '../core/duelgame';
import { OptionList, useModal } from './Modal';
import { ConfirmDialog, NoticeDialog, useDeleteRoom, useDrawGift } from './Dialogs';
import { awaitedDuelists, pendingDuel } from '../core/duelready';
import type { ConfirmOptions } from './Dialogs';
import { Glyphs, Icon } from '../ui/icons';
import { StakesLines } from '../ui/Stakes';
import { exclaim, screenLine } from '../ui/quips/pick';

const nm = (game: Game, id?: string | null) => nameOf(game, id, 'Someone');

export interface Panel {
  badge?: string; badgeClass?: string; action?: ReactNode; details?: ReactNode;
  areaTitle?: string; area?: ReactNode; buttons?: ReactNode; lobby?: boolean;
}

export function TurnPanel() {
  const host = useHost();
  const setModal = useModal();
  const p = usePanel(host, setModal);
  return (
    <div className="card turn-panel" id="turn-panel">
      {!p.lobby && <span key={`b|${p.badge}`} className={`phase-badge mo-down ${p.badgeClass ?? ''}`} id="phase-badge"><Glyphs>{p.badge}</Glyphs></span>}
      {!p.lobby && <div key={`a|${p.badge}`} className="current-action mo-up" id="current-action"><Glyphs>{p.action}</Glyphs></div>}
      {!p.lobby && <div className="action-details" id="action-details">{p.details}</div>}
      {!p.lobby && !host.tv && <LastDuelLine />}
      {!host.tv && <FilmCard />}
      {p.lobby && <LobbyHero />}
      {!host.tv && typeof host.game.intro === 'number' && host.game.phase === 'main' && !host.game.currentTurn && <IntroCard />}
      {p.lobby && <AheadCard />}
      {p.lobby && <CriticKeyNote />}
      {p.lobby && <GamesCard />}
      <div id="bids-container" className={p.area ? '' : 'hidden'}>
        <div className="card-title" id="bids-container-title">{p.areaTitle ?? 'Bids'}</div>
        <div className="bids-grid" id="bids-grid">{p.area}</div>
      </div>
      {!host.tv && <div className="action-buttons" id="action-buttons">{p.buttons}</div>}
    </div>
  );
}

// --- the lobby ------------------------------------------------------------------------------

/** Before the start: AI Art Critic is in the game and the room holds no key for it (never given, or forgotten when
 *  the room was put away). A game with a day says so in its own card (AheadCard). */
function CriticKeyNote() {
  const { game, cfg, client, tv } = useHost();
  if (tv || waitingFor(game) != null || !needsCriticKey(cfg.duelAppGames, game.settings?.aiCriticBackend, client.critic?.ready)) return null;
  return (
    <div className="card critic-note" data-testid="critic-needs-key">
      <div className="card-title"><Icon name="critic" /> AI Art Critic has no key</div>
      <p className="ahead-line">{client.critic?.error ? 'The key it was given is not working.' : 'A key is never saved, and this game is holding none.'} Enter it in the <a href="#critic-card">AI critic card</a> on this page before you start. Without one, you pick the winner of an AI Art Critic duel yourself.</p>
    </div>
  );
}

/** The game has just started: the shared screen says what the Party Score is for, until the host moves on. */
function IntroCard() {
  const { send } = useHost();
  return (
    <div className="card critic-note" data-testid="intro-card">
      <div className="card-title"><Icon name="goat" /> The shared screen is explaining the Party Score</div>
      <p className="ahead-line">Give the room a moment to read it, then press Continue and the first name is drawn. It moves on by itself after a minute.</p>
      <button type="button" className="btn btn-gold" data-testid="intro-continue" style={{ marginTop: '.75rem' }} onClick={() => send({ type: 'intro_done' })}>Continue</button>
    </div>
  );
}

function LobbyHero() {
  const { game, room, send, cfg, tv } = useHost();
  const players = Object.entries(game.players || {});
  const real = players.filter(([, p]) => !p.isBot).length, bots = players.length - real;
  const waitingGifts = giftsAhead(game) ? missingPledges(game) : [];   // gifts entered beforehand: nobody starts without one
  const ready = canStart(game);                               // two real people (bots leave at the start, unless this server keeps them)
  const url = useJoinUrl(room);
  const svg = useQrSvg(url, { cellSize: 4, margin: 4 });
  return (
    <div id="qr-container" className="lobby-hero">
      <div className="lobby-hero-left">
        <span className="f6-chip tint2">● Live lobby</span>
        <div className="f6-cap lobby-kicker">Join the room</div>
        <h1 className="lobby-hero-title f6-disp fz-riso">Scan,<br />join,<br /><span className="hero-accent">duel.</span></h1>
        <div className="lobby-hero-tag" data-testid="lobby-tag">{screenLine('lobbyTagline', game)}</div>
        <div className="lobby-join-card f6-card f6-rise">
          <span className="fz-sticker yel lobby-sticker">{cfg.startingChips ?? 10} CHIPS EACH</span>
          <div id="qr-code" style={{ display: 'block' }} dangerouslySetInnerHTML={{ __html: svg }} />
          <div className="join-mid">
            <div className="f6-cap">Room code</div>
            <div className="room-code" id="room-code-display">{room}</div>
          </div>
          {!tv && <button className="btn btn-primary lobby-start-btn" id="btn-start-game" aria-label="Start Game" disabled={!ready || waitingGifts.length > 0}
            onClick={() => send({ type: 'start' })}>Start →</button>}
        </div>
        <div className="join-url" id="join-url">{url}</div>
        <p className="lobby-start-hint" id="lobby-start-hint">{!ready ? 'It takes at least 2 players to start' : waitingGifts.length ? `Waiting for a gift from ${waitingGifts.slice(0, 6).map((id) => nm(game, id)).join(', ')}${waitingGifts.length > 6 ? ` and ${waitingGifts.length - 6} more` : ''}` : tv ? 'Everyone in? The host starts the game.' : 'Everyone in? Hit Start.'}</p>
        {/* the room does not say whether a shared screen is watching, so this is always there in the lobby, small */}
        {!tv && (
          <p className="lobby-start-hint" data-testid="lobby-screen-hint" style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '6px 10px', marginTop: 6 }}>
            Put the shared screen where everyone can see it.
            <a className="btn btn-secondary" href={sharedScreenUrl('', room)} target="_blank" rel="noreferrer" data-testid="lobby-open-screen"
              style={{ padding: '5px 12px', fontSize: '.8rem', minHeight: 0, width: 'auto', textDecoration: 'none', border: '1px solid var(--line)', background: 'var(--surface)' }}>Open the shared screen</a>
          </p>
        )}
        {!tv && <PlayFilmLine />}
      </div>
      <div className="lobby-roster f6-card f6-rise">
        <div className="lobby-roster-head">
          <span className="roster-title">Players</span>
          <span className="f6-chip tint2" id="roster-count">{players.length} joined</span>
        </div>
        <div className="lobby-roster-list" id="lobby-roster-list">
          {players.length === 0 ? <div className="roster-empty">Waiting for players to join…</div> : players.map(([id, p]) => (
            <div className="roster-row" key={id}>
              <Avatar name={p.name} avatar={p.avatar} size={32} />
              <div className="who"><div className="nm">{p.name}</div><div className="sub">{p.isBot ? 'Bot' : 'Player'}</div></div>
              {cfg.publicChips && <span className="roster-chips"><span className="f6-coin" /> {p.chips}</span>}
              <span className="roster-ready">✓</span>
            </div>
          ))}
        </div>
        {/* seats for a table that is short of people, or a whole game on your own (the Game Lab has the same button) */}
        {!tv && (
          <div className="lobby-bots">
            <button type="button" className="btn btn-secondary" data-testid="lobby-add-bot" disabled={!!game.currentTurn || bots >= MAX_BOTS} onClick={() => send({ type: 'lab_add_bot' })}><Glyphs>🤖 Add a bot</Glyphs></button>
            {bots > 0 && <button type="button" className="btn btn-secondary" data-testid="lobby-remove-bots" disabled={!!game.currentTurn} onClick={() => send({ type: 'lab_remove_bots' })}>Remove the bots</button>}
            <p className="lobby-bots-hint" data-testid="lobby-bots-hint">{cfg.fullBots
              ? (bots > 0 ? 'Bots play the whole game: they bid, call duels and duel. Remove them for a real party.' : 'Short of people, or trying it alone? A bot takes a seat and plays.')
              : (bots > 0 ? 'Bots are for trying a game in the Game Lab. They leave when you start the game.' : 'Trying it alone? Add a bot or two, then open the Game Lab.')}</p>
          </div>
        )}
      </div>
    </div>
  );
}

// --- bids ---------------------------------------------------------------------------------

function SealedBids({ t }: { t: Turn }) {
  const { game, cfg, tv } = useHost();
  const { sitter, bidders: eligible, sealed: bidsIn, allIn } = bidProgress(game, t);
  const gift = giftOnTable(game, t);
  const submitted = bidsIn.length;
  const pct = eligible.length ? Math.round((submitted / eligible.length) * 100) : 0;
  return (
    <div className="sealed-grid">
      <div className="sealed-gift-card">
        <div className="fz-halftone sealed-halftone" />
        <span className="f6-chip tint sealed-chip">Contested</span>
        <div key={t.giftId || t.misfitId} className="sealed-gift-title f6-disp mo-slam">{gift.name}</div>
        <div className="sealed-gift-wrap">
          <GiftBox color={avatarColor(gift.named || 'gift')} />
          <span className="fz-sticker ink naughty-sticker">{naughtyWord(gift.naughty)}</span>
        </div>
        <div className="sealed-gift-help">Everyone but <strong>{nm(game, sitter) || 'the opener'}</strong> bids. {screenLine('bidHelp', game)}</div>
      </div>
      <div className="sealed-progress">
        <div className="sealed-progress-head">
          <span className="sealed-heading f6-disp" data-testid="sealed-heading">{screenLine(allIn ? 'allBidsIn' : 'lockingIn', game)}</span>
          <span className="sealed-count f6-disp fz-riso f6-num">{submitted}<span className="of">of {eligible.length}</span></span>
        </div>
        <div className="sealed-bar"><div className="sealed-bar-fill" style={{ width: `${pct}%` }} /></div>
        <div className="sealed-tiles">
          {Object.entries(game.players || {}).map(([id, p]) => {
            const sealed = bidsIn.includes(id);
            return (
              <div key={id} className={`sealed-tile${sealed ? ' is-sealed' : ''}`}>
                <Avatar name={p.name} avatar={p.avatar} size={28} />
                <div className="tile-who"><div className="tile-nm">{p.name}</div>{cfg.publicChips && <div className="tile-sub">{p.chips} chips</div>}</div>
                {id === sitter ? <span className="st opener">Opener</span>
                  : sealed ? <span className="st sealed mo-pop" data-testid={`sealed-${id}`}>{t.hostPeeked && !tv ? `👀 ${t.bids![id].amount}` : '✓ Sealed'}</span>
                  : <span className="st bidding">…bidding</span>}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

/** How many of a reveal's `count` bars are up: they rise one at a time (core/reveal.ts `barUpAt`), from the
 *  start again when `key` (the turn) changes. The console's chart and the TV's (host/TvScenes.tsx) both count with it. */
export function useBarsUp(count: number, key: string): number {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    setShown(0);
    const timers = Array.from({ length: count }, (_, i) => setTimeout(() => setShown(i + 1), barUpAt(i)));
    return () => timers.forEach(clearTimeout);
  }, [key, count]);
  return shown;
}

/** Bars rise one at a time; the outcome text waits for them. What is listed, who is top, tied or second: core/reveal.ts. */
function RevealChart({ t }: { t: Turn }) {
  const { game } = useHost();
  const r = revealedBids(game);
  const { bars: bids, rest: passed } = revealChart(r);
  const shown = useBarsUp(bids.length + passed.length, `${t.giftId}|${t.misfitId}|${t.openerId}`);
  if (!bids.length && !passed.length) return <div style={{ gridColumn: '1 / -1', color: 'var(--text-muted)' }}>No bids received</div>;
  const max = Math.max(1, r?.top ?? 0);
  // (as the TV says it: TOP BID, or TIED for every top bid when there is more than one, and SECOND; a pass is not a bar
  // but a name in the row underneath. It used to call one of a tie "CHALLENGER 1" while a party game was still to
  // settle it, and stood each pass as a dark slab with a dash.)
  const tiedTop = !!r?.tie;
  return (
    <>
    <div className="reveal-chart">
      {bids.map((bid, i) => {
        const pid = bid.id, isTop = bid.top, runner = !!bid.runner;
        return (
          <div key={pid} className={`reveal-col${i < shown ? ' shown' : ''}`} style={{ ['--h' as string]: `${((bid.amount / max) * 70 + 14).toFixed(1)}%` }}>
            {isTop ? <span className="fz-sticker reveal-sticker"><Icon name="crown" /> {tiedTop ? 'TIED' : 'TOP BID'}</span>
              : runner ? <span className="fz-sticker yel reveal-sticker">SECOND</span>
              : <span className="reveal-sticker-spacer" />}
            <div className={`reveal-bar ${isTop ? 'winner' : runner ? 'runner' : ''}`}><span className="reveal-amount f6-disp f6-num">{bid.amount}</span></div>
            <div className="reveal-meta">
              <Avatar name={nm(game, pid)} avatar={game.players?.[pid]?.avatar} />
              <div className="reveal-name">{nm(game, pid)}</div>
              <div className="reveal-sub f6-cap"><span className="when-sealed">sealed</span><span className="when-shown">{`${bid.amount} chip${bid.amount > 1 ? 's' : ''}`}</span></div>
            </div>
          </div>
        );
      })}
    </div>
    {passed.length > 0 && (
      <div className={`reveal-passes${passed.length <= shown - bids.length ? ' shown' : ''}`} data-testid="reveal-passes">
        <span className="f6-cap">{bids.length ? 'Passed' : 'Everyone passed'}</span>
        {passed.map(({ id: pid }) => <span key={pid} className="reveal-pass"><Avatar name={nm(game, pid)} avatar={game.players?.[pid]?.avatar} size={22} />{nm(game, pid)}</span>)}
      </div>
    )}
    </>
  );
}

/** The host names the drawn player's gift for them (someone without their phone). */
function NameForThem() {
  const { send } = useHost();
  const [name, setName] = useState('');
  const go = () => { if (name.trim()) void send({ type: 'name_gift', name: name.trim() }); };
  return (
    <form style={{ display: 'flex', gap: '.5rem' }} onSubmit={(e) => { e.preventDefault(); go(); }}>
      <input className="input" data-testid="host-name-gift" maxLength={40} placeholder="The gift's name" value={name} onChange={(e) => setName(e.target.value)} style={{ flex: 1 }} />
      <button className="btn btn-primary" data-testid="host-name-gift-submit" disabled={!name.trim()} type="submit">Name it</button>
    </form>
  );
}

/** A duel about to start: it waits for its two duelists' Ready on their phones (core/duelready.ts), not for this console;
 *  the button beside it starts it now (a duelist who cannot use their phone). */
function DuelReadyLine({ children }: { children: ReactNode }) {
  const { game } = useHost();
  const pd = pendingDuel(game);
  if (!pd) return <>{children}</>;
  const waiting = awaitedDuelists(game, pd);
  return (
    <div className="waiting-block" data-testid="duel-ready-line">
      <div style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '1rem', background: 'var(--bg-card-hover)', borderRadius: 8, marginBottom: '0.75rem' }}>
        <div style={{ fontSize: '1.1rem', marginBottom: '0.35rem' }}>{waiting.length ? <>📱 Waiting for {waiting.map((id) => nm(game, id)).join(' and ')} to press Ready</> : 'Both ready: here comes the duel'}</div>
        <div style={{ fontSize: '0.85rem' }}>The duel starts when both duelists are ready on their phones.</div>
      </div>
      {waiting.length > 0 && children}
    </div>
  );
}

const Waiting = ({ who, what, override }: { who: string; what: string; override: ReactNode }) => (
  <div className="waiting-block">
    <div style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '1rem', background: 'var(--bg-card-hover)', borderRadius: 8, marginBottom: '0.75rem' }}>
      <div style={{ fontSize: '1.2rem', marginBottom: '0.5rem' }}>📱 Waiting for {who === 'Opener' ? 'Opener' : 'Player'}...</div>
      <div style={{ fontSize: '0.85rem' }}>{what}</div>
    </div>
    <details style={{ marginTop: '0.5rem' }}>
      <summary style={{ cursor: 'pointer', color: 'var(--text-muted)', fontSize: '0.85rem' }}>🔧 Manual Override (if {who === 'Opener' ? 'opener' : 'player'} can't use phone)</summary>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginTop: '0.75rem' }}>{override}</div>
    </details>
  </div>
);

// --- which panel for which moment -------------------------------------------------------------

function usePanel(host: ReturnType<typeof useHost>, setModal: ReturnType<typeof useModal>): Panel {
  const { game, send, cfg, room } = host;
  const t = game.currentTurn;
  const close = () => setModal(null);
  const ask = (o: ConfirmOptions) => setModal(<ConfirmDialog key={Date.now()} {...o} onClose={close} />);
  const tell = (title: string, body?: string) => setModal(<NoticeDialog key={Date.now()} title={title} body={body} onClose={close} />);
  const drawGift = useDrawGift();
  const deleteRoom = useDeleteRoom();

  if (!t) {
    if (game.phase === 'lobby') return { lobby: true };
    if (filmUp(game)) return { badge: 'HOW TO PLAY', badgeClass: 'bidding', action: 'Eyes on the shared screen', details: 'The first name is drawn after the film.' };
    if (game.phase === 'main') {
      const { next, bag, wrapped } = betweenTurns(game)!;
      if (next === 'draw') {
        return {
          badge: 'READY', badgeClass: 'bidding', action: `🎅 ${screenLine('betweenTurns', game)}`,
          details: `${bag} player${bag > 1 ? 's' : ''} in the bag, ${wrapped} gift${wrapped > 1 ? 's' : ''} to open.`,
          // (the button that starts a turn, on the panel that says it is time for one: not only in the Controls card)
          buttons: <button className="btn btn-gold" data-testid="draw-here" onClick={drawGift}><Glyphs>🎅 Draw from Santa's Sack</Glyphs></button>,
          areaTitle: 'Next up',
          area: (
            <div className="unwrap-tease">
              <div className="sealed-gift-wrap">
                <GiftBox color="var(--accent2)" />
                <span className="fz-sticker unwrap-sticker f6-wiggle">{screenLine('unwrapSticker', game).toUpperCase()}</span>
              </div>
              <div className="overheard-bar"><span className="fz-sticker yel">OVERHEARD</span><em>{overheardFor(room, wrapped, bag)}</em></div>
            </div>
          ),
        };
      }
      if (next === 'endgame') return { badge: 'READY', badgeClass: 'bidding', action: '🎰 All gifts opened!', details: `${bag} player${bag > 1 ? 's' : ''} still need gifts. Start the Endgame!`,
        buttons: <button className="btn btn-gold" data-testid="endgame-here" onClick={() => send({ type: 'endgame' })}><Glyphs>🎰 Start the Endgame</Glyphs></button> };
      return { badge: 'READY', badgeClass: 'bidding', action: '✅ Everyone has a gift!', details: 'The game is complete, or you can continue with more rounds.' };
    }
    if (game.phase === 'endgame') return { badge: 'ENDGAME', badgeClass: 'duel', action: '🎰 Misfit Lottery', details: 'Giftless players compete for misfit gifts!' };
    return { ...finalTally(game), buttons: <><button className="btn btn-primary" data-testid="play-again" onClick={() => ask({ title: 'Play again with the same people?', body: 'Everyone goes back to the lobby in their seats. Gifts, chips and scores start again.', confirm: 'Play again', onConfirm: () => send({ type: 'admin_play_again' }) })}>🔁 Play again with the same people</button>
      <button className="btn btn-secondary" data-testid="delete-room-final" onClick={deleteRoom}>Delete this room now</button></> };
  }

  switch (t.phase) {
    case 'unwrapping':
      return {
        badge: '🎁 UNWRAPPING', badgeClass: 'bidding',
        action: <>{nm(game, t.openerId)} was drawn from the sack</>,
        details: <>Their gift is being unwrapped on the shared screen and the phones. {isClassic(game) ? 'Then their go is over.' : 'The bidding opens by itself.'}</>,
        buttons: <button className="btn btn-secondary" data-testid="skip-unwrap" onClick={() => send({ type: 'skip_unwrap' })}>{isClassic(game) ? 'Move on' : 'On to the bids'}</button>,
      };
    case 'naming':
      return {
        badge: '🎁 UNWRAPPING', badgeClass: 'bidding',
        action: <>{nm(game, t.openerId)} was drawn from the sack</>,
        details: <>They name the gift they unwrapped on their phone{isClassic(game) ? '.' : ', then the bidding opens.'}</>,
        buttons: <Waiting who="Player" what={`${nm(game, t.openerId)} is naming the gift on their device`} override={<NameForThem />} />,
      };
    case 'bidding':
      return {
        badge: '🎯 SEALED BIDS', badgeClass: 'bidding',
        action: <><span className="f6-chip tint" style={{ verticalAlign: 'middle', marginRight: 10 }}>{screenLine('drawnKicker', game)}</span>{nm(game, t.activePlayerId)} opened a gift!</>,
        area: <SealedBids t={t} />,
        buttons: <>
          <button className="btn btn-gold" data-testid="reveal-bids" onClick={() => send({ type: 'reveal' })}><Icon name="eye" /> Reveal All Bids</button>
          {!t.hostPeeked && <button className="btn btn-secondary" data-testid="peek-bids" title="Shows the bids on this console only; the table's log says you looked"
            onClick={() => ask({ title: 'Peek at the sealed bids?', body: 'Only this console shows them, and the log tells the table you looked.', confirm: 'Peek', onConfirm: () => send({ type: 'admin_peek_bids' }) })}>👀 Peek</button>}
          <button className="btn btn-secondary" onClick={() => send({ type: 'skip_bidding' })}>⏭️ No Bids (Skip)</button>
        </>,
      };

    case 'reveal': {
      const revealTitle = screenLine('revealTitle', game).split('|');
      const base: Panel = {
        badge: '✉ REVEAL', badgeClass: 'reveal',
        action: <><span className="f6-chip tint" style={{ verticalAlign: 'middle', marginRight: 10 }}><Icon name="envelope" /> {screenLine('revealKicker', game)}</span>{revealTitle[0]} <span style={{ color: 'var(--accent)' }}>{revealTitle[1]}</span></>,
        area: <RevealChart t={t} />,
      };
      const o = revealOutcome(game);
      const opener = nm(game, t.openerId);
      if (!o) return base;
      const c1 = o.challenger, top = o.top;
      if (o.kind === 'nobids') {
        return {
          ...base,
          details: <>{o.auction ? 'Nobody bid for the Misfit.' : screenLine('noBidsTitle', game)}</>,
          buttons: <Waiting who="Opener" what={`${opener} is choosing on their device`} override={<>
            <button className="btn btn-primary" data-testid="override-keep" onClick={() => send({ type: 'keep' })}><Icon name="check" /> Opener Keeps Gift</button>
            <button className="btn btn-gold" onClick={() => {
              const targets = gambitTargets(game, t.giftId, t.openerId!);
              if (!targets.length) return tell('No other gifts to challenge', `${opener} keeps the gift: there is nothing else on the table yet.`);
              setModal(<OptionList title="😈 Grump's Gambit" intro={`${opener} can challenge anyone's gift!`} onCancel={close}
                options={targets.map(([id, g]) => {
                  const cost = minCost(cfg, g.naughtyLevel);
                  return { key: id, title: g.name, desc: `Owner: ${nm(game, g.ownerId)} • Cost: ${cost} chip${cost > 1 ? 's' : ''}`, onPick: () => { close(); send({ type: 'gambit', giftId: id }); } };
                })} />);
            }}><Icon name="gambit" /> Grump's Gambit</button>
          </>} />,
        };
      }
      if (o.kind === 'tie') {
        return {
          ...base,
          details: <>
            <strong style={{ color: 'var(--accent-gold)' }}>{o.n === 2 ? 'A tie!' : `A ${o.n}-way tie!`}</strong>{' '}
            {o.n} players bid {chipWord(top)}. A party game settles it.
          </>,
          buttons: <Waiting who="Opener" what={`${opener} is choosing on their device`} override={<>
            <button className="btn btn-primary" data-testid="override-fight" onClick={() => send({ type: 'fight' })}><Icon name="duel" /> Opener Fights → Party Game picks 1</button>
            {o.n === 2
              ? <button className="btn btn-gold" data-testid="override-yield" onClick={() => send({ type: 'yield' })}><Icon name="run" /> Opener Yields → the 2 fight</button>
              : <button className="btn btn-gold" data-testid="override-yield" onClick={() => send({ type: 'yield' })}><Icon name="run" /> Opener Yields → Party Game picks 2</button>}
          </>} />,
        };
      }
      if (o.kind === 'second') {
        return {
          ...base,
          details: <>Highest bid: <strong>{nm(game, c1)}</strong> ({chipWord(top)}). Second: {nm(game, o.second)}.</>,
          buttons: <Waiting who="Opener" what={`${opener} is choosing on their device`} override={<>
            <button className="btn btn-primary" data-testid="override-fight" onClick={() => send({ type: 'fight' })}><Icon name="duel" /> Duel: {nm(game, c1)} vs Opener</button>
            <button className="btn btn-secondary" data-testid="override-yield" onClick={() => send({ type: 'yield' })}><Icon name="run" /> Opener Yields</button>
          </>} />,
        };
      }
      return {
        ...base, details: `Highest bid: ${nm(game, c1)} (${chipWord(top)})`,
        buttons: <DuelReadyLine><button className="btn btn-secondary" data-testid="start-duel" onClick={() => send({ type: 'start_duel' })}><Icon name="duel" /> Start now</button></DuelReadyLine>,
      };
    }

    case 'yield_choice': {
      const a = nm(game, t.selectedC1), b = nm(game, t.selectedC2);
      return {
        badge: '🎲 TOP BIDDERS', badgeClass: 'reveal', action: `${a} & ${b} Selected!`,
        details: <>Both bid {t.bids?.[t.selectedC1!]?.amount || 0} chips.<br /><span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Waiting for {nm(game, t.openerId)} to choose: Fight or Yield?</span></>,
        buttons: <Waiting who="Opener" what={`${nm(game, t.openerId)} is choosing on their device`} override={<>
          <button className="btn btn-primary" data-testid="override-fight" onClick={() => send({ type: 'fight' })}><Icon name="duel" /> Tiebreaker → Winner vs Opener</button>
          <button className="btn btn-gold" data-testid="override-yield" onClick={() => send({ type: 'yield' })}><Icon name="run" /> Opener Yields → {a} vs {b}</button>
        </>} />,
      };
    }

    case 'duel_pending':
      return {
        badge: '⚔️ DUEL', badgeClass: 'duel',
        action: <span className="f6-chip tint" style={{ verticalAlign: 'middle', marginRight: 10 }}>Opener chose to fight</span>,
        details: <div className="duel-pending-row">
          <Avatar name={nm(game, t.challengerId)} avatar={game.players?.[t.challengerId!]?.avatar} size={52} />
          <span className="dp-side f6-disp" style={{ color: 'var(--accent)' }}><FitName name={nm(game, t.challengerId)} chars={11.5} lines={2} upper /></span>
          <span className="dp-vs f6-disp fz-riso f6-wiggle">VS</span>
          <span className="dp-side f6-disp" style={{ color: 'var(--accent2)' }}><FitName name={nm(game, t.openerId)} chars={11.5} lines={2} upper /></span>
          <Avatar name={nm(game, t.openerId)} avatar={game.players?.[t.openerId!]?.avatar} size={52} />
        </div>,
        buttons: <DuelReadyLine><button className="btn btn-secondary" data-testid="start-duel" onClick={() => send({ type: 'start_duel' })}><Icon name="duel" /> Start now</button></DuelReadyLine>,
      };

    case 'yield_pending':
      return {
        badge: '🏃 YIELD', badgeClass: 'reveal', action: `${nm(game, t.openerId)} chose to YIELD!`,
        details: <>{nm(game, t.yieldC1)} vs {nm(game, t.yieldC2)} will fight for the gift directly (both pay half their bids).</>,
        buttons: <DuelReadyLine><button className="btn btn-secondary" data-testid="start-yield-duel" onClick={() => send({ type: 'start_yield_duel' })}><Icon name="run" /> Start now</button></DuelReadyLine>,
      };

    case 'tiebreaker_pending': {
      // Ties are whole-table party games; they start themselves (useHostAutomation)
      const label = tiebreakLabel(game);
      return { badge: '⚖️ TIEBREAKER', badgeClass: 'duel', action: `🎉 Starting ${label}…`, details: 'Everyone plays. The tied bidder who finishes higher wins the tie.' };
    }

    case 'duel': {
      const gift = giftOnTable(game, t);
      return {
        badge: t.isTiebreak ? '⚖️ TIEBREAK' : '⚔️ DUEL', badgeClass: 'duel',
        action: `${nm(game, t.challengerId)} vs ${nm(game, t.defenderId)}`,
        details: <>
          {t.isTiebreak ? <span style={{ color: 'var(--accent-gold)' }}>The winner goes on to duel for the gift.</span> : <>Fighting for: "<strong>{gift.name}</strong>"</>}
          <DuelNow />
        </>,
        buttons: <DuelButtons t={t} />,
      };
    }

    case 'classic_choice': case 'classic_final': {
      const who = nm(game, t.activePlayerId), last = t.phase === 'classic_final';
      const duels = styleOf(game) === 'classic_duels';
      const gifts = last ? swappable(game, t.activePlayerId!) : stealable(game, t.activePlayerId!, t);
      const verb = last ? 'swap' : 'steal';
      return {
        badge: last ? '🔄 LAST SWAP' : '🎁 OPEN OR STEAL', badgeClass: 'bidding',
        action: last ? `${who} went first: the last swap is theirs` : `${who}: open or steal`,
        details: <span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Waiting for {who} to choose on their device...</span>,
        buttons: <Waiting who="Player" what={`${who} is choosing on their device`} override={<>
          <button className="btn btn-secondary" data-testid={last ? 'override-classic-keep' : 'override-classic-open'} onClick={() => send({ type: last ? 'classic_keep' : 'classic_open' })}>{last ? 'They keep theirs' : 'They open a new gift'}</button>
          {gifts.length > 0 && <button className="btn btn-gold" data-testid="override-classic-take" onClick={() => setModal(<OptionList title={last ? 'Swap for which gift?' : 'Steal which gift?'} intro={duels ? `They duel its holder for the ${verb}.` : `Pick the gift they ${verb}.`} onCancel={close}
            options={gifts.map(([id, g]) => ({ key: id, title: g.name, desc: `${nm(game, g.ownerId)} has it`, onPick: () => { close(); send({ type: last ? 'classic_swap' : 'classic_steal', giftId: id }); } }))} />)}><Icon name="target" /> Choose a gift for them</button>}
        </>} />,
      };
    }

    case 'reprisal': {
      const who = nm(game, t.reprisalPlayerId);
      return {
        badge: '🦌 REPRISAL', badgeClass: 'duel', action: `${who} has a Reindeer Reprisal!`,
        details: <span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Waiting for {who} to choose on their device...</span>,
        buttons: <Waiting who="Player" what={`${who} is choosing a target on their device`} override={<>
          <button className="btn btn-gold" onClick={() => setModal(<OptionList title="🦌 Choose Reprisal Target" intro="Select a gift to challenge (costs Min Cost to Bank)" onCancel={close}
            options={reprisalTargets(game, t.excludedGiftId, t.reprisalPlayerId!).map(([id, g]) => {
              const cost = minCost(cfg, g.naughtyLevel);
              return { key: id, title: g.name, desc: `Owner: ${g.ownerId === 'misfit' ? 'Misfit Pile' : nm(game, g.ownerId)} • Cost: ${cost} chip${cost > 1 ? 's' : ''}`, onPick: () => { close(); send({ type: 'reprisal', giftId: id }); } };
            })} />)}><Icon name="target" /> Choose Target for Them</button>
          <button className="btn btn-secondary" data-testid="override-skip-reprisal" onClick={() => send({ type: 'skip_reprisal' })}>⏭️ Skip Reprisal</button>
        </>} />,
      };
    }

    case 'keep_choice': {
      const k = t.keep;
      const who = nm(game, k?.pid);
      const gift = (id?: string) => (id && game.gifts?.[id]?.name) || 'a gift';
      return {
        badge: '🎁 WHICH GIFT?', badgeClass: 'duel', action: `${who} keeps one gift`,
        details: <>Their own ("{gift(k?.own)}") or {nm(game, k?.from)}'s old one ("{gift(k?.theirs)}"). The other goes to the Misfit pile.<br /><span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Left alone, they keep their own.</span></>,
        buttons: <Waiting who="Player" what={`${who} is choosing on their device`} override={<>
          <button className="btn btn-primary" data-testid="override-keep-own" onClick={() => send({ type: 'keep_gift', take: false })}>Keep their own</button>
          <button className="btn btn-gold" data-testid="override-keep-theirs" onClick={() => send({ type: 'keep_gift', take: true })}>Take the other gift</button>
        </>} />,
      };
    }
    case 'endgame_choice': {
      const who = nm(game, t.activePlayerId);
      return {
        badge: '🎰 ENDGAME', badgeClass: 'duel', action: `${who}'s Misfit Lottery Turn`,
        details: <>Target: "{t.misfitName}"<br /><span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Waiting for {who} to choose path...</span></>,
        buttons: <Waiting who="Player" what={`${who} is choosing on their device`} override={<>
          <button className="btn btn-primary" data-testid="override-steal" onClick={() => stealModal()}><Icon name="target" /> Path A: Steal a Gift</button>
          <button className="btn btn-gold" data-testid="override-auction" onClick={() => send({ type: 'path', path: 'auction' })}><Icon name="bid" /> Path B: Auction for Misfit</button>
        </>} />,
      };
    }
    case 'endgame_steal_select': {
      const who = nm(game, t.activePlayerId);
      return {
        badge: '🎯 STEAL', badgeClass: 'duel', action: `${who} is Stealing!`,
        details: <span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Waiting for {who} to choose target...</span>,
        buttons: <Waiting who="Player" what={`${who} is selecting a target on their device`} override={<button className="btn btn-gold" onClick={() => stealModal()}><Icon name="target" /> Choose Target for Them</button>} />,
      };
    }
    case 'endgame_nobids': {
      const who = nm(game, t.activePlayerId);
      return {
        badge: '🎰 NO BIDS', badgeClass: 'reveal', action: `No Bids! ${who} Chooses Defender`,
        details: <span style={{ color: 'var(--accent-green)' }}><Icon name="wait" /> Waiting for {who} to choose...</span>,
        buttons: <Waiting who="Player" what={`${who} is choosing a defender on their device`} override={<button className="btn btn-gold" data-testid="override-defender" onClick={() => defenderModal()}>👤 Choose Defender for Them</button>} />,
      };
    }
    case 'endgame_bidding':
      return {
        badge: '🎰 AUCTION', badgeClass: 'bidding', action: `Auction for "${t.misfitName}"`,
        details: auctionLine(nm(game, t.activePlayerId)), area: <SealedBids t={t} />,
        buttons: <>
          <button className="btn btn-gold" data-testid="reveal-auction" onClick={() => send({ type: 'reveal_auction' })}><Icon name="eye" /> Reveal Bids</button>
          <button className="btn btn-secondary" onClick={() => send({ type: 'skip_auction' })}>⏭️ No Bids</button>
        </>,
      };
    case 'endgame_reveal': {
      const o = revealOutcome(game);
      const bid = !!o && o.kind !== 'nobids';
      return {
        badge: '👁️ REVEAL', badgeClass: 'reveal', action: 'Auction Bids Revealed!', area: <RevealChart t={t} />,
        details: bid ? `Highest: ${nm(game, o.challenger)} (${chipWord(o.top)})` : 'No bids! Active player chooses a defender.',
        buttons: bid
          ? <DuelReadyLine><button className="btn btn-secondary" data-testid="auction-duel" onClick={() => send({ type: 'auction_duel' })}><Icon name="duel" /> Start now</button></DuelReadyLine>
          : <button className="btn btn-primary" onClick={() => defenderModal()}><Icon name="target" /> Choose Defender</button>,
      };
    }

    case 'minigame_party': {
      const mg = game.minigame as PartyGame | undefined;
      const g = partyInfo(game);
      const partyNow = mg ? <PartyNow mg={mg} /> : null;
      if (t.lab) {
        // the Game Lab (lobby): practice; the results stay until the host plays again or leaves
        const lab = t.lab, over = mg?.phase === 'results';
        return {
          badge: partyBadge(game), badgeClass: 'duel',
          action: over ? 'Practice over' : `${lab.players.map((id) => nm(game, id)).join(', ')} ${lab.players.length === 1 ? 'is' : 'are'} practising: nothing is won or lost`,
          details: partyNow,
          buttons: <>
            {over && <button className="btn btn-primary" data-testid="lab-again" onClick={() => send({ type: 'lab_start', gameId: lab.gameId, players: lab.players })}>🔁 Play again</button>}
            {!over && mg && <button className="btn btn-secondary" data-testid="skip-party-phase" onClick={() => send({ type: 'skip_party' }, { quiet: true })}><Glyphs>⏭ Skip ahead</Glyphs></button>}
            <button className="btn btn-secondary" data-testid="lab-end" onClick={() => send({ type: 'lab_end' })}>🚪 Back to the lobby</button>
          </>,
        };
      }
      return {
        badge: partyBadge(game), badgeClass: 'reveal', action: `${g.emoji} ${g.label}: everyone plays!`,
        details: <>{t.bonus ? 'A bonus round: Party points for the top three, and no gift at stake. The next name is drawn when it is over.' : 'Tied bidders play for the tie; everyone else for party points.'}{partyNow}</>,
        buttons: mg && <button className="btn btn-secondary" data-testid="skip-party-phase" onClick={() => send({ type: 'skip_party' }, { quiet: true })}>
          <Glyphs>{mg.phase === 'results' ? (t.bonus ? 'Continue' : '⚔️ Continue to the duel') : '⏭ Skip ahead'}</Glyphs>
        </button>,
      };
    }
    case 'minigame_draw_off': {
      const p = drawOffPanel(game, send), lab = t.lab;
      if (!lab) return p;
      const over = (game.minigame as DrawOff | undefined)?.phase === 'results';
      return { ...p, badge: '🧪 GAME LAB: AI ART CRITIC', buttons: <>
        {p.buttons}
        {over && <button className="btn btn-primary" data-testid="lab-again" onClick={() => send({ type: 'lab_start', gameId: lab.gameId, players: lab.players, ...(lab.duelists ? { duelists: lab.duelists } : {}), ...(lab.draw ? { draw: lab.draw } : {}) })}>🔁 Test again</button>}
        <button className="btn btn-secondary" data-testid="lab-end" onClick={() => send({ type: 'lab_end' })}>🚪 Back to the lobby</button>
      </> };
    }
    case 'minigame_arena': {
      const av = game.arenaView;
      const info = duelAppInfo(av?.gameId);
      const paused = av?.lifecycle === 'paused';
      const briefing = av?.lifecycle === 'briefing';
      // the instructions are up and somebody has not pressed Ready: the host can start without them
      const startNow = briefing && !av?.briefing?.goAt && <button className="btn btn-primary" data-testid="arena-start-now" onClick={() => send({ type: 'arena_start_now' })}>Start without waiting</button>;
      const over = av?.lifecycle === 'completed' || av?.lifecycle === 'cancelled';
      if (t.lab) {
        // the Game Lab (lobby): practice; the result stays until the host plays again or leaves
        const lab = t.lab;
        return {
          badge: arenaBadge(game), badgeClass: 'duel',
          action: over ? `Practice over: ${av?.result?.reason || 'done'}` : `${lab.players.map((id) => nm(game, id)).join(', ')} ${lab.players.length === 1 ? 'is' : 'are'} practising: nothing is won or lost`,
          details: <ArenaNow />,
          buttons: <>
            {startNow}
            {over && <button className="btn btn-primary" data-testid="lab-again" onClick={() => send({ type: 'lab_start', gameId: lab.gameId, players: lab.players, mode: lab.mode, ...(lab.duelists ? { duelists: lab.duelists } : {}) })}>🔁 Play again</button>}
            {!over && !briefing && (paused
              ? <button className="btn btn-primary" data-testid="arena-resume" onClick={() => send({ type: 'arena_resume' })}>▶️ Resume</button>
              : <button className="btn btn-secondary" data-testid="arena-pause" onClick={() => send({ type: 'arena_pause' })}>⏸️ Pause</button>)}
            <button className="btn btn-secondary" data-testid="lab-end" onClick={() => send({ type: 'lab_end' })}>🚪 Back to the lobby</button>
          </>,
        };
      }
      return {
        badge: arenaBadge(game), badgeClass: 'duel',
        action: `${nm(game, t.challengerId)} vs ${nm(game, t.defenderId)}: ${info?.label ?? 'a mini-game'} decides it`,
        details: <ArenaNow />,
        buttons: over && av?.practice ? <button className="btn btn-primary" data-testid="arena-skip-practice" onClick={() => send({ type: 'arena_skip_practice' })}>⏭️ Now for real</button>
          : over ? <button className="btn btn-primary" data-testid="arena-continue" onClick={() => send({ type: 'arena_continue' })}>▶️ On to the duel</button> : <>
          {startNow}
          {briefing ? null : paused
            ? <button className="btn btn-primary" data-testid="arena-resume" onClick={() => send({ type: 'arena_resume' })}>▶️ Resume</button>
            : <button className="btn btn-secondary" data-testid="arena-pause" onClick={() => send({ type: 'arena_pause' })}>⏸️ Pause</button>}
          {av?.practice && !briefing && <button className="btn btn-primary" data-testid="arena-skip-practice" onClick={() => send({ type: 'arena_skip_practice' })}>⏭️ Enough practice</button>}
          {!briefing && <button className="btn btn-secondary" data-testid="arena-no-contest" onClick={() => ask({ title: 'Call it a no contest?', body: 'Nobody wins the mini-game. You pick the duel winner.', confirm: 'No contest', danger: true, onConfirm: () => send({ type: 'arena_no_contest' }) })}>⚖️ No contest</button>}
          <button className="btn btn-secondary" data-testid="arena-cancel" onClick={() => ask({ title: 'Stop this mini-game?', body: 'Nobody wins it. You pick the duel winner.', confirm: 'Stop the game', cancel: 'Keep playing', danger: true, onConfirm: () => send({ type: 'arena_cancel' }) })}>⏹️ Cancel</button>
        </>,
      };
    }
    default: return { badge: t.phase, action: 'Waiting…' };
  }

  function stealModal() {
    const targets = stealTargets(game, t!.activePlayerId!);   // (the rule the phone and the engine use: not a gift whose owner has left)
    if (!targets.length) return tell('No player gifts to steal', 'Nobody else holds a gift yet. Use Path B, the auction.');
    setModal(<OptionList title="🎯 Path A: Steal a Gift" intro={`${nm(game, t!.activePlayerId)} challenges a player. Loser takes the misfit.`} onCancel={close}
      options={targets.map(([id, g]) => {
        const cost = minCost(cfg, g.naughtyLevel);
        return { key: id, testid: `override-steal-${id}`, title: g.name, desc: `Owner: ${nm(game, g.ownerId)} • Cost: ${cost} chip${cost > 1 ? 's' : ''}`, onPick: () => { close(); send({ type: 'steal', giftId: id }); } };
      })} />);
  }
  function defenderModal() {
    setModal(<OptionList title="🎯 Choose Your Defender" intro={`${nm(game, t!.activePlayerId)} picks someone to duel. Win = free misfit. Lose = pay 1 chip toll.`} onCancel={close}
      options={Object.entries(game.players || {}).filter(([id]) => id !== t!.activePlayerId)
        .map(([id, p]) => ({ key: id, title: p.name, testid: `override-defender-${id}`, onPick: () => { close(); send({ type: 'nobids_defender', playerId: id }); } }))} />);
  }
}

function finalTally(game: Game): Panel {
  const ranked = Object.entries(game.players || {})
    .map(([id, p]) => ({ id, name: p.name, chips: p.chips || 0, score: partyScore(p), gift: p.giftId ? game.gifts?.[p.giftId]?.name || MYSTERY_GIFT : 'No gift' }))
    .sort((a, b) => b.score - a.score || a.name.localeCompare(b.name));   // by Party Score: leftover chips are worth nothing
  const mvps = partyMvps(game.players);
  const top = (p: { id: string }) => mvps.includes(p.id);
  return {
    badge: 'FINAL TALLY', badgeClass: '',
    action: <><span className="fz-sticker" style={{ marginRight: 12, verticalAlign: 'middle' }}>{screenLine('finalKicker', game).toUpperCase()}</span> Who got <span style={{ color: 'var(--accent)' }}>what.</span></>,
    details: exclaim(screenLine('thanks', game)), areaTitle: 'Standings',
    area: ranked.length ? <>
      {mvps.length > 0 && (
        <div className="party-mvp" style={{ gridColumn: '1 / -1', textAlign: 'center', fontWeight: 800, fontSize: '1.15rem', marginBottom: 8 }}>
          <Icon name="goat" /> Party MVP: {mvps.map((id) => game.players![id].name).join(' & ')}
          <span className="f6-cap" style={{ display: 'block', marginTop: 2 }}>Party Score = party-game points + correct duel calls + duels fought</span>
        </div>
      )}
      <div className="f6-rows tally-grid" style={{ gridColumn: '1 / -1' }}>
        {ranked.map((p, i) => (
          <div key={p.id} className={`f6-row${top(p) ? ' top' : ''}`} data-testid={`tally-${p.id}`}>
            <span className="rank f6-num">{String(i + 1).padStart(2, '0')}</span>
            <Avatar name={p.name} avatar={game.players?.[p.id]?.avatar} size={38} />
            <div className="who"><div className="nm">{p.name}{top(p) && <> <Icon name="goat" /></>}</div><div className="sub">{p.gift}</div></div>
            <div className="stat">
              {p.score > 0 && <div className="big"><Icon name="medal" /> {p.score} party score</div>}
              {usesChips(game) && <div className="sub"><span className="f6-coin" /> {p.chips} chips left</div>}
            </div>
          </div>
        ))}
      </div>
    </> : null,
  };
}

/** The critic is not working while a duel needs it: why, and a new key for the same company (the duellists agreed to
 *  that one). While they draw it is a warning; once the critic is stuck, the drawings go to it as soon as a key works. */
function CriticFix() {
  const { game, client } = useHost();
  const [key, setKey] = useState('');
  const c = client.critic;
  const mg = game.minigame as DrawOff | undefined;
  const stuck = mg?.phase === 'stuck';
  const lost = !!c && !c.ready && !c.backend && !!game.criticGiven;
  if (!mg || mg.type !== 'draw_off' || (!stuck && !c?.error && !lost)) return null;
  const backend = criticIdOf(game.settings?.aiCriticBackend);
  const takesKey = !!backend && criticInfo(backend).takesKey;
  const checking = !!c && !c.ready && !!c.backend && !c.error;
  const why = c?.error || (stuck && mg.trouble) || 'the room no longer has its key';
  const use = () => { if (!key.trim()) return; client.setCriticKey(key.trim()); setKey(''); };
  return (
    <div className="critic-fix" data-testid="critic-fix">
      <p data-testid="critic-fix-why">{checking ? 'Checking the key…' : <><b>The AI critic is not working:</b> {why}</>}</p>
      {!stuck && <p>The duellists can carry on. Put it right before they finish{takesKey ? ', with a new key here' : ''}, or you can sort it out then.</p>}
      {takesKey && <div className="critic-fix-key">
        <input type="password" className="input" autoComplete="off" data-testid="critic-fix-key" aria-label={`New ${criticCompanyName(backend)} API key`} placeholder={`New ${criticCompanyName(backend)} key`}
          value={key} onChange={(e) => setKey(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') use(); }} />
        <button className="btn btn-primary" data-testid="critic-fix-use" disabled={!key.trim() || checking} onClick={use}>Use this key</button>
      </div>}
    </div>
  );
}

function drawOffPanel(game: Game, send: ReturnType<typeof useHost>['send']): Panel {
  const mg = game.minigame as DrawOff | undefined;
  if (!mg || mg.type !== 'draw_off') return { badge: '🎨 DRAW OFF', badgeClass: 'reveal', action: 'AI Art Critic', details: 'Loading...' };
  const players = game.players || {};
  const lab = !!game.currentTurn?.lab;   // the Game Lab's test: nobody wins anything, and there is no duel to settle
  switch (mg.phase) {
    case 'consent':
      return { badge: '🎨 DRAW OFF', badgeClass: 'reveal', action: <><span className="f6-chip critic-chip"><Icon name="critic" /> AI critic</span> <span data-testid="drawoff-consent-status">{consentLine(game, mg)}</span></>,
        details: <div style={{ color: 'var(--muted)' }}>{mg.paper ? 'Photos of their drawings' : 'Their drawings'} would go to {criticPlace(mg)} to be judged, so each duellist is asked on their phone first. {lab ? 'If one says no, the practice is over.' : 'If one says no, the wheel picks another duel.'}{mg.paper && ' They draw on paper: hand them some, and something to draw with.'}<CriticFix /></div>,
        buttons: <button className="btn btn-secondary" data-testid="drawoff-go" onClick={() => send({ type: 'drawoff_go' })}>Start without waiting</button> };
    case 'prompt_reveal':
      return { badge: '📋 PROMPT', badgeClass: 'reveal', action: <><span className="f6-chip critic-chip"><Icon name="critic" /> AI critic</span> Draw-off!</>,
        details: <><div className="drawoff-prompt f6-disp">“{mg.prompt}”</div><div style={{ color: 'var(--muted)' }}>{mg.participants.map((p) => players[p]?.name).join(' vs ')}: drawing starts in a moment…</div><CriticFix /></> };
    case 'drawing': {
      const subs = mg.submissions || {};
      return {
        badge: '✏️ DRAWING', badgeClass: 'reveal', action: <><span className="f6-chip critic-chip"><Icon name="critic" /> AI critic</span> <DrawOffTimer endsAt={mg.drawingEndTime} /></>,
        details: <>
          <div className="drawoff-prompt f6-disp">“{mg.prompt}”</div>
          <div style={{ color: 'var(--muted)', marginBottom: '1rem' }}>The duellists are drawing on {mg.paper ? 'paper' : 'their phones'} · {drawOffDone(mg).done} / {drawOffDone(mg).total} done{mg.participants.some((pid) => !subs[pid]) ? `: waiting for ${mg.participants.filter((pid) => !subs[pid]).map((pid) => players[pid]?.name || 'someone').join(' and ')}` : ''}</div>
          <CriticFix />
        </>,
      };
    }
    case 'photo':
      return { badge: '📸 PHOTOS', badgeClass: 'reveal', action: 'Pens down!',
        details: <><div className="drawoff-prompt f6-disp">“{mg.prompt}”</div><div style={{ color: 'var(--muted)' }}>Each duellist photographs their page from their phone · {drawOffDone(mg).done} / {drawOffDone(mg).total} in. {lab ? 'If one never comes, the practice ends without a winner.' : 'If one never comes, you pick the winner.'}</div><CriticFix /></> };
    case 'judging':
      return { badge: '🤖 JUDGING', badgeClass: 'reveal', action: <CriticLine game={game} />,
        details: <><div style={{ fontSize: '1.1rem', color: 'var(--accent-gold)' }}>Draw: "{mg.prompt}"</div><div style={{ color: 'var(--text-secondary)', marginTop: '1rem' }}>AI is scoring each drawing. Please wait...</div></> };
    case 'stuck':
      return { badge: '🤖 CRITIC AWAY', badgeClass: 'reveal', action: 'The critic could not judge',
        details: <><div className="drawoff-prompt f6-disp">“{mg.prompt}”</div><CriticFix />
          <p style={{ color: 'var(--muted)' }}>Both drawings are kept, so nobody draws again. If nothing happens for {STUCK_MS / 60000} minutes, {lab ? 'the test ends' : 'you pick the winner'}.</p></>,
        buttons: <>
          <button className="btn btn-secondary" data-testid="drawoff-again" onClick={() => send({ type: 'drawoff_again' })}>Try again</button>
          <button className="btn btn-secondary" data-testid="drawoff-pick" onClick={() => send({ type: 'drawoff_pick' })}>{lab ? 'Give up on it' : <>I&apos;ll pick the winner</>}</button>
        </> };
    case 'results': {
      return {
        badge: '🏆 RESULTS', badgeClass: 'reveal', action: mg.winners?.length ? `${players[mg.winners[0]]?.name} wins the drawing duel!` : lab ? "The critic couldn't decide" : "The critic couldn't decide: the host picks",
        details: <>
          <div className="drawoff-prompt f6-disp">“{mg.prompt}”</div>
          {mg.wittyVerdict && <div style={{ background: 'linear-gradient(135deg, rgba(255, 197, 61,0.12) 0%, var(--bg-card-hover) 100%)', borderLeft: '4px solid var(--accent-gold)', padding: '1rem', borderRadius: 8, marginBottom: '1rem', fontStyle: 'italic' }}><Icon name="masks" /> <strong>Art Critic's Verdict:</strong> {mg.wittyVerdict}</div>}
          {mg.winners?.length ? <div style={{ fontSize: '0.9rem', marginBottom: '1rem', padding: '0.75rem', background: 'rgba(24, 184, 138, 0.15)', borderRadius: 8, borderLeft: '4px solid var(--accent-green)' }}>
            <Icon name="trophy" /> <strong>{players[mg.winners[0]]?.name}</strong> {lab ? 'has the higher score' : 'wins the duel (the higher score)'}
            {!lab && <div className="drawoff-stakes" style={{ marginTop: 10 }}><StakesLines stakes={mg.stakes} game={game} /></div>}
          </div> : <div data-testid="drawoff-no-contest" style={{ fontSize: '0.9rem', marginBottom: '1rem', padding: '0.75rem', borderRadius: 8, borderLeft: '4px solid var(--accent-gold)' }}>
            The critic couldn't decide ({mg.failed}). {lab ? 'In a real duel you would pick the winner.' : 'Next, the host picks the winner.'}
          </div>}
          <div style={{ color: 'var(--muted)' }} data-testid="drawoff-scores">{(mg.rankings || mg.participants).map((pid) => `${players[pid]?.name || 'Someone'}: ${mg.scores?.[pid] ? `${mg.scores[pid].rating} out of 100` : 'no drawing'}`).join(' · ')}. The drawings are on the shared screen.</div>
        </>,
        buttons: <>{mg.voice?.state === 'ready' && <button className="btn btn-secondary" data-testid="review-voice" onClick={() => send({ type: 'review_voice', on: !!mg.voice?.stopped })}>{mg.voice.stopped ? 'Read it again' : 'Stop the voice'}</button>}
          {mg.voice?.state === 'ready' && !mg.voice.stopped && <button className="btn btn-secondary" data-testid="review-again" onClick={() => send({ type: 'review_voice', on: true })}>Read it again</button>}
          {!lab && <button className="btn btn-gold" onClick={() => send({ type: 'complete_drawoff' })} style={{ fontSize: '1.1rem', padding: '1rem 2rem' }}><Icon name="duel" /> Continue</button>}</>,
      };
    }
  }
}

/** The Draw Off's clock on the console: the room's time, as the TV's (it used to read this computer's own clock). */
function DrawOffTimer({ endsAt }: { endsAt?: number }) {
  const now = useServerNow(500);
  return <span className="drawoff-timer f6-disp f6-num">{secsLeft(endsAt || 0, now)}s</span>;
}
