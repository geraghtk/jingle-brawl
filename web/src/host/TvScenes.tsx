// The TV's main game, a scene per moment (host/TvStage.tsx picks one): the lobby, between turns, sealed
// bids, the reveal, who faces whom, a player deciding, AI Art Critic. Each fills the picture's middle;
// nothing here has a control, and everything comes from the public view the TV is sent.
import { keepsScore } from '../core/classic';
import { giftsAhead, sendList } from '../core/pledge';
import { GiftPhoto, Unwrap } from '../ui/Unwrap';
import type { ReactNode } from 'react';
import type { DrawOff } from '../core/drawoff';
import { consentLine, judgedBy } from '../core/drawoff';
import { drawOffDone } from '../core/labels';
import { canStart } from '../core/botplay';
import { revealChart, revealedBids, revealOutcome } from '../core/reveal';
import { misfitPile, giftless } from '../core/rules';
import { betweenTurns, bidProgress, giftOnTable, sitterOf } from '../core/turn';
import { partyStandings } from '../core/scoring';
import { filmDiffers } from '../core/film';
import { introUp, standingRows, standingsUp } from '../core/standings';
import { countOf as count, GAMBIT_WHY } from '../core/labels';
import { callWorthWords } from '../ui/notes';
import { minCost } from '../core/settings';
import type { PlayerId, Turn } from '../core/types';
import { bigJoin, typedJoinAddress, useJoinOrigin, useJoinUrl } from '../net/lan';
import { useQrSvg } from '../ui/qr';
import { overheardFor } from '../ui/overheard';
import { useServerNow } from '../net/hooks';
import { secsLeft } from '../ui/clock';
import { Icon } from '../ui/icons';
import { StakesLines } from '../ui/Stakes';
import { CriticLine } from '../ui/CriticLine';
import { bestGrid, fitBlock, fitText, PIC_W } from '../ui/tvLayout';
import { screenLine } from '../ui/quips/pick';
import { DuelGameStage, useDuelGame } from './DuelGameStage';
import { DeviceCue } from '../ui/DeviceCue';
import { useHost } from './HostContext';
import { drawOffSounds, useClockSounds } from '../ui/clockSounds';
import { challengeWord } from '../ui/GiftBox';
import { Av, chipWord, Fit, GiftBox, GiftTiles, Naughty, nameOf, u, usePicWidth, vars, Wait } from './TvParts';
import { useBarsUp } from './TurnPanel';
import { ReviewVoice } from './ReviewVoice';

// --- the lobby ------------------------------------------------------------------------------------

export function LobbyScene() {
  const { game, room, cfg } = useHost();
  const players = Object.entries(game.players || {});
  const url = useJoinUrl(room);
  const origin = useJoinOrigin();
  const svg = useQrSvg(url, { cellSize: 4, margin: 2 });   // the library's own drawing of the address: no user text in it
  const address = url.replace(/^https?:\/\//, '').replace(/\?.*$/, '');
  const extra = usePicWidth() - PIC_W;   // (a window wider than 16:9: the roster's card gets the room)
  const grid = bestGrid(players.length, 71 + extra, 66, { ratio: 1.08, gap: 1.6, maxTile: 21 });
  // ?big=1: a shared screen seen through a video call, where a QR code cannot be scanned: the code and the
  // short address to type are what people read, so they are large and the QR is small (the screen has no controls)
  const big = bigJoin(location.search);
  if (big) return (
    <div className="tvs-lobby big" id="qr-container">
      <section className="tvs-join">
        <h1 className="tvs-join-title f6-disp fz-riso mo-slam">Type the code, <span>duel.</span></h1>
        <div className="tvs-join-card big mo-up" data-testid="tv-big-join">
          <span className="fz-sticker yel tvs-sticker tvs-join-sticker">{cfg.startingChips ?? 10} CHIPS EACH</span>
          <div className="tvs-k">Room code</div>
          <div className="tvs-code big f6-disp" id="room-code-display">{room}</div>
          <div className="tvs-big-row">
            <div className="tvs-join-how">
              <div className="tvs-k">On your phone or tablet, go to</div>
              <Fit text={typedJoinAddress(origin())} width={54} max={6.4} min={2.4} lines={2} className="tvs-url" testid="tv-typed-address" />
              <div className="tvs-k">and type the code</div>
            </div>
            <div className="tvs-big-qr">
              <div id="qr-code" className="tvs-qr small" dangerouslySetInnerHTML={{ __html: svg }} />
              <div className="tvs-k">or scan</div>
            </div>
          </div>
          <span id="join-url" hidden>{url}</span>
        </div>
        <p className="tvs-lobby-hint" id="lobby-start-hint">{!canStart(game) ? 'It takes at least 2 players to start' : 'Everyone in? The host starts the game.'}</p>
      </section>
      <Roster players={players} grid={grid} />
    </div>
  );
  return (
    <div className="tvs-lobby" id="qr-container">
      <section className="tvs-join">
        <h1 className="tvs-join-title f6-disp fz-riso mo-slam">Scan, join, <span>duel.</span></h1>
        <div className="tvs-join-card mo-up">
          <span className="fz-sticker yel tvs-sticker tvs-join-sticker">{cfg.startingChips ?? 10} CHIPS EACH</span>
          <div id="qr-code" className="tvs-qr" dangerouslySetInnerHTML={{ __html: svg }} />
          <div className="tvs-join-how">
            <div className="tvs-k">Room code</div>
            <div className="tvs-code f6-disp" id="room-code-display">{room}</div>
            <div className="tvs-k">Point your camera at the code, or open</div>
            <Fit text={address} width={38} max={3.4} min={1.5} lines={2} className="tvs-url" />
            <span id="join-url" hidden>{url}</span>
          </div>
        </div>
        <p className="tvs-lobby-hint" id="lobby-start-hint">{!canStart(game) ? 'It takes at least 2 players to start' : 'Everyone in? The host starts the game.'}</p>
      </section>
      <Roster players={players} grid={grid} />
    </div>
  );
}

/** Who has joined: a grid of tiles sized to fit them all. */
function Roster({ players, grid }: { players: [string, { name: string; isBot?: boolean }][]; grid: { cols: number; tile: number } }) {
  const { game } = useHost();
  const waitingLine = screenLine('lobbyWaitingTv', game);
  return (
    <section className="tvs-roster">
      <header className="tvs-roster-head">
        <span className="tvs-roster-title f6-disp">Players</span>
        <span className="tvs-pill mint" id="roster-count">{players.length} joined</span>
      </header>
      <div className="tvs-roster-grid" id="lobby-roster-list" style={vars({ '--cols': grid.cols, '--tile': u(grid.tile) })}>
        {players.length === 0 ? <div className="tvs-roster-empty">{waitingLine}</div> : players.map(([id, p]) => (
          <div className="roster-row tvs-roster-tile mo-pop" key={id} data-player-id={id}>
            <Av id={id} size={grid.tile * 0.58} />
            <Fit text={p.name} row={players.map(([, x]) => x.name)} width={grid.tile - 1} max={Math.min(3.4, grid.tile * 0.17)} min={1.1} lines={1} boxH={grid.tile * 0.2} className="tvs-roster-name" />
            {p.isBot ? <div className="tvs-roster-sub">Bot</div> : giftsAhead(game) && <div className={`tvs-roster-sub${game.pledges?.[id] ? ' in' : ''}`} data-testid={`tv-pledge-${id}`}>{game.pledges?.[id] ? 'Gift in' : 'No gift yet'}</div>}
          </div>
        ))}
      </div>
    </section>
  );
}

// --- between turns ----------------------------------------------------------------------------------

function ScoreBoard() {
  const { game } = useHost();
  const table = partyStandings(game.players);
  if (!table.length || table[0].score <= 0) return null;
  return (
    <aside className="tvs-scores mo-left" id="card-party-score">
      <div className="tvs-scores-title f6-disp">Party Score</div>
      {table.slice(0, 5).map((r, i) => (
        <div key={r.id} className={`tvs-score-row${r.place === 1 ? ' top' : ''} mo-up`} style={vars({ '--i': i + 1 })} data-player-id={r.id}>
          <span className="tvs-score-rank f6-num">{r.place}</span>
          <Av id={r.id} size={5.4} />
          <Fit text={r.name} width={21} max={2.9} min={1.5} lines={2} className="tvs-score-name" />
          {r.place === 1 && <Icon name="crown" />}
          <span className="tvs-score-n f6-disp f6-num">{r.score}</span>
        </div>
      ))}
      <div className="tvs-scores-cap">Party games, correct duel calls and duels fought</div>
    </aside>
  );
}

/** A climb or a fall on the board: drawn (no emoji, so it looks the same on every screen). */
function Moved({ by }: { by: number }) {
  if (!by) return <span className="tvs-board-moved" />;
  const up = by > 0;
  return (
    <span className={`tvs-board-moved ${up ? 'up' : 'down'}`} aria-label={`${up ? 'up' : 'down'} ${Math.abs(by)}`}>
      <svg viewBox="0 0 12 10" aria-hidden><path d={up ? 'M6,1 L11,9 L1,9 Z' : 'M1,1 L11,1 L6,9 Z'} fill="currentColor" /></svg>{Math.abs(by)}
    </span>
  );
}

/** The whole board, when a turn has moved it: everyone's Party Score, what they just gained, who climbed and who fell.
 *  It stays `STANDINGS_MS` (the room holds the next name for it). */
function StandingsScene() {
  const { game } = useHost();
  const rows = standingRows(game);
  // one column while it is readable, then two, then three; past eighteen players the board shows the top eighteen
  const cols = rows.length <= 6 ? 1 : rows.length <= 12 ? 2 : 3;
  const shown = rows.slice(0, cols * 6);
  const per = Math.ceil(shown.length / cols);
  const nameW = cols === 1 ? 46 : cols === 2 ? 34 : 20;
  return (
    <div className="tvs-board" data-testid="tv-standings">
      <header className="tvs-board-head">
        <span className="tvs-pill tint mo-down"><Icon name="goat" /> Party Score</span>
        <h2 className="tvs-h2 f6-disp mo-up">How it stands</h2>
      </header>
      <div className="tvs-board-cols" style={vars({ '--cols': cols, '--per': per })}>
        {shown.map((r, i) => (
          <div key={r.id} className={`tvs-board-row${r.place === 1 && r.score > 0 ? ' top' : ''}${r.moved > 0 ? ' climbed' : ''} mo-up`} style={vars({ '--i': i })} data-testid={`tv-standing-${r.id}`}>
            <span className="tvs-score-rank f6-num">{r.place}</span>
            <Av id={r.id} size={5} />
            <Fit text={r.name} width={nameW} max={3} min={1.6} className="tvs-score-name" />
            <Moved by={r.moved} />
            <span className="tvs-board-gained f6-num">{r.gained > 0 ? `+${r.gained}` : ''}</span>
            <span className="tvs-score-n f6-disp f6-num">{r.score}</span>
          </div>
        ))}
      </div>
      <p className="tvs-board-cap">Top score at the end is the Party MVP.</p>
    </div>
  );
}

/** The opening word, when the game starts: what the Party Score is and what it is for. It stays until the host presses
 *  Continue (a minute at most). */
function IntroScene() {
  const { game } = useHost();
  const n = Object.keys(game.players || {}).length;
  const differs = game.filmSeen ? filmDiffers(game) : [];   // (the film explains the usual rules)
  return (
    <div className="tvs-intro" data-testid="tv-intro">
      <header className="tvs-board-head">
        <span className="tvs-pill tint mo-down"><Icon name="goat" /> Party MVP</span>
        <h1 className="tvs-h2 f6-disp mo-up">Play for Party MVP</h1>
        <p className="tvs-sub mo-up" style={vars({ '--i': 1 })}>Gifts are not the only prize. Everything you do adds to your Party Score.</p>
      </header>
      <div className="tvs-intro-ways">
        {([['party', 'Play the party games', 'Points for the top finishers'], ['vote', 'Call the duels', `${callWorthWords(n)} each time you pick the winner`], ['duel', 'Fight a duel', '1 point, win or lose']] as const).map(([icon, title, sub], i) => (
          <div key={icon} className="tvs-intro-way mo-up" style={vars({ '--i': i + 2 })}>
            <Icon name={icon} />
            <b className="f6-disp">{title}</b>
            <span>{sub}</span>
          </div>
        ))}
      </div>
      {differs.length > 0 && <p className="tvs-intro-differs mo-up" data-testid="tv-film-differs" style={vars({ '--i': 5 })}><b>Not quite as in the film.</b> {differs.join('. ')}.</p>}
      <p className="tvs-board-cap">The board comes up between turns. Top score at the end is the Party MVP. The host presses Continue.</p>
    </div>
  );
}

export function BetweenScene() {
  const { game, room } = useHost();
  const clock = useServerNow(500);
  if (introUp(game, clock)) return <IntroScene />;
  if (standingsUp(game, clock)) return <StandingsScene />;
  const { next, bag, wrapped } = betweenTurns(game) ?? { next: 'done' as const, bag: 0, wrapped: 0 };
  const draw = next === 'draw';
  const [title, sub] = draw ? [screenLine('betweenTurns', game), `${count(bag, 'player')} in the bag, ${count(wrapped, 'gift')} to open.`]
    : next === 'endgame' ? ['All gifts opened!', `${count(bag, 'player')} still ${bag === 1 ? 'needs' : 'need'} a gift. The Misfit Lottery is next.`]
    : ['Everyone has a gift!', 'Every gift is open and everyone is holding one.'];
  return (
    <div className="tvs-between">
      <div className="tvs-next">
        {draw && (
          <div className="tvs-next-gift mo-pop">
            <GiftBox size={30} color="var(--accent2)" />
            <span className="fz-sticker tvs-sticker big f6-wiggle tvs-unwrap">{screenLine('unwrapSticker', game).toUpperCase()}</span>
          </div>
        )}
        <div className="tvs-next-txt">
          <span className="tvs-pill tint mo-down">{draw ? 'Next up' : 'Ready'}</span>
          <h1 className="tvs-h1 f6-disp mo-up">{title}</h1>
          <p className="tvs-sub mo-up" style={vars({ '--i': 1 })}>{sub}</p>
          {draw && <div className="tvs-overheard mo-up" style={vars({ '--i': 2 })}><span className="fz-sticker yel tvs-sticker">OVERHEARD</span><em>{overheardFor(room, wrapped, bag)}</em></div>}
        </div>
      </div>
      <ScoreBoard />
    </div>
  );
}

export function EndgameIdleScene() {
  const { game } = useHost();
  const pile = misfitPile(game);
  const waiting = giftless(game);
  return (
    <div className="tvs-spot">
      <div className="tvs-spot-txt wide">
        <span className="tvs-pill tint mo-down">Endgame</span>
        <h1 className="tvs-h1 f6-disp mo-up">The Misfit Lottery</h1>
        <p className="tvs-sub mo-up" style={vars({ '--i': 1 })}>
          {waiting.length ? `${waiting.length} player${waiting.length > 1 ? 's' : ''} without a gift play for the Misfit pile.` : 'The Misfit pile is up for grabs.'}
        </p>
        {waiting.length > 0 && <div className="tvs-faces">{waiting.slice(0, 10).map((id, i) => <span key={id} className="mo-pop" style={vars({ '--i': i })}><Av id={id} size={9} /></span>)}</div>}
        <GiftTiles gifts={pile} />
      </div>
    </div>
  );
}

/** A gift entered beforehand is unwrapped for the room (ui/Unwrap.tsx): the same scene as on every phone. */
export function UnwrapScene({ t }: { t: Turn }) {
  const { game } = useHost();
  const now = useServerNow(200);
  return <Unwrap game={game} t={t} now={now} where="tv" />;
}

/** The most "who sends what" rows the final picture holds (the rest are on each phone). */
const SEND_ROWS = 12;

export function EndedScene() {
  const { game } = useHost();
  const sent = sendList(game).filter((r) => r.to && r.to !== r.from);
  const who = (id: PlayerId | null) => nameOf(game, id);
  // plain classic has no podium: its ending is who holds what (a video-call game lists who sends what instead)
  const held = keepsScore(game) || sent.length ? [] : Object.entries(game.gifts || {}).filter(([, g]) => g.ownerId !== 'misfit' && !!game.players?.[g.ownerId]);
  return (
    <div className="tvs-spot">
      <div className="tvs-spot-txt wide center">
        <span className="fz-sticker tvs-sticker big">{screenLine('finalKicker', game).toUpperCase()}</span>
        <h1 className="tvs-h1 f6-disp mo-slam">{screenLine('finalTitle', game)}</h1>
        <p className="tvs-sub">{screenLine('thanks', game)}</p>
        {sent.length > 0 && (
          <>
            <ul className="tvs-send" aria-label="Who sends what to whom" data-testid="tv-send-list">
              {sent.slice(0, SEND_ROWS).map((r) => <li key={r.giftId}><strong>{who(r.from)}</strong> sends {r.gift} to <strong>{who(r.to)}</strong></li>)}
            </ul>
            {sent.length > SEND_ROWS && <p className="tvs-send-more">and {sent.length - SEND_ROWS} more: each phone says where its gift goes</p>}
          </>
        )}
        {held.length > 0 && (
          <>
            <ul className="tvs-send" aria-label="Who got what" data-testid="tv-held-list">
              {held.slice(0, SEND_ROWS).map(([id, g]) => <li key={id}><strong>{who(g.ownerId)}</strong> takes home {g.name}</li>)}
            </ul>
            {held.length > SEND_ROWS && <p className="tvs-send-more">and {held.length - SEND_ROWS} more</p>}
          </>
        )}
      </div>
    </div>
  );
}

// --- the gift on the table ----------------------------------------------------------------------------

/** The gift this turn is about (or the Misfit up for auction), and whose it is. */
function GiftCard({ t, small = false, help }: { t: Turn; small?: boolean; help?: ReactNode }) {
  const { game, cfg } = useHost();
  const gift = giftOnTable(game, t);
  const name = gift.name;
  const sitter = sitterOf(t);
  const cost = minCost(cfg, gift.naughty);
  const w = small ? 40 : 54;
  return (
    <section className={`tvs-giftcard${small ? ' small' : ''} mo-right`}>
      <div className="fz-halftone tvs-halftone" />
      <span className="fz-sticker tvs-sticker tvs-giftcard-sticker">{gift.misfit ? 'THE MISFIT' : 'CONTESTED'}</span>
      <div className="tvs-giftcard-box">{t.giftId && game.giftPhotos?.[t.giftId] && !gift.misfit ? <GiftPhoto game={game} giftId={t.giftId} /> : <GiftBox name={name} size={small ? 15 : 19} />}</div>
      <Fit key={name} text={name} width={w} max={small ? 4.6 : 5.6} min={2.4} lines={2} className="tvs-giftcard-name f6-disp mo-slam" testid="tv-gift-name" />
      <div className="tvs-giftcard-meta"><Naughty level={gift.naughty} /><span className="tvs-min" data-testid="tv-challenge-cost">{challengeWord(cost)}</span></div>
      {sitter && (
        <div className="tvs-giftcard-by">
          <Av id={sitter} size={small ? 5 : 6} />
          <Fit text={`${t.giftId ? 'Opened by' : 'Drawn by'} ${nameOf(game, sitter)}`} width={w - 9} max={small ? 2.6 : 3} min={1.6} lines={2} />
        </div>
      )}
      {help && <p className="tvs-giftcard-help">{help}</p>}
    </section>
  );
}

// --- sealed bids ------------------------------------------------------------------------------------------

export function BiddingScene({ t }: { t: Turn }) {
  const { game } = useHost();
  const { sitter, bidders, sealed } = bidProgress(game, t);
  const pct = bidders.length ? Math.round((sealed.length / bidders.length) * 100) : 0;
  const grid = bestGrid(bidders.length, 104 + usePicWidth() - PIC_W, 37, { ratio: 1.12, gap: 1.4, maxTile: 20 });
  const auction = t.phase === 'endgame_bidding';
  return (
    <div className="tvs-bidding">
      <GiftCard t={t} help={auction ? <>Everyone but <strong>{nameOf(game, sitter)}</strong> can bid, gift or no gift. <strong>{nameOf(game, sitter)}</strong> duels the highest bidder.</>
        : <>Everyone but <strong>{nameOf(game, sitter)}</strong> bids. {screenLine('bidHelp', game)}</>} />
      <section className="tvs-sealed">
        <header className="tvs-sealed-head">
          <div>
            <span className="tvs-pill tint mo-down"><DeviceCue>Bid on your device</DeviceCue></span>
            <h1 className="tvs-h2 f6-disp">{screenLine(sealed.length === bidders.length && bidders.length ? 'allBidsIn' : 'lockingIn', game)}</h1>
          </div>
          <div className="tvs-sealed-count f6-disp fz-riso f6-num" data-testid="tv-sealed-count"><b key={sealed.length} className="mo-bump">{sealed.length}</b><span>of {bidders.length}</span></div>
        </header>
        <div className="tvs-bar"><div className="tvs-bar-fill" style={{ width: `${pct}%` }} /></div>
        <div className="tvs-bidders" style={vars({ '--cols': grid.cols, '--tile': u(grid.tile) })}>
          {bidders.map((id, i) => {
            const isIn = sealed.includes(id);
            return (
              <div key={id} className={`tvs-bidder${isIn ? ' in' : ''} mo-pop`} style={vars({ '--i': i })} data-player-id={id}>
                <Av id={id} size={grid.tile * 0.5} />
                <Fit text={nameOf(game, id)} row={bidders.map((x) => nameOf(game, x))} width={grid.tile - 1.4} max={Math.min(3, grid.tile * 0.17)} min={1.1} lines={1} boxH={grid.tile * 0.2} className="tvs-bidder-name" />
                {/* never an amount: the TV is sent sealed bids as sealed */}
                {isIn ? <span key="in" className="tvs-bidder-state in mo-pop" data-testid={`sealed-${id}`}>✓ Sealed</span>
                  : <span key="out" className="tvs-bidder-state">…bidding</span>}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}

// --- the reveal -----------------------------------------------------------------------------------------

/** The most bars that fit the picture (the bars' pace is core/reveal.ts `barUpAt`; the outcome waits for the last). */
const MAX_BARS = 8;

export function RevealScene({ t }: { t: Turn }) {
  const { game } = useHost();
  // a bar each for the best bids; a big table's lower bids and its passes go in a row underneath
  // (the order, who is top, tied or second: core/reveal.ts, as the console's chart and the phones' list)
  const r = revealedBids(game);
  const { bars, rest } = revealChart(r, MAX_BARS);
  const shown = useBarsUp(bars.length, `${t.giftId}|${t.misfitId}|${t.openerId}`);
  const done = shown >= bars.length;
  const top = r?.top ?? 0;
  const revealTitle = screenLine('revealTitle', game).split('|');
  const colW = Math.min(24, (118 - 1.6 * Math.max(0, bars.length - 1)) / Math.max(1, bars.length));
  return (
    <div className="tvs-reveal">
      <GiftCard t={t} small />
      <section className="tvs-reveal-main">
        <header className="tvs-reveal-head">
          <span className="tvs-pill tint mo-down"><Icon name="envelope" /> {screenLine('revealKicker', game)}</span>
          <h1 className="tvs-h2 f6-disp mo-up">{revealTitle[0]} <span className="tvs-accent">{revealTitle[1]}</span></h1>
        </header>
        {bars.length ? (
          <div className="tvs-chart" data-testid="tv-reveal-chart" style={vars({ '--col': u(colW) })}>
            {bars.map((bid, i) => {
              const pid = bid.id, isTop = bid.top, runner = !!bid.runner;
              const up = i < shown;
              return (
                <div key={pid} className={`tvs-col${up ? ' shown' : ''}${isTop ? ' top' : runner ? ' runner' : ''}`} style={vars({ '--h': `${((bid.amount / Math.max(1, top)) * 78 + 22).toFixed(1)}%` })}>
                  <div className="tvs-col-well">
                    {up && (isTop || runner) && <span className={`fz-sticker tvs-sticker tvs-col-sticker${runner ? ' yel' : ''}`}>{isTop ? (r?.tie ? 'TIED' : 'TOP BID') : 'SECOND'}</span>}
                    <div className="tvs-colbar"><span className="tvs-col-amount f6-disp f6-num">{up ? bid.amount : '?'}</span></div>
                  </div>
                  <Av id={pid} size={Math.min(6.5, colW * 0.42)} />
                  <Fit text={nameOf(game, pid)} row={bars.map((x) => nameOf(game, x.id))} width={colW - 0.6} max={Math.min(2.8, colW * 0.2)} min={1.25} lines={2} className="tvs-col-name" />
                </div>
              );
            })}
          </div>
        ) : <div className="tvs-nobids mo-pop"><span className="fz-sticker tvs-sticker big ink">NO BIDS</span></div>}
        <div className="tvs-rest">
          {done && rest.length > 0 && <>
            <span className="tvs-k mo-fade">{bars.length ? 'Also in' : 'Everyone passed'}</span>
            {rest.map(({ id: pid, ...bid }, i) => (
              <span key={pid} className="tvs-rest-item mo-pop" style={vars({ '--i': i })} title={nameOf(game, pid)}><Av id={pid} size={3.8} /><b className="f6-num">{bid.amount > 0 ? bid.amount : 'pass'}</b></span>
            ))}
          </>}
        </div>
        <div className="tvs-outcome">{done && <Outcome />}</div>
      </section>
    </div>
  );
}

/** What the bids mean, once they are all up: who is top, a tie, and who the table waits for. */
function Outcome() {
  const { game } = useHost();
  const o = revealOutcome(game);
  if (!o) return null;
  const opener = nameOf(game, o.sitter);
  const top = o.top, c1 = o.challenger;
  if (o.kind === 'nobids') {
    return o.auction ? <><p className="tvs-outcome-line mo-up">Nobody bid for the Misfit.</p><Wait>{opener} picks someone to duel</Wait></>
      : <><p className="tvs-outcome-line why mo-up" data-testid="tv-gambit-why">{GAMBIT_WHY}</p><Wait>{opener} is choosing on their device</Wait></>;
  }
  if (o.kind === 'tie') {
    return <>
      <p className="tvs-outcome-line mo-up"><strong className="tvs-gold">{o.n === 2 ? 'A tie!' : `A ${o.n}-way tie!`}</strong> {o.n} players bid {chipWord(top)}. A party game settles it.</p>
      <Wait>{opener} chooses: fight or yield</Wait>
    </>;
  }
  if (o.kind === 'second') {
    return <>
      <p className="tvs-outcome-line mo-up">Highest bid: <strong>{nameOf(game, c1)}</strong> ({chipWord(top)}). Second: {nameOf(game, o.second)}.</p>
      <Wait>{opener} chooses: fight or yield</Wait>
    </>;
  }
  return <p className="tvs-outcome-line mo-up">Highest bid: <strong>{nameOf(game, c1)}</strong> ({chipWord(top)}). Next: the duel with {opener}.</p>;
}

// --- who faces whom ------------------------------------------------------------------------------------------

export function VersusScene({ a, b, kicker, title, foot, mid = 'VS', roles, children }: {
  a?: PlayerId; b?: PlayerId; kicker: string; title?: ReactNode; foot?: ReactNode; mid?: string; roles?: [string, string]; children?: ReactNode;
}) {
  const { game } = useHost();
  // both names in a box of one height (the taller of the two), so the two cards' avatars and roles stand level when one
  // name takes two lines (a long name used to push its own avatar up: Kevin's TV review, 2026-11-27)
  const max = children ? 6 : 8.5;
  const boxH = Math.max(...[a, b].map((id) => { const f = fitText(nameOf(game, id).toUpperCase(), { width: 58, max, min: 3, maxLines: 2, upper: true }); return f.size * f.lines * 1.22; }));
  const side = (id: PlayerId | undefined, cls: string, role?: string) => (
    <div className={`tvs-side ${cls} ${cls === 'red' ? 'mo-right' : 'mo-left'}`} data-player-id={id}>
      <div className="fz-halftone tvs-halftone" />
      <Av id={id} size={children ? 15 : 25} />
      <div className="tvs-side-namebox" style={{ height: u(boxH) }}><Fit text={nameOf(game, id)} width={58} max={max} min={3} lines={2} upper className="tvs-side-name f6-disp" /></div>
      {role && <div className="tvs-side-role">{role}</div>}
    </div>
  );
  return (
    <div className={`tvs-versus${children ? ' with-stage' : ''}`}>
      <header className="tvs-versus-head">
        <span className="fz-sticker tvs-sticker big ink">{kicker}</span>
        {title && <h1 className="tvs-h2 f6-disp mo-up">{title}</h1>}
      </header>
      <div className="tvs-versus-row">
        {side(a, 'red', roles?.[0])}
        <span className="tvs-vs f6-disp fz-riso f6-wiggle">{mid}</span>
        {side(b, 'green', roles?.[1])}
      </div>
      {children && <div className="tvs-versus-stage">{children}</div>}
      {foot && <div className="tvs-versus-foot mo-up" style={vars({ '--i': 2 })}>{foot}</div>}
    </div>
  );
}

export function TiebreakDuelScene({ t }: { t: Turn }) {
  const { step, choice } = useDuelGame();          // the picker, the wheel or the duel's name: only when duel picking is on
  return (
    <VersusScene a={t.challengerId} b={t.defenderId} kicker="TIEBREAK" foot={<span className="tvs-gold">The winner goes on to duel for the gift.</span>}>
      {(step || choice) ? <DuelGameStage compact /> : null}
    </VersusScene>
  );
}

// --- one player deciding -------------------------------------------------------------------------------------

export function SpotScene({ who, kicker, title, sub, wait, children }: { who?: PlayerId; kicker: string; title: string; sub?: ReactNode; wait?: ReactNode; children?: ReactNode }) {
  return (
    <div className="tvs-spot">
      {who && <div className="tvs-spot-face mo-pop"><Av id={who} size={30} /></div>}
      <div className="tvs-spot-txt">
        <span className="fz-sticker tvs-sticker big ink">{kicker}</span>
        <Fit text={title} width={who ? 112 : 155} max={children ? 6.6 : 8.5} min={3.4} lines={2} className="tvs-h1 f6-disp mo-up" />
        {sub && <p className="tvs-sub mo-up" style={vars({ '--i': 1 })}>{sub}</p>}
        {children}
        {wait && <Wait>{wait}</Wait>}
      </div>
    </div>
  );
}

/** The two ways a Misfit Lottery turn can go. */
export function Paths({ who }: { who: string }) {
  return (
    <div className="tvs-paths">
      <div className="tvs-path mo-up" style={vars({ '--i': 1 })}><b><Icon name="target" /> Steal a gift</b><span>Duel a player for theirs. The loser takes the Misfit.</span></div>
      <div className="tvs-path mo-up" style={vars({ '--i': 2 })}><b><Icon name="bid" /> Auction the Misfit</b><span>Everyone bids. {who} duels the highest bidder.</span></div>
    </div>
  );
}

// --- AI Art Critic (the two duellists draw, an AI critic picks) ---------------------------------------------


/** The review's boxes on the shared screen (u): a critique beside its drawing, and the verdict beside the stakes.
 *  The sizes the words are set at come from these (ui/tvstage.css gives the boxes the same room). */
const CRITIQUE_W = 48, CRITIQUE_H = 24, VERDICT_W = 84, VERDICT_H = 18;
export function DrawOffScene() {
  const { game, tv, room } = useHost();
  const now = useServerNow(250);
  const mg = game.minigame as DrawOff | undefined;
  const ends = mg?.phase === 'prompt_reveal' ? mg.promptRevealEndTime : mg?.phase === 'drawing' ? mg.drawingEndTime : null;
  // (a contest the critic could not decide has no winner to sound)
  useClockSounds(mg?.type === 'draw_off' && !mg.failed ? mg.phase : '', ends ? secsLeft(ends, now) : 0, tv, drawOffSounds(!!mg?.paper, mg?.voice?.state === 'ready'));
  if (!mg || mg.type !== 'draw_off') return <SpotScene kicker="AI DRAW OFF" title={screenLine('drawOffSharpening', game)} />;
  const subs = mg.submissions || {};
  const winners = new Set(mg.winners || []);
  const lab = !!game.currentTurn?.lab;
  const results = mg.phase === 'results';
  const withCritic = mg.phase === 'judging' || mg.phase === 'stuck';
  const order = results ? (mg.rankings || mg.participants) : mg.participants;
  // a winner and a review to read aloud: the review is the scene (the cards small beside their words), and it stays
  // until the host or a duellist presses Continue
  const read = results && !!mg.winners?.length;
  const asking = mg.phase === 'consent';   // (each duellist says on their phone whether their drawing may go to the critic)
  const head = asking ? consentLine(game, mg)
    : mg.phase === 'prompt_reveal' ? 'Drawing starts in a moment…'
    : mg.phase === 'photo' ? 'Pens down! Photograph your drawings'
    : mg.phase === 'drawing' && mg.paper ? 'Drawing on paper'
    : mg.phase === 'drawing' ? `${drawOffDone(mg).done} of ${drawOffDone(mg).total} done`
    : mg.phase === 'judging' ? <CriticLine game={game} />
    : mg.phase === 'stuck' ? 'The critic has stepped out. The host is fetching them back.'
    : mg.winners?.length ? `${nameOf(game, mg.winners[0])} wins the drawing duel!` : lab ? 'The critic could not decide' : 'The critic could not decide: the host picks';
  return (
    <div className={`tvs-drawoff ${mg.phase}${read ? ' read' : ''}`}>
      <header className="tvs-drawoff-head">
        {!read && <span className="tvs-pill ink"><Icon name="critic" /> AI critic</span>}
        <Fit text={asking ? judgedBy(mg) : `“${mg.prompt}”`} width={150} max={read ? 3.4 : results || mg.phase === 'drawing' || mg.phase === 'photo' || withCritic ? 4.6 : 7} min={read ? 2.2 : 2.6} lines={read ? 1 : 2} className="tvs-drawoff-prompt f6-disp mo-slam" />
        <div className="tvs-drawoff-status" hidden={read}>
          <span data-testid="tv-drawoff-status">{head}</span>
          {mg.phase === 'drawing' && mg.drawingEndTime != null && <span className="tvs-clock f6-disp f6-num">{secsLeft(mg.drawingEndTime, now)}s</span>}
        </div>
      </header>
      <div className="tvs-drawoff-cards">
        {order.map((pid, i) => {
          const s = mg.scores?.[pid];
          // the drawing as it grows (the phone sends what is on its pad), then the one handed in
          const img = results ? mg.submissions?.[pid] : mg.phase === 'drawing' ? (mg.submissions?.[pid] || mg.live?.[pid]) : withCritic || mg.phase === 'photo' ? mg.submissions?.[pid] : undefined;
          return (
            <div key={pid} className={`tvs-drawcard${winners.has(pid) ? ' winner' : ''} mo-up`} style={vars({ '--i': i })}>
              {winners.has(pid) && <span className="fz-sticker mint tvs-sticker big tvs-drawcard-sticker"><Icon name="trophy" /> WINNER</span>}
              <div className="tvs-drawcard-who"><Av id={pid} size={read ? 4.4 : 5.5} /><Fit text={nameOf(game, pid)} width={results ? 34 : 60} max={3.4} min={1.8} className="f6-disp" />
                {read && s && <span className="tvs-drawcard-n f6-disp f6-num">{s.rating}<span>/100</span></span>}</div>
              <div className="tvs-drawcard-well" data-testid={`tv-drawcard-${pid}`}>
                {!results && img && img !== 'data:,' && subs[pid] && <span className="tvs-drawcard-done"><Icon name="check" /> {mg.phase === 'judging' ? 'With the critic' : mg.phase === 'stuck' ? 'Kept safe' : 'Done!'}</span>}
                {img && img !== 'data:,' ? <img src={img} alt={`${nameOf(game, pid)}'s drawing`} />
                  : <span className="tvs-drawcard-wait">{results || mg.phase === 'stuck' ? 'No drawing' : mg.phase === 'judging' ? 'With the critic' : subs[pid] ? <><Icon name="check" /> Done!</> : mg.phase === 'photo' ? 'Taking the photo…' : mg.phase === 'drawing' ? (mg.paper ? 'Drawing on paper…' : 'Drawing…') : asking ? (mg.consent?.[pid] ? <><Icon name="check" /> {mg.paper ? 'Ready' : 'Agreed'}</> : mg.paper ? 'Finding paper…' : 'Deciding…') : 'Get ready'}</span>}
              </div>
              {results && (s || mg.failed) && (
                <div className="tvs-drawcard-score">
                  {s && !read && <div className="tvs-drawcard-n f6-disp f6-num">{s.rating}<span>/100</span></div>}
                  {s?.critique && <p className="tvs-drawcard-critique" style={{ fontSize: u(fitBlock(`“${s.critique}”`, { width: CRITIQUE_W, height: CRITIQUE_H, max: 2.6, min: 1.6, leading: 1.3 }).size) }}>“{s.critique}”</p>}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {/* the one announcement: what the winner takes (then the duel is settled with no verdict after it), and beside it
          the whole review at the biggest size it fits */}
      {read && (
        <div className={`tvs-drawoff-foot${lab ? ' alone' : ''}`}>
          <StakesLines stakes={mg.stakes} game={game} big />
          {mg.wittyVerdict && <p className="tvs-drawoff-verdict mo-up" data-testid="tv-drawoff-verdict" style={{ fontSize: u(fitBlock(mg.wittyVerdict, { width: VERDICT_W, height: VERDICT_H, max: 2.7, min: 1.7, leading: 1.4 }).size) }}><Icon name="masks" /> {mg.wittyVerdict}</p>}
        </div>
      )}
      {read && <p className="tvs-drawoff-next" data-testid="tv-drawoff-next">{mg.voice?.state === 'making' ? 'The critic is clearing their throat…' : lab ? 'Practice: nothing is won or lost.' : mg.voice?.state === 'ready' ? 'When the critic has finished, the host or a duellist presses Continue.' : 'Read it out, then the host or a duellist presses Continue.'}</p>}
      {read && tv && mg.voice && <ReviewVoice room={room} voice={mg.voice} now={now} />}
      {results && !mg.winners?.length && <p className="tvs-drawoff-verdict mo-up" data-testid="drawoff-no-contest">The critic could not decide ({mg.failed}). {lab ? 'In a real duel the host would pick the winner.' : 'Next, the host picks the winner.'}</p>}
    </div>
  );
}
