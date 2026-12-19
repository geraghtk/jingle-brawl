// The phone's status card: what's happening and — when it's my move — my options.
import { giftsAhead, sendList } from '../core/pledge';
import { isClassic, styleOf } from '../core/classic';
import { dayWords, waitingFor } from '../core/ahead';
import { catalogue, likesOf } from '../core/invite';
import { GamePoll } from '../ui/GamePoll';
import { duelApps } from '../core/duelgame';
import { ClassicChoice, ClassicFinal } from './ClassicCard';
import { useServerNow } from '../net/hooks';
import { GiftPhoto, Unwrap } from '../ui/Unwrap';
import { PledgeCard } from './PledgeCard';
import { roomGameHow } from '../core/settings';
import { useState } from 'react';
import type { ReactNode } from 'react';
import { nameOf } from '../core/names';
import { revealOutcome } from '../core/reveal';
import { gambitTargets, reprisalTargets, stealTargets } from '../core/rules';
import { giftOnTable } from '../core/turn';
import { minCost } from '../core/settings';
import { partyMvps, partyScore, partyStandings } from '../core/scoring';
import type { Turn } from '../core/types';
import { Avatar } from '../ui/avatar';
import { FitName } from '../ui/FittedName';
import { theGift } from '../ui/notes';
import { dividendNote, reprisalNote, spectatorLoserNote, voteStakeNote } from '../ui/notes';
import { voteStatus } from '../core/voting';
import { betsOpen, duelAppInfo, duelGameStep, duelOptions, duelPicker, SPIN_MS, WHEEL_HOLD_MS, whoPlaysLine } from '../core/duelgame';
import type { DuelApp } from '../core/duelgame';
import { DuelWheel, iconMissing, useWheelPhase } from '../ui/DuelWheel';
import { wheelIcon } from '../ui/wheelLayout';
import { useServerOffset } from '../net/hooks';
import { exclaim, screenLine } from '../ui/quips/pick';
import { useSecondsLeft } from '../ui/PartyResults';
import { AskBar } from './AskBar';
import { usePlayer } from './PlayerContext';
import { awaitedDuelists, pendingDuel } from '../core/duelready';
import { RevealedBids } from './RevealedBids';
import './names.css';
import { Glyphs, Icon } from '../ui/icons';


function Card({ tone, children }: { tone?: 'your-turn' | 'active' | 'callit'; children: ReactNode }) {
  return <div className={`card status-card${tone ? ` ${tone}` : ''}`} id="status-card" data-testid="status-card">{children}</div>;
}

const Simple = ({ icon, title, desc, tone }: { icon: string; title: ReactNode; desc?: ReactNode; tone?: 'your-turn' | 'active' }) => (
  <Card tone={tone}>
    <div className="status-icon"><Glyphs>{icon}</Glyphs></div>
    <div className="status-title">{title}</div>
    {desc != null && <div className="status-desc">{desc}</div>}
  </Card>
);

const ordinal = (n: number) => {
  const s = ['th', 'st', 'nd', 'rd'], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
};

export function StatusCard() {
  const { game, me } = usePlayer();
  const t = game.currentTurn;
  if (!t) {
    if (game.phase === 'lobby') return <Lobby />;
    if (game.phase === 'main') return <Idle />;
    if (game.phase === 'endgame') return <EndgameIdle />;
    return <Final />;
  }
  // a duel waiting for its duelists: theirs is the button that starts it
  if (pendingDuel(game)?.duelists.includes(me)) return <DuelReady t={t} />;
  switch (t.phase) {
    case 'unwrapping': return <Unwrapping t={t} />;
    case 'naming': return t.openerId === me ? <NameYourGift /> : <Simple icon="🎁" title={`${nm(game, t.openerId)} is unwrapping a gift`} desc={isClassic(game) ? 'Their go is over as soon as they say what it is.' : 'Bids open as soon as they say what it is.'} />;
    case 'bidding': return t.openerId === me ? <OpenerWaiting t={t} /> : null;
    case 'reveal': return <Reveal t={t} />;
    case 'yield_choice': return <YieldChoice t={t} />;
    case 'duel': return <Duel t={t} />;
    case 'reprisal': return <ReprisalWatch t={t} />;
    case 'classic_choice': return <ClassicChoice t={t} />;
    case 'classic_final': return <ClassicFinal t={t} />;
    case 'endgame_choice': return <EndgameChoice t={t} />;
    case 'endgame_steal_select': return <StealSelect t={t} />;
    case 'endgame_nobids': return <NoBids t={t} />;
    case 'endgame_bidding': case 'endgame_reveal': return <EndgameAuction t={t} />;
    case 'tiebreaker_pending': return <Simple icon="⚖️" title="Tiebreaker Pending" desc="Waiting for tiebreaker to start..." />;
    default: return <Simple icon="⏳" title="Waiting..." desc="Watch the shared screen." />;
  }
}

/** You were drawn from the sack: say what you unwrapped, and the bidding opens (it used to be the host who typed it). */
/** A gift entered beforehand is being unwrapped on every screen (ui/Unwrap.tsx). */
function Unwrapping({ t }: { t: Turn }) {
  const { game } = usePlayer();
  const now = useServerNow(200);
  return <Card><Unwrap game={game} t={t} now={now} where="phone" /></Card>;
}

function NameYourGift() {
  const { send, game, me } = usePlayer();
  const [name, setName] = useState('');
  const go = () => { if (name.trim()) void send({ type: 'name_gift', name: name.trim() }); };
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Glyphs>🎁</Glyphs></div>
      <div className="status-title" data-testid="drawn-title">{screenLine('youWereDrawn', game, me)}</div>
      <div className="status-desc">Pick a gift from the pile, unwrap it, and tell everyone what it is.</div>
      <form style={{ display: 'grid', gap: '.6rem', marginTop: '1rem' }} onSubmit={(e) => { e.preventDefault(); go(); }}>
        <input className="ph-field" style={{ marginBottom: 0 }} data-testid="name-gift-input" maxLength={40} placeholder="What did you unwrap?" value={name} onChange={(e) => setName(e.target.value)} autoFocus />
        <button className="btn btn-primary" data-testid="name-gift-submit" disabled={!name.trim()} type="submit"><Icon name="gift" /> {isClassic(game) ? "That's it" : "That's it: open the bidding"}</button>
      </form>
    </Card>
  );
}

/** One of the duelists of a duel about to start: "Ready", and the duel starts when both are (core/duelready.ts). It used
 *  to wait for the host's Start button. */
function DuelReady({ t }: { t: Turn }) {
  const { game, me, send } = usePlayer();
  const pd = pendingDuel(game)!;
  const rival = pd.duelists.find((id) => id !== me)!;
  const ready = !!t.duelReady?.[me];
  const waiting = awaitedDuelists(game, pd);
  const gift = giftOnTable(game, t).named || 'the gift';
  const revealed = t.phase === 'reveal' || t.phase === 'endgame_reveal';   // (the duelists see the bids too)
  return (
    <>
    {revealed && <RevealedBids what={gift} />}
    <Card tone="your-turn">
      <div className="duel-you-row">
        <Avatar name={nm(game, me)} avatar={game.players?.[me]?.avatar} size={48} />
        <span className="duel-you-vs f6-disp">vs</span>
        <Avatar name={nm(game, rival)} avatar={game.players?.[rival]?.avatar} size={48} />
      </div>
      <div className="status-title">You duel <FitName name={nm(game, rival)} chars={12} lines={1} /></div>
      <div className="status-desc">For {theGift(gift)}.</div>
      {!ready ? (
        <button className="btn btn-primary" style={{ width: '100%', marginTop: '1rem' }} data-testid="duel-ready" onClick={() => send({ type: 'duel_ready' })}><Icon name="duel" /> I'm ready</button>
      ) : (
        <div className="status-desc" data-testid="duel-ready-wait" style={{ marginTop: '1rem' }}>{waiting.length ? `Ready! Waiting for ${nm(game, rival)}...` : screenLine('duelStart', game, me)}</div>
      )}
    </Card>
    </>
  );
}

/** A game made ahead: the games on offer, for this guest to tag, with how many have tagged each (core/invite.ts). */
function InvitePoll() {
  const { game, me, send } = usePlayer();
  const poll = game.poll || {};
  const games = catalogue(game).map((g) => ({ key: g.key, kind: g.kind, label: g.label, line: g.line, likes: poll[g.key] || 0 }));
  const mine = likesOf(game, me);
  return (
    <div className="lobby-playlist" data-testid="lobby-invite-poll">
      <div className="f6-cap lineup-label">Which games do you fancy?</div>
      <p className="lobby-kind">Pick the ones you would like to play. Your host sees what everyone picked and chooses the games on the day.</p>
      <GamePoll games={games} mine={mine} onLike={(key, on) => { void send({ type: 'like', game: key, on }, { quiet: true }); }} />
    </div>
  );
}

/** What will be played, for a guest in the lobby: the game itself, the games on phones and the duels in the room. */
function Playlist() {
  const { game, cfg } = usePlayer();
  const style = styleOf(game);
  const apps = style === 'classic' ? [] : duelApps(game).map((a) => duelAppInfo(a)?.label).filter((x): x is string => !!x);
  const room = style === 'classic' ? [] : cfg.duelGames;
  const kind = style === 'classic' ? 'A classic exchange: open a gift, or steal one. No duels.' : style === 'classic_duels' ? 'A classic exchange where a steal has to be won in a duel.' : 'Bid in secret, then duel for the gift.';
  return (
    <div className="lobby-playlist" data-testid="lobby-playlist">
      <div className="f6-cap lineup-label">What we are playing</div>
      <p className="lobby-kind">{kind}</p>
      {apps.length > 0 && <p><b>On your phones:</b> {apps.join(', ')}.</p>}
      {room.length > 0 && <p><b>In the room:</b> {room.join(', ')}.</p>}
    </div>
  );
}

function Lobby() {
  const { game, me, room, player } = usePlayer();
  const entries = Object.entries(game.players || {});
  return (
    <Card>
      <div className="f6-cap">Room {room} · you're in</div>
      <div className="lobby-title f6-disp fz-riso">Yule<span className="lobby-accent">Duel</span></div>
      <div className="lobby-tag" data-testid="lobby-tag">{screenLine('lobbyTagline', game)}</div>
      <div className="final-stats">
        <div className="fstat"><div className="fstat-v f6-disp f6-num"><span className="f6-coin" /> {player.chips}</div><div className="fstat-k">your chips</div></div>
        <div className="fstat accent"><div className="fstat-v f6-disp f6-num">{entries.length}</div><div className="fstat-k">in the lobby</div></div>
      </div>
      {waitingFor(game) != null && <p className="lobby-day" data-testid="lobby-day">The party is on <b>{dayWords(waitingFor(game)!)}</b>. You are in: come back to this page on the day.</p>}
      {giftsAhead(game) && <PledgeCard />}
      {waitingFor(game) != null && catalogue(game).length > 0 ? <InvitePoll /> : <Playlist />}
      <div className="f6-cap lineup-label">Lineup</div>
      <div className="lineup">
        {/* (the lineup always holds this phone's own player, so there is no "just you" line to show) */}
        {entries.map(([id, p]) => (
          <div className="lineup-row" key={id}>
            <Avatar name={p.name} avatar={p.avatar} />
            <span className="lineup-nm">{p.name}</span>
            <span className={`f6-chip lineup-chip${id === me ? ' you' : ''}`} data-testid={`lineup-chip-${id}`}>{id === me ? 'You' : !giftsAhead(game) || p.isBot ? 'Ready' : game.pledges?.[id] ? 'Gift in' : 'No gift yet'}</span>
          </div>
        ))}
      </div>
      <div className="status-desc" style={{ marginTop: 12 }} data-testid="lobby-waiting-host">{screenLine('lobbyWaitingHost', game)}</div>
    </Card>
  );
}

function Idle() {
  const { game, me, player, cfg } = usePlayer();
  if (player.giftId) {
    return (
      <Card>
        <div className="status-icon"><Icon name="check" /></div>
        <div className="status-title" data-testid="have-gift-title">{screenLine('haveGift', game, me)}</div>
        <div className="status-desc">{screenLine('haveGiftSub', game, me)}</div>
        <div className="help-box success">
          <div className="help-title"><Icon name="shield" /> Defending is FREE</div>
          <div className="help-content">
            If challenged, you <strong>don't pay anything</strong> to defend.<br />
            If you lose: {dividendNote(cfg, true)} and a <strong>Reprisal</strong> chance!
          </div>
        </div>
      </Card>
    );
  }
  return (
    <Card tone="active">
      <div className="status-icon"><Icon name="santa" /></div>
      <div className="status-title" data-testid="in-the-bag-title">{screenLine('inTheBag', game, me)}</div>
      <div className="status-desc">{screenLine('inTheBagSub', game, me)}</div>
      <div className="help-box">
        <div className="help-title"><Icon name="idea" /> What happens next?</div>
        <div className="help-content">
          When drawn, you'll open a gift. Others can <strong>bid chips</strong> to challenge you for it.<br />
          No bids? Use <strong>Grump's Gambit</strong> to steal someone else's gift!
        </div>
      </div>
    </Card>
  );
}

function EndgameIdle() {
  const { player } = usePlayer();
  return (
    <Card tone="active">
      <div className="status-icon"><Icon name="bid" /></div>
      <div className="status-title">Misfit Lottery!</div>
      <div className="status-desc">{player.giftId ? 'You have a gift! Watch for auction opportunities.' : 'You need a gift - watch for your turn!'}</div>
      <div className="help-box warning">
        <div className="help-title"><Icon name="tent" /> Endgame Rules</div>
        <div className="help-content">
          <strong>Path A:</strong> Giftless player can steal any player's gift (loser takes misfit)<br />
          <strong>Path B:</strong> Auction for misfit - anyone can bid!
        </div>
      </div>
    </Card>
  );
}

function Final() {
  const { game, me, player } = usePlayer();
  // the standings are the Party Score (leftover chips are worth nothing); nobody scored: no places
  const standings = partyStandings(game.players);
  const rank = standings.some((r) => r.score > 0) ? standings.find((r) => r.id === me)?.place || 0 : 0;
  const champ = partyMvps(game.players).includes(me);
  const gift = player.giftId ? game.gifts?.[player.giftId] : null;
  const score = partyScore(player);
  return (
    <Card>
      <div className="f6-cap">Game over · your party</div>
      <div className="final-place f6-disp fz-riso" data-testid="final-place">{rank > 0 ? `${ordinal(rank)} place.` : 'Game over.'}</div>
      <div className="final-gift-wrap">
        {gift && game.giftPhotos?.[player.giftId!] ? <GiftPhoto game={game} giftId={player.giftId} className="final-gift-tile" /> : <div className={`final-gift-tile${gift ? '' : ' none'}`}>{gift ? <Icon name="gift" /> : '🫥'}</div>}
        {champ && <span className="fz-sticker yel final-champ"><Icon name="goat" /> G.O.A.T.</span>}
      </div>
      <div className="final-gift-name">{gift ? gift.name : 'No gift this year'}</div>
      <div className="final-stats">
        <div className="fstat"><div className="fstat-v f6-disp f6-num">{player.chips}</div><div className="fstat-k">chips left</div></div>
        <div className="fstat accent"><div className="fstat-v f6-disp f6-num">{gift ? <><Icon name="naughty" /> {gift.naughtyLevel ?? 0}</> : 'none'}</div><div className="fstat-k">gift naughty</div></div>
        {score > 0 && <div className="fstat"><div className="fstat-v f6-disp f6-num"><Icon name="medal" /> {score}</div><div className="fstat-k">party score</div></div>}
      </div>
      {(() => {
        // gifts entered beforehand: now the givers are known, so each phone says where its own gift goes
        const sent = sendList(game);
        const out = sent.find((r) => r.from === me), got = player.giftId ? sent.find((r) => r.giftId === player.giftId) : undefined;
        const nmOf = (id: string | null | undefined) => (id && game.players?.[id]?.name) || 'someone';
        if (!sent.length) return null;
        return (
          <div className="send-mine" data-testid="send-mine">
            {out && <div data-testid="send-out">{out.to === me ? `Your ${out.gift} came back to you. No postage!` : out.to ? `Send your ${out.gift} to ${nmOf(out.to)}.` : `Nobody ended up with your ${out.gift}. Keep it!`}</div>}
            {got && got.from !== me && <div data-testid="send-in">{`Your ${got.gift} is coming from ${nmOf(got.from)}.`}</div>}
          </div>
        );
      })()}
      <div className="status-desc" style={{ marginTop: 10 }}>{exclaim(screenLine('thanks', game))}</div>
    </Card>
  );
}

function OpenerWaiting({ t }: { t: Turn }) {
  const { game, me } = usePlayer();
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Icon name="gift" /></div>
      <div className="status-title">You opened "{giftOnTable(game, t).name}"!</div>
      <div className="status-desc" data-testid="opener-waiting">{screenLine('waitingForBids', game, me)}</div>
      <div className="help-box warning">
        <div className="help-title"><Icon name="wait" /> What's happening?</div>
        <div className="help-content">
          Others are deciding if they want to <strong>challenge you</strong> for this gift.<br /><br />
          <strong>If someone bids:</strong> Highest bidder fights you in a duel.<br />
          <strong>If no one bids:</strong> You keep it OR use <strong>Grump's Gambit</strong> to steal someone else's gift!
        </div>
      </div>
    </Card>
  );
}

const nm = (game: ReturnType<typeof usePlayer>['game'], id?: string | null) => nameOf(game, id, 'Unknown');

function Reveal({ t }: { t: Turn }) {
  const { game, me, send, cfg } = usePlayer();
  const [picking, setPicking] = useState(false);
  const o = revealOutcome(game);       // what the bids mean (core/reveal.ts: the TV and the console read the same)
  const giftName = giftOnTable(game, t).named;
  if (!o) return <RevealedBids id="status-card" what={giftName} />;
  if (t.openerId !== me) {
    // everyone else: the bids themselves, and what the table is waiting for
    const opener = nm(game, t.openerId);
    const who = (id: string) => (id === me ? 'you' : nm(game, id));
    const next = o.kind === 'nobids' ? <><strong>{opener}</strong> keeps the gift or plays a Grump's Gambit.</>
      : o.kind === 'single' ? <><strong>{o.challenger === me ? 'You' : who(o.challenger!)}</strong> {o.challenger === me ? 'duel' : 'duels'} <strong>{opener}</strong> for it.</>
      : <><strong>{opener}</strong> is choosing: fight or yield.</>;
    return <RevealedBids id="status-card" what={giftName} next={next} />;
  }
  const theBids = o.kind !== 'nobids' ? <RevealedBids what={giftName} /> : null;
  if (o.kind === 'nobids') {
    if (picking) return <GambitPicker t={t} onCancel={() => setPicking(false)} />;
    const canGambit = gambitTargets(game, t.giftId, me).length > 0;
    return (
      <Card tone="your-turn">
        <div className="status-icon"><Icon name="gift" /></div>
        <div className="status-title">No Challengers!</div>
        <div className="status-desc">Nobody bid. You can keep your gift or use Grump's Gambit!</div>
        <div className="help-box success">
          <div className="help-title">Your Options</div>
          <div className="help-content">
            <strong>Keep Gift:</strong> It's yours! Move on to next player.<br />
            <strong>Grump's Gambit:</strong> Pay the Minimum Cost to challenge anyone else's gift!
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginTop: '1rem' }}>
          <button className="btn btn-primary" data-testid="keep-gift" onClick={() => send({ type: 'keep' })}><Icon name="gift" /> Keep My Gift</button>
          {canGambit
            ? <button className="btn btn-gold" data-testid="gambit" onClick={() => setPicking(true)}><Icon name="gambit" /> Grump's Gambit</button>
            : <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', textAlign: 'center' }}>No other gifts to challenge yet</div>}
        </div>
      </Card>
    );
  }
  if (o.kind === 'single') {
    const cid = o.challenger, amount = o.top;
    return (
      <>
      <Card tone="your-turn">
        <div className="status-icon"><Icon name="duel" /></div>
        <div className="status-title">Duel Time!</div>
        <div className="status-desc">{nm(game, cid)} bid {amount} chips to challenge you!</div>
        <div className="help-box">
          <div className="help-title"><Icon name="shield" /> Get Ready to Defend!</div>
          <div className="help-content">
            <strong>Defending is FREE</strong> - you don't pay anything!<br />
            <strong>If you win:</strong> Keep your gift + win their bid (minus Santa Tax).<br />
            <strong>If you lose:</strong> {dividendNote(cfg, true)}{reprisalNote(cfg, t)}
          </div>
        </div>
      </Card>
      {theBids}
      </>
    );
  }
  const tied = o.kind === 'tie' ? o.leaders : [];
  const top = o.top;
  const [c1, c2] = o.kind === 'tie' ? o.leaders : [o.challenger, o.second];
  const fight = () => send({ type: 'fight' });   // the table works out who duels whom
  const yieldTo = () => send({ type: 'yield' });
  const choice = (title: ReactNode, desc: ReactNode, fightHelp: ReactNode, yieldHelp: ReactNode, fightBtn: ReactNode, yieldBtn: ReactNode, onFight: () => void, onYield: () => void, icon = '⚖️') => (
    <>
    <Card tone="your-turn">
      <div className="status-icon"><Glyphs>{icon}</Glyphs></div>
      <div className="status-title">{title}</div>
      <div className="status-desc">{desc}</div>
      <div className="help-box warning">
        <div className="help-title"><Icon name="run" /> Fight or Yield?</div>
        <div className="help-content"><strong>Fight:</strong> {fightHelp}<br /><strong>Yield:</strong> {yieldHelp}</div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginTop: '1rem' }}>
        <button className="btn btn-primary" data-testid="fight" onClick={onFight}>{fightBtn}</button>
        <button className="btn btn-gold" data-testid="yield" onClick={onYield}>{yieldBtn}</button>
      </div>
    </Card>
    {theBids}
    </>
  );
  if (tied.length >= 3) {
    return choice(`${tied.length}-WAY TIE!`, `${tied.map((id) => nm(game, id)).join(', ')} all bid ${top}. You decide!`,
      'They play a party game, and the winner duels YOU.', 'They play a party game, and the best two duel each other for your gift.',
      '⚔️ Fight! (party game first)', '🏃 Yield! (party game picks two)', fight, yieldTo);
  }
  if (tied.length === 2) {
    return choice(`TIE! ${nm(game, c1)} & ${nm(game, c2)}`, `Both bid ${top} chips. You decide!`,
      'They play a party game, and the winner duels YOU.', 'They duel each other for your gift.',
      '⚔️ Fight! (party game first)', `🏃 Yield! (${nm(game, c1)} vs ${nm(game, c2)})`, fight, yieldTo);
  }
  return choice(`${nm(game, c1)} wants your gift!`, `Bid: ${top} chips. Second place: ${nm(game, c2)}`,
    `Duel ${nm(game, c1)}!`, `${nm(game, c1)} fights ${nm(game, c2)} instead.`,
    `⚔️ Fight ${nm(game, c1)}!`, `🏃 Yield! (${nm(game, c1)} vs ${nm(game, c2)})`, fight, yieldTo, '⚔️');
}

function GambitPicker({ t, onCancel }: { t: Turn; onCancel: () => void }) {
  const { game, me, player, cfg, send } = usePlayer();
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Icon name="naughty" /></div>
      <div className="status-title">Grump's Gambit!</div>
      <div className="status-desc">Choose a gift to challenge:</div>
      <div style={{ maxHeight: 300, overflowY: 'auto', margin: '1rem 0' }}>
        {gambitTargets(game, t.giftId, me).map(([id, gift]) => {
          const cost = minCost(cfg, gift.naughtyLevel || 0);
          return <TargetOption key={id} testid={`gambit-target-${id}`} title={gift.name} sub={`Owner: ${nm(game, gift.ownerId)}`}
            naughty={gift.naughtyLevel} cost={cost} afford={player.chips >= cost} onPick={() => send({ type: 'gambit', giftId: id })} />;
        })}
      </div>
      <button className="btn btn-secondary" data-testid="cancel-gambit" onClick={onCancel} style={{ width: '100%' }}>← Cancel</button>
    </Card>
  );
}

/** A gift you could pay to challenge for (Gambit / Steal). */
export function TargetOption({ title, sub, naughty, cost, afford, onPick, testid }: {
  title: string; sub: string; naughty: number; cost: number; afford: boolean; onPick: () => void; testid: string;
}) {
  return (
    <div className={`action-option ${afford ? '' : 'disabled'}`} data-testid={testid} onClick={afford ? onPick : undefined}
      style={{ background: 'var(--bg-card-hover)', padding: '1rem', borderRadius: 8, marginBottom: '0.5rem', cursor: afford ? 'pointer' : 'not-allowed', opacity: afford ? 1 : 0.5 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <div style={{ fontWeight: 600 }}>{title}</div>
          <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>{sub}</div>
        </div>
        <div style={{ textAlign: 'right' }}>
          {naughty > 0 && <span style={{ background: 'var(--accent-red)', padding: '2px 6px', borderRadius: 4, fontSize: '0.75rem' }}><Icon name="naughty" /> {naughty}</span>}
          <div style={{ fontSize: '0.85rem', color: afford ? 'var(--accent-gold)' : 'var(--accent-red)' }}><Icon name="moneybag" /> {cost} chip{cost > 1 ? 's' : ''}</div>
        </div>
      </div>
    </div>
  );
}

function YieldChoice({ t }: { t: Turn }) {
  const { game, me, send } = usePlayer();
  const a = nm(game, t.selectedC1), b = nm(game, t.selectedC2);
  const amount = t.bids?.[t.selectedC1!]?.amount || 0;
  if (t.openerId !== me) return <Simple icon="🎲" tone="active" title={`${a} & ${b} Selected!`} desc={`Waiting for ${nm(game, t.openerId)} to choose: Fight or Yield?`} />;
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Icon name="dice" /></div>
      <div className="status-title">{a} & {b} Selected!</div>
      <div className="status-desc">Both bid {amount} chips. Your choice!</div>
      <div className="help-box warning">
        <div className="help-title"><Icon name="run" /> Fight or Yield?</div>
        <div className="help-content"><strong>Fight:</strong> They duel for the right to challenge YOU.<br /><strong>Yield:</strong> They fight each other for your gift directly.</div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginTop: '1rem' }}>
        <button className="btn btn-primary" data-testid="fight" onClick={() => send({ type: 'fight' })}><Icon name="duel" /> Fight! (party game first)</button>
        <button className="btn btn-gold" data-testid="yield" onClick={() => send({ type: 'yield' })}><Icon name="run" /> Yield! ({a} vs {b})</button>
      </div>
    </Card>
  );
}

function Duel({ t }: { t: Turn }) {
  const { game, me, send, cfg, player, toast } = usePlayer();
  const offset = useServerOffset();
  const secondsLeft = useSecondsLeft(t.voteEndsAt, offset); // re-renders while the vote clock runs
  const votes = voteStatus(game, Date.now() + offset);
  const gift = t.giftId ? game.gifts?.[t.giftId] : undefined;
  const mine = t.challengerId === me || t.defenderId === me;
  const step = duelGameStep(game);
  const spunAt = typeof t.wheel?.spunAt === 'number' ? t.wheel.spunAt : null;
  const wheel = useWheelPhase(spunAt, offset);                 // spinning, then held where it landed, then the duel's name
  const wheelUp = wheel === 'spinning' || wheel === 'landed';
  const justLanded = spunAt != null && Date.now() + offset < spunAt + SPIN_MS + WHEEL_HOLD_MS + 1200;
  const picking = !!step || wheelUp;
  const picker = duelPicker(game);
  const tableSize = Object.keys(game.players || {}).length;
  const appName = (o: { kind: string; app?: DuelApp; name: string }) => (o.kind === 'app' && o.app ? `${duelAppInfo(o.app)?.emoji} ${o.name}` : o.name);
  const duelGameLine = t.wheel && wheelUp
    ? <DuelWheel spin={t.wheel} offset={offset} size={300} minPx={7} iconsOnly={t.wheel.options.length > 8} sound={mine ? 'soft' : 'off'} />
    : t.duelGame
      ? <div className={`duel-game-line${justLanded ? ' mo-slam' : ''}`} data-testid="phone-duel-game"><span>The duel</span><strong><img className="yd-icon" src={wheelIcon(t.duelGame)} alt="" draggable={false} onError={iconMissing} /> {t.duelGame.name}</strong>{t.duelGame.kind === 'table' && roomGameHow(game.settings, t.duelGame.name) && <small data-testid="phone-duel-how">{roomGameHow(game.settings, t.duelGame.name)}</small>}{t.duelGame.kind === 'app' && <small data-testid="phone-duel-who">{t.duelGame.app === 'draw_off' ? 'the duellists draw · the AI judges' : t.duelSeries ? `on your phone · best of ${t.duelSeries.of}, a new crew each round` : t.duelRoster ? (t.duelRoster.includes(me) ? `on your phone · you are in this one` : `you are sitting this one out · back a side`) : `on your phone · ${whoPlaysLine(t.duelGame.app, tableSize)}`}</small>}</div>
      : step === 'picker' && picker !== me ? <div className="duel-game-line pending"><Icon name="target" /> {nm(game, picker)} is picking the duel…</div>
      : step === 'wheel' ? <div className="duel-game-line pending"><Icon name="wheel" /> Spinning the wheel…</div> : null;

  // The picker (the defender, or an under-16 duellist) chooses what gets played — or hands it to the wheel
  if (step === 'picker' && picker === me) {
    const defending = t.defenderId === me;
    const rival = nm(game, defending ? t.challengerId : t.defenderId);
    return (
      <Card tone="your-turn">
        <div className="f6-cap">{(player.age ?? 99) < 16 ? "You're under 16, so you pick" : "You're defending"}</div>
        <div className="status-title">Pick the duel</div>
        <div className="status-desc">{defending ? `${rival} challenged you${gift ? ` for ${theGift(gift.name)}` : ''}.` : `You're up against ${rival}.`} You choose how you fight.</div>
        <div className="duel-picker" role="list">
          {duelOptions(game).map((o, i) => (
            <button key={o.name} role="listitem" className="duel-pick" data-testid={`duel-game-${i}`} onClick={() => send({ type: 'pick_duel', index: i, name: o.name })}>
              <span className="duel-pick-name"><Glyphs>{appName(o)}</Glyphs></span>
              {o.kind === 'app' && <small data-testid={`duel-game-who-${i}`}>played on phones · {whoPlaysLine(o.app, tableSize)}</small>}
            </button>
          ))}
        </div>
        <button className="btn btn-secondary" data-testid="duel-game-spin" style={{ width: '100%', marginTop: 10 }}
          onClick={() => send({ type: 'spin' })}><Icon name="wheel" /> Let the wheel pick</button>
      </Card>
    );
  }
  const tally = !picking && votes.eligible.length > 0 && (
    <div className="callit-tally" data-testid="vote-tally">
      {votes.blocking
        ? <>The table is calling it · <strong>{votes.voted.length} of {votes.eligible.length}</strong> in{votes.endsAt != null && <> · {secondsLeft}s</>}</>
        : <>{votes.voted.length} of {votes.eligible.length} called it</>}
    </div>
  );

  if (mine) {
    const defending = t.defenderId === me;
    const opponentId = defending ? t.challengerId : t.defenderId;
    const opponent = nm(game, opponentId);
    return (
      <Card tone="your-turn">
        <div className="f6-cap">Duel</div>
        <div className="duel-you-row">
          <Avatar name={player.name} avatar={player.avatar} size={40} />
          <span className="duel-side you f6-disp" style={{ color: 'var(--accent)' }}>YOU</span>
          <span className="duel-vs-mini f6-disp fz-riso f6-wiggle">vs</span>
          <span className="duel-side f6-disp" style={{ color: 'var(--accent2)' }}><FitName name={opponent} chars={6.5} lines={3} min={0.38} upper /></span>
          <Avatar name={opponent} avatar={opponentId ? game.players?.[opponentId]?.avatar : undefined} size={40} />
        </div>
        {!!t.pot && (
          <div className="final-stats" style={{ margin: '4px 0 10px' }}>
            <div className="fstat"><div className="fstat-v f6-disp f6-num">{t.pot} <span className="f6-coin" /></div><div className="fstat-k">to the winner</div></div>
          </div>
        )}
        {duelGameLine}
        <div className="status-desc">{defending ? `You're defending against ${opponent}.` : `You're challenging ${opponent}.`}</div>
        {tally}
        <details className="howto">
          <summary>{defending ? 'What defending costs you' : 'What you have on the line'}</summary>
          <div className="howto-body">
            {defending
              ? <><strong>Defending is free.</strong><br /><strong>Win:</strong> keep your gift and take the pot.<br /><strong>Lose:</strong> {dividendNote(cfg, true)}{reprisalNote(cfg, t)}</>
              : <>Your bid is in the pot.<br /><strong>Win:</strong> take the gift and the pot (minus Santa Tax).<br /><strong>Lose:</strong> {dividendNote(cfg, false)}{reprisalNote(cfg, t)}</>}
          </div>
        </details>
      </Card>
    );
  }

  // A spectator: the vote is the whole screen — tap a corner to back them
  const myVote = t.duelVotes?.[me]?.votedFor;
  const canVote = !t.isTiebreak && !myVote && votes.accepting && !picking;
  const record = (id: string) => {
    const p = game.players?.[id];
    const w = p?.duelWins || 0, l = p?.duelLosses || 0;
    return w + l ? `${w}–${l} in duels` : 'First duel';
  };
  const vote = async (id: string) => {
    if (await send({ type: 'call_duel', pick: id })) toast(`Voted for ${nm(game, id)}! 🗳️`);
  };
  const corner = (id: string, side: 'red' | 'green') => {
    const inner = (
      <>
        <span className="callit-corner-tag">{side === 'red' ? 'Red corner' : 'Green corner'}</span>
        <Avatar name={nm(game, id)} avatar={game.players?.[id]?.avatar} size={48} />
        <span className="callit-name f6-disp"><FitName name={nm(game, id)} chars={6.5} lines={3} min={0.38} /></span>
        <span className="callit-record">{record(id)}</span>
        {canVote && <span className="callit-tap" aria-hidden>Tap to pick {nm(game, id)}</span>}
        {myVote === id && <span className="fz-sticker yel callit-pick">Your pick</span>}
      </>
    );
    const cls = `callit-corner ${side}${myVote === id ? ' picked' : ''}${myVote && myVote !== id ? ' faded' : ''}`;
    return canVote
      ? <button key={id} className={cls} data-testid={`vote-${id}`} aria-label={`🏆 ${nm(game, id)} wins`} onClick={() => vote(id)}>{inner}</button>
      : <div key={id} className={cls}>{inner}</div>;
  };
  return (
    <Card tone="callit">
      <div className="callit-head">
        <span className={`callit-title f6-disp${canVote ? ' yours' : ''}`} data-testid="callit-kicker">{canVote ? 'Your call' : myVote ? 'You called it' : 'Duel in progress'}</span>
        {canVote && votes.endsAt != null && <span className="callit-clock f6-num" aria-label={`${secondsLeft} seconds to vote`}>{secondsLeft}s</span>}
      </div>
      <div className="callit-q" data-testid="callit-q">{t.isTiebreak ? 'Tiebreak: the winner goes on to the duel' : canVote ? 'Who will win?' : `Who takes ${gift ? theGift(gift.name) : 'it'}?`}</div>
      {canVote && <div className="callit-for">They are duelling for {gift ? theGift(gift.name) : 'the gift'}.</div>}
      {duelGameLine}
      {canVote && <AskBar testid="callit-ask">Pick the winner: tap a corner</AskBar>}
      <div className="callit-corners">
        {corner(t.challengerId!, 'red')}
        <span className="callit-vs f6-disp fz-riso" aria-hidden>vs</span>
        {corner(t.defenderId!, 'green')}
      </div>
      {!t.isTiebreak && (
        <div className="callit-foot">
          {myVote ? <><Icon name="check" /> You voted for <strong>{nm(game, myVote)}</strong></>
            : picking ? <>Voting opens once the duel is picked.</>
            : canVote ? <>{voteStakeNote(cfg, player.chips, betsOpen(game, me), Object.keys(game.players || {}).length)}</>
            : <>Voting closed. Watch the shared screen.</>}
        </div>
      )}
      {!t.isTiebreak && tally}
      <details className="howto">
        <summary>How duels work</summary>
        <div className="howto-body">The <strong>defender picks the duel</strong> (rock-paper-scissors, thumb war…). {spectatorLoserNote(cfg, t)}</div>
      </details>
    </Card>
  );
}

function ReprisalWatch({ t }: { t: Turn }) {
  const { game, me } = usePlayer();
  const who = nm(game, t.reprisalPlayerId);
  // (only a gift the Reprisal may go for: not the one they have just lost, which the winner now holds)
  const target = !!t.reprisalPlayerId && reprisalTargets(game, t.excludedGiftId, t.reprisalPlayerId).some(([, g]) => g.ownerId === me);
  return (
    <Card tone="active">
      <div className="status-icon"><Icon name="reprisal" /></div>
      <div className="status-title">Reindeer Reprisal!</div>
      <div className="status-desc">{who || 'Player'} is choosing a target...</div>
      {target && (
        <div className="help-box warning">
          <div className="help-title">⚠️ You could be targeted!</div>
          <div className="help-content">{who} can challenge <strong>your gift</strong>. If they do, you'll defend (for free)!</div>
        </div>
      )}
    </Card>
  );
}

function EndgameChoice({ t }: { t: Turn }) {
  const { game, me, send } = usePlayer();
  if (t.activePlayerId !== me) return <Simple icon="🎰" tone="active" title="Misfit Lottery" desc={`${nm(game, t.activePlayerId)} is choosing their path...`} />;
  const canSteal = stealTargets(game, me).length > 0;
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Icon name="bid" /></div>
      <div className="status-title">Your Misfit Lottery Turn!</div>
      <div className="status-desc">Target: "{t.misfitName}"</div>
      <div className="help-box warning">
        <div className="help-title"><Icon name="target" /> Choose Your Path</div>
        <div className="help-content">
          <strong>Path A - Steal:</strong> Challenge any player's gift. Loser takes the misfit.<br />
          <strong>Path B - Auction:</strong> Let everyone bid on the misfit. You duel the highest bidder.
        </div>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', marginTop: '1rem' }}>
        {canSteal
          ? <button className="btn btn-primary" data-testid="path-a" onClick={() => send({ type: 'path', path: 'steal' })}><Icon name="target" /> Path A: Steal a Gift</button>
          : <div style={{ color: 'var(--text-muted)', textAlign: 'center', padding: '0.5rem' }}>No gifts to steal yet</div>}
        <button className="btn btn-gold" data-testid="path-b" onClick={() => send({ type: 'path', path: 'auction' })}><Icon name="bid" /> Path B: Auction for Misfit</button>
      </div>
    </Card>
  );
}

function StealSelect({ t }: { t: Turn }) {
  const { game, me, player, cfg, send } = usePlayer();
  if (t.activePlayerId !== me) {
    return (
      <Card tone="active">
        <div className="status-icon"><Icon name="target" /></div>
        <div className="status-title">Steal in Progress!</div>
        <div className="status-desc">{nm(game, t.activePlayerId)} is choosing a gift to steal...</div>
        {player.giftId && <div className="help-box warning"><div className="help-title">⚠️ You could be targeted!</div><div className="help-content">They might challenge YOUR gift!</div></div>}
      </Card>
    );
  }
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Icon name="target" /></div>
      <div className="status-title">Path A: Steal a Gift!</div>
      <div className="status-desc">Choose a gift to challenge. Loser takes "{t.misfitName}"</div>
      <div style={{ maxHeight: 300, overflowY: 'auto', margin: '1rem 0' }}>
        {stealTargets(game, me).map(([id, gift]) => {
          const cost = minCost(cfg, gift.naughtyLevel || 0);
          return <TargetOption key={id} testid={`steal-target-${id}`} title={gift.name} sub={`Owner: ${nm(game, gift.ownerId)}`}
            naughty={gift.naughtyLevel} cost={cost} afford={player.chips >= cost} onPick={() => send({ type: 'steal', giftId: id })} />;
        })}
      </div>
      <button className="btn btn-secondary" data-testid="cancel-steal" onClick={() => send({ type: 'cancel_steal' })} style={{ width: '100%' }}>← Back to Path Choice</button>
    </Card>
  );
}

function NoBids({ t }: { t: Turn }) {
  const { game, me, send } = usePlayer();
  if (t.activePlayerId !== me) return <Simple icon="🎰" tone="active" title="No Bids!" desc={`${nm(game, t.activePlayerId)} is choosing a defender...`} />;
  const others = Object.entries(game.players || {}).filter(([id]) => id !== me);
  return (
    <Card tone="your-turn">
      <div className="status-icon"><Icon name="bid" /></div>
      <div className="status-title">No Bids! Choose Your Challenger</div>
      <div className="status-desc">Duel someone for "{t.misfitName}". You get it either way!</div>
      <div className="help-box"><div className="help-content"><strong>Win:</strong> Get misfit FREE!<br /><strong>Lose:</strong> Get misfit, but pay 1 chip toll to defender.</div></div>
      <div style={{ maxHeight: 250, overflowY: 'auto', margin: '1rem 0' }}>
        {others.map(([id, p]) => (
          <div key={id} className="action-option" data-testid={`nobids-defender-${id}`} onClick={() => send({ type: 'nobids_defender', playerId: id })}
            style={{ background: 'var(--bg-card-hover)', padding: '1rem', borderRadius: 8, marginBottom: '0.5rem', cursor: 'pointer' }}>
            <div style={{ fontWeight: 600 }}><Icon name="duel" /> Challenge {p.name}</div>
          </div>
        ))}
      </div>
    </Card>
  );
}

function EndgameAuction({ t }: { t: Turn }) {
  const { game, me } = usePlayer();
  if (t.activePlayerId === me && t.phase === 'endgame_bidding') {
    return (
      <Card tone="your-turn">
        <div className="status-icon"><Icon name="bid" /></div>
        <div className="status-title">Auction in Progress!</div>
        <div className="status-desc">Others are bidding on "{t.misfitName}"</div>
        <div className="help-box"><div className="help-content">Wait for bids, then you'll duel the highest bidder (or choose a defender if no bids).</div></div>
      </Card>
    );
  }
  if (t.phase === 'endgame_reveal') {
    const top = revealOutcome(game)?.challenger;
    const active = t.activePlayerId === me ? 'you' : nm(game, t.activePlayerId);
    return <RevealedBids id="status-card" what={giftOnTable(game, t).named} next={top ? <><strong>{top === me ? 'You' : nm(game, top)}</strong> {top === me ? 'duel' : 'duels'} <strong>{active}</strong> for it.</> : undefined} />;
  }
  return <Simple icon="🎰" tone="active" title="Misfit Lottery" desc={`${nm(game, t.activePlayerId)}'s turn for "${t.misfitName}"`} />;
}
