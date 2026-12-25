// The phone's game screen: header, the card for the current moment, my gift, the table.
import { frozen, keepsScore, usesChips } from '../core/classic';
import { useEffect } from 'react';
import type { ComponentType } from 'react';
import { Avatar, avatarColor } from '../ui/avatar';
import { minCost } from '../core/settings';
import { GiftBox, NaughtyLine } from '../ui/GiftBox';
import { FitName } from '../ui/FittedName';
import { observe as mascotsObserve } from '../ui/mascots';
import { Recap } from '../ui/Recap';
import { finaleDue } from '../ui/clock';
import { BidPanel } from './BidPanel';
import { HandoverCard } from './HandoverCard';
import { DrawOffCard } from './DrawOffCard';
import { GremlinCard } from './GremlinCard';
import { RingTossCard } from './RingTossCard';
import { ConveyorCard } from './ConveyorCard';
import { RobotCard } from './RobotCard';
import { MechaCard } from './MechaCard';
import { DefenderPick } from './DefenderPick';
import { TowerProtoCard } from './TowerProtoCard';
import { WorkshopCard } from './WorkshopCard';
import { PartyCard } from './PartyCard';
import { usePlayer } from './PlayerContext';
import { ReprisalCard } from './ReprisalCard';
import { KeepCard } from './KeepCard';
import { StatusCard } from './StatusCard';
import { getDef } from '../core/minigames/registry';
import { GAMES } from '../core/party';
import type { PartyGame } from '../core/party';
import { ArenaWatch } from '../ui/ArenaWatch';
import { useServerNow } from '../net/hooks';
import { Briefing, GoFlash, OWN_OPENING, PracticeRibbon, useGo } from '../ui/Briefing';
import { Ceremony } from '../ui/Ceremony';
import { BonusSplash } from '../ui/BonusBanner';
import { useWakeLock } from '../ui/wakeLock';
import { usePartySound, useTapSound } from '../ui/usePartySound';
import { buzz } from '../ui/sound';
import { SoundToggle } from '../ui/SoundToggle';
import { VerdictModal } from './VerdictModal';
import { SnowcrossPhoneCard } from './SnowcrossEventCard';
import { Wardrobe } from '../ui/snowcross/Wardrobe';
import { snowcrossView } from '../core/minigames/snowcross/view';
import { SIDE_COLORS } from '../ui/teamColors';

/** The phone's card for each runtime mini-game (its stage on the TV: host/ArenaStage.tsx STAGES). */
const ARENA_CARDS: Record<string, ComponentType> = {
  pass_the_gremlin: GremlinCard,
  reindeer_ring_toss: RingTossCard,
  gift_conveyor: ConveyorCard,
  nutcracker_knockout: RobotCard,
  mecha_santa: MechaCard,
  elf_tower_wars: TowerProtoCard,
  north_pole_snowboard_cross: SnowcrossPhoneCard,
  toy_workshop: WorkshopCard,
};

/** How the mini-game ended, over the game's own card (it comes up a moment after the ending). */
function ArenaCeremony() {
  const { game, me } = usePlayer();
  const now = useServerNow(250);
  return game.arenaView ? <Ceremony game={game} av={game.arenaView} now={now} where="phone" me={me} /> : null;
}

/** A practice round is on: the phone says so too. */
function ArenaPractice() {
  const { game } = usePlayer();
  const now = useServerNow(500);
  const av = game.arenaView;
  return av?.practice && av.lifecycle !== 'briefing' ? <PracticeRibbon endsAt={av.lifecycle === 'active' ? av.practice.endsAt : undefined} now={now} /> : null;
}

/** The night's finale, once the last duel's verdict has had its moment. */
function Finale() {
  const { game, me } = usePlayer();
  const now = useServerNow(500);
  return finaleDue(game, now) && keepsScore(game) ? <Recap game={game} me={me} where="phone" /> : null;
}

/** The party's moments that are this player's own (ui/partySound.ts), and the soft tap of a button. Its own component:
 *  the room's clock ticks here, not in the whole screen. */
function PartySound() {
  const { game, me } = usePlayer();
  usePartySound(game, { kind: 'phone', me });
  useTapSound('party.phoneTap');
  return null;
}

/** Before a mini-game starts: how to play it and this phone's Ready button. */
function ArenaBriefing() {
  const { game, me, send } = usePlayer();
  const now = useServerNow(200);
  const av = game.arenaView!;
  const def = getDef(av.gameId);
  if (!def) return null;
  // (a game's own choice before the start: the rider's look in North Pole Snowboard Cross, the defender in Elf Snowball Chaos)
  // (in the knockout every entrant rides, in their team's colour; in the duel the two duelists)
  const riding = av.gameId === 'north_pole_snowboard_cross';
  const myTeam = riding && av.mode === 'captain_teams' ? snowcrossView(av.view).event?.teamOf[me] : undefined;
  const seatAt = !riding ? -1 : av.mode === 'captain_teams' ? (myTeam === 'A' ? 0 : myTeam === 'B' ? 1 : -1) : (av.duelists || av.participants).indexOf(me);
  const extra = seatAt >= 0 ? <Wardrobe team={SIDE_COLORS[seatAt === 1 ? 1 : 0]} onLook={(look) => { void send({ type: 'arena', action: { kind: 'look', look } }, { quiet: true }); }} /> : av.gameId === 'elf_tower_wars' && av.participants.includes(me) ? <DefenderPick /> : undefined;
  return <Briefing game={game} av={av} label={def.label} emoji={def.emoji} rules={def.rules} now={now} me={me} where="phone" extra={extra} onReady={() => { buzz(20); void send({ type: 'arena_ready' }, { quiet: true }); }} onFill={(bot) => { buzz(20); void send({ type: 'arena_fill', bot }); }} />;
}

export function GameScreen({ onLeave }: { onLeave: () => void }) {
  const { game, me, player, cfg } = usePlayer();
  const t = game.currentTurn;

  // Santa / elf / reindeer: only my own moments
  useEffect(() => { mascotsObserve(game, { me }); }, [game, me]);

  // Which card has the stage right now
  const iBid = t && ((t.phase === 'bidding' && t.openerId !== me) || (t.phase === 'endgame_bidding' && t.activePlayerId !== me));
  const myReprisal = t?.phase === 'reprisal' && t.reprisalPlayerId === me;
  const myKeep = t?.phase === 'keep_choice' && t.keep?.pid === me;   // I choose which gift to keep (KeepCard)
  const party = t?.phase === 'minigame_party';
  const drawOff = t?.phase === 'minigame_draw_off'; // AI Art Critic, a duel game
  const arenaGame = t?.phase === 'minigame_arena' ? game.arenaView?.gameId : undefined;
  const arena = !!arenaGame;
  const ArenaCard = arenaGame ? ARENA_CARDS[arenaGame] : undefined;
  const briefing = arena && game.arenaView?.lifecycle === 'briefing' && !!ArenaCard;   // the instructions, before the game's own card
  const showStatus = !iBid && !myReprisal && !myKeep && !party && !drawOff && !arena;
  // the table is bigger than this game holds and I am not one of its players this time (core/roster.ts)
  const partyGame = party ? game.minigame as PartyGame | undefined : undefined;
  // (unless the game has opened something to the watchers, such as the Conveyor's vote: then its own card)
  // (the snowboard knockout has its own card for a phone not in it: the event, the heat on the hill and the bracket)
  const ownWatch = arenaGame === 'north_pole_snowboard_cross';
  const sitting = arena ? game.arenaView!.mode !== 'direct_duel' && !game.arenaView!.participants.includes(me) && !game.arenaView!.open && !ownWatch
    : !!partyGame && !!GAMES[partyGame.type] && !(partyGame.participants || []).includes(me);
  const sittingTitle = arena ? getDef(arenaGame!)?.label : partyGame && GAMES[partyGame.type]?.label;
  const go = useGo(game.arenaView?.lifecycle, game.arenaView?.instanceId);
  useEffect(() => { if (go) buzz(30); }, [go]);
  useWakeLock(!!(party || drawOff || arena));          // a phone must not doze off in the middle of a mini-game

  const gift = player.giftId ? game.gifts?.[player.giftId] : undefined;
  const others = Object.entries(game.players || {}).filter(([id]) => id !== me);

  return (
    <div id="game-screen" className="game-screen">
      <div className="header">
        <div className="player-info">
          <Avatar name={player.name} avatar={player.avatar} size={40} />
          <div className="player-name" id="display-name"><FitName name={player.name} chars={13} lines={2} min={0.6} /></div>
        </div>
        <SoundToggle variant="icon" />
        {usesChips(game) && <div className="chip-count" aria-label={`${player.chips} chips`}><span className="jb-chip" /><span id="chip-display">{player.chips}</span></div>}
      </div>

      {/* the mascots' own place (ui/mascots.ts): in the page's flow, so a bubble never lies over a button */}
      <div data-mascot-slot="phone" />
      <PartySound />
      <BonusSplash game={game} where="phone" />
      <HandoverCard />
      {showStatus && <StatusCard />}
      {iBid && <BidPanel key={`${t!.phase}|${t!.giftId || t!.misfitId}`} />}
      {myReprisal && <ReprisalCard />}
      {myKeep && <KeepCard />}
      {party && !sitting && <PartyCard />}
      {sitting && <ArenaWatch testid="sitout-card" title={sittingTitle || 'Mini-game'} line={game.arenaView?.series ? 'You are sitting this round out. Watch the shared screen: a new crew plays each round.' : 'You are sitting this one out. Watch the shared screen: your turn to play is coming.'} />}
      {drawOff && <DrawOffCard />}
      {arena && sitting ? null : arena && briefing ? <ArenaBriefing />
        : arena && (ArenaCard ? <ArenaCard />
        // a game this page doesn't know (the room is newer than the page)
        : <div className="card" role="status" data-testid="arena-unknown"><p>This game needs a newer app. Reload this page to play.</p></div>)}
      {arena && go && !OWN_OPENING.has(arenaGame || '') && !!game.arenaView?.participants.includes(me) && <GoFlash />}
      {arena && game.arenaView?.practice && <ArenaPractice />}
      {arena && game.arenaView?.result && <ArenaCeremony />}

      {(gift || game.phase !== 'lobby') && (
        <div className="table-rows">
          {gift && (
            <div className="table-row" id="your-gift-card">
              <span className="table-row-k">Your gift</span>
              <GiftBox tag="span" mini hidden color={avatarColor(gift.name)} />
              <span className="table-row-v">
                <span className="table-row-gift" id="your-gift-name">{gift.name}</span>
                {usesChips(game) && <span className="naughty-line" id="your-gift-naughty"><NaughtyLine level={gift.naughtyLevel} cost={minCost(cfg, gift.naughtyLevel)} /></span>}
              </span>
              {!usesChips(game) && frozen(cfg, gift) && <span className="table-row-frozen" data-testid="gift-frozen">Frozen</span>}
            </div>
          )}
          {game.phase !== 'lobby' && (
            <div className="table-row" id="players-card">
              <span className="table-row-k">The table</span>
              <div className="players-list" id="players-list">
                {others.length === 0 ? <span className="table-row-empty">Nobody else yet</span>
                  : others.map(([id, p]) => (
                    <span key={id} className={`table-seat ${p.giftId ? 'has-gift' : ''}`} title={`${p.name}: ${p.giftId ? 'has a gift' : 'in the bag'}`}>
                      <Avatar name={p.name} avatar={p.avatar} size={30} />
                      <span className="table-seat-name">{p.name}</span>
                      {cfg.publicChips && <span className="table-seat-chips f6-num">{p.chips}</span>}
                    </span>
                  ))}
              </div>
            </div>
          )}
        </div>
      )}

      <button className="leave-link" onClick={onLeave}>Leave game</button>
      <VerdictModal />
      <Finale />
    </div>
  );
}
