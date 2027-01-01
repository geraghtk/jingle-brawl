// The TV's own screen for the main game (tv.html): one 16:9 picture that never scrolls, set to be read
// from across the room. A thin frame (the name, what is happening, the room code, everyone at the table
// along the bottom) around one scene per moment of the turn (host/TvScenes.tsx). The mini-games, the
// duel, the verdict and the finale lie over it full screen as before (ui/tvstage.css sizes the duel and
// the verdict for the room). No controls: the host runs the night from their own device.
import { BonusSplash } from '../ui/BonusBanner';
import { useEffect } from 'react';
import type { ReactNode } from 'react';
import { arenaBadge, arenaInfo, partyBadge, partyInfo, tiebreakLabel } from '../core/labels';
import { reprisalTargets, stealTargets, wrappedGifts } from '../core/rules';
import { giftOnTable } from '../core/turn';
import { stealable, styleOf, swappable } from '../core/classic';
import type { Game, PlayerId, Gift } from '../core/types';
import { Glyphs } from '../ui/icons';
import { fitText } from '../ui/tvLayout';
import '../ui/motion.css';
import '../ui/tvstage.css';
import { useHost } from './HostContext';
import { SoundToggle } from '../ui/SoundToggle';
import { chipWord, GiftTiles, nameOf, Rail } from './TvParts';
import { BetweenScene, BiddingScene, DrawOffScene, EndedScene, EndgameIdleScene, LobbyScene, Paths, RevealScene, SpotScene, TiebreakDuelScene, UnwrapScene, VersusScene } from './TvScenes';
import { fill, screenLine } from '../ui/quips/pick';
import { reprisalWhy } from '../core/labels';

interface Scene { key: string; badge: string; body: ReactNode; focus?: (PlayerId | undefined)[] }

function sceneOf(game: Game, tiebreakLabel: string): Scene {
  const t = game.currentTurn;
  const nm = (id?: PlayerId | null) => nameOf(game, id);
  if (!t) {
    if (game.phase === 'lobby') return { key: 'lobby', badge: 'LOBBY', body: <LobbyScene /> };
    if (game.phase === 'main') return { key: `between|${wrappedGifts(game)}`, badge: 'BETWEEN TURNS', body: <BetweenScene /> };
    if (game.phase === 'endgame') return { key: 'endgame', badge: '🎰 MISFIT LOTTERY', body: <EndgameIdleScene /> };
    return { key: 'ended', badge: 'GAME OVER', body: <EndedScene /> };
  }
  const onTable = giftOnTable(game, t);
  const gift = onTable.misfit ? undefined : onTable.named;   // (a duel over the Misfit says so on its own card)
  const fightingFor = gift ? <>Fighting for <strong>{gift}</strong></> : undefined;
  switch (t.phase) {
    case 'unwrapping':
      return { key: `unwrap|${t.giftId}`, badge: '🎁 UNWRAPPING', focus: [t.openerId], body: <UnwrapScene t={t} /> };
    case 'naming':
      return {
        key: `naming|${t.openerId}`, badge: '🎁 UNWRAPPING', focus: [t.openerId],
        body: <SpotScene who={t.openerId} kicker={screenLine('drawnKicker', game).toUpperCase()} title={`${nm(t.openerId)} is unwrapping a gift`}
          sub={`${nm(t.openerId)}, type what it is on your device. The sooner it has a name, the sooner someone tries to take it.`} wait={<>{nm(t.openerId)} is naming it on their device</>} />,
      };
    case 'bidding':
      return { key: `bidding|${t.giftId}`, badge: '🎯 SEALED BIDS', body: <BiddingScene t={t} />, focus: [t.openerId] };
    case 'endgame_bidding':
      return { key: `auction|${t.misfitId}`, badge: '🎰 AUCTION', body: <BiddingScene t={t} />, focus: [t.activePlayerId] };
    case 'reveal':
      return { key: `reveal|${t.giftId}`, badge: '✉ REVEAL', body: <RevealScene t={t} />, focus: [t.openerId] };
    case 'endgame_reveal':
      return { key: `auction-reveal|${t.misfitId}`, badge: '🎰 AUCTION REVEAL', body: <RevealScene t={t} />, focus: [t.activePlayerId] };
    case 'yield_choice':
      return {
        key: 'yield_choice', badge: '🎲 TOP BIDDERS', focus: [t.selectedC1, t.selectedC2, t.openerId],
        body: <VersusScene a={t.selectedC1} b={t.selectedC2} mid="&" kicker="TOP BIDDERS" title={`Both bid ${chipWord(t.bids?.[t.selectedC1!]?.amount || 0)}`}
          foot={<>Waiting for <strong>{nm(t.openerId)}</strong>: fight or yield</>} />,
      };
    case 'duel_pending':
      return {
        key: 'duel_pending', badge: '⚔️ DUEL', focus: [t.challengerId, t.openerId],
        body: <VersusScene a={t.challengerId} b={t.openerId} kicker="THE OPENER FIGHTS" roles={['Challenger', 'Opener']} foot={fightingFor ?? 'The duel is about to start'} />,
      };
    case 'yield_pending':
      return {
        key: 'yield_pending', badge: '🏃 YIELD', focus: [t.yieldC1, t.yieldC2],
        body: <VersusScene a={t.yieldC1} b={t.yieldC2} kicker="THE OPENER YIELDS" title={fill(screenLine('yieldTitle', game), { name: nm(t.openerId) })}
          foot={<>{fightingFor ?? 'They fight for the gift'}. Each pays half their bid.</>} />,
      };
    case 'tiebreaker_pending':
      return {
        key: 'tiebreaker', badge: '⚖️ TIEBREAKER',
        body: <SpotScene kicker="A TIE" title={`Starting ${tiebreakLabel}…`} sub="Everyone plays. The tied bidder who finishes higher wins the tie." />,
      };
    case 'duel':
      return t.isTiebreak
        ? { key: 'tiebreak-duel', badge: '⚖️ TIEBREAK', body: <TiebreakDuelScene t={t} />, focus: [t.challengerId, t.defenderId] }
        : { key: 'duel', badge: '⚔️ DUEL', focus: [t.challengerId, t.defenderId],     // the duel itself lies over this (DuelModal)
          body: <VersusScene a={t.challengerId} b={t.defenderId} kicker="DUEL" foot={fightingFor} /> };
    case 'classic_choice': {
      const duels = styleOf(game) === 'classic_duels', robbed = (t.classic?.steals || 0) > 0;
      const targets = stealable(game, t.activePlayerId!, t);
      return {
        key: `classic|${t.activePlayerId}|${t.classic?.steals || 0}`, badge: '🎁 OPEN OR STEAL', focus: [t.activePlayerId],
        body: <SpotScene who={t.activePlayerId} kicker={robbed ? 'ROBBED' : 'UP NEXT'} title={`${nm(t.activePlayerId)}: open or steal?`}
          sub={!targets.length ? 'A new gift from the pile.' : duels ? 'A new gift from the pile, or a duel for one of these.' : 'A new gift from the pile, or one of these.'}
          wait={<>{nm(t.activePlayerId)} is choosing on their device</>}>
          <GiftTiles gifts={targets} />
        </SpotScene>,
      };
    }
    case 'classic_final':
      return {
        key: 'classic_final', badge: '🔄 THE LAST SWAP', focus: [t.activePlayerId],
        body: <SpotScene who={t.activePlayerId} kicker="THE LAST SWAP" title={`${nm(t.activePlayerId)}: keep or swap?`}
          sub={styleOf(game) === 'classic_duels' ? 'They went first, so they may duel for any one of these.' : 'They went first, so they may swap with anyone.'}
          wait={<>{nm(t.activePlayerId)} is choosing on their device</>}>
          <GiftTiles gifts={swappable(game, t.activePlayerId!)} />
        </SpotScene>,
      };
    case 'reprisal':
      return {
        key: 'reprisal', badge: '🦌 REPRISAL', focus: [t.reprisalPlayerId],
        body: <SpotScene who={t.reprisalPlayerId} kicker="REINDEER REPRISAL" title={fill(screenLine('reprisalTitle', game), { name: nm(t.reprisalPlayerId) })}
          sub={reprisalWhy(nm(t.reprisalPlayerId))} wait={<>{nm(t.reprisalPlayerId)} is choosing on their device</>}>
          <GiftTiles gifts={reprisalTargets(game, t.excludedGiftId, t.reprisalPlayerId!)} />
        </SpotScene>,
      };
    case 'keep_choice': {
      // the loser of a duel, holding a gift of their own, is owed the winner's old one: they keep one (core/duel.ts)
      const k = t.keep;
      const pair = (k ? [k.own, k.theirs] : []).map((id) => [id, game.gifts?.[id]] as [string, Gift | undefined]).filter((x): x is [string, Gift] => !!x[1]);
      return {
        key: 'keep_choice', badge: '🎁 WHICH GIFT?', focus: [k?.pid],
        body: <SpotScene who={k?.pid} kicker="ONE TO KEEP" title={`${nm(k?.pid)} keeps one`}
          sub={`Their own, or ${nm(k?.from)}'s old gift. The other goes to the Misfit pile.`} wait={<>{nm(k?.pid)} is choosing on their device</>}>
          <GiftTiles gifts={pair} />
        </SpotScene>,
      };
    }
    case 'endgame_choice':
      return {
        key: `endgame_choice|${t.activePlayerId}`, badge: '🎰 MISFIT LOTTERY', focus: [t.activePlayerId],
        body: <SpotScene who={t.activePlayerId} kicker="MISFIT LOTTERY" title={`${nm(t.activePlayerId)}'s turn`}
          sub={<>The Misfit: <strong>{t.misfitName || 'a mystery gift'}</strong></>} wait={<>{nm(t.activePlayerId)} is choosing on their device</>}>
          <Paths who={nm(t.activePlayerId)} />
        </SpotScene>,
      };
    case 'endgame_steal_select':
      return {
        key: 'steal', badge: '🎯 STEAL', focus: [t.activePlayerId],
        body: <SpotScene who={t.activePlayerId} kicker="STEAL" title={fill(screenLine('stealTitle', game), { name: nm(t.activePlayerId) })}
          sub="Whose gift? The loser of the duel takes the Misfit." wait={<>{nm(t.activePlayerId)} is picking a gift on their device</>}>
          <GiftTiles gifts={stealTargets(game, t.activePlayerId!)} />
        </SpotScene>,
      };
    case 'endgame_nobids':
      return {
        key: 'nobids', badge: '🎰 NO BIDS', focus: [t.activePlayerId],
        body: <SpotScene who={t.activePlayerId} kicker="NO BIDS" title="Nobody bid for the Misfit"
          sub={<>The Misfit: <strong>{t.misfitName || 'a mystery gift'}</strong></>} wait={<>{nm(t.activePlayerId)} picks someone to duel</>} />,
      };
    case 'minigame_draw_off':
      return { key: 'draw_off', badge: t.lab ? '🧪 GAME LAB: AI ART CRITIC' : '🎨 AI DRAW OFF', body: <DrawOffScene />, focus: t.lab ? t.lab.duelists : [t.challengerId, t.defenderId] };
    case 'minigame_party': {
      // the party game itself fills the screen (host/WhackStage.tsx PartyFull); this is what is behind it
      const g = partyInfo(game);
      return {
        key: 'party', badge: partyBadge(game),
        body: <SpotScene kicker={t.lab ? 'GAME LAB' : 'PARTY GAME'} title={g.label} sub={t.lab ? 'Practice: nothing is won or lost.' : 'Everyone plays!'} />,
      };
    }
    case 'minigame_arena': {
      const { label } = arenaInfo(game);
      return {
        key: 'arena', badge: arenaBadge(game), focus: [t.challengerId, t.defenderId],
        body: <SpotScene kicker={t.lab ? 'GAME LAB' : 'MINI-GAME'} title={label} sub={t.lab ? 'Practice: nothing is won or lost.' : `${nm(t.challengerId)} vs ${nm(t.defenderId)}`} />,
      };
    }
    default:
      return { key: String(t.phase), badge: String(t.phase).replace(/_/g, ' ').toUpperCase(), body: <SpotScene kicker="ONE MOMENT" title="Waiting…" /> };
  }
}

/** The duel and its verdict lie over the stage as siblings (DuelModal, DuelVerdict): the names in them are set
 *  to fit from here, as sizes on the page (ui/tvstage.css reads them). */
function useOverlayNames(game: Game) {
  const t = game.currentTurn;
  const red = nameOf(game, t?.challengerId), green = nameOf(game, t?.defenderId);
  const winner = nameOf(game, game.lastDuel?.winnerId);
  useEffect(() => {
    const root = document.documentElement;
    const corner = (name: string) => String(fitText(name.toUpperCase(), { width: 62, max: 9, min: 3.2, maxLines: 2, upper: true }).size);
    root.style.setProperty('--tvs-red', corner(red));
    root.style.setProperty('--tvs-green', corner(green));
    root.style.setProperty('--tvs-verdict', String(fitText(winner.toUpperCase(), { width: 150, max: 19, min: 6, maxLines: 2, upper: true }).size));
  }, [red, green, winner]);
}

export function TvStage() {
  const { game, room } = useHost();
  const scene = sceneOf(game, tiebreakLabel(game));
  useOverlayNames(game);
  const lobby = game.phase === 'lobby';
  const focus = new Set((scene.focus || []).filter((id): id is PlayerId => !!id));
  const players = Object.keys(game.players || {}).length;
  return (
    <div id="tv-stage" className="tvs" data-testid="tv-stage" data-scene={scene.key.split('|')[0]}>
      <div className={`tvs-pic${lobby ? ' lobby' : ''}`}>
        <header className="tvs-top">
          <div className="tvs-brand"><img src="ydmark.png" alt="" /><span className="f6-disp">YuleDuel</span></div>
          <span key={scene.badge} className="tvs-badge mo-down" id="phase-badge"><Glyphs>{scene.badge}</Glyphs></span>
          <div className="tvs-top-cells">
            {!lobby && <div className="tvs-cell"><span className="k">Gifts to open</span><span className="v f6-num" id="strip-gifts">{wrappedGifts(game)}</span></div>}
            <div className="tvs-cell"><span className="k">Players</span><span className="v f6-num" id="connected-count">{players}</span></div>
            {!lobby && <div className="tvs-cell room"><span className="k">Room code</span><span className="v f6-num" id="strip-room">{room}</span></div>}
            <SoundToggle asks />
          </div>
        </header>
        <main className="tvs-hero" id="turn-panel" key={scene.key}>{scene.body}</main>
        {/* where a mascot speaks: a strip of its own, always there, so a bubble never lies on the badge, the brand or a
            headline (in a wide, short browser window it used to cover all three: Kevin, 2026-11-24) */}
        <div className="tvs-says"><div data-mascot-slot /></div>
        {!lobby && <Rail focus={focus} />}
      </div>
      <BonusSplash game={game} where="tv" />
    </div>
  );
}
