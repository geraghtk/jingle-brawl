// How every mini-game ends, on every screen: the winners come in, paper falls, the Party points they
// earned count up. It comes up a moment after the game's own ending (which stays behind it) and stays
// until the room moves on. What it says is core/minigames/ceremony.ts; this only draws it.
import { useEffect, useRef } from 'react';
import { CEREMONY_DELAY_MS, ceremonyFor, cheers, pointsLand, myEnding, myPartyEnding, partyCeremony, withSeries, withTie } from '../core/minigames/ceremony';
import type { ArenaView } from '../core/minigames/runtime';
import type { PartyGame } from '../core/party';
import { nameOf } from '../core/names';
import { theGift } from '../core/stakes';
import { giftOnTable } from '../core/turn';
import type { Game } from '../core/types';
import { CeremonyCard } from './CeremonyCard';
import type { Where } from './CeremonyCard';
import { buzz } from './sound';
import { hear } from './sfx';
import './arena.css';

/** What a finished mini-game's ending says (null: nothing to announce): the result, as a tie's or a series' when it is one. */
export function arenaCeremony(game: Game, av: ArenaView) {
  const name = (id: string) => nameOf(game, id, 'Someone');
  const said = av.practice ? null : ceremonyFor(av.result, name, !!game.currentTurn?.lab);   // a practice round decided nothing: no announcement
  const onTable = giftOnTable(game, game.currentTurn);
  return !said ? said
    : av.tie ? withTie(said, av.tie, name, { opener: av.tie.openerId ? name(av.tie.openerId) : undefined, gift: !onTable.misfit && onTable.named ? theGift(onTable.named) : undefined })
    : av.series && av.duelists ? withSeries(said, av.series, av.duelists, name) : said;
}

export function Ceremony({ game, av, now, where, me }: { game: Game; av: ArenaView; now: number; where: 'tv' | 'phone'; me?: string }) {
  const practice = !!game.currentTurn?.lab;
  const c = arenaCeremony(game, av);
  const up = !!c && av.endedAt != null && now >= av.endedAt + CEREMONY_DELAY_MS;
  // (a tie's game: it went well for whoever goes on, badly for the other tied bidders; the rest played for points)
  const mine = !me ? 'watched' : av.tie ? (av.tie.winners.includes(me) ? 'won' : av.tie.tied.includes(me) && av.tie.winners.length ? 'lost' : 'watched')
    : myEnding(av.result, me, av.participants);

  // once, as it comes up: the points land with a chime on the TV, a phone that won buzzes
  const rung = useRef(false);
  useEffect(() => {
    if (!up || rung.current) return;
    rung.current = true;
    if (where === 'tv' && pointsLand(c)) hear('party.pointsLand');
    if (where === 'phone' && cheers(c, mine, me)) buzz([40, 60, 120]);
  }, [up, where, c, mine, me]);

  if (!c || !up) return null;
  // (the stakes only when the room sent them: a practice round or the Game Lab promises nothing)
  return <CeremonyCard c={c} game={game} where={where} mine={mine} me={me} practice={practice} seed={av.stateVersion || 1} stakes={practice ? null : av.stakes} />;
}

/** A party game's results (Sketch-Off, Whack-an-Elf): the same ending. With `inline` the card sits in the
 *  stage (the TV's and the console's party stage has nothing else to show); a phone gets its whole screen. */
export function PartyCeremony({ mg, game, where, me, inline, picture = true }: { mg: PartyGame; game: Game; where: Where; me?: string; inline?: boolean; picture?: boolean }) {
  const name = (id: string) => nameOf(game, id, 'Someone');
  const t = game.currentTurn;
  const lab = mg.minigameGoal === 'lab';
  const onTable = giftOnTable(game, t);
  const gift = onTable.misfit ? undefined : onTable.named;
  const c = partyCeremony(mg, name, { opener: t?.openerId ? name(t.openerId) : undefined, gift: gift ? theGift(gift) : undefined });
  const mine = me ? myPartyEnding(mg, me) : 'watched';
  const rung = useRef(false);
  useEffect(() => {
    if (!c || rung.current) return;
    rung.current = true;
    if (where === 'phone' && mine === 'won') buzz([40, 60, 120]);
  }, [c, where, mine]);
  if (!c) return null;
  // Sketch-Off: the drawing the table liked best, on the card
  const top = mg.type === 'sketch_off' ? (mg.results?.ranking || []).find((id) => (mg.submissions?.[id] || '').length > 6 && (mg.results?.scoreOf?.[id] ?? 0) > 0) : undefined;
  const pic = picture && top ? { img: mg.submissions![top], caption: `The table's favourite: ${name(top)}` } : null;
  return <CeremonyCard c={c} game={game} where={where} mine={mine} me={me} practice={lab} seed={mg.seed || 1} stakes={lab ? null : mg.stakes} picture={pic} inline={inline} testid="party-ceremony" />;
}
