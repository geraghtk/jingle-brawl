// Before a mini-game starts: how to play it, who is ready, and (once everyone is) the 3, 2, 1. The same
// panel on the TV and every phone; a phone in the game also has the Ready button.
// The room decides when the game starts (core/minigames/runtime.ts: briefing); this only shows it.
import { useEffect, useRef, useState } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import type { ArenaView } from '../core/minigames/runtime';
import type { Game } from '../core/types';
import { Avatar } from './avatar';
import { secsLeft } from './clock';
import { Glyphs } from './icons';
import { hear } from './sfx';
import { BonusBand } from './BonusBanner';
import { startsNow } from './startSound';
import { screenLine } from './quips/pick';
import { knockoutHowTo } from './snowcross/phonewords';
import { SNOWCROSS_ID, snowcrossView } from '../core/minigames/snowcross/view';
import { lastStake } from '../core/minigames/gremlin/view';
import './motion.css';
import './arena.css';
import { placeOf, teamsIn } from '../core/minigames/places';
import { teamColor } from './teamColors';
import { JOB_COLORS } from './mecha/look';

/** How to play each game, in a few short lines (a game not listed here shows its one-paragraph rules). */
export const HOW_TO: Record<string, string[]> = {
  pass_the_gremlin: [
    'The Gremlin is passed round the table, phone to phone.',
    'Holding it? Do the task on your phone, then pass it on.',
    'It goes berserk at a secret moment: do not be the one holding it!',
  ],
  reindeer_ring_toss: [
    'Flick up on your phone to throw a ring at the reindeer on the shared screen.',
    'Each antler tip and the hat tip scores 1. Ring all five for a full set: 5 more.',
    'A few practice throws first, then throw as many as you can before time runs out.',
  ],
  gift_conveyor: [
    'Two teams, two belts on the shared screen. Toys come in kinds: bear, robot, train and car.',
    'Toys roll past your station: fit the piece each toy asks for before it has gone by. The faster your belt, the stranger the orders.',
    'Finished toys land on the sleigh. A boss order counts double. The first team to fill it wins.',
    'A wrong piece makes a creature, and every creature gets its moment in the parade at the end.',
    'Shoo off the raccoon before it takes a toy!',
  ],
  nutcracker_knockout: [
    'Two wind-up robots, one phone each: Jab, Haymaker, Block, Dodge.',
    'A block stops a jab. A haymaker smashes through a block. A dodge makes anything miss.',
    'Knock the parts off one by one. Best of three rounds.',
  ],
  mecha_santa: [
    'Each team drives a giant workshop loader with Santa in the cab along the rooftops.',
    'Your phone is only your buttons: a leg, the balance or the arms. Every job has its own colour.',
    'When your colour lights up on the robot, it is your move: press. Watch the shared screen, not your phone, and call it out!',
    'Legs: step in turn, left, right, left, right. The same leg twice, or a step before the last foot is down, and it trips.',
    'A gap: both legs JUMP together. A wall: the arms SMASH it. A rocket candle: the arms GRAB it. Balance: push it back before it tips over.',
    'A chimney stack: the arms GRAB, then the legs climb. A rope: the arms GRAB, then both legs JUMP to let go. The course is new every race.',
    'The first robot over the line wins.',
  ],
  elf_tower_wars: [
    'Toys are marching on your tree to steal its ten presents. A soldier or a mouse takes one. A bear takes two! The first bare tree loses.',
    'Push the pad to run and meet them. You throw by yourself.',
    'Snowball hits one toy hard. Cannon hits a whole group, but softer. Frost does no damage: it slows toys, so everyone gets more throws in.',
    'Stopping toys charges you up. Spend a full charge on a Big One, which hits and stuns every toy near you, or on a bear sent at the other tree.',
    'Two Big Ones on the same toys: the second hits three times as hard.',
  ],
  // the race of two; the team knockout's lines come from its plan (ui/snowcross/phonewords.ts `knockoutHowTo`)
  north_pole_snowboard_cross: [
    'Race down the hill on the shared screen: slide your thumb to steer, or tilt your phone.',
    'Lean into the turns. Lean too far and the board skids and slows.',
    'Press Jump right at the lip of a jump to fly higher and further.',
  ],
};

/** Pass the Gremlin as a bonus round, played to the last one standing. */
export const GREMLIN_LAST = [
  'The Gremlin is passed round the table, phone to phone.',
  'Holding it? Do the task on your phone, then pass it on.',
  'It goes berserk at a secret moment. Whoever is holding it is out, and the rest play on with a shorter fuse.',
];

/** The same for the prototype games (the Game Lab only: core/minigames/registry.ts `previewGames`). Kept apart from
 *  `HOW_TO`, whose every line is on the rules page (rulesPages.test.ts); a prototype is not in the rules. */
export const PREVIEW_HOW_TO: Record<string, string[]> = {
  toy_workshop: [
    'Fetch three parts for each toy on the wall. Throw them over the river, or take the bridge.',
    'Build it on its bench: fit the parts, then tap to hammer. Two elves are three times as fast.',
    'Wrap it at the pink table.',
    'Load it on your sleigh. First full sleigh wins!',
    'Carry BIG PARTS in twos.',
    'Push the pad to walk. The button says what it does. Eyes on the shared screen!',
  ],
};

/** True for a moment after the instructions give way to the game: "GO!". */
export function useGo(lifecycle: string | undefined, instanceId: string | undefined): boolean {
  const was = useRef<string | undefined>(undefined);
  const [go, setGo] = useState('');
  useEffect(() => {
    const before = was.current;
    was.current = lifecycle;
    if (!startsNow(before, lifecycle) || !instanceId) return;
    setGo(instanceId);
    const t = setTimeout(() => setGo(''), 900);
    return () => clearTimeout(t);
  }, [lifecycle, instanceId]);
  return !!go && go === instanceId;
}

/** Games that open with a word of their own ("Round 1", practice throws): no "GO!" laid over it. */
export const OWN_OPENING = new Set(['nutcracker_knockout', 'reindeer_ring_toss', 'north_pole_snowboard_cross']);

/** "GO!" across the screen for a moment (it takes no taps: the game under it is already on). */
export function GoFlash() {
  return <div className="arena-go" aria-hidden data-testid="arena-go"><b>GO!</b></div>;
}

/** A practice round is on: a ribbon across the top of the game saying so, and how long is left. */
export function PracticeRibbon({ endsAt, now }: { endsAt?: number; now: number }) {
  const left = endsAt != null ? secsLeft(endsAt, now) : null;
  return (
    <div className="practice-ribbon mo-down" role="status" data-testid="practice-ribbon">
      <b>Practice round</b><span>This one does not count{left != null ? `: ${left}` : ''}</span>
    </div>
  );
}

/** The waiting line names this many people, then counts the rest (a big table is a long list). */
export const MAX_NAMED = 8;

export interface BriefingProps {
  game: Game;
  av: ArenaView;
  /** What the game is called and its picture (an emoji, drawn as an icon). */
  label: string; emoji: string; rules: string;
  now: number;
  /** A phone: who is holding it, and its Ready button. */
  me?: string; onReady?: () => void;
  /** The short team's captain chooses: a bot to make up the numbers (true), or play one short. */
  onFill?: (bot: boolean) => void;
  /** `tv`: over the whole screen; `phone`: the phone's whole screen. */
  where: 'tv' | 'phone';
  /** Something of the game's own before the start: on a phone that is playing, a choice to make (a rider's look), above
   *  Ready; on the shared screen, what is being chosen, for the room to watch. */
  extra?: ReactNode;
}

export function Briefing({ game, av, label, emoji, rules, now, me, onReady, onFill, where, extra }: BriefingProps) {
  const b = av.briefing || { ready: [] };
  // (North Pole Snowboard Cross's team knockout: how the event works for this field, then how to ride)
  const knockout = av.gameId === SNOWCROSS_ID && av.mode === 'captain_teams' ? snowcrossView(av.view).event?.plan : undefined;
  const last = av.gameId === 'pass_the_gremlin' && !!(av.view as { last?: boolean } | undefined)?.last;
  const lines = (last && [...GREMLIN_LAST, lastStake(av.participants.length)]) || (knockout && knockoutHowTo(knockout)) || HOW_TO[av.gameId] || PREVIEW_HOW_TO[av.gameId] || rules.split(/(?<=[.!?])\s+/).filter(Boolean);
  const people = av.participants.map((id) => ({ id, p: game.players?.[id] })).filter((x) => !!x.p);
  const isReady = (id: string) => b.ready.includes(id) || !!game.players?.[id]?.isBot;
  const waiting = people.filter((x) => !isReady(x.id) && x.p!.connected !== false);
  const count = b.goAt ? Math.max(1, secsLeft(b.goAt, now)) : 0;
  const mine = !!me && av.participants.includes(me);
  // a team game: which team this phone is on and what its job is, said before Ready; and the room's teams, for the roster
  const teams = teamsIn(av);
  const place = where === 'phone' ? placeOf(av, me) : null;
  const iAmReady = !!me && isReady(me);
  // uneven teams: a bot helps the short team unless its captain says otherwise (runtime.ts: arenaFill)
  const fill = av.fill;
  const helper = fill?.choice === 'bot' ? fill.bot?.name || 'A bot' : null;
  const iChoose = where === 'phone' && !!fill && !fill.fixed && fill.captainId === me && !b.goAt;
  // a series: which round this is and the score (core/series.ts)
  const sv = av.series, duo = av.duelists;
  const nm = (id: string) => game.players?.[id]?.name || 'Someone';
  const jobsOf = (id: string) => teams.flatMap((t) => t.members).find((m) => m.id === id)?.jobs.map((j) => j.name).join(' + ') || '';
  const series = !sv || !duo ? '' : sv.round === 1 ? `Best of ${sv.of}, with a new crew each round`
    : `Round ${sv.round} of ${sv.of}: ${nm(duo[0])} ${sv.wins[duo[0]] || 0}, ${nm(duo[1])} ${sv.wins[duo[1]] || 0}`;

  // the TV counts the last three seconds out loud
  const said = useRef(0);
  useEffect(() => {
    if (where !== 'tv' || !count || said.current === count) return;
    said.current = count;
    hear('party.countdown', count === 1 ? 1.5 : 1);
  }, [count, where]);

  // after a practice round: no instructions again, just "now for real" and the count
  if (b.real) {
    return (
      <div className={`brief brief-${where} brief-real`} role="dialog" aria-label={`${label}: now for real`} data-testid="arena-briefing">
        <div className="brief-card">
          <p className="brief-kicker mo-down">{screenLine('thatWasPractice', game)}</p>
          <h2 className="brief-title"><Glyphs>{emoji}</Glyphs> {screenLine('nowForReal', game)}</h2>
          {count > 0 && <div className="brief-count" key={count} role="status" data-testid="briefing-count">{count}</div>}
        </div>
      </div>
    );
  }

  // the count: everyone has read it and said so, so the instructions go and it is just the game's name and 3, 2, 1
  // (Kevin, 2026-11-24: the number laid over the instructions was odd)
  if (count > 0) {
    return (
      <div className={`brief brief-${where} brief-counting`} role="dialog" aria-label={`${label} is starting`} data-testid="arena-briefing">
        <div className="brief-card">
          <p className="brief-kicker mo-down">{av.practice ? 'A practice round first' : series || 'Everyone is ready'}</p>
          <h2 className="brief-title"><Glyphs>{emoji}</Glyphs> {label}</h2>
          <div className="brief-count" key={count} role="status" data-testid="briefing-count">{count}</div>
        </div>
      </div>
    );
  }

  return (
    <div className={`brief brief-${where}${extra && (where === 'tv' || mine) ? ' brief-with-extra' : ''}${lines.length >= 5 ? " brief-long" : ""}${people.length > 24 ? " brief-crowd brief-mob" : people.length > 12 ? " brief-crowd" : ""}`} role="dialog" aria-label={`How to play ${label}`} data-testid="arena-briefing">
      <div className="brief-card">
        {series && <p className="brief-kicker mo-down" data-testid="briefing-series">{series}</p>}
        {game.currentTurn?.bonus && <BonusBand where={where} />}
        <h2 className="brief-title"><Glyphs>{emoji}</Glyphs> {label}</h2>
        {place && (
          <div className="brief-you" style={{ ['--team']: teamColor(place.team.teamId) } as CSSProperties} data-testid="briefing-you">
            <p className="brief-you-team">You are on <b>{place.team.name}</b>{place.mates.length > 0 && <> with {listNames(place.mates.map(nm))}</>}</p>
            {place.jobs.length > 0 && (
              <ul className="brief-you-jobs">
                {place.jobs.map((j) => <li key={j.key} data-job={j.key} style={jobColor(j.key) ? { ['--job']: jobColor(j.key) } as CSSProperties : undefined}><b>Your job: {j.name}</b><span>{j.does}</span></li>)}
              </ul>
            )}
          </div>
        )}
        {/* the rules: one raised panel with a tab on its top edge, a numbered sticker for each */}
        <div className="brief-rules">
          <span className="brief-rules-tag" aria-hidden>How to play</span>
          <ol className="brief-how" data-testid="briefing-how">
            {lines.map((line, i) => <li key={i} style={{ ['--i']: i } as CSSProperties}><span className="brief-n">{i + 1}</span><span>{line}</span></li>)}
          </ol>
        </div>
        {av.practice && <p className="brief-practice" data-testid="briefing-practice">First a short practice round: it does not count.</p>}
        {fill && !iChoose && <p className="brief-fill-note" data-testid="briefing-fill-note">{helper ? `${nm(fill.captainId)}'s team is one short, so ${helper} is helping.` : `${nm(fill.captainId)}'s team is playing one short.`}</p>}
        {fill && iChoose && (
          <div className="brief-fill" role="group" aria-label="Your team is one short" data-testid="briefing-fill">
            <p className="brief-fill-q"><b>Your team is one short.</b> {helper ? `${helper} is helping, and plays about as well as the rest of you.` : 'You are sharing the jobs between you.'}</p>
            {helper
              ? <button type="button" className="brief-fill-btn" data-testid="briefing-fill-short" onClick={() => onFill?.(false)}>Play one short instead</button>
              : <button type="button" className="brief-fill-btn brief-fill-bot" data-testid="briefing-fill-bot" onClick={() => onFill?.(true)}>Bring the bot helper back</button>}
          </div>
        )}
        {(where === 'tv' || mine) && extra && <div className="brief-extra">{extra}</div>}
        {teams.length === 2 && teams.every((t) => t.members.length > 0) ? (
          <div className="brief-teams" data-testid="briefing-teams">
            {teams.map((t) => (
              <section key={t.teamId} className="brief-team" style={{ ['--team']: teamColor(t.teamId) } as CSSProperties} aria-label={t.name}>
                <h3 className="brief-team-name">{t.name}</h3>
                <ul className="brief-roster">
                  {people.filter((x) => t.members.some((m) => m.id === x.id)).map(({ id, p }, i) => (
            <li key={id} style={{ ['--i']: i } as CSSProperties} className={`${isReady(id) ? 'ready' : p!.connected === false ? 'away' : ''}`} data-testid={`briefing-player-${id}`}>
              <Avatar name={p!.name || id} avatar={p!.avatar} size={44} />
              <span className="brief-name">{p!.name || 'Someone'}</span>
              {jobsOf(id) && <span className="brief-job" data-testid={`briefing-job-${id}`}>{jobsOf(id)}</span>}
              <span className="brief-mark" aria-label={isReady(id) ? 'ready' : 'not ready yet'}>{isReady(id) ? '✓' : '…'}</span>
            </li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        ) : (
        <ul className="brief-roster" aria-label="Who is ready">
          {people.map(({ id, p }, i) => (
            <li key={id} style={{ ['--i']: i } as CSSProperties} className={`${isReady(id) ? 'ready' : p!.connected === false ? 'away' : ''}`} data-testid={`briefing-player-${id}`}>
              <Avatar name={p!.name || id} avatar={p!.avatar} size={44} />
              <span className="brief-name">{p!.name || 'Someone'}</span>
              <span className="brief-mark" aria-label={isReady(id) ? 'ready' : 'not ready yet'}>{isReady(id) ? '✓' : '…'}</span>
            </li>
          ))}
        </ul>
        )}
        {where === 'phone' && mine && !iAmReady ? (
          <button type="button" className="brief-ready" data-testid="briefing-ready" onPointerDown={(e) => { e.preventDefault(); onReady?.(); }} onClick={() => onReady?.()}>I am ready!</button>
        ) : (
          <p className="brief-wait" role="status" data-testid="briefing-wait">
            {where === 'phone' && !mine ? 'You are watching this one: eyes on the shared screen.'
              : waiting.length ? `${where === 'phone' ? 'Ready! ' : ''}Waiting for ${waiting.slice(0, MAX_NAMED).map((x) => x.p!.name || 'someone').join(', ')}${waiting.length > MAX_NAMED ? ` and ${waiting.length - MAX_NAMED} more` : ''}${where === 'phone' ? '' : ': press Ready on your device'}`
              : 'Everyone is ready…'}
          </p>
        )}
      </div>
    </div>
  );
}

/** "Sam", "Sam and Nico", "Sam, Nico and Priya". */
export const listNames = (names: string[]): string => (names.length <= 1 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`);

/** A job's own colour where a game gives its jobs one (Mecha Santa: the colour its part of the robot glows). */
const jobColor = (key: string): string | undefined => (JOB_COLORS as Record<string, string>)[key];
