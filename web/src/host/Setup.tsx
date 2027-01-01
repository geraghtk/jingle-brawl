// The setup screen: house settings, then "Create New Game".
import { CriticVoiceSetup, useVoiceChoice } from './CriticVoiceSetup';
import { GAME_LINE } from '../core/lengths';
import { AHEAD_MAX_MS } from '../core/ahead';
import { LENGTH_CHOICES } from '../core/bonus';
import type { Style } from '../core/classic';
import { useEffect, useRef, useState } from 'react';
import { CRITIC_IDS, criticInfo, criticWhere } from '../core/critics';
import type { CriticId, CustomCritic } from '../core/critics';
import { checkCriticKey, serverInfo } from '../net/api';
import type { ReactNode } from 'react';
import { remotePreset, ROOM_GAME_HOW, ROOM_GAME_NAME, MAX_ROOM_NOTES } from '../core/settings';
import { gamesWith, HANDY, MORE_ROOM_GAMES, REMOTE_GAMES, remoteFitness, ROOM_GAMES, ROOM_IDEAS, roomGameFitness } from '../core/minigames/remote';
import { GAMES } from '../core/party';
import type { PartyType } from '../core/party';
import type { RemoteFitness } from '../core/minigames/remote';
import { ROOM_HOW_TO } from '../core/minigames/roomHowTo';
import { tableGames, TEAM_TABLE } from '../core/duelgame';
import type { DuelApp } from '../core/duelgame';
import { registered } from '../core/minigames/registry';
import { aboutLength } from '../core/lengths';
import { HOW_TO } from '../ui/Briefing';
import { wheelIcon } from '../ui/wheelLayout';
import type { RoomGameNote, Settings } from '../core/types';

/** At setup nobody has joined yet: tick the games for a table of any size (a team game still waits for four). */
const ANY_TABLE = 99;
import { Glyphs, Icon } from '../ui/icons';
import { Notice } from '../ui/Notice';
import { Modal } from './Modal';
import './dialogs.css';
import './setup.css';

/** The games on phones, in the three ways they are played (a team game waits for a table of four). */
const PHONE_GROUPS: { id: string; title: string; games: () => DuelApp[] }[] = [
  { id: 'everyone', title: 'The whole table plays', games: () => ['whack_elf', 'sketch_off', ...registered().filter((d) => !d.supportedModes.includes('captain_teams') && d.supportedModes.includes('party_with_duelists')).map((d) => d.id)] },
  { id: 'teams', title: `Two teams, the duellists captain (${TEAM_TABLE}+ players)`, games: () => registered().filter((d) => d.supportedModes.includes('captain_teams')).map((d) => d.id) },
  { id: 'two', title: 'Just the two duellists', games: () => [...registered().filter((d) => !d.supportedModes.includes('captain_teams') && !d.supportedModes.includes('party_with_duelists')).map((d) => d.id), 'draw_off'] },
];
const PHONE_NAME: Record<string, string> = { whack_elf: '🔨 Whack-an-Elf', sketch_off: '✏️ Sketch-Off', draw_off: '🎨 AI Art Critic' };
/** Every game on phones but AI Art Critic (it needs a judge set up): what Setup ticks to begin with. */
const ALL_PHONE_GAMES = (): DuelApp[] => tableGames('all', ANY_TABLE);
const slug = (name: string) => name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();
/** The room duels Setup offers by name (the host adds their own beside them). */
const SAMPLES = [...ROOM_GAMES, ...MORE_ROOM_GAMES];
/** The room games that need a thing from around the house (they sit with the ideas that do, not under "No props needed"). */
const NEEDS_A_THING = ['Paper Plane Throw'];
/** How many of a lot of room games show before "More" (a ticked one always shows). */
const SHOWN = 5;
const noProps = SAMPLES.filter((g) => !NEEDS_A_THING.includes(g.name));
/** The ideas played with what a house has, and the ones the owner has played with a thing that is bought for it. */
const HOUSE_IDEAS = ROOM_IDEAS.filter((g) => !g.tested), TESTED_IDEAS = ROOM_IDEAS.filter((g) => g.tested);
const NL = '\n'; // the duel list is one per line

function Select({ id, label, hint, value, onChange, options }: {
  id: string; label: string; hint?: ReactNode; value: string; onChange: (v: string) => void; options: [string, string][];
}) {
  return (
    <div className="form-group">
      <label className="label" htmlFor={`setting-${id}`}><Glyphs>{label}</Glyphs></label>
      <select id={`setting-${id}`} className="select" value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
      </select>
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

/** What a game needs from the room, said before it is picked (not found out mid-duel). */
function needs(d: { supportedModes: string[]; compatibility: { displayRole: string } }): string[] {
  const out: string[] = [];
  if (d.compatibility.displayRole === 'required_shared_world') out.push('Shared screen');
  if (d.supportedModes.length === 1 && d.supportedModes[0] === 'captain_teams') out.push(`${TEAM_TABLE}+ players`);
  return out;
}

/** One line per game on the setup screen (the whole of its rules is the row's tooltip, and the briefing before it starts). */
const firstSentence = (text: string) => (text.match(/^[^.!?:]+/)?.[0] || text).trim();

type GroupId = 'games' | 'duels' | 'chips' | 'winnings' | 'classic';
/** The groups of the House rules step in the full game (Show all opens these). */
const RULE_GROUPS: GroupId[] = ['duels', 'chips', 'winnings'];

/** A group of settings: closed, it is one row that says what is chosen. */
function Group({ id, title, summary, open, onToggle, children }: {
  id: GroupId; title: string; summary: string; open: boolean; onToggle: () => void; children: ReactNode;
}) {
  return (
    <section className={`sg${open ? ' open' : ''}`} data-group={id}>
      <button type="button" className="sg-head" aria-expanded={open} aria-controls={`setup-group-${id}`} data-testid={`setup-group-${id}`} onClick={onToggle}>
        <span className="sg-title"><Glyphs>{title}</Glyphs></span>
        <span className="sg-sum" data-testid={`setup-summary-${id}`}>{summary}</span>
        <span className="sg-chev" aria-hidden="true" />
      </button>
      {open && <div className="sg-body" id={`setup-group-${id}`}>{children}</div>}
    </section>
  );
}

/** A game played on the phones: a tick, its name, one line, what it needs. */
/** While the host says they are on a call: how each game plays apart (core/minigames/remote.ts). */
const REMOTE_TAG: Record<RemoteFitness, string> = { fine: 'Fine on a call', 'own-screen': 'Needs a shared screen in each home', room: 'Same room only' };

function GameCard({ id, name, line, tags, remote, checked, onChange, onRules }: {
  id: string; name: string; line: string; tags: { text: string; need?: boolean }[]; remote?: RemoteFitness; checked: boolean; onChange: () => void; onRules: () => void;
}) {
  const needs = tags.filter((t) => t.need).map((t) => t.text);
  return (
    <div className={`gc${checked ? ' on' : ''}`} data-game-card={id}>
      <label className="gc-main">
        <img className="gc-pic" src={wheelIcon({ kind: 'app', app: id, name })} alt="" width="160" height="160" />
        <span className="gc-text">
          <span className="gc-name">{name}</span>
          <span className="gc-line">{line}</span>
        </span>
        <input type="checkbox" role="switch" className="setup-switch gc-switch" id={`setting-duel-app-${id}`} aria-label={name} checked={checked} onChange={onChange} />
      </label>
      <div className="gc-foot">
        <span className="gc-tags">
          {tags.filter((t) => !t.need).map((t) => <span key={t.text} className="sg-tag">{t.text}</span>)}
          {!!needs.length && <span className="gc-needs" data-testid={`duel-app-needs-${id}`} aria-label={`Needs ${needs.join(' and ')}`}>{needs.map((t) => <span key={t} className="sg-tag">{t}</span>)}</span>}
          {remote && <span className={`sg-tag sg-remote ${remote}`} data-testid={`duel-app-remote-${id}`} data-remote={remote}>{REMOTE_TAG[remote]}</span>}
        </span>
        <button type="button" className="sg-link gc-rules" data-testid={`game-rules-${id}`} aria-label={`Rules of ${name}`} onClick={onRules}>Rules</button>
      </div>
    </div>
  );
}

/** A game's card, opened: how it is played, who plays, how long it takes and how it does on a video call. */
function GameSheet({ id, name, how, facts, onClose }: { id: string; name: string; how: string[]; facts: [string, string][]; onClose: () => void }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); onClose(); } };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [onClose]);
  return (
    <div className="dlg dlg-game" role="dialog" aria-modal="true" aria-label={name} data-testid="game-sheet">
      <img className="dlg-game-pic" src={wheelIcon({ kind: 'app', app: id, name })} alt="" width="160" height="160" />
      <h2 className="dlg-title">{name}</h2>
      <ul className="dlg-game-how">{how.map((h) => <li key={h}>{h}</li>)}</ul>
      <dl className="dlg-game-facts">{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <p className="dlg-hint">Want a go first? Once the room is open, the Game Lab (in the lobby, under Controls) starts any game against bots.</p>
      <div className="dlg-actions"><button type="button" className="btn btn-primary" data-testid="game-sheet-close" onClick={onClose}>Got it</button></div>
    </div>
  );
}

/** A room game's card: what you need, how to play it in a few steps, and how it is won. */
function RoomSheet({ name, need, onClose }: { name: string; need?: string; onClose: () => void }) {
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); onClose(); } };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [onClose]);
  const card = ROOM_HOW_TO[name];
  return (
    <div className="dlg dlg-game" role="dialog" aria-modal="true" aria-label={`How to play ${name}`} data-testid="room-sheet">
      <h2 className="dlg-title">{name}</h2>
      <ol className="dlg-game-how dlg-room-how">{card.steps.map((h) => <li key={h}>{h}</li>)}</ol>
      <dl className="dlg-game-facts">
        {need && <div><dt>You need</dt><dd>{need}</dd></div>}
        <div><dt>How it is won</dt><dd>{card.won}</dd></div>
      </dl>
      <div className="dlg-actions"><button type="button" className="btn btn-primary" data-testid="room-sheet-close" onClick={onClose}>Got it</button></div>
    </div>
  );
}

/** "Add your own game": its name, how it is won, and whether it works on a call. */
function RoomGameCard({ game, taken, onSave, onClose }: { game: RoomGameNote | null; taken: string[]; onSave: (g: RoomGameNote) => void; onClose: () => void }) {
  const [name, setName] = useState(game?.name ?? '');
  const [how, setHow] = useState(game?.how ?? '');
  const [call, setCall] = useState(game?.call ?? false);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => { const t = setTimeout(() => input.current?.focus(), 60); return () => clearTimeout(t); }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.preventDefault(); onClose(); } };
    document.addEventListener('keydown', key);
    return () => document.removeEventListener('keydown', key);
  }, [onClose]);
  const clean = name.trim().slice(0, ROOM_GAME_NAME);
  const clash = !!clean && taken.some((t) => same(t, clean));
  return (
    <form className="dlg dlg-roomgame" role="dialog" aria-modal="true" aria-label={game ? 'Change your game' : 'Add your own game'} data-testid="room-game-card"
      onSubmit={(e) => { e.preventDefault(); if (clean && !clash) onSave({ name: clean, ...(how.trim() ? { how: how.trim().slice(0, ROOM_GAME_HOW) } : {}), call }); }}>
      <h2 className="dlg-title">{game ? 'Change your game' : 'Add your own game'}</h2>
      <p className="dlg-body">Anything two people can settle in a minute, in the room.</p>
      <label className="dlg-label" htmlFor="room-game-name">Name</label>
      <input ref={input} id="room-game-name" data-testid="room-game-name" className="input" type="text" autoComplete="off" placeholder="Cracker Pull" maxLength={ROOM_GAME_NAME} value={name} onChange={(e) => setName(e.target.value)} />
      {clash && <p className="dlg-error" role="alert" data-testid="room-game-clash">That one is already on the list.</p>}
      <label className="dlg-label" htmlFor="room-game-how">How it is won</label>
      <input id="room-game-how" data-testid="room-game-how" className="input" type="text" autoComplete="off" placeholder="The bigger half of the cracker wins" maxLength={ROOM_GAME_HOW} value={how} onChange={(e) => setHow(e.target.value)} />
      <p className="dlg-hint">Shown under the game's name when it comes up.</p>
      <label className="dlg-check"><input type="checkbox" data-testid="room-game-call" checked={call} onChange={(e) => setCall(e.target.checked)} /><span>Works on a video call</span></label>
      <div className="dlg-actions">
        <button type="button" className="btn btn-secondary" data-testid="room-game-cancel" onClick={onClose}>Cancel</button>
        <button type="submit" className="btn btn-primary" data-testid="room-game-save" disabled={!clean || clash}>{game ? 'Save' : 'Add game'}</button>
      </div>
    </form>
  );
}

/** What the provider said about the key in the field. `unsure`: the check could not be made (the game can still be created; the room asks again). */
type KeyState = { s: 'idle' } | { s: 'checking' } | { s: 'ok'; of: string } | { s: 'bad'; of: string; error: string } | { s: 'unsure'; of: string; error: string };

type SetupTab = 'where' | 'games' | 'rules';
/** The three games Setup offers (core/classic.ts), with the line under each. */
const STYLE_CHOICES: [Style, string, string][] = [
  ['yuleduel', 'YuleDuel', 'Everyone bids in secret and the top bidder duels for the gift. The full game.'],
  ['classic_duels', 'Classic, with duels', 'Open a gift or steal one, as you know it. But a steal has to be won in a duel.'],
  ['classic', 'Classic', 'Open a gift or steal one, by the rules you know. No chips and no duels.'],
];
/** The main button before the game can be made: on to the step after the one showing. */
const NEXT_STEP: Record<SetupTab, { to: SetupTab; label: string }> = {
  where: { to: 'games', label: 'Next: pick your games' }, games: { to: 'rules', label: 'Next: the house rules' }, rules: { to: 'rules', label: 'Next: the house rules' },
};
const TABS: [SetupTab, string][] = [['where', 'Set the scene'], ['games', 'Pick your games'], ['rules', 'House rules']];
/** Ways to put up the shared screen in one room, each with why (the guide has the long version: play-anywhere.html). */
const ROOM_SCREENS: [string, string][] = [
  // (each says what to do, then who it is best for)
  ['A computer plugged into a TV', 'Run an HDMI cable from a laptop or a desktop to it. Best for a big room.'],
  ['A smart TV\'s own browser', 'Open the link in its browser, if it has one. Best when there is no cable to hand.'],
  ['A projector', 'Run an HDMI cable from a computer to the projector, and dim the lights a little. Best for a crowd.'],
  ['A computer and a monitor', 'Open the link on a monitor everyone can see. Best for a small room.'],
  ['A laptop', 'Turn the laptop to face the room. Best for a handful of players sitting close.'],
  ['A big tablet', 'Prop the tablet up on the table. Best for a small table.'],
  ['A tablet and an HDMI adapter', 'Plug the tablet into the big screen with a USB-C to HDMI adapter. Best for a big room with no computer.'],
];

export function Setup({ onCreate, error }: { onCreate: (settings: Settings, criticKey: string, voiceKey: string) => void; error?: string }) {
  const [s, setS] = useState({
    'reprisal-depth': '1', 'max-bid': '4', 'max-payout': '2', 'starting-chips': '', 'loser-dividend': 'defenders',
    'spectator-bets': '0', 'vote-window': '30', 'duel-pick': 'defender', 'fight-games': 'room', 'critic-draw': '', 'tax-threshold': '2', 'base-cost': '1', 'party-prize': 'points_chips',
    'game-length': 'auto', 'gremlin-challenges': 'mixed', 'ready-check': 'on', 'practice-round': 'on', 'auto-draw': 'on', 'pace': 'normal',
  });
  const [publicChips, setPublicChips] = useState(false);
  // which game: the full one, or a classic exchange, plain or with a duel for every steal (core/classic.ts)
  const [style, setStyle] = useState<Style>('yuleduel');
  const [classic, setClassic] = useState({ limit: '3', perTurn: '3', swap: true });
  const plain = style === 'classic', full = style === 'yuleduel';
  // made ahead of the party: the day it is on (the room keeps the game until then: core/ahead.ts)
  const [later, setLater] = useState(false);
  const [day, setDay] = useState('');
  const isoDay = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  const today = isoDay(new Date()), lastDay = isoDay(new Date(Date.now() + AHEAD_MAX_MS - 24 * 60 * 60 * 1000));
  const [joinApproval, setJoinApproval] = useState(false);
  const [film, setFilm] = useState(true);   // the how-to-play film after Start (core/film.ts): it tells the full game only
  // the duels played in the room: the ones ticked (Setup's own, and the host's), and what the host said of theirs
  // the ones that need no props start ticked, so a fight always has something to be
  const [roomOn, setRoomOn] = useState<string[]>(() => ROOM_GAMES.map((g) => g.name));
  // "What have you got handy?": the things ticked; a game goes on the list once everything it needs is
  const [handy, setHandy] = useState<string[]>([]);
  const [own, setOwn] = useState<RoomGameNote[]>([]);
  const [card, setCard] = useState<null | { index: number | null }>(null);
  const [sheet, setSheet] = useState<DuelApp | null>(null);
  // a room game's "How to play" card (its name and what it needs)
  const [roomSheet, setRoomSheet] = useState<{ name: string; need?: string } | null>(null);
  const isOn = (name: string) => roomOn.some((x) => same(x, name));
  const toggleRoom = (name: string) => setRoomOn((x) => (x.some((y) => same(y, name)) ? x.filter((y) => !same(y, name)) : [...x, name]));
  const toggleHandy = (id: string) => {
    const now = handy.includes(id) ? handy.filter((x) => x !== id) : [...handy, id];
    const was = gamesWith(handy), can = gamesWith(now).filter((g) => !remote || roomGameFitness(g) !== 'room');
    setHandy(now);
    setRoomOn((x) => [...x.filter((n) => !was.includes(n) || can.includes(n)), ...can.filter((n) => !was.includes(n) && !x.some((y) => same(y, n)))]);
  };
  /** Tonight's room duels, in the order the screen lists them. */
  const roomList = (on = roomOn) => [...SAMPLES.map((g) => g.name), ...ROOM_IDEAS.map((g) => g.name), ...own.map((g) => g.name)].filter((n) => on.some((x) => same(x, n)));
  const saveOwn = (g: RoomGameNote) => {
    const at = card?.index ?? null;
    const was = at == null ? null : own[at];
    setOwn((x) => (at == null ? [...x, g] : x.map((y, i) => (i === at ? g : y))));
    setRoomOn((x) => [...x.filter((y) => !was || !same(y, was.name)), ...(was && !isOn(was.name) ? [] : [g.name])]);
    setCard(null);
  };
  const removeOwn = (i: number) => { setRoomOn((x) => x.filter((y) => !same(y, own[i].name))); setOwn((x) => x.filter((_y, j) => j !== i)); };
  // the games on phones: every one but AI Art Critic unless the host says otherwise
  const [duelApps, setDuelApps] = useState<DuelApp[]>(ALL_PHONE_GAMES);
  const toggleApp = (a: DuelApp) => setDuelApps((x) => (x.includes(a) ? x.filter((y) => y !== a) : [...x, a]));
  /** A whole kind of game in or out in one press. "All" leaves AI Art Critic as the host set it (it needs a judge). */
  const setKind = (games: DuelApp[], on: boolean) => setDuelApps((x) => (on ? [...x, ...games.filter((a) => a !== 'draw_off' && !x.includes(a))] : x.filter((a) => !games.includes(a))));
  // "We're playing on a video call": the preset is laid on the form, and what the host had is kept so that
  // switching it off gives it back (nothing is stored in the room: the other screens need not know)
  const [remote, setRemote] = useState<null | { before: { roomOn: string[]; duelApps: DuelApp[]; pace: string }; changes: string[]; ownScreens: boolean }>(null);
  /** Lay the call's choices on what the host had before the switch (so changing the answer starts from there again). */
  const layRemote = (before: { roomOn: string[]; duelApps: DuelApp[]; pace: string }, ownScreens: boolean) => {
    const pace = before.pace === 'relaxed' ? 'relaxed' : 'normal';
    const { settings, changes } = remotePreset({ duelGames: roomList(before.roomOn).join(NL), roomGames: own, duelAppGames: before.duelApps, pace }, { ownScreens });
    setRemote({ before, changes, ownScreens });
    if (typeof settings.duelGames === 'string') setRoomOn(settings.duelGames.split(NL).filter(Boolean));
    if (settings.duelAppGames) setDuelApps(settings.duelAppGames);
    setS((x) => ({ ...x, pace: settings.pace ?? x.pace }));
  };
  const toggleRemote = (on: boolean) => {
    if (!on) {
      if (remote) {
        setRoomOn(remote.before.roomOn);
        setDuelApps(remote.before.duelApps);
        setS((x) => ({ ...x, pace: remote.before.pace }));
      }
      setRemote(null);
      return;
    }
    layRemote({ roomOn, duelApps, pace: s['pace'] }, false);
  };
  /** How a game plays tonight, for its tag: with a screen in every home the games timed to it are fine. */
  const fitTonight = (fit: RemoteFitness | undefined): RemoteFitness | undefined => (remote?.ownScreens && fit === 'own-screen' ? 'fine' : fit);
  // AI Art Critic's judge: the host's own key goes to the room server once (memory only), never into the game
  const [critic, setCritic] = useState<{ backend: CriticId; key: string }>({ backend: 'openai', key: '' });
  // the operator's own endpoint is offered only when this server says it is set up (it never takes an address from here)
  const [custom, setCustom] = useState<CustomCritic | null>(null);
  // the local critic is offered only where the server says it runs on somebody's own PC (never on the public site)
  const [localOk, setLocalOk] = useState(false);
  useEffect(() => { let on = true; serverInfo().then((i) => { if (on) { setCustom(i.critics?.custom ?? null); setLocalOk(!!i.critics?.local); } }).catch(() => {}); return () => { on = false; }; }, []);
  const criticTakesKey = criticInfo(critic.backend).takesKey;
  const reader = useVoiceChoice();   // who reads its review out
  // the key is checked with its provider where it is typed (leaving the field, the Check button, or Create), so a
  // mistyped key is found here and not in the middle of a duel. `of`: the service and key the answer is about
  const [keyCheck, setKeyCheck] = useState<KeyState>({ s: 'idle' });
  const asking = useRef<{ of: string; answer: Promise<KeyState> } | null>(null);
  const keyOf = `${critic.backend}|${critic.key.trim()}`;
  const keyNow: KeyState = keyCheck.s === 'checking' || ('of' in keyCheck && keyCheck.of === keyOf) ? keyCheck : { s: 'idle' };
  const checkKey = async (): Promise<KeyState> => {
    const key = critic.key.trim(), of = keyOf;
    if (!key || !criticTakesKey) { setKeyCheck({ s: 'idle' }); return { s: 'idle' }; }
    if ('of' in keyCheck && keyCheck.of === of && keyCheck.s !== 'unsure') return keyCheck;   // (asked already: not twice)
    if (asking.current?.of === of) return asking.current.answer;                              // (being asked right now: wait for that)
    setKeyCheck({ s: 'checking' });
    const answer = checkCriticKey(critic.backend, key)
      .then((r): KeyState => (r.ok ? { s: 'ok', of } : r.refused ? { s: 'bad', of, error: r.error } : { s: 'unsure', of, error: r.error }))
      .catch((e): KeyState => ({ s: 'unsure', of, error: (e as Error).message }));
    asking.current = { of, answer };
    const next = await answer;
    if (asking.current?.of === of) { asking.current = null; setKeyCheck(next); }
    return next;
  };
  const set = (k: keyof typeof s) => (v: string) => setS((x) => ({ ...x, [k]: v }));

  // AI Art Critic goes with the fights unless the host says: on paper when they are in person, else on the phones
  const criticDraw: 'phone' | 'paper' = s['critic-draw'] === 'phone' || s['critic-draw'] === 'paper' ? s['critic-draw'] : full && s['fight-games'] === 'room' ? 'paper' : 'phone';
  const create = async () => {
    // a key its provider refuses does not go into a game: the host fixes it here, or clears the field and judges by hand
    if (duelApps.includes('draw_off') && criticTakesKey && critic.key.trim() && (await checkKey()).s === 'bad') {
      setOpen(['games']); setTab('games');
      setTimeout(() => document.getElementById('setting-ai-critic-key')?.focus(), 0);
      return;
    }
    if (duelApps.includes('draw_off') && (await reader.check()).s === 'bad') {
      setOpen(['games']); setTab('games');
      setTimeout(() => document.getElementById('setting-critic-voice-key')?.focus(), 0);
      return;
    }
    const settings: Settings = {
      ...(later && day ? { playOn: new Date(`${day}T12:00:00`).getTime() } : {}),   // (noon on that day, where the host is)
      ...(full ? { gameLength: s['game-length'] === 'auto' || s['game-length'] === 'off' ? s['game-length'] : parseInt(s['game-length']) } : {}),
      ...(full ? {} : { style, stealLimit: parseInt(classic.limit), stealsPerTurn: parseInt(classic.perTurn), finalSwap: classic.swap }),
      publicChips,
      joinApproval,
      ...(full ? { openingFilm: film } : {}),
      maxReprisalDepth: parseInt(s['reprisal-depth']),
      maxBid: parseInt(s['max-bid']),
      maxWinnerPayout: parseInt(s['max-payout']),
      loserDividendRule: s['loser-dividend'] as Settings['loserDividendRule'],
      spectatorBets: parseInt(s['spectator-bets']),
      voteWindow: parseInt(s['vote-window']),
      readyCheck: s['ready-check'] !== 'off',
      autoDraw: s['auto-draw'] !== 'off',
      practiceRound: s['practice-round'] !== 'off',
      pace: s['pace'] === 'relaxed' ? 'relaxed' : 'normal',
      duelPick: s['duel-pick'] as Settings['duelPick'],
      ...(full ? { fightGames: s['fight-games'] as Settings['fightGames'] } : {}),
      duelGames: roomList().join(NL), // text: an empty list must stay empty
      ...(own.length ? { roomGames: own } : {}),
      ...(remote ? { giftsAhead: true } : {}),   // a video-call game: gifts are entered in the lobby and unwrapped on screen
      duelAppGames: duelApps,
      ...(duelApps.includes('pass_the_gremlin') ? { gremlinChallenges: s['gremlin-challenges'] as Settings['gremlinChallenges'] } : {}),
      taxThreshold: parseInt(s['tax-threshold']),
      baseCost: parseInt(s['base-cost']),
      partyPrize: s['party-prize'] as Settings['partyPrize'],
      ...(duelApps.includes('draw_off') ? { aiCriticBackend: critic.backend, criticDraw, criticVoice: reader.on && reader.key.trim() ? reader.voice : 'text' as const } : {}),
      ...(s['starting-chips'] ? { startingChips: parseInt(s['starting-chips']) } : {}),
    };
    onCreate(settings, duelApps.includes('draw_off') && criticTakesKey ? critic.key.trim() : '', duelApps.includes('draw_off') && reader.on ? reader.key.trim() : '');
  };

  // which groups are open: none to begin with (each row says what is chosen); opening one closes the others
  // three steps, as tabs, taken in order: where the party is (and the screen everyone watches there), the games, the house rules.
  // A step opens once the one before it has been seen, and the game can be made once the last has (`reached`).
  const [tab, setTab] = useState<SetupTab>('where');
  const [reached, setReached] = useState(0);
  // the room games' two lots: a handful each, or all of them ("More" / "Less")
  const [more, setMore] = useState({ plain: false, things: false });
  const go = (to: SetupTab) => { const i = TABS.findIndex(([id]) => id === to); if (i > reached + 1) return; setTab(to); setReached((r) => Math.max(r, i)); };
  const ready = reached >= TABS.length - 1;
  /** The Next button: on to the step, and back to its top (the button rides the foot of the window, so the page may be scrolled far down). */
  const next = (to: SetupTab) => { go(to); requestAnimationFrame(() => document.querySelector('.setup-tabs')?.scrollIntoView({ block: 'start' })); };
  const [open, setOpen] = useState<GroupId[]>([]);
  // the house-rule groups this game has (a classic game has Stealing, and no chips to set)
  const shown: GroupId[] = full ? RULE_GROUPS : plain ? ['classic'] : ['classic', 'duels'];
  const allOpen = shown.every((g) => open.includes(g));
  const toggle = (g: GroupId) => setOpen((x) => (x.includes(g) ? x.filter((y) => y !== g) : [g]));
  const duelsOn = s['duel-pick'] !== 'off';
  const inRoom = roomList().length;
  /** Fights are in the room, so the phones' games are for ties and bonus rounds. */
  const fightsInRoom = full && duelsOn && s['fight-games'] === 'room' && inRoom > 0;
  const sum: Record<Exclude<GroupId, 'classic'>, string> = {
    games: [
      duelsOn ? `${inRoom} in the room` : 'The duellists agree in the room',
      `${duelApps.length} on your phones`,
      s['ready-check'] === 'off' ? 'no ready check' : 'ready check',
      s['practice-round'] === 'off' ? 'no practice' : 'practice round',
      ...(s['pace'] === 'relaxed' ? ['relaxed pace'] : []),
    ].join(' · '),
    duels: [
      s['duel-pick'] === 'defender' ? 'The defender picks' : s['duel-pick'] === 'wheel' ? 'The wheel picks' : 'The duellists agree',
      s['vote-window'] === '0' ? 'no wait for votes' : `votes wait ${s['vote-window']} s`,
      s['reprisal-depth'] === '0' ? 'no reprisals' : s['reprisal-depth'] === '1' ? 'one reprisal' : `reprisals chain to ${s['reprisal-depth']}`,
      ...(s['spectator-bets'] === '1' ? ['bets on'] : []),
    ].join(' · '),
    chips: [
      s['starting-chips'] ? `${s['starting-chips']} chips each` : 'Chips by table size',
      s['max-bid'] === '99' ? 'any bid' : `bids up to ${s['max-bid']}`,
      `a challenge costs ${s['base-cost']} + Naughty`,
      ...(publicChips ? ['chip counts shown'] : []),
      ...(joinApproval ? ['you let each player in'] : []),
      s['auto-draw'] === 'off' ? 'the host draws' : 'the room draws',
    ].join(' · '),
    winnings: [
      s['max-payout'] === '99' ? 'Winner gets all' : `Winner paid up to ${s['max-payout']}`,
      s['tax-threshold'] === '99' ? 'never taxed' : `tax at ${s['tax-threshold']}+ chips`,
      `dividend: ${s['loser-dividend'] === 'everyone' ? 'every loser' : s['loser-dividend'] === 'defenders' ? 'defenders' : 'nobody'}`,
      s['party-prize'] === 'points_chips' ? 'party points + Elf Bonus' : s['party-prize'] === 'points' ? 'party points' : 'no party prizes',
    ].join(' · '),
  };
  const appName = (a: DuelApp) => { const d = registered().find((x) => x.id === a); return d ? d.label : PHONE_NAME[a].replace(/^\S+\s/, ''); };   // (the card has the game's picture: no emoji beside it)
  const appLine = (a: DuelApp) => { const d = registered().find((x) => x.id === a); return GAME_LINE[a] || (d ? firstSentence(d.rules) : ''); };
  const phoneCard = (a: DuelApp) => {
    const d = registered().find((x) => x.id === a);
    const length = aboutLength(a);
    return (
      <GameCard key={a} id={a} name={appName(a)} line={appLine(a)}
        tags={[...(length ? [{ text: length }] : []), ...(d ? needs(d).filter((t) => t === 'Shared screen').map((t) => ({ text: t, need: true })) : [])]}
        remote={remote ? fitTonight(remoteFitness(a)) : undefined} checked={duelApps.includes(a)} onChange={() => toggleApp(a)} onRules={() => setSheet(a)} />
    );
  };
  /** The opened card of a game: its briefing lines (or its rules), and the facts a host chooses by. */
  const sheetOf = (a: DuelApp) => {
    const d = registered().find((x) => x.id === a);
    const rules = d?.rules ?? (a === 'draw_off' ? 'The two duellists draw the same prompt, on their phones or on paper. An AI critic picks the winner, or you do.' : GAMES[a as PartyType]?.rules ?? '');
    const group = PHONE_GROUPS.find((g) => g.games().includes(a));
    const fit = remoteFitness(a);
    const facts: [string, string][] = [
      ...(group ? [['Who plays', group.title] as [string, string]] : []),
      ...(aboutLength(a) ? [['How long', aboutLength(a)] as [string, string]] : []),
      ...(d && needs(d).includes('Shared screen') ? [['You need', 'The shared screen: the game is watched there'] as [string, string]] : []),
      ...(fit ? [['On a video call', `${REMOTE_TAG[fit]}. ${REMOTE_GAMES.find((g) => g.id === a)?.why ?? ''}`.trim()] as [string, string]] : []),
    ];
    return <GameSheet key={a} id={a} name={appName(a)} how={HOW_TO[a] ?? [rules]} facts={facts} onClose={() => setSheet(null)} />;
  };
  const roomRow = (name: string, how: string | undefined, fit: ReturnType<typeof roomGameFitness>, mine: number | null, need?: string, shop?: { label: string; url: string }) => (
    <div key={name} className={`sg-game sg-room${mine != null ? ' mine' : ''}${need ? ' sg-idea' : ''}`}>
      <label className="sg-room-tick">
        <input type="checkbox" id={`setting-room-game-${slug(name)}`} data-room-game={name} checked={isOn(name)} onChange={() => toggleRoom(name)} />
        <span className="sg-game-name">{name}</span>
        <span className="sg-game-line">{how}</span>
        {need && <span className="sg-game-need">You need: {need.charAt(0).toLowerCase() + need.slice(1)}.</span>}
      </label>
      {ROOM_HOW_TO[name] && mine == null && <button type="button" className="sg-link sg-howto" data-testid={`room-game-how-${slug(name)}`} aria-label={`How to play ${name}`} onClick={() => setRoomSheet({ name, need })}>How to play</button>}
      {shop && <a className="sg-link sg-shop" href={shop.url} target="_blank" rel="noreferrer noopener" data-testid={`room-game-shop-${slug(name)}`}>{shop.label}</a>}
      {remote && fit && <span className={`sg-tag sg-remote ${fit}`} data-remote={fit}>{REMOTE_TAG[fit]}</span>}
      {mine != null && (
        <span className="sg-room-acts">
          <button type="button" className="sg-link" data-testid={`room-game-edit-${mine}`} onClick={() => setCard({ index: mine })}>Edit</button>
          <button type="button" className="sg-link" data-testid={`room-game-remove-${mine}`} aria-label={`Remove ${name}`} onClick={() => removeOwn(mine)}>Remove</button>
        </span>
      )}
    </div>
  );

  return (
    <div id="setup-screen" className="setup-screen setup-v2">
      <div className="setup-side">
      <div className="setup-hero">
        {/* the logo's tag says the name: it is the heading, and the name is not written again under it */}
        <h1 className="logo-wrap"><a href="/" data-testid="home-link" aria-label="YuleDuel home" title="Back to the YuleDuel home page"><img src="ydlogo3.png" alt="YuleDuel" /></a></h1>   {/* the way back: nothing is lost by leaving, no game has been made yet */}
        <div className="setup-tagline" id="setup-tagline">
          A game of <span style={{ color: 'var(--accent)', fontWeight: 700 }}>high stakes</span>, <span style={{ color: 'var(--accent)', fontWeight: 700 }}>low blows</span>, and <span style={{ color: 'var(--accent)', fontWeight: 700 }}>questionable gifts</span>.
        </div>
      </div>

      <div className="setup-go">
        {error && <p className="setup-error" role="alert" data-testid="create-error">{error}</p>}
        {/* one main button, always in view (the side column, or the bar at the foot of a phone): the next step until all three have been seen, then Create */}
        {ready
          ? <button type="button" className="btn btn-primary" data-testid="create-game" onClick={create}>🎮 Create New Game</button>
          : <button type="button" className="btn btn-primary" data-testid="setup-go-next" onClick={() => next(NEXT_STEP[tab].to)}>{NEXT_STEP[tab].label}</button>}
      </div>
      <p className="setup-foot">
        {ready ? 'The house rules are ready to play as they are.' : <span data-testid="setup-steps-left">Three quick steps first: you are on step {TABS.findIndex(([id]) => id === tab) + 1} of {TABS.length}.</span>} Games are deleted two hours after they end. <a href="privacy.html" target="_blank" rel="noreferrer" data-testid="privacy-link">Privacy</a>
      </p>
      </div>

      <div className="setup-groups" data-testid="setup-groups">
        <div className="setup-tabs" role="tablist" aria-label="Setting up">
          {TABS.map(([id, label], i) => (
            <button key={id} type="button" role="tab" id={`setup-tab-${id}`} aria-selected={tab === id} aria-controls={`setup-panel-${id}`} className={`setup-tab${tab === id ? ' on' : ''}${i <= reached ? ' seen' : ''}`} data-testid={`setup-tab-${id}`} disabled={i > reached + 1} onClick={() => go(id)}>
              <span className="setup-tab-n" aria-hidden="true">{i + 1}</span>{label}
            </button>
          ))}
        </div>

        <div className="setup-panel" id="setup-panel-where" role="tabpanel" aria-labelledby="setup-tab-where" hidden={tab !== 'where'}>
        <h2 className="setup-groups-title">Which game?</h2>
        <div className="setup-where setup-style" role="radiogroup" aria-label="Which game" data-testid="setup-style">
          {STYLE_CHOICES.map(([id, title, line]) => (
            <button key={id} type="button" role="radio" aria-checked={style === id} className={`setup-where-opt${style === id ? ' on' : ''}`} data-testid={`style-${id}`} onClick={() => setStyle(id)}>
              <span className="setup-where-dot" aria-hidden="true" />
              <span className="setup-remote-text">
                <span className="setup-remote-title">{title}</span>
                <span className="setup-remote-line">{line}</span>
              </span>
            </button>
          ))}
        </div>
        <h2 className="setup-groups-title setup-screen-h">Where are you playing?</h2>
        <div className="setup-where">
          <button type="button" className={`setup-where-opt${remote ? '' : ' on'}`} aria-pressed={!remote} data-testid="where-room" onClick={() => toggleRemote(false)}>
            <span className="setup-where-dot" aria-hidden="true" />
            <span className="setup-remote-text">
              <span className="setup-remote-title">In one room</span>
              <span className="setup-remote-line">Everyone round one shared screen, with the gifts on the table.</span>
            </span>
          </button>
        <div className={`setup-remote${remote ? ' on' : ''}`}>
          <label className="setup-remote-row" htmlFor="setting-remote">
            <input type="checkbox" role="switch" id="setting-remote" className="setup-where-dot" data-testid="remote-switch" aria-label="We're playing on a video call" checked={!!remote} onChange={(e) => toggleRemote(e.target.checked)} />
            <span className="setup-remote-text">
              <span className="setup-remote-title">On a video call</span>
              <span className="setup-remote-line">Everyone enters their gift on their phone, the duels are ones that work apart, and everyone gets a little more time.</span>
            </span>
          </label>
          {remote && (
            <fieldset className="setup-remote-q" data-testid="remote-screens">
              <legend>How will everyone see the shared screen?</legend>
              <label className={`setup-remote-opt${remote.ownScreens ? '' : ' on'}`}>
                <input type="radio" name="remote-screens" id="setting-remote-shared" checked={!remote.ownScreens} onChange={() => layRemote(remote.before, false)} />
                <span><b>One person shares it on the call</b><small>The call adds a delay, so the games you play by watching the screen are left out.</small></span>
              </label>
              <label className={`setup-remote-opt${remote.ownScreens ? ' on' : ''}`}>
                <input type="radio" name="remote-screens" id="setting-remote-own" checked={remote.ownScreens} onChange={() => layRemote(remote.before, true)} />
                <span><b>Each home opens it on its own screen</b><small>No delay, so every game works as it does in one room.</small></span>
              </label>
            </fieldset>
          )}
          {remote && (
            <div className="setup-remote-sum" data-testid="remote-summary">
              <div className="setup-remote-k">What this changed</div>
              {remote.changes.length ? (
                <ul>{remote.changes.map((c) => <li key={c}>{c}</li>)}</ul>
              ) : <p>Nothing: your house rules already suit a call.</p>}
              <a href="play-anywhere.html" target="_blank" rel="noreferrer" data-testid="remote-guide">How to set up the shared screen in each home: the Play anywhere guide</a>
            </div>
          )}
        </div>
        </div>
          <h2 className="setup-groups-title setup-screen-h">When are you playing?</h2>
          <div className="setup-where">
            <button type="button" className={`setup-where-opt${later ? '' : ' on'}`} aria-pressed={!later} data-testid="when-now" onClick={() => setLater(false)}>
              <span className="setup-where-dot" aria-hidden="true" />
              <span className="setup-remote-text"><span className="setup-remote-title">Now</span><span className="setup-remote-line">Everyone joins and you start.</span></span>
            </button>
            <div className={`setup-where-opt setup-when${later ? ' on' : ''}`}>
              <button type="button" className="setup-when-pick" aria-pressed={later} data-testid="when-later" onClick={() => setLater(true)}>
                <span className="setup-where-dot" aria-hidden="true" />
                <span className="setup-remote-text"><span className="setup-remote-title">Another day</span><span className="setup-remote-line">Set it up now and send the link round. Players can join early, see the games{remote ? ' and enter their gift' : ''}. The game is kept until the day.</span></span>
              </button>
              {later && <label className="setup-when-day">The day<input type="date" id="setting-play-on" data-testid="when-day" min={today} max={lastDay} value={day} onChange={(e) => setDay(e.target.value)} /></label>}
            </div>
          </div>
          <h2 className="setup-groups-title setup-screen-h" data-testid="setup-screens">The shared screen</h2>
          <p className="setup-screen-lead">{remote
            ? (remote.ownScreens ? 'Each home needs its own screen. Any of these will do.' : 'One person puts the shared screen up one of these ways, then shares that window on the call.')
            : 'Pick one screen the whole room can see. After you create the game, you get a link to open on that screen.'}</p>
          <ul className="setup-ways">
            {ROOM_SCREENS.map(([name, why]) => <li key={name}><b>{name}</b><span>{why}</span></li>)}
          </ul>
          <p className="setup-ways-not" data-testid="setup-not-casting"><b>Avoid casting or mirroring.</b> Casting a tab, AirPlay and screen mirroring all show the picture with a delay. In the games you steer from a phone, the screen lags behind your hands.</p>
          <p className="setup-screen-more"><a href={remote ? 'play-anywhere.html#call' : 'play-anywhere.html#room'} target="_blank" rel="noreferrer" data-testid="setup-screen-guide">The whole guide to setting it up</a></p>
          {full && (
            <>
              <h2 className="setup-groups-title setup-screen-h">New to YuleDuel?</h2>
              <label className={`setup-where-opt setup-film${film ? ' on' : ''}`} htmlFor="setting-opening-film">
                <input type="checkbox" id="setting-opening-film" checked={film} onChange={(e) => setFilm(e.target.checked)} />
                <span className="setup-remote-text">
                  <span className="setup-remote-title">Start with the how-to-play film</span>
                  <span className="setup-remote-line">Three minutes on the shared screen, after you press Start. You can skip it.</span>
                </span>
              </label>
            </>
          )}
        </div>

        <div className="setup-panel" id="setup-panel-games" role="tabpanel" aria-labelledby="setup-tab-games" hidden={tab !== 'games'}>
          <h2 className="setup-groups-title">Pick your games</h2>
          {plain && <p className="sg-lead setup-plain-note" data-testid="setup-no-games">Classic has no duels, so there is nothing to pick here. A steal is a steal. Change your mind? Go back to step 1 and choose a game with duels.</p>}
        <div hidden={plain}>
        <Group id="games" title="🎮 Games" summary={sum.games} open onToggle={() => {}}>
          <p className="sg-lead" data-testid="setup-games-lead">
            {fightsInRoom ? 'Fights over a present are in person. The games on your phones settle tied bids, fill the bonus rounds, and join the wheel when an Opener yields.'
              : duelsOn ? 'A duel for a gift is settled by one of these games. Tick the ones you want in.'
              : 'Picking the duel is off (see Duels): the two players agree on a game themselves. The games on phones still settle tied bids.'}
          </p>

          {full && duelsOn && (
            <Select id="fight-games" label="Fights over a present" value={s['fight-games']} onChange={set('fight-games')}
              hint={s['fight-games'] === 'room' && !inRoom ? 'No game in the room is ticked, so fights will be on your phones.' : s['fight-games'] === 'room' ? 'When an Opener yields, the wheel can land on a game on your phones too. With a bot in the fight it always does.' : 'With a bot in the fight it is always a game on the phones.'}
              options={[['room', 'In person: two people, one room, no phones'], ['any', 'In person or on your phones: anything ticked below']]} />
          )}
          {duelsOn && (
            <section className="sg-part" id="duel-games-setting" aria-labelledby="sg-room-h">
              <div className="sg-part-head">
                <h3 className="sg-part-title" id="sg-room-h">In the room: no props needed</h3>
                <span className="sg-part-note">The two play, the host says who won.</span>
              </div>
              {/* a handful to begin with (and whatever is ticked); "More" adds the rest to the same list, "Less" takes them away */}
              <div className="sg-games" data-testid="room-games">
                {noProps.filter((g, i) => more.plain || i < SHOWN || isOn(g.name)).map((g) => roomRow(g.name, g.how, g.remote, null))}
              </div>
              {noProps.length > SHOWN && <button type="button" className="sg-link sg-more" data-testid="room-more" aria-expanded={more.plain} onClick={() => setMore((m) => ({ ...m, plain: !m.plain }))}>{more.plain ? 'Less' : 'More'}</button>}
              <fieldset className="sg-handy" data-testid="setup-handy">
                <legend className="sg-part-title">What have you got handy?</legend>
                <span className="sg-part-note">Tick what is in the house and the games that use it join the list.</span>
                <div className="sg-handy-list">
                  {HANDY.map((h) => <label key={h.id} className={`sg-handy-chip${handy.includes(h.id) ? ' on' : ''}`}><input type="checkbox" data-testid={`handy-${h.id}`} checked={handy.includes(h.id)} onChange={() => toggleHandy(h.id)} />{h.label}</label>)}
                </div>
              </fieldset>
              <div className="sg-part-head sg-part-sub">
                <h3 className="sg-part-title">In the room: with things from around the house</h3>
                <span className="sg-part-note">A sheet of paper, a spoon, a pair of socks.</span>
              </div>
              <div className="sg-games" data-testid="room-games-things">
                {SAMPLES.filter((g) => NEEDS_A_THING.includes(g.name)).map((g) => roomRow(g.name, g.how, g.remote, null))}
                {HOUSE_IDEAS.filter((g, i) => more.things || i < SHOWN - 1 || isOn(g.name)).map((g) => roomRow(g.name, g.how, g.remote, null, g.need))}
              </div>
              <button type="button" className="sg-link sg-more" data-testid="room-ideas" aria-expanded={more.things} onClick={() => setMore((m) => ({ ...m, things: !m.things }))}>{more.things ? 'Less' : 'More'}</button>
              {TESTED_IDEAS.length > 0 && <>
                <div className="sg-part-head sg-part-sub">
                  <h3 className="sg-part-title">In the room: party tested</h3>
                  <span className="sg-part-note">Played at real parties. Each needs one thing worth buying.</span>
                </div>
                <div className="sg-games" data-testid="room-games-tested">
                  {TESTED_IDEAS.map((g) => roomRow(g.name, g.how, g.remote, null, g.need, g.shop))}
                </div>
              </>}
              <div className="sg-part-head sg-part-sub">
                <h3 className="sg-part-title">In the room: your own</h3>
                <span className="sg-part-note">A family tradition, or something you made up this morning.</span>
              </div>
              {own.length > 0 && <div className="sg-games" data-testid="room-games-own">{own.map((g, i) => roomRow(g.name, g.how, roomGameFitness(g.name, own), i))}</div>}
              <button type="button" className="btn btn-secondary sg-add" data-testid="room-game-add" disabled={own.length >= MAX_ROOM_NOTES} onClick={() => setCard({ index: null })}>+ Add your own game</button>
            </section>
          )}

          <section className="sg-part sg-games-block" aria-labelledby="sg-phone-h">
            <div className="sg-part-head">
              <h3 className="sg-part-title" id="sg-phone-h">{fightsInRoom ? 'On your phones: ties and bonus rounds' : 'On your phones'}</h3>
              <span className="sg-part-note">{fightsInRoom ? 'Games for the whole table, played for Party points and to settle a tied bid.' : 'Mini-games, with the shared screen as the stage.'}</span>
            </div>
            {/* every game at once, in words of its own and at the left: each kind below has its own All and None at the right */}
            <p className="sg-every">
              <button type="button" className="sg-link" data-testid="phone-games-all" onClick={() => setDuelApps((x) => [...ALL_PHONE_GAMES(), ...x.filter((a) => a === 'draw_off')])}>Tick every game</button>
              <button type="button" className="sg-link" data-testid="phone-games-none" onClick={() => setDuelApps([])}>Clear every game</button>
            </p>
            {PHONE_GROUPS.map((grp) => (
              <div key={grp.id} className="sg-kind" data-kind={grp.id} role="group" aria-label={grp.title}>
                <div className="sg-kind-head">
                  <span className="sg-kind-title">{grp.title}</span>
                  <span className="sg-kind-n" data-testid={`kind-count-${grp.id}`}>{grp.games().filter((a) => duelApps.includes(a)).length} of {grp.games().length} in</span>
                  <span className="sg-kind-acts">
                    <button type="button" className="sg-link" data-testid={`kind-all-${grp.id}`} aria-label={`All of: ${grp.title}`} onClick={() => setKind(grp.games(), true)}>All</button>
                    <button type="button" className="sg-link" data-testid={`kind-none-${grp.id}`} aria-label={`None of: ${grp.title}`} onClick={() => setKind(grp.games(), false)}>None</button>
                  </span>
                </div>
                <div className="gc-grid">{grp.games().map(phoneCard)}</div>
              </div>
            ))}
            {(duelApps.includes('pass_the_gremlin') || duelApps.includes('draw_off')) && (
              <div className="sg-grid sg-extras">
                {duelApps.includes('pass_the_gremlin') && (
                  <Select id="gremlin-challenges" label="The Gremlin's challenges" hint="What the holder must do before passing it on" value={s['gremlin-challenges']} onChange={set('gremlin-challenges')}
                    options={[['mixed', 'A mix: math, memory and timing'], ['quick_math', 'Quick math only'], ['memory_flash', 'Memory only (repeat the symbols)'], ['perfect_timing', 'Timing only (stop it in the zone)']]} />
                )}
                {duelApps.includes('draw_off') && (
                  <Select id="critic-draw" label="AI Art Critic: how they draw" value={criticDraw} onChange={set('critic-draw')}
                    hint={criticDraw === 'paper' ? 'Have paper and pens to hand. Each artist photographs their page from their own phone.' : fightsInRoom ? 'Fights are in person, so on phones it comes up only when an Opener yields. On paper it can be any fight.' : 'Everyone watches both drawings grow on the shared screen.'}
                    options={[['paper', 'On real paper, then a photo'], ['phone', 'On their phones']]} />
                )}
                {duelApps.includes('draw_off') && (
                  <div id="ai-critic-setting" className="form-group ai-critic-setting">
                    <label className="label" htmlFor="setting-ai-critic-backend">Who judges AI Art Critic</label>
                    <select id="setting-ai-critic-backend" className="select" value={critic.backend} onChange={(e) => setCritic({ ...critic, backend: e.target.value as CriticId })}>
                      {CRITIC_IDS.filter((id) => !criticInfo(id).more && id !== 'local' && id !== 'custom').map((id) => <option key={id} value={id}>{criticInfo(id).label}, your API key</option>)}
                      <optgroup label="More services">
                        {CRITIC_IDS.filter((id) => criticInfo(id).more).map((id) => <option key={id} value={id}>{criticInfo(id).label}, your API key</option>)}
                      </optgroup>
                      {localOk && <option value="local">{criticInfo('local').label}</option>}
                      {custom && <option value="custom">{custom.name.charAt(0).toUpperCase() + custom.name.slice(1)} (set up on this server)</option>}
                    </select>
                    {criticTakesKey ? <>
                      <div className="ai-key-row">
                        <input type="password" id="setting-ai-critic-key" className="input" autoComplete="off" placeholder={criticInfo(critic.backend).keyPlaceholder}
                          aria-label={`${criticInfo(critic.backend).company} API key`} aria-describedby="ai-critic-key-status" aria-invalid={keyNow.s === 'bad'}
                          value={critic.key} onChange={(e) => setCritic({ ...critic, key: e.target.value })} onBlur={() => { void checkKey(); }} />
                        <button type="button" className="btn btn-secondary" data-testid="ai-critic-key-check" disabled={!critic.key.trim() || keyNow.s === 'checking'} onClick={() => { void checkKey(); }}>Check key</button>
                      </div>
                      <p id="ai-critic-key-status" className={`ai-key-status ai-key-${keyNow.s}`} role="status" data-testid="ai-critic-key-status">
                        {keyNow.s === 'checking' ? `Asking ${criticInfo(critic.backend).company}…`
                          : keyNow.s === 'ok' ? `✓ ${criticInfo(critic.backend).company} accepted this key.`
                          : keyNow.s === 'bad' ? `✗ ${keyNow.error}. Check it and try again, or clear the field and judge the drawings yourself.`
                          : keyNow.s === 'unsure' ? `Could not check the key just now (${keyNow.error}). You can still create the game: it is checked again there.`
                          : critic.key.trim() ? 'Not checked yet.' : 'No key: you pick the winner of each AI Art Critic duel yourself.'}
                      </p>
                      <div className="hint" data-testid="ai-critic-key-where">{criticInfo(critic.backend).keyWhere} Your key is kept in the game server's memory for this game only: never saved, never shown on any screen, forgotten when the game ends or sits idle. Calls are billed to your account.</div>
                    </> : critic.backend === 'local'
                      ? <div className="hint">Run <code>ollama pull llava</code> and <code>python ai_art_critic.py</code> on the PC running the game.</div>
                      : <div className="hint">No key needed: whoever runs this server set it up.</div>}
                    <p className="hint ai-critic-where" data-testid="ai-critic-where">{criticWhere(critic.backend, custom)}</p>
                  </div>
                )}
                {duelApps.includes('draw_off') && <CriticVoiceSetup v={reader} />}
              </div>
            )}
          </section>

          <p className="sg-note sg-tie" data-testid="setup-tie-note">
            <b>When bids tie.</b> If two or more players bid the same for a gift, the room settles it with one of the phone games you ticked: one that fits how many are tied. Nothing ticked fits? Whack-an-Elf.
          </p>

          <div className="sg-part-head sg-before"><h3 className="sg-part-title">Before a phone game</h3></div>
          <div className="sg-grid">
            <Select id="ready-check" label="The instructions" hint="They come up first, and nobody starts until every player has pressed Ready" value={s['ready-check']} onChange={set('ready-check')}
              options={[['on', 'Instructions, then everyone is ready'], ['off', 'Start straight away']]} />
            <Select id="practice-round" label="The first time a game comes up" hint="A short go that does not count, so nobody loses a gift to a game they have never seen" value={s['practice-round']} onChange={set('practice-round')}
              options={[['on', 'A practice round first (about 25 s)'], ['off', 'Straight in: it counts from the start']]} />
            <Select id="pace" label="Pace" hint="Relaxed gives more time: slower machines, longer clocks, longer to draw and vote. Good with small children or anyone new to phone games" value={s['pace']} onChange={set('pace')}
              options={[['normal', 'Normal'], ['relaxed', 'Relaxed (more time)']]} />
          </div>
        </Group>
          </div>
        </div>

        <div className="setup-panel" id="setup-panel-rules" role="tabpanel" aria-labelledby="setup-tab-rules" hidden={tab !== 'rules'}>
        <div className="setup-groups-head">
          <h2 className="setup-groups-title">House rules</h2>
          <button type="button" className="setup-all" data-testid="setup-open-all" aria-pressed={allOpen} onClick={() => setOpen(allOpen ? [] : shown)}>{allOpen ? 'Close all' : 'Show all'}</button>
        </div>

        {!full && (
          <Group id="classic" title="🎁 Stealing" summary={`A gift freezes after ${classic.limit === '0' ? 'no number of' : classic.limit} steals, ${classic.perTurn === '0' ? 'any number' : `up to ${classic.perTurn}`} a turn, ${classic.swap ? 'the first player swaps last' : 'no last swap'}`} open={open.includes('classic')} onToggle={() => toggle('classic')}>
            <div className="sg-grid">
              <Select id="steal-limit" label="A gift is frozen after" hint={plain ? 'Once a gift has been stolen this often it stays where it is' : 'Only a steal that wins its duel counts. Once a gift has been stolen this often it stays where it is'} value={classic.limit} onChange={(v) => setClassic((c) => ({ ...c, limit: v }))}
                options={[['2', '2 steals'], ['3', '3 steals (the usual)'], ['4', '4 steals'], ['0', 'Never']]} />
              <Select id="steals-per-turn" label="Steals in one turn" hint="After this many, the next player robbed has to open a new gift" value={classic.perTurn} onChange={(v) => setClassic((c) => ({ ...c, perTurn: v }))}
                options={[['1', '1'], ['2', '2'], ['3', '3'], ['0', 'No cap']]} />
              <div className="form-group sg-check">
                <label className="label">
                  <input type="checkbox" id="setting-final-swap" checked={classic.swap} onChange={(e) => setClassic((c) => ({ ...c, swap: e.target.checked }))} />
                  <span><Icon name="swap" /> The first player may swap at the end</span>
                </label>
              </div>
              {plain && <>
                <Select id="auto-draw" label="Each turn" hint="The next name is drawn when a turn is over" value={s['auto-draw']} onChange={set('auto-draw')}
                  options={[['on', 'The room draws the next name'], ['off', 'The host presses Draw']]} />
                <div className="form-group sg-check">
                  <label className="label">
                    <input type="checkbox" id="setting-join-approval" checked={joinApproval} onChange={(e) => setJoinApproval(e.target.checked)} />
                    <span><Icon name="lock" /> Ask me before anyone joins</span>
                  </label>
                </div>
              </>}
            </div>
          </Group>
        )}

        <div hidden={plain}>
        <Group id="duels" title="⚔️ Duels" summary={sum.duels} open={open.includes('duels')} onToggle={() => toggle('duels')}>
          <div className="sg-grid">
            <Select id="duel-pick" label="Who chooses the game" value={s['duel-pick']} onChange={set('duel-pick')}
              hint="When two challengers duel each other, the wheel always picks: nobody is defending."
              options={[['defender', 'The player defending the gift (or they spin)'], ['wheel', 'Always the wheel'], ['off', 'Nobody: the two agree between themselves']]} />
            <Select id="vote-window" label="Calling the winner" hint="Everyone watching calls who will win. The duel waits until they all have, or this runs out" value={s['vote-window']} onChange={set('vote-window')}
              options={[['30', 'Wait for calls (up to 30s)'], ['60', 'Wait for calls (up to 60s)'], ['0', "Don't wait"]]} />
            {full && <Select id="reprisal-depth" label="Reprisals" hint="A player who loses a duel can strike straight back at another gift. How many times that can set off another" value={s['reprisal-depth']} onChange={set('reprisal-depth')}
              options={[['0', 'None'], ['1', 'One (no chaining)'], ['2', 'Chain once (2 max)'], ['3', 'Chain twice (3 max)']]} />}
            {full && <Select id="spectator-bets" label="Spectator bets (experiment)" hint="With four or more watching, each call stakes 1 chip into a pool (plus 1 from the North Pole Fund and the duel's Santa Tax). The winner's backers share it, up to 3 back per chip; nobody right, stakes go back. Correct calls always add to the Party Score." value={s['spectator-bets']} onChange={set('spectator-bets')}
              options={[['0', 'Off: calling is free'], ['1', 'On: a call stakes 1 chip']]} />}
            {!full && !plain && <Select id="auto-draw" label="Each turn" hint="The next name is drawn when a turn is over" value={s['auto-draw']} onChange={set('auto-draw')}
              options={[['on', 'The room draws the next name'], ['off', 'The host presses Draw']]} />}
            {!full && !plain && <div className="form-group sg-check">
              <label className="label">
                <input type="checkbox" id="setting-join-approval" checked={joinApproval} onChange={(e) => setJoinApproval(e.target.checked)} />
                <span><Icon name="lock" /> Ask me before anyone joins</span>
              </label>
            </div>}
          </div>
        </Group>
        </div>

        {full && <>

        <Group id="chips" title="🪙 Chips and bids" summary={sum.chips} open={open.includes('chips')} onToggle={() => toggle('chips')}>
          <div className="sg-grid">
            <Select id="starting-chips" label="Starting chips" value={s['starting-chips']} onChange={set('starting-chips')}
              options={[['', 'By the number of players'], ['8', '8 chips'], ['10', '10 chips'], ['12', '12 chips'], ['15', '15 chips'], ['20', '20 chips']]} />
            <Select id="max-bid" label="Highest bid" value={s['max-bid']} onChange={set('max-bid')} options={[['3', '3 chips'], ['4', '4 chips'], ['5', '5 chips'], ['99', 'Unlimited']]} />
            <Select id="base-cost" label="Cost of a challenge" hint="Gambits, Reprisals and Endgame steals" value={s['base-cost']} onChange={set('base-cost')}
              options={[['0', '0 + Naughty (free start)'], ['1', '1 + Naughty (standard)'], ['2', '2 + Naughty (expensive)'], ['3', '3 + Naughty (very expensive)']]} />
            <Select id="auto-draw" label="Each turn" hint="The next name is drawn when a turn is over, and they type the gift they unwrapped on their phone; the game ends when everyone has a gift" value={s['auto-draw']} onChange={set('auto-draw')}
              options={[['on', 'The room draws the next name'], ['off', 'The host presses Draw']]} />
            <Select id="game-length" label="How long should it run?" hint="When the game is on course to end well short of this, the room adds a bonus round between turns: one of your ticked games, for Party points only. You can change it from the console while you play" value={s['game-length']} onChange={set('game-length')}
              options={[['auto', 'Automatic: about an hour for 8 players'], ...LENGTH_CHOICES.map((m): [string, string] => [String(m), m === 60 ? 'About an hour' : `About ${m} minutes`]), ['off', "Don't add games"]]} />
            <div className="form-group sg-check">
              <label className="label">
                <input type="checkbox" id="setting-public-chips" checked={publicChips} onChange={(e) => setPublicChips(e.target.checked)} />
                <span><Icon name="eye" /> Show everyone's chip counts</span>
              </label>
            </div>
            <div className="form-group sg-check">
              <label className="label">
                <input type="checkbox" id="setting-join-approval" checked={joinApproval} onChange={(e) => setJoinApproval(e.target.checked)} />
                <span><Icon name="lock" /> Ask me before anyone joins</span>
              </label>
            </div>
          </div>
        </Group>

        <Group id="winnings" title="🎅 Winnings and Santa Tax" summary={sum.winnings} open={open.includes('winnings')} onToggle={() => toggle('winnings')}>
          <div className="sg-grid">
            <Select id="max-payout" label="Most a duel winner is paid" hint="Extra chips go to the North Pole Fund (the bank)" value={s['max-payout']} onChange={set('max-payout')}
              options={[['1', '1 chip (heavy tax)'], ['2', '2 chips (moderate)'], ['3', '3 chips (light tax)'], ['99', 'No tax (winner gets all)']]} />
            <Select id="tax-threshold" label="Santa Tax threshold" hint="Lower means more chips go to the bank" value={s['tax-threshold']} onChange={set('tax-threshold')}
              options={[['2', '2+ chips (standard)'], ['3', '3+ chips'], ['4', '4+ chips (loose)'], ['99', 'Never (no tax)']]} />
            <Select id="loser-dividend" label="Loser Dividend (+1 chip)" hint={'"Defenders only" makes attacking riskier'} value={s['loser-dividend']} onChange={set('loser-dividend')}
              options={[['everyone', 'Everyone who loses'], ['defenders', 'Defenders only'], ['nobody', 'Nobody (harsh!)']]} />
            <div id="party-prize-setting">
              <Select id="party-prize" label="Prizes in whole-table games" value={s['party-prize']} onChange={set('party-prize')}
                hint="Whack-an-Elf and Sketch-Off: the top 3 score 3/2/1 party points (shown at the final tally). The Elf Bonus: when one settles a tie, the best finisher who wasn't in it gets +1 chip from the North Pole Fund."
                options={[['points_chips', 'Party points + Elf Bonus chip'], ['points', 'Party points only'], ['none', 'No prizes']]} />
            </div>
          </div>
        </Group>
        </>}
        </div>
      </div>
      <Notice side="left" />
      <Modal content={card ? <RoomGameCard key={card.index ?? 'new'} game={card.index == null ? null : own[card.index]} taken={[...SAMPLES.map((g) => g.name), ...own.filter((_g, i) => i !== card.index).map((g) => g.name)]} onSave={saveOwn} onClose={() => setCard(null)} /> : sheet ? sheetOf(sheet) : roomSheet ? <RoomSheet key={roomSheet.name} name={roomSheet.name} need={roomSheet.need} onClose={() => setRoomSheet(null)} /> : null} onClose={() => { setCard(null); setSheet(null); setRoomSheet(null); }} />
    </div>
  );
}
