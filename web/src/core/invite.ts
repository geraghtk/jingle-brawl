// The invitation to a game made ahead of its party (core/ahead.ts), and the host changing the game list before the start.
//
//   the catalogue   every game the table could play: the games on phones and the duels in the room, the host's own
//                   among them, ticked or not. It is the host's to choose from, in the lobby (`setGames`). A game
//                   played apart offers only what works apart.
//   the invitation  what somebody with the link is shown before they have a seat: the games that are in, less any
//                   the host has taken off it (`game.inviteOff`: a surprise stays one).
//   (Guests used to tag the games they fancied, with the counts on every screen. At a real party it confused more
//   than it helped, and it went: Kevin, 2026-12-21.)
import { duelAppInfo, tableGames } from './duelgame';
import type { DuelApp } from './duelgame';
import { styleOf } from './classic';
import { GAME_LINE } from './lengths';
import { getDef } from './minigames/registry';
import { remoteFitness, ROOM_GAMES, MORE_ROOM_GAMES, ROOM_IDEAS, roomGameFitness } from './minigames/remote';
import { GAMES } from './party';
import type { PartyType } from './party';
import { config, roomGameHow, roomNotes } from './settings';
import { refuse, Tx } from './tx';
import type { Game, Plan } from './types';

/** A table of any size (the catalogue lists the team games whoever has joined so far). */
const ANY_TABLE = 99;
/** How many room duels a game may have. */
export const MAX_ROOM = 30;

export interface CatalogueItem {
  /** A phone game's id, or `room:` and a room duel's name. */
  key: string;
  kind: 'app' | 'room';
  label: string;
  /** One line on it: a phone game's rules in a sentence, how a room duel is won. */
  line: string;
  /** It is in the game as it stands (the host's tick). */
  on: boolean;
  /** The host took it off the invitation. */
  off: boolean;
}

export const roomKey = (name: string) => `room:${name}`;
const firstSentence = (s: string) => { const m = /^.*?[.!?](?=\s|$)/.exec(s.trim()); return (m ? m[0] : s).trim(); };
const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

/** Every game there is to offer for this game: phone games first, then the duels in the room. `forHost`: with the
 *  ones taken off the invitation too. A classic exchange with no duels has none. */
export function catalogue(game: Game, forHost = false): CatalogueItem[] {
  if (styleOf(game) === 'classic') return [];
  const cfg = config(game.settings);
  const apart = cfg.giftsAhead;
  const hidden = new Set(Object.values(game.inviteOff || {}));
  const ticked = new Set<string>(cfg.duelAppsGiven ? cfg.duelAppGames : tableGames(cfg.duelTableGames, ANY_TABLE));
  // AI Art Critic needs a judge chosen in Setup: on offer only where there is one (or it is already in)
  const critic = !!game.settings?.aiCriticBackend || ticked.has('draw_off');
  const apps = [...new Set<DuelApp>([...tableGames('all', ANY_TABLE), ...(critic ? ['draw_off'] : [])])]
    .filter((a) => !getDef(a)?.preview && !!duelAppInfo(a))
    .filter((a) => !apart || ticked.has(a) || remoteFitness(a) === 'fine');
  const out: CatalogueItem[] = apps.map((a) => {
    const rules = (GAMES[a as PartyType]?.rules ?? getDef(a)?.rules ?? '') as string;
    const line = GAME_LINE[a] ? `${GAME_LINE[a]}.` : firstSentence(rules);
    return { key: a, kind: 'app' as const, label: duelAppInfo(a)!.label, line, on: ticked.has(a), off: hidden.has(a) };
  });
  const own = roomNotes(game.settings);
  const names = [...ROOM_GAMES, ...MORE_ROOM_GAMES, ...ROOM_IDEAS].map((g) => g.name);
  for (const n of [...own.map((g) => g.name), ...cfg.duelGames]) if (!names.some((x) => same(x, n))) names.push(n);
  for (const name of names) {
    const on = cfg.duelGames.some((x) => same(x, name));
    if (apart && !on && roomGameFitness(name, own) === 'room') continue;
    out.push({ key: roomKey(name), kind: 'room', label: name, line: roomGameHow(game.settings, name) || '', on, off: hidden.has(roomKey(name)) });
  }
  return forHost ? out : out.filter((g) => !g.off);
}

/** The host sets the game list, in the lobby: the phone games and the room duels that are in. Anything not in the
 *  catalogue is refused, so the list can only ever hold games there are. */
export function setGames(game: Game, apps: string[], room: string[]): Plan {
  if (game.phase !== 'lobby') return refuse('The games are set once the game has started');
  if (styleOf(game) === 'classic') return refuse('A classic exchange has no duels to pick');
  const all = catalogue(game, true);
  const okApps = [...new Set(apps)];
  const okRoom = [...new Set(room.map((n) => n.trim()).filter(Boolean))];
  if (okApps.some((a) => !all.some((g) => g.kind === 'app' && g.key === a))) return refuse('One of those is not a game on phones here');
  if (okRoom.some((n) => !all.some((g) => g.kind === 'room' && same(g.label, n)))) return refuse('One of those is not a duel in the room here');
  if (okRoom.length > MAX_ROOM) return refuse(`Up to ${MAX_ROOM} duels in the room`);
  if (!okApps.length && !okRoom.length && config(game.settings).duelPick !== 'off') return refuse('Leave at least one game in');
  const names = okRoom.map((n) => all.find((g) => g.kind === 'room' && same(g.label, n))!.label);
  // (an empty list stays a list: with none stored, the game would fall back to every game on phones)
  return new Tx(game).set('settings/duelAppGames', okApps)
    .set('settings/duelGames', names.join('\n'))
    .event(`🎮 The host changed the games: ${okApps.length} on phones, ${names.length} in the room`, 'duel').plan();
}

/** The host takes a game off the invitation, or puts it back. It stays in the game if it is ticked. */
export function hideOnInvite(game: Game, key: string, off: boolean): Plan {
  if (game.phase !== 'lobby') return refuse('The game has started');
  if (!catalogue(game, true).some((g) => g.key === key)) return refuse('No such game');
  const now = Object.values(game.inviteOff || {}).filter((k) => k !== key);
  const next = off ? [...now, key] : now;
  return new Tx(game).set('inviteOff', next.length ? next : null).plan();
}

/** What somebody with the link is shown before they have a seat: the games that will be played. */
export interface InviteView { games: { key: string; kind: 'app' | 'room'; label: string; line: string }[]; guests: number; apart: boolean; style: ReturnType<typeof styleOf> }
export function inviteView(game: Game): InviteView {
  return {
    games: catalogue(game).filter((g) => g.on).map((g) => ({ key: g.key, kind: g.kind, label: g.label, line: g.line })),
    guests: Object.values(game.players || {}).filter((p) => !p.isBot).length,
    apart: config(game.settings).giftsAhead, style: styleOf(game),
  };
}
