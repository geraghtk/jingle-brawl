// What each screen may know. The room server sends every viewer its own projection of the game,
// so a secret never reaches a screen that shouldn't show it. A projection has the same shape as the game, so the screens don't change; what a
// viewer may not see is missing or sealed:
//   - sealed bids: until the reveal, others' bids are { amount: 0, sealed: true } (the host too:
//     the host often plays; after the console's Peek, logged for the table, the host sees them)
//   - chips: with publicChips off, phones and the TV see only their own until the game ends
//   - AI Art Critic drawings: nobody sees the other's while drawing, the TV included (the duellists
//     can see the TV; who's done still shows). Sketch-Off: no phone sees another's; the TV and the
//     console show them growing on a wall, shuffled and nameless (`minigame.wall`)
//   - accounts and Undo: ownerUid / hostUid never leave the server; Undo is the host's
import type { DrawOff } from './drawoff';
import { arenaView } from './minigames/runtime';
import { wallOrder, wallSlot } from './party';
import type { PartyGame } from './party';
import { config } from './settings';
import { seriesView } from './series';
import { duelStakes } from './stakes';
import { tieView } from './tiegame';
import { unwrapView } from './pledge';
import type { Game, PlayerId } from './types';

export type Viewer = { kind: 'host' } | { kind: 'tv' } | { kind: 'phone'; pid: PlayerId };

const SEALED_PHASES = new Set(['bidding', 'endgame_bidding']);
export const HIDDEN_DRAWING = 'data:,';

/** The duelist an in-app game's ending is announcing as the duel's winner right now, if any. */
export function announcedWinner(game: Game): PlayerId | null {
  const t = game.currentTurn;
  if (!t || t.lab || !t.challengerId || !t.defenderId) return null;
  const duelist = (id: PlayerId | undefined | null) => (id && (id === t.challengerId || id === t.defenderId) ? id : null);
  const a = game.arena;
  if (a) {
    if (t.phase !== 'minigame_arena' || a.practice || a.endedAt == null || a.result?.status !== 'resolved') return null;
    if (t.duelSeries && !seriesView(game)?.over) return null;          // a round of a series: the duel is not won yet
    const w = a.result.duel?.winningDuelistId;
    return w && a.duelists?.includes(w) ? duelist(w) : null;
  }
  const mg = game.minigame;
  if (!mg || !('type' in mg)) return null;
  if (mg.type === 'draw_off') return t.phase === 'minigame_draw_off' && mg.phase === 'results' ? duelist(mg.winners?.[0]) : null;
  const party = mg as PartyGame;
  return t.phase === 'minigame_party' && party.minigameGoal === 'duel' && party.phase === 'results' ? duelist(party.results?.winners?.[0]) : null;
}

export function projectGame(game: Game, viewer: Viewer, now = Date.now()): Game {
  const g: Game = JSON.parse(JSON.stringify(game));
  const me = viewer.kind === 'phone' ? viewer.pid : null;
  delete g.hostUid;
  // the door: the host sees who is waiting; a phone only itself; the shared screen nobody
  if (g.knocks && viewer.kind !== 'host') { const mine = me ? g.knocks[me] : null; if (mine) g.knocks = { [me!]: mine }; else delete g.knocks; }
  if (viewer.kind !== 'host') delete g.undo;
  for (const p of Object.values(g.undo?.players || {})) delete p.ownerUid;

  const hideChips = !config(g.settings).publicChips && g.phase !== 'ended' && viewer.kind !== 'host';
  for (const [id, p] of Object.entries(g.players || {})) {
    delete p.ownerUid;
    if (hideChips && id !== me) delete (p as { chips?: number }).chips;
  }

  // gifts entered beforehand (core/pledge.ts): a gift not yet opened is its giver's own business (the others, the
  // shared screen and the console only see that it is in); who opens whose is nobody's; who gave what waits for the end
  if (g.pledges) for (const id of Object.keys(g.pledges)) if (id !== me) g.pledges[id] = { in: true };
  delete g.pledgeFor;
  if (g.phase !== 'ended') delete g.givers;
  // the gift being unwrapped: every screen gets its name and photo, and not whose it is
  if (g.currentTurn?.phase === 'unwrapping') g.currentTurn.unwrap = unwrapView(game) ?? {};

  const t = g.currentTurn;
  if (t?.bids && SEALED_PHASES.has(t.phase) && !(viewer.kind === 'host' && t.hostPeeked)) {
    for (const [id, b] of Object.entries(t.bids)) {
      if (id !== me) t.bids[id] = { amount: 0, sealed: true, ...(b.submittedAt != null ? { submittedAt: b.submittedAt } : {}) };
    }
  }

  if (g.arena) {
    g.arenaView = arenaView(g.arena, viewer, now); delete g.arena;
    const series = game.currentTurn?.phase === 'minigame_arena' ? seriesView(game) : null;
    if (series) g.arenaView.series = series;
    const tie = tieView(game);
    if (tie) g.arenaView.tie = tie;
    // a short team's bot: the shared screen and the phones draw it like a player while the game is on (the console
    // lists who is at the table, and it is not)
    const bot = game.arena?.fill?.bot;
    if (bot && viewer.kind !== 'host') (g.players ||= {})[bot.id] = { name: bot.name, chips: 0, isBot: true, fillIn: true, connected: true };
  }   // a game's secrets stay with it

  // an in-app game has named the duel's winner: its ending says what they take too (the room knows every
  // chip, so it works that out here, from the same resolveDuel that then settles it). Never for a practice
  // round or the Game Lab: they hand nothing off, so they promise nothing.
  const winner = announcedWinner(game);
  if (winner) {
    const stakes = duelStakes(game, winner, now);
    if (stakes && g.arenaView) g.arenaView.stakes = stakes;
    else if (stakes && g.minigame) g.minigame.stakes = stakes;
  }

  const mg = g.minigame;
  const drawing = mg && 'type' in mg && ((mg.type === 'sketch_off' && mg.phase === 'playing')
    || (mg.type === 'draw_off' && (mg.phase === 'prompt_reveal' || mg.phase === 'drawing' || mg.phase === 'photo')));
  // Sketch-Off: the TV and the console get the drawings as they grow, shuffled and without names
  // (Kevin, 2026-11-18: fun to watch); phones get nobody's but their own.
  if (mg && 'type' in mg && mg.type === 'sketch_off') {
    const party = mg as PartyGame;
    if (party.phase === 'playing' && viewer.kind !== 'phone') {
      const wall: NonNullable<PartyGame['wall']> = {};
      wallOrder(party).forEach((id, i) => {
        const img = party.submissions?.[id] || party.live?.[id];
        if (img) wall[wallSlot(i)] = { img, ...(party.submissions?.[id] ? { done: true } : {}) };
      });
      party.wall = wall;
    }
    delete party.live;
  }
  // AI Art Critic: the room watches both drawings grow on the shared screen and the console (Kevin, 2026-12-21: more
  // fun that way); a phone gets nobody's drawing but its own, as before
  const room = viewer.kind !== 'phone' && mg && 'type' in mg && mg.type === 'draw_off';
  if (mg && 'type' in mg && mg.type === 'draw_off' && !room) delete (mg as DrawOff).live;
  // what went wrong with the critic is the host's business: the other screens only say it is away
  if (mg && 'type' in mg && mg.type === 'draw_off' && viewer.kind !== 'host') delete (mg as DrawOff).trouble;
  if (mg && 'type' in mg && mg.type === 'draw_off' && !room) delete (mg as DrawOff).voice;   // (the shared screen plays it)
  if (drawing && mg.submissions && !room) {
    for (const id of Object.keys(mg.submissions)) if (id !== me) mg.submissions[id] = HIDDEN_DRAWING;
  }
  return g;
}
