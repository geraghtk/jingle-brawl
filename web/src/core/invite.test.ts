// The invitation to a game made ahead (core/invite.ts): the catalogue, the guests' tags and the poll, and the host
// changing the games before the start.
import { describe, expect, it } from 'vitest';
import { catalogue, hideOnInvite, inviteView, like, likesOf, MAX_LIKES, pollOf, roomKey, setGames } from './invite';
import { parseIntent } from './intents';
import { projectGame } from './projection';
import { config } from './settings';
import { HOST, isOffered, perform } from './table';
import { apply, ctx, NOW, table } from './testkit';
import type { Game, Settings } from './types';

const lobby = (n = 3, settings: Settings = {}): Game => ({ ...table(n, { duelAppGames: ['whack_elf', 'mecha_santa'], duelGames: 'Thumb War\nMy Game', roomGames: [{ name: 'My Game', how: 'First to laugh loses.' }], ...settings }), phase: 'lobby' });
const keys = (g: Game, host = false) => catalogue(g, host).map((x) => x.key);

describe('the catalogue', () => {
  it('lists every game on phones and every duel in the room, ticked or not, the host\'s own among them', () => {
    const c = catalogue(lobby());
    expect(c.filter((g) => g.kind === 'app').length).toBeGreaterThanOrEqual(9);
    expect(c.find((g) => g.key === 'whack_elf')).toMatchObject({ kind: 'app', label: 'Whack-an-Elf', on: true });
    expect(c.find((g) => g.key === 'nutcracker_knockout')).toMatchObject({ on: false });
    expect(c.find((g) => g.key === roomKey('Thumb War'))).toMatchObject({ kind: 'room', on: true });
    expect(c.find((g) => g.key === roomKey('My Game'))).toMatchObject({ on: true, line: 'First to laugh loses.' });
    expect(c.find((g) => g.key === roomKey('Cup Stack'))).toMatchObject({ on: false });
    for (const g of c) expect(g.line.length, g.label).toBeGreaterThan(0);
    for (const g of c.filter((x) => x.kind === 'app')) expect(g.line, g.label).toMatch(/[.!?]$/);
  });
  it('AI Art Critic is on offer only where a judge was chosen (or it is already in)', () => {
    expect(keys(lobby())).not.toContain('draw_off');
    expect(keys(lobby(3, { aiCriticBackend: 'openai' }))).toContain('draw_off');
    expect(keys(lobby(3, { duelAppGames: ['draw_off'] }))).toContain('draw_off');
  });
  it('a game played apart offers only what works apart, plus whatever the host ticked', () => {
    const apart = keys(lobby(3, { giftsAhead: true, duelAppGames: ['whack_elf', 'mecha_santa'], duelGames: 'Thumb War' }));
    expect(apart).toContain('whack_elf');
    expect(apart).toContain('mecha_santa');                    // (ticked, so it is in the game anyway)
    expect(apart).not.toContain('elf_tower_wars');             // (played by watching the shared screen)
    expect(apart).toContain(roomKey('Thumb War'));             // (ticked)
    expect(apart).not.toContain(roomKey('Antler Ring Toss'));  // (needs one room)
    expect(apart).toContain(roomKey('Staring Contest'));
  });
  it('a classic exchange with no duels has nothing to offer', () => {
    expect(catalogue(lobby(3, { style: 'classic' }))).toEqual([]);
    expect(catalogue(lobby(3, { style: 'classic_duels' })).length).toBeGreaterThan(10);
  });
  it('the host takes a game off the invitation: guests no longer see it, it stays in the game', () => {
    let g = lobby();
    g = apply(g, hideOnInvite(g, 'whack_elf', true));
    expect(keys(g)).not.toContain('whack_elf');
    expect(catalogue(g, true).find((x) => x.key === 'whack_elf')).toMatchObject({ off: true, on: true });
    expect(config(g.settings).duelAppGames).toContain('whack_elf');
    g = apply(g, hideOnInvite(g, 'whack_elf', false));
    expect(keys(g)).toContain('whack_elf');
    expect(hideOnInvite(g, 'no_such_game', true).error).toBeTruthy();
  });
});

describe('tags and the poll', () => {
  it('a seated guest tags and untags; the poll counts guests, not taps', () => {
    let g = lobby();
    g = apply(g, like(g, 'p1', 'whack_elf', true));
    g = apply(g, like(g, 'p1', 'whack_elf', true));               // (twice is once)
    g = apply(g, like(g, 'p2', 'whack_elf', true));
    g = apply(g, like(g, 'p2', roomKey('Thumb War'), true));
    expect(pollOf(g)).toEqual({ whack_elf: 2, [roomKey('Thumb War')]: 1 });
    g = apply(g, like(g, 'p1', 'whack_elf', false));
    expect(pollOf(g)).toEqual({ whack_elf: 1, [roomKey('Thumb War')]: 1 });
    expect(likesOf(g, 'p1')).toEqual([]);
  });
  it('only a seated guest, only in the lobby, only a game on the invitation, and only so many', () => {
    let g = lobby();
    expect(like(g, 'stranger', 'whack_elf', true).error).toBeTruthy();
    expect(like(g, 'p1', 'no_such_game', true).error).toBeTruthy();
    expect(like({ ...g, phase: 'main' }, 'p1', 'whack_elf', true).error).toBeTruthy();
    const some = keys(g).slice(0, MAX_LIKES + 1);
    for (const k of some.slice(0, MAX_LIKES)) g = apply(g, like(g, 'p1', k, true));
    expect(like(g, 'p1', some[MAX_LIKES], true).error).toMatch(/up to/);
    const hidden = apply(lobby(), hideOnInvite(lobby(), 'whack_elf', true));
    expect(like(hidden, 'p1', 'whack_elf', true).error).toBeTruthy();
  });
  it('a guest who left is not counted', () => {
    let g = lobby();
    g = apply(g, like(g, 'p1', 'whack_elf', true));
    expect(pollOf({ ...g, players: { p2: g.players!.p2 } })).toEqual({});
  });
  it('every screen gets the counts; only the host sees who, and a phone keeps its own tags', () => {
    let g = lobby();
    g = apply(g, like(g, 'p1', 'whack_elf', true));
    g = apply(g, like(g, 'p2', 'mecha_santa', true));
    const phone = projectGame(g, { kind: 'phone', pid: 'p1' }, NOW), tv = projectGame(g, { kind: 'tv' }, NOW), host = projectGame(g, { kind: 'host' }, NOW);
    expect(phone.poll).toEqual({ whack_elf: 1, mecha_santa: 1 });
    expect(phone.likes).toEqual({ p1: ['whack_elf'] });
    expect(tv.likes).toBeUndefined();
    expect(tv.poll).toEqual(phone.poll);
    expect(Object.keys(host.likes!)).toEqual(['p1', 'p2']);
  });
  it('before a guest has a seat they are shown the games and the counts, and nothing about who', () => {
    let g = lobby();
    g = apply(g, like(g, 'p1', 'whack_elf', true));
    const v = inviteView(g);
    expect(v.guests).toBe(3);
    expect(v.games.find((x) => x.key === 'whack_elf')).toMatchObject({ label: 'Whack-an-Elf', likes: 1 });
    expect(JSON.stringify(v)).not.toMatch(/"p1"|P1/);
    expect(v.games.some((x) => 'on' in x)).toBe(false);          // (not which games the host has ticked)
  });
});

describe('the host changes the games', () => {
  it('sets the phone games and the room duels, in the lobby; a tick the catalogue does not have is refused', () => {
    let g = lobby();
    g = apply(g, setGames(g, ['nutcracker_knockout'], ['Thumb War', 'cup stack']));
    expect(config(g.settings).duelAppGames).toEqual(['nutcracker_knockout']);
    expect(config(g.settings).duelGames).toEqual(['Thumb War', 'Cup Stack']);   // (named as the catalogue names it)
    expect(setGames(g, ['made_up'], []).error).toBeTruthy();
    expect(setGames(g, [], ['Made Up Game']).error).toBeTruthy();
    expect(setGames({ ...g, phase: 'main' }, ['whack_elf'], []).error).toBeTruthy();
  });
  it('no phone games stays no phone games (it does not fall back to all of them), and something must be left in', () => {
    let g = lobby();
    g = apply(g, setGames(g, [], ['Thumb War']));
    expect(config(g.settings).duelAppGames).toEqual([]);
    expect(config(g.settings).duelAppsGiven).toBe(true);
    expect(setGames(lobby(3, { duelPick: 'defender' }), [], []).error).toMatch(/at least one/);
  });
  it('the buttons: a guest tags, only the host sets the games or hides one; the wire takes lists, empty too', () => {
    const g = lobby();
    expect(isOffered(g, 'p1', { type: 'like', game: 'whack_elf', on: true }, NOW)).toBe(true);
    expect(isOffered(g, HOST, { type: 'like', game: 'whack_elf', on: true }, NOW)).toBe(false);
    expect(isOffered(g, 'p1', { type: 'set_games', apps: [], room: [] }, NOW)).toBe(false);
    expect(apply(g, perform(g, HOST, { type: 'set_games', apps: ['whack_elf'], room: [] }, ctx())).settings!.duelGames).toBe('');
    expect(parseIntent({ type: 'set_games', apps: [], room: ['Thumb War'] })).toHaveProperty('type');
    expect(parseIntent({ type: 'set_games', apps: [7], room: [] })).toHaveProperty('error');
    expect(parseIntent({ type: 'like', game: 'whack_elf', on: true })).toHaveProperty('type');
    expect(parseIntent({ type: 'like', game: 'whack_elf' })).toHaveProperty('error');
  });
});
