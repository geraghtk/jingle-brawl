// A video-call night: gifts are entered in the lobby, dealt so nobody opens their own, unwrapped on screen when a
// name is drawn, and who gave what stays secret from every screen until the night has ended.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { hostAuto } from './hostauto';
import { parseIntent } from './intents';
import { clipWords, dealPledges, finishUnwrap, isPhoto, missingPledges, PHOTO_MAX, PLEDGE_ABOUT_MAX, pledgeGift, pledgeToOpen, sendList, UNWRAP_MS } from './pledge';
import { projectGame } from './projection';
import { rng } from './rng';
import { remotePreset } from './settings';
import { HOST, offers, perform } from './table';
import { apply, NOW } from './testkit';
import { Tx } from './tx';
import type { Game, Settings } from './types';

const PHOTO = `data:image/jpeg;base64,${'A'.repeat(400)}`;
const ctx = (seed = 3, now = NOW) => ({ now, rng: rng(seed) });

/** A lobby of `n` people on a night of gifts entered beforehand. */
function lobby(n: number, settings: Settings = {}): Game {
  let g: Game = { phase: 'lobby', settings: { giftsAhead: true, duelPick: 'off', autoDraw: false, readyCheck: false, practiceRound: false, ...settings } };
  for (let i = 1; i <= n; i++) g = apply(g, A.joinPlayer(g, { playerId: `p${i}`, name: `P${i}`, uid: null, now: NOW }));
  return g;
}
const pledged = (g: Game) => Object.keys(g.players!).reduce((acc, id) => apply(acc, pledgeGift(acc, id, `Gift of ${id}`, id === 'p1' ? PHOTO : undefined)), g);
const started = (n: number, seed = 3) => { const g = pledged(lobby(n)); return apply(g, A.startGame(g, rng(seed))); };

describe('entering a gift in the lobby', () => {
  it('a name and, if they like, a small photo; changed until the night starts; never on another night', () => {
    let g = lobby(3);
    expect(offers(g, 'p1', NOW)).toEqual([{ type: 'pledge_gift', name: '' }]);
    g = apply(g, perform(g, 'p1', { type: 'pledge_gift', name: '  Fuzzy <b>socks</b>  ', photo: PHOTO }, ctx()));
    expect(g.pledges!.p1).toEqual({ name: 'Fuzzy bsocks/b', photo: PHOTO });
    g = apply(g, perform(g, 'p1', { type: 'pledge_gift', name: 'A better gift' }, ctx()));
    expect(g.pledges!.p1).toEqual({ name: 'A better gift' });                      // (the new one replaces it, photo and all)
    expect(pledgeGift(g, 'p1', '   ', undefined).error).toBe('Name your gift');
    expect(pledgeGift(g, 'nobody', 'x', undefined).error).toBeTruthy();
    expect(perform(g, HOST, { type: 'pledge_gift', name: 'x' }, ctx()).error).toBeTruthy();   // the console cannot enter one for anybody
    const room = lobby(3, { giftsAhead: false });
    expect(offers(room, 'p1', NOW)).toEqual([]);
    expect(pledgeGift(room, 'p1', 'Socks', undefined).error).toBeTruthy();
  });
  it('a photo is a small JPEG and nothing else', () => {
    expect(isPhoto(PHOTO)).toBe(true);
    for (const bad of ['data:image/png;base64,AAAA', 'data:image/svg+xml;base64,AAAA', 'data:image/jpeg;base64,<script>', 'https://shop.example/pic.jpg', `data:image/jpeg;base64,${'A'.repeat(PHOTO_MAX)}`, 7, null]) {
      expect(isPhoto(bad), String(bad).slice(0, 40)).toBe(false);
    }
    expect(parseIntent({ type: 'pledge_gift', name: 'Socks', photo: PHOTO })).toMatchObject({ type: 'pledge_gift' });
    expect(parseIntent({ type: 'pledge_gift', name: 'Socks', photo: 'data:image/png;base64,AAAA' })).toHaveProperty('error');
    expect(parseIntent({ type: 'pledge_gift', name: 'Socks', photo: PHOTO, giver: 'p2' })).toHaveProperty('error');
    expect(pledgeGift(lobby(2), 'p1', 'Socks', 'data:text/html,hi').error).toBe('That picture could not be used');
  });
});

describe('starting the night', () => {
  it('waits for every person; a bot brings one of its own', () => {
    let g = lobby(3, { fullBots: true })   // (a server that keeps its bots for the night);
    g = apply(g, pledgeGift(g, 'p1', 'Socks', undefined));
    expect(missingPledges(g)).toEqual(['p2', 'p3']);
    expect(A.startGame(g, rng(1)).error).toBe('Waiting for a gift from P2, P3');
    g.players!.p3.isBot = true;
    g = apply(g, pledgeGift(g, 'p2', 'A candle', undefined));
    expect(missingPledges(g)).toEqual([]);
    g = apply(g, A.startGame(g, rng(1)));
    expect(g.phase).toBe('main');
    expect(g.pledges!.p3.name).toBeTruthy();
    expect(pledgeGift(g, 'p1', 'Too late', undefined).error).toBe('The night has started');
  });
  it('everyone is dealt somebody else\'s gift, each gift once, at any table size', () => {
    for (let n = 2; n <= 30; n++) for (let seed = 1; seed <= 6; seed++) {
      const g = started(n, seed);
      const deal = g.pledgeFor!;
      expect(Object.keys(deal).sort(), `${n}/${seed}`).toEqual(Object.keys(g.players!).sort());
      expect(new Set(Object.values(deal)).size, `${n}/${seed}`).toBe(n);
      for (const [opener, giver] of Object.entries(deal)) expect(giver, `${n}/${seed}`).not.toBe(opener);
    }
  });
  it('a room night is untouched: no gifts asked for, no deal', () => {
    const g = lobby(3, { giftsAhead: false });
    const s = apply(g, A.startGame(g, rng(1)));
    expect(s.phase).toBe('main');
    expect(s.pledges ?? null).toBeNull();
    expect(s.pledgeFor ?? null).toBeNull();
  });
  it('the video-call switch turns it on, and says so', () => {
    const { settings, changes } = remotePreset({});
    expect(settings.giftsAhead).toBe(true);
    expect(changes.join(' ')).toContain('everyone enters theirs on their phone before the start');
    expect(remotePreset(settings).changes.join(' ')).not.toContain('Gifts:');
  });
});

describe('a name is drawn', () => {
  it('their dealt gift is unwrapped on every screen, then bidding opens by itself; nobody types anything', () => {
    let g = started(4);
    g = apply(g, A.drawPlayer(g, ctx(5)));
    const t = g.currentTurn!;
    const opener = t.openerId!, giver = g.pledgeFor![opener];
    expect(t).toMatchObject({ phase: 'unwrapping', unwrapAt: NOW, unwrap: { giver } });
    // while the box is still wrapped nothing says what it is: no gift is made, nobody holds one
    expect(g.gifts ?? {}).toEqual({});
    expect(g.players![opener].giftId).toBeUndefined();
    expect(g.pledges![giver].opened).toBeUndefined();
    expect(offers(g, opener, NOW)).toEqual([]);                                          // no "name your gift"
    // the room's own step, due when the unwrap has played
    const step = hostAuto(g).find((x) => x.key.startsWith('unwrap|'))!;
    expect(step.at).toBe(NOW + UNWRAP_MS);
    expect(finishUnwrap(g, 'gX', NOW + 100).error).toBe('Still unwrapping');
    g = apply(g, step.run(g, ctx(1, NOW + UNWRAP_MS)));
    const giftId = g.currentTurn!.giftId!;
    expect(g.currentTurn).toEqual({ phase: 'bidding', openerId: opener, activePlayerId: opener, giftId });
    expect(g.gifts![giftId]).toMatchObject({ name: `Gift of ${giver}`, ownerId: opener });
    expect(g.players![opener].giftId).toBe(giftId);
    expect(g.givers![giftId]).toBe(giver);
    expect(g.pledges![giver]).toEqual({ name: `Gift of ${giver}`, opened: true });       // (its photo moved to the gift)
    expect(finishUnwrap(g, 'gY', NOW + UNWRAP_MS).error).toBeTruthy();
  });
  it('the host can move on without waiting the unwrap out, and the host\'s own Draw needs no gift name', () => {
    let g = started(3);
    g = apply(g, perform(g, HOST, { type: 'draw' }, ctx(2)));
    expect(g.currentTurn!.phase).toBe('unwrapping');
    expect(offers(g, HOST, NOW)).toEqual([{ type: 'skip_unwrap' }]);
    g = apply(g, perform(g, HOST, { type: 'skip_unwrap' }, ctx(2)));
    expect(g.currentTurn!.phase).toBe('bidding');
  });
  it('a photo goes with the gift, once', () => {
    let g = started(2, 1);
    for (let i = 0; i < 2; i++) {
      g = apply(g, A.drawPlayer(g, ctx(i + 1, NOW + i)));
      g = apply(g, finishUnwrap(g, `gift_${Object.keys(g.gifts || {}).length}`, NOW, true));
      g = { ...g, currentTurn: null };
    }
    const fromP1 = Object.entries(g.givers!).find(([, giver]) => giver === 'p1')![0];
    expect(g.giftPhotos).toEqual({ [fromP1]: PHOTO });
    expect(JSON.stringify(g.pledges)).not.toContain('base64');
    expect(JSON.stringify(g.gifts)).not.toContain('base64');                             // (so the duel's undo copy stays small)
  });
  it('the whole table opens somebody else\'s; a giver who left is still opened; a late guest falls back to naming', () => {
    let g = started(5, 4);
    delete g.players!.p2;                                                                 // p2 left; their gift is still in the pile
    const opened: string[] = [];
    for (let i = 0; i < 4; i++) {
      g = apply(g, A.drawPlayer(g, ctx(i + 7, NOW + i)));
      const t = g.currentTurn!;
      expect(t.phase).toBe('unwrapping');
      expect(t.unwrap!.giver).not.toBe(t.openerId);
      opened.push(t.unwrap!.giver!);
      g = { ...apply(g, finishUnwrap(g, `gift_${Object.keys(g.gifts || {}).length}`, NOW, true)), currentTurn: null };
    }
    expect(new Set(opened).size).toBe(4);
    // someone who joined after the start, when one gift is left: it is theirs to open
    g.players!.late = { name: 'Late', chips: 10 };
    expect(pledgeToOpen(g, 'late')).toBeTruthy();
    g = apply(g, A.drawPlayer(g, ctx(1, NOW + 50 + Object.keys(g.gifts || {}).length)));
    g = { ...apply(g, finishUnwrap(g, `gift_${Object.keys(g.gifts || {}).length}`, NOW, true)), currentTurn: null };
    // and one more, with nothing left to unwrap: they say what they have, as in a room
    g.players!.later = { name: 'Later', chips: 10 };
    expect(pledgeToOpen(g, 'later')).toBeNull();
    g = apply(g, A.drawPlayer(g, ctx(1, NOW + 50 + Object.keys(g.gifts || {}).length)));
    expect(g.currentTurn).toMatchObject({ phase: 'naming', openerId: 'later' });
  });
});

describe('what each screen may see', () => {
  it('in the lobby: your own gift, and only that the others have one', () => {
    const g = pledged(lobby(3));
    const mine = projectGame(g, { kind: 'phone', pid: 'p1' }, NOW);
    expect(mine.pledges).toEqual({ p1: { name: 'Gift of p1', photo: PHOTO }, p2: { in: true }, p3: { in: true } });
    for (const viewer of [{ kind: 'tv' as const }, { kind: 'host' as const }, { kind: 'phone' as const, pid: 'p2' }]) {
      const v = projectGame(g, viewer, NOW);
      expect(JSON.stringify(v), viewer.kind).not.toContain('Gift of p1');
      expect(JSON.stringify(v), viewer.kind).not.toContain('base64');
      expect(v.pledges!.p1).toEqual({ in: true });
    }
  });
  it('during the night: nobody sees who is dealt whose, or who gave an opened gift (not even its giver\'s console)', () => {
    let g = started(4);
    g = apply(g, A.drawPlayer(g, ctx(5)));
    const giver = g.currentTurn!.unwrap!.giver!;
    const viewers = [{ kind: 'tv' as const }, { kind: 'host' as const }, ...Object.keys(g.players!).map((pid) => ({ kind: 'phone' as const, pid }))];
    // the unwrap: every screen gets the gift's name (and photo), and not whose it is
    for (const viewer of viewers) {
      const v = projectGame(g, viewer, NOW);
      expect(v.currentTurn!.unwrap, viewer.kind).toEqual({ name: `Gift of ${giver}`, ...(giver === 'p1' ? { photo: PHOTO } : {}) });
      expect(v.pledgeFor, viewer.kind).toBeUndefined();
      expect(v.givers, viewer.kind).toBeUndefined();
    }
    // and once it is on the table: the gift is for everyone, its giver for nobody
    g = apply(g, finishUnwrap(g, 'gOpen', NOW, true));
    for (const viewer of viewers) {
      const v = projectGame(g, viewer, NOW);
      expect(v.gifts!.gOpen.name, viewer.kind).toBe(`Gift of ${giver}`);
      expect(v.givers, viewer.kind).toBeUndefined();
      expect(v.pledgeFor, viewer.kind).toBeUndefined();
      expect(JSON.stringify(v.currentTurn), viewer.kind).not.toContain('giver');
    }
    if (giver === 'p1') expect(projectGame(g, { kind: 'tv' }, NOW).giftPhotos).toEqual({ gOpen: PHOTO });
  });
  it('at the end the givers are revealed, with who to send each gift to', () => {
    let g = started(3, 2);
    for (let i = 0; i < 3; i++) {
      g = apply(g, A.drawPlayer(g, ctx(i + 1, NOW + i)));
      g = { ...apply(g, finishUnwrap(g, `gift_${Object.keys(g.gifts || {}).length}`, NOW, true)), currentTurn: null };
    }
    expect(sendList(g)).toEqual([]);                                                      // not before the end
    g = apply(g, A.endGame(g));
    const v = projectGame(g, { kind: 'phone', pid: 'p1' }, NOW);
    expect(Object.keys(v.givers!)).toHaveLength(3);
    const list = sendList(v);
    expect(list).toHaveLength(3);
    for (const row of list) { expect(row.to).not.toBe(row.from); expect(row.gift).toBe(`Gift of ${row.from}`); }
  });
  it('playing again clears every gift of the last night', () => {
    let g = started(3);
    g = apply(g, A.drawPlayer(g, ctx(5)));
    g = apply(g, finishUnwrap(g, 'gLast', NOW, true));
    g = apply({ ...g, currentTurn: null }, A.endGame(g));
    g = apply(g, A.playAgain(g));
    for (const key of ['pledges', 'pledgeFor', 'giftPhotos', 'givers'] as const) expect(g[key] ?? null, key).toBeNull();
    expect(new Tx(g).plan().updates).toEqual({});
    void dealPledges;
  });
});

describe('a line about the gift', () => {
  it('is kept as one plain line, capped, and shown to everyone only at the unwrap', () => {
    let g = lobby(2);
    g = apply(g, perform(g, 'p1', { type: 'pledge_gift', name: 'Socks', about: `  Warm.\n <b>Loud</b>.  ${'x'.repeat(300)}` }, ctx()));
    expect(g.pledges!.p1.about).toMatch(/^Warm\. bLoud\/b\. x+$/);
    expect(g.pledges!.p1.about!.length).toBeLessThanOrEqual(PLEDGE_ABOUT_MAX);
    expect(JSON.stringify(projectGame(g, { kind: 'phone', pid: 'p2' }, NOW))).not.toContain('Warm.');
    g = apply(g, pledgeGift(g, 'p2', 'A candle', undefined));
    g = apply(g, A.startGame(g, rng(1)));
    g = apply(g, A.drawPlayer(g, ctx(1)));
    for (let seed = 2; g.currentTurn!.openerId !== 'p2'; seed++) { g = { ...g, currentTurn: null }; g = apply(g, A.drawPlayer(g, ctx(seed))); }
    expect(projectGame(g, { kind: 'tv' }, NOW).currentTurn!.unwrap).toMatchObject({ name: 'Socks', about: g.pledges!.p1.about });
    expect(parseIntent({ type: 'pledge_gift', name: 'Socks', about: 'x'.repeat(401) })).toHaveProperty('error');
  });
});

describe('a long title from a shop', () => {
  it('is cut at the end of a word, never mid-word, and loses any dangling punctuation', () => {
    expect(clipWords('SPECRAFT Adjustable Black Heavy-Duty Workbench', 40)).toBe('SPECRAFT Adjustable Black Heavy-Duty');
    expect(clipWords('Fuzzy  Socks,\n3 pairs', 40)).toBe('Fuzzy Socks, 3 pairs');
    expect(clipWords('Socks, mittens, and a very long scarf indeed', 15)).toBe('Socks, mittens');
    expect(clipWords('Supercalifragilisticexpialidocious', 10)).toBe('Supercalif');     // one word is all there is
    expect(clipWords('', 10)).toBe('');
  });
});
