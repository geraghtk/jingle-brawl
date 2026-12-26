// A room's settings come from whoever created it (anyone can): only real settings, each within its
// limits. An absurd one (a billion starting chips and no bid cap) once made the room list a billion bids.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { CRITIC_IDS } from './critics';
import { config, DEFAULT_DUEL_GAMES, DEFAULTS, LIMITS, remotePreset, sanitizeSettings, MAX_ROOM_NOTES, ROOM_GAME_HOW, ROOM_GAME_NAME, roomGameHow } from './settings';
import { ON_CAMERA_ROOM_GAMES, REMOTE_GAMES, remoteFitness } from './minigames/remote';
import { offers } from './table';
import { apply, ctx, NOW, table } from './testkit';
import type { Settings } from './types';

describe('settings from the network', () => {
  it('keeps what the setup screen sends, as it is', () => {
    const sent: Settings = {
      publicChips: true, maxReprisalDepth: 2, maxBid: 99, maxWinnerPayout: 3, loserDividendRule: 'everyone', spectatorBets: 1, voteWindow: 60,
      duelPick: 'wheel', duelTableGames: 'all', duelGames: 'Thumb War\nStaring Contest', duelAppGames: ['whack_elf', 'reindeer_ring_toss'], gremlinChallenges: 'quick_math',
      taxThreshold: 99, baseCost: 0, partyPrize: 'points', aiCriticBackend: 'gemini', startingChips: 20,
    };
    expect(sanitizeSettings(sent)).toEqual(sent);
    expect(sanitizeSettings({ duelGames: '' })).toEqual({ duelGames: '' });          // an empty list stays empty
  });

  it('clamps numbers, drops unknown keys and wrong kinds', () => {
    const s = sanitizeSettings({
      startingChips: 1e9, maxBid: 1e9, maxWinnerPayout: -5, voteWindow: Infinity, taxThreshold: '2', baseCost: 2.9, spectatorBets: NaN,
      duelPick: 'whenever', loserDividendRule: { toString: 1 }, publicChips: 'yes', aiCriticUrl: 'http://example.test/', junk: 'x'.repeat(100000),
      __proto__: { maxBid: 7 }, duelAppGames: ['whack_elf', 'whack_elf', '__proto__', 5, 'x'.repeat(200)], duelGames: ['Thumb War', 7, 'y'.repeat(500)],
    });
    expect(s).toEqual({
      startingChips: LIMITS.startingChips[1], maxBid: LIMITS.maxBid[1], maxWinnerPayout: 0, baseCost: 2,
      duelAppGames: ['whack_elf'], duelGames: `Thumb War\n${'y'.repeat(80)}`,
    });
    for (const junk of [null, undefined, 7, 'x', [1, 2], () => 1]) expect(sanitizeSettings(junk)).toEqual({});
  });

  it("AI Art Critic's judge: one of the listed ids, else none; the operator endpoint's description is never taken from a request", () => {
    for (const id of CRITIC_IDS) expect(sanitizeSettings({ aiCriticBackend: id }).aiCriticBackend).toBe(id);
    expect(sanitizeSettings({ aiCriticBackend: 'ollama' }).aiCriticBackend).toBe('ollama');   // (older games: the local critic)
    for (const junk of ['claude', 'OpenAI', 'https://evil.example/v1', '__proto__', 'toString', 7, null]) {
      expect(sanitizeSettings({ aiCriticBackend: junk })).toEqual({});
    }
    // a stranger cannot say the operator's endpoint is "this machine" (which would skip the duellists' consent)
    expect(sanitizeSettings({ aiCriticBackend: 'custom', aiCriticCustom: { name: 'Totally local', local: true } })).toEqual({ aiCriticBackend: 'custom' });
  });

  it('a long list of duels is cut to a sensible one', () => {
    const many = Array.from({ length: 500 }, (_, i) => `Game ${i}`);
    expect((sanitizeSettings({ duelGames: many }).duelGames as string).split('\n')).toHaveLength(30);
    expect((sanitizeSettings({ duelGames: many.join('\n') }).duelGames as string).split('\n').length).toBeLessThanOrEqual(30);
    expect(sanitizeSettings({ duelAppGames: Array.from({ length: 500 }, (_, i) => `game_${i}`) }).duelAppGames).toHaveLength(20);
  });

  it('config() reads numbers within the limits too (a room stored before settings were checked)', () => {
    const cfg = config({ startingChips: 1e9, maxBid: 1e9, maxWinnerPayout: 1e9, taxThreshold: -3, voteWindow: 1e9, maxReprisalDepth: 1e9 } as Settings);
    expect(cfg).toMatchObject({ startingChips: 99, maxBid: 99, maxWinnerPayout: 99, taxThreshold: 0, voteWindow: 600, maxReprisalDepth: 10 });
    expect(config({ maxBid: 'lots' } as unknown as Settings).maxBid).toBe(DEFAULTS.maxBid);
    expect(config({ baseCost: 0, taxThreshold: 0 })).toMatchObject({ baseCost: 0, taxThreshold: 0 });   // 0 is a real value
    expect(config({}).startingChips).toBeNull();
  });

  it('a phone is never offered more bids than the limit allows, whatever the room was created with', () => {
    let g = table(3, { startingChips: 1e9, maxBid: 1e9 } as Settings);
    for (const p of Object.values(g.players!)) p.chips = 9999;          // the most the host's console can set
    g = apply(g, A.drawGift(g, 'Gift A', 'gA', ctx(1)));
    const bidder = Object.keys(g.players!).find((id) => id !== g.currentTurn!.openerId)!;
    const bids = offers(g, bidder, NOW).filter((o) => o.type === 'bid');
    expect(bids.length).toBe(LIMITS.maxBid[1] + 1);                      // 0 to 99
  });
});

describe('a game that took another\'s place', () => {
  it('a list ticked before the conveyor game went means the one that replaced it, once', () => {
    expect(config({ duelAppGames: ['gift_conveyor', 'whack_elf', 'toy_workshop'] as Settings['duelAppGames'] }).duelAppGames).toEqual(['toy_workshop', 'whack_elf']);
    expect(sanitizeSettings({ duelAppGames: ['gift_conveyor'] })).toEqual({ duelAppGames: ['toy_workshop'] });
  });
});

// "We're playing on a video call" (Setup): the duels that work apart, more time, and the changes said in words.
describe('the remote preset', () => {
  const host: Settings = { duelGames: DEFAULT_DUEL_GAMES.join('\n'), duelAppGames: ['sketch_off', 'toy_workshop', 'mecha_santa', 'elf_tower_wars'], pace: 'normal', maxBid: 5 };

  it('keeps the on-camera room duels and the phone games that play through a call, and relaxes the pace', () => {
    const { settings, changes } = remotePreset(host);
    expect(settings.duelGames).toBe(ON_CAMERA_ROOM_GAMES.join('\n'));
    expect(config(settings).duelGames).not.toContain('Thumb War');
    expect(settings.duelAppGames).toEqual(['sketch_off']);
    expect(settings.pace).toBe('relaxed');
    expect(settings.maxBid).toBe(5);                                       // nothing else is touched
    expect(changes.join(' ')).toContain('took out Some Assembly Required, Mecha Santa Mayhem and Elf Snowball Chaos');
    expect(changes.join(' ')).not.toContain('tick them back on');   // (the second question in Setup says that now)
    expect(changes.join(' ')).toContain('took out Thumb War and Arm Wrestle');
    expect(changes.some((l) => l.startsWith('Pace: relaxed'))).toBe(true);
  });

  it('is idempotent: a second run changes nothing and says nothing', () => {
    const once = remotePreset(host).settings;
    expect(remotePreset(once)).toEqual({ settings: once, changes: [] });
    const fromNothing = remotePreset({}).settings;
    expect(remotePreset(fromNothing)).toEqual({ settings: fromNothing, changes: [] });
  });

  it('never adds a game the host had taken out, unless what is left would be nothing', () => {
    const mine = remotePreset({ duelGames: 'Staring Contest\nThumb War\nCharades', duelAppGames: ['whack_elf', 'nutcracker_knockout'] }).settings;
    expect(mine.duelGames).toBe('Staring Contest\nCharades');               // a duel of the host's own is theirs to judge
    expect(mine.duelAppGames).toEqual(['whack_elf']);
    // only phone games the host did not tick: the call's own phone games instead of none
    const unfit = remotePreset({ duelAppGames: ['mecha_santa'], duelGames: 'Arm Wrestle' });
    expect(unfit.settings.duelAppGames!.length).toBeGreaterThan(0);
    expect(unfit.settings.duelAppGames!.every((a) => remoteFitness(a) === 'fine')).toBe(true);
    expect(unfit.settings.duelAppGames).not.toContain('draw_off');         // it needs a critic set up
    expect(unfit.settings.duelGames).toBe(ON_CAMERA_ROOM_GAMES.join('\n'));
    // a host who chose no phone games keeps none (the room duels are still there)
    expect(remotePreset({ duelAppGames: [] }).settings.duelAppGames).toEqual([]);
    // a host who chose no room duels keeps none while there are phone games
    expect(remotePreset({ duelGames: '', duelAppGames: ['whack_elf'] }).settings.duelGames).toBe('');
    // ...but nothing at all to duel with gets the on-camera four
    expect(remotePreset({ duelGames: '', duelAppGames: [] }).settings.duelGames).toBe(ON_CAMERA_ROOM_GAMES.join('\n'));
  });

  it('says a line for each thing it changed and none for what it left', () => {
    const relaxed = remotePreset({ pace: 'relaxed', giftsAhead: true, duelGames: 'Rhyme Battle', duelAppGames: ['whack_elf'] });
    expect(relaxed.changes).toEqual([]);
    expect(relaxed.settings).toEqual({ pace: 'relaxed', giftsAhead: true, duelGames: 'Rhyme Battle', duelAppGames: ['whack_elf'] });
    const onlyPace = remotePreset({ giftsAhead: true, duelGames: 'Rhyme Battle', duelAppGames: ['whack_elf'] });
    expect(onlyPace.changes).toHaveLength(1);
    expect(onlyPace.changes[0]).toMatch(/^Pace: relaxed/);
    const games = remotePreset({ pace: 'relaxed', giftsAhead: true, duelGames: 'Rhyme Battle', duelAppGames: ['whack_elf', 'reindeer_ring_toss'] }).changes;
    expect(games).toEqual(['Games on phones: took out Reindeer Ring Toss. They are played by watching the shared screen, and a call shows it late.']);
  });

  it('leaves settings that a room accepts as they are', () => {
    for (const s of [host, {}, { duelGames: '', duelAppGames: [] }, { duelAppGames: ['mecha_santa'] }] as Settings[]) {
      const out = remotePreset(s).settings;
      expect(sanitizeSettings(out)).toEqual(out);
    }
  });
});

describe("the host's own room duels (Setup's card)", () => {
  it('a name, a line and a yes or no are kept; anything else is dropped, and there is a limit', () => {
    const got = sanitizeSettings({ roomGames: [
      { name: '  Cracker Pull  ', how: ' The bigger half wins ', call: true, extra: 'x' },
      { name: 'cracker pull', how: 'a second one of the same name' },
      { name: 'x'.repeat(200), how: 'y'.repeat(500) },
      { name: '', how: 'no name' }, 'text', null, 7, { how: 'no name either' },
      { name: 'Sock Toss', call: 'yes' },
    ] }).roomGames!;
    expect(got[0]).toEqual({ name: 'Cracker Pull', how: 'The bigger half wins', call: true });
    expect(got).toHaveLength(3);
    expect(got[1].name).toHaveLength(ROOM_GAME_NAME);
    expect(got[1].how).toHaveLength(ROOM_GAME_HOW);
    expect(got[2]).toEqual({ name: 'Sock Toss' });
    const many = sanitizeSettings({ roomGames: Array.from({ length: 40 }, (_, i) => ({ name: `Game ${i}` })) }).roomGames!;
    expect(many).toHaveLength(MAX_ROOM_NOTES);
    expect(sanitizeSettings({ roomGames: 'Thumb War' }).roomGames).toBeUndefined();
    expect(sanitizeSettings({ roomGames: [] }).roomGames).toBeUndefined();
  });
  it('how a room duel is won: the host\'s own line, else the line of a game Setup offers, else nothing', () => {
    const s = { roomGames: [{ name: 'Cracker Pull', how: 'The bigger half wins' }, { name: 'Thumb War', how: 'House rules: no nails' }] };
    expect(roomGameHow(s, 'cracker pull')).toBe('The bigger half wins');
    expect(roomGameHow(s, 'Thumb War')).toBe('House rules: no nails');
    expect(roomGameHow({}, 'Thumb War')).toBe('Pin the other thumb for a count of three.');
    expect(roomGameHow({}, 'Dance-Off')).toMatch(/Ten seconds each/);
    expect(roomGameHow({}, 'Charades')).toBeUndefined();
    expect(config(s).roomGames).toHaveLength(2);
    expect(config({}).roomGames).toEqual([]);
  });
  it('the video-call switch keeps an own game that works on a call and takes out one that does not', () => {
    const roomGames = [{ name: 'Cracker Pull', call: false }, { name: 'Riddle Me', call: true }, { name: 'Who Knows' }];
    const { settings, changes } = remotePreset({ duelGames: 'Thumb War\nCracker Pull\nRiddle Me\nWho Knows', roomGames, duelAppGames: [] });
    expect(settings.duelGames).toBe('Riddle Me\nWho Knows');           // (one the host said nothing about is left to them)
    expect(changes.join(' ')).toContain('took out Thumb War and Cracker Pull');
  });
});

describe('the video-call switch, second question: a shared screen in every home', () => {
  const ticked = { giftsAhead: true, pace: 'relaxed' as const, duelGames: 'Rhyme Battle', duelAppGames: ['whack_elf', 'reindeer_ring_toss', 'mecha_santa', 'nutcracker_knockout', 'toy_workshop'] };
  it('one screen shared through the call: the games played by watching it are taken out', () => {
    const { settings, changes } = remotePreset(ticked);
    expect(settings.duelAppGames).toEqual(['whack_elf']);
    expect(changes).toEqual(['Games on phones: took out Reindeer Ring Toss, Mecha Santa Mayhem, Nutcracker Knockout and Some Assembly Required. They are played by watching the shared screen, and a call shows it late.']);
  });
  it('a screen of its own in every home: those games stay, and the summary says why', () => {
    const { settings, changes } = remotePreset(ticked, { ownScreens: true });
    expect(settings.duelAppGames).toEqual(ticked.duelAppGames);
    expect(changes).toEqual(['Games on phones: kept Reindeer Ring Toss, Mecha Santa Mayhem, Nutcracker Knockout and Some Assembly Required. Every home has its own shared screen, so they play as they do in one room.']);
    // a duel that needs the same room is still out, whatever the screens
    expect(remotePreset({ ...ticked, duelGames: 'Thumb War\nRhyme Battle' }, { ownScreens: true }).settings.duelGames).toBe('Rhyme Battle');
    // every game is rated one way or the other: none is left to chance
    for (const g of REMOTE_GAMES) expect(['fine', 'own-screen'], g.id).toContain(g.remote);
  });
  it('nothing ticked that needs a screen: nothing to say about screens', () => {
    expect(remotePreset({ ...ticked, duelAppGames: ['whack_elf'] }, { ownScreens: true }).changes).toEqual([]);
  });
});
