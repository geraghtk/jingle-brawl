// @ts-check
// A video-call night: with "We're playing on a video call" on, every player enters their gift on their own phone
// in the lobby (a name, and a photo if they like), nobody else can see it, the night waits for all of them, and
// when a name is drawn the gift is unwrapped on every screen with nothing to type. Who gave what stays secret
// until the night is over, when each phone says where to send its gift.
const { test, expect } = require('@playwright/test');
const zlib = require('zlib');
const H = require('./helpers');

const NAMES = ['Alice', 'Bob', 'Charlie'];
const GIFTS = { Alice: 'Velvet Slippers', Bob: 'Chilli Jam', Charlie: 'A Tiny Cactus' };

/** A plain 64 x 64 picture, as a file a phone could pick (the page turns it into a small JPEG itself). */
function png(r, g, b) {
  const crc = (buf) => { let c, n = ~0; for (const x of buf) { c = (n ^ x) & 0xff; for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0xedb88320 : c >>> 1; n = (n >>> 8) ^ c; } return (~n) >>> 0; };
  const chunk = (type, data) => { const len = Buffer.alloc(4); len.writeUInt32BE(data.length); const body = Buffer.concat([Buffer.from(type), data]); const sum = Buffer.alloc(4); sum.writeUInt32BE(crc(body)); return Buffer.concat([len, body, sum]); };
  const head = Buffer.alloc(13); head.writeUInt32BE(64, 0); head.writeUInt32BE(64, 4); head[8] = 8; head[9] = 2;
  const row = Buffer.concat([Buffer.from([0]), Buffer.alloc(64 * 3, 0).map((_, i) => [r, g, b][i % 3])]);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', zlib.deflateSync(Buffer.concat(Array(64).fill(row)))), chunk('IEND', Buffer.alloc(0))]);
}

test('gifts are entered in the lobby, kept from every other screen, unwrapped on screen when drawn, and the givers are told at the end', async ({ browser }) => {
  test.setTimeout(240000);
  const shot = async (page, name) => { if (process.env.SHOT_DIR) { await page.waitForTimeout(700); await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); } };
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, { remote: 'on', 'duel-pick': 'off', 'auto-draw': 'off' });
  const { tv, ctx: tvCtx, errors: tvErrors } = await H.openTv(browser, roomCode);
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, roomCode, NAMES);
  try {
    expect((await H.dbGet(roomCode, 'settings')).giftsAhead).toBe(true);
    const p = await H.playersByName(roomCode);

    // the lobby: every phone has the card, and the night will not start without the gifts
    for (const n of NAMES) await expect(pages[n].getByTestId('pledge-card')).toBeVisible();
    await expect(host.locator('#btn-start-game')).toBeDisabled();
    await expect(host.locator('#lobby-start-hint')).toContainText('Waiting for a gift from Alice, Bob, Charlie');
    await expect(tv.getByTestId(`tv-pledge-${p.Alice.id}`)).toHaveText('No gift yet');
    await shot(pages.Alice, 'gifts-lobby-phone-empty');

    // Alice: a name and a photo
    await pages.Alice.getByTestId('pledge-name').fill(GIFTS.Alice);
    await pages.Alice.getByTestId('pledge-file').setInputFiles({ name: 'slippers.png', mimeType: 'image/png', buffer: png(200, 30, 90) });
    await expect(pages.Alice.getByTestId('pledge-photo')).toBeVisible();
    await pages.Alice.getByTestId('pledge-save').click();
    await expect(pages.Alice.getByTestId('pledge-saved')).toBeVisible();
    const stored = await H.dbGet(roomCode, `pledges/${p.Alice.id}`);
    expect(stored.name).toBe(GIFTS.Alice);
    expect(stored.photo).toMatch(/^data:image\/jpeg;base64,/);                    // shrunk to a JPEG on the phone
    expect(stored.photo.length).toBeLessThan(90000);
    await shot(pages.Alice, 'gifts-lobby-phone-saved');

    // nobody else can read it: the others, the shared screen and the console only see that it is in
    await expect(pages.Bob.getByTestId(`lineup-chip-${p.Alice.id}`)).toHaveText('Gift in');
    await expect(tv.getByTestId(`tv-pledge-${p.Alice.id}`)).toHaveText('Gift in');
    await expect(host.locator('#lobby-start-hint')).toContainText('Waiting for a gift from Bob, Charlie');
    for (const screen of [pages.Bob, pages.Charlie, tv, host]) expect(await screen.content()).not.toContain(GIFTS.Alice);
    await shot(tv, 'gifts-lobby-tv');

    for (const n of ['Bob', 'Charlie']) {
      await pages[n].getByTestId('pledge-name').fill(GIFTS[n]);
      await pages[n].getByTestId('pledge-save').click();
      await expect(pages[n].getByTestId('pledge-saved')).toBeVisible();
    }
    // a change of mind before the start
    await pages.Bob.getByTestId('pledge-name').fill('Chilli Jam, Extra Hot');
    await pages.Bob.getByTestId('pledge-save').click();
    await expect.poll(async () => (await H.dbGet(roomCode, `pledges/${p.Bob.id}`)).name).toBe('Chilli Jam, Extra Hot');
    await expect(host.locator('#btn-start-game')).toBeEnabled();
    await H.startGame(host, roomCode);
    const deal = await H.dbGet(roomCode, 'pledgeFor');
    for (const [opener, giver] of Object.entries(deal)) expect(giver).not.toBe(opener);

    // a name is drawn: no box to type in, the gift is unwrapped on every screen, then the bids open by themselves
    await host.getByTestId('draw').click();
    await expect(host.getByTestId('gift-dialog')).toHaveCount(0);
    const turn = await H.waitForTurnPhase(roomCode, 'unwrapping');
    const openerName = NAMES.find((n) => p[n].id === turn.openerId);
    const giver = turn.unwrap.giver;
    expect(giver).toBe(deal[turn.openerId]);
    const giftName = (await H.dbGet(roomCode, `pledges/${giver}`)).name;
    // still wrapped: nothing on any screen says what it is, not the player strip, not the opener's own phone
    expect((await H.dbGet(roomCode, 'gifts')) ?? null).toBeNull();
    for (const screen of [tv, host, ...NAMES.filter((n) => p[n].id !== giver).map((n) => pages[n])]) expect(await screen.content()).not.toContain(giftName);
    await expect(tv.getByTestId('unwrap')).toHaveAttribute('data-open', 'no');
    await expect(tv.getByTestId('unwrap-who')).toContainText(`${openerName} is unwrapping`);
    await expect(pages[openerName].getByTestId('unwrap')).toBeVisible();
    await expect(pages[openerName].locator('input[type=text]')).toHaveCount(0);   // nothing to type
    await shot(tv, 'gifts-unwrap-tv-wrapped');
    await shot(pages[openerName], 'gifts-unwrap-phone-wrapped');
    await expect(tv.getByTestId('unwrap')).toHaveAttribute('data-open', 'yes', { timeout: 8000 });
    await expect(tv.getByTestId('unwrap-gift')).toHaveText(giftName);
    for (const n of NAMES) await expect(pages[n].getByTestId('unwrap-gift')).toHaveText(giftName);
    if (giver === p.Alice.id) await expect(tv.getByTestId('gift-photo').first()).toBeVisible();
    await shot(tv, 'gifts-unwrap-tv-open');
    await shot(pages[openerName], 'gifts-unwrap-phone-open');
    // who it is from is on no screen
    for (const screen of [tv, host, ...NAMES.map((n) => pages[n])]) {
      const state = await screen.content();
      expect(state).not.toMatch(/is from|was from|gave it/i);
    }
    const bidding = await H.waitForTurnPhase(roomCode, 'bidding', 15000);
    expect((await H.dbGet(roomCode, 'givers'))[bidding.giftId]).toBe(giver);
    expect((await H.dbGet(roomCode, `players/${turn.openerId}/giftId`))).toBe(bidding.giftId);
    await expect(tv.getByTestId('tv-gift-name')).toHaveText(giftName);
    await shot(tv, 'gifts-bidding-tv');

    // the end of the night: the givers are known, and each phone says where its gift goes
    await H.dbPut(roomCode, 'currentTurn', null);
    await H.dbPut(roomCode, 'phase', 'ended');
    const giverName = NAMES.find((n) => p[n].id === giver);
    const sendOut = pages[giverName].getByTestId('send-out');
    await expect(sendOut).toContainText(`Send your ${giftName} to ${openerName}`, { timeout: 15000 });
    await expect(pages[openerName].getByTestId('send-in')).toContainText(`coming from ${giverName}`);
    await expect(tv.getByTestId('tv-send-list')).toContainText(`${giverName} sends ${giftName} to ${openerName}`);
    await shot(pages[giverName], 'gifts-end-phone');
    await shot(tv, 'gifts-end-tv');
    expect([...errors, ...tvErrors, ...phoneErrors]).toEqual([]);
  } finally {
    await hostCtx.close(); await tvCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('a night in one room is untouched: no gift card in the lobby, and the drawn player still says what they unwrapped', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser, { 'auto-draw': 'off' });
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
  try {
    expect((await H.dbGet(roomCode, 'settings')).giftsAhead).toBeUndefined();
    for (const n of NAMES) await expect(pages[n].getByTestId('pledge-card')).toHaveCount(0);
    await expect(host.locator('#btn-start-game')).toBeEnabled();
    await H.startGame(host, roomCode);
    await host.getByTestId('draw').click();
    await expect(host.getByTestId('gift-dialog')).toBeVisible();                 // the host types the gift, as ever
  } finally {
    await hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('a shop link fills the gift in: the room server reads the page, the phone never contacts the shop, and a shop that says no falls back to typing', async ({ browser }) => {
  const { hostCtx, roomCode } = await H.createGame(browser, { remote: 'on', 'duel-pick': 'off', 'auto-draw': 'off' });
  const { pages, contexts, errors } = await H.joinPlayers(browser, roomCode, ['Alice', 'Bob']);
  try {
    const alice = pages.Alice;
    const outside = [];
    alice.on('request', (r) => { if (!r.url().startsWith(H.BASE) && !r.url().startsWith('data:') && !r.url().startsWith('blob:')) outside.push(r.url()); });
    const p = await H.playersByName(roomCode);
    // a shop that will not be read: said in plain words, and the card is still there to fill in by hand
    await alice.getByTestId('pledge-link').fill('https://shop.test/blocked');
    await alice.getByTestId('pledge-read').click();
    await expect(alice.getByTestId('pledge-link-error')).toHaveText('That shop would not let us read its page. Type the name and add a photo instead.');
    await expect(alice.getByTestId('pledge-name')).toHaveValue('');
    // a page that can be read: the name, a line about it and its picture arrive, for her to check
    await alice.getByTestId('pledge-link').fill('https://shop.test/fuzzy-socks');
    await alice.getByTestId('pledge-read').click();
    await expect(alice.getByTestId('pledge-link-read')).toBeVisible();
    await expect(alice.getByTestId('pledge-name')).toHaveValue('Fuzzy Socks, 3 pairs');
    await expect(alice.getByTestId('pledge-about')).toHaveValue('Warm. Loud. Yours.');
    await expect(alice.getByTestId('pledge-photo')).toBeVisible();
    expect(await H.dbGet(roomCode, `pledges/${p.Alice.id}`)).toBeNull();           // nothing is entered until she says so
    if (process.env.SHOT_DIR) { await alice.waitForTimeout(500); await alice.screenshot({ path: `${process.env.SHOT_DIR}/gifts-link-filled.png` }); }
    await alice.getByTestId('pledge-name').fill('Fuzzy Socks');                    // hers to change
    await alice.getByTestId('pledge-save').click();
    await expect(alice.getByTestId('pledge-saved')).toBeVisible();
    const stored = await H.dbGet(roomCode, `pledges/${p.Alice.id}`);
    expect(stored).toMatchObject({ name: 'Fuzzy Socks', about: 'Warm. Loud. Yours.' });
    expect(stored.photo).toMatch(/^data:image\/jpeg;base64,/);                       // the shop's picture, shrunk on the phone like any photo
    expect(JSON.stringify(await H.dbGet(roomCode, ''))).not.toContain('shop.test');  // the link itself is kept nowhere
    expect(outside).toEqual([]);                                                     // her phone asked nobody but the room
    expect(await pages.Bob.content()).not.toContain('Fuzzy Socks');
    expect(errors).toEqual([]);
  } finally {
    await hostCtx.close();
    for (const c of contexts) await c.close();
  }
});
