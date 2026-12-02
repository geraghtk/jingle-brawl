// What the site tells people and asks them: the one-time notice (landing page, join screen, Setup; never in a game
// or on the shared screen), AI Art Critic asking each duellist before their drawing goes to another company, and the
// host deleting the room at once.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const NAMES = ['Alice', 'Bob', 'Charlie'];
const NOTICE = 'YuleDuel uses no cookies and no tracking. Your device remembers your seat and your sound settings, nothing else.';
const DELETED = 'This room was deleted by its host. Thanks for playing!';

const overlap = (a, b) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

test('the landing page shows the notice once: OK dismisses it for good, and Privacy links to the page', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    const page = await ctx.newPage();
    await page.goto(`${H.BASE}/`);
    const bar = page.getByRole('region', { name: 'About what this site keeps' });
    await expect(bar).toHaveText(new RegExp(NOTICE.replace(/\./g, '\\.')));
    await expect(bar.getByRole('link', { name: 'Privacy' })).toHaveAttribute('href', '/privacy.html');
    const ok = bar.getByRole('button', { name: 'OK' });
    const box = await ok.boundingBox();
    expect(box.height).toBeGreaterThanOrEqual(44);
    await ok.click();
    await expect(page.getByTestId('notice')).toHaveCount(0);
    expect(await page.evaluate(() => localStorage.getItem('jb_notice'))).toBe('1');
    await page.reload();
    await page.waitForTimeout(400);
    await expect(page.getByTestId('notice')).toHaveCount(0);
  } finally {
    await ctx.close();
  }
});

test('the join screen at 360x640: the notice never sits over Join; it is gone in the game and never on the shared screen', async ({ browser }) => {
  const { hostCtx, roomCode } = await H.createGame(browser);
  const ctx = await browser.newContext({ viewport: { width: 360, height: 640 } });
  try {
    const phone = await ctx.newPage();
    await phone.goto(`${H.PLAYER_BASE}/player.html?room=${roomCode}&testId=7&name=Dana`);
    const bar = phone.getByTestId('notice');
    await expect(bar).toContainText('no cookies');
    await expect(phone.getByTestId('under-16-note')).toHaveText('Under 16? We keep your age for one rule only: you get to pick your duels.');
    // scrolled to the end, the page has room at its foot for the card: Join sits clear of it
    await phone.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
    await phone.waitForTimeout(200);
    const [join, card] = [await phone.getByTestId('join').boundingBox(), await bar.boundingBox()];
    expect(overlap(join, card)).toBe(false);
    await phone.getByTestId('join').click();                     // (no force: nothing is in its way)
    await phone.waitForSelector('#game-screen', { state: 'visible' });
    await expect(phone.getByTestId('notice')).toHaveCount(0);   // not during a game, though it was never dismissed
    const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
    await tv.waitForTimeout(800);
    await expect(tv.getByTestId('notice')).toHaveCount(0);
    await tvCtx.close();
  } finally {
    await ctx.close();
    await hostCtx.close();
  }
});

/** A duel the wheel makes an AI Art Critic (the only game on), the critic OpenAI's (the fake critic stands in: no network). */
async function drawOffDuel(browser) {
  const { host, hostCtx, roomCode } = await H.createGame(browser, { 'vote-window': '0', 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-draw_off': 'on', 'ai-critic-key': 'sk-e2e-secret-key' });
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
  const { p, opener, bidder, spectator } = await H.bidIntoDuel(host, roomCode, pages, NAMES, 'Consent Gift');
  await expect(host.getByTestId('duel-game-name')).toContainText('AI Art Critic', { timeout: 8000 });
  await H.startDuelApp(host);
  await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'consent' ? g : false), { label: 'asking the duellists' });
  const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
  return { host, roomCode, pages, p, opener, bidder, spectator, tv,
    close: async () => { await tvCtx.close(); await hostCtx.close(); for (const c of contexts) await c.close(); } };
}

test('AI Art Critic asks each duellist first: no clock until both say yes, the shared screen says who it waits for', async ({ browser }) => {
  test.setTimeout(90000);
  const s = await drawOffDuel(browser);
  try {
    const { host, roomCode, pages, opener, bidder, spectator, tv } = s;
    for (const n of [opener, bidder]) {
      await expect(pages[n].getByTestId('drawoff-consent')).toContainText('An AI at OpenAI will look at your drawing to judge this duel. Your name is not sent.');
      await expect(pages[n].locator('#drawing-canvas')).toHaveCount(0);
    }
    await expect(pages[spectator].getByTestId('drawoff-consent')).toHaveCount(0);
    await expect(tv.getByTestId('tv-drawoff-status')).toHaveText(`Waiting for ${bidder} and ${opener} to agree`);
    await pages[opener].getByTestId('drawoff-consent-ok').click();
    await expect(tv.getByTestId('tv-drawoff-status')).toHaveText(`Waiting for ${bidder} to agree`);
    await expect(host.getByTestId('drawoff-consent-status')).toHaveText(`Waiting for ${bidder} to agree`);
    const before = await H.dbGet(roomCode, 'minigame');
    expect(before).toMatchObject({ phase: 'consent', promptRevealEndTime: 0 });
    await pages[bidder].getByTestId('drawoff-consent-ok').click();
    await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'drawing' ? g : false), { label: 'drawing', timeout: 15000 });
    for (const n of [opener, bidder]) await expect(pages[n].getByTestId('drawoff-submit')).toBeVisible();
  } finally {
    await s.close();
  }
});

test("a duellist who would rather not: the AI Art Critic duel is off, nothing is sent or paid, and the host picks", async ({ browser }) => {
  test.setTimeout(90000);
  const s = await drawOffDuel(browser);
  try {
    const { host, roomCode, pages, p, opener, bidder } = s;
    const chips = Object.fromEntries(Object.entries(await H.dbGet(roomCode, 'players')).map(([id, x]) => [id, x.chips]));
    await pages[bidder].getByTestId('drawoff-consent-no').click();
    const g = await H.waitForGame(roomCode, (x) => (x.currentTurn?.phase === 'duel' && x.currentTurn.drawOffDeclined ? x : false), { label: 'called off' });
    expect(g.minigame ?? null).toBeNull();
    expect(g.currentTurn.duelGameOutcome).toMatchObject({ status: 'no_contest' });
    expect(g.lastDuel ?? null).toBeNull();
    expect(Object.fromEntries(Object.entries(g.players).map(([id, x]) => [id, x.chips]))).toEqual(chips);
    // the only game on was AI Art Critic: the host calls the duel
    await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toBeEnabled({ timeout: 10000 });
    await H.declareWinner(host, opener);
    await H.waitForGame(roomCode, (x) => (x.lastDuel?.winnerId === p[opener].id ? x : false), { label: 'host picked' });
  } finally {
    await s.close();
  }
});

test('the host deletes the room now: every screen is told, the phone forgets its seat, the room is gone', async ({ browser }) => {
  const t = await H.setupTable(browser, ['Alice', 'Bob']);
  try {
    const { host, roomCode, pages, tv } = t;
    await host.locator('[data-tab="admin"]').click();
    await host.getByTestId('delete-room').click();
    await expect(host.getByTestId('dialog')).toContainText('Delete this room now?');
    await host.getByTestId('dialog-cancel').click();             // (a cancel changes nothing)
    expect((await (await fetch(`${H.BASE}/api/rooms/${roomCode}/lobby`)).json()).exists).toBe(true);
    await host.getByTestId('delete-room').click();
    await host.getByTestId('dialog-confirm').click();
    for (const page of [host, tv, pages.Alice, pages.Bob]) await expect(page.locator('body')).toContainText(DELETED, { timeout: 10000 });
    expect(await pages.Alice.evaluate(() => localStorage.getItem('jingleBrawl_player_room_test0'))).toBeNull();
    expect(await host.evaluate(() => localStorage.getItem('jingleBrawl_host_room'))).toBeNull();
    expect((await (await fetch(`${H.BASE}/api/rooms/${roomCode}/lobby`)).json()).exists).toBe(false);
    // a reload lands on the join screen, not back in a room that is gone
    await pages.Bob.reload();
    await expect(pages.Bob.locator('#join-screen')).toBeVisible();
  } finally {
    await t.close();
  }
});

test('the contact page on a phone: an empty message is refused in words, a real one is sent and thanked, and the email is the site\'s own', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    const page = await ctx.newPage();
    const bad = [];
    page.on('console', (m) => { if (m.type() === 'error') bad.push(m.text()); });
    expect((await page.goto(`${H.BASE}/contact.html`)).status()).toBe(200);
    await expect(page.getByTestId('contact-email')).toHaveAttribute('href', 'mailto:grump@yuleduel.com');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    const send = page.getByTestId('contact-send');
    expect((await send.boundingBox()).height).toBeGreaterThanOrEqual(44);
    await send.click();
    await expect(page.getByTestId('contact-note')).toHaveText('Write a message first.');
    await expect(page.getByTestId('contact-done')).toBeHidden();
    await page.getByLabel('Something broke').check();
    await page.getByTestId('contact-text').fill('The wheel stopped between two games.');
    await page.getByTestId('contact-reply').fill('not an address');
    await send.click();
    await expect(page.getByTestId('contact-note')).toContainText('does not look right');
    await page.getByTestId('contact-reply').fill('');
    const [res] = await Promise.all([page.waitForResponse((r) => r.url().endsWith('/api/feedback')), send.click()]);
    expect(res.status()).toBe(200);
    expect(res.request().postDataJSON()).toEqual({ kind: 'bug', text: 'The wheel stopped between two games.' });
    await expect(page.getByTestId('contact-done')).toBeVisible();
    await expect(page.locator('#contact-form')).toBeHidden();
    expect(bad).toEqual([]);
    // every page's footer leads here
    await page.goto(`${H.BASE}/`);
    await page.locator('footer').getByRole('link', { name: 'Contact' }).click();
    await page.waitForURL(/\/contact\.html$/);
  } finally {
    await ctx.close();
  }
});
