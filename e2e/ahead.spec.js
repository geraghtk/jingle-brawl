// A game made ahead of its party (web/src/core/ahead.ts): the host gives it a day and gets an invitation to send and
// a link of their own; a guest joins early and sees the day and what will be played; the same guest on another
// device asks for their seat and the host lets them have it.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const isoDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

test('a game set up for another day: the invitation, the host link, the waiting room, and a seat taken back on another device', async ({ browser }) => {
  test.setTimeout(120000);
  const hostCtx = await H.quietNotice(await browser.newContext({ viewport: { width: 1440, height: 900 } }));
  const contexts = [hostCtx];
  try {
    const host = await hostCtx.newPage();
    const errors = [];
    host.on('pageerror', (e) => errors.push(e.message));
    await host.goto(`${H.BASE}/host.html`);
    await host.locator('.setup-tabs').waitFor();
    // step 1: now unless the host says otherwise; another day asks for the day, within thirty days
    await expect(host.getByTestId('when-now')).toHaveAttribute('aria-pressed', 'true');
    await host.getByTestId('when-later').click();
    const day = new Date(Date.now() + 5 * 24 * 60 * 60 * 1000);
    await expect(host.getByTestId('when-day')).toHaveAttribute('min', isoDay(new Date()));
    await host.getByTestId('when-day').fill(isoDay(day));
    await SF.walkSetup(host);
    await host.getByTestId('create-game').click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const room = (await host.locator('#room-code-display').textContent()).trim();
    const playOn = await H.dbGet(room, 'settings/playOn');
    expect(isoDay(new Date(playOn))).toBe(isoDay(day));

    // the console: the day, an invitation with the join link, and the host's own link
    const words = day.toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long' });
    await expect(host.getByTestId('ahead-card')).toContainText(words);
    await expect(host.getByTestId('ahead-invite')).toContainText(`room=${room}`);
    const mine = (await host.getByTestId('ahead-host-link').textContent()).trim();
    expect(mine).toMatch(new RegExp(`/host\\.html#host=${room}\\.`));

    // a guest joins early: the day, and what will be played
    const { pages, contexts: phones } = await H.joinPlayers(browser, room, ['Ann']);
    contexts.push(...phones);
    await expect(pages.Ann.getByTestId('lobby-day')).toContainText(words);
    await expect(pages.Ann.getByTestId('lobby-invite-poll')).toContainText('Which games do you fancy?');   // (the games on offer, to tag: e2e/invite.spec.js)

    // the same guest on another device: asked first, then the host lets them take the seat
    const otherCtx = await H.quietNotice(await browser.newContext({ viewport: { width: 390, height: 844 } }));
    contexts.push(otherCtx);
    const other = await otherCtx.newPage();
    await other.goto(`${H.PLAYER_BASE}/player.html?room=${room}&testId=9&name=Ann`);
    await other.getByRole('button', { name: /Join Game/i }).click();
    await expect(other.getByTestId('join-taken')).toContainText('Is that you, Ann?');
    expect(Object.keys(await H.dbGet(room, 'players'))).toHaveLength(1);      // (nothing has happened yet)
    await other.getByTestId('join-again').click();
    const g = await H.waitForGame(room, (x) => (Object.keys(x.knocks || {}).length ? x : false), { label: 'a knock' });
    const pid = Object.keys(g.knocks)[0];
    await expect(host.getByTestId(`knock-again-${pid}`)).toContainText('seat back');
    await host.getByTestId(`admit-${pid}`).click();
    await other.waitForSelector('#game-screen', { state: 'visible' });
    const players = await H.dbGet(room, 'players');
    expect(Object.keys(players)).toEqual([pid]);                              // one Ann, on the new device
    expect(players[pid].name).toBe('Ann');
    await expect(other.getByTestId('lobby-day')).toBeVisible();

    // the host's link opens the console on a device that has never seen this game
    const laterCtx = await H.quietNotice(await browser.newContext({ viewport: { width: 1440, height: 900 } }));
    contexts.push(laterCtx);
    const later = await laterCtx.newPage();
    await later.goto(mine.replace(/^https?:\/\/[^/]+/, H.BASE));
    await later.waitForSelector('#game-screen', { state: 'visible' });
    await expect(later.locator('#room-code-display')).toHaveText(room);
    expect(later.url()).not.toContain('#host=');                              // (the key has left the address bar)
    await expect(later.locator('#btn-start-game')).toBeVisible();
    expect(errors).toEqual([]);
  } finally { for (const c of contexts) await c.close(); }
});
