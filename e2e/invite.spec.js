// The invitation to a game made ahead (web/src/core/invite.ts): a guest sees what will be played before they have a
// seat and in the lobby (a plain list: the voting on games went after Kevin's party), and the host changes the games.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const isoDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

test('an invitation: what will be played, nothing to vote on, and the host changes the games before the start', async ({ browser }) => {
  test.setTimeout(150000);
  const hostCtx = await H.quietNotice(await browser.newContext({ viewport: { width: 1440, height: 900 } }));
  const contexts = [hostCtx];
  try {
    const host = await hostCtx.newPage();
    const errors = [];
    host.on('pageerror', (e) => errors.push(e.message));
    await host.goto(`${H.BASE}/host.html`);
    await host.locator('.setup-tabs').waitFor();
    await host.getByTestId('when-later').click();
    await host.getByTestId('when-day').fill(isoDay(new Date(Date.now() + 4 * 24 * 60 * 60 * 1000)));
    await SF.showTab(host, 'games');
    await SF.setRoomGames(host, 'Thumb War');
    await SF.walkSetup(host);
    await host.getByTestId('create-game').click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const room = (await host.locator('#room-code-display').textContent()).trim();
    await expect(host.getByTestId('games-poll')).toContainText('Tick the ones to play and save');

    // somebody with the link, before they have a seat: the day and the games that are in (not every game there is)
    const lookCtx = await H.quietNotice(await browser.newContext({ viewport: { width: 390, height: 844 } }));
    contexts.push(lookCtx);
    const look = await lookCtx.newPage();
    await look.goto(`${H.PLAYER_BASE}/player.html?room=${room}&testId=5`);
    await expect(look.getByTestId('invite-card')).toContainText('You are invited');
    await expect(look.getByTestId('invite-card')).toContainText('What we are playing');
    await expect(look.getByTestId('listed-room:Thumb War')).toContainText('Thumb War');
    await expect(look.getByTestId('listed-room:Cup Stack')).toHaveCount(0);                     // (not in the game: not listed)
    // nothing to vote on, anywhere: no Pick, no counts
    await expect(look.locator('[data-testid^="like-"], [data-testid^="poll-count-"]')).toHaveCount(0);
    await expect(look.getByRole('button', { name: /^Pick/ })).toHaveCount(0);
    await look.getByTestId('listed-room:Thumb War').getByRole('button', { name: 'How to play' }).click();
    await expect(look.getByTestId('listed-room:Thumb War').locator('.gp-steps')).toBeVisible();   // (a room game's steps open in place)
    expect(await look.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

    // seated guests see the plain list of what is being played, and nothing to press on it
    const { pages, contexts: phones } = await H.joinPlayers(browser, room, ['Ann', 'Bo']);
    contexts.push(...phones);
    await expect(pages.Ann.getByTestId('lobby-playlist')).toContainText('What we are playing');
    await expect(pages.Ann.getByTestId('lobby-playlist')).toContainText('Thumb War');
    await expect(pages.Ann.getByTestId('lobby-invite-poll')).toHaveCount(0);
    await expect(pages.Ann.locator('[data-testid^="like-"], [data-testid^="poll-count-"]')).toHaveCount(0);

    // the console: the games that are in, with no votes or names; the rest behind "Show every game"
    await expect(host.locator('[data-testid^="gpc-votes-"]')).toHaveCount(0);
    await expect(host.getByTestId('gpc-room:Thumb War')).toBeVisible();
    await expect(host.getByTestId('gpc-room:Cup Stack')).toHaveCount(0);
    await host.getByTestId('gpc-more').click();
    // the host takes Cup Stack into the game and Thumb War out, and saves: only then does the game change
    await host.getByTestId('gpc-on-room:Cup Stack').check();
    await host.getByTestId('gpc-on-room:Thumb War').uncheck();
    expect(await H.dbGet(room, 'settings/duelGames')).toBe('Thumb War');
    await host.getByTestId('gpc-save').click();
    await H.waitForGame(room, (g) => g.settings.duelGames === 'Cup Stack', { label: 'the games saved' });
    await expect(host.getByTestId('gpc-save')).toBeDisabled();
    await expect(pages.Bo.getByTestId('lobby-playlist')).toContainText('Cup Stack');             // (the guests' list follows)
    await expect(pages.Bo.getByTestId('lobby-playlist')).not.toContainText('Thumb War');
    // a game taken off the invitation is not shown to somebody who has only the link; it stays in the game
    await host.getByTestId('gpc-hide-room:Cup Stack').click();
    await expect(host.getByTestId('gpc-hide-room:Cup Stack')).toHaveText('Show on the invitation');
    await look.reload();
    await expect(look.getByTestId('invite-card')).toBeVisible();
    await expect(look.getByTestId('listed-room:Cup Stack')).toHaveCount(0);
    expect(await H.dbGet(room, 'settings/duelGames')).toBe('Cup Stack');

    // once the game starts the game list is fixed: the card is gone
    await H.startGame(host, room);
    await expect(host.getByTestId('games-poll')).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally { for (const c of contexts) await c.close(); }
});
