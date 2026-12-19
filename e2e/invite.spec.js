// The invitation to a game made ahead (web/src/core/invite.ts): a guest sees the games on offer before they have a
// seat, tags the ones they fancy once they do, everyone sees the poll, and the host changes the games with it.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const isoDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;

test('an invitation: the games on offer, guests tag what they fancy, the poll, and the host changes the games', async ({ browser }) => {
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
    await expect(host.getByTestId('games-poll')).toContainText('Nobody has tagged a game yet');

    // somebody with the link, before they have a seat: the day and the games on offer, ticked by the host or not
    const lookCtx = await H.quietNotice(await browser.newContext({ viewport: { width: 390, height: 844 } }));
    contexts.push(lookCtx);
    const look = await lookCtx.newPage();
    await look.goto(`${H.PLAYER_BASE}/player.html?room=${room}&testId=5`);
    await expect(look.getByTestId('invite-card')).toContainText('You are invited');
    await expect(look.getByTestId('poll-whack_elf')).toContainText('Whack-an-Elf');
    // (the room's duels run to dozens: a few show, the rest behind "Show more")
    await expect(look.getByTestId('poll-room:Cup Stack')).toHaveCount(0);
    await look.getByTestId('poll-more-room').click();
    await expect(look.getByTestId('poll-room:Cup Stack')).toContainText('Cup Stack');          // (not ticked: still on offer)
    await expect(look.getByTestId('like-whack_elf')).toHaveCount(0);                            // (no tagging without a name)
    expect(await look.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

    // two guests join and tag; a room game's "How to play" opens in place
    const { pages, contexts: phones } = await H.joinPlayers(browser, room, ['Ann', 'Bo']);
    contexts.push(...phones);
    await expect(pages.Ann.getByTestId('lobby-invite-poll')).toContainText('Which games do you fancy?');
    await pages.Ann.getByTestId('like-nutcracker_knockout').click();
    await pages.Ann.getByTestId('poll-more-room').click();
    await pages.Ann.getByTestId('like-room:Cup Stack').click();
    await pages.Bo.getByTestId('like-nutcracker_knockout').click();
    await expect(pages.Ann.getByTestId('like-nutcracker_knockout')).toHaveAttribute('aria-pressed', 'true');
    await expect(pages.Ann.getByTestId('poll-count-nutcracker_knockout')).toHaveText('2');      // (the poll, on every phone)
    await expect(pages.Bo.getByTestId('poll-count-room:Cup Stack')).toHaveText('1');
    await expect(pages.Bo.getByTestId('like-room:Cup Stack')).toHaveAttribute('aria-pressed', 'false');   // (Ann's tag, not Bo's)
    await pages.Bo.getByTestId('poll-room:Cup Stack').getByRole('button', { name: 'How to play' }).click();
    await expect(pages.Bo.getByTestId('poll-room:Cup Stack')).toContainText('pyramid');
    const view = await look.reload().then(() => look.getByTestId('poll-count-nutcracker_knockout'));
    await expect(view).toHaveText('2');                                                          // (and for somebody still only looking)

    // the console: counts and names, most wanted first
    await expect(host.getByTestId('gpc-votes-nutcracker_knockout')).toHaveText('2');
    await expect(host.getByTestId('gpc-nutcracker_knockout')).toContainText('Ann, Bo');
    await expect(host.locator('.gpc-row').first()).toHaveAttribute('data-testid', 'gpc-nutcracker_knockout');
    // the host takes Cup Stack into the game and Thumb War out, and saves: only then does the game change
    await host.getByTestId('gpc-on-room:Cup Stack').check();
    await host.getByTestId('gpc-on-room:Thumb War').uncheck();
    expect(await H.dbGet(room, 'settings/duelGames')).toBe('Thumb War');
    await host.getByTestId('gpc-save').click();
    await H.waitForGame(room, (g) => g.settings.duelGames === 'Cup Stack', { label: 'the games saved' });
    await expect(host.getByTestId('gpc-save')).toBeDisabled();
    // a game taken off the invitation leaves the guests' list (and the tags on it are not counted to them)
    await host.getByTestId('gpc-hide-nutcracker_knockout').click();
    await expect(pages.Ann.getByTestId('poll-nutcracker_knockout')).toHaveCount(0);
    await expect(host.getByTestId('gpc-hide-nutcracker_knockout')).toHaveText('Show on the invitation');

    // tagging is for the lobby: once the game starts the tags are done with, and the game plays with the host's list
    await H.startGame(host, room);
    await expect(pages.Ann.getByTestId('lobby-invite-poll')).toHaveCount(0);
    await expect(host.getByTestId('games-poll')).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally { for (const c of contexts) await c.close(); }
});
