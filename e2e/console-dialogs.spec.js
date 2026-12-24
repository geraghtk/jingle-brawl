// @ts-check
// The host console asks in its own dialogs (web/src/host/Dialogs.tsx), never a native prompt / confirm /
// alert box, and the setup screen keeps its settings in groups with Create always in reach.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const NAMES = ['Alice', 'Bob', 'Charlie'];

/** Any native dialog on this page fails the test (and is dismissed, so the page is not left hanging). */
function noNativeDialogs(page, who) {
  const seen = [];
  page.on('dialog', (d) => { seen.push(`${who}: ${d.type()} "${d.message()}"`); d.dismiss().catch(() => {}); });
  return seen;
}

test.describe('The console has its own dialogs', () => {
  test('a whole turn opens no native dialog; the gift is named with Enter, Cancel draws nobody, End Game is a danger confirm', async ({ browser }) => {
    const { host, hostCtx, roomCode, errors } = await H.createGame(browser);
    const native = noNativeDialogs(host, 'HOST');
    const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
    try {
      await H.startGame(host, roomCode);
      const draw = host.getByTestId('draw');
      const dialog = host.getByTestId('gift-dialog');
      const box = host.getByTestId('gift-name');

      // the dialog: who was drawn (with their avatar), the box has the focus, an empty name cannot be sent
      await draw.click();
      await expect(dialog).toBeVisible();
      await expect(host.getByTestId('gift-drawn')).toContainText(/(Alice|Bob|Charlie) was drawn/);
      await expect(dialog.locator('.f6-avatar')).toBeVisible();
      await expect(box).toBeFocused();
      await expect(host.getByTestId('gift-submit')).toBeDisabled();
      await box.press('Enter');
      await box.fill('   ');
      await expect(host.getByTestId('gift-submit')).toBeDisabled();
      await box.press('Enter');
      await expect(dialog).toBeVisible();
      expect((await H.dbGet(roomCode)).currentTurn ?? null).toBeNull();
      expect(Number(await box.getAttribute('maxlength'))).toBeLessThanOrEqual(60);

      // Cancel, and Escape: nobody is drawn, no gift is made
      await host.getByTestId('gift-cancel').click();
      await expect(dialog).toHaveCount(0);
      await draw.click();
      await expect(box).toBeFocused();
      await expect(box).toHaveValue('');                              // nothing left over from the last time
      await box.fill('Never opened');
      await host.keyboard.press('Escape');
      await expect(dialog).toHaveCount(0);
      const before = await H.dbGet(roomCode);
      expect(before.currentTurn ?? null).toBeNull();
      expect(Object.keys(before.gifts || {})).toHaveLength(0);

      // typed, then Enter: the turn starts with the player the dialog named
      await draw.click();
      const named = (await host.getByTestId('gift-drawn').textContent()).replace(/ was drawn.*/, '').trim();
      await box.fill('Fuzzy socks');
      await box.press('Enter');
      await expect(dialog).toHaveCount(0);
      const turn = await H.waitForTurnPhase(roomCode, 'bidding');
      const players = await H.playersByName(roomCode);
      expect(H.openerNameOf(turn, players)).toBe(named);
      expect(Object.values((await H.dbGet(roomCode)).gifts).map((g) => g.name)).toEqual(['Fuzzy socks']);

      // the rest of the turn, with a Peek on the way (a plain confirm)
      await host.getByTestId('peek-bids').click();
      await expect(host.getByTestId('dialog')).toContainText(/Peek at the sealed bids/);
      await host.getByTestId('dialog-confirm').click();
      await expect(host.getByTestId('peek-bids')).toHaveCount(0);
      await H.allBid(pages, named, {});
      await H.revealBids(host);
      await H.waitForTurnPhase(roomCode, 'reveal');
      await H.openerKeeps(pages[named]);
      await H.waitForTurnPhase(roomCode, null);

      // a danger confirm: marked as one, Cancel has the focus, and cancelling changes nothing
      await host.getByTestId('end-game').click();
      const confirm = host.getByTestId('dialog');
      await expect(confirm).toHaveClass(/dlg-danger/);
      await expect(host.getByTestId('dialog-confirm')).toHaveClass(/btn-danger/);
      await expect(host.getByTestId('dialog-cancel')).toBeFocused();
      await host.getByTestId('dialog-cancel').click();
      await expect(confirm).toHaveCount(0);
      expect((await H.dbGet(roomCode)).phase).toBe('main');
      await host.getByTestId('end-game').click();
      await host.keyboard.press('Escape');
      await expect(confirm).toHaveCount(0);
      expect((await H.dbGet(roomCode)).phase).toBe('main');
      await host.getByTestId('end-game').click();
      await host.getByTestId('dialog-confirm').click();
      await H.waitForGame(roomCode, (g) => g.phase === 'ended', { label: 'ended' });

      expect(native, `native dialogs:\n${native.join('\n')}`).toEqual([]);
      expect(errors, `page errors:\n${errors.join('\n')}`).toEqual([]);
    } finally {
      await hostCtx.close();
      for (const c of contexts) await c.close();
    }
  });

  test('Host Admin: Undo with nothing to undo says so in a notice, Reset Turn is a danger confirm', async ({ browser }) => {
    const { host, hostCtx, roomCode } = await H.createGame(browser);
    const native = noNativeDialogs(host, 'HOST');
    const { contexts } = await H.joinPlayers(browser, roomCode, NAMES);
    try {
      await H.startGame(host, roomCode);
      await host.locator('.sidebar-tab-btn[data-tab="admin"]').click();
      await host.locator('#admin-panel .card-title').click();
      await host.getByTestId('admin-undo').click();
      await expect(host.getByTestId('dialog')).toContainText(/Nothing to undo/);
      await host.getByTestId('dialog-ok').click();
      await expect(host.getByTestId('dialog')).toHaveCount(0);

      await host.locator('.sidebar-tab-btn[data-tab="game"]').click();
      await H.drawGift(host, roomCode, 'Mystery mug');
      await host.locator('.sidebar-tab-btn[data-tab="admin"]').click();
      await host.getByTestId('admin-reset-turn').click();
      await expect(host.getByTestId('dialog')).toHaveClass(/dlg-danger/);
      await host.getByTestId('dialog-cancel').click();
      expect((await H.dbGet(roomCode)).currentTurn?.phase).toBe('bidding');
      await host.getByTestId('admin-reset-turn').click();
      await host.getByTestId('dialog-confirm').click();
      await H.waitForTurnPhase(roomCode, null);
      expect(native, `native dialogs:\n${native.join('\n')}`).toEqual([]);
    } finally {
      await hostCtx.close();
      for (const c of contexts) await c.close();
    }
  });

  test('in the Host tab of the host\'s phone the gift dialog fits the screen', async ({ browser }) => {
    const { host, hostCtx, roomCode } = await H.createGame(browser);
    const { contexts } = await H.joinPlayers(browser, roomCode, NAMES);
    try {
      await H.startGame(host, roomCode);
      await host.setViewportSize({ width: 390, height: 844 });
      // the button that starts a turn is on the "Ready to draw!" panel, on screen without scrolling (on a phone the Controls
      // card is a long way down the page: a host could not see how to add the first present)
      await host.evaluate(() => window.scrollTo(0, 0));
      await expect(host.getByTestId('draw-here')).toBeInViewport({ ratio: 1 });
      await host.getByTestId('draw-here').click();
      const dialog = host.getByTestId('gift-dialog');
      await expect(dialog).toBeVisible();
      await expect(host.getByTestId('gift-name')).toBeFocused();
      const box = await dialog.boundingBox();
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(390);
      expect(box.y + box.height).toBeLessThan(844 / 2);              // in the top half: a keyboard does not cover it
      for (const id of ['gift-cancel', 'gift-submit']) await expect(host.getByTestId(id)).toBeInViewport();
    } finally {
      await hostCtx.close();
      for (const c of contexts) await c.close();
    }
  });
});

test.describe('Setup: the settings in groups', () => {
  for (const size of [{ width: 1366, height: 768 }, { width: 390, height: 844 }]) {
    test(`at ${size.width}x${size.height} the groups are closed with a summary each, and Create is in reach with any of them open`, async ({ browser }) => {
      const ctx = await browser.newContext({ viewport: size });
      const host = await ctx.newPage();
      try {
        await host.goto(`${H.BASE}/host.html`);
        await SF.walkSetup(host);                                   // (through Setup's three steps, to the house rules)
        const create = host.getByTestId('create-game');
        const groups = ['duels', 'chips', 'winnings'];               // (the games are a step of their own, always open)
        await expect(create).toBeInViewport({ ratio: 1 });
        for (const g of groups) {
          await expect(host.getByTestId(`setup-group-${g}`)).toHaveAttribute('aria-expanded', 'false');
          await expect(host.getByTestId(`setup-summary-${g}`)).not.toBeEmpty();
        }
        await expect(host.locator('#setting-max-bid')).toHaveCount(0);
        // closed, the whole screen fits a laptop without scrolling
        if (size.width > 1000) expect(await host.evaluate(() => document.documentElement.scrollHeight <= window.innerHeight)).toBe(true);
        expect(await host.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);

        // a summary follows the choice
        await host.getByTestId('setup-group-chips').click();
        await host.locator('#setting-max-bid').selectOption('5');
        await host.locator('#setting-starting-chips').selectOption('15');
        await host.getByTestId('setup-group-chips').click();
        await expect(host.getByTestId('setup-summary-chips')).toContainText('15 chips each');
        await expect(host.getByTestId('setup-summary-chips')).toContainText('bids up to 5');

        // opening one closes the other; Create stays on the screen wherever the page is scrolled
        for (const g of groups) {
          await host.getByTestId(`setup-group-${g}`).click();
          await expect(host.getByTestId(`setup-group-${g}`)).toHaveAttribute('aria-expanded', 'true');
          await expect(host.locator('#setup-panel-rules .sg.open')).toHaveCount(1);   // (the games' own step is always open: not one of these)
          await host.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight));
          await expect(create).toBeInViewport({ ratio: 1 });
          await host.evaluate(() => window.scrollTo(0, 0));
          await expect(create).toBeInViewport({ ratio: 1 });
          expect(await host.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
        }

        // every setting is still there
        await host.getByTestId('setup-open-all').click();
        for (const id of ['starting-chips', 'max-bid', 'base-cost', 'public-chips', 'duel-pick', 'vote-window', 'reprisal-depth', 'spectator-bets',
          'max-payout', 'tax-threshold', 'loser-dividend', 'ready-check', 'practice-round', 'pace', 'party-prize',
          'duel-app-whack_elf', 'duel-app-sketch_off', 'duel-app-draw_off', 'duel-app-pass_the_gremlin', 'duel-app-reindeer_ring_toss', 'duel-app-gift_conveyor',
          'duel-app-nutcracker_knockout', 'duel-app-mecha_santa', 'duel-app-elf_tower_wars']) {
          const el = host.locator(`#setting-${id}`);
          await SF.showTab(host, await el.evaluate((e) => (e.closest('[role=tabpanel]')?.id || '').replace('setup-panel-', '')));   // (the games' settings are on the games' step)
          await expect(el, id).toBeVisible();
        }
        await SF.showTab(host, 'games');
        await host.locator('#setting-duel-app-pass_the_gremlin').check();
        await expect(host.locator('#setting-gremlin-challenges')).toBeVisible();
        await host.locator('#setting-duel-app-draw_off').check();
        await expect(host.locator('#setting-ai-critic-backend')).toBeVisible();
        await expect(host.locator('#setting-ai-critic-key')).toBeVisible();
        // one line per game
        const rows = host.locator('.sg-game:not(.sg-idea)');
        // (an idea for a room game has a second line, what you need in the house: still short)
        const ideas = host.locator('.sg-game.sg-idea');
        expect(await ideas.count()).toBe(9);                             // (four from around the house and five party tested, until "More")
        await host.getByTestId('room-more').click(); await host.getByTestId('room-ideas').click();
        expect(await ideas.count()).toBeGreaterThan(10);
        for (let i = 0; i < await ideas.count(); i++) expect((await ideas.nth(i).boundingBox()).height).toBeLessThanOrEqual((size.width > 600 ? 64 : 128) + (await ideas.nth(i).locator('.sg-shop').count() ? 24 : 0));   // (on a phone its two lines each wrap once; where to get the thing is a line more)
        for (let i = 0; i < await rows.count(); i++) expect((await rows.nth(i).boundingBox()).height).toBeLessThanOrEqual(size.width > 600 ? 46 : 76);

        await create.click();
        await host.waitForSelector('#game-screen', { state: 'visible' });
        const room = (await host.locator('#room-code-display').textContent()).trim();
        const settings = await H.dbGet(room, 'settings');
        expect(settings.maxBid).toBe(5);
        expect(settings.startingChips).toBe(15);
        expect(settings.duelAppGames).toContain('draw_off');
      } finally {
        await ctx.close();
      }
    });
  }

  test('untouched, Create makes the same game as before the groups (the defaults)', async ({ browser }) => {
    const ctx = await browser.newContext({ viewport: { width: 1366, height: 768 } });
    const host = await ctx.newPage();
    try {
      await host.goto(`${H.BASE}/host.html`);
      await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
      await host.getByTestId('create-game').click();
      await host.waitForSelector('#game-screen', { state: 'visible' });
      const room = (await host.locator('#room-code-display').textContent()).trim();
      const s = await H.dbGet(room, 'settings');
      expect(s).toMatchObject({
        maxReprisalDepth: 1, maxBid: 4, maxWinnerPayout: 2, loserDividendRule: 'defenders', spectatorBets: 0, voteWindow: 30,
        readyCheck: true, practiceRound: true, pace: 'normal', duelPick: 'defender', taxThreshold: 2, baseCost: 1,
        partyPrize: 'points_chips', openingFilm: true,
      });
      // every game on phones but AI Art Critic, the six room duels that need no props, fights in the room, and no setting of its own for a tie
      expect([...s.duelAppGames].sort()).toEqual(['elf_tower_wars', 'gift_conveyor', 'mecha_santa', 'north_pole_snowboard_cross', 'nutcracker_knockout', 'pass_the_gremlin', 'reindeer_ring_toss', 'sketch_off', 'whack_elf']);
      expect(s.duelGames).toBe('Rock, Paper, Scissors\nThumb War\nStaring Contest\nOdds & Evens\nArm Wrestle\nRhyme Battle');
      expect(s.fightGames).toBe('room');
      expect(s.tiebreakerMethod).toBeUndefined();
      expect(s.startingChips ?? null).toBeNull();
      expect(!!s.publicChips).toBe(false);
    } finally {
      await ctx.close();
    }
  });
});

test('"We\'re playing on a video call" asks how everyone sees the shared screen, and ticks the phone games to match', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1366, height: 900 } });
  const host = await ctx.newPage();
  const errors = [];
  host.on('pageerror', (e) => errors.push(e.message));
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
    await host.getByTestId('setup-group-games').click();
    const box = (id) => host.locator(`#setting-duel-app-${id}`);
    const LIVE = ['reindeer_ring_toss', 'mecha_santa', 'elf_tower_wars', 'north_pole_snowboard_cross', 'nutcracker_knockout'];   // played by watching the shared screen
    const PHONE = ['whack_elf', 'sketch_off', 'pass_the_gremlin', 'gift_conveyor'];
    await expect(host.getByTestId('remote-screens')).toHaveCount(0);                      // the question only comes with the switch
    await SF.showTab(host, 'where');                                           // (where the party is: the first step)
    await host.getByTestId('remote-switch').check();
    // first answer (the careful one): one person shares their screen through the call
    await expect(host.locator('#setting-remote-shared')).toBeChecked();
    for (const id of LIVE) await expect(box(id), id).not.toBeChecked();
    for (const id of PHONE) await expect(box(id), id).toBeChecked();
    await expect(host.getByTestId('remote-summary')).toContainText('took out');
    await expect(host.getByTestId('duel-app-remote-mecha_santa')).toHaveText('Needs a shared screen in each home');
    // every home has its own: the same games come back, and are marked fine
    await host.locator('#setting-remote-own').check();
    for (const id of [...LIVE, ...PHONE]) await expect(box(id), id).toBeChecked();
    await expect(host.getByTestId('remote-summary')).toContainText('Every home has its own shared screen');
    await expect(host.getByTestId('remote-summary')).not.toContainText('took out Mecha');
    await expect(host.getByTestId('duel-app-remote-mecha_santa')).toHaveText('Fine on a call');
    if (process.env.SHOT_DIR) { await host.waitForTimeout(300); await host.screenshot({ path: `${process.env.SHOT_DIR}/setup-remote-own.png`, fullPage: true }); }
    // and back again; a duel that needs one room stays out either way
    await host.locator('#setting-remote-shared').check();
    for (const id of LIVE) await expect(box(id), id).not.toBeChecked();
    await expect(host.locator('[data-room-game="Thumb War"]')).not.toBeChecked();
    await host.locator('#setting-remote-own').check();
    await expect(host.locator('[data-room-game="Thumb War"]')).not.toBeChecked();
    // the room gets the games as ticked; switching the call off gives the host's own list back
    await host.getByTestId('create-game').click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const room = (await host.locator('#room-code-display').textContent()).trim();
    const s = await H.dbGet(room, 'settings');
    expect([...s.duelAppGames].sort()).toEqual([...LIVE, ...PHONE].sort());
    expect(s.giftsAhead).toBe(true);
    expect(errors).toEqual([]);
  } finally {
    await ctx.close();
  }
});

test('the console shows no game: a phone game is a card that says what is on, with the host buttons beside it', async ({ browser }) => {
  // The console used to open the game's own stage full screen whenever one started (and the Host tab on a phone with it).
  // The game is the shared screen's; the console is for the host's duties.
  test.setTimeout(90000);
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, {});
  const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
  try {
    await H.labStart(host, 'mecha_santa', { bots: 4 });
    await expect(tv.getByTestId('arena-full')).toBeVisible({ timeout: 15000 });          // the shared screen has the game
    await expect(host.getByTestId('np-title')).toContainText('Mecha Santa');
    await expect(host.getByTestId('np-who')).toContainText('4 playing');
    await expect(host.getByTestId('np-open-screen')).toHaveAttribute('href', /tv\.html/);
    for (const gone of ['arena-full', 'party-full', 'arena-full-open', 'arena-full-exit', 'briefing', 'arena-ceremony']) await expect(host.getByTestId(gone)).toHaveCount(0);
    expect(await host.locator('canvas').count(), 'no game is drawn on the console').toBe(0);
    // the host's duties work from the turn panel
    await expect(host.getByTestId('np-state')).toHaveText('Playing', { timeout: 20000 });
    await host.locator('#action-buttons').getByTestId('arena-pause').click();
    await expect(host.getByTestId('np-state')).toHaveText('Paused');
    await host.locator('#action-buttons').getByTestId('arena-resume').click();
    await expect(host.getByTestId('np-state')).toHaveText('Playing');
    if (process.env.SHOT_DIR) await host.screenshot({ path: `${process.env.SHOT_DIR}/console-now-playing.png` });
    await host.getByTestId('lab-end').click();
    await expect(host.getByTestId('now-playing')).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await tvCtx.close();
    await hostCtx.close();
  }
});

// Kevin, 2026-12-16: "the next buttons in the setup disappear under the fold and don't really scream 'button'", then of
// a Next that floated over the step: "odd". So there is one main button, always in the window: the next step, then Create.
for (const size of [{ width: 1366, height: 768 }, { width: 390, height: 844 }]) {
  test(`Setup at ${size.width}x${size.height}: one main button stays inside the window: the next step twice, then Create`, async ({ browser }) => {
    const ctx = await H.quietNotice(await browser.newContext({ viewport: size }));
    try {
      const host = await ctx.newPage();
      await host.goto(`${H.BASE}/host.html`);
      const inWindow = async (el) => { const box = await el.boundingBox(); expect(box.y).toBeGreaterThanOrEqual(0); expect(box.y + box.height).toBeLessThanOrEqual(size.height); };
      const next = host.getByTestId('setup-go-next');
      for (const label of ['Next: pick your games', 'Next: the house rules']) {
        await expect(next).toHaveText(label);
        await expect(next).toHaveClass(/btn-primary/);
        await expect(host.getByTestId('create-game')).toHaveCount(0);   // (not offered, greyed out, before it can be pressed)
        await inWindow(next);
        await next.click();
        await expect.poll(async () => (await host.locator('.setup-tabs').boundingBox()).y).toBeLessThan(size.height / 2);   // (the next step from its top)
      }
      await expect(next).toHaveCount(0);
      await expect(host.getByTestId('create-game')).toBeEnabled();
      await inWindow(host.getByTestId('create-game'));
    } finally { await ctx.close(); }
  });
}
