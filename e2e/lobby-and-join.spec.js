// @ts-check
const { test, expect } = require('@playwright/test');

/**
 * Multi-user flow: Host creates game, players join, host starts.
 * Each player runs in an isolated browser context (separate storage).
 */
test.describe('Lobby and Join', () => {
  const BASE = require('./helpers').BASE;
  const PLAYER_BASE = process.env.PLAYER_BASE || BASE;
  const PLAYER_NAMES = ['Alice', 'Bob', 'Charlie'];

  test('host creates game, 3 players join, host starts game', async ({ browser }) => {
    // --- Host: Create game ---
    const hostContext = await browser.newContext();
    const hostPage = await hostContext.newPage();

    await hostPage.goto(`${BASE}/host.html`);
    await expect(hostPage.locator('#setup-screen')).toBeVisible();

    // Click Create New Game (defaults: random tiebreaker, no AI critic)
    await require('./setup-form').walkSetup(hostPage);   // (through Setup's three steps)
    await hostPage.getByRole('button', { name: /Create New Game/i }).click();

    // Wait for game screen and room code
    await expect(hostPage.locator('#game-screen')).toBeVisible();
    const roomCode = (await hostPage.locator('#room-code-display').textContent()).trim();
    expect(roomCode).toMatch(/^[A-Z0-9]{6}$/);

    // The TV's join link must reach this PC from a phone: not "localhost" when it has a Wi-Fi address
    const { ips } = await (await fetch(`${BASE}/api/info`)).json();
    if (ips.length) await expect(hostPage.locator('#join-url')).not.toContainText('localhost');

    // --- Players: Join in parallel ---
    const playerPages = await Promise.all(
      PLAYER_NAMES.map(async (name, i) => {
        const ctx = await browser.newContext();
        const page = await ctx.newPage();
        await page.goto(
          `${PLAYER_BASE}/player.html?room=${roomCode}&testId=${i}&name=${name}`
        );
        return { page, ctx, name };
      })
    );

    // Each player: room & name should be pre-filled, click Join
    for (const { page, name } of playerPages) {
      await expect(page.locator('#room-code-input')).toHaveValue(roomCode);
      await expect(page.locator('#player-name-input')).toHaveValue(name);
      await page.getByRole('button', { name: /Join Game/i }).click();
    }

    // All players should see game screen
    for (const { page } of playerPages) {
      await expect(page.locator('#game-screen')).toBeVisible();
      await expect(page.locator('#status-card')).toContainText(/Waiting|ready/i);
    }

    // Host should see 3 players, Start Game enabled
    await expect(hostPage.locator('#connected-count')).toHaveText('3');
    await expect(hostPage.getByRole('button', { name: /Start Game/i })).toBeEnabled();

    // Host starts game
    await hostPage.getByRole('button', { name: /Start Game/i }).click();

    await hostPage.getByTestId('film-skip').click();   // (the how-to-play film comes first, unless Setup says not)
    // Players should see updated status (main game - "in the bag" or "drawn")
    for (const { page } of playerPages) {
      await expect(page.locator('#status-card')).toContainText(/bag|drawn|gift|Draw|Welcome/i, {
        timeout: 8000,
      });
    }

    // the shared screen is explaining the Party Score first; the host moves on
    await expect(hostPage.getByTestId('intro-card')).toBeVisible();
    await hostPage.getByTestId('intro-continue').click();
    // The room draws the first name by itself (the house default), and the console says who is unwrapping
    await expect(hostPage.locator('#turn-panel')).toContainText('UNWRAPPING', { timeout: 5000 });

    await hostContext.close();
    for (const { ctx } of playerPages) await ctx.close();
  });
});

const H = require('./helpers');

// The door (core/door.ts): once the night has started a new name waits for the host; with Setup's "Ask me before
// anyone joins" that is so in the lobby too.
test('after the start a new name waits at the door: the host lets one in and turns one away', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser);
  const { contexts } = await H.joinPlayers(browser, roomCode, ['Alice', 'Bob']);
  const late = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    await expect(host.getByTestId('door')).toHaveCount(0);
    await H.startGame(host, roomCode);
    const knock = async (id, name) => {
      const p = await late.newPage();
      await p.goto(`${H.PLAYER_BASE}/player.html?room=${roomCode}&testId=${id}`);
      await p.locator('#player-name-input').fill(name);
      await p.getByTestId('join').click();
      await expect(p.getByTestId('door-waiting')).toContainText(`${name} is at the door`);
      await expect(p.locator('#game-screen')).toHaveCount(0);
      return p;
    };
    const cy = await knock(61, 'Cyril');
    const di = await knock(62, 'Dinah');
    const door = host.getByTestId('door');
    await expect(door).toContainText('Cyril');
    await expect(door).toContainText('Dinah');
    const g = await H.waitForGame(roomCode, (x) => (Object.keys(x.knocks || {}).length === 2 ? x : false), { label: 'two at the door' });
    expect(Object.keys(g.players)).toHaveLength(2);
    const [cyId, diId] = ['Cyril', 'Dinah'].map((n) => Object.keys(g.knocks).find((k) => g.knocks[k].name === n));
    // buttons a thumb can hit on the host's phone
    expect((await host.getByTestId(`admit-${cyId}`).boundingBox()).height).toBeGreaterThanOrEqual(44);
    await host.getByTestId(`admit-${cyId}`).click();
    await cy.waitForSelector('#game-screen', { state: 'visible' });
    await host.getByTestId(`turn-away-${diId}`).click();
    await expect(di.getByTestId('door-out')).toBeVisible();
    await expect(host.getByTestId('door')).toHaveCount(0);
    const after = await H.waitForGame(roomCode, (x) => (!x.knocks && Object.keys(x.players).length === 3 ? x : false), { label: 'one let in' });
    expect(Object.values(after.players).map((p) => p.name).sort()).toEqual(['Alice', 'Bob', 'Cyril']);
    // turned away: the phone forgot the seat it never had
    await di.reload();
    await expect(di.getByTestId('join')).toBeVisible();
  } finally {
    await late.close();
    for (const c of contexts) await c.close();
    await hostCtx.close();
  }
});

test('"Ask me before anyone joins": a name waits in the lobby until the host lets them in', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser, { 'join-approval': 'on' });
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    const p = await ctx.newPage();
    await p.goto(`${H.PLAYER_BASE}/player.html?room=${roomCode}&testId=71`);
    await p.locator('#player-name-input').fill('Edith');
    await p.getByTestId('join').click();
    await expect(p.getByTestId('door-waiting')).toContainText('letting people in one by one');
    await host.getByTestId('door').getByRole('button', { name: 'Let in' }).click();
    await p.waitForSelector('#game-screen', { state: 'visible' });
  } finally {
    await ctx.close();
    await hostCtx.close();
  }
});

test('the host removes a player in the lobby: that phone is out, and it cannot walk straight back in', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser);
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, ['Alice', 'Bob', 'Mallory']);
  try {
    const g = await H.waitForGame(roomCode, (x) => (Object.keys(x.players || {}).length === 3 ? x : false), { label: 'three in the lobby' });
    const mallory = Object.keys(g.players).find((id) => g.players[id].name === 'Mallory');
    await host.getByTestId('remove-player').selectOption(mallory);
    await host.getByTestId('remove-go').click();
    await host.getByRole('button', { name: 'Remove', exact: true }).last().click();      // the confirm
    await expect(pages.Mallory.getByTestId('door-out')).toBeVisible();
    await H.waitForGame(roomCode, (x) => (Object.keys(x.players).length === 2 ? x : false), { label: 'Mallory is out' });
    await expect(host.locator('#lobby-roster-list')).not.toContainText('Mallory');
    // back with the same code: now they wait at the door
    await pages.Mallory.getByRole('button', { name: 'Back to the start' }).click();
    await pages.Mallory.locator('#player-name-input').fill('Mallory');
    await pages.Mallory.getByTestId('join').click();
    await expect(pages.Mallory.getByTestId('door-waiting')).toBeVisible();
    await expect(host.getByTestId('door')).toContainText('Mallory');
  } finally {
    for (const c of contexts) await c.close();
    await hostCtx.close();
  }
});
