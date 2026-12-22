// @ts-check
// The AI critic's key is checked where it is typed, in Setup: a key the provider refuses is said so beside the field
// and does not go into a game; a good one is confirmed; no key at all still makes a game (the host judges).
// The test server's critic is the fake one, which refuses exactly one key.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const REFUSED = 'sk-refuse-me';

test('Setup checks the AI critic key as it is entered: refused, then accepted, then the game is made', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1366, height: 900 } });
  const host = await ctx.newPage();
  const errors = [];
  host.on('pageerror', (e) => errors.push(e.message));
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
    await host.getByTestId('setup-group-games').click();
    await host.locator('#setting-duel-app-draw_off').check();
    const key = host.locator('#setting-ai-critic-key'), status = host.getByTestId('ai-critic-key-status');
    await expect(status).toContainText('No key');
    await expect(host.getByTestId('ai-critic-key-check')).toBeDisabled();

    // a refused key: said so on leaving the field, and Create does not make a game with it
    await key.fill(REFUSED);
    await expect(status).toHaveText('Not checked yet.');
    await key.blur();
    await expect(status).toContainText('refused that key');
    await expect(key).toHaveAttribute('aria-invalid', 'true');
    await SF.showTab(host, 'rules');                                           // (on another step: Create comes back to the games)
    await host.getByTestId('create-game').click();
    await expect(key).toBeFocused();
    await expect(host.locator('#setup-screen')).toBeVisible();
    await expect(host.locator('#game-screen')).toBeHidden();
    await expect(status).toContainText('refused that key');
    if (process.env.SHOT_DIR) await host.screenshot({ path: `${process.env.SHOT_DIR}/key-refused.png` });

    // a key the provider accepts: the button asks, the line says so, and the key never shows
    await key.fill('sk-a-good-key-123');
    await expect(status).toHaveText('Not checked yet.');
    await host.getByTestId('ai-critic-key-check').click();
    await expect(status).toContainText('accepted this key');
    await expect(key).toHaveAttribute('type', 'password');
    await expect(host.locator('body')).not.toContainText('sk-a-good-key-123');
    if (process.env.SHOT_DIR) await host.screenshot({ path: `${process.env.SHOT_DIR}/key-accepted.png` });
    await host.getByTestId('create-game').click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    await expect(host.getByTestId('critic-status')).toContainText('Ready');
    await expect(host.getByTestId('critic-needs-key')).toHaveCount(0);
    // the room is put away and comes back with no key (a restart, or hours idle): this console gives it again
    const room = (await host.locator('#room-code-display').textContent()).trim();
    expect((await fetch(`${H.BASE}/debug/rooms/${room}/reload`, { method: 'POST' })).ok).toBe(true);
    await expect(host.getByTestId('critic-status')).toContainText('Ready', { timeout: 15000 });
    await expect(host.getByTestId('critic-needs-key')).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally { await ctx.close(); }
});

test('a refused key that was never checked is caught by Create itself; with no key the game is made as before', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1366, height: 900 } });
  const host = await ctx.newPage();
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
    await host.getByTestId('setup-group-games').click();
    await host.locator('#setting-duel-app-draw_off').check();
    const key = host.locator('#setting-ai-critic-key');
    await key.evaluate((el, v) => {                                             // typed, and Create pressed without ever leaving the field
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, v);
      el.dispatchEvent(new Event('input', { bubbles: true }));
    }, REFUSED);
    await host.getByTestId('create-game').dispatchEvent('click');
    await expect(host.getByTestId('ai-critic-key-status')).toContainText('refused that key');
    await expect(host.locator('#game-screen')).toBeHidden();
    await key.fill('');
    await host.getByTestId('create-game').click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
  } finally { await ctx.close(); }
});
