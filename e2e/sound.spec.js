// @ts-check
// Sound on a shared screen nobody has touched. In a file of its own: a trace reads the page, which counts as touching
// it, and tracing can only be switched off for a whole file.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

test.use({ trace: 'off' });

test('a shared screen nobody has clicked asks for a click, not "On"; that click lets the sound in and does not turn it off', async ({ browser, playwright }) => {
  // (the suite's browser plays sound without a touch; a guest's Chrome does not)
  const strict = await playwright.chromium.launch({ args: ['--autoplay-policy=document-user-activation-required'] });
  const r = await H.createGame(browser, {});
  const { ctx, tv, errors } = await H.openTv(strict, r.roomCode);
  try {
    const settled = (page) => page.waitForTimeout(2500);             // (looking at a page through Playwright counts as touching it)
    await settled(tv);
    const sound = tv.getByTestId('sound-toggle');
    await expect(sound).toContainText('Click for sound');
    if (process.env.SHOT_DIR) await tv.screenshot({ path: `${process.env.SHOT_DIR}/sound-held.png` });
    await sound.click();
    await expect(sound).toContainText('On');
    expect(await tv.evaluate(() => localStorage.getItem('jb_muted'))).not.toBe('1');
    await sound.click();                                              // (from then on it is a switch)
    await expect(sound).toContainText('Off');
    // a click anywhere else lets it in too
    await sound.click();
    await tv.close();
    const again = await ctx.newPage();
    await again.goto(`${H.BASE}/tv.html?room=${r.roomCode}`);
    await settled(again);
    await expect(again.getByTestId('sound-toggle')).toContainText('Click for sound');
    await again.mouse.click(5, 5);
    await expect(again.getByTestId('sound-toggle')).toContainText('On');
    expect([...r.errors, ...errors]).toEqual([]);
  } finally { await strict.close(); await r.hostCtx.close(); }
});
