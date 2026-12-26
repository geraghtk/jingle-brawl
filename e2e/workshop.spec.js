// @ts-check
// Some Assembly Required on real pages: the Game Lab lists it, a phone's pad walks that player on the
// shared screen, its one button takes a part and says so, and the rooms fill the window.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

test('Some Assembly Required: from the Game Lab, the pad walks and the button does the job', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, {});
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, ['Alice', 'Bob']);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    const p = await H.playersByName(r.roomCode), me = p.Alice.id, alice = pages.Alice;
    await r.host.getByTestId('lab-open').click();
    await expect(r.host.locator('#lab-game option[value="toy_workshop"]')).toHaveText(/Some Assembly Required/);
    await r.host.getByTestId('lab-game').selectOption('toy_workshop');
    await r.host.getByTestId('lab-start').click();
    await expect(tv.getByTestId('ws-stage').first()).toBeVisible({ timeout: 20000 });
    const elf = tv.getByTestId('ws-elf-' + me), use = alice.getByTestId('ws-use'), x = async () => Number(await elf.getAttribute('data-x'));
    await expect(elf).toBeAttached();

    // push left until the shelves stop her; the button now offers a part
    const from = await x(), b = await alice.getByTestId('ws-pad').boundingBox();
    await alice.mouse.move(b.x + b.width / 2, b.y + b.height / 2);
    await alice.mouse.down();
    await alice.mouse.move(b.x + b.width / 2 - 60, b.y + b.height / 2, { steps: 3 });
    await expect(use).toHaveAttribute('data-job', 'part', { timeout: 10000 });
    await alice.mouse.up();
    expect(await x()).toBeLessThan(from - 5);
    const at = await x();
    await use.click();
    await expect(use).toHaveAttribute('data-job', 'throw');
    await expect(alice.getByTestId('ws-in-hand')).toBeVisible();
    await expect(alice.getByTestId('ws-word')).toHaveText(/'s bench$|needs it now$/);
    await expect(tv.getByTestId('ws-order-A').locator('.ws-order')).toHaveCount(2);
    const mine = (/** @type {any} */ s) => s.teams.flatMap((t) => t.floor.things || []).filter((t) => (t.by || []).includes(me));
    await expect.poll(async () => mine((await H.arena(r.roomCode)).state).length).toBe(1);
    expect(Math.abs((await x()) - at)).toBeLessThan(6);                          // (let go: she stands still)

    // the arrow keys walk her too
    const was = await x();
    await alice.keyboard.down('ArrowRight');
    await expect.poll(x).toBeGreaterThan(was + 5);
    await alice.keyboard.up('ArrowRight');

    // the rooms fill the window, whatever its shape, and the scoreboard covers neither order
    for (const [width, height] of [[1920, 1080], [1536, 730], [1280, 800]]) {
      await tv.setViewportSize({ width, height });
      await expect.poll(async () => { const b = await tv.locator('.ws-field > image').first().boundingBox(); return [b.x, b.y, b.x + b.width, b.y + b.height].map(Math.round); }).toEqual([0, 0, width, height]);
      const hud = await tv.locator('.ws-hud').boundingBox(), red = await tv.getByTestId('ws-order-A').locator('.ws-order').last().boundingBox(), green = await tv.getByTestId('ws-order-B').locator('.ws-order').first().boundingBox();
      expect(red.x + red.width).toBeLessThanOrEqual(hud.x);
      expect(green.x).toBeGreaterThanOrEqual(hud.x + hud.width);
    }
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});
