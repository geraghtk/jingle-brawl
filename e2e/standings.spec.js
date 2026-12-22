// @ts-check
// The Party Score on the shared screen through a game (core/standings.ts): the opening word when the game starts,
// the board between turns with who moved, and who leads, on their seat in the rail.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const shot = async (page, name) => { if (process.env.SHOT_DIR) await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); };

test('the opening word stays on the shared screen until the host presses Continue; then the board comes up when scores move, with who climbed, and the leader is marked on their seat', async ({ browser }) => {
  test.setTimeout(120000);
  const t = await H.setupTable(browser, ['Alice', 'Bob', 'Charlie', 'Dana']);
  try {
    const { host, tv, roomCode } = t;
    await host.getByRole('button', { name: /Start Game/i }).click();
    await H.waitForGame(roomCode, (g) => g.phase === 'main', { label: 'main phase' });

    // the opening word: what the Party Score is for, and the host moves on
    const intro = tv.getByTestId('tv-intro');
    await expect(intro).toContainText('Play for Party MVP');
    await expect(intro).toContainText('half a point each time you pick the winner');
    await expect(intro).toContainText('1 point, win or lose');
    await expect(tv.getByTestId('tv-leader')).toHaveCount(0);                // nobody has a point yet
    await tv.waitForTimeout(900);
    await shot(tv, 'intro-tv');
    expect(await tv.evaluate(() => document.documentElement.scrollHeight <= innerHeight)).toBe(true);
    await expect(host.getByTestId('intro-card')).toBeVisible();
    await shot(host, 'intro-console');
    await host.getByTestId('intro-continue').click();
    await expect(intro).toHaveCount(0);
    await expect(host.getByTestId('intro-card')).toHaveCount(0);

    // scores move (as a mini-game or a duel would move them): the room puts the board up
    const p = await H.playersByName(roomCode);
    await H.dbPatch(roomCode, { [`players/${p.Bob.id}/partyPoints`]: 3, [`players/${p.Dana.id}/partyPoints`]: 1 });
    const board = tv.getByTestId('tv-standings');
    await expect(board).toBeVisible({ timeout: 8000 });
    const row = (n) => tv.getByTestId(`tv-standing-${p[n].id}`);
    await expect(row('Bob')).toContainText('+3');
    await expect(row('Bob').locator('.tvs-board-moved.up, .tvs-board-moved.down')).toHaveCount(0);   // the first board: nobody has moved
    await expect(tv.locator('.tvs-board-row').first()).toContainText('Bob');
    const leadOn = (n) => tv.locator(`#players-grid [data-player-id="${p[n].id}"]`).getByTestId('tv-leader');
    await expect(leadOn('Bob')).toContainText('In the lead');
    await expect(leadOn('Bob')).toContainText('3');
    await expect(tv.getByTestId('tv-leader')).toHaveCount(1);
    await tv.waitForTimeout(900);
    await shot(tv, 'standings-first');
    // it leaves by itself, and the screen is back between turns
    await expect(board).toHaveCount(0, { timeout: 12000 });
    await expect(leadOn('Bob')).toBeVisible();

    // Dana overtakes Bob: the board says who climbed and who fell
    await H.dbPatch(roomCode, { [`players/${p.Dana.id}/partyPoints`]: 4.5, [`players/${p.Alice.id}/duelsFought`]: 1 });
    await expect(board).toBeVisible({ timeout: 8000 });
    await expect(tv.locator('.tvs-board-row').first()).toContainText('Dana');
    await expect(row('Dana').locator('.tvs-board-moved.up')).toHaveText('1');
    await expect(row('Dana')).toContainText('+3.5');
    await expect(row('Bob').locator('.tvs-board-moved.down')).toHaveText('1');
    await expect(leadOn('Dana')).toContainText('4.5');
    await expect(leadOn('Bob')).toHaveCount(0);
    await tv.waitForTimeout(900);
    await shot(tv, 'standings-moved');
    for (const loc of await tv.locator('.tvs-board-row').all()) {
      const box = await loc.boundingBox();
      expect(box.y + box.height).toBeLessThanOrEqual(900);
    }
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally {
    await t.close();
  }
});
