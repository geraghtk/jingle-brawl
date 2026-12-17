const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const shot = H.shotter('CUP_SHOTS');

test('two phones join a cup, keep their seats and see the same final podium', async ({ browser, page }) => {
  test.setTimeout(90000);
  await page.goto('/');
  await expect(page.locator('.hm-mini-card')).toContainText('Just here for the games');
  const notice = page.getByRole('button', { name: 'OK', exact: true });
  if (await notice.isVisible()) await notice.click();
  const card = page.locator('.hm-mini-card');
  const actions = page.locator('.hm-actions');
  const areas = await Promise.all([card.boundingBox(), actions.boundingBox()]);
  expect(areas[0].y).toBeGreaterThanOrEqual(areas[1].y + areas[1].height);
  await shot(card, 'mini-games');
  await page.getByRole('link', { name: 'Host a cup', exact: true }).click();
  await page.getByRole('button', { name: 'This is the shared screen' }).click();
  const code = await page.locator('.practice-code').innerText();
  const phones = [];
  for (const name of ['Avery', 'Sam']) {
    const phone = await browser.newPage({ viewport: { width: 390, height: 844 } });
    phones.push(phone);
    await phone.goto('/');
    await phone.locator('.hm-bar-join').click();
    await expect(phone.locator('#join-code')).toBeInViewport();
    await phone.locator('#join-code').fill(code);
    await phone.locator('#join-form button').click();
    await phone.getByLabel('Your name').fill(name);
    await phone.getByRole('button', { name: 'Pair controller' }).click();
    await expect(page.getByText(new RegExp('Players:.*' + name))).toBeVisible();
  }
  const [host, guest] = phones;
  await expect(guest.getByRole('button', { name: 'Start cup' })).toHaveCount(0);
  // the host picks how many rounds: three to begin with, and the list of rounds follows the number
  await expect(host.getByTestId('cup-rounds')).toHaveValue('3');
  await host.getByTestId('cup-rounds').selectOption('5');
  await expect(host.getByLabel('Round 5')).toBeVisible();
  await host.getByTestId('cup-rounds').selectOption('3');
  await expect(host.getByLabel('Round 4')).toHaveCount(0);
  for (let i = 1; i <= 3; i++) await host.getByLabel('Round ' + i).selectOption('whack_elf');
  await host.getByRole('button', { name: 'Start cup' }).click();
  const roster = (await H.dbGet(code, 'cup')).players;
  for (let round = 1; round <= 3; round++) {
    await expect.poll(async () => (await H.dbGet(code, 'cup')).round).toBe(round);
    const mg = await H.dbGet(code, 'minigame');
    // Shorten the clock and post final scores. The room computes its ordinary Whack result and Cup standings.
    await H.dbPut(code, 'minigame', { ...mg, phase: 'playing', phaseEndsAt: Date.now(), scores: { [roster[0]]: { score: 6, final: true }, [roster[1]]: { score: 1, final: true } } });
    await expect(page.getByRole('heading', { name: round === 3 ? 'Cup podium' : 'Cup standings' })).toBeVisible({ timeout: 20000 });
    await host.reload();
    await expect(host.locator('.cup-standings')).toContainText((round * 3) + ' pts');
    if (round < 3) await host.getByRole('button', { name: 'Start round ' + (round + 1) }).click();
  }
  for (const name of ['Avery','Sam']) await expect(page.locator('.cup-standings')).toContainText(name);
  await expect(guest.locator('.cup-standings')).toContainText('9 pts');
  await shot(page, 'podium');
  await Promise.all(phones.map(phone => phone.close()));
});
