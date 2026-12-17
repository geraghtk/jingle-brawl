// A classic exchange (web/src/core/classic.ts): open or steal with no bids, played through the real screens. Plain
// classic moves a gift at once; classic with duels makes the thief win it, and a thief who loses opens a new gift.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

/** Make a game in one of the classic styles (Setup's first step), with the room drawing by hand. */
async function classicGame(browser, style, names) {
  const ctx = await H.quietNotice(await browser.newContext({ viewport: { width: 1440, height: 900 } }));
  const host = await ctx.newPage();
  const errors = [];
  host.on('pageerror', (e) => errors.push(`HOST: ${e.message}`));
  await host.goto(`${H.BASE}/host.html`);
  await host.locator('.setup-tabs').waitFor();
  await expect(host.getByTestId('style-yuleduel')).toHaveAttribute('aria-checked', 'true');   // (the full game unless the host says otherwise)
  await host.getByTestId(`style-${style}`).click();
  await SF.showTab(host, 'games');
  if (style === 'classic') await expect(host.getByTestId('setup-no-games')).toBeVisible();   // (no duels: nothing to pick)
  else await SF.setRoomGames(host, 'Thumb War');
  await SF.walkSetup(host);
  // (the room draws by hand here; where the setting sits depends on the game: plain classic has no Duels group)
  // Show all opens every group this game has, and Close all shuts them (it used to do nothing in a classic game)
  const all = host.getByTestId('setup-open-all');
  await expect(host.locator('#setting-steal-limit')).toBeHidden();
  await all.click();
  await expect(all).toHaveText('Close all');
  await expect(host.locator('#setting-steal-limit')).toBeVisible();
  await all.click();
  await expect(host.locator('#setting-steal-limit')).toBeHidden();
  await all.click();
  await host.locator('#setting-auto-draw').selectOption('off');
  if (style !== 'classic') { await host.locator('#setting-vote-window').selectOption('0'); await host.locator('#setting-duel-pick').selectOption('off'); }
  await host.getByTestId('create-game').click();
  await host.waitForSelector('#game-screen', { state: 'visible' });
  const roomCode = (await host.locator('#room-code-display').textContent()).trim();
  const joined = await H.joinPlayers(browser, roomCode, names);
  await H.startGame(host, roomCode);
  return { host, roomCode, ...joined, hostErrors: errors, contexts: [ctx, ...joined.contexts] };
}
/** Wait for the room to be in a state, and give the game back. */
const until = (roomCode, pred, opts) => H.waitForGame(roomCode, (x) => (pred(x) ? x : false), opts);
const nameOf = (drawn) => Object.values(drawn.players).find((p) => p.id === drawn.id).name;
const pageOf = (pages, players, id) => pages[Object.values(players).find((p) => p.id === id).name];
/** The host draws; the one drawn is returned (their phone, their id). */
async function draw(host, roomCode, pages) {
  await host.getByTestId('draw').click();
  const g = await until(roomCode, (x) => !!x.currentTurn, { label: 'a turn' });
  const players = await H.playersByName(roomCode);
  return { id: g.currentTurn.activePlayerId, page: pageOf(pages, players, g.currentTurn.activePlayerId), phase: g.currentTurn.phase, players };
}
async function nameIt(page, roomCode, name) {
  await page.getByTestId('name-gift-input').fill(name);
  await page.getByTestId('name-gift-submit').click();
  return until(roomCode, (x) => Object.values(x.gifts || {}).some((g) => g.name === name), { label: `${name} opened` });
}

test('plain classic: open, steal, the one robbed opens, the last swap, and an ending with no scores', async ({ browser }) => {
  test.setTimeout(120000);
  const { host, roomCode, pages, errors, hostErrors, contexts } = await classicGame(browser, 'classic', ['Ann', 'Bo', 'Cy']);
  try {
    const { tv, ctx: tvCtx } = await H.openTv(browser, roomCode);
    contexts.push(tvCtx);
    // no chips anywhere on a phone
    for (const p of Object.values(pages)) await expect(p.locator('.chip-count')).toHaveCount(0);

    // the first one drawn has nothing to steal: they name a gift, and the turn is over (no bidding)
    const one = await draw(host, roomCode, pages);
    expect(one.phase).toBe('naming');
    await expect(one.page.getByTestId('name-gift-submit')).toHaveText(/^\s*That's it\s*$/);
    let g = await nameIt(one.page, roomCode, 'Llama slippers');
    await until(roomCode, (x) => !x.currentTurn, { label: 'turn over' });
    const firstGift = Object.keys(g.gifts)[0];

    // the second chooses: the shared screen and the phones say so, and the holder is warned
    const two = await draw(host, roomCode, pages);
    expect(two.phase).toBe('classic_choice');
    await expect(tv.locator('#phase-badge')).toContainText('OPEN OR STEAL');
    await expect(tv.locator('.tvs-gifttile')).toHaveCount(1);
    await expect(one.page.getByTestId('classic-at-risk')).toContainText('Llama slippers');
    await expect(two.page.getByTestId('classic-title')).toHaveText('Your go');
    await expect(two.page.getByTestId(`classic-take-${firstGift}`)).toContainText('Steal');
    await two.page.getByTestId(`classic-take-${firstGift}`).click();
    // it is theirs at once, and the one robbed (nothing else to take) opens
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'naming', { label: 'naming' });
    expect(g.gifts[firstGift].ownerId).toBe(two.id);
    expect(g.gifts[firstGift].steals).toBe(1);
    expect(g.currentTurn.openerId).toBe(one.id);
    await nameIt(one.page, roomCode, 'Soup ladle');
    await until(roomCode, (x) => !x.currentTurn, { label: 'turn over' });

    // the third opens (the console presses for them), and the first player drawn gets the last swap
    const three = await draw(host, roomCode, pages);
    expect(three.phase).toBe('classic_choice');
    await host.getByText('Manual Override').click();
    await host.getByTestId('override-classic-open').click();
    await expect(host.locator('#card-party-score')).toHaveCount(0);   // (plain classic keeps no score)
    await until(roomCode, (x) => x.currentTurn?.phase === 'naming', { label: 'naming' });
    await nameIt(three.page, roomCode, 'Odd socks');
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'classic_final', { label: 'classic_final' });
    expect(g.currentTurn.activePlayerId).toBe(one.id);
    await expect(tv.locator('#phase-badge')).toContainText('THE LAST SWAP');
    await expect(one.page.getByTestId('classic-title')).toHaveText('The last swap is yours');
    await one.page.getByTestId(`classic-take-${firstGift}`).click();   // swap the ladle for the slippers
    g = await until(roomCode, (x) => !x.currentTurn, { label: 'swapped' });
    expect(g.gifts[firstGift].ownerId).toBe(one.id);
    await H.assertInvariants(roomCode, 'after the last swap');
    expect(Object.values(g.players).every((p) => !!p.giftId)).toBe(true);

    // the ending: who got what, no podium, no scores
    await host.getByTestId('end-game').click();
    await host.getByTestId('dialog-confirm').click();
    await until(roomCode, (x) => x.phase === 'ended', { label: 'ended' });
    await expect(tv.locator('.recap, [data-testid=recap]')).toHaveCount(0);
    await expect(tv.getByTestId('tv-held-list')).toContainText('Llama slippers');
    await expect(tv.getByTestId('tv-held-list').locator('li')).toHaveCount(3);
    expect([...errors, ...hostErrors]).toEqual([]);
  } finally { for (const c of contexts) await c.close(); }
});

test('classic with duels: a steal is a duel; the thief who loses opens a new gift, the thief who wins takes it', async ({ browser }) => {
  test.setTimeout(120000);
  const { host, roomCode, pages, errors, hostErrors, contexts } = await classicGame(browser, 'classic_duels', ['Ann', 'Bo', 'Cy']);
  try {
    const one = await draw(host, roomCode, pages);
    let g = await nameIt(one.page, roomCode, 'Llama slippers');
    await until(roomCode, (x) => !x.currentTurn, { label: 'turn over' });
    const gift = Object.keys(g.gifts)[0];

    // the second goes for it: a duel, with nothing moved yet and no chips in it
    const two = await draw(host, roomCode, pages);
    await expect(two.page.getByTestId(`classic-take-${gift}`)).toContainText('Duel for it');
    await two.page.getByTestId(`classic-take-${gift}`).click();
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'duel', { label: 'duel' });
    expect(g.currentTurn).toMatchObject({ challengerId: two.id, defenderId: one.id, giftId: gift, pot: 0 });
    expect(g.gifts[gift].ownerId).toBe(one.id);
    // the holder wins: the thief opens a new gift instead
    await H.declareWinner(host, nameOf(one), { keepVerdict: true });
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'naming', { label: 'naming' });
    expect(g.currentTurn.openerId).toBe(two.id);
    expect(g.gifts[gift].ownerId).toBe(one.id);
    expect(g.gifts[gift].steals || 0).toBe(0);
    await nameIt(two.page, roomCode, 'Soup ladle');
    await until(roomCode, (x) => !x.currentTurn, { label: 'turn over' });

    // the third goes for it and wins: the gift is theirs, and the one robbed has their go
    const three = await draw(host, roomCode, pages);
    await three.page.getByTestId(`classic-take-${gift}`).click();
    await until(roomCode, (x) => x.currentTurn?.phase === 'duel', { label: 'duel' });
    await H.declareWinner(host, nameOf(three), { keepVerdict: true });
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'classic_choice' && x.currentTurn.activePlayerId === one.id, { label: 'the robbed one chooses' });
    expect(g.gifts[gift]).toMatchObject({ ownerId: three.id, steals: 1, naughtyLevel: 0 });
    expect(g.players[three.id].chips).toBe(g.players[one.id].chips);   // no pot, no dividend
    expect(g.players[three.id].duelWins).toBe(1);
    await expect(one.page.getByTestId('classic-title')).toHaveText('You were robbed. Your go.');
    await expect(one.page.getByTestId(`classic-take-${gift}`)).toHaveCount(0);   // (not straight back)
    await H.assertInvariants(roomCode, 'after a won steal');
    expect([...errors, ...hostErrors]).toEqual([]);
  } finally { for (const c of contexts) await c.close(); }
});
