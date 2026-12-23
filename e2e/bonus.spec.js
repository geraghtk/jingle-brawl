// Bonus rounds (web/src/core/bonus.ts): when the gifts are going fast the room plays one of the ticked games for
// Party points alone, between two turns. The host can stop one, switch them off, or ask for one.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const NAMES = ['Ann', 'Bo', 'Cy'];
const until = (roomCode, pred, opts) => H.waitForGame(roomCode, (x) => (pred(x) ? x : false), opts);

/** One turn with no duel: the one drawn names a gift, the others pass, the opener keeps it. */
async function quietTurn(roomCode, pages, gift) {
  const naming = await H.waitForTurnPhase(roomCode, 'naming');
  const p = await H.playersByName(roomCode);
  const drawn = NAMES.find((n) => p[n].id === naming.openerId);
  await pages[drawn].getByTestId('name-gift-input').fill(gift);
  await pages[drawn].getByTestId('name-gift-submit').click();
  await H.waitForTurnPhase(roomCode, 'bidding');
  for (const n of NAMES.filter((x) => x !== drawn)) await H.submitBid(pages[n], 0);
  await H.waitForTurnPhase(roomCode, 'reveal');
  await pages[drawn].getByTestId('keep-gift').click();
  return drawn;
}

test('a quiet game gets a bonus round between turns, for Party points only; the host can stop it, switch them off, and ask for one', async ({ browser }) => {
  test.setTimeout(150000);
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, { 'auto-draw': 'on', 'game-length': 'auto', 'tiebreaker-method': 'whack_elf' });
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
  const { tv, ctx: tvCtx } = await H.openTv(browser, roomCode);
  try {
    await H.startGame(host, roomCode);
    expect(typeof (await H.dbGet(roomCode, 'startedAt'))).toBe('number');
    // the console says where the game stands and what it aims for
    await expect(host.getByTestId('bonus-outlook')).toContainText('aiming for 30');
    await expect(host.getByTestId('bonus-length')).toHaveValue('-1');

    // the first gift goes with no duel: before the next name, the room plays a bonus round
    await quietTurn(roomCode, pages, 'Snow globe');
    let g = await until(roomCode, (x) => !!x.currentTurn?.bonus, { label: 'a bonus round', timeout: 20000 });
    expect(g.currentTurn).toMatchObject({ phase: 'minigame_party', bonus: { gameId: 'whack_elf' } });
    expect(g.minigame).toMatchObject({ type: 'whack_elf', minigameGoal: 'bonus', prize: 'points' });
    expect(Object.keys(g.gifts)).toHaveLength(1);                         // (no name was drawn in between)
    await expect(tv.locator('#phase-badge')).toContainText('BONUS ROUND');
    // every screen says it out loud, across the whole of it; then a band stays over the instructions
    for (const s of [tv, ...NAMES.map((n) => pages[n])]) await expect(s.getByTestId('bonus-splash')).toContainText('No gift at stake');
    for (const s of [tv, ...NAMES.map((n) => pages[n])]) {
      await expect(s.getByTestId('bonus-splash')).toHaveCount(0, { timeout: 8000 });
      await expect(s.getByTestId('bonus-band')).toContainText('Bonus round!');
    }

    // the host stops it: nothing is paid, and the next name is drawn
    await host.getByTestId('bonus-cancel').click();
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'naming', { label: 'the next name', timeout: 20000 });
    expect(Object.values(g.players).every((p) => !p.partyPoints && p.chips === 10)).toBe(true);

    // bonus rounds off from the console: the next quiet turn is followed by a name, not a game
    await host.getByTestId('bonus-length').selectOption('0');
    await expect(host.getByTestId('bonus-outlook')).toContainText('No bonus rounds');
    await quietTurn(roomCode, pages, 'Odd socks');
    g = await until(roomCode, (x) => x.currentTurn?.phase === 'naming' && Object.keys(x.gifts || {}).length === 2, { label: 'the third name', timeout: 20000 });
    expect(g.bonus.count).toBe(1);

    // and one on demand, asked for in the middle of a turn: it waits for the turn to end
    await host.getByTestId('bonus-now').click();
    await expect(host.getByTestId('bonus-queued')).toBeVisible();
    expect((await H.dbGet(roomCode, 'currentTurn')).phase).toBe('naming');
    await host.getByText('Manual Override').click().catch(() => {});
    const p = await H.playersByName(roomCode);
    const last = NAMES.find((n) => p[n].id === g.currentTurn.openerId);
    await pages[last].getByTestId('name-gift-input').fill('Soup ladle');
    await pages[last].getByTestId('name-gift-submit').click();
    await H.waitForTurnPhase(roomCode, 'bidding');
    for (const n of NAMES.filter((x) => x !== last)) await H.submitBid(pages[n], 0);
    await H.waitForTurnPhase(roomCode, 'reveal');
    await pages[last].getByTestId('keep-gift').click();
    // every gift is open, but the round was promised: it is played before the game ends, then the game ends by itself
    g = await until(roomCode, (x) => !!x.currentTurn?.bonus, { label: 'the round the host asked for', timeout: 20000 });
    expect(g.bonus.count).toBe(2);
    await host.getByTestId('bonus-cancel').click();
    await until(roomCode, (x) => x.phase === 'ended', { label: 'the game ended', timeout: 20000 });
    await H.assertInvariants(roomCode, 'after a game with bonus rounds');
    expect(errors).toEqual([]);
  } finally { for (const c of [hostCtx, tvCtx, ...contexts]) await c.close(); }
});
