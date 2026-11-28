// @ts-check
// The host does not push the turn along (Kevin, 2026-11-27: "check all host touch points and eval whether they're
// needed"): the bids reveal themselves once everyone has bid, and a duel starts when its two duelists press Ready on
// their phones. The console's buttons are still there as overrides.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

test('a turn with no host presses after the draw: the bids reveal themselves, the duelists start their duel', async ({ browser }) => {
  test.setTimeout(90000);
  const NAMES = ['Alice', 'Bob', 'Cleo'];
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser);
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
  try {
    await H.startGame(host, roomCode);
    const turn = await H.drawGift(host, roomCode, 'Ready Gift');
    const p = await H.playersByName(roomCode);
    const opener = H.openerNameOf(turn, p);
    const [bidder, other] = NAMES.filter((n) => n !== opener);
    await H.submitBid(pages[bidder], 2);
    await H.submitBid(pages[other], 0);
    // nobody presses Reveal: the room does, a moment after the last bid
    await H.waitForTurnPhase(roomCode, 'reveal');
    // one bid: the bidder and the opener each get Ready; the spectator does not
    await expect(pages[bidder].getByTestId('duel-ready')).toBeVisible();
    await expect(pages[opener].getByTestId('duel-ready')).toBeVisible();
    await expect(pages[other].getByTestId('duel-ready')).toHaveCount(0);
    await expect(host.getByTestId('duel-ready-line')).toContainText('Waiting for');
    await pages[bidder].getByTestId('duel-ready').click();
    await expect(pages[bidder].getByTestId('duel-ready-wait')).toContainText('Waiting for');
    expect((await H.dbGet(roomCode, 'currentTurn')).phase).toBe('reveal');     // one is not enough
    await pages[opener].getByTestId('duel-ready').click();
    const duel = await H.waitForTurnPhase(roomCode, 'duel');
    expect(duel.challengerId).toBe(p[bidder].id);
    expect(duel.defenderId).toBe(p[opener].id);
    expect(errors).toEqual([]);
  } finally {
    await hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('the room draws the next name and the person drawn names their gift on their phone; with everyone holding a gift the night ends by itself', async ({ browser }) => {
  test.setTimeout(90000);
  const NAMES = ['Alice', 'Bob'];
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, { 'auto-draw': 'on' });
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
  try {
    await H.startGame(host, roomCode);
    // nobody presses Draw: a name comes out of the sack by itself, and that phone asks what they unwrapped
    const naming = await H.waitForTurnPhase(roomCode, 'naming');
    const p = await H.playersByName(roomCode);
    const drawn = NAMES.find((n) => p[n].id === naming.openerId);
    const other = NAMES.find((n) => n !== drawn);
    await expect(pages[other].getByTestId('name-gift-input')).toHaveCount(0);
    await expect(host.getByTestId('host-name-gift')).toBeAttached();          // (the host may name it for them)
    await pages[drawn].getByTestId('name-gift-input').fill('Snow globe');
    await pages[drawn].getByTestId('name-gift-submit').click();
    const bidding = await H.waitForTurnPhase(roomCode, 'bidding');
    expect((await H.dbGet(roomCode, `gifts/${bidding.giftId}`)).name).toBe('Snow globe');
    // the other passes, the opener keeps it; the next name is drawn by itself
    await H.submitBid(pages[other], 0);
    await H.waitForTurnPhase(roomCode, 'reveal');
    await pages[drawn].getByTestId('keep-gift').click();
    const second = await H.waitForTurnPhase(roomCode, 'naming');
    expect(second.openerId).toBe(p[other].id);
    await pages[other].getByTestId('name-gift-input').fill('Board game');
    await pages[other].getByTestId('name-gift-submit').click();
    await H.waitForTurnPhase(roomCode, 'bidding');
    await H.submitBid(pages[drawn], 0);
    await H.waitForTurnPhase(roomCode, 'reveal');
    await pages[other].getByTestId('keep-gift').click();
    // everyone holds a gift: the finale, with no End Game press
    await H.waitForGame(roomCode, (g) => g.phase === 'ended', { label: 'the night ended by itself', timeout: 15000 });
    expect(errors).toEqual([]);
  } finally {
    await hostCtx.close();
    for (const c of contexts) await c.close();
  }
});
