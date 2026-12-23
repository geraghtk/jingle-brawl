// Fights over a present are in person (settings.fightGames, core/duelgame.ts): Setup starts there, a fight runs from the
// bid to the verdict with no phone game in it, and the phones' games keep the bonus rounds, which pay.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const NAMES = ['Ann', 'Bo', 'Cy'];
const shot = H.shotter('SHOT_DIR');

test('Setup starts with fights in person, the no-props games ticked, and what is in the house adds more', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const host = await ctx.newPage();
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.showTab(host, 'games');
    const tick = (name) => host.locator(`[data-room-game="${name}"]`);
    await expect(host.locator('#setting-fight-games')).toHaveValue('room');
    await expect(tick('Thumb War')).toBeChecked();
    await expect(host.getByTestId('setup-games-lead')).toContainText('in person');
    await expect(host.locator('#sg-phone-h')).toHaveText('On your phones: ties and bonus rounds');
    // a game that needs two things waits for both, and goes when one does
    await host.getByTestId('handy-cups').check();
    await expect(tick('Cup Stack')).toBeChecked();
    await expect(host.locator('[data-room-game="Snowball in a Cup"]:checked')).toHaveCount(0);
    await host.getByTestId('handy-balls').check();
    await expect(tick('Snowball in a Cup')).toBeChecked();
    await shot(host, 'setup-games');
    await host.getByTestId('setup-handy').scrollIntoViewIfNeeded();
    await shot(host, 'setup-handy');
    await host.getByTestId('handy-balls').uncheck();
    await expect(host.locator('[data-room-game="Snowball in a Cup"]:checked')).toHaveCount(0);
    await expect(tick('Cup Stack')).toBeChecked();
    await SF.walkSetup(host);
    await host.getByRole('button', { name: /Create New Game/i }).click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const s = await H.dbGet((await host.locator('#room-code-display').textContent()).trim(), 'settings');
    expect(s.fightGames).toBe('room');
    expect(s.duelGames.split('\n')).toEqual(expect.arrayContaining(['Thumb War', 'Cup Stack']));
    expect(s.duelAppGames).toContain('whack_elf');
  } finally { await ctx.close(); }
});

test('an in-person fight from the bid to the verdict: no phone game on the list, its steps on the shared screen, and Naughty in words', async ({ browser }) => {
  const t = await H.setupTable(browser, NAMES, { 'fight-games': 'room', 'duel-pick': 'defender', 'phone-games': 'all', 'duel-games': 'Thumb War\nArm Wrestle' });
  try {
    await H.startGame(t.host, t.roomCode);
    const turn = await H.drawGift(t.host, t.roomCode, 'Snow globe');
    const p = await H.playersByName(t.roomCode);
    const opener = NAMES.find((n) => p[n].id === turn.openerId), [bidder, watcher] = NAMES.filter((n) => n !== opener);
    await expect(t.pages[bidder].getByTestId('bid-naughty')).toHaveText('Not naughty yet · costs 1 to challenge');
    await shot(t.pages[bidder], 'phone-bid'); await shot(t.tv, 'tv-bid');
    await H.submitBid(t.pages[bidder], 2); await H.submitBid(t.pages[watcher], 0);
    await H.revealBids(t.host);
    await H.clickStartDuel(t.host);
    const d = t.pages[opener];
    await expect(d.getByTestId('duel-game-1')).toHaveText('Arm Wrestle');
    await expect(d.getByTestId('duel-game-2')).toHaveCount(0);            // (the phones' games are all ticked, and none is here)
    await d.getByTestId('duel-game-0').click();
    await expect(t.tv.getByTestId('duel-game-steps').locator('li')).toHaveCount(3, { timeout: 10000 });
    await t.tv.waitForTimeout(1200);
    await shot(t.tv, 'tv-fight'); await shot(d, 'phone-fight');
    expect(await H.dbGet(t.roomCode, 'roomPlayed')).toEqual(['Thumb War']);
    await H.declareWinner(t.host, opener);
    await expect(d.locator('#your-gift-naughty')).toHaveText('Naughty 2 · costs 3 to challenge', { timeout: 15000 });
    await shot(d, 'phone-naughty'); await shot(t.host, 'console-naughty');
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});

test('a bonus round of Pass the Gremlin plays until one is left, and pays', async ({ browser }) => {
  test.setTimeout(120000);
  const t = await H.setupTable(browser, NAMES, { 'duel-app-pass_the_gremlin': 'on', 'game-length': 'auto', 'auto-draw': 'on' });
  try {
    await H.startGame(t.host, t.roomCode);
    await H.waitForTurnPhase(t.roomCode, 'naming');
    // (asked for while a name is up: it waits for the turn, so end the turn)
    const naming = await H.dbGet(t.roomCode, 'currentTurn'), p = await H.playersByName(t.roomCode);
    const drawn = NAMES.find((n) => p[n].id === naming.openerId);
    await t.pages[drawn].getByTestId('name-gift-input').fill('Odd socks');
    await t.pages[drawn].getByTestId('name-gift-submit').click();
    await H.waitForTurnPhase(t.roomCode, 'bidding');
    for (const n of NAMES.filter((x) => x !== drawn)) await H.submitBid(t.pages[n], 0);
    await H.waitForTurnPhase(t.roomCode, 'reveal');
    await t.pages[drawn].getByTestId('keep-gift').click();
    await H.waitForGame(t.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'the Gremlin', timeout: 30000 });
    await expect(t.tv.getByTestId('gremlin-tv-round')).toContainText('Last one standing · 3 left', { timeout: 15000 });
    await expect(t.tv.getByTestId('bonus-splash')).toHaveCount(0, { timeout: 10000 });
    await shot(t.tv, 'tv-last-3'); await shot(t.pages.Ann, 'phone-last-3');
    let two = false;
    for (let i = 0; i < 60; i++) {
      const a = await H.arena(t.roomCode);
      if (a?.lifecycle !== 'active' || a.result) break;
      if (!two && Object.keys(a.state.out || {}).length === 1 && a.state.stage === 'holding') { two = true; await t.tv.waitForTimeout(700); await shot(t.tv, 'tv-last-2'); }
      if (a.deadlines?.some((x) => x.id === 'doom')) await H.dueNow(t.roomCode, a);
      await t.tv.waitForTimeout(400);
    }
    const g = await H.waitForGame(t.roomCode, (x) => (Object.values(x.players).some((q) => q.partyPoints) ? x : false), { label: 'the points', timeout: 20000 });
    await shot(t.tv, 'tv-last-end');
    expect(Object.values(g.players).map((q) => q.partyPoints || 0).sort()).toEqual([0, 2, 3]);
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});
