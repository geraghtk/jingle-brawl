// @ts-check
// Before a mini-game (the house default; the other specs switch it off): the instructions come up on
// the TV and on every phone, nobody starts until every player has pressed Ready, then a 3, 2, 1 and the
// game runs. The host can start without waiting. Whack-an-Elf's own intro waits the same way.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const lab = (r, gameId) => H.labStart(r.host, gameId);
const lifecycle = async (room) => (await H.dbGet(room, 'arena'))?.lifecycle;

test('a mini-game shows how to play and waits for every phone\'s Ready, then counts 3, 2, 1 and starts', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, { 'ready-check': 'on' });
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, ['Alice', 'Bob']);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    await lab(r, 'reindeer_ring_toss');

    // the TV: the game's name, how to play in numbered lines, who is ready (nobody yet)
    const brief = tv.getByTestId('arena-briefing');
    await expect(brief).toBeVisible();
    await expect(brief).toContainText('Reindeer Ring Toss');
    await expect(brief.getByTestId('briefing-how').locator('li')).toHaveCount(3);
    await expect(brief.getByTestId('briefing-how')).toContainText('Flick up on your phone');
    await expect(brief.getByTestId('briefing-wait')).toContainText('Waiting for Alice, Bob');
    await expect(brief.locator('.brief-roster li.ready')).toHaveCount(0);

    // a phone: the same instructions and its own button, not the game's controls yet
    const [alice, bob] = [pages.Alice, pages.Bob];
    await expect(alice.getByTestId('briefing-how')).toContainText('Flick up on your phone');
    await expect(alice.getByTestId('ringtoss-card')).toHaveCount(0);
    await alice.getByTestId('briefing-ready').click();
    await expect(alice.getByTestId('briefing-ready')).toHaveCount(0);
    await expect(alice.getByTestId('briefing-wait')).toContainText('Ready! Waiting for Bob');
    await expect(brief.locator('.brief-roster li.ready')).toHaveCount(1);
    await expect(brief.getByTestId('briefing-wait')).toContainText('Waiting for Bob');

    // it really waits: nothing has started
    await tv.waitForTimeout(2500);
    expect(await lifecycle(r.roomCode)).toBe('briefing');
    await expect(brief.getByTestId('briefing-count')).toHaveCount(0);

    // the last Ready: the count, then the game (the panel goes, the phones get their controls)
    await bob.getByTestId('briefing-ready').click();
    await expect(brief.getByTestId('briefing-count')).toBeVisible();
    await expect(bob.getByTestId('briefing-count')).toBeVisible();
    // the count stands by itself: the instructions and the roster have gone (a number laid over them was odd)
    await expect(brief.getByTestId('briefing-how')).toHaveCount(0);
    await expect(bob.getByTestId('briefing-how')).toHaveCount(0);
    if (process.env.READY_SHOTS) { await tv.screenshot({ path: `${process.env.READY_SHOTS}/count-tv.png` }); await bob.screenshot({ path: `${process.env.READY_SHOTS}/count-phone.png` }); }
    await H.waitForGame(r.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'the game started', timeout: 10000 });
    await expect(tv.getByTestId('arena-briefing')).toHaveCount(0);
    await expect(alice.getByTestId('arena-briefing')).toHaveCount(0);
    await expect(tv.getByTestId('ringtoss-stage')).toBeVisible();
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('the host can start without waiting; Whack-an-Elf\'s intro waits for Ready too', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, { 'ready-check': 'on' });
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, ['Alice', 'Bob', 'Charlie']);
  try {
    // nobody presses Ready: the console's own button starts the count
    await lab(r, 'pass_the_gremlin');
    await expect(pages.Alice.getByTestId('briefing-ready')).toBeVisible();
    expect(await lifecycle(r.roomCode)).toBe('briefing');
    await r.host.getByTestId('arena-start-now').click();
    await H.waitForGame(r.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'started by the host', timeout: 10000 });
    await expect(pages.Alice.getByTestId('arena-briefing')).toHaveCount(0);
    await r.host.getByTestId('lab-end').click();

    // a party game: its rules were always there; now it waits for the table instead of counting down
    await lab(r, 'whack_elf');
    for (const n of ['Alice', 'Bob', 'Charlie']) await expect(pages[n].getByTestId('party-ready-btn')).toBeVisible();
    await pages.Alice.getByTestId('party-ready-btn').click();
    await pages.Bob.getByTestId('party-ready-btn').click();
    await pages.Alice.waitForTimeout(2500);
    expect((await H.dbGet(r.roomCode, 'minigame')).phase).toBe('intro');           // Charlie is still reading
    await expect(pages.Alice.getByTestId('party-ready')).toContainText('Waiting for Charlie');
    await pages.Charlie.getByTestId('party-ready-btn').click();
    await H.waitForGame(r.roomCode, (g) => (g.minigame?.phase === 'playing' ? g : false), { label: 'whack started', timeout: 10000 });
    expect([...r.errors, ...phoneErrors]).toEqual([]);
  } finally {
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('uneven teams: the short team captain takes a bot helper on their phone; it plays, and never sits at the table', async ({ browser }) => {
  test.setTimeout(240000);
  const names = ['Alice', 'Bob', 'Charlie', 'Dana', 'Eli'];
  const t = await H.toArena(browser, {
    names, gift: 'Team Gift', gameName: 'Mecha Santa Mayhem',
    settings: { 'ready-check': 'on', 'vote-window': '0', 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-mecha_santa': 'on' },
  });
  const shot = async (page, name) => { if (process.env.SHOT_DIR) { await page.waitForTimeout(900); await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); } };
  try {
    const arena = await H.dbGet(t.roomCode, 'arena');
    expect(arena.lifecycle).toBe('briefing');
    expect(arena.participants).toHaveLength(6);                 // the bot is there from the start
    const capName = names.find((n) => t.p[n].id === arena.fill.captainId);
    expect([t.opener, t.bidder]).toContain(capName);
    const cap = t.pages[capName];
    const other = t.pages[names.find((n) => n !== capName)];

    // the captain's phone says who is helping and offers to play one short; everyone else reads it; nobody waits on a choice
    await expect(cap.getByTestId('briefing-fill')).toContainText('Your team is one short');
    await expect(cap.getByTestId('briefing-ready')).toBeVisible();
    await expect(other.getByTestId('briefing-fill')).toHaveCount(0);
    await expect(other.getByTestId('briefing-fill-note')).toContainText(`${capName}'s team is one short, so Bot `);
    await expect(t.tv.getByTestId('briefing-fill-note')).toContainText(`${capName}'s team is one short, so Bot `);
    await expect(t.host.getByTestId('now-playing')).toContainText(`is helping ${capName}'s team`);
    await shot(cap, 'fill-captain-phone'); await shot(other, 'fill-other-phone'); await shot(t.tv, 'fill-tv'); await shot(t.host, 'fill-console');

    // one short instead: the bot is gone from every roster; then back again
    await cap.getByTestId('briefing-fill-short').click();
    await expect(t.tv.getByTestId('briefing-fill-note')).toContainText(`${capName}'s team is playing one short`);
    await expect(t.tv.locator('.brief-roster li')).toHaveCount(5);
    await shot(cap, 'fill-captain-short');
    await cap.getByTestId('briefing-fill-bot').click();
    await expect(cap.getByTestId('briefing-fill-short')).toBeVisible();
    await expect(t.tv.locator('.brief-roster li')).toHaveCount(6);
    await expect(t.tv.locator('.brief-roster li.ready')).toContainText('Bot ');
    await expect(other.locator('.brief-roster li')).toHaveCount(6);
    await shot(cap, 'fill-captain-after'); await shot(t.tv, 'fill-tv-after');
    const after = await H.dbGet(t.roomCode, 'arena');
    expect(after.participants).toHaveLength(6);
    const bot = after.fill.bot.id;
    // never at the table: the room's players are the five people, and the console's list has no bot
    expect(Object.keys(await H.dbGet(t.roomCode, 'players'))).toHaveLength(5);
    await expect(t.host.locator('#connected-count')).toHaveText('5');
    await expect(t.host.getByTestId('now-playing')).not.toContainText('Someone');

    for (const n of names) await t.pages[n].getByTestId('briefing-ready').click();
    await H.waitForGame(t.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'the game started', timeout: 15000 });
    await expect(t.tv.getByTestId('mecha-stage')).toBeVisible();
    // the room plays the bot: once its teammates start stepping, it does its own jobs
    await expect.poll(async () => {
      for (const n of names) for (const leg of [0, 1]) {
        const b = t.pages[n].getByTestId(`mecha-leg-${leg}`);
        if (await b.count()) await b.first().dispatchEvent('pointerdown');
      }
      return (await H.dbGet(t.roomCode, 'arena')).pressed?.[bot] || 0;
    }, { timeout: 25000, intervals: [400] }).toBeGreaterThan(0);
    await shot(t.tv, 'fill-tv-playing'); await shot(cap, 'fill-captain-playing');
    // the host ends it: the bot goes with the game
    await t.host.getByTestId('arena-cancel').click();
    await t.host.getByTestId('dialog-confirm').click();
    await H.waitForGame(t.roomCode, (g) => (!g.arena ? g : false), { label: 'the game is gone', timeout: 15000 });
    expect(Object.keys(await H.dbGet(t.roomCode, 'players'))).not.toContain(bot);
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});
