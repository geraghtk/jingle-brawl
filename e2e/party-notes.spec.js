// @ts-check
// What a real party asked for (Kevin's second list): a bid button that says what it sends, the loser of a duel choosing
// which gift to keep, and in a team game the team and the job before Ready, a demonstration beside the instructions, a
// colour for each job, and controls that never move.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const shot = async (page, name) => { if (process.env.SHOT_DIR) await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); };
const box = async (loc) => { const b = await loc.boundingBox(); return b && { x: Math.round(b.x), y: Math.round(b.y), w: Math.round(b.width), h: Math.round(b.height) }; };

test('the bid button says what it will send, asks to be pressed, and nothing looks picked before it is', async ({ browser }) => {
  const t = await H.setupTable(browser, ['Alice', 'Bob', 'Charlie']);
  try {
    const { host, roomCode, pages } = t;
    await H.startGame(host, roomCode);
    const turn = await H.drawGift(host, roomCode, 'A Bid Gift');
    const p = await H.playersByName(roomCode);
    const bidder = ['Alice', 'Bob', 'Charlie'].find((n) => p[n].id !== turn.openerId);
    const page = pages[bidder], seal = page.getByTestId('seal-bid');
    await expect(seal).toHaveText(/Pick a bid, or Pass/);
    await expect(seal).toBeDisabled();
    await expect(page.locator('#bid-quick-buttons button.selected')).toHaveCount(0);   // (Pass used to look chosen from the start)
    const before = await box(seal);
    await page.getByTestId('bid-0').click();
    await expect(seal).toHaveText(/Confirm: pass/);
    await expect(seal).toBeEnabled();
    await expect(seal).toHaveClass(/mo-ask/);
    await expect(page.getByTestId('bid-unsent')).toHaveText('Not sent yet. Press Confirm.');
    expect(await box(seal)).toEqual(before);                                            // nothing moved when the line came up
    expect((await H.dbGet(roomCode, 'currentTurn')).bids ?? null).toBeNull();           // and nothing has been sent
    await shot(page, 'bid-confirm-pass');
    await page.getByTestId('bid-2').click();
    await expect(seal).toHaveText(/Confirm: bid 2/);
    await shot(page, 'bid-confirm-2');
    await seal.click();
    await H.waitForGame(roomCode, (g) => (g.currentTurn?.bids?.[p[bidder].id]?.amount === 2 ? g : false), { label: 'the bid is in' });
    await expect(page.getByTestId('bid-unsent')).toHaveCount(0);
    expect([...t.errors, ...t.phoneErrors]).toEqual([]);
  } finally { await t.close(); }
});

test('the loser of a duel who has a gift of their own chooses which to keep; the other goes to the Misfit pile', async ({ browser }) => {
  test.setTimeout(90000);
  const t = await H.setupTable(browser, ['Alice', 'Bob', 'Charlie', 'Dana']);
  try {
    const { host, tv, roomCode, pages } = t;
    await H.startGame(host, roomCode);
    const p = await H.playersByName(roomCode);
    // Charlie opened the Mug and yielded; Alice (Fuzzy socks) and Bob (A candle) duel for it
    await H.dbPatch(roomCode, {
      'gifts/gA': { name: 'Fuzzy socks', ownerId: p.Alice.id, naughtyLevel: 0 }, 'gifts/gB': { name: 'A candle', ownerId: p.Bob.id, naughtyLevel: 0 },
      'gifts/gC': { name: 'Mug', ownerId: p.Charlie.id, naughtyLevel: 0 },
      [`players/${p.Alice.id}/giftId`]: 'gA', [`players/${p.Bob.id}/giftId`]: 'gB', [`players/${p.Charlie.id}/giftId`]: 'gC',
      currentTurn: { phase: 'duel', giftId: 'gC', openerId: p.Charlie.id, activePlayerId: p.Charlie.id, challengerId: p.Bob.id, defenderId: p.Alice.id, isYieldDuel: true, yieldingOpener: p.Charlie.id, pot: 2,
        bids: { [p.Alice.id]: { amount: 2, submittedAt: 1 }, [p.Bob.id]: { amount: 2, submittedAt: 2 } } },
    });
    await H.declareWinner(host, 'Bob');
    await H.waitForTurnPhase(roomCode, 'keep_choice');
    // Bob has the Mug; nothing else has moved; Alice is asked, on her own phone
    const card = pages.Alice.getByTestId('keep-card');
    await expect(card).toContainText('Which gift do you keep?', { timeout: 15000 });
    await expect(pages.Alice.getByTestId('keep-own')).toContainText('Fuzzy socks');
    await expect(pages.Alice.getByTestId('keep-theirs')).toContainText('A candle');
    await expect(pages.Alice.getByTestId('keep-clock')).toContainText('you keep your own');
    await expect(pages.Bob.getByTestId('keep-card')).toHaveCount(0);
    await expect(pages.Dana.locator('#status-card')).toContainText('Alice is choosing a gift');
    await expect(tv.locator('#turn-panel')).toContainText('Alice keeps one', { timeout: 15000 });   // (after the verdict)
    await expect(tv.locator('#turn-panel')).toContainText('Fuzzy socks');
    await expect(tv.locator('#turn-panel')).toContainText('A candle');
    await expect(host.getByTestId('override-keep-own')).toHaveCount(1);   // (the host can choose for them: folded under Manual Override)
    expect(await tv.evaluate(() => document.documentElement.scrollHeight <= innerHeight)).toBe(true);
    await shot(tv, 'keep-tv'); await shot(pages.Alice, 'keep-phone'); await shot(host, 'keep-console');
    let g = await H.dbGet(roomCode, '');
    expect(g.gifts.gA.ownerId).toBe(p.Alice.id);
    expect(g.players[p.Bob.id].giftId).toBe('gC');
    // she takes the candle: her socks go to the pile, and the shared screen says who hands what
    await pages.Alice.getByTestId('keep-theirs').click();
    g = await H.waitForGame(roomCode, (x) => (!x.currentTurn ? x : false), { label: 'the turn is over' });
    expect(g.gifts.gA.ownerId).toBe('misfit');
    expect(g.players[p.Alice.id].giftId).toBe('gB');
    await expect(tv.locator('body')).toContainText('Bob hands A candle to Alice');
    await expect(tv.locator('body')).toContainText('Alice puts the Fuzzy socks on the Misfit pile');
    // and why that is not the end of them
    await expect(tv.getByTestId('handover-why')).toHaveText('To the Misfit pile with the Fuzzy socks. Unloved for now. Somebody is taking them home later, like it or not.');
    await shot(tv, 'misfit-why-tv');
    const strip = await tv.getByTestId('handover-strip').boundingBox();
    expect(strip.x >= 0 && strip.x + strip.width <= 1600 && strip.y + strip.height <= 900).toBe(true);
    expect([...t.errors, ...t.phoneErrors, ...t.tvErrors]).toEqual([]);
  } finally { await t.close(); }
});

test('a team game: team and job before Ready, a demonstration on the shared screen, a colour per job, and buttons that never move', async ({ browser }) => {
  test.setTimeout(180000);
  const names = ['Alice', 'Bob', 'Cara', 'Dan'];
  const r = await H.createGame(browser, { 'ready-check': 'on' });
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, names);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    await H.labStart(r.host, 'mecha_santa');
    // before Ready: every phone says its team, its teammate and its job, in words of its own
    for (const n of names) {
      const you = pages[n].getByTestId('briefing-you');
      await expect(you).toContainText(/You are on Team [AB] with /, { timeout: 15000 });
      await expect(you).toContainText('Your job:');
    }
    await pages.Alice.waitForTimeout(2500);                                              // (the lines have come up)
    await shot(pages.Alice, 'briefing-phone-team');
    // the shared screen: the roster a team to a column with each job, and the game being played beside the instructions
    await expect(tv.getByTestId('briefing-teams').locator('.brief-team')).toHaveCount(2);
    await expect(tv.locator('[data-testid^="briefing-job-"]').first()).toContainText(/leg|Balance|Arms/);
    const demo = tv.getByTestId('demo');
    await expect(demo).toBeVisible();
    await expect(demo.locator('canvas')).toBeVisible();
    await expect(tv.getByTestId('demo-caption')).toContainText(/LEGS|ARMS|BALANCE|BOTH legs/, { timeout: 30000 });
    await shot(tv, 'briefing-tv-demo');
    // everything on the instructions is inside the picture: the rules, the demonstration, both teams
    for (const sel of ['[data-testid=briefing-how]', '[data-testid=demo]', '[data-testid=briefing-teams]', '[data-testid=briefing-wait]']) {
      const b = await tv.locator(sel).boundingBox();
      expect(b && b.y >= 0 && b.y + b.height <= 900, sel).toBe(true);
    }
    expect(await tv.evaluate(() => document.documentElement.scrollHeight <= innerHeight)).toBe(true);
    await expect(tv.getByTestId('mecha-stage')).toHaveCount(1);                          // (the demo's: the real stage waits for the count)

    for (const n of names) await pages[n].getByTestId('briefing-ready').click();
    await H.waitForGame(r.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'the race is on', timeout: 20000 });
    await expect(tv.getByTestId('demo')).toHaveCount(0);
    // a phone's buttons are its job's colour, and they stay exactly where they are while the game goes on
    const view = (await H.dbGet(r.roomCode, 'arena')).state;
    const COLORS = ['rgb(47, 155, 255)', 'rgb(255, 138, 61)', 'rgb(138, 92, 246)', 'rgb(255, 197, 61)'];
    const p = await H.playersByName(r.roomCode);
    const jobsOf = (id) => view.teams.flatMap((t) => t.crew.map((who, k) => (who.includes(id) ? k : -1))).filter((k) => k >= 0);
    const mine = jobsOf(p.Alice.id);
    expect(mine.length).toBe(2);                                                        // a team of two: two jobs each
    const pad = { 0: 'mecha-leg-0', 1: 'mecha-leg-1', 2: 'mecha-lean-left', 3: 'mecha-smash' };
    for (const k of mine) await expect(pages.Alice.getByTestId(pad[k])).toHaveCSS('background-color', COLORS[k]);
    const pads = pages.Alice.locator('.ms-pad');
    const where = async () => Promise.all((await pads.all()).map((l) => box(l)));
    const first = await where();
    // the robot is driven for a while (steps, a stumble or two, whatever comes): messages come and go above the buttons
    for (let i = 0; i < 14; i++) {
      for (const n of names) { const b = pages[n].locator('.ms-pad:not([disabled])').first(); if (await b.count()) await b.dispatchEvent('pointerdown').catch(() => {}); }
      await tv.waitForTimeout(450);
      expect(await where(), `after ${i + 1} presses`).toEqual(first);
    }
    await shot(pages.Alice, 'mecha-phone-colours');
    // the shared screen says whose move it is: a job's chip is lit while it is wanted
    await expect.poll(async () => tv.locator('.ms-job.due').count(), { timeout: 10000 }).toBeGreaterThan(0);
    await shot(tv, 'mecha-tv-due');
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close(); await r.hostCtx.close(); for (const c of contexts) await c.close();
  }
});

test('Nutcracker Knockout is demonstrated beside its instructions: the haymaker stands still, and the dodge is named', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, { 'ready-check': 'on' });
  const { contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, ['Alice', 'Bob']);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    await H.labStart(r.host, 'nutcracker_knockout');
    const demo = tv.getByTestId('demo'), caption = tv.getByTestId('demo-caption');
    await expect(demo).toBeVisible({ timeout: 15000 });
    await expect(demo).toHaveAttribute('data-demo-game', 'nutcracker_knockout');
    // the beat to learn: the wind-up is held still under its caption, then the dodge
    await expect(caption).toContainText('HAYMAKER', { timeout: 30000 });
    await expect(caption).toHaveClass(/held/);
    await shot(tv, 'demo-knockout-haymaker');
    await expect(caption).toContainText('DODGES', { timeout: 15000 });
    await tv.waitForTimeout(600);
    await shot(tv, 'demo-knockout-dodge');
    // it plays round again (the first caption comes back), and nothing of it reaches the room
    await expect(caption).toContainText('Two robots', { timeout: 30000 });
    expect((await H.dbGet(r.roomCode, 'arena')).lifecycle).toBe('briefing');
    for (const sel of ['[data-testid=briefing-how]', '[data-testid=demo]', '[data-testid=briefing-wait]']) {
      const b = await tv.locator(sel).boundingBox();
      expect(b && b.y >= 0 && b.y + b.height <= 900, sel).toBe(true);
    }
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close(); await r.hostCtx.close(); for (const c of contexts) await c.close();
  }
});

// each demonstration stages the thing to learn and holds the picture on it under a caption that says what just happened
for (const [gameId, word] of [['toy_workshop', 'Caught!'], ['reindeer_ring_toss', 'Short. A faster flick throws further.'], ['gift_conveyor', 'fits the wrong piece'], ['elf_tower_wars', 'BIG ONE'], ['pass_the_gremlin', 'Passed!'], ['north_pole_snowboard_cross', 'lean into it']]) {
  test(`${gameId} is demonstrated beside its instructions: its staged moment is held under its caption, and everything fits the screen`, async ({ browser }) => {
    test.setTimeout(120000);
    const names = ['Alice', 'Bob', 'Cara', 'Dan'];
    const r = await H.createGame(browser, { 'ready-check': 'on' });
    const { contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, names);
    const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
    try {
      await H.labStart(r.host, gameId);
      const demo = tv.getByTestId('demo');
      await expect(demo).toBeVisible({ timeout: 20000 });
      await expect(demo).toHaveAttribute('data-demo-game', gameId);
      await expect(tv.getByTestId('demo-caption')).toContainText(word, { timeout: 40000 });
      await expect(tv.getByTestId('demo-caption')).toHaveClass(/held/);
      await shot(tv, `demo-${gameId}-moment`);
      await tv.waitForTimeout(6000);                                                  // (well into it: things are moving)
      await shot(tv, `demo-${gameId}`);
      for (const sel of ['[data-testid=briefing-how]', '[data-testid=demo]', '[data-testid=briefing-wait]']) {
        const b = await tv.locator(sel).boundingBox();
        expect(b && b.y >= 0 && b.y + b.height <= 900, sel).toBe(true);
      }
      expect((await H.dbGet(r.roomCode, 'arena')).lifecycle).toBe('briefing');         // the real game has not started
      expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
    } finally {
      await tvCtx.close(); await r.hostCtx.close(); for (const c of contexts) await c.close();
    }
  });
}

// "We shouldn't be changing button size or positions during the games: people get used to where they are and press
// them without looking" (Kevin's party). Every control a phone shows at the start is where it was, and the size it
// was, at every later look, whatever the game says above it meanwhile. (Mecha Santa has its own check above.)
for (const [gameId, card] of [['nutcracker_knockout', 'robot-card'], ['elf_tower_wars', 'tp-card'], ['north_pole_snowboard_cross', 'snowcross-card'], ['reindeer_ring_toss', 'ringtoss-card']]) {
  test(`${gameId}: a phone's controls stay exactly where they are all game long`, async ({ browser }) => {
    test.setTimeout(120000);
    const names = gameId === 'nutcracker_knockout' ? ['Alice', 'Bob'] : ['Alice', 'Bob', 'Cara', 'Dan'];   // (a duel of two)
    const r = await H.createGame(browser, {});
    const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, names);
    try {
      await H.labStart(r.host, gameId);
      await H.waitForGame(r.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'the game is on', timeout: 20000 });
      const players = (await H.dbGet(r.roomCode, 'arena')).participants;
      const p = await H.playersByName(r.roomCode);
      const who = names.find((n) => players.includes(p[n].id));                       // somebody who is playing it
      const page = pages[who];
      await expect(page.getByTestId(card)).toBeVisible({ timeout: 15000 });
      await page.waitForTimeout(1500);                                                // (the game's own opening has passed)
      const where = () => page.evaluate((id) => Object.fromEntries([...document.querySelectorAll(`[data-testid="${id}"] button[data-testid]`)]
        .filter((b) => b.getClientRects().length).map((b) => { const q = b.getBoundingClientRect(); return [b.dataset.testid, [Math.round(q.x), Math.round(q.y), Math.round(q.width), Math.round(q.height)]]; })), card);
      const first = await where();
      expect(Object.keys(first).length, 'it has controls').toBeGreaterThan(0);
      for (let i = 0; i < 12; i++) {
        // everybody presses something of the game's own, so things happen (hits, stumbles, words that come and go)
        for (const n of names) {
          const b = pages[n].locator(`[data-testid="${card}"] button[data-testid]:not([disabled])`).first();
          if (await b.count()) { await b.dispatchEvent('pointerdown', {}, { timeout: 800 }).catch(() => {}); await b.dispatchEvent('pointerup', {}, { timeout: 800 }).catch(() => {}); }
        }
        await page.waitForTimeout(500);
        const now = await where();
        for (const [id, at] of Object.entries(first)) if (now[id]) expect(now[id], `${id} after ${i + 1} looks`).toEqual(at);
      }
      expect([...r.errors, ...phoneErrors]).toEqual([]);
    } finally {
      await r.hostCtx.close(); for (const c of contexts) await c.close();
    }
  });
}
