// @ts-check
// Practice bots and the party games in the Game Lab: a host with one phone (or none) tries a game that
// needs a table. The bots are added in the lobby, play on the room server's clock, show on the TV like
// anyone else; and since 2026-11-24 they stay for the real game and play it.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

test('Whack-an-Elf from the Game Lab, one person against two practice bots: practice only, the bots score, nothing is won', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, {});
  const { pages, contexts } = await H.joinPlayers(browser, r.roomCode, ['Alice']);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  try {
    // the host adds two bots from the lab's picker: they are in the lobby, marked as bots, and ticked to play
    await r.host.getByTestId('lab-open').click();
    await r.host.getByTestId('lab-add-bot').click();
    await r.host.getByTestId('lab-add-bot').click();
    await expect(r.host.locator('[data-testid^="lab-player-Bot "]')).toHaveCount(2);
    for (const box of await r.host.locator('[data-testid^="lab-player-Bot "]').all()) await expect(box).toBeChecked();
    await expect(tv.locator('#lobby-roster-list')).toContainText('Bot');
    const players = await H.dbGet(r.roomCode, 'players');
    const bots = Object.keys(players).filter((id) => players[id].isBot);
    expect(bots).toHaveLength(2);

    // Whack-an-Elf is on the list (it is not one of the runtime's games); everyone picked plays
    await r.host.getByTestId('lab-game').selectOption('whack_elf');
    await r.host.getByTestId('lab-start').click();
    await expect(tv.getByTestId('whack-stage')).toContainText('Practice');
    await expect(pages.Alice.getByTestId('party-card')).toContainText('Practice');
    await expect(tv.locator('#phase-badge')).toContainText('GAME LAB');
    expect((await H.dbGet(r.roomCode, '')).phase).toBe('lobby');

    // playing: the bots' scores climb on the TV's race
    await H.dbPatch(r.roomCode, { 'minigame/phaseEndsAt': Date.now() });
    await expect(tv.getByTestId(`whack-racer-${bots[0]}`)).toBeVisible();
    await expect.poll(async () => {
      const s = (await H.dbGet(r.roomCode, 'minigame/scores')) || {};
      return bots.every((b) => (s[b]?.score || 0) > 0);
    }, { timeout: 20000 }).toBe(true);
    await expect(pages.Alice.getByTestId('whack-score')).toBeVisible();

    // the end: results stay up, nobody won anything, the host can play again or leave
    await H.dbPatch(r.roomCode, { 'minigame/phaseEndsAt': Date.now() });
    await expect(tv.getByTestId('whack-stage')).toContainText('Practice: nothing won', { timeout: 15000 });
    await expect(pages.Alice.getByTestId('party-card')).toContainText('Practice: nothing won');
    await expect(r.host.getByTestId('lab-again').first()).toBeVisible();
    const after = await H.dbGet(r.roomCode, 'players');
    for (const p of Object.values(after)) { expect(p.partyPoints || 0).toBe(0); expect(p.chips).toBe(players[Object.keys(players)[0]].chips); }
    await r.host.getByTestId('lab-end').first().click();
    await expect(tv.locator('#lobby-roster-list')).toBeVisible();

    // back in the lobby the bots are still at the table, and with them one person can start a real game
    await expect(r.host.locator('#btn-start-game')).toBeEnabled();
  } finally {
    await tvCtx.close();
    for (const c of contexts) await c.close();
    await r.hostCtx.close();
  }
});

test('bots alone run the Great Gift Conveyor on the TV: the factory shows who works each machine, and the sleigh fills', async ({ browser }) => {
  test.setTimeout(150000);
  const r = await H.createGame(browser, {});
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  const errors = [];
  tv.on('pageerror', (e) => errors.push(e.message));
  try {
    await H.labStart(r.host, 'gift_conveyor', { bots: 4 });

    // each line is a factory: a machine per station with its sign and its worker, toys on the belt
    await expect(tv.getByTestId('conveyor-stage')).toBeVisible();
    for (const team of ['A', 'B']) {
      await expect(tv.getByTestId(`conveyor-zone-${team}-0`)).toContainText('Wheels');
      await expect(tv.getByTestId(`conveyor-zone-${team}-3`)).toContainText('Bow');
      await expect(tv.getByTestId(`conveyor-zone-${team}-0`)).toContainText('Bot ');
      await expect(tv.getByTestId(`conveyor-toy-${team}-0`)).toBeVisible();
    }

    // the bots build toys: a delivery lands a gift on that team's sleigh
    let state;
    await expect.poll(async () => {
      state = (await H.dbGet(r.roomCode, 'arena/state')) || { teams: [] };
      return state.teams.some((t) => t.delivered > 0);
    }, { timeout: 70000, intervals: [500] }).toBe(true);
    const ahead = state.teams.find((t) => t.delivered > 0);
    await expect(tv.getByTestId(`conveyor-sleigh-${ahead.teamId}`).locator('.cvf-gift').first()).toBeVisible();
    await expect(tv.getByTestId(`conveyor-sleigh-${ahead.teamId}`)).toContainText('of 8');
    expect(errors).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
  }
});

test('Sketch-Off fills the screens: the phone is the pad, and the TV shows the drawings growing with no names, then the gallery', async ({ browser }) => {
  test.setTimeout(150000);
  const r = await H.createGame(browser, {});
  const { pages, contexts } = await H.joinPlayers(browser, r.roomCode, ['Alice']);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  try {
    await H.labStart(r.host, 'sketch_off', { bots: 2 });
    // full screen on the TV like the other games: the prompt first
    await expect(tv.getByTestId('party-full')).toBeVisible();
    await expect(tv.getByTestId('sketch-stage')).toContainText('Everyone draws');
    await H.dbPatch(r.roomCode, { 'minigame/phaseEndsAt': Date.now() });

    // drawing: an easel each, nothing on them yet; the phone's pad takes the screen
    await expect(tv.getByTestId('sketch-wall').locator('.sk-easel')).toHaveCount(3);
    const pad = pages.Alice.getByTestId('sketch-pad');
    await expect(pad).toBeVisible();
    const view = pages.Alice.viewportSize(), box = await pad.boundingBox();
    expect(box.width).toBeGreaterThan(view.width * 0.9);                  // as wide as the phone
    expect(Math.abs(box.width - box.height)).toBeLessThan(2);             // and square

    // Alice draws a line: within a couple of seconds it is on the TV's wall, on an easel with no name
    await pages.Alice.mouse.move(box.x + box.width * 0.2, box.y + box.height * 0.2);
    await pages.Alice.mouse.down();
    await pages.Alice.mouse.move(box.x + box.width * 0.8, box.y + box.height * 0.7, { steps: 8 });
    await pages.Alice.mouse.up();
    await expect.poll(async () => !!(await H.dbGet(r.roomCode, 'minigame/live'))?.[Object.keys(await H.dbGet(r.roomCode, 'players')).find((id) => !id.startsWith('bot_'))], { timeout: 8000 }).toBe(true);
    await expect(tv.getByTestId('sketch-wall').locator('.sk-easel:not(.done) .sk-paper > img')).toHaveCount(1, { timeout: 8000 });
    await expect(tv.getByTestId('sketch-wall')).not.toContainText('Alice');
    await expect(tv.getByTestId('sketch-wall')).not.toContainText('Bot ');
    // another phone never gets it: Alice's own view carries no wall and no snapshots
    const mine = await pages.Alice.evaluate(() => document.body.innerHTML.includes('sk-wall'));
    expect(mine).toBe(false);

    // she hands in; the bots too (they draw a scribble); then the gallery fills the TV, numbered
    await pages.Alice.getByTestId('sketch-done').click();
    await expect(tv.getByTestId('sketch-gallery').locator('.sk-paper > img')).toHaveCount(3, { timeout: 60000 });
    expect(await H.dbGet(r.roomCode, 'minigame/live')).toBeFalsy();                       // the snapshots are thrown away
    const tile = await tv.getByTestId('sketch-gallery').locator('.sk-paper').first().boundingBox();
    expect(tile.height).toBeGreaterThan(900 * 0.45);                                      // three drawings: one big row
    // ...with a margin: no drawing touches the edge of the wall (they used to reach the frame of the TV)
    const wall = await tv.getByTestId('sketch-gallery').boundingBox();
    for (const paper of await tv.getByTestId('sketch-gallery').locator('.sk-paper').all()) {
      const b = await paper.boundingBox(), m = wall.height * 0.02;
      expect(b.x - wall.x).toBeGreaterThan(m); expect(wall.x + wall.width - (b.x + b.width)).toBeGreaterThan(m);
      expect(b.y - wall.y).toBeGreaterThan(m); expect(wall.y + wall.height - (b.y + b.height)).toBeGreaterThan(m);
    }
    await expect(pages.Alice.locator('.pg-gallery figure')).toHaveCount(3);
  } finally {
    await tvCtx.close();
    for (const c of contexts) await c.close();
    await r.hostCtx.close();
  }
});

test('a whole game with bots: the host adds them on the lobby card, they stay at Start, bid by themselves, and a bot\'s duel is a coin toss the room makes', async ({ browser }) => {
  test.setTimeout(200000);
  // (duel pick off and no app games, as the helpers set it: so a duel with a bot in it can only be the coin toss)
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, { 'vote-window': '0' });
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, ['Kevin']);
  const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
  try {
    // one person cannot start alone; three bots from the lobby card make a table
    await expect(host.locator('#btn-start-game')).toBeDisabled();
    for (let i = 0; i < 3; i++) await host.getByTestId('lobby-add-bot').click();
    await expect(host.locator('#lobby-roster-list .roster-row')).toHaveCount(4);
    await expect(tv.locator('#lobby-roster-list')).toContainText('Bot');
    await expect(host.locator('#btn-start-game')).toBeEnabled();
    await H.startGame(host, roomCode);
    const g0 = await H.dbGet(roomCode, '');
    const bots = Object.keys(g0.players).filter((id) => g0.players[id].isBot);
    expect(bots).toHaveLength(3);                                          // still here: they used to leave at Start
    expect(new Set(Object.values(g0.players).map((p) => p.chips)).size).toBe(1);

    // a turn: the bots' sealed bids come in by themselves (each after a moment's thought)
    const turn = await H.drawGift(host, roomCode, 'A Bot-Proof Gift');
    const opener = turn.openerId || turn.activePlayerId;
    const me = Object.keys(g0.players).find((id) => !g0.players[id].isBot);
    if (opener !== me) await H.submitBid(pages.Kevin, 1);
    const bidders = Object.keys(g0.players).filter((id) => id !== opener);
    await H.waitForGame(roomCode, (g) => bidders.every((id) => g.currentTurn?.bids?.[id] != null), { label: 'every bot has bid', timeout: 45000 });
    await H.revealBids(host);
    // whatever follows (a bot keeps its gift, fights or yields, a duel): the turn finishes without anyone pressing for a
    // bot. The host presses only the host's own buttons; a duel with a bot in it is tossed by the room.
    const pressed = new Set();
    const until = Date.now() + 130000;   // (bots think for a few seconds each, like people)
    for (;;) {
      const g = await H.dbGet(roomCode, '');
      const t = g.currentTurn;
      if (!t) break;
      if (Date.now() > until) throw new Error(`the turn never finished: ${JSON.stringify(t).slice(0, 400)}`);
      // a duel starts when its duellists are ready: the bots always are, Kevin presses his own Ready
      const ready = pages.Kevin.getByTestId('duel-ready');
      if (await ready.isVisible().catch(() => false)) await ready.click({ timeout: 3000 }).catch(() => {});   // (a limit: the button goes when the duel starts)
      // Kevin is the Opener: he presses whichever choice his phone offers (Keep with no bids, Fight with more than one;
      // a single bidder's duel starts with no choice at all). Never a wait for a button the game is right not to show:
      // that wait had no end, and timed this test out whenever Kevin was drawn and a bot bid.
      else if (t.phase === 'reveal' && t.openerId === me && !pressed.has('k')) {
        for (const name of [/Keep My Gift/i, /Fight/i]) {
          const b = pages.Kevin.getByRole('button', { name }).first();
          if (await b.isVisible().catch(() => false)) { pressed.add('k'); await b.click({ timeout: 3000 }).catch(() => pressed.delete('k')); break; }
        }
        await host.waitForTimeout(300);
      }
      else if (t.phase === 'reprisal' && t.reprisalPlayerId === me && !pressed.has('r')) { const b = pages.Kevin.getByRole('button', { name: /Skip Reprisal/i }); if (await b.isVisible().catch(() => false)) { pressed.add('r'); await b.click({ timeout: 3000 }).catch(() => pressed.delete('r')); } else await host.waitForTimeout(300); }
      else await host.waitForTimeout(300);
    }
    const g1 = await H.dbGet(roomCode, '');
    expect(H.invariantErrors(g1)).toEqual([]);
    expect(errors).toEqual([]);
  } finally {
    await tvCtx.close();
    await hostCtx.close();
    for (const c of contexts) await c.close();
  }
});
