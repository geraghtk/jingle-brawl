// @ts-check
// The Game Lab: from the lobby, the host tries Reindeer Ring Toss on the real phones and the TV,
// with no gift, bids or duel. The result stays on the screens; nothing is won (no Party points, no
// chips); the host plays again, then goes back to the lobby and starts the real game.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const NAMES = ['Alice', 'Bob'];
const endStage = H.endStage;

/** Run the clock out: every pending deadline of the lab game falls due now, until it's over. */
async function runOut(room, page) {
  for (let i = 0; i < 80; i++) {
    const a = await H.dbGet(room, 'arena');
    if (!a || a.lifecycle === 'completed' || a.lifecycle === 'cancelled') return a;
    // (Some Assembly Required goes by the bell in its own state, and ticks till then)
    if (a.gameId === 'toy_workshop' && a.state?.endsAt > Date.now()) await H.dbPut(room, 'arena/state/endsAt', Date.now());
    await H.dueNow(room, a);
    await page.waitForTimeout(250);
  }
  throw new Error('the lab game never finished');
}

/** A brisk flick straight up the phone's flick surface (pointer events at a finger's pace). */
const flick = (page) => page.getByTestId('ringtoss-pad').evaluate((pad) => new Promise((done) => {
  const r = pad.getBoundingClientRect(), x0 = r.left + r.width / 2, y0 = r.bottom - 120, dist = 0.45 * window.innerHeight;
  const fire = (type, f) => pad.dispatchEvent(new PointerEvent(type, { bubbles: true, pointerId: 9, pointerType: 'touch', isPrimary: true, clientX: x0, clientY: y0 - dist * f }));
  fire('pointerdown', 0);
  let k = 0;
  const step = () => { k++; const f = Math.min(1, (k * 16) / 100); fire(f >= 1 ? 'pointerup' : 'pointermove', f); if (f >= 1) done(); else setTimeout(step, 16); };
  setTimeout(step, 16);
}));

test('the Game Lab: a mini-game from the lobby, practice only, play again, back to the lobby', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, {});
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, NAMES);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  try {
    const chipsBefore = Object.fromEntries(Object.entries(await H.dbGet(r.roomCode, 'players')).map(([id, p]) => [id, p.chips]));

    // the host picks the game; two players: head to head by default
    await H.labStart(r.host, 'reindeer_ring_toss', { mode: 'direct_duel' });
    await expect(r.host.getByTestId('lab-modal')).toBeHidden();

    // the phones and the TV play it; the room is still in the lobby
    for (const n of NAMES) await expect(pages[n].getByTestId('ringtoss-card')).toBeVisible();
    await expect(tv.getByTestId('ringtoss-stage')).toBeVisible();
    await expect(tv.locator('#phase-badge')).toContainText('GAME LAB');
    const g1 = await H.dbGet(r.roomCode, '');
    expect(g1.phase).toBe('lobby');
    expect(g1.arena).toMatchObject({ gameId: 'reindeer_ring_toss', mode: 'direct_duel', lifecycle: 'active' });
    const first = g1.arena.instanceId;

    // a throw with the buttons, then run the clock out: the result stays on the screens
    const alice = pages.Alice;
    await alice.getByTestId('ringtoss-controls-toggle').click();
    await alice.getByTestId('ringtoss-hold').dispatchEvent('pointerdown');
    await alice.waitForTimeout(400);
    await alice.getByTestId('ringtoss-hold').dispatchEvent('pointerup');
    await expect.poll(async () => ((await H.dbGet(r.roomCode, 'arena')).state.throws || []).length).toBe(1);
    for (let i = 0; i < 8; i++) {
      const a = await H.dbGet(r.roomCode, 'arena');
      if (a.lifecycle === 'completed') break;
      await endStage(r.roomCode);
      await r.host.waitForTimeout(600);
    }
    await expect(r.host.getByTestId('lab-again')).toBeVisible({ timeout: 10000 });
    await r.host.waitForTimeout(1500);                                      // no hand-off comes along
    const g2 = await H.dbGet(r.roomCode, '');
    expect(g2.arena?.lifecycle).toBe('completed');
    expect(g2.phase).toBe('lobby');
    for (const [id, p] of Object.entries(g2.players)) {
      expect(p.chips).toBe(chipsBefore[id]);
      expect(p.partyPoints || 0).toBe(0);
    }

    // play again: a fresh game, same set-up
    await r.host.getByTestId('lab-again').click();
    await expect.poll(async () => (await H.dbGet(r.roomCode, 'arena'))?.instanceId).not.toBe(first);
    expect((await H.dbGet(r.roomCode, 'arena')).lifecycle).toBe('active');

    // the replay's first ring flies its whole arc on the TV (a stale frame loop once timed it from the
    // last game's ring #1, so it was "already down" and just appeared): many frames, real movement
    await alice.getByTestId('ringtoss-controls-toggle').click();     // back to flicking: the whole screen
    const arc = tv.evaluate(() => new Promise((done) => {
      const ys = []; const t0 = performance.now();
      // (the rings in the air are drawn on a canvas, which says where each is this frame: ui/ringtoss/FxCanvas.tsx)
      const f = () => { const r = (document.querySelector('[data-testid="ringtoss-fx"]').flights || [])[0]; if (r) ys.push(r.y); if (performance.now() - t0 < 2500) requestAnimationFrame(f); else done(ys); };
      requestAnimationFrame(f);
    }));
    await flick(alice);
    const ys = await arc;
    expect(ys.length).toBeGreaterThan(20);
    expect(new Set(ys.map((y) => Math.round(y))).size).toBeGreaterThan(15);
    expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(100);    // it rose and fell, not a dot

    // back to the lobby (stops it), then the real game starts as usual
    await r.host.getByTestId('lab-end').click();
    await expect(r.host.locator('#btn-start-game')).toBeVisible();
    for (const n of NAMES) await expect(pages[n].getByTestId('ringtoss-card')).toBeHidden();
    const g3 = await H.dbGet(r.roomCode, '');
    expect(g3.currentTurn ?? null).toBeNull();
    expect(g3.arena ?? null).toBeNull();
    await H.startGame(r.host, r.roomCode);
    expect((await H.dbGet(r.roomCode, 'phase'))).toBe('main');
    expect([...r.errors, ...phoneErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('the Game Lab: every game runs to its result on the TV, the console and the phones (Gremlin, Some Assembly Required, solo Ring Toss)', async ({ browser }) => {
  test.setTimeout(150000);
  const names = ['Alice', 'Bob', 'Charlie', 'Dana'];
  const r = await H.createGame(browser, {});
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, names);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    const runs = [
      { game: 'pass_the_gremlin', mode: 'party_with_duelists', card: 'gremlin-card' },
      { game: 'toy_workshop', mode: 'captain_teams', card: 'ws-card' },
      { game: 'reindeer_ring_toss', mode: 'free_for_all', card: 'ringtoss-card', only: 'Charlie' },
    ];
    for (const run of runs) {
      await H.labStart(r.host, run.game, { mode: run.mode, without: run.only ? names.filter((x) => x !== run.only) : [] });
      const playing = run.only ? [run.only] : names;
      for (const n of playing) await expect(pages[n].getByTestId(run.card)).toBeVisible();
      const a = await runOut(r.roomCode, r.host);
      expect(a.lifecycle).toBe('completed');
      // the result stays up everywhere, and nothing crashed
      await expect(r.host.getByTestId('lab-again')).toBeVisible();
      await expect(tv.locator('#phase-badge')).toContainText('GAME LAB');
      for (const n of playing) await expect(pages[n].getByTestId(run.card)).toBeVisible();
      await r.host.waitForTimeout(500);
      await r.host.getByTestId('lab-end').click();
      await expect(r.host.locator('#btn-start-game')).toBeVisible();
    }
    const g = await H.dbGet(r.roomCode, '');
    expect(g.teamPairs ?? null).toBeNull();                                   // the lab doesn't remember teammates
    for (const p of Object.values(g.players)) expect(p.partyPoints || 0).toBe(0);
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('Ring Toss feedback plays even with the OS reduced-motion setting on (the game ignores it): a ringer bursts into stars, a long miss goes up in smoke in front of the reindeer', async ({ browser }) => {
  test.setTimeout(90000);
  const r = await H.createGame(browser, {});
  const { contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, ['Alice']);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode, { reducedMotion: 'reduce' });
  try {
    await H.labStart(r.host, 'reindeer_ring_toss');
    await expect(tv.getByTestId('ringtoss-scene')).toBeVisible();
    // two rings thrown just now (as the room records them): a ringer on the right far prong, a long miss
    const a = await H.dbGet(r.roomCode, 'arena');
    const pid = a.participants[0], at = Date.now() + 300;
    const ring = (n, extra) => ({ n, pid, at, stage: 'practice', angle: 0, power: 1, ms: 1000, points: 0, off: 0, ...extra });
    await H.dbPut(r.roomCode, 'arena/state/throws', [
      ring(1, { x: 0.3263, z: 1.65, pegId: 'right-outer' }),
      ring(2, { x: -0.1, z: 1.86, pegId: null }),
    ]);
    await H.dbPut(r.roomCode, 'arena/stateVersion', a.stateVersion + 1);
    // the most each effect shows over the next few seconds, read off the canvas they are drawn on (ui/ringtoss/FxCanvas.tsx):
    // a ringer's stars are in its thrower's colour (the snow is white), a miss's dust is grey-blue
    const fx = tv.getByTestId('ringtoss-fx');
    await expect(fx).toBeVisible();
    const peak = await tv.evaluate(() => new Promise((done) => {
      const el = document.querySelector('[data-testid="ringtoss-fx"]'); const c = el.getContext('2d');
      const best = { stars: 0, smoke: 0, bursts: 0, puffs: 0 }; const t0 = performance.now();
      const look = () => {
        const px = c.getImageData(0, 0, el.width, el.height).data;
        let stars = 0, smoke = 0;
        for (let i = 0; i < px.length; i += 16) {                      // (every fourth pixel is plenty)
          const r = px[i], g = px[i + 1], b = px[i + 2], a = px[i + 3];
          if (a < 120) continue;
          const hi = Math.max(r, g, b), lo = Math.min(r, g, b);
          if (hi - lo > 90) stars++; else if (hi < 215 && b >= r) smoke++;
        }
        best.stars = Math.max(best.stars, stars); best.smoke = Math.max(best.smoke, smoke);
        best.bursts = +el.dataset.bursts; best.puffs = +el.dataset.puffs;
        if (performance.now() - t0 < 4500) setTimeout(look, 50); else done(best);
      };
      look();
    }));
    expect(peak.bursts).toBe(1);
    expect(peak.puffs).toBe(1);
    expect(peak.stars).toBeGreaterThan(40);
    expect(peak.smoke).toBeGreaterThan(40);
    // nothing of an effect is left in the scene's own picture to be restyled every frame: the snow, the stars, the dust
    expect(await tv.locator('.rt-scene [class*="rt-flake"], .rt-scene [class*="rt-fly"], .rt-scene [class*="rt-smoke"], .rt-scene [class*="rt-bit"]').count()).toBe(0);
    expect([...r.errors, ...phoneErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('the Game Lab: with a bot at the table the host sets how good the bots are, from Beginner to Expert', async ({ browser }) => {
  const H = require('./helpers');
  const { host, hostCtx, roomCode } = await H.createGame(browser);
  try {
    await host.getByTestId('lab-open').click();
    await expect(host.getByTestId('lab-skill')).toHaveCount(0);             // nothing to set until there is a bot
    await host.getByTestId('lab-add-bot').click();
    await expect(host.getByTestId('lab-skill-word')).toHaveText('Matched');  // as good as the people playing, until the host says otherwise
    await expect(host.getByTestId('lab-skill-note')).toContainText('as well as the people in the game');
    const range = host.getByTestId('lab-skill-range');
    expect((await range.boundingBox()).height).toBeGreaterThanOrEqual(44);
    await range.fill('5');
    await expect(host.getByTestId('lab-skill-note')).toHaveCount(0);
    await expect(host.getByTestId('lab-skill-word')).toHaveText('Expert');
    await H.waitForGame(roomCode, (g) => (g.botSkill === 5 ? g : false), { label: 'the room has the level' });
    await range.fill('1');
    await expect(host.getByTestId('lab-skill-word')).toHaveText('Beginner');
    await H.waitForGame(roomCode, (g) => (g.botSkill === 1 ? g : false), { label: 'the room has the new level' });
    if (process.env.SHOT) await host.screenshot({ path: process.env.SHOT });
  } finally {
    await hostCtx.close();
  }
});
