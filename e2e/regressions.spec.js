// @ts-check
// Regression tests for bugs found in the 2026-10 full code review.
//
// Each test drives a real host + phones on the room server and asserts the
// behaviour the rules (docs/RULES.md) or the UI promise. They were written
// to FAIL against the pre-fix code, then the fixes were made.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

test('Snowboard Cross keeps four names readable when the pack bunches up', async ({ browser }) => {
  test.setTimeout(60000);
  const r = await H.createGame(browser, {});
  const { tv, ctx } = await H.openTv(browser, r.roomCode, { viewport: { width: 960, height: 540 } });
  try {
    const served = new Set();
    // The GLBs can load even when the browser blocks embedded textures.
    await tv.evaluate(() => {
      const decode = window.createImageBitmap.bind(window);
      const maps = new Set();
      window.createImageBitmap = async (...args) => {
        const image = await decode(...args);
        if (args[0] instanceof Blob && image.width === 128 && image.height === 128) {
          maps.add(args[0].size);
          document.documentElement.dataset.riderMaps = String(maps.size);
        }
        return image;
      };
    });
    tv.on('response', res => {
      const kind = res.url().match(/\/art\/snowcross\/(polar_bear|penguin|snowman|gingerbread)\.glb$/)?.[1];
      if (kind && res.ok()) served.add(kind);
    });
    await H.labStart(r.host, 'north_pole_snowboard_cross', { bots: 7 });
    await expect(tv.getByTestId('snowcross-board')).toBeVisible({ timeout: 20000 });
    const a = await H.arena(r.roomCode);
    // Hold the pack at the same projected head position, without simulated steering.
    expect(a.state.order).toHaveLength(4);
    const riders = a.state.race.r.map(rider => ({ ...rider, x: 0, s: 20 }));
    await H.dbPatch(r.roomCode, {
      'arena/state/race/r': riders, 'arena/state/stage': 'gate',
      'arena/state/stageEndsAt': Date.now() + 20000, 'arena/deadlines': [{ id: 'stage', at: Date.now() + 20000 }],
      'arena/stateVersion': a.stateVersion + 5,
    });
    await expect.poll(() => served.size, { timeout: 10000 }).toBe(4);
    await expect.poll(() => tv.evaluate(() => Number(document.documentElement.dataset.riderMaps || 0))).toBeGreaterThanOrEqual(4);
    await expect.poll(() => tv.locator('.sxe-tag').evaluateAll(tags => {
      const boxes = tags.filter(t => Number(getComputedStyle(t).opacity) > .9).map(t => t.getBoundingClientRect());
      return boxes.length === 4 && boxes.every((a, i) => boxes.slice(i + 1).every(b =>
        a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top));
    }), { timeout: 10000 }).toBe(true);
  } finally {
    await ctx.close();
    await r.hostCtx.close();
  }
});

test('Mecha Santa has ground under the firs through every rooftop gap', async ({ browser }) => {
  test.setTimeout(60000);
  const r = await H.createGame(browser, {});
  const { contexts } = await H.joinPlayers(browser, r.roomCode, ['Alice', 'Bob', 'Cara', 'Dan']);
  const { tv, ctx } = await H.openTv(browser, r.roomCode, { viewport: { width: 960, height: 540 } });
  try {
    const town = tv.waitForResponse(res => res.url().endsWith('/art/winter-town.glb'));
    await H.labStart(r.host, 'mecha_santa');
    const bytes = await (await town).body();
    // Check the actual mesh served to the race. The camera can slide along the
    // entire strip, including the seam, and see below the lowest branches.
    const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
    const { Raycaster, Vector3 } = await import('three');
    const { scene } = await new GLTFLoader().parseAsync(Uint8Array.from(bytes).buffer, '');
    const ray = new Raycaster(new Vector3(), new Vector3(0, 0, -1));
    for (const y of [-2.1, -2.7, -5]) {
      for (let i = 0; i < 480; i++) {
        ray.ray.origin.set((i + .5) / 20 - 12, y, 5);
        if (!ray.intersectObject(scene).length) throw new Error(`Sky below the trees at x=${ray.ray.origin.x}, y=${y}`);
      }
    }
    // Look directly at both side walls, just inside each eave. A front
    // panel alone passes the ground check but leaves a hole when the camera pans.
    for (let i = 0; i < 8; i++) {
      const x = i * 3 - 10.5, half = i === 3 ? .725 : 1.325;
      for (const side of [-1, 1]) {
        ray.ray.origin.set(x + side * (half + .1), .25, -(i % 3) * .42 - 1);
        ray.ray.direction.set(-side, 0, 0);
        expect(ray.intersectObject(scene)[0]?.distance, `cottage ${i} side ${side}`).toBeCloseTo(.1, 4);
      }
    }
    if (process.env.MS_SHOTS) {
      const a = await H.arena(r.roomCode);
      const gap = a.state.course.obstacles.find(o => o.kind === 'gap');
      const teams = a.state.teams.map(t => ({ ...t, walker: { ...t.walker, pos: gap.at } }));
      await H.dbPut(r.roomCode, 'arena/state/teams', teams);
      await H.dbPut(r.roomCode, 'arena/stateVersion', a.stateVersion + 50);
      for (let i = 0; i < 14; i++) {
        await tv.waitForTimeout(180);
        await H.shotter('MS_SHOTS')(tv, `gap-${i}`);
      }
    }
  } finally {
    await ctx.close();
    await r.hostCtx.close();
    for (const context of contexts) await context.close();
  }
});

test('the Gremlin clears the long name at the top seat', async ({ browser }) => {
  test.setTimeout(60000);
  const r = await H.createGame(browser, {});
  const name = 'Bartholomew-Alexander';
  const { contexts } = await H.joinPlayers(browser, r.roomCode, [name]);
  const { tv, ctx } = await H.openTv(browser, r.roomCode);
  try {
    await tv.setViewportSize({ width: 1366, height: 650 });
    await H.labStart(r.host, 'pass_the_gremlin', { bots: 4 });
    const first = tv.locator('.gt-seat').first();
    await expect(first).toContainText(name);
    const id = (await first.getAttribute('data-testid')).slice('gremlin-seat-'.length);
    await H.dbPut(r.roomCode, 'arena/state/holder', id);
    await expect(first).toHaveClass(/has/);
    await tv.locator('.gt-gremlin').evaluate(async el => {
      await Promise.all(el.getAnimations({ subtree: true }).filter(a => a.effect.getTiming().iterations === 1).map(a => a.finished.catch(() => {})));
    });
    const face = await tv.locator('.gt-hop').boundingBox();
    const label = await first.locator('.gt-name').boundingBox();
    const table = await tv.getByTestId('gremlin-stage').boundingBox();
    expect(face.y).toBeGreaterThan(table.y);
    expect(face.y + face.height).toBeLessThanOrEqual(label.y);
    await H.shotter('GREMLIN_SHOTS')(tv, 'long-name');
  } finally {
    await ctx.close();
    await r.hostCtx.close();
    for (const context of contexts) await context.close();
  }
});

for (const game of ['reindeer_ring_toss']) {
  test(`arena header keeps the clock clear of the title and players in ${game}`, async ({ browser }) => {
    const r = await H.createGame(browser, {});
    const { tv, ctx } = await H.openTv(browser, r.roomCode);
    try {
      await H.labStart(r.host, game, { bots: 4 });
      await expect(tv.locator('.rt-banner')).toBeVisible();
      for (const [width, height] of [[960, 540], [1366, 650], [1920, 1080]]) {
        await tv.setViewportSize({ width, height });
        const clear = await tv.locator('.rt-banner').evaluate(el => {
          const clock = el.getBoundingClientRect();
          const bounds = selector => document.querySelector(selector).getBoundingClientRect();
          return clock.left >= bounds('.arena-full-title').right &&
            clock.right <= bounds('.arena-full-tools').left &&
            clock.bottom <= bounds('.arena-full-body').top;
        });
        expect(clear, `${width}x${height}`).toBe(true);
      }
    } finally {
      await ctx.close();
      await r.hostCtx.close();
    }
  });
}

const NAMES = ['Alice', 'Bob', 'Charlie'];

// The mascots pick a line at random from a pool per moment (web/src/ui/mascots.ts): match any
// line of the pool.
const MASCOT_LINES = (() => {
  // (bundled: mascots.ts imports its queue)
  const code = require('esbuild').buildSync({ entryPoints: [require('path').join(__dirname, '..', 'web', 'src', 'ui', 'mascots.ts')], bundle: true, format: 'cjs', write: false, logLevel: 'silent' }).outputFiles[0].text;
  const module = { exports: {} };
  new Function('module', 'exports', 'location', code)(module, module.exports, { search: '' });
  return module.exports.lines;
})();
// (a line is data with {name} / {chips} in it: fill them in, then match any line of the pool)
const saysOneOf = (moment, x) => new RegExp(MASCOT_LINES[moment]
  .map((l) => l.replace(/\{name\}/g, x ?? '').replace(/\{chips\}/g, `${x} chip${x === 1 ? '' : 's'}`).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'));

async function setup(browser, settings = {}, names = NAMES) {
  return H.setupGame(browser, settings, names);
}

/** Round where the opener keeps (no bids). Returns the opener's name. */
async function keepRound(host, roomCode, pages, giftName) {
  const turn = await H.drawGift(host, roomCode, giftName);
  const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
  await H.allBid(pages, opener, {});
  await H.revealBids(host);
  await H.waitForTurnPhase(roomCode, 'reveal');
  await H.openerKeeps(pages[opener]);
  await H.waitForTurnPhase(roomCode, null);
  return opener;
}

const giftByName = (game, name) => {
  const entry = Object.entries(game.gifts || {}).find(([, g]) => g.name === name);
  return entry ? { id: entry[0], ...entry[1] } : null;
};

test.describe('Regressions (2026-10 review)', () => {
  test('custom Starting Chips setting reaches players who join', async ({ browser }) => {
    const { host, hostCtx, roomCode } = await H.createGame(browser, { 'starting-chips': '15' });
    const { contexts } = await H.joinPlayers(browser, roomCode, ['Alice', 'Bob']);
    try {
      const p = await H.playersByName(roomCode);
      expect(p.Alice.chips).toBe(15);
      expect(p.Bob.chips).toBe(15);
      expect((await H.dbGet(roomCode, 'settings')).startingChips).toBe(15);
    } finally {
      await hostCtx.close();
      for (const c of contexts) await c.close();
    }
  });

  test('a spectator can vote on a duel without an error toast', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const turn = await H.drawGift(host, roomCode, 'Vote Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder, spectator] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');

      const phone = pages[spectator];
      await phone.getByRole('button', { name: new RegExp(`🏆 ${bidder}`) }).click();
      await expect(phone.locator('#toast')).toContainText(/Voted for/);
      await expect(phone.locator('#status-card')).toContainText(/You voted for/);
      const p = await H.playersByName(roomCode);
      const votes = await H.dbGet(roomCode, 'currentTurn/duelVotes');
      expect(votes[p[spectator].id].votedFor).toBe(p[bidder].id);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test("cancelling Grump's Gambit returns the opener to Keep/Gambit", async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      await keepRound(host, roomCode, pages, 'First Gift');
      const turn = await H.drawGift(host, roomCode, 'Second Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      await H.allBid(pages, opener, {});
      await H.revealBids(host);
      await H.waitForTurnPhase(roomCode, 'reveal');

      const phone = pages[opener];
      await phone.getByRole('button', { name: /Grump's Gambit/ }).click();
      await expect(phone.locator('#status-card')).toContainText(/Choose a gift to challenge/);
      await phone.getByRole('button', { name: /Cancel/ }).click();
      await expect(phone.getByRole('button', { name: /Keep My Gift/ })).toBeVisible();
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test("duel help text matches the duel: a Gambit promises no Reprisal, and only defenders get the dividend", async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const keeper = await keepRound(host, roomCode, pages, 'Owned Gift');
      const turn = await H.drawGift(host, roomCode, 'Gambit Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const spectator = NAMES.find((n) => n !== opener && n !== keeper);
      await H.allBid(pages, opener, {});
      await H.revealBids(host);
      await H.waitForTurnPhase(roomCode, 'reveal');
      await pages[opener].getByRole('button', { name: /Grump's Gambit/ }).click();
      await pages[opener].locator('#status-card').getByText('Owned Gift').click();
      await H.waitForGame(roomCode, (g) => (g.currentTurn?.isGambit ? g : false), { label: 'gambit duel' });

      for (const name of [opener, keeper, spectator]) {
        const card = pages[name].locator('#status-card');
        await expect(card).toBeVisible();
        await expect(card, `${name}'s phone`).not.toContainText(/Reprisal (chance|opportunity)/i);
      }
      // default dividend rule is "defenders": the spectator is told only a losing defender gets +1
      await expect(pages[spectator].locator('#status-card')).toContainText(/\+1 chip if they were defending/i);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('the shared screen shows the whole line under the bids, clear of the waiting pill', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    const { tv, ctx } = await H.openTv(browser, roomCode);
    const lineFits = async (line, what) => {
      for (const [width, height] of [[1920, 1080], [1366, 650], [1280, 720], [1024, 768]]) {
        await tv.setViewportSize({ width, height });
        await expect.poll(() => line.evaluate((el) => {
          const pill = el.parentElement.querySelector('.tvs-wait').getBoundingClientRect(), r = el.getBoundingClientRect();
          const row = el.parentElement.getBoundingClientRect();
          // (the letters' own box: a font hangs a little below its line, which is not a cut)
          const words = document.createRange(); words.selectNodeContents(el);
          return { cut: words.getBoundingClientRect().bottom > r.bottom + parseFloat(getComputedStyle(el).fontSize) * 0.25, underPill: r.bottom > pill.top, outOfRow: r.top < row.top - 1 || pill.bottom > row.bottom + 1 };
        }), { message: `${what} at ${width}x${height}` }).toEqual({ cut: false, underPill: false, outOfRow: false });
      }
    };
    try {
      const turn = await H.drawGift(host, roomCode, 'Scented Candle');
      const ids = await H.playersByName(roomCode);
      const opener = H.openerNameOf(turn, ids);
      await H.allBid(pages, opener, {});
      await H.revealBids(host);
      await H.waitForTurnPhase(roomCode, 'reveal');
      const why = tv.getByTestId('tv-gambit-why');
      await expect(why).toContainText('swap if you win.');
      await lineFits(why, 'nobody bid');
      // the passes above it keep their bottom edge
      expect(await tv.locator('.tvs-rest').evaluate((row) => Math.max(...[...row.children].map((c) => c.getBoundingClientRect().bottom)) <= row.getBoundingClientRect().bottom)).toBe(true);

      // two bidders with long names: the "Highest bid ... Second ..." line takes two lines too
      const [a, b] = NAMES.filter((n) => n !== opener).map((n) => ids[n].id);
      await H.dbPatch(roomCode, {
        [`players/${a}/name`]: 'Bartholomew-Alexander Montgomery', [`players/${b}/name`]: 'Christopher-Sebastian Featherstone',
        'currentTurn/bids': { [a]: { amount: 3, at: 1 }, [b]: { amount: 2, at: 2 } },
      });
      const second = tv.locator('.tvs-outcome-line', { hasText: 'Second:' });
      await expect(second).toBeVisible({ timeout: 15000 });
      await lineFits(second, 'two long names');
      assertNoPageErrors();
    } finally {
      await ctx.close();
      await cleanup();
    }
  });

  test("Grump's Gambit never offers a Misfit-pile gift (there is no owner to duel)", async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      await keepRound(host, roomCode, pages, 'Owned Gift');
      await H.dbPut(roomCode, 'gifts/gift_misfit_test', {
        name: 'Old Fruitcake', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1, createdAt: 1,
      });
      // 3 players, 2 gifts (one kept + this misfit) -> 1 wrapped gift left to draw
      const turn = await H.drawGift(host, roomCode, 'Gambit Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      await H.allBid(pages, opener, {});
      await H.revealBids(host);
      await H.waitForTurnPhase(roomCode, 'reveal');

      const phone = pages[opener];
      await phone.getByRole('button', { name: /Grump's Gambit/ }).click();
      const card = phone.locator('#status-card');
      await expect(card).toContainText('Owned Gift');
      await expect(card).not.toContainText('Old Fruitcake');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('a phone-initiated reprisal starts a clean duel (no stale votes, tax or bids)', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const keeper = await keepRound(host, roomCode, pages, 'Kept Gift');
      const turn = await H.drawGift(host, roomCode, 'Contested Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const bidder = NAMES.find((n) => n !== opener && n !== keeper);
      expect(keeper).not.toBe(opener);

      await H.allBid(pages, opener, { [bidder]: 3 }); // bid 3 -> Santa Tax on the pot
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      // The keeper (not in the duel) votes, leaving duelVotes on this turn
      await pages[keeper].getByRole('button', { name: new RegExp(`🏆 ${bidder}`) }).click();
      await H.waitForGame(roomCode, (g) => g.currentTurn?.duelVotes, { label: 'vote recorded' });
      await H.declareWinner(host, bidder);

      const reprisal = await H.waitForTurnPhase(roomCode, 'reprisal');
      const p = await H.playersByName(roomCode);
      expect(reprisal.reprisalPlayerId).toBe(p[opener].id);

      await pages[opener].locator('.action-option', { hasText: 'Kept Gift' }).click();
      const duel = await H.waitForGame(
        roomCode, (g) => (g.currentTurn?.phase === 'duel' && g.currentTurn.isReprisal ? g.currentTurn : false),
        { label: 'reprisal duel' });
      expect(duel.challengerId).toBe(p[opener].id);
      expect(duel.defenderId).toBe(p[keeper].id);
      expect(duel.duelVotes ?? null).toBeNull();
      expect(duel.tax ?? 0).toBe(0);
      expect(duel.bids ?? null).toBeNull();
      expect(duel.reprisalDepth).toBe(1);

      await H.declareWinner(host, keeper);
      await H.waitForTurnPhase(roomCode, null);
      const game = await H.assertInvariants(roomCode, 'after reprisal duel');
      // Rules: naughty +1 per duel. The reprisal had no auction, so 0 -> 1.
      expect(giftByName(game, 'Kept Gift').naughtyLevel).toBe(1);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  // Found by the agent harness: spectators' phones stayed on "X is choosing a target…"
  // for the whole reprisal duel, so nobody could follow or vote on it.
  test('spectators see (and can vote on) a reprisal duel', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const keeper = await keepRound(host, roomCode, pages, 'Kept Gift');
      const turn = await H.drawGift(host, roomCode, 'Contested Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const bidder = NAMES.find((n) => n !== opener && n !== keeper);
      await H.allBid(pages, opener, { [bidder]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await H.declareWinner(host, bidder);
      await H.waitForTurnPhase(roomCode, 'reprisal');
      await expect(pages[bidder].locator('#status-card')).toContainText(/choosing a target/i);

      await pages[opener].locator('.action-option', { hasText: 'Kept Gift' }).click();
      await H.waitForGame(roomCode, (g) => (g.currentTurn?.isReprisal ? g : false), { label: 'reprisal duel' });

      const spectator = pages[bidder];
      await expect(spectator.locator('#status-card')).toContainText(/Your call/i);   // (the card asks for the call: it used to say "Duel in progress")
      await spectator.getByRole('button', { name: new RegExp(`🏆 ${keeper}`) }).click();
      await H.waitForGame(roomCode, (g) => (g.currentTurn?.duelVotes ? g : false), { label: 'spectator vote' });
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test("host 'Choose Target for Them' reprisal closes the modal and keeps chain depth", async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const keeper = await keepRound(host, roomCode, pages, 'Kept Gift');
      const turn = await H.drawGift(host, roomCode, 'Contested Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const bidder = NAMES.find((n) => n !== opener && n !== keeper);
      await H.allBid(pages, opener, { [bidder]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await H.declareWinner(host, bidder);
      await H.waitForTurnPhase(roomCode, 'reprisal');

      await host.locator('#action-buttons summary').click();
      await host.getByRole('button', { name: /Choose Target for Them/ }).click();
      await host.locator('#modal-content .option-btn', { hasText: 'Kept Gift' }).click();
      const duel = await H.waitForGame(
        roomCode, (g) => (g.currentTurn?.phase === 'duel' && g.currentTurn.isReprisal ? g.currentTurn : false),
        { label: 'reprisal duel' });
      await expect(host.locator('#modal-overlay')).not.toHaveClass(/active/);
      expect(duel.reprisalDepth).toBe(1);
      // Naughty must only rise when the duel resolves, not when it starts
      expect(giftByName(await H.dbGet(roomCode), 'Kept Gift').naughtyLevel).toBe(0);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('a reprisal never targets the loser\'s own gift', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const keeper = await keepRound(host, roomCode, pages, 'Keeper Gift');
      const turn = await H.drawGift(host, roomCode, 'Swap Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      // The keeper (already holding a gift) wins the new one -> their old gift
      // goes to the opener. The only non-excluded gift is now the opener's own.
      await H.allBid(pages, opener, { [keeper]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await H.declareWinner(host, keeper);

      const state = await H.waitForGame(
        roomCode,
        (g) => (g.currentTurn == null ? { over: true } : g.currentTurn.phase === 'reprisal' ? g.currentTurn : false),
        { label: 'turn resolved or reprisal' });
      expect(state.over, 'no legal reprisal target exists, so none should be offered').toBe(true);
      await H.assertInvariants(roomCode, 'swap');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('yield duel: both challengers pay half their bid, rounded DOWN', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const turn = await H.drawGift(host, roomCode, 'Yield Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [high, low] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [high]: 3, [low]: 1 });
      await H.revealBids(host);
      await H.openerYields(pages[opener]);
      await H.waitForTurnPhase(roomCode, 'yield_pending');
      await H.clickStartYieldDuel(host);
      const duel = await H.waitForTurnPhase(roomCode, 'duel');
      const p = await H.playersByName(roomCode);
      expect(p[high].chips).toBe(10 - 1); // floor(3/2)
      expect(p[low].chips).toBe(10 - 0); // floor(1/2)
      expect(duel.pot + (duel.tax || 0)).toBe(1);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('a duel loser never sees the winner verdict (pot 1, defender dividend +1)', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const turn = await H.drawGift(host, roomCode, 'Verdict Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 1 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await H.declareWinner(host, bidder); // opener (defender) loses, gets +1 dividend
      const loserModal = pages[opener].locator('#duel-result-content');
      // (the headline rotates: ui/quips/screenPools.ts verdictLose / verdictWin; the verdict's side is its class)
      await expect(loserModal).toHaveClass(/loser/, { timeout: 10000 });
      await expect(loserModal.getByTestId('verdict-title')).toHaveText(/\S/);
      await expect(pages[bidder].locator('#duel-result-content')).toHaveClass(/winner/, { timeout: 10000 });
      await expect(pages[bidder].getByTestId('verdict-title')).toHaveText(/\S/);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('admin "Move to Misfit" puts the gift where the Misfit Lottery looks', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const keeper = await keepRound(host, roomCode, pages, 'Admin Gift');
      await host.getByRole('button', { name: 'Admin', exact: true }).click();
      await host.locator('#admin-panel .card-title').click();
      const gift = giftByName(await H.dbGet(roomCode), 'Admin Gift');
      await host.locator('#admin-gift-select').selectOption(gift.id);
      await host.getByRole('button', { name: /Misfit Pile/ }).click();
      const after = await H.waitForGame(
        roomCode, (g) => (g.gifts[gift.id].ownerId !== (gift.ownerId) ? g : false), { label: 'gift moved' });
      expect(after.gifts[gift.id].ownerId).toBe('misfit');
      expect(after.players[(await H.playersByName(roomCode))[keeper].id].giftId ?? null).toBeNull();
      await H.assertInvariants(roomCode, 'admin misfit');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('a game saved with a retired tie setting: the setting decides nothing, the ticked game settles the tie (exactly once)', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'duel-app-sketch_off': 'on' });
    try {
      await H.dbPatch(roomCode, { 'settings/tiebreakerMethod': 'whack_elf' });   // what an old room still carries
      const turn = await H.drawGift(host, roomCode, 'Legacy Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [c1, c2] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [c1]: 2, [c2]: 2 });
      await H.revealBids(host);
      await H.openerFights(pages[opener]);
      const mg = await H.waitForGame(roomCode, (g) => (g.minigame?.type ? g.minigame : false), { label: 'party game' });
      expect(mg.type).toBe('sketch_off');
      await host.waitForTimeout(1500);
      const log = await host.locator('#event-log').innerText();
      expect(log.match(/Sketch-Off! Everyone plays/g)?.length, 'starts exactly once').toBe(1);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('3-way tie, opener yields from the phone: the duelists are two of the TIED bidders', async ({ browser }) => {
    test.setTimeout(90000); // a whole party game is played
    const FOUR = ['Alice', 'Bob', 'Charlie', 'Dave'];
    // Sketch-Off: the outcome follows the votes the test casts (Whack-an-Elf phones report live scores)
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'tiebreaker-method': 'sketch_off' }, FOUR);
    try {
      const turn = await H.drawGift(host, roomCode, 'Triple Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const tied = FOUR.filter((n) => n !== opener);
      await H.allBid(pages, opener, Object.fromEntries(tied.map((n) => [n, 2])));
      await H.revealBids(host);
      await expect(pages[opener].locator('#status-card')).toContainText('3-WAY TIE');
      await H.openerYields(pages[opener]);
      await H.waitForTurnPhase(roomCode, 'yield_pending');
      await H.clickStartYieldDuel(host); // 3+ tied: the whole table's party game picks the two
      const p = await H.playersByName(roomCode);
      const tiedIds = tied.map((n) => p[n].id);
      // the best two TIED bidders in the party game are the two who duel (votes: tiedIds[2] most, then tiedIds[0])
      const duel = await H.settlePartyTie(host, roomCode, [tiedIds[2], tiedIds[0], p[opener].id, tiedIds[1]]);
      expect(duel.isYieldDuel).toBe(true);
      expect([duel.challengerId, duel.defenderId].sort()).toEqual([tiedIds[2], tiedIds[0]].sort());
      const winner = Object.keys(p).find((n) => p[n].id === duel.challengerId);
      await H.declareWinner(host, winner);
      await H.waitForTurnPhase(roomCode, null);
      await H.assertInvariants(roomCode, '3-way yield');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('endgame auction: a rival bid keeps your slider; resolving the last misfit ends the game', async ({ browser }) => {
    test.setTimeout(60000);
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      // Craft the endgame: Alice & Bob hold gifts, one Misfit, Charlie giftless, nothing wrapped
      const p = await H.playersByName(roomCode);
      await H.dbPatch(roomCode, {
        'gifts/g_a': { name: 'Alice Gift', ownerId: p.Alice.id, naughtyLevel: 0, createdAt: 1 },
        'gifts/g_b': { name: 'Bob Gift', ownerId: p.Bob.id, naughtyLevel: 0, createdAt: 2 },
        'gifts/g_m': { name: 'Lonely Misfit', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1, createdAt: 3 },
        [`players/${p.Alice.id}/giftId`]: 'g_a',
        [`players/${p.Bob.id}/giftId`]: 'g_b',
      });
      // injected state can lag on the host under suite load — wait until it shows
      await expect(host.locator('#stat-wrapped')).toHaveText('0', { timeout: 15000 });
      await host.locator('#btn-endgame').click({ timeout: 2000 }).catch(() => {});   // (or the room starts it by itself: every gift is open)
      const choice = await H.waitForTurnPhase(roomCode, 'endgame_choice');
      expect(choice.activePlayerId).toBe(p.Charlie.id);

      await pages.Charlie.getByRole('button', { name: /Path B/ }).click();
      await H.waitForTurnPhase(roomCode, 'endgame_bidding');
      const alicePanel = pages.Alice.locator('#bid-panel');
      await alicePanel.getByRole('button', { name: '2', exact: true }).click();
      await H.submitBid(pages.Bob, 1);
      await H.waitForGame(roomCode, (g) => g.currentTurn?.bids, { label: 'Bob bid' });
      await expect(pages.Alice.locator('#bid-amount-display')).toHaveText('2');
      await expect(host.locator('.sealed-count')).toContainText('of 2'); // Charlie doesn't bid
      await alicePanel.getByTestId('seal-bid').click();

      await host.getByRole('button', { name: /Reveal Bids/ }).click();
      await host.getByTestId('auction-duel').click();
      await H.waitForTurnPhase(roomCode, 'duel');
      await H.declareWinner(host, 'Charlie');
      const ended = await H.waitForGame(roomCode, (g) => (g.phase === 'ended' ? g : false), { label: 'game ended' });
      expect(ended.gifts.g_m.ownerId).toBe(p.Charlie.id);
      await H.assertInvariants(roomCode, 'endgame done');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  // Found by the agent harness: revealing an all-pass Misfit auction gave the HOST a
  // "Choose Defender" modal — the active player never got to pick on their phone.
  test('endgame auction where everyone passes: the active player picks the defender on their phone', async ({ browser }) => {
    test.setTimeout(60000);
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const p = await H.playersByName(roomCode);
      await H.dbPatch(roomCode, {
        'gifts/g_a': { name: 'Alice Gift', ownerId: p.Alice.id, naughtyLevel: 0, createdAt: 1 },
        'gifts/g_b': { name: 'Bob Gift', ownerId: p.Bob.id, naughtyLevel: 0, createdAt: 2 },
        'gifts/g_m': { name: 'Lonely Misfit', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1, createdAt: 3 },
        [`players/${p.Alice.id}/giftId`]: 'g_a',
        [`players/${p.Bob.id}/giftId`]: 'g_b',
      });
      await expect(host.locator('#stat-wrapped')).toHaveText('0', { timeout: 15000 });
      await host.locator('#btn-endgame').click({ timeout: 2000 }).catch(() => {});   // (or the room starts it by itself)
      await H.waitForTurnPhase(roomCode, 'endgame_choice');
      await pages.Charlie.getByRole('button', { name: /Path B/ }).click();
      await H.waitForTurnPhase(roomCode, 'endgame_bidding');
      await H.submitBid(pages.Alice, 0);
      await H.submitBid(pages.Bob, 0);
      await H.waitForGame(roomCode, (g) => Object.keys(g.currentTurn?.bids || {}).length === 2, { label: 'both passed' });

      await host.getByRole('button', { name: /Reveal Bids/ }).click();
      await H.waitForTurnPhase(roomCode, 'endgame_nobids');
      await expect(pages.Charlie.locator(`[data-testid="nobids-defender-${p.Alice.id}"], [onclick="executeNoBidsDuel('${p.Alice.id}')"]`)).toBeVisible();
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  // Found by the agent harness: getMinCost used `baseCost || 1`, so "0 + Naughty" cost 1 + Naughty.
  test('Base Challenge Cost "0 + Naughty" makes a Naughty-2 gift cost 2 on host and phones', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'base-cost': '0' });
    try {
      // Bob and Charlie hold gifts, so the draw lands on Alice; nobody bids → Alice Gambits
      const p = await H.playersByName(roomCode);
      await H.dbPatch(roomCode, {
        'gifts/gB': { name: 'Naughty Two', ownerId: p.Bob.id, naughtyLevel: 2, createdAt: 1 },
        'gifts/gC': { name: 'Plain One', ownerId: p.Charlie.id, naughtyLevel: 0, createdAt: 2 },
        [`players/${p.Bob.id}/giftId`]: 'gB', [`players/${p.Charlie.id}/giftId`]: 'gC',
      });
      const turn = await H.drawGift(host, roomCode, 'Third Gift');
      expect(turn.openerId).toBe(p.Alice.id);
      await H.allBid(pages, 'Alice', {});
      await H.revealBids(host);
      await pages.Alice.getByRole('button', { name: /Grump's Gambit/ }).click();
      const card = pages.Alice.locator('#status-card');
      await expect(card.locator('.action-option', { hasText: 'Naughty Two' })).toContainText('2 chips');
      await expect(card.locator('.action-option', { hasText: 'Plain One' })).toContainText('0 chip');
      if (await host.evaluate(() => typeof GAME_CONFIG !== 'undefined')) { // the original host page
        expect(await host.evaluate(() => GAME_CONFIG.getMinCost(2))).toBe(2);
      }
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test("the phone's bidding guide states this game's tax and dividend settings", async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, {
      'max-payout': '3', 'tax-threshold': '4', 'loser-dividend': 'defenders',
    });
    try {
      const turn = await H.drawGift(host, roomCode, 'Guide Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const bidder = NAMES.find((n) => n !== opener);
      const guide = pages[bidder].locator('#bid-help-text');
      await expect(guide).toContainText('pots of 4+ pay the winner at most 3');
      await expect(guide).toContainText("No Loser's Dividend for attackers");
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  // Found by the agent harness (agents/): a double-tap on "X wins" ran recordDuelWinner
  // twice — the winner was paid the pot twice.
  test('double-tapping the duel winner button resolves the duel once', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const turn = await H.drawGift(host, roomCode, 'Double Tap');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');

      const btn = host.locator('#action-buttons').getByRole('button', { name: new RegExp(`${bidder} wins`, 'i') });
      await btn.waitFor({ state: 'visible' });
      await btn.dblclick();
      await H.waitForGame(roomCode, (g) => (g.currentTurn?.phase !== 'duel' ? g : false), { label: 'duel resolved' });
      await host.waitForTimeout(1500); // let any second resolution land

      const p = await H.playersByName(roomCode);
      expect(p[bidder].chips, 'winner: paid 2, won the 2-chip pot once').toBe(10);
      expect(p[opener].chips, 'defender: one +1 dividend').toBe(11);
      expect(p[bidder].duelWins).toBe(1);
      expect(p[opener].duelLosses).toBe(1);
      expect(giftByName(await H.dbGet(roomCode), 'Double Tap').naughtyLevel, 'first duel sets naughty to the top bid, once').toBe(2);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('double-tapping Start Duel charges the challenger once', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const turn = await H.drawGift(host, roomCode, 'Double Start');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 3 });
      await H.revealBids(host);
      await host.getByTestId('start-duel').dblclick();
      await H.waitForTurnPhase(roomCode, 'duel');
      await host.waitForTimeout(1500);
      expect((await H.playersByName(roomCode))[bidder].chips, 'bid of 3 paid once').toBe(7);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('double-tapping Start Yield Duel charges each challenger once', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const turn = await H.drawGift(host, roomCode, 'Double Yield');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [high, low] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [high]: 4, [low]: 2 });
      await H.revealBids(host);
      await H.openerYields(pages[opener]);
      await H.waitForTurnPhase(roomCode, 'yield_pending');
      await host.getByTestId('start-yield-duel').dblclick();
      await H.waitForTurnPhase(roomCode, 'duel');
      await host.waitForTimeout(1500);
      const p = await H.playersByName(roomCode);
      expect(p[high].chips, 'half of 4 paid once').toBe(8);
      expect(p[low].chips, 'half of 2 paid once').toBe(9);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('won chips fly from the loser to the winner (shared screen) and the verdicts say who from/to (phones); the console says it in a line', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
    try {
      await tv.evaluate(() => {
        window.__flights = [];
        document.addEventListener('jb:chips', (e) => window.__flights.push(e.detail));
      });
      const turn = await H.drawGift(host, roomCode, 'Flight Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await expect(tv.locator('#duel-modal-overlay.active')).toBeVisible();
      await H.declareWinner(host, opener, { keepVerdict: true }); // defender wins the 2-chip pot

      const p = await H.playersByName(roomCode);
      // drawn: the chips really animate on screen (they used to fly between small tiles below the
      // fold — and the old check passed even when nothing was drawn)
      const flights = (x) => x.filter((f) => f.from === p[bidder].id && f.to === p[opener].id && f.count === 2);
      await expect.poll(async () => flights(await tv.evaluate(() => window.__flights)).map((f) => f.drawn)).toEqual([2]);
      // …as part of the TV verdict: the winner, what they won, their chips counting up
      const verdict = tv.locator('#duel-verdict');
      await expect(verdict).toBeVisible();
      // (the console has no show: one line says who won and what)
      await expect(host.locator('#duel-verdict')).toHaveCount(0);
      await expect(host.getByTestId('last-duel-line')).toHaveText(`${opener} beat ${bidder} and won 2 chips.`);
      await expect(verdict.locator('.verdict-name')).toHaveText(opener);
      await expect(verdict.locator('.verdict-outcome')).toHaveText('keeps the Flight Gift');
      await expect(verdict.getByTestId('verdict-winner-chips')).toHaveText(/^(12|\+2)$/);   // (a shared screen that may not know chips counts the win)
      await expect(pages[opener].locator('#verdict-party')).toHaveText(`from ${bidder}`);
      await expect(pages[bidder].locator('#verdict-party')).toHaveText(`to ${opener}`);
      await expect(pages[opener].locator('#verdict-chips')).toHaveText('12'); // 10 + pot 2, after the chips land
      await expect(verdict).toBeHidden({ timeout: 10000 }); // and it clears itself
      assertNoPageErrors();
    } finally {
      await tvCtx.close();
      await cleanup();
    }
  });

  // Found by play-testing as host + one phone: the host's "X wins" was live the moment the duel
  // started, so the duel was over before the table could vote.
  test('duel voting: the host cannot call the duel until every spectator has voted', async ({ browser }) => {
    const names = ['Alice', 'Bob', 'Charlie', 'Dana'];
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'vote-window': '60' }, names);
    try {
      const turn = await H.drawGift(host, roomCode, 'Vote Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder, ...spectators] = names.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 1 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      const p = await H.playersByName(roomCode);
      const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
      await expect(tv.locator('#duel-modal-overlay.active')).toBeVisible();

      const gate = host.getByTestId('vote-gate');
      const winBtn = host.getByTestId(`modal-winner-${p[opener].id}`);
      await expect(gate).toContainText('0 of 2');
      await expect(tv.getByTestId('vote-gate')).toContainText('0/2');
      // the shared screen says where to vote (guest feedback: it never told anyone to pick up their device)
      await expect(tv.getByTestId('vote-gate').getByTestId('device-cue')).toHaveText('Who wins? Vote on your device');
      await expect(winBtn).toBeDisabled();
      // the phone asks for the call outright (it used to read as something to watch: "Duel in progress")
      const first = pages[spectators[0]];
      await expect(first.getByTestId('callit-kicker')).toHaveText('Your call');
      await expect(first.getByTestId('callit-q')).toHaveText('Who will win?');
      await expect(first.getByTestId('callit-ask')).toHaveText('Pick the winner: tap a corner');
      // ... and the bar keeps moving until the call is made (a still bar went unnoticed)
      // ... and its arrival never makes the phone's page wider than the screen (a slam did, for half a second)
      expect(await first.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
      expect(await first.locator('.ask-land').evaluate((el) => getComputedStyle(el).animationName)).toBe('moPop');
      await expect(first.getByTestId('callit-ask')).toHaveClass(/mo-nudge/);
      expect(await first.getByTestId('callit-ask').evaluate((el) => getComputedStyle(el).animationName)).toBe('moNudge');
      await expect(first.getByTestId(`vote-${p[opener].id}`)).toContainText(`Tap to pick ${opener}`);
      // a duelist is not asked to call their own duel
      await expect(pages[opener].getByTestId('callit-ask')).toHaveCount(0);

      await pages[spectators[0]].getByTestId(`vote-${p[opener].id}`).click();
      await expect(gate).toContainText('1 of 2');
      await expect(gate).toContainText(`Still to call it: ${spectators[1]}`);
      await expect(first.getByTestId('callit-kicker')).toHaveText('You called it');
      await expect(first.getByTestId('callit-ask')).toHaveCount(0);
      await expect(winBtn).toBeDisabled(); // one still deciding

      await pages[spectators[1]].getByTestId(`vote-${p[bidder].id}`).click();
      await expect(gate).toContainText('Votes are in');
      await expect(winBtn).toBeEnabled();
      await H.declareWinner(host, opener, { keepVerdict: true });
      await expect(tv.getByTestId('verdict-callers')).toHaveText(`Called it: ${spectators[0]}`);
      await tvCtx.close();
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('duel voting: the host can close voting early; the phone then stops taking votes', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'vote-window': '60' });
    try {
      const turn = await H.drawGift(host, roomCode, 'Close Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder, spectator] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 1 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      const p = await H.playersByName(roomCode);
      await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toBeDisabled();
      await host.getByTestId('close-voting').click();
      await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toBeEnabled();
      await expect(pages[spectator].getByTestId(`vote-${p[opener].id}`)).toHaveCount(0);
      await expect(pages[spectator].locator('#status-card')).toContainText('Voting closed');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('mascots: Santa opens the game, greets the opener, the reindeer calls a Reprisal — and none block clicks', async ({ browser }) => {
    test.setTimeout(60000);
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const santa = host.locator('[data-mascot="santa"]');
      await expect(santa).toContainText(saysOneOf('start'));
      expect(await santa.evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');

      const keeper = await keepRound(host, roomCode, pages, 'Kept Gift'); // clicks work with mascots up
      const turn = await H.drawGift(host, roomCode, 'Contested Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      await expect(pages[opener].locator('[data-mascot="santa"]')).toContainText(saysOneOf('phoneOpener'));
      const bidder = NAMES.find((n) => n !== opener && n !== keeper);
      await H.allBid(pages, opener, { [bidder]: 2 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await H.declareWinner(host, bidder);
      await H.waitForTurnPhase(roomCode, 'reprisal');
      await Promise.all([ // each is only up for a few seconds
        expect(host.locator('[data-mascot="reindeer"]')).toContainText(saysOneOf('reprisal', opener), { timeout: 15000 }),
        expect(pages[opener].locator('[data-mascot="reindeer"]')).toContainText(saysOneOf('phoneReprisal'), { timeout: 15000 }),
      ]);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('?mascots=0 keeps the mascots away', async ({ browser }) => {
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const host = await ctx.newPage();
    await host.goto(`${H.BASE}/host.html?mascots=0`);
    await require('./setup-form').walkSetup(host);   // (through Setup's three steps)
    await host.getByRole('button', { name: /Create New Game/i }).click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const roomCode = (await host.locator('#room-code-display').textContent()).trim();
    const { contexts } = await H.joinPlayers(browser, roomCode, ['Alice', 'Bob']);
    try {
      await H.startGame(host, roomCode); // Santa would say "Ho ho ho" here
      await host.waitForTimeout(2500);
      await expect(host.locator('[data-mascot]')).toHaveCount(0);
    } finally {
      await ctx.close();
      for (const c of contexts) await c.close();
    }
  });

  // --- Party mini-games: the whole table plays; ranking settles the tie + prizes --------

  /** Two tied bidders, opener fights → the party game starts. Returns names. */
  async function tieIntoPartyGame(host, roomCode, pages, giftName) {
    const turn = await H.drawGift(host, roomCode, giftName);
    const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
    const [t1, t2] = NAMES.filter((n) => n !== opener);
    await H.allBid(pages, opener, { [t1]: 2, [t2]: 2 });
    await H.revealBids(host);
    await H.openerFights(pages[opener]);
    await H.waitForGame(roomCode, (g) => (g.currentTurn?.phase === 'minigame_party' && g.minigame?.phase === 'intro' ? g : false), { label: 'party intro' });
    return { opener, t1, t2 };
  }
  const skipAhead = (host) => host.locator('[data-testid="skip-party-phase"], #action-buttons button[onclick="skipPartyPhase()"]').click();
  const partyPhase = (roomCode, phase) =>
    H.waitForGame(roomCode, (g) => (g.minigame?.phase === phase ? g.minigame : false), { label: `party ${phase}`, timeout: 20000 });

  async function whack(page, ms, { avoidGrump = true } = {}) {
    const end = Date.now() + ms;
    while (Date.now() < end) {
      const sel = avoidGrump ? '#party-card .whack-cell.up:not([data-kind="grump"])' : '#party-card .whack-cell.up';
      const cell = page.locator(sel).first();
      if (await cell.count()) await cell.dispatchEvent('pointerdown').catch(() => {});
      await page.waitForTimeout(60);
    }
  }

  test('Whack-an-Elf: everyone plays; the better tied bidder wins the tie, the best other player gets the Elf Bonus', async ({ browser }) => {
    test.setTimeout(90000);
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'tiebreaker-method': 'whack_elf' });
    try {
      const { opener, t1, t2 } = await tieIntoPartyGame(host, roomCode, pages, 'Whack Gift');
      for (const n of NAMES) await expect(pages[n].locator('#party-card')).toContainText('Whack-an-Elf');
      await skipAhead(host);
      await partyPhase(roomCode, 'playing');
      await expect(pages[t1].locator('#party-card .whack-grid')).toBeVisible();
      await Promise.all([whack(pages[t1], 6000), whack(pages[opener], 2500)]); // t2 never taps
      await host.waitForTimeout(1200); // live scores land
      const scores = (await H.dbGet(roomCode, 'minigame/scores')) || {};
      const p = await H.playersByName(roomCode);
      expect(scores[p[t1].id]?.score).toBeGreaterThan(scores[p[opener].id]?.score ?? 0);
      expect(scores[p[opener].id]?.score).toBeGreaterThan(0);

      await skipAhead(host);
      const mg = await partyPhase(roomCode, 'results');
      expect(mg.results.winners).toEqual([p[t1].id]);
      expect(mg.results.bonus).toBe(p[opener].id);
      await expect(pages[t2].locator('#party-card')).toContainText('wins the tie');
      await expect(host.getByTestId('whack-stage')).toHaveCount(0);                        // the console shows no game: a line says who won
      await expect(host.getByTestId('np-line')).toContainText('wins the tie');

      await skipAhead(host); // continue to the duel
      const duel = await H.waitForTurnPhase(roomCode, 'duel');
      expect(duel.challengerId).toBe(p[t1].id);
      expect(duel.defenderId).toBe(p[opener].id);
      const after = await H.playersByName(roomCode);
      expect(after[opener].chips, 'Elf Bonus +1 chip').toBe(11);
      expect(after[t1].chips, 'tie winner paid the bid of 2').toBe(8);
      expect(after[t1].partyPoints).toBe(3);
      expect(after[opener].partyPoints).toBe(2);
      // the TV's overall leaderboard has it live, before the game ends
      await expect(host.locator('#card-party-score .f6-row').first()).toContainText(t1);
      await expect(host.locator(`#card-party-score [data-player-id="${p[opener].id}"]`)).toContainText('2 party pts');
      expect(after[t2].partyPoints ?? 0).toBe(0);
      expect(await H.dbGet(roomCode, 'minigame')).toBeNull();
      await expect(pages[t1].locator('#party-card')).toBeHidden();
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  async function scribble(page, dx) {
    const pad = page.locator('#party-card canvas.pg-pad');
    await pad.waitFor({ state: 'visible' });
    const b = await pad.boundingBox();
    await page.mouse.move(b.x + 30, b.y + 30);
    await page.mouse.down();
    for (let i = 1; i <= 8; i++) await page.mouse.move(b.x + 30 + i * dx, b.y + 30 + i * 12);
    await page.mouse.up();
    await page.locator('#party-card [data-act="done"]').click();
  }

  test('Sketch-Off: everyone draws and votes (never for themselves); most votes among the tied wins', async ({ browser }) => {
    test.setTimeout(90000);
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'tiebreaker-method': 'sketch_off' });
    try {
      const { opener, t1, t2 } = await tieIntoPartyGame(host, roomCode, pages, 'Sketch Gift');
      const mg0 = await H.dbGet(roomCode, 'minigame');
      await expect(pages[opener].locator('#party-card')).toContainText(mg0.prompt);
      await skipAhead(host);
      await partyPhase(roomCode, 'playing');
      for (const [i, n] of NAMES.entries()) await scribble(pages[n], 10 + i * 5);
      await partyPhase(roomCode, 'voting'); // everyone handed in → moves on by itself

      const p = await H.playersByName(roomCode);
      const vote = async (voter, target) => {
        const card = pages[voter].locator('#party-card');
        await expect(card.locator('figure.mine')).toHaveCount(1); // own drawing isn't votable
        await expect(card.getByTestId('sketch-ask')).toHaveText('Your vote: tap a drawing');   // the vote asks for itself, moving
        await expect(card.getByTestId('sketch-ask')).toHaveClass(/mo-nudge/);
        await card.locator(`[data-vote="${p[target].id}"]`).click();
        await expect(card.getByTestId('sketch-ask')).toHaveCount(0);
      };
      await vote(opener, t2);
      await vote(t1, t2);
      await vote(t2, t1);
      const mg = await partyPhase(roomCode, 'results'); // everyone voted → moves on by itself
      expect(mg.results.scoreOf).toEqual({ [p[t2].id]: 2, [p[t1].id]: 1, [p[opener].id]: 0 });
      expect(mg.results.winners).toEqual([p[t2].id]);
      expect(mg.results.bonus ?? null, 'the opener got no votes → no Elf Bonus').toBeNull();

      await skipAhead(host);
      const duel = await H.waitForTurnPhase(roomCode, 'duel');
      expect(duel.challengerId).toBe(p[t2].id);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('the final tally shows each Party Score (party points + correct calls + duels fought), in that order, and crowns the Party MVP', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const p = await H.playersByName(roomCode);
      await H.dbPatch(roomCode, {
        [`players/${p.Bob.id}/partyPoints`]: 3, [`players/${p.Bob.id}/votingWins`]: 1,
        [`players/${p.Alice.id}/votingWins`]: 2, [`players/${p.Alice.id}/votingLosses`]: 4,
        phase: 'ended',
      });
      await expect(host.locator('.tally-grid .f6-row', { hasText: 'Bob' })).toContainText('4 party score');
      await expect(host.locator('.tally-grid .f6-row', { hasText: 'Alice' })).toContainText('2 party score');
      await expect(host.locator('.tally-grid .f6-row', { hasText: 'Charlie' })).not.toContainText('party score');
      await expect(host.locator('#bids-grid')).toContainText('Party MVP: Bob');
      // the standings are by Party Score, not chips: a player who kept every chip and did nothing is last
      await H.dbPatch(roomCode, { [`players/${p.Charlie.id}/chips`]: 50, [`players/${p.Alice.id}/duelsFought`]: 3 });
      await expect(host.locator('.tally-grid .f6-row').first()).toContainText('Alice');          // 2 calls + 3 duels fought
      await expect(host.locator('.tally-grid .f6-row', { hasText: 'Alice' })).toContainText('5 party score');
      await expect(host.locator('.tally-grid .f6-row').last()).toContainText('Charlie');
      await expect(host.locator('.tally-grid .f6-row').last()).toContainText('50 chips left');
      await expect(host.locator('#bids-grid')).toContainText('Party MVP: Alice');
      // each phone's place is its Party Score place too
      await expect(pages.Alice.getByTestId('final-place')).toHaveText('1st place.', { timeout: 10000 });
      await expect(pages.Charlie.getByTestId('final-place')).toHaveText('3rd place.');
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('the extra prize: the TV reveals the Party MVP, the MVP\'s phone celebrates, the others are told', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      const p = await H.playersByName(roomCode);
      await H.dbPatch(roomCode, { [`players/${p.Bob.id}/partyPoints`]: 3, [`players/${p.Bob.id}/votingWins`]: 1, phase: 'ended' });
      const { ctx: tvCtx, tv: screen } = await H.openTv(browser, roomCode);
      const tv = screen.locator('#mvp-reveal');
      await expect(tv).toBeVisible();
      await expect(host.locator('#mvp-reveal')).toHaveCount(0);   // no show on the console: the final tally is in its turn panel
      await expect(tv.getByTestId('mvp-name')).toHaveText('Bob', { timeout: 6000 }); // after the roll lands
      await expect(tv).toContainText('3 party-game points');
      await expect(tv).toContainText('1 correct duel calls');
      await expect(pages.Bob.locator('#mvp-reveal')).toContainText("You're the Party MVP", { timeout: 6000 });
      await expect(pages.Alice.locator('#mvp-reveal')).toContainText('Cheer for Bob!', { timeout: 6000 });
      await tv.click(); // on to the standings
      await expect(tv).toBeHidden();
      await expect(host.locator('.tally-grid')).toBeVisible();
      await tvCtx.close();
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('the host shows the betting leaderboard once a duel vote is settled', async ({ browser }) => {
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser);
    try {
      await expect(host.locator('#card-betting')).toBeHidden(); // no votes yet
      const turn = await H.drawGift(host, roomCode, 'Vote Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder, spectator] = NAMES.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 1 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await pages[spectator].getByRole('button', { name: new RegExp(`🏆 ${bidder}`) }).click();
      await H.waitForGame(roomCode, (g) => g.currentTurn?.duelVotes, { label: 'vote recorded' });
      await H.declareWinner(host, bidder);

      const board = host.locator('#card-betting');
      await expect(board).toBeVisible();
      await expect(board).toContainText(spectator);
      expect((await H.playersByName(roomCode))[spectator].votingWins).toBe(1);
      expect((await H.playersByName(roomCode))[spectator].chips, 'bets are off by default').toBe(10);
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('spectator bets (optional): stakes go into a pool with a chip from the Fund; a lone right call gets 3 for 1, the rest waits', async ({ browser }) => {
    const names = ['Alice', 'Bob', 'Charlie', 'Dana', 'Eve', 'Frank'];           // four spectators: enough for a pool
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'spectator-bets': '1' }, names);
    try {
      const turn = await H.drawGift(host, roomCode, 'Bet Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder, right, ...wrong] = names.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 1 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await expect(pages[right].locator('#status-card')).toContainText(/stakes 1 chip into the pool/i);
      await pages[right].getByRole('button', { name: new RegExp(`🏆 ${bidder}`) }).click();
      for (const n of wrong) await pages[n].getByRole('button', { name: new RegExp(`🏆 ${opener}`) }).click();
      await H.waitForGame(roomCode, (g) => Object.keys(g.currentTurn?.duelVotes || {}).length === 4, { label: 'all four voted' });
      expect(Object.values((await H.dbGet(roomCode, 'currentTurn')).duelVotes).map((v) => v.stake)).toEqual([1, 1, 1, 1]);
      await H.declareWinner(host, bidder);
      await H.waitForGame(roomCode, (g) => (g.lastDuel?.bets ? g : false), { label: 'bets settled' });

      // the pool: 4 stakes + 1 from the Fund = 5; the one right call and the Fund's half chip share it, capped at 3 for 1
      const p = await H.playersByName(roomCode);
      expect(p[right].chips).toBe(12);
      for (const n of wrong) expect(p[n].chips).toBe(9);
      expect(await H.dbGet(roomCode, 'lastDuel/bets')).toEqual({ pool: 5, each: 3, toBank: 1, winners: 1, carry: 1 });
      expect(await H.dbGet(roomCode, 'betPool')).toBe(1);                         // waits for the next duel
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('spectator bets at a small table: two spectators are not a market, so a call is a free vote and says so', async ({ browser }) => {
    const names = ['Alice', 'Bob', 'Charlie', 'Dana'];
    const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'spectator-bets': '1' }, names);
    try {
      const turn = await H.drawGift(host, roomCode, 'Free Gift');
      const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
      const [bidder, right, wrong] = names.filter((n) => n !== opener);
      await H.allBid(pages, opener, { [bidder]: 1 });
      await H.revealBids(host);
      await H.clickStartDuel(host);
      await H.waitForTurnPhase(roomCode, 'duel');
      await expect(pages[right].locator('#status-card')).toContainText('A correct call adds half a point to your Party Score');
      await expect(pages[right].locator('#status-card')).not.toContainText(/stakes 1 chip/i);
      await pages[right].getByRole('button', { name: new RegExp(`🏆 ${bidder}`) }).click();
      await pages[wrong].getByRole('button', { name: new RegExp(`🏆 ${opener}`) }).click();
      await H.waitForGame(roomCode, (g) => Object.keys(g.currentTurn?.duelVotes || {}).length === 2, { label: 'both voted' });
      await H.declareWinner(host, bidder);
      await H.waitForGame(roomCode, (g) => (g.lastDuel ? g : false), { label: 'duel settled' });
      const p = await H.playersByName(roomCode);
      expect([p[right].chips, p[wrong].chips]).toEqual([10, 10]);
      expect(p[right].votingWins).toBe(1);
      expect(p[right].callPoints, 'a right call is worth half a point at a small table').toBe(0.5);
      expect(p[wrong].callPoints).toBeUndefined();
      assertNoPageErrors();
    } finally {
      await cleanup();
    }
  });

  test('a dropped first connection is retried, so Join still works instead of hanging', async ({ browser }) => {
    const { hostCtx, roomCode } = await H.createGame(browser);
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
    try {
      const phone = await ctx.newPage();
      const errors = [];
      phone.on('pageerror', (e) => errors.push(e.message));
      // A busy server / flaky Wi-Fi: the phone's first connection to the room drops at once
      let tries = 0;
      await phone.routeWebSocket(/\/ws$/, (ws) => { if (tries++ === 0) ws.close(); else ws.connectToServer(); });
      await phone.goto(`${H.PLAYER_BASE}/player.html?room=${roomCode}&testId=7&name=Dave`);
      await phone.getByRole('button', { name: /Join Game/i }).click();
      await expect(phone.locator('#game-screen')).toBeVisible({ timeout: 10000 });
      await expect(phone.locator('#display-name')).toHaveText('Dave');
      expect(tries).toBeGreaterThan(1);
      expect(errors).toEqual([]);
    } finally {
      await hostCtx.close();
      await ctx.close();
    }
  });

  test("a player named O'Brien can rejoin after a refresh", async ({ browser }) => {
    const { hostCtx, roomCode } = await H.createGame(browser);
    const { pages, contexts, errors } = await H.joinPlayers(browser, roomCode, ["O'Brien"]);
    try {
      const phone = pages["O'Brien"];
      await phone.reload();                                            // straight back in: no Rejoin question
      await expect(phone.locator('#game-screen')).toBeVisible();
      await expect(phone.locator('#display-name')).toHaveText("O'Brien");
      expect(errors).toEqual([]);
    } finally {
      await hostCtx.close();
      for (const c of contexts) await c.close();
    }
  });
});

test("the host's steal override lists only gifts the phone could steal: not one whose owner has left (2026-11-27 sweep)", async ({ browser }) => {
  const s = await setup(browser);
  try {
    const p = await H.playersByName(s.roomCode);
    // Bob holds a gift; another gift's owner has left the room; Alice is on her Misfit Lottery turn
    await H.dbPatch(s.roomCode, {
      phase: 'endgame',
      'gifts/gBob': { name: 'Bob Gift', ownerId: p.Bob.id, naughtyLevel: 0 },
      'gifts/gGone': { name: 'Orphan Gift', ownerId: 'p_left_the_room', naughtyLevel: 0 },
      'gifts/gMis': { name: 'Odd Sock', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1 },
      currentTurn: { phase: 'endgame_choice', activePlayerId: p.Alice.id, misfitId: 'gMis', misfitName: 'Odd Sock' },
    });
    await s.host.getByText('Manual Override').click();
    await s.host.getByTestId('override-steal').click();
    await expect(s.host.getByTestId('override-steal-gBob')).toBeVisible();
    await expect(s.host.getByTestId('override-steal-gGone')).toHaveCount(0);
  } finally {
    await s.cleanup();
  }
});

test('the console\'s Rules button, a link, looks like the buttons beside it: no underline (2026-12-02)', async ({ browser }) => {
  const { host, hostCtx } = await H.createGame(browser);
  try {
    const rules = host.getByTestId('rules-link');
    await rules.waitFor({ state: 'attached' });
    expect(await rules.evaluate((a) => getComputedStyle(a).textDecorationLine)).toBe('none');
  } finally {
    await hostCtx.close();
  }
});

test('the console lobby on a phone: a six-character code, the door and Start all fit the width (2026-12-02)', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser, { 'join-approval': 'on' });
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    const p = await ctx.newPage();
    await p.goto(`${H.PLAYER_BASE}/player.html?room=${roomCode}&testId=77`);
    await p.locator('#player-name-input').fill('Bartholomew-Alexander W');
    await p.getByTestId('join').click();
    await host.getByTestId('door').waitFor();
    for (const width of [390, 360]) {
      await host.setViewportSize({ width, height: 800 });
      await host.waitForTimeout(300);
      const wide = await host.evaluate((w) => [...document.querySelectorAll('body *')].filter((e) => e.getBoundingClientRect().right > w + 1 && e.getBoundingClientRect().width > 0).slice(0, 12).map((e) => `${e.tagName.toLowerCase()}#${e.id}.${String(e.className).slice(0, 40)} ${Math.round(e.getBoundingClientRect().left)}-${Math.round(e.getBoundingClientRect().right)}`), width);
      expect(wide, `${width}: nothing is wider than the screen`).toEqual([]);
      expect(await host.evaluate(() => document.documentElement.scrollWidth), `${width}: no sideways scroll`).toBeLessThanOrEqual(width);
      for (const sel of ['#btn-start-game', '#room-code-display', '[data-testid^="turn-away-"]', '[data-testid^="admit-"]']) {
        const b = await host.locator(sel).first().boundingBox();
        expect(b.x >= 0 && b.x + b.width <= width + 0.5, `${width}: ${sel} is inside the screen`).toBe(true);
      }
    }
  } finally {
    await ctx.close();
    await hostCtx.close();
  }
});

// Guest feedback: when a gift changed hands nothing said so. The shared screen now says who hands what to whom, and
// in one room each person in the move is told on their own device, until they tap Done.
test('a gift won in a duel: the shared screen and the console say who hands it over, and the two devices are told', async ({ browser }) => {
  const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'vote-window': '0' });
  try {
    const turn = await H.drawGift(host, roomCode, 'Snow Globe');
    const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
    const [bidder, spectator] = NAMES.filter((n) => n !== opener);
    await H.allBid(pages, opener, { [bidder]: 1 });
    await H.revealBids(host);
    await H.clickStartDuel(host);
    await H.waitForTurnPhase(roomCode, 'duel');
    const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
    await expect(tv.locator('#duel-modal-overlay.active')).toBeVisible();
    await expect(tv.getByTestId('handover-strip')).toHaveCount(0);
    // the opener's device will buzz when it is told
    await pages[opener].evaluate(() => { window.__buzz = []; Object.defineProperty(navigator, 'vibrate', { configurable: true, value: (x) => { window.__buzz.push(x); return true; } }); });

    await H.declareWinner(host, bidder, { keepVerdict: true });
    const line = `${opener} hands the Snow Globe to ${bidder}`;
    await expect(tv.getByTestId('handover-strip')).toContainText(line);
    await expect(tv.getByTestId('handover-strip')).toContainText('Gifts on the move');
    await expect(host.getByTestId('handover-strip')).toContainText(line);
    // the strip takes no clicks: the verdict under it can still be tapped away
    expect(await tv.getByTestId('handover-strip').evaluate((el) => getComputedStyle(el).pointerEvents)).toBe('none');

    await expect(pages[opener].getByTestId('handover-card')).toContainText(`Hand the Snow Globe to ${bidder}.`);
    expect(await pages[opener].getByTestId('handover-card').evaluate((el) => getComputedStyle(el).animationName)).toBe('moPop');   // (never wider than the phone as it arrives)
    expect(await pages[opener].evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await expect(pages[bidder].getByTestId('handover-card')).toContainText(`Collect the Snow Globe from ${opener}.`);
    await expect(pages[spectator].getByTestId('handover-card')).toHaveCount(0);
    expect(await pages[opener].evaluate(() => window.__buzz.length)).toBeGreaterThan(0);

    // Done clears it on that device only; nothing in the room waited for it
    await pages[opener].getByTestId('handover-done').click();
    await expect(pages[opener].getByTestId('handover-card')).toHaveCount(0);
    await expect(pages[bidder].getByTestId('handover-card')).toBeVisible();
    await tvCtx.close();
    assertNoPageErrors();
  } finally {
    await cleanup();
  }
});

test('a defender who keeps the gift: nothing changes hands, so nothing says to hand anything over', async ({ browser }) => {
  const { host, roomCode, pages, cleanup, assertNoPageErrors } = await setup(browser, { 'vote-window': '0' });
  try {
    const turn = await H.drawGift(host, roomCode, 'Snow Globe');
    const opener = H.openerNameOf(turn, await H.playersByName(roomCode));
    const [bidder] = NAMES.filter((n) => n !== opener);
    await H.allBid(pages, opener, { [bidder]: 1 });
    await H.revealBids(host);
    await H.clickStartDuel(host);
    await H.waitForTurnPhase(roomCode, 'duel');
    await H.declareWinner(host, opener);
    await H.waitForGame(roomCode, (g) => !!g.lastDuel, { label: 'duel settled' });
    await expect(host.getByTestId('handover-strip')).toHaveCount(0);
    for (const n of NAMES) await expect(pages[n].getByTestId('handover-card')).toHaveCount(0);
    assertNoPageErrors();
  } finally {
    await cleanup();
  }
});

// The shared screen's instructions card was capped in pixels, so on a 1920x1080 screen the rules wrapped into more
// rows than on a small one and the card ran off the bottom of the picture (Elf Snowball Chaos: five long rules).
test('the instructions card stays inside the shared screen at 1920x1080 and in a short wide window', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, { 'ready-check': 'on' });
  const { contexts } = await H.joinPlayers(browser, r.roomCode, ['Alice', 'Bob']);
  const tvs = [];
  try {
    for (const viewport of [{ width: 1920, height: 1080 }, { width: 1366, height: 650 }]) tvs.push({ viewport, ...(await H.openTv(browser, r.roomCode, { viewport })) });
    await H.labStart(r.host, 'elf_tower_wars', { bots: 2 });
    for (const { tv, viewport } of tvs) {
      const card = tv.getByTestId('arena-briefing').locator('.brief-card');
      await expect(card).toBeVisible();
      await expect(tv.getByTestId('briefing-how').locator('li')).toHaveCount(5);
      await tv.waitForTimeout(600);                                   // (the card's arrival has settled)
      if (process.env.SHOT_DIR) await tv.screenshot({ path: `${process.env.SHOT_DIR}/brief-${viewport.width}.png` });
      const box = await card.boundingBox();
      expect(box.y, `${viewport.width}x${viewport.height}: top`).toBeGreaterThanOrEqual(0);
      expect(box.y + box.height, `${viewport.width}x${viewport.height}: bottom`).toBeLessThanOrEqual(viewport.height);
      expect(box.x + box.width, `${viewport.width}x${viewport.height}: right`).toBeLessThanOrEqual(viewport.width);
    }
  } finally {
    await Promise.all([r.hostCtx, ...tvs.map((t) => t.ctx), ...contexts].map((c) => c.close().catch(() => {})));
  }
});

test('a shared screen nobody has clicked asks for a click, not "On"; that click lets the sound in and does not turn it off', async ({ browser, playwright }) => {
  // (the suite's browser plays sound without a touch; a guest's Chrome does not)
  const strict = await playwright.chromium.launch({ args: ['--autoplay-policy=document-user-activation-required'] });
  const r = await H.createGame(browser, {});
  const { ctx, tv, errors } = await H.openTv(strict, r.roomCode);
  try {
    const settled = (page) => page.waitForTimeout(2500);             // (looking at a page through Playwright counts as touching it)
    await settled(tv);
    const sound = tv.getByTestId('sound-toggle');
    await expect(sound).toContainText('Click for sound');
    if (process.env.SHOT_DIR) await tv.screenshot({ path: `${process.env.SHOT_DIR}/sound-held.png` });
    await sound.click();
    await expect(sound).toContainText('On');
    expect(await tv.evaluate(() => localStorage.getItem('jb_muted'))).not.toBe('1');
    await sound.click();                                              // (from then on it is a switch)
    await expect(sound).toContainText('Off');
    // a click anywhere else lets it in too
    await sound.click();
    await tv.close();
    const again = await ctx.newPage();
    await again.goto(`${H.BASE}/tv.html?room=${r.roomCode}`);
    await settled(again);
    await expect(again.getByTestId('sound-toggle')).toContainText('Click for sound');
    await again.mouse.click(5, 5);
    await expect(again.getByTestId('sound-toggle')).toContainText('On');
    expect([...r.errors, ...errors]).toEqual([]);
  } finally { await strict.close(); await r.hostCtx.close(); }
});
