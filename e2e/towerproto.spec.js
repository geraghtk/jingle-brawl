// @ts-check
// Elf Snowball Chaos on real pages, from the Game Lab: it is an ordinary game there (not marked a prototype), two
// people and two bots play it in teams, the village is on the shared screen, a phone is only a controller whose pad and
// launchers move that player's defender and change what it throws there, and the game reaches a result.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const shot = H.shotter('TOWER_SHOTS');

const NAMES = ['Alice', 'Bob'];
const arena = H.arena;
const tap = H.tap;
const gameId = 'elf_tower_wars';

test('Elf Snowball Chaos: the Game Lab starts it, the pad moves the elf on the shared screen, and the game ends', async ({ browser }) => {
  test.setTimeout(180000);
  const r = await H.createGame(browser, { 'ready-check': 'on' });
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, NAMES);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    const p = await H.playersByName(r.roomCode);

    // the Lab lists it as a game like any other
    await r.host.getByTestId('lab-open').click();
    for (let i = 0; i < 2; i++) {
      await r.host.getByTestId('lab-add-bot').click();
      await expect(r.host.locator('[data-testid^="lab-player-Bot "]')).toHaveCount(i + 1);
    }
    await expect(r.host.locator(`#lab-game option[value="${gameId}"]`)).toHaveText(/Elf Snowball Chaos/);
    await expect(r.host.locator(`#lab-game option[value="${gameId}"]`)).not.toHaveText(/Prototype/);
    await r.host.getByTestId('lab-game').selectOption(gameId);
    await expect(r.host.getByTestId('lab-prototype')).toHaveCount(0);
    await expect(r.host.getByTestId('lab-mode')).toHaveValue('captain_teams');
    await r.host.getByTestId('lab-start').click();

    // a character on the Ready screen: one is chosen already, and another is one tap away
    const pick = pages.Alice.getByTestId('tp-pick');
    await expect(pick.locator('[aria-checked=true]')).toHaveCount(1);
    await shot(pages.Alice, 'characters');
    await pages.Alice.getByTestId('tp-pick-polar_bear').click();
    await expect(pages.Alice.getByTestId('tp-pick-polar_bear')).toHaveAttribute('aria-checked', 'true');
    for (const n of NAMES) await pages[n].getByTestId('briefing-ready').click();
    await H.waitForGame(r.roomCode, (g) => (g.arena?.lifecycle === 'active' ? g : false), { label: 'the game itself', timeout: 30000 });

    // the stage on the shared screen: both teams' presents, every elf on a post
    await expect(tv.getByTestId('tp-stage')).toBeVisible();
    // no round clock: the game runs until a tree is bare, and no seconds are counting down on the shared screen
    await expect(tv.locator('[data-testid=tp-clock] .ah-secs')).toHaveCount(0);
    const s0 = (await arena(r.roomCode)).state;
    expect(s0.teams.map((t) => t.members.length)).toEqual([2, 2]);
    for (const t of ['A', 'B']) await expect(tv.getByTestId(`tp-presents-${t}`)).toContainText('10');
    for (const s of s0.field.shooters) await expect(tv.getByTestId('tp-elf-' + s.id).locator('img')).toBeVisible();
    await expect(tv.locator('.vl-tower')).toHaveCount(0);
    // The play area (the field) is whole on the screen; the map is painted a fifth further on every side, so it
    // covers the stage whatever its shape (no bars), and what is over is cut off, not scrolled to
    await expect.poll(() => tv.locator('.vl-map').evaluate((im) => im.naturalWidth)).toBe(2688);
    const map = await tv.locator('.vl-map').boundingBox(), fld = await tv.getByTestId('tp-field').boundingBox(), stage = await tv.getByTestId('tp-stage').boundingBox();
    expect(Math.abs(map.width - fld.width * 1.4)).toBeLessThan(2);
    expect(Math.abs(map.x + map.width / 2 - (fld.x + fld.width / 2))).toBeLessThan(2);
    expect(Math.abs(map.width / map.height - 16 / 9)).toBeLessThan(0.02);
    expect(map.x).toBeLessThanOrEqual(stage.x + 1);
    expect(map.x + map.width).toBeGreaterThanOrEqual(stage.x + stage.width - 1);
    expect(map.y).toBeLessThanOrEqual(stage.y + 1);
    expect(map.y + map.height).toBeGreaterThanOrEqual(stage.y + stage.height - 1);
    expect(await tv.locator('.tp-fieldwrap').evaluate((el) => getComputedStyle(el).overflow)).toBe('hidden');
    await expect(tv.getByTestId('tp-team-A')).toContainText('Red elves');
    await expect(tv.getByTestId('tp-team-B')).toContainText('Green elves');
    // toys march in their team's colours
    await expect(tv.locator('.vl-toy img[src*="-red.webp"]').first()).toBeVisible({ timeout: 15000 });
    await expect(tv.locator('.vl-toy img[src*="-green.webp"]').first()).toBeVisible();
    // nothing leaves the picture
    const box = await tv.getByTestId('tp-stage').boundingBox(), field = await tv.getByTestId('tp-field').boundingBox();
    expect(field.x).toBeGreaterThanOrEqual(box.x - 1);
    expect(field.x + field.width).toBeLessThanOrEqual(box.x + box.width + 1);
    expect(field.y + field.height).toBeLessThanOrEqual(box.y + box.height + 1);

    const alice = pages.Alice, me = p.Alice.id;
    const elf = tv.getByTestId('tp-elf-' + me);
    // people's names stand out from bots', and a person has the ring that shows who set off
    await expect(tv.getByTestId('tp-name-' + me)).not.toHaveClass(/\bbot\b/);
    await expect(tv.locator('.vl-name.bot')).toHaveCount(2);
    await expect(tv.locator('.vl-runner .vl-ping')).toHaveCount(2);
    await expect(elf).toHaveAttribute('data-character','polar_bear');
    const before = await elf.getAttribute('data-pos');
    // the thumb pad: held the way of either end of the road, one of them is a way to go
    const pad = await alice.getByTestId('tp-pad').boundingBox(), cx = pad.x + pad.width / 2, cy = pad.y + pad.height / 2;
    for (const dx of [45, -45]) { await alice.mouse.move(cx, cy); await alice.mouse.down(); await alice.mouse.move(cx + dx, cy, { steps: 3 }); await alice.waitForTimeout(500); await alice.mouse.up(); }
    await expect(elf).not.toHaveAttribute('data-pos', before);
    // no map and no toys on the phone
    await expect(alice.locator('.vl-map, .vl-toy')).toHaveCount(0);
    if (process.env.TOWER_SHOTS) {
      for (const n of [1, 2, 3]) {
        await shot(tv, 'run-' + n);
        await tv.waitForTimeout(160);
      }
    }
    await alice.getByTestId('tp-weapon-cannon').click();
    await expect(elf).toHaveAttribute('data-weapon','cannon');
    await alice.reload();
    await expect(alice.getByTestId('tp-weapon-cannon')).toHaveAttribute('aria-checked', 'true');
    const myTeam = s0.teams.find((t) => t.members.includes(me)).teamId;
    await shot(tv, 'village');
    await shot(alice, 'pad');
    for (const [width, height] of [[360, 640], [320, 568]]) {
      await alice.setViewportSize({ width, height });
      for (const b of await alice.locator('.tp-launcher, .tp-spend, .tp-thumb').all()) {
        const box = await b.boundingBox();
        expect(box.height).toBeGreaterThanOrEqual(48);
        expect(box.y + box.height).toBeLessThanOrEqual(height);
        expect(box.x + box.width).toBeLessThanOrEqual(width);
      }
      await shot(alice, 'pad-' + width);
    }

    // team B is down to its last present and a toy is at its tree (the long game is the unit tests' job): it ends at once
    const a1 = await arena(r.roomCode);
    const f = a1.state.field;
    const sides = [f.sides[0], { ...f.sides[1], lives: 1 }];
    const units = [{ id: 'e2e', foe: 1, kind: 'brute', pos: 0.97, hp: 999, max: 999, v: 0.03 }];
    await H.dbPut(r.roomCode, 'arena/state', { ...a1.state, field: { ...f, asOf: Date.now(), nextWaveAt: Date.now() + 60000, sides, units } });
    await H.dbPut(r.roomCode, 'arena/deadlines', [{ id: 'end', at: a1.state.endsAt }, { id: 'tick', at: Date.now() + 400 }]);
    await H.dbPut(r.roomCode, 'arena/stateVersion', a1.stateVersion + 50);
    // the toy that got there is seen making off with a present
    await expect(tv.locator('[data-testid="tp-thief"] .vl-present')).toHaveCount(1, { timeout: 15000 });
    const done = await H.waitForGame(r.roomCode, (g) => (g.arena?.lifecycle === 'completed' ? g : false), { label: 'a tree with no presents', timeout: 40000 });
    expect(done.arena.result).toMatchObject({ status: 'resolved', reason: expect.stringMatching(/^the (Red|Green) elves have no presents left$/) });
    expect(done.arena.result.duel.winningDuelistId).toBe(a1.state.teams[0].captainId);
    await expect(tv.getByTestId('ceremony-headline')).toContainText('team wins!', { timeout: 8000 });
    await expect(tv.getByTestId('tp-presents-B')).toContainText('0');
    await expect(alice.getByTestId('tp-word')).toContainText(myTeam === 'A' ? 'Your team won!' : 'The other team won.');
    // practice only: nothing was won
    expect((await H.dbGet(r.roomCode, 'phase'))).toBe('lobby');
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});
