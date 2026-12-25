// @ts-check
// Some Assembly Required on real pages (from the Game Lab): four at the table, so the two captains
// lead teams of two and everyone works two stations. Unfinished toys roll along each team's belt on
// the TV; a phone shows its own stations close up, and a piece can only be fitted while the toy is
// there, and only one of the three pieces on offer. One team works, the other watches: the workers' toys
// reach the sleigh and their belt speeds up; the watchers' toys fall in the bin. A wrong piece makes a
// creature. There is no round clock: the first sleigh filled wins. Then the creature parade comes up, one creature
// at a time with who built it, nothing to press, and the game ends when the last has had its turn.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const NAMES = ['Alice', 'Bob', 'Charlie', 'Dana'];
const shot = H.shotter('CV_SHOTS');
const state = H.arenaState;
/** Each belt's level as the shared screen says it ("Belt speed 3" is level 2; "Belt eased 2" is level -2). */
const tvLevels = (tv) => Promise.all(['A', 'B'].map(async (t) => {
  const said = await tv.getByTestId(`conveyor-speed-${t}`).getAttribute('aria-label'), n = Number(said.replace(/\D/g, ''));
  return said.includes('eased') ? -n : n - 1;
}));

/** Do what this phone can do right now, as a player would: at each of its stations, if a piece can be
 *  fitted, tap the piece the toy wants ("Bear head"; `slip`: another); shoo a raccoon. */
const work = (page, slip = false) => page.evaluate((wrong) => {
  let did = 0;
  for (const st of document.querySelectorAll('[data-testid^=conveyor-station-]')) {
    const shoo = st.querySelector('.cv-shoo:not(:disabled)');
    if (shoo) { shoo.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })); did++; continue; }
    const want = st.querySelector('.cv-choices')?.getAttribute('data-want');   // (a person reads it off the shared screen; the test reads the same fact here)
    const open = [...st.querySelectorAll('.cv-choice:not(:disabled)')];
    if (!want || !open.length) continue;
    const label = (b) => (b.querySelector(':scope > span:last-child')?.textContent || '').trim();   // the piece's name (beside its small drawing)
    const pick = open.find((b) => (label(b) === want) !== wrong);
    if (pick) { pick.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })); did++; }
  }
  return did;
}, slip);

test('Some Assembly Required: toys roll past your station, fit the piece in time; the working team fills its sleigh and its belt speeds up', async ({ browser }) => {
  test.setTimeout(180000);
  const r = await H.createGame(browser, {});
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, NAMES);
  const { ctx: tvCtx, tv, errors: tvErrors } = await H.openTv(browser, r.roomCode);
  try {
    const p = await H.playersByName(r.roomCode);
    const nameOf = (id) => NAMES.find((n) => p[n].id === id);

    await H.labStart(r.host, 'gift_conveyor', { mode: 'captain_teams' });
    await expect(tv.getByTestId('conveyor-stage')).toBeVisible();

    // two teams of two: each captain's team has all four stations between its two players
    const s0 = await state(r.roomCode);
    expect(s0.teams.map((t) => t.members.length)).toEqual([2, 2]);
    for (const t of s0.teams) expect(t.crew.map((c) => c.length)).toEqual([1, 1, 1, 1]);
    const [A, B] = s0.teams;
    const workers = A.members.map((id) => pages[nameOf(id)]);
    const idle = B.members.map((id) => pages[nameOf(id)]);
    for (const page of [...workers, ...idle]) {
      await expect(page.getByTestId('conveyor-card')).toBeVisible();
      await expect(page.locator('[data-testid^=conveyor-station-]')).toHaveCount(2);     // two stations each
    }
    await expect(workers[0].getByTestId('conveyor-my-team')).toContainText('Team A');
    // a small phone (320 x 568): both stations are on the screen, every piece in reach, nothing to scroll
    // (the second station used to be below the fold)
    await workers[0].setViewportSize({ width: 320, height: 568 });
    for (const station of await workers[0].locator('[data-testid^=conveyor-station-]').all()) await expect(station).toBeInViewport({ ratio: 1 });
    for (const piece of await workers[0].locator('[data-testid^=conveyor-fit-], [data-testid^=conveyor-shoo-]').all()) await expect(piece).toBeInViewport({ ratio: 1 });
    expect(await workers[0].evaluate(() => { const c = document.querySelector('[data-testid=conveyor-card]'); return c.scrollHeight <= c.clientHeight + 1; })).toBe(true);
    await workers[0].setViewportSize({ width: 390, height: 844 });
    // the TV: both belts, the first toy on each, every station signed with who works it
    await expect(tv.getByTestId('conveyor-toy-A-0')).toBeVisible();
    await expect(tv.getByTestId('conveyor-toy-B-0')).toBeVisible();
    await expect(tv.getByTestId('conveyor-zone-A-0')).toContainText('Base');
    await expect(tv.getByTestId('conveyor-zone-A-0')).toContainText(nameOf(A.crew[0][0]));
    // no round clock anywhere: the shared screen says what wins, and a phone shows no seconds
    await expect(tv.getByTestId('conveyor-clock')).toHaveText('First to 8 toys wins');
    await expect(workers[0].getByTestId('conveyor-clock')).toHaveCount(0);

    // the phone never says which piece the toy wants (that is on the shared screen): it sends eyes up, and its three buttons are three kinds' pieces
    const first = pages[nameOf(A.crew[0][0])];
    await expect(first.getByTestId('conveyor-ask-0')).toContainText(/shared screen|which piece/);
    await expect(first.getByTestId('conveyor-ask-0')).not.toContainText(/wants/);
    await expect(first.locator('.cv-belt, [data-testid^=conveyor-toy-]')).toHaveCount(0);
    await expect(first.locator('[data-testid^=conveyor-fit-0-][data-kind]')).toHaveCount(3);
    const kinds = await first.locator('[data-testid^=conveyor-fit-0-]').evaluateAll((bs) => bs.map((b) => b.getAttribute('data-kind')));
    expect(new Set(kinds).size).toBe(3);
    await expect(tv.getByTestId('conveyor-tag-A-0')).toContainText(/bear|robot|train|car/i);
    // the toy glides on the TV with no message per frame: it has moved along within a second
    const x0 = (await tv.getByTestId('conveyor-toy-A-0').boundingBox()).x;
    await tv.waitForTimeout(1000);
    expect((await tv.getByTestId('conveyor-toy-A-0').boundingBox()).x).toBeGreaterThan(x0 + 20);

    // team A works its stations for a while; team B does nothing
    let presses = 0, shown = false;
    for (let i = 0; i < 175 && (await state(r.roomCode)).teams[0].delivered < 2; i++) {
      for (const page of workers) presses += await work(page);
      if (!shown && presses >= 2) { shown = true; await shot(tv, 'belt'); await shot(workers[0], 'phone'); }
      await tv.waitForTimeout(150);
    }
    const s1 = await state(r.roomCode);
    expect(s1.teams[0].delivered).toBeGreaterThanOrEqual(2);
    expect(s1.teams[0].rejected).toBe(0);
    expect(s1.teams[1].delivered).toBe(0);
    expect(s1.teams[1].rejected).toBeGreaterThanOrEqual(1);             // nobody fitted a thing: into the bin
    await expect(tv.getByTestId('conveyor-sleigh-A')).toContainText(String(s1.teams[0].delivered));
    await expect(workers[0].getByTestId('conveyor-ours')).toHaveText(String(s1.teams[0].delivered));
    // team A's belt runs faster for it; team B's has not sped up at all
    const levels = await tvLevels(tv);
    expect(levels[0]).toBeGreaterThan(levels[1]);
    expect(levels[1]).toBeLessThanOrEqual(0);
    await shot(tv, 'faster');

    // a wrong piece: the phone says so, and once the toy has every piece on it is a creature, down its own chute
    let slipped = 0;
    let told = false;                                                   // (the words stay 1.4 s: look for them as we go, not afterwards)
    const wrong = workers[0].locator('.cv-said').filter({ hasText: 'Wrong piece' });
    for (let i = 0; i < 175 && !(slipped && told && (await state(r.roomCode)).teams[0].made > 0); i++) {
      slipped = (await work(workers[0], true)) || slipped;
      await work(workers[1]);                                          // (the other works on, so the toy gets all four pieces)
      told = told || (await wrong.count()) > 0; await tv.waitForTimeout(150); told = told || (await wrong.count()) > 0;
    }
    expect(slipped).toBeGreaterThan(0);
    expect(told).toBe(true);
    const s2 = await state(r.roomCode);
    expect(s2.teams[0].made).toBeGreaterThan(0);
    expect(s2.teams[0].creatures[0].name.length).toBeGreaterThan(0);
    await expect(tv.getByTestId('conveyor-chute-A')).toContainText(String(s2.teams[0].made));

    // team B, losing every toy, has a belt eased off below where it started, and the shared screen says so
    expect((await tvLevels(tv))[1]).toBeLessThan(0);
    await expect(tv.getByTestId('conveyor-speed-B')).toContainText('Belt eased');
    // team A fills its sleigh: that ends it, on the shared screen and on every phone; then the creature parade
    for (let i = 0; i < 400 && (await state(r.roomCode)).stage === 'running'; i++) {
      for (const page of workers) await work(page);
      await tv.waitForTimeout(150);
    }
    const s3 = await state(r.roomCode);
    expect(s3.stage).toBe('parade');
    expect(s3.winner).toBe('A');
    expect((await H.dbGet(r.roomCode, 'arena')).lifecycle).toBe('active');
    await expect(tv.getByTestId('conveyor-clock')).toHaveText('Team A wins!');
    await expect(tv.getByTestId('conveyor-parade')).toBeVisible();
    // one creature at a time, with its name and who built it; a phone shows the one on the floor and has nothing to press
    const first1 = s3.teams.flatMap((t) => t.creatures || []).find((c) => c.id === s3.parade.candidates[0]);
    await expect(tv.getByTestId(`conveyor-candidate-${first1.id}`)).toContainText(first1.name);
    await expect(tv.getByTestId(`conveyor-candidate-${first1.id}`)).toContainText('Built by');
    await shot(tv, 'parade');
    for (const page of [...workers, ...idle]) {
      await expect(page.getByTestId('conveyor-parade')).toBeVisible();
      await expect(page.getByTestId('conveyor-shown')).toBeVisible();
      await expect(page.locator('[data-testid=conveyor-parade] button')).toHaveCount(0);
    }
    await shot(workers[0], 'parade-phone');
    // it ends by itself when the last has had its turn; the ending says who won and nothing about a vote
    await expect.poll(async () => (await H.dbGet(r.roomCode, 'arena')).lifecycle, { timeout: 25000 }).toBe('completed');
    await expect(tv.getByTestId('ceremony-note')).toHaveCount(0);
    await expect(workers[0].getByTestId('conveyor-card')).toContainText('Your team won!');
    await expect(idle[0].getByTestId('conveyor-card')).toContainText('The other team won.');
    await shot(tv, 'done');
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await tvCtx.close();
    await r.hostCtx.close();
    for (const c of contexts) await c.close();
  }
});
