// @ts-check
// North Pole Snowboard Cross, the team knockout, in the Game Lab on real screens: four phones are dealt into two
// teams, the shared screen shows the bracket and calls each heat, the riders called get the controller and the
// others a card that says where they stand, and the event ends on the shared ending with its podium. Nothing
// is won in the Lab. A rider whose phone is gone when their heat is called does not start.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const NAMES = ['Alice', 'Bob', 'Cara', 'Dan'];
const GAME = 'north_pole_snowboard_cross';
const state = async (room) => (await H.dbGet(room, 'arena'))?.state;

/** Wait for the knockout to reach `stage` (of heat number `at`, when given). */
const stageIs = (room, stage, at) => expect.poll(async () => { const s = await state(room); return `${s?.stage}${at == null ? '' : `/${s?.event?.at}`}`; },
  { timeout: 15000, message: `stage ${stage}` }).toBe(`${stage}${at == null ? '' : `/${at}`}`);

/** The heat on deck is ridden for a moment and then time is called on it (the long stop falls due now): the
 *  room ranks it on the metres ridden, lane 2 ahead. Leaves the event on the heat's result (or over, after the final). */
async function rideHeat(room, page, at) {
  await stageIs(room, 'board', at);
  await H.dueNow(room);                                   // the call ends: to the gate
  await stageIs(room, 'gate', at);
  // (lane 1 leans hard and skids, so the two are never dead level when time is called: a level final goes to the host)
  await H.dbPut(room, 'arena/state/race/r/0/steer', 3);
  await H.dueNow(room);                                   // the gate drops
  await stageIs(room, 'racing', at);
  await page.waitForTimeout(1500);
  await H.dbPut(room, 'arena/state/stageEndsAt', Date.now());
  await H.dueNow(room);
  await expect.poll(async () => (await state(room))?.stage, { timeout: 15000 }).toMatch(/result|done/);
}

test('the knockout in the Game Lab: the bracket, the call, the riders and the watchers, the podium', async ({ browser }) => {
  test.setTimeout(180000);
  const r = await H.createGame(browser, {});
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, r.roomCode, NAMES);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  const tvErrors = [];
  tv.on('pageerror', (e) => tvErrors.push(`SHARED SCREEN: ${e.message}`));
  try {
    const idOf = Object.fromEntries(Object.entries(await H.dbGet(r.roomCode, 'players')).map(([id, p]) => [p.name, id]));
    const nameOf = Object.fromEntries(Object.entries(idOf).map(([n, id]) => [id, n]));

    // four at the table: the Lab offers the knockout (two would be the duel race)
    await H.labStart(r.host, GAME, { mode: 'captain_teams' });
    await stageIs(r.roomCode, 'board', 0);
    const s0 = await state(r.roomCode);
    expect(s0.event.plan.races).toBe(3);
    expect(s0.event.heats.slice(0, 2).map((h) => h.riders.length)).toEqual([2, 2]);
    const heat1 = s0.event.heats[0].riders, heat2 = s0.event.heats[1].riders;
    // every heat of round one has a rider of each team
    const teamOf = Object.fromEntries(s0.event.teams.flatMap((t) => t.memberIds.map((id) => [id, t.teamId])));
    for (const h of [heat1, heat2]) expect(new Set(h.map((id) => teamOf[id])).size).toBe(2);

    // the shared screen: the bracket with everyone in it, and the first heat called
    await expect(tv.getByTestId('snowcross-board')).toBeVisible();
    await expect(tv.getByTestId('snowcross-bracket')).toHaveAttribute('data-entrants', '4');
    await expect(tv.locator('[data-testid^="snowcross-row-0-"][data-player]')).toHaveCount(4);
    for (const id of heat1) await expect(tv.locator(`[data-testid^="snowcross-upnext-rider-"][data-player="${id}"]`)).toBeVisible();
    await expect(tv.getByTestId('snowcross-heat-0-0')).toHaveAttribute('data-state', 'on_deck');
    await expect(tv.getByTestId('snowcross-then')).toContainText(nameOf[heat2[0]]);

    // the phones: the two called are told so, with the count to the gate; the other two know they ride after
    for (const id of heat1) {
      const p = pages[nameOf[id]];
      await expect(p.getByTestId('snowcross-status-on_deck')).toBeVisible();
      await expect(p.getByTestId('snowcross-head')).toHaveText('You ride next');
      await expect(p.getByTestId('snowcross-gate-count')).toBeVisible();
      await expect(p.getByTestId('snowcross-lean')).toBeVisible();
    }
    for (const id of heat2) {
      await expect(pages[nameOf[id]].getByTestId('snowcross-status-next')).toBeVisible();
      await expect(pages[nameOf[id]].getByTestId('snowcross-phone-bracket')).toBeVisible();
    }

    // heat 1: the riders get the controller, the others watch; time is called and the shared screen says who is through
    await H.dueNow(r.roomCode);
    await stageIs(r.roomCode, 'gate', 0);
    for (const id of heat1) await expect(pages[nameOf[id]].getByTestId('snowcross-jump')).toBeVisible();
    for (const id of heat2) await expect(pages[nameOf[id]].getByTestId('snowcross-jump')).toHaveCount(0);
    await expect(tv.getByTestId('snowcross-stage')).toHaveAttribute('data-form', 'knockout');
    await expect(tv.getByTestId('snowcross-plates').locator('[data-testid^="snowcross-plate-"]')).toHaveCount(2);
    await H.dueNow(r.roomCode);
    await stageIs(r.roomCode, 'racing', 0);
    // a rider steers from the phone (the arrow keys lean the board), and the room hears it
    const rider = pages[nameOf[heat1[0]]];
    await rider.keyboard.down('ArrowRight');
    await expect.poll(async () => (await state(r.roomCode)).race.r[0].steer, { timeout: 8000 }).toBeGreaterThan(0);
    await rider.keyboard.up('ArrowRight');
    await H.dbPut(r.roomCode, 'arena/state/stageEndsAt', Date.now());
    await H.dueNow(r.roomCode);
    await stageIs(r.roomCode, 'result', 0);
    await expect(tv.getByTestId('snowcross-result')).toBeVisible();
    await expect(tv.locator('[data-testid^="snowcross-result-row-"]')).toHaveCount(2);
    const s1 = await state(r.roomCode);
    const won1 = s1.event.heats[0].lines.find((l) => l.place === 1).id, lost1 = heat1.find((id) => id !== won1);
    await expect(pages[nameOf[won1]].getByTestId('snowcross-status-result')).toBeVisible();
    await expect(pages[nameOf[won1]].getByTestId('snowcross-head')).toHaveText('You won your heat!');

    // heat 2, then the final between the two winners; the one knocked out is told, and who to shout for
    await H.dueNow(r.roomCode);
    await expect(pages[nameOf[lost1]].getByTestId('snowcross-status-out')).toBeVisible();
    await expect(pages[nameOf[lost1]].getByTestId('snowcross-head')).toHaveText('Out in round one');
    await expect(pages[nameOf[won1]].getByTestId('snowcross-status-through')).toBeVisible();
    await rideHeat(r.roomCode, r.host, 1);
    await H.dueNow(r.roomCode);
    await stageIs(r.roomCode, 'board', 2);
    const s2 = await state(r.roomCode);
    const won2 = s2.event.heats[1].lines.find((l) => l.place === 1).id;
    expect([...s2.event.heats[2].riders].sort()).toEqual([won1, won2].sort());
    await expect(tv.getByTestId('snowcross-heat-title')).toContainText('The final');
    await expect(pages[nameOf[won2]].getByTestId('snowcross-status-on_deck')).toBeVisible();
    await rideHeat(r.roomCode, r.host, 2);

    // over: the final's winner takes it for their team, three medals, and the shared ending shows the podium
    const a = await H.dbGet(r.roomCode, 'arena');
    expect(a.lifecycle).toBe('completed');
    expect(a.result.status).toBe('resolved');
    expect(a.result.podium).toHaveLength(3);
    const gold = a.result.podium[0];
    expect([won1, won2]).toContain(gold);
    expect(a.result.winners).toContain(gold);
    expect(teamOf[a.result.duel.winningDuelistId]).toBe(teamOf[gold]);
    expect(a.result.placements.map((p) => p.rank).sort()).toEqual([1, 2, 3, 4]);
    await expect(tv.getByTestId('ceremony-podium')).toBeVisible({ timeout: 10000 });
    for (const [i, medal] of ['gold', 'silver', 'bronze'].entries()) await expect(tv.getByTestId(`ceremony-podium-${a.result.podium[i]}`)).toHaveAttribute('data-medal', medal);
    await expect(pages[nameOf[gold]].getByTestId('ceremony-podium')).toBeVisible();

    // the Lab pays nothing
    await r.host.waitForTimeout(1200);
    const g = await H.dbGet(r.roomCode, '');
    expect(g.phase).toBe('lobby');
    for (const p of Object.values(g.players)) expect(p.partyPoints || 0).toBe(0);
    expect([...r.errors, ...phoneErrors, ...tvErrors]).toEqual([]);
  } finally {
    await Promise.all([r.hostCtx, tvCtx, ...contexts].map((c) => c.close().catch(() => {})));
  }
});

test('the knockout: a rider whose phone is gone when the heat is called does not start, and the other goes through alone', async ({ browser }) => {
  test.setTimeout(120000);
  const r = await H.createGame(browser, {});
  const { pages, contexts } = await H.joinPlayers(browser, r.roomCode, NAMES);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  try {
    const idOf = Object.fromEntries(Object.entries(await H.dbGet(r.roomCode, 'players')).map(([id, p]) => [p.name, id]));
    const nameOf = Object.fromEntries(Object.entries(idOf).map(([n, id]) => [id, n]));
    await H.labStart(r.host, GAME, { mode: 'captain_teams' });
    await stageIs(r.roomCode, 'board', 0);
    const [gone, stays] = (await state(r.roomCode)).event.heats[0].riders;

    // one of the two called closes their phone before the call ends
    await contexts[NAMES.indexOf(nameOf[gone])].close();
    await expect.poll(async () => (await H.dbGet(r.roomCode, `players/${gone}`)).connected, { timeout: 15000 }).toBeFalsy();
    await H.dueNow(r.roomCode);

    // no race: a walkover, said on the shared screen, and the rider who was there is through
    await stageIs(r.roomCode, 'result', 0);
    const h = (await state(r.roomCode)).event.heats[0];
    expect(h.walkover).toBe(true);
    expect(h.lines.find((l) => l.id === stays).place).toBe(1);
    expect(h.lines.find((l) => l.id === gone).dns).toBe(true);
    await expect(tv.getByTestId('snowcross-result')).toHaveAttribute('data-walkover', '1');
    await expect(tv.getByTestId('snowcross-result-notes')).toContainText(`${nameOf[stays]} rides alone`);
    await H.dueNow(r.roomCode);
    await stageIs(r.roomCode, 'board', 1);
    await expect(pages[nameOf[stays]].getByTestId('snowcross-status-through')).toBeVisible();
    await expect(tv.locator(`[data-testid^="snowcross-row-0-0-"][data-player="${gone}"]`)).toHaveAttribute('data-state', 'dns');
  } finally {
    await Promise.all([r.hostCtx, tvCtx, ...contexts].map((c) => c.close().catch(() => {})));
  }
});
