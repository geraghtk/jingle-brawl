// @ts-check
// A table bigger than a game holds, on real pages. Pass the Gremlin holds eight: a ninth phone sits it out.
// Mecha Santa has four parts a robot, so with ten at the table the duel is best of three with a new crew
// each round: the two who sat the first round out drive in the second, and one round is not the duel.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const CROWD = ['Alice', 'Bob', 'Charlie', 'Dana', 'Eli', 'Fay', 'Gus', 'Hana', 'Ivo', 'Jo'];

test('a table bigger than Pass the Gremlin holds: eight play, the ninth phone says it is sitting this one out', async ({ browser }) => {
  test.setTimeout(240000);
  const crowd = CROWD.slice(0, 9);
  const t = await H.toArena(browser, {
    names: crowd, gift: 'Crowd Gift', gameName: 'Gremlin',
    settings: { 'vote-window': '0', 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-pass_the_gremlin': 'on' },
  });
  try {
    const turn = await H.dbGet(t.roomCode, 'currentTurn');
    const arena = await H.dbGet(t.roomCode, 'arena');
    expect(turn.duelRoster).toHaveLength(8);
    expect(turn.duelSeries).toBeUndefined();
    expect([...arena.participants].sort()).toEqual([...turn.duelRoster].sort());
    for (const d of [t.opener, t.bidder]) expect(arena.participants).toContain(t.p[d].id);   // the duelists always play
    const out = crowd.filter((n) => !arena.participants.includes(t.p[n].id));
    expect(out).toHaveLength(1);
    const sitter = t.pages[out[0]];
    await expect(sitter.getByTestId('sitout-card')).toContainText('sitting this one out');
    await expect(sitter.getByTestId('sitout-card')).toContainText('Gremlin');
    await expect(sitter.getByTestId('gremlin-card')).toHaveCount(0);
    await expect(t.pages[t.opener].getByTestId('gremlin-card')).toBeVisible();
    await expect(t.pages[t.opener].getByTestId('sitout-card')).toHaveCount(0);
    expect((await H.dbGet(t.roomCode, 'satOut'))[t.p[out[0]].id]).toBe(1);
    if (process.env.SHOT_DIR) { await sitter.waitForTimeout(1500); await sitter.screenshot({ path: `${process.env.SHOT_DIR}/sitout-phone.png` }); }
    expect(t.phoneErrors, t.phoneErrors.join('\n')).toEqual([]);
  } finally { await t.close(); }
});

test('ten at Mecha Santa: best of three, the crew changes for round two, and one round does not win the gift', async ({ browser }) => {
  test.setTimeout(300000);
  const t = await H.toArena(browser, {
    names: CROWD, gift: 'Series Gift', gameName: 'Mecha Santa',
    settings: { 'vote-window': '0', 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-mecha_santa': 'on', 'ready-check': 'on' },
  });
  const shot = async (page, name) => { if (process.env.SHOT_DIR) { await page.waitForTimeout(1200); await page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }); } };
  const idOf = (n) => t.p[n].id;
  const nameOf = (id) => CROWD.find((n) => idOf(n) === id);
  try {
    const turn = await H.dbGet(t.roomCode, 'currentTurn');
    expect(turn.duelSeries).toMatchObject({ of: 3, toWin: 2, round: 1 });
    const first = await H.dbGet(t.roomCode, 'arena');
    expect(first.participants).toHaveLength(8);
    const sat = CROWD.filter((n) => !first.participants.includes(idOf(n)));
    expect(sat).toHaveLength(2);

    // the opening says what kind of duel this is, on the shared screen and on a phone that is in it
    await expect(t.tv.getByTestId('briefing-series')).toHaveText('Best of 3, with a new crew each round');
    await expect(t.pages[t.opener].getByTestId('briefing-series')).toBeVisible();
    await expect(t.pages[sat[0]].getByTestId('sitout-card')).toContainText('sitting this round out');
    await shot(t.tv, 'series-brief-1-tv');
    await shot(t.pages[sat[0]], 'series-sitout-phone');

    // round one ends with the opener's robot over the line
    const winner = idOf(t.opener), loser = idOf(t.bidder);
    const a = await H.dbGet(t.roomCode, 'arena');
    await H.dbPut(t.roomCode, 'arena', { ...a, lifecycle: 'completed', deadlines: [], paused: null, briefing: null, endedAt: Date.now() - 2500,
      result: { gameId: a.gameId, instanceId: a.instanceId, status: 'resolved', mode: a.mode, winners: [winner], losers: [loser],
        reason: 'first over the line', duel: { duelists: a.duelists, winningDuelistId: winner, losingDuelistId: loser, resolutionReason: 'first over the line' } } });
    await expect(t.tv.getByTestId('ceremony-headline')).toHaveText(`Round 1 to ${t.opener}'s team!`, { timeout: 10000 });
    await expect(t.tv.getByTestId('ceremony-sub')).toContainText('First to 2 wins the duel');
    await expect(t.tv.getByTestId('ceremony-prize')).toHaveCount(0);            // no gift for one round
    await shot(t.tv, 'series-round-1-end-tv');

    // the room moves on by itself: round two, with the two who sat out now driving
    await expect.poll(async () => (await H.dbGet(t.roomCode, 'currentTurn')).duelSeries?.round, { timeout: 20000 }).toBe(2);
    const second = await H.dbGet(t.roomCode, 'arena');
    expect(second.instanceId).not.toBe(first.instanceId);
    expect(second.participants).toHaveLength(8);
    for (const n of sat) expect(second.participants).toContain(idOf(n));
    for (const d of [t.opener, t.bidder]) expect(second.participants).toContain(idOf(d));
    const after = await H.dbGet(t.roomCode, 'currentTurn');
    expect(after.phase).toBe('minigame_arena');
    expect(after.duelGameWinner).toBeUndefined();
    await expect(t.tv.getByTestId('briefing-series')).toHaveText(`Round 2 of 3: ${t.bidder} 0, ${t.opener} 1`);
    await shot(t.tv, 'series-brief-2-tv');
    // someone who drove in round one now watches, and a phone that sat out has the Ready button
    const benched = nameOf(first.participants.find((id) => !second.participants.includes(id)));
    await expect(t.pages[benched].getByTestId('sitout-card')).toContainText('sitting this round out');
    await expect(t.pages[sat[0]].getByTestId('briefing-ready')).toBeVisible();

    // the opener's team wins again: two rounds, the duel, and now the gift is named
    const b = await H.dbGet(t.roomCode, 'arena');
    await H.dbPut(t.roomCode, 'arena', { ...b, lifecycle: 'completed', deadlines: [], paused: null, briefing: null, endedAt: Date.now() - 2500,
      result: { gameId: b.gameId, instanceId: b.instanceId, status: 'resolved', mode: b.mode, winners: [winner], losers: [loser],
        reason: 'first over the line', duel: { duelists: b.duelists, winningDuelistId: winner, losingDuelistId: loser, resolutionReason: 'first over the line' } } });
    await expect(t.tv.getByTestId('ceremony-headline')).toHaveText(`${t.opener}'s team wins the duel!`, { timeout: 10000 });
    await expect(t.tv.getByTestId('ceremony-sub')).toHaveText(`Best of 3: ${t.bidder} 0, ${t.opener} 2.`);
    await expect(t.tv.getByTestId('ceremony-prize')).toBeVisible();
    await shot(t.tv, 'series-won-tv');
    await expect.poll(async () => (await H.dbGet(t.roomCode, 'arena')) ?? null, { timeout: 20000 }).toBeNull();
    expect([...t.errors, ...t.phoneErrors]).toEqual([]);
  } finally { await t.close(); }
});
