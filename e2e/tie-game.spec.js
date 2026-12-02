// @ts-check
// A tied top bid is settled by one of the phone games the host ticked: one that fits how many are tied. Here the
// only game ticked is a two-player one, so a tie of two is played by the tied pair in the arena, its ending says
// who won the tie (never "the duel", and no gift is promised), and the winner goes on to duel the Opener.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');

const NAMES = ['Alice', 'Bob', 'Charlie', 'Dana'];

test('a tie of two is settled by the ticked two-player game: the tied pair play, the winner pays and duels the Opener', async ({ browser }) => {
  test.setTimeout(180000);
  const { host, roomCode, pages, cleanup, assertNoPageErrors } = await H.setupGame(browser, { 'duel-app-nutcracker_knockout': 'on' }, NAMES);
  try {
    const turn = await H.drawGift(host, roomCode, 'Tie Gift');
    const p = await H.playersByName(roomCode);
    const opener = H.openerNameOf(turn, p);
    const [t1, t2, watcher] = NAMES.filter((n) => n !== opener);
    await H.allBid(pages, opener, { [t1]: 2, [t2]: 2, [watcher]: 0 });
    await H.revealBids(host);
    await H.openerFights(pages[opener]);
    const t = await H.waitForTurnPhase(roomCode, 'minigame_arena');
    expect(t).toMatchObject({ tieGame: 'nutcracker_knockout', tieArena: true, minigameGoal: 'pick_one' });
    expect([...t.tiedBidders].sort()).toEqual([p[t1].id, p[t2].id].sort());
    const a = await H.dbGet(roomCode, 'arena');
    expect(a).toMatchObject({ gameId: 'nutcracker_knockout', mode: 'direct_duel' });
    expect([...a.duelists].sort()).toEqual([p[t1].id, p[t2].id].sort());
    // the tied pair have the game on their phones; the Opener and the fourth watch
    await expect(pages[t1].getByTestId('robot-pads')).toBeVisible({ timeout: 15000 });
    await expect(pages[opener].getByTestId('robot-pads')).toHaveCount(0);

    // t1 knocks t2 out
    const winner = p[t1].id, loser = p[t2].id;
    await H.dbPut(roomCode, 'arena', { ...a, lifecycle: 'completed', deadlines: [], endedAt: Date.now() - 2500,
      result: { gameId: a.gameId, instanceId: a.instanceId, status: 'resolved', mode: a.mode, winners: [winner], losers: [loser], reason: 'knockout',
        duel: { duelists: a.duelists, winningDuelistId: winner, losingDuelistId: loser, resolutionReason: 'knockout' } } });
    await expect(pages[t2].getByTestId('ceremony-headline')).toHaveText(`${t1} wins the tie!`, { timeout: 10000 });
    await expect(pages[t2].getByTestId('ceremony-sub')).toContainText(`Next: a duel with ${opener}`);
    await expect(pages[t2].getByTestId('ceremony-prize')).toHaveCount(0);       // a tie's game promises no gift
    // the console says the same in a line (it shows no ending of its own)
    await expect(host.getByTestId('np-line')).toContainText(`${t1} wins the tie!`);
    await expect(host.getByTestId('np-line')).toContainText(`Next: a duel with ${opener}`);
    await expect(host.getByTestId('arena-ceremony')).toHaveCount(0);
    if (process.env.SHOT_DIR) { await host.waitForTimeout(900); await pages[t2].screenshot({ path: `${process.env.SHOT_DIR}/tie-arena-end-phone.png` }); await host.screenshot({ path: `${process.env.SHOT_DIR}/tie-arena-end-console.png` }); }

    // the room hands it on by itself: the winner pays their bid and duels the Opener
    const duel = await H.waitForTurnPhase(roomCode, 'duel', 25000);
    expect(duel.challengerId).toBe(winner);
    expect(duel.defenderId).toBe(p[opener].id);
    expect(duel.duelGameWinner).toBeUndefined();
    const after = await H.playersByName(roomCode);
    expect(after[t1].chips).toBe(p[t1].chips - 2);
    expect(after[t2].chips).toBe(p[t2].chips);
    expect((await H.dbGet(roomCode, 'arena')) ?? null).toBeNull();
    assertNoPageErrors();
  } finally { await cleanup(); }
});
