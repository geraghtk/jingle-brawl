// Which duel the duellists play: the defender picks from the host's list, or the wheel spins
// (on the TV and every phone, landing on the same duel); an in-app game settles the duel itself.
const { test, expect } = require('@playwright/test');
const H = require('./helpers');
const SF = require('./setup-form');

const NAMES = ['Alice', 'Bob', 'Charlie'];

async function setup(browser, settings) {
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, { 'vote-window': '0', ...settings });
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, roomCode, NAMES);
  const { p, opener, bidder, spectator } = await H.bidIntoDuel(host, roomCode, pages, NAMES, 'Duel Gift');
  await H.waitForTurnPhase(roomCode, 'duel');
  return {
    host, roomCode, pages, p, opener, bidder, spectator,
    noErrors: () => expect([...errors, ...phoneErrors]).toEqual([]),
    also: (ctx) => contexts.push(ctx),                       // (another screen the test opened: closed with the rest)
    cleanup: async () => { await hostCtx.close(); for (const c of contexts) await c.close(); },
  };
}

test('the defender picks the duel from the host\'s list; every screen shows it; then the winner can be called', async ({ browser }) => {
  const s = await setup(browser, { 'duel-pick': 'defender', 'duel-games': 'Rock, Paper, Scissors\nThumb War\nStaring Contest' });
  try {
    const { host, pages, p, opener, bidder, spectator } = s;
    // the opener defends: their phone lists the duels
    await expect(pages[opener].getByTestId('duel-game-1')).toHaveText('Thumb War');
    await expect(pages[spectator].locator('#status-card')).toContainText(`${opener} is picking the duel`);
    await expect(pages[spectator].getByTestId(`vote-${p[bidder].id}`)).toHaveCount(0); // no voting yet
    // the console says it in words, with a button to spin for them; no winner buttons until the duel is known
    await expect(host.getByTestId('np-state')).toHaveText(`${opener} is picking the duel`);
    await expect(host.getByTestId('host-spin')).toBeVisible();
    await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toHaveCount(0);

    await pages[opener].getByTestId('duel-game-1').click();
    await expect(host.getByTestId('duel-game-name')).toHaveText('Thumb War');
    await expect(host.getByTestId('np-state')).toHaveText(`${opener} picked it`);
    for (const n of [bidder, spectator, opener]) await expect(pages[n].getByTestId('phone-duel-game')).toContainText('Thumb War');
    await pages[spectator].getByTestId(`vote-${p[bidder].id}`).click(); // voting is open now
    await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toBeEnabled();
    await H.declareWinner(host, opener);
    await H.waitForGame(s.roomCode, (g) => (g.lastDuel?.winnerId === p[opener].id ? g : false), { label: 'duel resolved' });
    s.noErrors();
  } finally {
    await s.cleanup();
  }
});

test('the wheel spins on the TV and on every phone and lands on the same duel', async ({ browser }) => {
  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': 'Thumb War\nStaring Contest\nArm Wrestle\nOdds & Evens' });
  try {
    const { host, pages, p, opener, bidder, spectator } = s;
    // (the console draws no wheel: it says one is spinning, and has no winner buttons until it stops)
    await expect(host.getByTestId('np-state')).toHaveText('The wheel is spinning');
    await expect(host.getByTestId('duel-wheel')).toHaveCount(0);
    for (const n of NAMES) await expect(pages[n].getByTestId('duel-wheel')).toBeVisible();
    await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toHaveCount(0); // until it stops
    const turn = await H.waitForGame(s.roomCode, (g) => g.currentTurn?.duelGame && g.currentTurn, { label: 'duel game' });
    expect(turn.duelGame.via).toBe('wheel');
    expect(turn.wheel.options.map((o) => o.name)).toEqual(['Thumb War', 'Staring Contest', 'Odds & Evens', 'Arm Wrestle']);   // (in the order Setup lists them)
    await expect(host.getByTestId('duel-game-name')).toHaveText(turn.duelGame.name, { timeout: 8000 });
    for (const n of [opener, bidder, spectator]) await expect(pages[n].getByTestId('phone-duel-game')).toContainText(turn.duelGame.name);
    await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toBeEnabled();
    s.noErrors();
  } finally {
    await s.cleanup();
  }
});

test('the wheel stays up, landed on the chosen game, after it stops', async ({ browser }) => {
  // It used to be taken off the screens within a quarter second of stopping (it was shown only while a
  // whole-second countdown said "spinning"), so nobody saw where it landed. Now it holds for WHEEL_HOLD_MS.
  const SPIN_MS = 4800, WHEEL_HOLD_MS = 1600;
  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': 'Thumb War\nStaring Contest\nArm Wrestle\nOdds & Evens' });
  const screen = await H.openTv(browser, s.roomCode);                      // (opened mid-spin: it joins the same spin)
  try {
    const { host, pages, opener } = s;
    const { tv } = screen;
    const turn = await H.waitForGame(s.roomCode, (g) => typeof g.currentTurn?.wheel?.spunAt === 'number' && g.currentTurn, { label: 'spun' });
    const name = turn.duelGame.name;
    // (the room server runs on this machine: its clock is this one)
    const wait = async (until) => { const ms = until - Date.now(); if (ms > 0) await host.waitForTimeout(ms); };
    await wait(turn.wheel.spunAt + SPIN_MS + 250);
    for (const page of [tv, pages[opener]]) {
      const wheel = page.getByTestId('duel-wheel');
      await expect(wheel).toBeVisible();
      await expect(wheel).toHaveAttribute('data-state', 'landed');
      await expect(wheel).toHaveAttribute('data-landed', name);
      await expect(page.getByTestId('wheel-result')).toHaveText(name);
    }
    await expect(tv.getByTestId('duel-game-name')).toHaveCount(0);             // nothing has taken over yet
    await wait(turn.wheel.spunAt + SPIN_MS + WHEEL_HOLD_MS);
    await expect(tv.getByTestId('duel-game-name')).toHaveText(name, { timeout: 3000 });
    await expect(host.getByTestId('duel-game-name')).toHaveText(name);
    await expect(pages[opener].getByTestId('phone-duel-game')).toContainText(name);
    await expect(host.getByTestId('duel-wheel')).toHaveCount(0);
    s.noErrors();
    expect(screen.errors).toEqual([]);
  } finally {
    await screen.ctx.close();
    await s.cleanup();
  }
});

test('the Under-16 Exception: a player who joined as under 16 picks the duel, even where the wheel would', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser, { 'vote-window': '0', 'duel-pick': 'defender', 'duel-games': 'Thumb War\nArm Wrestle' });
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, ['Alice', 'Bob']);
  const kidCtx = await browser.newContext({ viewport: { width: 390, height: 844 } });
  try {
    // the kid ticks "I'm under 16" and gives an age; adults are never asked
    const kid = await kidCtx.newPage();
    await kid.goto(`${H.PLAYER_BASE}/player.html?room=${roomCode}&testId=9&name=Kid`);
    await kid.getByTestId('under-16').check();
    await expect(kid.getByTestId('join')).toBeDisabled(); // pick an age first
    await kid.getByTestId('age').selectOption('10');
    await kid.getByTestId('join').click();
    await kid.waitForSelector('#game-screen', { state: 'visible' });
    const p = await H.playersByName(roomCode);
    expect(p.Kid.age).toBe(10);
    expect(p.Alice.age).toBeUndefined();

    await H.startGame(host, roomCode);
    const turn = await H.drawGift(host, roomCode, 'Kid Gift');
    // a yield duel would normally spin the wheel — the kid's age overrides that
    await H.dbPatch(roomCode, { currentTurn: { phase: 'duel', challengerId: p.Kid.id, defenderId: p.Alice.id, giftId: turn.giftId, pot: 0, isYieldDuel: true } });
    await expect(kid.locator('#status-card')).toContainText("You're under 16, so you pick");
    await expect(pages.Alice.locator('#status-card')).toContainText('Kid is picking the duel');
    await expect(host.getByTestId('np-state')).toHaveText('Kid is picking the duel · under-16 rule');
    await expect(host.getByTestId('duel-wheel')).toHaveCount(0);

    await kid.getByTestId('duel-game-1').click();
    await expect(host.getByTestId('duel-game-name')).toHaveText('Arm Wrestle');
    await expect(host.getByTestId('np-state')).toHaveText('Kid picked it');
    await expect(pages.Bob.getByTestId('phone-duel-game')).toContainText('Arm Wrestle');
  } finally {
    await hostCtx.close();
    await kidCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('an in-app duel game settles it: everyone plays Whack-an-Elf, the better-placed duellist wins the duel', async ({ browser }) => {
  test.setTimeout(90000);
  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-whack_elf': 'on' });
  try {
    const { host, roomCode, pages, p, opener, bidder } = s;
    await expect(host.getByTestId('duel-game-name')).toContainText('Whack-an-Elf', { timeout: 8000 });
    await expect(host.getByTestId(`modal-winner-${p[opener].id}`)).toHaveCount(0, { timeout: 10000 }); // the game decides (after the 4.8 s spin)
    await H.startDuelApp(host);
    await H.waitForTurnPhase(roomCode, 'minigame_party');
    for (const n of NAMES) await expect(pages[n].locator('#party-card')).toContainText('Whack-an-Elf');
    const skip = () => host.getByTestId('skip-party-phase').click();
    await skip(); // intro → playing
    await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'playing' ? g : false), { label: 'playing' });
    // the defender (opener) out-whacks the challenger
    await H.dbPatch(roomCode, { [`minigame/scores/${p[opener].id}`]: { score: 9, final: true }, [`minigame/scores/${p[bidder].id}`]: { score: 3, final: true } });
    // the console shows no game: a card says what is on and how long is left
    await expect(host.getByTestId('np-title')).toContainText('Whack-an-Elf');
    await expect(host.getByTestId('np-state')).toHaveText('Playing');
    await expect(host.getByTestId('np-clock')).toHaveText(/^\d+s$/);
    await expect(host.getByTestId('whack-stage')).toHaveCount(0);
    await skip(); // → results
    const mg = await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'results' ? g.minigame : false), { label: 'results' });
    expect(mg.results.winners).toEqual([p[opener].id]);
    // the results are the one announcement: who won the duel and what they take (here the opener keeps the gift and takes the pot)
    await expect(host.getByTestId('np-line')).toContainText(`${opener} wins the duel!`);
    await expect(pages[bidder].getByTestId('ceremony-headline')).toHaveText(`${opener} wins the duel!`);
    await expect(pages[bidder].getByTestId('ceremony-stakes')).toBeVisible();
    await skip(); // → back to the duel, which the host settles with the game's winner
    const g = await H.waitForGame(roomCode, (x) => (x.lastDuel?.winnerId ? x : false), { label: 'duel resolved', timeout: 10000 });
    expect(g.lastDuel).toMatchObject({ winnerId: p[opener].id, loserId: p[bidder].id });
    // settled without a second announcement: no verdict on the console, none on the duelists' phones
    expect(g.lastDuel.announced).toBe(true);
    await host.waitForTimeout(1200);
    await expect(host.locator('#duel-verdict')).toHaveCount(0);
    for (const n of [opener, bidder]) await expect(pages[n].locator('#duel-result-modal.active')).toHaveCount(0);
    s.noErrors();
  } finally {
    await s.cleanup();
  }
});

/** Scribble on a phone's Draw Off canvas, then submit it. */
async function drawAndSubmit(page, strokes) {
  await scribble(page, strokes);
  await page.getByTestId('drawoff-submit').click();
}
async function scribble(page, strokes) {
  const box = await page.locator('#drawing-canvas').boundingBox();
  for (let i = 0; i < strokes; i++) {
    await page.mouse.move(box.x + 20 + i * 9, box.y + 20);
    await page.mouse.down();
    await page.mouse.move(box.x + 40 + i * 11, box.y + box.height - 30, { steps: 4 });
    await page.mouse.up();
  }
}

test('the review is read aloud on the shared screen with an ElevenLabs key: checked in Setup, stopped and replayed by the host', async ({ browser }) => {
  test.setTimeout(150000);
  const shot = (page, name) => (process.env.SHOT_DIR ? page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }) : null);
  // Setup: a player reads unless the host ticks that they have a key; a refused one is said so
  const ctx = await browser.newContext();
  const setupPage = await ctx.newPage();
  await setupPage.goto('/host.html');
  await setupPage.getByTestId('setup-tab-games').click();
  await setupPage.locator('#setting-duel-app-draw_off').check();
  await expect(setupPage.locator('#setting-critic-voice-key')).toHaveCount(0);
  await expect(setupPage.getByTestId('critic-voice-who')).toContainText('A player');
  await setupPage.locator('#setting-critic-voice-on').check();
  await expect(setupPage.locator('#setting-critic-voice-zara')).toBeChecked();
  // a recorded line of each voice, played without a key
  for (const v of ['zara', 'giles', 'hale']) {
    const res = await setupPage.request.get(`/voice/${v}.mp3`);
    expect([res.status(), res.headers()['content-type']]).toEqual([200, 'audio/mpeg']);
  }
  await setupPage.getByTestId('setting-critic-voice-hear-giles').click();
  await expect(setupPage.getByTestId('setting-critic-voice-hear-giles')).toHaveText('Stop');
  await setupPage.getByTestId('setting-critic-voice-hear-giles').click();
  await expect(setupPage.getByTestId('setting-critic-voice-hear-giles')).toHaveText('Hear it');
  await setupPage.locator('#setting-critic-voice-key').fill('sk-refuse-me');
  await setupPage.getByTestId('critic-voice-key-check').click();
  await expect(setupPage.getByTestId('critic-voice-key-status')).toContainText('refused that key');
  await setupPage.locator('#setting-critic-voice-key').fill('xi-good');
  await setupPage.getByTestId('critic-voice-key-check').click();
  await expect(setupPage.getByTestId('critic-voice-key-status')).toContainText('works with your key');
  await setupPage.locator('#critic-voice-setting').scrollIntoViewIfNeeded();
  await shot(setupPage, 'voice-setup');
  await ctx.close();

  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-draw_off': 'on', 'ai-critic-key': 'sk-e2e-secret-key', 'critic-voice-on': 'on', 'critic-voice-hale': 'on', 'critic-voice-key': 'xi-e2e-secret' });
  try {
    const { host, roomCode, pages, opener, bidder } = s;
    const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
    s.also(tvCtx);
    await tv.mouse.click(5, 5);                                       // (a browser plays nothing before the first touch)
    await expect(host.getByTestId('voice-status')).toContainText('Hale');
    // both keys came from Setup: the console asks for neither again, and either can be changed
    for (const id of ['critic-key', 'voice-key']) {
      await expect(host.getByTestId(`${id}-held`)).toContainText('already in');
      await expect(host.getByTestId(id)).toHaveCount(0);
    }
    await host.getByTestId('voice-key-change').click();
    await expect(host.getByTestId('voice-key')).toBeVisible();
    await host.getByRole('button', { name: 'Keep the old one' }).click();
    await expect(host.getByTestId('voice-key-held')).toBeVisible();
    await H.startDuelApp(host);
    await H.waitForTurnPhase(roomCode, 'minigame_draw_off');
    await expect(pages[opener].getByTestId('drawoff-consent')).toContainText('ElevenLabs');
    for (const n of [opener, bidder]) await pages[n].getByTestId('drawoff-consent-ok').click();
    await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'drawing' ? g : false), { label: 'drawing', timeout: 15000 });
    // (the fake critic scores by a drawing's length: chosen here, so there is always a winner)
    const p = s.p;
    await H.dbPatch(roomCode, { [`minigame/submissions/${p[opener].id}`]: `data:image/jpeg;base64,${'A'.repeat(60)}`, [`minigame/submissions/${p[bidder].id}`]: `data:image/jpeg;base64,${'B'.repeat(12)}` });
    const mg = await H.waitForGame(roomCode, (g) => (g.minigame?.voice?.state === 'ready' ? g.minigame : false), { label: 'the reading is made', timeout: 15000 });
    await expect(tv.locator('html')).toHaveAttribute('data-reading', mg.voice.id, { timeout: 10000 });
    await expect(tv.getByTestId('tv-drawoff-next')).toContainText('When the critic has finished');
    await shot(tv, 'voice-tv');
    await host.getByTestId('review-voice').click();
    await expect(tv.locator('html')).not.toHaveAttribute('data-reading', /./);
    await shot(host, 'voice-host');
    await host.getByTestId('review-voice').click();
    await expect(tv.locator('html')).toHaveAttribute('data-reading', mg.voice.id);
    for (const page of [host, tv]) await expect(page.locator('body')).not.toContainText('xi-e2e-secret');
    s.noErrors();
  } finally {
    await s.cleanup();
  }
});

test('the Game Lab tests the AI critic: a judge, a key and a voice given there, a photo from one phone, a bot for the other artist, and back to the lobby', async ({ browser }) => {
  test.setTimeout(150000);
  const shot = (page, name) => (process.env.SHOT_DIR ? page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }) : null);
  const r = await H.createGame(browser, {});                          // (a game without AI Art Critic in it)
  const { pages, contexts, errors } = await H.joinPlayers(browser, r.roomCode, ['Alice']);
  const { ctx: tvCtx, tv } = await H.openTv(browser, r.roomCode);
  try {
    const { host } = r, phone = pages.Alice;
    await tv.mouse.click(5, 5);
    await expect(host.getByTestId('critic-card')).toHaveCount(0);
    await host.getByTestId('lab-open').click();
    await host.getByTestId('lab-game').selectOption('draw_off');
    await expect(host.getByTestId('lab-start')).toBeDisabled();        // (it takes two)
    await host.getByTestId('lab-add-bot').click();
    await host.getByTestId('lab-draw').selectOption('paper');
    const modal = host.getByTestId('lab-modal');
    await modal.getByTestId('critic-judge').selectOption('openai');
    // (the test server has a critic of its own: nothing need be entered, and a host may still use theirs)
    await expect(modal.getByTestId('critic-key-held')).toContainText('This server has its own');
    await modal.getByTestId('critic-key-change').click();
    await modal.getByTestId('critic-key').fill('sk-lab-secret');
    await modal.getByTestId('critic-key-use').click();
    await expect(modal.getByTestId('critic-status')).toContainText('Ready');
    await expect(modal.getByTestId('critic-key-held')).toContainText('Your OpenAI key is already in');
    await expect(modal.getByTestId('critic-key')).toHaveCount(0);
    await modal.getByTestId('voice-on').check();
    await modal.getByTestId('voice-key').fill('xi-lab-secret');
    await modal.getByTestId('voice-key-use').click();
    await expect(modal.getByTestId('voice-status')).toContainText('Zara (ElevenLabs)');
    await modal.locator('#console-voice-giles').check();
    await expect(modal.getByTestId('voice-status')).toContainText('Giles (ElevenLabs)');   // (the key is kept)
    await shot(host, 'lab-critic-modal');
    await host.getByTestId('lab-start').click();
    await phone.getByTestId('drawoff-consent-ok').click();
    await H.waitForGame(r.roomCode, (g) => (g.minigame?.phase === 'drawing' ? g : false), { label: 'drawing', timeout: 15000 });
    await expect(tv.locator('#phase-badge')).toContainText('GAME LAB');
    await expect(host.getByTestId('critic-card')).toBeVisible();
    // the photo (picked from the phone's own pictures), and the bot's doodle
    const png = await phone.screenshot();
    await phone.getByTestId('paper-album').setInputFiles({ name: 'page.png', mimeType: 'image/png', buffer: png });
    await phone.getByTestId('paper-send').click();
    const id = Object.keys(await H.dbGet(r.roomCode, 'players')).find((x) => x.startsWith('bot_'));
    await H.waitForGame(r.roomCode, (g) => (g.minigame?.submissions?.[id] || g.minigame?.phase !== 'drawing' ? g : false), { label: 'the bot draws', timeout: 60000 });
    const done = await H.waitForGame(r.roomCode, (g) => (g.minigame?.phase === 'results' ? g : false), { label: 'judged', timeout: 20000 });
    expect(done.phase).toBe('lobby');
    await tv.waitForTimeout(1200);
    await shot(tv, 'lab-critic-tv'); await shot(host, 'lab-critic-host'); await shot(phone, 'lab-critic-phone');
    await expect(phone.getByTestId('drawoff-practice')).toBeVisible();
    await expect(phone.getByTestId('drawoff-continue')).toHaveCount(0);
    await host.getByTestId('lab-again').click();
    await expect(phone.getByTestId('drawoff-consent')).toBeVisible();
    await host.getByTestId('lab-end').click();
    await H.waitForGame(r.roomCode, (g) => !g.currentTurn, { label: 'back to the lobby' });
    for (const page of [host, tv, phone]) await expect(page.locator('body')).not.toContainText(/(sk|xi)-lab-secret/);
    expect([...r.errors, ...errors]).toEqual([]);
  } finally {
    await Promise.all([r.hostCtx, tvCtx, ...(Array.isArray(contexts) ? contexts : Object.values(contexts))].map((c) => c.close()));
  }
});

test('the critic\'s key stops working mid-duel: the drawings are kept, the host gives a new key, and the same drawings are judged', async ({ browser }) => {
  test.setTimeout(120000);
  // (the fake critic accepts this key and then cannot judge with it: an account out of credit)
  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-draw_off': 'on', 'ai-critic-key': 'sk-no-credit-left' });
  const shot = (page, name) => (process.env.SHOT_DIR ? page.screenshot({ path: `${process.env.SHOT_DIR}/${name}.png` }) : null);
  try {
    const { host, roomCode, pages, p, opener, bidder, spectator } = s;
    const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
    s.also(tvCtx);
    await expect(host.getByTestId('critic-status')).toContainText('Ready');
    await H.startDuelApp(host);
    await H.waitForTurnPhase(roomCode, 'minigame_draw_off');
    for (const n of [opener, bidder]) await pages[n].getByTestId('drawoff-consent-ok').click();
    await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'drawing' ? g : false), { label: 'drawing', timeout: 15000 });
    await drawAndSubmit(pages[opener], 6);
    await drawAndSubmit(pages[bidder], 2);
    const before = await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'stuck' ? g.minigame : false), { label: 'stuck', timeout: 15000 });
    // the console says why; the other screens only that the critic is away, with the drawings still up
    await expect(host.getByTestId('critic-fix-why')).toContainText('credit balance is too low');
    await expect(tv.getByTestId('tv-drawoff-status')).toContainText('The critic has stepped out');
    for (const n of [opener, bidder]) await expect(tv.getByTestId(`tv-drawcard-${p[n].id}`).locator('> img')).toBeVisible();
    await expect(pages[opener].getByTestId('drawoff-stuck-note')).toContainText('Your drawing is safe');
    await expect(pages[spectator].getByTestId('drawoff-stuck-note')).toContainText('Both drawings are safe');
    for (const page of [tv, ...Object.values(pages)]) await expect(page.locator('body')).not.toContainText('credit');
    await tv.waitForTimeout(800);
    await shot(tv, 'stuck-tv'); await shot(host, 'stuck-host'); await shot(pages[opener], 'stuck-phone');
    // a refused key is said so, and nothing is lost
    await host.getByTestId('critic-fix-key').fill('sk-refuse-me');
    await host.getByTestId('critic-fix-use').click();
    await expect(host.getByTestId('critic-fix-why')).toContainText('refused that key');
    await expect(host.getByTestId('drawoff-pick')).toBeVisible();
    await host.getByTestId('critic-fix-key').fill('sk-good-again');
    await host.getByTestId('critic-fix-key').press('Enter');
    const mg = await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'results' ? g.minigame : false), { label: 'judged', timeout: 15000 });
    expect(mg.submissions).toEqual(before.submissions);
    expect(Object.keys(mg.scores)).toHaveLength(2);
    await expect(host.getByTestId('critic-status')).toContainText('Ready');
    await expect(host.locator('body')).not.toContainText('sk-good-again');
    s.noErrors();
  } finally {
    await s.cleanup();
  }
});

test('AI Art Critic settles the duel: the two duellists draw, the critic, with the host key, picks the higher score', async ({ browser }) => {
  test.setTimeout(120000);
  // the server runs with JB_FAKE_CRITIC=1 in tests: scores come from the drawings, no network, no key spent
  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': '', 'duel-app-draw_off': 'on', 'ai-critic-key': 'sk-e2e-secret-key' });
  try {
    const { host, roomCode, pages, p, opener, bidder, spectator } = s;
    await expect(host.getByTestId('duel-game-name')).toContainText('AI Art Critic', { timeout: 8000 });
    const { ctx: tvCtx, tv } = await H.openTv(browser, roomCode);
    s.also(tvCtx);
    await expect(host.getByTestId('critic-status')).toContainText('Ready');
    await expect(host.locator('body')).not.toContainText('sk-e2e-secret-key');
    await H.startDuelApp(host);
    await H.waitForTurnPhase(roomCode, 'minigame_draw_off');
    // the critic is another company: each duellist agrees before a drawing is sent
    for (const n of [opener, bidder]) await pages[n].getByTestId('drawoff-consent-ok').click();
    await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'drawing' ? g : false), { label: 'drawing', timeout: 15000 });
    await expect(pages[spectator].getByTestId('drawoff-card')).toContainText('Watch the shared screen');
    // the room watches a drawing grow on the shared screen, before it is handed in
    await scribble(pages[opener], 6);
    const well = (n) => tv.getByTestId(`tv-drawcard-${p[n].id}`);
    await expect(well(opener).locator('> img')).toBeVisible({ timeout: 8000 });
    await expect(well(bidder).locator('> img')).toHaveCount(0);
    await expect(well(bidder)).toContainText('Drawing');
    if (process.env.SHOT_DIR) await tv.screenshot({ path: `${process.env.SHOT_DIR}/drawoff-live.png` });
    await pages[opener].getByTestId('drawoff-submit').click();
    await expect(well(opener)).toContainText('Done!');
    await expect(well(opener).locator('> img')).toBeVisible();
    await drawAndSubmit(pages[bidder], 2);
    const mg = await H.waitForGame(roomCode, (g) => (g.minigame?.phase === 'results' ? g.minigame : false), { label: 'judged', timeout: 15000 });
    const [o, b] = [mg.scores[p[opener].id].rating, mg.scores[p[bidder].id].rating];
    if (o !== b) {
      // the review is long and read aloud: the longest a critic may write, shown whole on the shared screen (nothing cut
      // off), and it stays until a duellist (or the host) presses Continue
      {
        const long = (n, text) => Array.from({ length: 40 }, () => text).join(' ').slice(0, n).trim();
        await H.dbPatch(roomCode, {
          'minigame/wittyVerdict': long(600, 'The gallery holds its breath, the critic adjusts a monocle that does not exist, and one of these reindeer is plainly a potato.'),
          [`minigame/scores/${p[opener].id}/critique`]: long(400, 'A bold study in what happens when ambition meets a thumb on a small screen.'),
          [`minigame/scores/${p[bidder].id}/critique`]: long(400, 'Somewhere a kindergarten is missing its finest abstract expressionist.'),
        });
        const verdict = tv.getByTestId('tv-drawoff-verdict');
        await expect(verdict).toContainText('plainly a potato');
        await expect(tv.locator('.tvs-drawcard')).toHaveCount(2);
        await tv.waitForTimeout(1200);                                              // (the cards have come up)
        if (process.env.SHOT_DIR) await tv.screenshot({ path: `${process.env.SHOT_DIR}/drawoff-review-long.png` });
        for (const loc of [verdict, ...(await tv.locator('.tvs-drawcard-critique').all())]) {
          const fit = await loc.evaluate((el) => ({ over: el.scrollHeight - el.clientHeight, px: parseFloat(getComputedStyle(el).fontSize), bottom: el.getBoundingClientRect().bottom, h: innerHeight }));
          expect(fit.over, 'the words are not cut off').toBeLessThanOrEqual(1);
          expect(fit.bottom, 'and they are inside the picture').toBeLessThanOrEqual(fit.h);
          expect(fit.px, 'at a size a room can read').toBeGreaterThanOrEqual(15);     // (1.7u of a 900 px picture is 15.3 px)
        }
        await expect(tv.getByTestId('tv-drawoff-next')).toContainText('Continue');
        await tv.waitForTimeout(16500);                                             // (it used to leave at 15 seconds)
        expect((await H.dbGet(roomCode, 'minigame')).phase).toBe('results');
        await expect(pages[spectator].getByTestId('drawoff-continue')).toHaveCount(0);
        await pages[o > b ? bidder : opener].getByTestId('drawoff-continue').click();   // (the loser has read enough)
      }
    }
    const g = await H.waitForGame(roomCode, (x) => (x.lastDuel?.winnerId || x.currentTurn?.duelGameOutcome ? x : false), { label: 'back to the duel', timeout: 30000 });
    if (o === b) {
      // a tie: nobody wins by default, the host picks
      await expect(host.getByTestId('duel-actions-hint')).toContainText('you pick the winner');
      await host.getByTestId(`modal-winner-${p[opener].id}`).click();
      await H.waitForGame(roomCode, (x) => (x.lastDuel?.winnerId ? x : false), { label: 'host picked' });
    } else {
      expect(g.lastDuel.winnerId).toBe(o > b ? p[opener].id : p[bidder].id);
    }
    s.noErrors();
  } finally {
    await s.cleanup();
  }
});

test('team games come up for a regular duel by default: the picker says who plays, and everyone is dealt onto a team', async ({ browser }) => {
  test.setTimeout(120000);
  const four = ['Alice', 'Bob', 'Charlie', 'Dana'];
  // the three team games ticked (the suite's helper otherwise ticks none)
  const { host, hostCtx, roomCode, errors } = await H.createGame(browser, { 'vote-window': '0', 'duel-pick': 'defender', 'duel-table-games': 'teams', 'duel-games': 'Thumb War' });
  const { pages, contexts, errors: phoneErrors } = await H.joinPlayers(browser, roomCode, four);
  try {
    expect([...(await H.dbGet(roomCode, 'settings')).duelAppGames].sort()).toEqual(['elf_tower_wars', 'mecha_santa', 'toy_workshop']);
    await H.startGame(host, roomCode);
    const turn = await H.drawGift(host, roomCode, 'Team Gift');
    const p = await H.playersByName(roomCode);
    const opener = H.openerNameOf(turn, p);
    const [bidder] = four.filter((n) => n !== opener);
    await H.allBid(pages, opener, { [bidder]: 1 });
    await H.revealBids(host);
    await H.clickStartDuel(host);
    await H.waitForTurnPhase(roomCode, 'duel');

    // the defender's list: the room game, then the team game, saying everyone plays
    const def = pages[opener];
    await expect(def.getByTestId('duel-game-0')).toHaveText('Thumb War');
    await expect(def.getByTestId('duel-game-1')).toContainText('Some Assembly Required');
    await expect(def.getByTestId('duel-game-who-1')).toHaveText('played on phones · in teams: everyone plays');
    await expect(def.getByTestId('duel-game-2')).toContainText('Mecha Santa');
    await expect(def.getByTestId('duel-game-3')).toContainText('Elf Snowball Chaos');
    await expect(def.getByTestId('duel-game-4')).toHaveCount(0);            // not every whole-table game: only teams by default

    await def.getByTestId('duel-game-1').click();
    await expect(host.getByTestId('duel-game-name')).toContainText('Some Assembly Required');
    await expect(pages[bidder].getByTestId('phone-duel-who')).toHaveText('on your phone · in teams: everyone plays');
    await H.startDuelApp(host);
    await H.waitForTurnPhase(roomCode, 'minigame_arena');
    const a = await H.dbGet(roomCode, 'arena');
    expect(a.mode).toBe('captain_teams');
    expect([...a.participants].sort()).toEqual(four.map((n) => p[n].id).sort());
    expect([...a.duelists].sort()).toEqual([p[opener].id, p[bidder].id].sort());
    expect([...errors, ...phoneErrors]).toEqual([]);
  } finally {
    await hostCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('Setup, the games on phones: every one but AI Art Critic is ticked to begin with; Clear and Tick all; the ticks are what the room gets', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const host = await ctx.newPage();
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
    await host.getByTestId('setup-group-games').click();                  // the settings are in groups: this one holds the games
    const box = (id) => host.locator(`#setting-duel-app-${id}`);
    const ALL = ['whack_elf', 'sketch_off', 'pass_the_gremlin', 'reindeer_ring_toss', 'toy_workshop', 'mecha_santa', 'elf_tower_wars', 'north_pole_snowboard_cross', 'nutcracker_knockout'];
    for (const id of ALL) await expect(box(id), id).toBeChecked();
    await expect(box('draw_off')).not.toBeChecked();                          // needs a judge set up: never automatic
    await expect(host.getByTestId('setup-summary-games')).toContainText('6 in the room · 9 on your phones');
    // grouped by who plays, so a first-time host can tell them apart
    await expect(host.locator('[data-kind="everyone"] input[type=checkbox]')).toHaveCount(4);
    await expect(host.locator('[data-kind="teams"] input[type=checkbox]')).toHaveCount(4);
    await expect(host.locator('[data-kind="two"] input[type=checkbox]')).toHaveCount(2);
    await expect(host.getByTestId('setup-tie-note')).toContainText('one of the phone games you ticked');
    await host.getByTestId('phone-games-none').click();
    for (const id of ALL) await expect(box(id), id).not.toBeChecked();
    await box('draw_off').check();
    await host.getByTestId('phone-games-all').click();                        // (Tick all leaves AI Art Critic as the host set it)
    for (const id of [...ALL, 'draw_off']) await expect(box(id), id).toBeChecked();
    await host.getByTestId('phone-games-none').click();
    // the ticks are the fine control: one game added by hand is what the room gets
    await box('reindeer_ring_toss').check();
    await host.getByRole('button', { name: /Create New Game/i }).click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const room = (await host.locator('#room-code-display').textContent()).trim();
    const settings = await H.dbGet(room, 'settings');
    expect(settings.duelAppGames).toEqual(['reindeer_ring_toss']);
    expect(settings.duelTableGames).toBeUndefined();
    expect(settings.tiebreakerMethod).toBeUndefined();
  } finally {
    await ctx.close();
  }
});

test('Setup, the duels in the room: ticked from a list, and your own added, changed and removed through a card', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const host = await ctx.newPage();
  const errors = [];
  host.on('pageerror', (e) => errors.push(e.message));
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
    await host.getByTestId('setup-group-games').click();
    const tick = (name) => host.locator(`[data-room-game="${name}"]`);
    // the ones with no props are ticked to begin with. Each lot shows five, and "More" adds the rest to the list
    for (const name of ['Rock, Paper, Scissors', 'Thumb War', 'Staring Contest', 'Odds & Evens', 'Arm Wrestle']) { await expect(tick(name), name).toBeChecked(); await tick(name).uncheck(); }
    await expect(tick('Dance-Off')).toHaveCount(0);
    await tick('Rhyme Battle').click();   // (the sixth: off the short list once it is not ticked)
    await host.getByTestId('room-more').click();
    await expect(host.getByTestId('room-more')).toHaveText('Less');
    for (const name of ['Rhyme Battle', 'Tongue Twister', 'Dance-Off', 'Trivia Showdown']) await expect(tick(name), name).not.toBeChecked();
    await expect(tick('Paper Plane Throw')).not.toBeChecked();                // (with the things from around the house)
    await expect(host.getByTestId('room-games-tested')).toContainText('Antler Ring Toss');
    await expect(host.getByTestId('room-games-tested')).toContainText('Robot Rumble');
    await expect(host.getByTestId('room-game-shop-antler-ring-toss')).toHaveAttribute('href', 'https://www.amazon.com/dp/B07YR3ZZSF');   // (with where to get the thing, opened apart from the game)
    await expect(host.getByTestId('room-game-shop-antler-ring-toss')).toHaveAttribute('target', '_blank');   // (and the ones played with a thing that is bought)
    await expect(host.getByTestId('room-games')).toContainText('Pin the other thumb for a count of three.');   // each says how it is won
    // and has a card that says how to play it; a thing it needs is on the card too
    await host.getByTestId('room-game-how-thumb-war').click();
    await expect(host.getByTestId('room-sheet')).toContainText('I declare a thumb war');
    await expect(host.getByTestId('room-sheet')).toContainText('Hold their thumb down for a count of three.');
    await host.getByTestId('room-sheet-close').click();
    await expect(host.getByTestId('room-sheet')).toHaveCount(0);
    await expect(tick('Thumb War')).not.toBeChecked();                        // (opening the card did not tick it)
    await host.getByTestId('room-game-how-antler-ring-toss').click();
    await expect(host.getByTestId('room-sheet')).toContainText('Inflatable antlers and rings');
    await host.keyboard.press('Escape');
    await expect(host.getByTestId('room-sheet')).toHaveCount(0);
    // only Thumb War and one of the extra ones tonight
    await tick('Thumb War').check();
    await tick('Dance-Off').check();
    await host.getByTestId('room-more').click();                              // ("Less": a ticked one stays in view)
    await expect(tick('Dance-Off')).toBeVisible();
    await expect(tick('Tongue Twister')).toHaveCount(0);

    // your own: a card, not a text box
    await host.getByTestId('room-game-add').click();
    const card = host.getByTestId('room-game-card');
    await expect(card).toBeVisible();
    await expect(host.getByTestId('room-game-name')).toBeFocused();
    await expect(host.getByTestId('room-game-save')).toBeDisabled();           // it needs a name
    await host.getByTestId('room-game-name').fill('thumb war');
    await expect(host.getByTestId('room-game-clash')).toBeVisible();           // not one that is already there
    await expect(host.getByTestId('room-game-save')).toBeDisabled();
    await host.getByTestId('room-game-name').fill('Cracker Pull');
    await host.getByTestId('room-game-how').fill('The bigger half wins');
    if (process.env.SHOT_DIR) { await host.waitForTimeout(400); await host.screenshot({ path: `${process.env.SHOT_DIR}/setup-own-game-card.png` }); }
    await host.getByTestId('room-game-save').click();
    await expect(card).toHaveCount(0);
    await expect(tick('Cracker Pull')).toBeChecked();
    await expect(host.getByTestId('setup-summary-games')).toContainText('3 in the room');
    // change it, cancel a second one with Escape, add and remove a third
    await host.getByTestId('room-game-edit-0').click();
    await expect(host.getByTestId('room-game-name')).toHaveValue('Cracker Pull');
    await host.getByTestId('room-game-how').fill('The bigger half of the cracker wins');
    await host.getByTestId('room-game-call').check();
    await host.getByTestId('room-game-save').click();
    await expect(host.getByTestId('room-games-own')).toContainText('The bigger half of the cracker wins');
    await host.getByTestId('room-game-add').click();
    await host.getByTestId('room-game-name').fill('Never Mind');
    await host.keyboard.press('Escape');
    await expect(card).toHaveCount(0);
    await expect(tick('Never Mind')).toHaveCount(0);
    await host.getByTestId('room-game-add').click();
    await host.getByTestId('room-game-name').fill('Sock Toss');
    await host.getByTestId('room-game-save').click();
    await host.getByTestId('room-game-remove-1').click();
    await expect(tick('Sock Toss')).toHaveCount(0);

    await host.getByRole('button', { name: /Create New Game/i }).click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const room = (await host.locator('#room-code-display').textContent()).trim();
    const settings = await H.dbGet(room, 'settings');
    expect(settings.duelGames).toBe('Thumb War\nDance-Off\nCracker Pull');
    expect(settings.roomGames).toEqual([{ name: 'Cracker Pull', how: 'The bigger half of the cracker wins', call: true }]);
    expect(errors).toEqual([]);
  } finally {
    await ctx.close();
  }
});

test('a duel in the room says how it is won under its name, on the console and the phones', async ({ browser }) => {
  const s = await setup(browser, { 'duel-pick': 'wheel', 'duel-games': 'Thumb War' });
  try {
    await expect(s.host.getByTestId('duel-game-name')).toContainText('Thumb War', { timeout: 15000 });
    await expect(s.host.getByTestId('duel-game-how')).toHaveText('Pin the other thumb for a count of three.');
    await expect(s.pages[s.spectator].getByTestId('phone-duel-how')).toHaveText('Pin the other thumb for a count of three.', { timeout: 15000 });
    s.noErrors();
  } finally { await s.cleanup(); }
});

test('the wheel is the moment: it takes most of the shared screen while it spins, and the width of the card on a phone', async ({ browser }) => {
  const { host, hostCtx, roomCode } = await H.createGame(browser, { 'vote-window': '0', 'duel-pick': 'wheel', 'duel-games': 'Thumb War\nStaring Contest\nArm Wrestle\nOdds & Evens' });
  const { tv, ctx: tvCtx } = await H.openTv(browser, roomCode);
  const { pages, contexts } = await H.joinPlayers(browser, roomCode, NAMES);
  try {
    await H.bidIntoDuel(host, roomCode, pages, NAMES, 'Wheel Gift');
    const wheel = tv.getByTestId('duel-wheel');
    await expect(wheel).toBeVisible({ timeout: 15000 });
    const view = tv.viewportSize();
    const box = await wheel.boundingBox();
    expect(box.height / view.height).toBeGreaterThan(0.8);                  // (it was 0.66 of the picture, under a strip)
    expect(box.y).toBeGreaterThanOrEqual(0);
    expect(box.y + box.height).toBeLessThanOrEqual(view.height);            // and all of it is in the picture
    // the two corners are either side of it, full height, and curve in round it: the red one's sticker, face, name
    // and role are all left of the wheel's rim, the green one's all right of it, and none is under the wheel
    const rim = await tv.evaluate(() => {
      const svg = document.querySelector('#duel-modal-overlay .duel-wheel svg').getBoundingClientRect();
      const r = svg.width * 100 / 208;                                       // (ui/wheelLayout.ts: the rim is 100 of the box's 208)
      return { cx: svg.left + svg.width / 2, cy: svg.top + svg.width * 111 / 208, r };
    });
    for (const side of ['red', 'green']) {
      const parts = tv.locator(`.duel-corner.${side}`).locator('.corner-sticker, .corner-avatar .f6-avatar, .corner-name .fit-name, .corner-role');
      expect(await parts.count()).toBe(4);
      for (const part of await parts.all()) {
        await expect(part).toBeVisible();
        const b = await part.boundingBox();
        const nearX = Math.max(b.x, Math.min(rim.cx, b.x + b.width)), nearY = Math.max(b.y, Math.min(rim.cy, b.y + b.height));
        expect(Math.hypot(nearX - rim.cx, nearY - rim.cy), `${side} ${await part.getAttribute('class')}`).toBeGreaterThan(rim.r);
        expect(b.x).toBeGreaterThanOrEqual(0);
        expect(b.x + b.width).toBeLessThanOrEqual(view.width);
        if (side === 'red') expect(b.x + b.width).toBeLessThan(rim.cx); else expect(b.x).toBeGreaterThan(rim.cx);
      }
      const corner = await tv.locator(`.duel-corner.${side}`).boundingBox();
      expect(corner.height / view.height, side).toBeGreaterThan(0.8);
    }
    // the console's prompt ("First: which duel?") is the host's: the room's picture does not carry it
    await expect(tv.getByTestId('duel-actions-hint')).toBeHidden();
    if (process.env.SHOT_DIR) await tv.screenshot({ path: `${process.env.SHOT_DIR}/wheel-tv.png` });
    const phone = pages[NAMES[0]];
    const pw = await phone.getByTestId('duel-wheel').boundingBox();
    expect(pw.width).toBeGreaterThanOrEqual(290);
    expect(pw.x).toBeGreaterThanOrEqual(0);
    expect(pw.x + pw.width).toBeLessThanOrEqual(phone.viewportSize().width);
  } finally {
    await hostCtx.close(); await tvCtx.close();
    for (const c of contexts) await c.close();
  }
});

test('Setup, the game cards: a whole kind of game goes in or out in one press, a card opens the rules, and the room gets what was ticked', async ({ browser }) => {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 } });   // a phone: the cards are one column and nothing runs off the side
  const host = await ctx.newPage();
  const errors = [];
  host.on('pageerror', (e) => errors.push(String(e)));
  try {
    await host.goto(`${H.BASE}/host.html`);
    await SF.walkSetup(host); await SF.showTab(host, 'games');   // (through Setup's three steps, then back to the games)
    const box = (id) => host.locator(`#setting-duel-app-${id}`);
    await expect(host.locator('[data-testid^=preset-]')).toHaveCount(0);
    await expect(host.locator('[data-game-card]')).toHaveCount(10);
    for (const card of await host.locator('[data-game-card]').all()) {
      await expect(card.locator('.gc-pic')).toHaveJSProperty('complete', true);
      expect(await card.locator('.gc-pic').evaluate((i) => i.naturalWidth), await card.getAttribute('data-game-card')).toBeGreaterThan(0);
      await expect(card.locator('.sg-tag').first()).toHaveText(/^(Under a minute|About \d minutes?)$/);
    }
    await expect(host.getByTestId('duel-app-needs-mecha_santa')).toHaveText('Shared screen');
    expect(await host.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

    // each kind says how many of its games are in, and goes out or in whole
    await expect(host.getByTestId('kind-count-everyone')).toHaveText('4 of 4 in');
    await expect(host.getByTestId('kind-count-two')).toHaveText('1 of 2 in');                // (AI Art Critic starts out)
    await host.getByTestId('kind-none-teams').click();
    for (const id of ['toy_workshop', 'mecha_santa', 'elf_tower_wars', 'north_pole_snowboard_cross']) await expect(box(id), id).not.toBeChecked();
    for (const id of ['whack_elf', 'sketch_off', 'pass_the_gremlin', 'reindeer_ring_toss', 'nutcracker_knockout']) await expect(box(id), id).toBeChecked();
    await expect(host.getByTestId('kind-count-teams')).toHaveText('0 of 4 in');
    await expect(host.getByTestId('setup-summary-games')).toContainText('5 on your phones');
    await box('toy_workshop').check();
    await expect(host.getByTestId('kind-count-teams')).toHaveText('1 of 4 in');
    await host.getByTestId('kind-none-two').click();
    await host.getByTestId('kind-all-two').click();                                          // ("All" leaves AI Art Critic as the host set it)
    await expect(box('nutcracker_knockout')).toBeChecked();
    await expect(box('draw_off')).not.toBeChecked();
    await box('draw_off').check();
    await host.getByTestId('kind-none-two').click();                                         // ("None" takes it out with the rest)
    await expect(box('draw_off')).not.toBeChecked();
    await expect(host.getByTestId('kind-count-two')).toHaveText('0 of 2 in');
    await host.getByTestId('kind-all-teams').click();
    await expect(host.getByTestId('kind-count-teams')).toHaveText('4 of 4 in');
    await host.getByTestId('kind-none-teams').click();
    await box('toy_workshop').check();

    // a card opens the game's rules and the facts a host chooses by
    await host.getByTestId('game-rules-toy_workshop').click();
    const sheet = host.getByTestId('game-sheet');
    await expect(sheet).toContainText('Some Assembly Required');
    await expect(sheet).toContainText('Two teams');
    await expect(sheet).toContainText('About 2 minutes');
    await expect(sheet).toContainText('Needs a shared screen in each home');
    await host.keyboard.press('Escape');
    await expect(sheet).toHaveCount(0);
    await expect(box('toy_workshop')).toBeChecked();                       // (opening the rules did not flip the switch)

    await host.getByRole('button', { name: /Create New Game/i }).click();
    await host.waitForSelector('#game-screen', { state: 'visible' });
    const room = (await host.locator('#room-code-display').textContent()).trim();
    const settings = await H.dbGet(room, 'settings');
    expect([...settings.duelAppGames].sort()).toEqual(['pass_the_gremlin', 'reindeer_ring_toss', 'sketch_off', 'toy_workshop', 'whack_elf']);
    expect(errors).toEqual([]);
  } finally {
    await ctx.close();
  }
});
