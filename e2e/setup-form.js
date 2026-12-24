// @ts-check
// Filling in the host's Setup screen by its controls, for the browser tests and the tools that drive the real
// pages (the photograph tools, the persona agents, the live table). `settings` maps a control to its value:
//   '<id>': value           the <select>, tick box or text field `#setting-<id>`
//   'duel-games': text      the duels played in the room, one per line ('' = none): the ones Setup offers are
//                           ticked, anything else is added through "Add your own game"
//   'phone-games': 'all' | 'none' | 'teams'   the games on phones, before any 'duel-app-<id>' tick
//   'duel-app-<id>': 'on'   one game on phones
//   'remote': 'on'          "We're playing on a video call" (set first: it lays its own choices on the lists)
//   'remote-own': 'on'      ...and every home has the shared screen open on a screen of its own
// Older names still work: 'duel-table-games' ('all' | 'off' | 'teams') is 'phone-games', and 'tiebreaker-method'
// ticks that game (a tied bid is settled by a ticked phone game; with none ticked, by Whack-an-Elf).

/** The team games (a tick each). */
const TEAM_GAMES = ['gift_conveyor', 'mecha_santa', 'elf_tower_wars'];

/** @param {import('@playwright/test').Page} host  @param {string} text */
async function setRoomGames(host, text) {
  const want = String(text).split('\n').map((x) => x.trim()).filter(Boolean);
  // (each lot of room games shows a handful: "More" puts the rest in the list)
  for (const id of ['room-more', 'room-ideas']) { const b = host.getByTestId(id); if ((await b.count()) && (await b.getAttribute('aria-expanded')) === 'false') await b.click(); }
  const boxes = host.locator('[data-room-game]');
  const offered = await boxes.evaluateAll((els) => els.map((e) => e.getAttribute('data-room-game') || ''));
  const has = (name) => offered.find((o) => o.toLowerCase() === name.toLowerCase());
  for (const name of offered) await host.locator(`[data-room-game="${name}"]`).setChecked(want.some((w) => w.toLowerCase() === name.toLowerCase()));
  for (const name of want.filter((w) => !has(w))) {
    await host.getByTestId('room-game-add').click();
    await host.getByTestId('room-game-name').fill(name);
    await host.getByTestId('room-game-save').click();
    await host.getByTestId('room-game-card').waitFor({ state: 'detached' });
  }
}

/** @param {import('@playwright/test').Page} host  @param {'all' | 'none' | 'off' | 'teams'} which */
async function setPhoneGames(host, which) {
  await host.getByTestId(which === 'all' ? 'phone-games-all' : 'phone-games-none').click();
  if (which === 'teams') for (const id of TEAM_GAMES) await host.locator(`#setting-duel-app-${id}`).setChecked(true);
}

/** Setup's three steps, in order (where the party is and its shared screen, the games, the house rules). A step opens once the one before it has been seen, and the game can be made once
 *  the last has. */
const STEPS = ['where', 'games', 'rules'];
/** Show one of Setup's steps, walking through the ones before it if they have not been seen. (A server with the old
 *  one-page Setup has no steps: nothing to do.)
 *  @param {import('@playwright/test').Page} host  @param {'where' | 'games' | 'rules'} tab */
async function showTab(host, tab) {
  await host.locator('.setup-tabs').waitFor();   // Setup is drawn (a page just opened has no tabs yet)
  const t = host.getByTestId(`setup-tab-${tab}`);
  if (!(await t.count()) || (await t.getAttribute('aria-selected')) === 'true') return;
  for (const step of STEPS.slice(0, STEPS.indexOf(tab))) {
    const s = host.getByTestId(`setup-tab-${step}`);
    if (await t.isEnabled()) break;
    await s.click();
  }
  await t.click();
}
/** Go through every step, so the game can be made; ends on the house rules. */
const walkSetup = (host) => showTab(host, 'rules');
/** The step a control is on. @param {import('@playwright/test').Locator} el */
const stepOf = (el) => el.evaluate((e) => (e.closest('[role=tabpanel]')?.id || '').replace('setup-panel-', '') || 'rules');

/** Open every group and set each control. A control that is not on the screen is skipped when `optional` lists it.
 *  @param {import('@playwright/test').Page} host  @param {Record<string, unknown>} settings  @param {string[]} [optional] */
async function fillSetup(host, settings, optional = []) {
  await showTab(host, 'rules');
  if ((await host.getByTestId('setup-open-all').getAttribute('aria-pressed')) !== 'true') await host.getByTestId('setup-open-all').click();
  // a test or a tool names the games it wants: unless it says otherwise, no room game is ticked and a fight may be
  // any ticked game (Setup itself starts with the no-props room games in, and fights in the room)
  const fights = (await host.locator('#setting-fight-games').count()) ? { 'fight-games': 'any' } : {};
  // (and no how-to-play film after Start, which Setup starts with on)
  const film = (await host.locator('#setting-opening-film').count()) ? { 'opening-film': 'off' } : {};
  const entries = Object.entries({ ...fights, ...film, 'duel-games': '', ...settings });
  // the whole lists first, then the single ticks laid over them
  const order = (id) => (id === 'remote' ? -2 : id === 'remote-own' || id === 'remote-shared' ? -1 : id === 'duel-pick' ? 0 : id === 'phone-games' || id === 'duel-table-games' ? 1 : id === 'duel-games' ? 2 : 3);
  entries.sort((a, b) => order(a[0]) - order(b[0]));
  for (const [id, value] of entries) {
    if (id === 'phone-games' || id === 'duel-table-games' || id === 'duel-games' || id === 'tiebreaker-method') await showTab(host, 'games');
    if (id === 'phone-games' || id === 'duel-table-games') { await setPhoneGames(host, /** @type {any} */ (value)); continue; }
    if (id === 'duel-games') { if (await host.locator('[data-room-game]').count()) await setRoomGames(host, String(value)); continue; }
    if (id === 'tiebreaker-method') { if (value === 'sketch_off' || value === 'whack_elf') await host.locator(`#setting-duel-app-${value}`).setChecked(true); continue; }
    const el = host.locator(`#setting-${id}`);
    if ((optional.includes(id) || id === 'fight-games') && !(await el.count())) continue;   // (no such row in a classic game, or with no duel list)
    await showTab(host, /** @type {any} */ (await stepOf(el)));
    const kind = await el.evaluate((e) => (e.tagName === 'INPUT' ? /** @type {HTMLInputElement} */ (e).type : e.tagName.toLowerCase()));
    if (kind === 'select') await el.selectOption(String(value));
    else if (kind === 'checkbox' || kind === 'radio') await el.setChecked(value === true || value === 'on');
    else await el.fill(String(value));
  }
  await walkSetup(host);
}

module.exports = { fillSetup, showTab, walkSetup, setRoomGames, setPhoneGames, TEAM_GAMES };
