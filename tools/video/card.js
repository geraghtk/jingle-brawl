// Fills a card from its address: ?kind=scene|title|end|games&big=...&small=...&base=<the dev server, for the site's
// fonts and pictures>. Nothing moves until `window.play()` is called (tools/video/walkthrough.mjs calls it once the
// fonts are in and notes the moment): then the words are typed out, as if spoken, and on the games card the ten
// games land one by one.
const q = new URLSearchParams(location.search), base = q.get('base') || 'http://localhost:5173', kind = q.get('kind') || 'scene';
const fonts = document.createElement('link'); fonts.rel = 'stylesheet'; fonts.href = base + '/fonts/fonts.css'; document.head.append(fonts);
const GAMES = [
  ['/art/gremlin/calm.webp', 'Pass the Gremlin'], ['/site/game-ringtoss.webp', 'Reindeer Ring Toss'], ['/art/whack/elf.webp', 'Whack-an-Elf'],
  ['/art/icons/palette.webp', 'Sketch-Off'], ['/site/game-knockout.webp', 'Nutcracker Knockout'], ['/site/game-critic.webp', 'AI Art Critic'],
  ['/site/game-mecha.webp', 'Mecha Santa Mayhem'], ['/site/game-conveyor.webp', 'The Great Gift Conveyor'], ['/art/village/tower-snowball.webp', 'Elf Tower Wars'],
  ['/art/icons/snowboard.webp', 'North Pole Snowboard Cross'],
];
document.querySelector('.mark').src = base + '/site/logo.webp';
document.querySelector('.logo').src = base + '/site/logo.webp';
const line = document.querySelector(kind === 'scene' ? '.say' : '.title .sub'), words = q.get('small') || '';
const done = document.createElement('span'), caret = document.createElement('span'), todo = document.createElement('span');
caret.className = 'caret rest'; todo.className = 'todo'; todo.textContent = words; line.append(done, caret, todo);
if (kind === 'mask') document.body.classList.add('mask');
else if (kind !== 'scene') { document.body.classList.add('card'); document.querySelector('h1').textContent = q.get('big'); }
if (kind === 'games') {
  document.body.classList.add('list');
  for (const [src, name] of GAMES) { const li = document.createElement('li'), img = document.createElement('img'); img.src = base + src; img.alt = ''; li.append(img, document.createTextNode(name)); document.querySelector('.games').append(li); }
}
/** About 28 letters a second, a beat longer after a full stop or a comma. */
window.play = () => {
  const tiles = [...document.querySelectorAll('.games li')];
  tiles.forEach((li, i) => setTimeout(() => li.classList.add('in'), 250 + i * 170));
  let n = 0;
  caret.classList.remove('rest');
  const step = () => {
    if (n >= words.length) { caret.classList.add('blink'); return; }   // (said: the caret stays, blinking)
    n += 1; done.textContent = words.slice(0, n); todo.textContent = words.slice(n);
    setTimeout(step, /[.,:]/.test(words[n - 1]) ? 260 : 36);
  };
  setTimeout(step, kind === 'scene' ? 350 : 700 + tiles.length * 170);
};
