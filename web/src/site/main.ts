// The landing page's one script: the "join with a code" box. Without it the form still works, as a
// plain GET to /join?room=CODE (the server serves the phone's page there and the page reads `room`).
// With it, the code is tidied as it is typed (letters and digits, capitals) and a short code gets a message
// instead of a trip to the join page. The dev server has no /join route, so there it opens player.html.
// It also shows the one-time notice about what this device keeps (site/notice.ts).
import { lobby } from '../net/api';
import { cleanCode, CODE_LEN } from '../core/roomcode';
import { showNotice } from './notice';
import { brandBar, heroShow, revealSteps } from './showcase';

showNotice();
revealSteps();
brandBar();
heroShow();

const form = document.querySelector<HTMLFormElement>('#join-form');
const input = document.querySelector<HTMLInputElement>('#join-code');
const note = document.querySelector<HTMLElement>('#join-note');


if (form && input && note) {
  const say = (text: string, bad = false) => {
    note.textContent = text;
    note.classList.toggle('bad', bad);
    input.setAttribute('aria-invalid', bad ? 'true' : 'false');
  };
  input.addEventListener('input', () => {
    const clean = cleanCode(input.value);
    if (clean !== input.value) input.value = clean;
    if (note.classList.contains('bad')) say('');
  });
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const code = cleanCode(input.value);
    if (code.length !== CODE_LEN) {
      say('A room code is six characters. It is on the shared screen.', true);
      input.focus();
      return;
    }
    if ((await lobby(code).catch(() => null))?.cup) { location.assign('/duel.html?cup&controller=' + code); return; }
    const page = import.meta.env.DEV ? '/player.html' : '/join';
    location.assign(`${page}?room=${code}`);
  });
}
