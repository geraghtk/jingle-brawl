// The how-to-play film (core/film.ts). On the shared screen: the picture over everything, the join code while the lobby
// is still filling, and one big button if the browser will not play sound until somebody touches the screen. On the
// console: a card with Skip while it is on, and Play the film in the lobby. The film has its captions in the picture.
import { useEffect, useRef, useState } from 'react';
import { FILM_MS, FILM_SRC, filmAtStart, filmStart, filmUp, mayPlayFilm } from '../core/film';
import { useServerNow } from '../net/hooks';
import { typedJoinAddress, useJoinOrigin } from '../net/lan';
import { secsLeft } from '../ui/clock';
import { Icon } from '../ui/icons';
import { muted } from '../ui/sound';
import { useHost } from './HostContext';
import '../ui/film.css';

/** Say it again this often until the room has heard (a socket may be down for a moment). */
const SAY_EVERY_MS = 700;
/** A screen this far behind the room's clock when it starts (opened late, or a second screen) joins in at the right place. */
const JOIN_IN_S = 2;

export function FilmFull() {
  const { game, room, client } = useHost();
  const up = filmUp(game);
  const now = useServerNow(1000);
  const origin = useJoinOrigin();
  const video = useRef<HTMLVideoElement>(null);
  const [silent, setSilent] = useState(false);
  const [running, setRunning] = useState(false);
  const live = useRef({ game, now });
  live.current = { game, now };
  // (fetched while the lobby fills, so it starts at once)
  const wanted = up || (game.phase === 'lobby' && filmAtStart(game));

  useEffect(() => {
    const v = video.current;
    if (!v || !up) return;
    const g = live.current.game;
    const behind = g.film?.rolling ? (live.current.now - filmStart(g)) / 1000 : 0;
    let off = false;
    v.currentTime = behind > JOIN_IN_S ? behind : 0;
    v.muted = muted();                                   // this screen's own sound switch
    setSilent(v.muted);
    v.play().catch((e: Error) => {
      if (off || e.name !== 'NotAllowedError') return;   // (a file it cannot play: the room moves on by itself)
      v.muted = true;                                    // no sound before a touch: the picture and its captions meanwhile
      setSilent(true);
      v.play().catch(() => {});
    });
    const say = setInterval(() => {
      if (v.ended) client.film('over');
      else if (!v.paused && v.currentTime > 0 && !live.current.game.film?.rolling) client.film('rolling');
    }, SAY_EVERY_MS);
    return () => { off = true; clearInterval(say); v.pause(); setSilent(false); setRunning(false); };
  }, [up, client]);

  if (!wanted) return null;
  const soundOn = () => { if (video.current) video.current.muted = false; setSilent(false); };
  return (
    <div className={`film-full${up ? ' on' : ''}`} data-testid="tv-film" hidden={!up}>
      <video ref={video} src={FILM_SRC} preload="auto" playsInline onPlaying={() => setRunning(true)} />
      {up && !running && <p className="film-wait f6-disp">How to play</p>}
      {up && running && silent && <button type="button" className="film-sound" data-testid="film-sound" data-own-sound onClick={soundOn}>🔊 Turn on sound</button>}
      {up && game.phase === 'lobby' && <div className="film-join" data-testid="film-join"><span>Join at {typedJoinAddress(origin())}</span><b className="f6-num">{room}</b></div>}
    </div>
  );
}

const clock = (secs: number) => `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, '0')}`;

/** The console, while the film is on. */
export function FilmCard() {
  const { game, send } = useHost();
  const now = useServerNow(500);
  if (!filmUp(game)) return null;
  const rolling = !!game.film?.rolling;
  return (
    <div className="card critic-note" data-testid="film-card">
      <div className="card-title"><Icon name="eye" /> {rolling ? 'The film is on the shared screen' : 'Starting the film on the shared screen'}</div>
      <p className="ahead-line">{rolling
        ? <>How to play, <b className="f6-num" data-testid="film-left">{clock(secsLeft(filmStart(game) + FILM_MS, now))}</b> to go. {game.phase === 'lobby' ? 'Guests can still join.' : 'The game carries on by itself when it ends.'}</>
        : 'If no shared screen can play it, this moves on by itself in a few seconds.'}</p>
      <button type="button" className="btn btn-gold" data-testid="film-skip" style={{ marginTop: '.75rem' }} onClick={() => send({ type: 'film_skip' })}>{game.phase === 'lobby' ? 'Stop the film' : 'Skip the film'}</button>
    </div>
  );
}

/** The console's lobby: show it now, while people arrive. */
export function PlayFilmLine() {
  const { game, send } = useHost();
  if (!mayPlayFilm(game)) return null;
  return (
    <p className="lobby-start-hint film-line" data-testid="film-line">
      {filmAtStart(game) ? 'The how-to-play film (3 minutes) plays when you press Start. Or show it now.' : 'New to YuleDuel? Show everyone the how-to-play film (3 minutes).'}
      <button type="button" className="btn btn-secondary film-play" data-testid="film-play" onClick={() => send({ type: 'film_play' })}>Play the film</button>
    </p>
  );
}
