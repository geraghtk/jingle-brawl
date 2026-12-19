// The games on an invitation (core/invite.ts), with how many guests have tagged each. A seated guest taps to tag;
// somebody who has only opened the link reads. Used by the phone before and after joining.
import { useState } from 'react';
import { ROOM_HOW_TO } from '../core/minigames/roomHowTo';
import './gamePoll.css';

export interface PollGame { key: string; kind: 'app' | 'room'; label: string; line: string; likes: number }

function Row({ g, mine, onLike }: { g: PollGame; mine: boolean; onLike?: (key: string, on: boolean) => void }) {
  const [open, setOpen] = useState(false);
  const how = g.kind === 'room' ? ROOM_HOW_TO[g.label] : undefined;
  return (
    <li className={`gp-row${mine ? ' mine' : ''}`} data-testid={`poll-${g.key}`}>
      <div className="gp-txt">
        <b>{g.label}</b>
        <span>{g.line}</span>
        {how && <button type="button" className="gp-how" aria-expanded={open} onClick={() => setOpen((x) => !x)}>{open ? 'Hide how to play' : 'How to play'}</button>}
        {how && open && <ol className="gp-steps">{how.steps.map((s, i) => <li key={i}>{s}</li>)}<li className="gp-won">{how.won}</li></ol>}
      </div>
      <span className="gp-count" data-testid={`poll-count-${g.key}`} aria-label={`${g.likes} ${g.likes === 1 ? 'guest fancies' : 'guests fancy'} this`}>{g.likes}</span>
      {onLike && <button type="button" className="gp-like" aria-pressed={mine} data-testid={`like-${g.key}`} onClick={() => onLike(g.key, !mine)}>{mine ? 'Picked' : 'Pick'}</button>}
    </li>
  );
}

/** A lot shows this many to begin with (and always the ones somebody has tagged): the room's duels run to dozens. */
const SHOWN = 6;

export function GamePoll({ games, mine = [], onLike }: { games: PollGame[]; mine?: string[]; onLike?: (key: string, on: boolean) => void }) {
  const apps = games.filter((g) => g.kind === 'app'), room = games.filter((g) => g.kind === 'room');
  const [all, setAll] = useState<Record<string, boolean>>({});
  if (!games.length) return null;
  const top = Math.max(0, ...games.map((g) => g.likes));
  const lot = (title: string, list: PollGame[], fold: boolean) => {
    if (!list.length) return null;
    const open = !fold || !!all[title] || list.length <= SHOWN;
    const shown = open ? list : list.filter((g, i) => i < SHOWN || g.likes > 0 || mine.includes(g.key));
    return (
      <>
        <div className="gp-lot">{title}</div>
        <ul className="gp-list">{shown.map((g) => <Row key={g.key} g={g} mine={mine.includes(g.key)} onLike={onLike} />)}</ul>
        {fold && list.length > SHOWN && <button type="button" className="gp-more" aria-expanded={open} data-testid={`poll-more-${title === 'In the room' ? 'room' : 'apps'}`} onClick={() => setAll((x) => ({ ...x, [title]: !x[title] }))}>{open ? 'Show fewer' : `Show ${list.length - shown.length} more`}</button>}
      </>
    );
  };
  return (
    <div className={`gp${top ? '' : ' gp-none'}`} data-testid="game-poll">
      {lot('On your phones', apps, false)}
      {lot('In the room', room, true)}
    </div>
  );
}
