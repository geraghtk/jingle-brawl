// What stays on Ring Toss's scene (SVG, animated by ui/ringtoss.css): a ring lying where it landed, and a ringer's
// words. What plays and goes (the snow, a ringer's stars, a miss's dust and pieces, a full set's confetti) is
// ui/ringtoss/fx.ts, drawn on a canvas over the scene by ui/ringtoss/FxCanvas.tsx. They play whatever the OS motion
// setting is: they are the game's feedback.
import { ringR } from './scene';

export { shade } from './fx';

/** A ring with some body: shaded top to bottom, a darker inner edge, a shine along the top; on the
 *  ground, a soft shadow under it. (A ringer is drawn whole behind the antler and again, cut along its
 *  middle, over it: so it hangs round the prong with no seams.) */
export function Ring({ at, color, practice = false, ground = false, ringer = false }: {
  at: { sx: number; sy: number; k: number }; color: number; practice?: boolean; ground?: boolean; ringer?: boolean;
}) {
  const r = ringR(at.k), ry = r * 0.42, sw = r * 0.24;
  const { sx, sy } = at;
  const top = (rx: number, ryy: number) => `M${sx - rx},${sy} A${rx},${ryy} 0 0 1 ${sx + rx},${sy}`;
  return (
    <g opacity={practice ? 0.55 : 1}>
      <g className={`rt-ring${ground ? ' miss' : ringer ? ' ringer' : ''}`}>
        {ground && <ellipse cx={sx} cy={sy + sw * 0.55} rx={r * 1.04} ry={ry * 1.1} fill="none" stroke="#1d2a3a" strokeOpacity={0.22} strokeWidth={sw * 1.5} />}
        <ellipse cx={sx} cy={sy} rx={r} ry={ry} fill="none" stroke={`url(#rt-rg-${color})`} strokeWidth={sw} />
        <path d={top(r - sw * 0.38, ry - sw * 0.3)} fill="none" stroke="#000" strokeOpacity={0.22} strokeWidth={sw * 0.22} />
        <path d={`M${sx - r * 0.55},${sy - ry * 0.92} A${r},${ry} 0 0 1 ${sx + r * 0.25},${sy - ry * 1.02}`} fill="none" stroke="#fff" strokeOpacity={0.6} strokeWidth={sw * 0.25} strokeLinecap="round" />
      </g>
    </g>
  );
}

/** A ringer's words, right as it lands: its points rise, with whose it was and their run. (Its flash, stars and
 *  twinkles are on the effects canvas.) */
export function BurstWords({ at, color, points, tag = '' }: { at: { sx: number; sy: number; k: number }; color: string; points: number; tag?: string }) {
  const r = Math.max(ringR(at.k), 26) * 1.6;   // (where the burst is: the words sit above it)
  if (!points && !tag) return null;
  return (
    <g className="rt-burst" aria-hidden transform={`translate(${at.sx.toFixed(1)} ${at.sy.toFixed(1)})`}>
      {points > 0 && <text y={-r * 0.7} textAnchor="middle" className="rt-plus" fill={color}>+{points}</text>}
      {tag && <text y={-r * 0.7 - 34} textAnchor="middle" className="rt-plus rt-who" fill={color} data-testid="ringtoss-who">{tag}</text>}
    </g>
  );
}
