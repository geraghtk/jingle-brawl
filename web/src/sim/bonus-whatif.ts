// What bonus rounds (core/bonus.ts) do to the standings: whole simulated nights from the points model (points.ts),
// with K bonus rounds laid over each. A round is one of the games a bonus round can be: a place game (3, 2, 1 to
// three players) or a team game (1 to each of the winning half), to players picked evenly, as the model holds that
// nobody is better than anybody else. Run: npx vite-node web/src/sim/bonus-whatif.ts [-- nights]
import { mvps, playNights, scores } from './points';
import type { Line } from './points';
import { rng as makeRng } from '../core/rng';

const NIGHTS = Number(process.argv.slice(2).find((a) => /^\d+$/.test(a))) || 60;
const same = (a: string[], b: string[]) => a.length === b.length && a.every((x, i) => x === b[i]);

for (const players of [6, 8, 12]) {
  const nights = playNights({ players, nights: NIGHTS });
  const base = nights.map((n) => scores(n));
  const baseTotal = base.reduce((s, lines) => s + Object.values(lines).reduce((t, l) => t + l.score, 0), 0) / NIGHTS;
  console.log(`\n${players} players, ${NIGHTS} nights. Without bonus rounds: ${(baseTotal / players).toFixed(1)} Party points a player.`);
  console.log('  rounds | share of all points | MVP changed | top score');
  for (const k of [1, 2, 4, players - 1]) {
    let bonus = 0, changed = 0, top = 0;
    nights.forEach((night, i) => {
      const dice = makeRng(night.seed * 7 + k);
      const lines: Record<string, Line> = Object.fromEntries(Object.entries(base[i]).map(([id, l]) => [id, { ...l }]));
      for (let r = 0; r < k; r++) {
        const order = [...night.ids].sort(() => dice() - 0.5);
        const pay: [string, number][] = dice() < 0.5 || players < 4 ? order.slice(0, 3).map((id, j) => [id, 3 - j]) : order.slice(0, Math.floor(players / 2)).map((id) => [id, 1]);
        for (const [id, pts] of pay) { lines[id].score += pts; lines[id].game += pts; bonus += pts; }
      }
      if (!same(mvps(lines), mvps(base[i]))) changed++;
      top += Math.max(...Object.values(lines).map((l) => l.score));
    });
    const share = bonus / NIGHTS / (baseTotal + bonus / NIGHTS);
    console.log(`  ${String(k).padStart(6)} | ${(share * 100).toFixed(0).padStart(18)}% | ${((changed / NIGHTS) * 100).toFixed(0).padStart(10)}% | ${(top / NIGHTS).toFixed(1)}`);
  }
}
