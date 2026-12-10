// npm run analyze:snowcross: the North Pole Snowboard Cross knockout, simulated for fields of 4 to 16, as markdown
// (snowcross-sim.ts). GAMES=n events a field (40; an event takes about a second), TABLE=family|friends|steady|gamers|kids
// for the people, REPORT_OUT=path to also save it.
import { writeFileSync } from 'node:fs';
import { TABLES } from './arena-sim';
import { report } from './snowcross-sim';

const GAMES = Number(process.env.GAMES || 40);
const TABLE = (process.env.TABLE || 'family') as keyof typeof TABLES;
if (!TABLES[TABLE]) throw new Error(`no such table: ${TABLE} (${Object.keys(TABLES).join(', ')})`);
const text = report(GAMES, TABLE, (line) => console.log(line));
if (process.env.REPORT_OUT) writeFileSync(process.env.REPORT_OUT, `${text}\n`);
