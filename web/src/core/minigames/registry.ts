// The registered games. A new game registers a definition; the runtime needs no change.
import type { GameDefinition } from './contracts';
import { gremlin } from './gremlin/gremlin';
import { ringToss } from './ringtoss/ringtoss';
import { conveyor } from './conveyor/conveyor';
import { robots } from './robots/robots';
import { mecha } from './mecha/mecha';
import { towers } from './towers/towers';
import { towerClash, towerRace } from './towerproto/towerproto';

const defs = new Map<string, GameDefinition>();

export function register<C, S, A>(def: GameDefinition<C, S, A>): void {
  if (defs.has(def.id) && defs.get(def.id) !== (def as unknown as GameDefinition)) throw new Error(`game ${def.id} is already registered`);
  defs.set(def.id, def as unknown as GameDefinition);
}

/** Built in: Pass the Gremlin (game #1), Reindeer Ring Toss (game #2), the Great Gift Conveyor (game #3), Nutcracker Knockout (game #4). */
register(gremlin);
register(ringToss);
register(conveyor);
register(robots);
register(mecha);   // game #5: Mecha Santa Mayhem
register(towers);  // game #6: Elf Tower Wars
// prototypes (`preview`): Elf Tower Wars redesigned, on two battlefields, for the Game Lab only (docs/games/towers-prototype.md)
register(towerRace);
register(towerClash);

/** Any game by its id, a prototype included (the runtime and the screens draw whatever is running). */
export const getDef = (id: string | undefined | null): GameDefinition | undefined => (id ? defs.get(id) : undefined);
/** The games players get: every list of games (Setup, the wheel, the duel's options, the rule pages) is made from this. */
export const registered = (): GameDefinition[] => [...defs.values()].filter((d) => !d.preview);
/** The prototypes: only the Game Lab offers them, and only in a room whose server allows it (`previewGames`). */
export const previewGames = (): GameDefinition[] => [...defs.values()].filter((d) => !!d.preview);
/** Is `id` a prototype? */
export const isPreview = (id: string | undefined | null): boolean => !!getDef(id)?.preview;
