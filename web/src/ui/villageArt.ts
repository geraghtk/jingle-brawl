// The pictures of Elf Snowball Chaos in Santa's village (web/public/art/village): the painted map, a tower for a
// post nobody stands on and one for each launcher, and each wind-up toy in each team's colour. Every toy's
// picture faces left; a screen turns it round when it marches right.
const DIR = '/art/village';
/** A team's colour word in a file's name: side 0 is the red elves, side 1 the green. */
const TEAM = ['red', 'green'];
const TOWERS: Record<string, string> = { snowball: 'tower-snowball', cannon: 'tower-cannon', frost: 'tower-frost' };
/** How tall each toy stands, in the map's units (192 across), and its picture's name. */
const TOYS: Record<string, { h: number; art: string }> = { mouse: { h: 4.2, art: 'mouse' }, soldier: { h: 6.4, art: 'soldier' }, brute: { h: 8.6, art: 'brute' } };

/** Every file the village draws, without its folder or ending. */
export const VILLAGE_ART = ['map', 'tower', ...Object.values(TOWERS), ...Object.values(TOYS).flatMap((t) => TEAM.map((c) => `${t.art}-${c}`))];
/** The painted map: the first one, or a numbered one (`VILLAGE_MAPS` in core/minigames/towerproto/maps.ts). */
export const villageMap = (map?: number) => `${DIR}/map${map ? `-${map}` : ''}.webp`;
/** The tower at a post: the launcher its elf carries, or a bare one (nobody there, or a launcher with no picture). */
export const towerArt = (weapon?: string | null) => `${DIR}/${(weapon && TOWERS[weapon]) || 'tower'}.webp`;
/** A toy's picture in its team's colour and how tall it stands; an unknown kind marches as a soldier. */
export const toyArt = (kind: string, side: number) => { const t = TOYS[kind] || TOYS.soldier; return { src: `${DIR}/${t.art}-${TEAM[side === 1 ? 1 : 0]}.webp`, h: t.h }; };
