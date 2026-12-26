// Written by tools/art/workshop/pack.py: where Some Assembly Required's pictures go. A station's picture in its workshop's own
// units (x, y, width, height), and each toy's layers (base, body, sides, top) on the 100 x 84 skeleton. Not by hand.
type Box = [number, number, number, number];
export const STATION_BOX: Record<string, Box> = {
  'shelf0': [0.0, 19.58, 10.12, 15.6],
  'shelf1': [0.0, 35.59, 10.2, 15.6],
  'shelf2': [0.0, 51.59, 10.12, 15.6],
  'shelf3': [0.0, 67.6, 10.12, 15.6],
  'bench0': [61.42, 24.94, 18.15, 15.44],
  'bench1': [61.42, 63.94, 18.15, 15.44],
  'wrap': [85.05, 43.47, 9.9, 17.88],
  'crate': [5.7, 89.86, 23.62, 16.09],
  'sleigh-red': [57.3, 88.48, 26.62, 16.98],
  'sleigh-green': [57.28, 88.48, 26.62, 16.98],
};
export const PART_BOX: Box[][] = [
  [[27.0, 63.3, 46.0, 20.7], [28.5, 29.3, 43.0, 38.0], [16.3, 28.7, 67.3, 26.7], [27.7, 0.5, 44.7, 35.5]],
  [[22.3, 59.2, 55.3, 22.7], [29.7, 27.0, 40.7, 38.8], [0.7, 29.8, 98.7, 27.0], [29.3, 0.3, 41.3, 32.2]],
  [[27.3, 60.3, 45.3, 23.7], [28.2, 23.3, 43.7, 46.3], [9.2, 37.0, 81.7, 12.8], [35.8, 1.0, 28.3, 29.5]],
  [[24.2, 60.2, 51.7, 23.8], [25.3, 32.2, 49.3, 32.2], [2.2, 13.7, 95.7, 25.3], [30.8, 3.3, 38.3, 33.3]],
];
