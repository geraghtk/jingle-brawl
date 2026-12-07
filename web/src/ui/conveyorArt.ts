// Written by tools/art/conveyor_place.py: where each piece's picture lies on the toy skeleton (x, y, width,
// height in its 100 x 84 units), by kind and slot (base, body, sides, top). Do not edit by hand.
export const PIECE_BOX: Record<string, [number, number, number, number][]> = {
  bear: [[27.5,59.5,45.0,25.0],[24.5,27.5,51.0,39.0],[19.0,27.5,62.0,24.0],[26.5,-0.7,47.0,35.2]],
  robot: [[18.5,58.5,63.0,26.0],[27.5,27.5,45.0,39.0],[1.5,26.7,97.0,21.7],[31.5,-0.5,37.0,34.0]],
  train: [[22.5,59.5,55.0,25.0],[25.5,27.5,49.0,39.0],[0.5,31.8,99.0,22.2],[31.5,-0.7,37.0,34.2]],
  car: [[21.5,57.5,57.0,27.0],[22.5,27.5,55.0,39.0],[2.5,9.8,95.0,34.5],[30.5,3.5,39.0,30.0]],
};
