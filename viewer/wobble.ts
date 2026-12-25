// Makes a model wobble like jelly, as an example of PicoVDBCage without bones.

import type { Bend, Box } from './figure.ts';

/** How far the top sways to each side, as a share of the height, and how far it lags behind the bottom, as a share of a wobble. */
const SWAY = 0.16;
const LAG = 0.3;

/** A wobble for a model with this box at rest. Its bottom stays on the floor. */
export function wobble({ min, max }: Box): { clips: Bend[]; box: Box } {
  const height = max[1] - min[1];
  const most = SWAY * height;
  const duration = 1.2;
  return {
    clips: [{
      name: 'Wobble',
      duration,
      placeAt: (time) => (x, y, z) => {
        const up = Math.max((y - min[1]) / height, 0);
        const turn = 2 * Math.PI * (time / duration - LAG * up);
        const sway = most * up * up;
        return [x + sway * Math.sin(turn), y, z + (sway / 2) * Math.cos(turn)];
      },
    }],
    box: { min: [min[0] - most, min[1], min[2] - most / 2], max: [max[0] + most, max[1], max[2] + most / 2] },
  };
}
