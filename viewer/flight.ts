// A camera that flies over the ground. Positions are in voxels.

import { Camera } from './camera.ts';

/** How near it gets to the ground. */
const LEAST_HEIGHT = 2;
/** How far a key moves it, to the right and ahead. */
const KEYS: Record<string, [number, number]> = { KeyW: [0, 1], KeyA: [-1, 0], KeyS: [0, -1], KeyD: [1, 0] };
/** The slowest and the fastest that the wheel makes it. */
const SPEEDS = [1 / 8, 64];

export class Flight extends Camera {
  /** How high the ground is at a place, or null where there is none. */
  private readonly groundAt: (x: number, z: number) => number | null;
  /** The keys that are held, by where they are on the keyboard. */
  private readonly held = new Set<string>();
  /** How often it moves as far as it is above the ground, in a second. */
  speed = 1;

  constructor(groundAt: (x: number, z: number) => number | null) {
    super();
    this.groundAt = groundAt;
  }

  /** How high it is above the ground, which it doesn't go below. */
  private get height(): number {
    return Math.max(this.target[1] - this.floor, LEAST_HEIGHT);
  }

  /** The ground below, or next to the map its bottom. */
  private get floor(): number {
    return this.groundAt(this.target[0], this.target[2]) ?? this.min[1];
  }

  protected override get reach(): number {
    return 2 * this.height * this.speed;
  }

  /** Goes back to the start, which is that of the other camera. From there on, it is at its target. */
  override reset(): void {
    super.reset();
    this.target = this.eye;
    this.distance = 0;
    this.speed = 1;
  }

  /** The ground can be higher than before, as finer tiles arrive. */
  override view(width: number, height: number) {
    this.target[1] = Math.max(this.target[1], this.floor + LEAST_HEIGHT);
    return super.view(width, height);
  }

  /** Looks around. What it looks at follows the pointer. */
  override drag(x: number, y: number): void {
    super.drag(-x * 0.4, -y * 0.4);
  }

  override zoom(by: number): void {
    this.move(0, -Math.log(by) * this.reach);
  }

  /** The wheel sets the speed. */
  override scroll(pixels: number): void {
    this.speed = Math.min(Math.max(this.speed * Math.exp(-pixels * 0.002), SPEEDS[0]), SPEEDS[1]);
  }

  override hold(code: string): boolean {
    if (code in KEYS) this.held.add(code);
    return code in KEYS;
  }

  override release(code?: string): void {
    if (code === undefined) this.held.clear();
    else this.held.delete(code);
  }

  override advance(seconds: number): boolean {
    const far = this.height * this.speed * seconds;
    for (const code of this.held) this.move(KEYS[code][0] * far, KEYS[code][1] * far);
    return this.held.size > 0;
  }

  private move(aside: number, ahead: number): void {
    const { right, forward } = this.axes;
    this.target = this.target.map((v, a) => v + right[a] * aside + forward[a] * ahead);
  }
}
