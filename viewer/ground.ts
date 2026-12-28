// A camera over the ground, which moves as that of a map app does. Positions are in voxels.

import { Camera, dot, tangents, type Page, type Span } from './camera.ts';

/** How near it gets to the ground below, and to what it zooms in on. */
const LEAST_HEIGHT = 2;
const LEAST_DISTANCE = 8;
/** It zooms out to this many times how far it is at the start. */
const MOST_ZOOM = 1.5;
/** The least that it looks down, in radians. So the middle of the picture is never the sky. */
const LEAST_TILT = 0.05;
/** Where the ground is this flat to the eye, a drag moves it no faster. */
const LEAST_SLOPE = 0.15;
/** How far a key moves it, to the right and ahead. */
const KEYS: Record<string, [number, number]> = {
  KeyW: [0, 1], KeyA: [-1, 0], KeyS: [0, -1], KeyD: [1, 0],
  ArrowUp: [0, 1], ArrowLeft: [-1, 0], ArrowDown: [0, -1], ArrowRight: [1, 0],
};
/** How much of the way to the middle of the picture a key moves it in a second, and the least that this way counts. */
const KEY_SPEED = 0.6;
const LEAST_WAY = 32;
/** A ray looks for the ground in steps of this much of the way so far. */
const STEP = 1 / 200;
/** Two fingers have to go this many pixels before it is clear what they do. */
const CLEAR = 8;

/** Its target is where it is, at a distance of 0. */
export class GroundCamera extends Camera {
  /** How high the ground is at a place, or null where there is none. */
  private readonly groundAt: (x: number, z: number) => number | null;
  /** From the south, as maps have north at the top. */
  protected override readonly start = { turn: 0, tilt: 0.9 };
  /** The furthest that it zooms out. */
  private furthest = Infinity;
  /** The ground under the pointers when they went down, and where they were. */
  private held = [0, 0, 0];
  private grabbed?: Span;
  /** What two fingers do, once it is clear. */
  private gesture?: 'move' | 'tilt';
  /** The keys that are held, by where they are on the keyboard. */
  private readonly keys = new Set<string>();
  /** How far they move it in a second. It stays the same until all are up, or a slope ahead would stop it. */
  private speed = 0;

  constructor(groundAt: (x: number, z: number) => number | null) {
    super();
    this.groundAt = groundAt;
  }

  override reset(): void {
    super.reset();
    this.furthest = this.distance * MOST_ZOOM;
    this.target = this.eye;
    this.distance = 0;
  }

  /** The ground can be higher than before, as finer tiles arrive. */
  override view(width: number, height: number) {
    this.go(this.target);
    return super.view(width, height);
  }

  override grab(at: Span, page: Page): void {
    this.held = this.meet(this.wayTo(at, page));
    this.grabbed = at;
    this.gesture = undefined;
  }

  /** Moves the ground with the pointer. The camera stays as high as it is. */
  override drag(from: Span, to: Span, page: Page): void {
    const { right, forward } = this.axes;
    const [across, along] = tangents(page.clientWidth / page.clientHeight);
    const way = this.held.map((v, a) => v - this.target[a]);
    const depth = Math.max(dot(way, forward), 1);
    // Ground that looks flat has to move further for a pixel.
    const ahead = (((to.y - from.y) * 2 * along) / page.clientHeight) * depth / Math.max(-way[1] / depth, LEAST_SLOPE);
    // What comes nearer also moves away from the middle.
    const aside = (dot(way, right) / depth) * ahead * Math.cos(this.tilt) - (((to.x - from.x) * 2 * across) / page.clientWidth) * depth;
    this.move(aside, ahead);
  }

  /** Turns and tilts around the ground in the middle of the picture. */
  override pan(from: Span, to: Span): void {
    const middle = this.meet(this.axes.forward);
    const far = this.distanceTo(middle);
    this.turn -= (to.x - from.x) * 0.005;
    this.tilt = Math.min(Math.max(this.tilt + (to.y - from.y) * 0.005, LEAST_TILT), Math.PI / 2);
    const { forward } = this.axes;
    this.go(middle.map((v, a) => v - forward[a] * far));
  }

  /** Two fingers that go up or down together tilt. All else moves the ground with them. */
  override pinch(from: Span, to: Span, page: Page): void {
    if (!this.gesture) {
      const start = this.grabbed!;
      const up = Math.abs(to.y - start.y);
      const other = Math.max(Math.abs(to.x - start.x), Math.abs(to.size - start.size), Math.abs(turnOf(start, to)) * start.size);
      if (Math.max(up, other) < CLEAR) return;
      this.gesture = up > 2 * other ? 'tilt' : 'move';
      from = start; // or the ground would lag behind the fingers
    }
    if (this.gesture === 'tilt') return this.pan({ ...from, x: 0 }, { ...to, x: 0 });
    this.drag(from, to, page);
    if (from.size > 0 && to.size > 0) this.approach(this.held, from.size / to.size, turnOf(from, to));
  }

  /** What is under the pointer stays there. */
  override zoom(by: number, at: Span, page: Page): void {
    const point = this.meet(this.wayTo(at, page));
    // Next to the map there is nothing to get closer to, but its edge.
    this.approach(point.map((v, a) => Math.min(Math.max(v, this.min[a]), this.max[a] + 1)), by, 0);
  }

  override hold(code: string): boolean {
    if (!(code in KEYS)) return false;
    if (this.keys.size === 0) this.speed = Math.max(this.distanceTo(this.meet(this.axes.forward)), LEAST_WAY) * KEY_SPEED;
    this.keys.add(code);
    return true;
  }

  override release(code?: string): void {
    if (code === undefined) this.keys.clear();
    else this.keys.delete(code);
  }

  override advance(seconds: number): boolean {
    const far = this.speed * seconds;
    for (const code of this.keys) this.move(KEYS[code][0] * far, KEYS[code][1] * far);
    return this.keys.size > 0;
  }

  private distanceTo(point: number[]): number {
    return Math.hypot(...point.map((v, a) => v - this.target[a]));
  }

  /** Goes to a place, or above it if that is in the ground. Next to the map, that is its bottom. */
  private go([x, y, z]: number[]): void {
    this.target = [x, Math.max(y, (this.groundAt(x, z) ?? this.min[1]) + LEAST_HEIGHT), z];
  }

  /** Moves at the same height. */
  private move(aside: number, ahead: number): void {
    const [sin, cos] = [Math.sin(this.turn), Math.cos(this.turn)];
    const [x, y, z] = this.target;
    this.go([x + cos * aside - sin * ahead, y, z - sin * aside - cos * ahead]);
  }

  /** Changes the distance to a point and turns around it. It stays where it is in the picture. */
  private approach(point: number[], by: number, turn: number): void {
    const far = this.distanceTo(point);
    const limited = Math.min(Math.max(by, Math.min(LEAST_DISTANCE / far, 1)), Math.max(this.furthest / far, 1));
    const [x, y, z] = this.target.map((v, a) => (v - point[a]) * limited);
    const [sin, cos] = [Math.sin(turn), Math.cos(turn)];
    this.turn += turn;
    this.go([point[0] + x * cos + z * sin, point[1] + y, point[2] + z * cos - x * sin]);
  }

  /** The way to what is at some pixels from the middle of the picture. */
  private wayTo(at: Span, page: Page): number[] {
    const { right, up, forward } = this.axes;
    const [across, along] = tangents(page.clientWidth / page.clientHeight);
    const [x, y] = [(at.x * 2 * across) / page.clientWidth, (-at.y * 2 * along) / page.clientHeight];
    return forward.map((v, a) => v + right[a] * x + up[a] * y);
  }

  /** Where a ray meets the ground. One that misses goes on to the height of its bottom, and one to the sky goes to the horizon. */
  private meet(way: number[]): number[] {
    const eye = this.target;
    const at = (t: number) => eye.map((v, a) => v + way[a] * t);
    const isBelow = (t: number) => {
      const [x, y, z] = at(t);
      return y < (this.groundAt(x, z) ?? -Infinity);
    };
    // The part of the ray in the box.
    let [start, end] = [0, Infinity];
    for (let a = 0; a < 3; a++) {
      const sides = [this.min[a], this.max[a] + 1].map((side) => (side - eye[a]) / way[a]);
      if (way[a] !== 0) [start, end] = [Math.max(start, Math.min(...sides)), Math.min(end, Math.max(...sides))];
      else if (eye[a] < this.min[a] || eye[a] > this.max[a] + 1) end = -1;
    }
    const least = 0.5 / Math.hypot(...way);
    for (let last = start, t = start; last < end; last = t, t += Math.max(t * STEP, least)) {
      if (!isBelow(Math.min(t, end))) continue;
      for (let i = 0; i < 16; i++) {
        const middle = (last + t) / 2;
        if (isBelow(middle)) t = middle;
        else last = middle;
      }
      return at(last);
    }
    const down = Math.max(-way[1], Math.sin(LEAST_TILT) * Math.hypot(...way));
    const far = (eye[1] - this.min[1]) / down;
    return [eye[0] + way[0] * far, this.min[1], eye[2] + way[2] * far];
  }
}

/** How far two fingers have turned, in radians. Clockwise is more than 0. */
function turnOf(from: Span, to: Span): number {
  const turn = to.angle - from.angle;
  return turn - 2 * Math.PI * Math.round(turn / (2 * Math.PI));
}
