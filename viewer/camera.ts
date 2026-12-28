// A camera that turns around a model, and what moves it. Positions are in voxels.

/** The tangent of half the angle of view, along the narrower side of the picture. */
const HALF_VIEW = 0.27;
/** Where the camera starts, in radians: around the model, and up. */
const START = { turn: Math.PI / 6, tilt: 0.25 };
/** How far it can tilt. */
const MAX_TILT = Math.PI / 2;

/** Where the pointers are, in pixels of the page: their middle, from that of the picture and with y down, how far apart they are, and which way the second one is from the first, in radians. */
export interface Span { x: number; y: number; size: number; angle: number }
const MIDDLE: Span = { x: 0, y: 0, size: 0, angle: 0 };
/** The size of the picture on the page. */
export type Page = Pick<HTMLCanvasElement, 'clientWidth' | 'clientHeight'>;

export const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The tangents of half the angle of view, along the width and the height. */
export const tangents = (aspect: number) => [HALF_VIEW * Math.max(aspect, 1), HALF_VIEW * Math.max(1 / aspect, 1)];

export class Camera {
  protected readonly start: { turn: number; tilt: number } = START;
  protected turn = 0;
  protected tilt = 0;
  /** How far it is from what it looks at. */
  protected distance = 1;
  protected target = [0, 0, 0];
  /** The box around the model. */
  protected min = [0, 0, 0];
  protected max = [0, 0, 0];
  /** The width of the last picture, for a height of 1. */
  private aspect = 1;

  /** Of the ball around the model. */
  private get radius(): number {
    return Math.hypot(...this.max.map((v, a) => v - this.min[a])) / 2;
  }

  /** To the right and to the top of the picture, and the way that the camera looks. */
  protected get axes(): { right: number[]; up: number[]; forward: number[] } {
    const [sin, cos] = [Math.sin(this.turn), Math.cos(this.turn)];
    const [height, side] = [Math.sin(this.tilt), Math.cos(this.tilt)];
    return { right: [cos, 0, -sin], up: [-height * sin, side, -height * cos], forward: [-side * sin, -height, -side * cos] };
  }

  /** Where it is. */
  protected get eye(): number[] {
    const { forward } = this.axes;
    return this.target.map((v, a) => v - forward[a] * this.distance);
  }

  /** Looks at all of a box, in a picture with this width for a height of 1. */
  fit(min: number[], max: number[], aspect: number): void {
    Object.assign(this, { min, max, aspect });
    this.reset();
  }

  /** Keeps its view of a model that has more or fewer voxels now, and so another box. */
  scale(min: number[], max: number[]): void {
    const longest = (min: number[], max: number[]) => Math.max(...max.map((v, a) => v - min[a])); // the others can be 0
    const by = longest(min, max) / longest(this.min, this.max);
    this.target = this.target.map((v, a) => min[a] + (v - this.min[a]) * by);
    this.distance *= by;
    Object.assign(this, { min, max });
  }

  /** Goes back to the start. */
  reset(): void {
    Object.assign(this, this.start);
    this.target = this.min.map((v, a) => (v + this.max[a]) / 2);
    const { right, up, forward } = this.axes;
    const [across, along] = tangents(this.aspect);
    this.distance = 0;
    for (let i = 0; i < 8; i++) {
      const corner = this.target.map((v, a) => (i & (1 << a) ? this.max : this.min)[a] - v);
      const least = Math.max(Math.abs(dot(corner, right)) / across, Math.abs(dot(corner, up)) / along) - dot(corner, forward);
      this.distance = Math.max(this.distance, least * 1.03);
    }
  }

  /** What it sees in a picture of this size. The planes are those of frustumPlanes. */
  view(width: number, height: number) {
    this.aspect = width / height;
    const { right, up, forward } = this.axes;
    const [across, along] = tangents(this.aspect);
    const { eye } = this;
    const planes = ([[right, across], [up, along]] as const).flatMap(([axis, tangent]) => [1, -1].map((side) => {
      const normal = forward.map((v, a) => v * tangent + axis[a] * side);
      return [...normal, -dot(normal, eye)];
    }));
    return { eye, spread: (2 * along) / height, right: right.map((v) => v * across), up: up.map((v) => v * along), forward, radius: this.radius, planes };
  }

  // What the pointers, the wheel and the keys do.

  /** Takes hold of what is under the pointers. They are down from now on, or one more or one less is. */
  grab(_at: Span, _page: Page): void {}

  /** Turns around the model, for a drag with one pointer. */
  drag(from: Span, to: Span, _page: Page): void {
    this.turn -= (to.x - from.x) * 0.007;
    this.tilt = Math.min(Math.max(this.tilt + (to.y - from.y) * 0.007, -MAX_TILT), MAX_TILT);
  }

  /** Moves along the picture, for a drag with Shift or the right button. */
  pan(from: Span, to: Span, page: Page): void {
    const { right, up } = this.view(page.clientWidth, page.clientHeight);
    const [x, y] = [(to.x - from.x) / page.clientWidth, (to.y - from.y) / page.clientHeight];
    this.target = this.target.map((v, a) => v + 2 * this.distance * (up[a] * y - right[a] * x));
  }

  /** For two fingers. */
  pinch(from: Span, to: Span, page: Page): void {
    this.pan(from, to, page);
    if (from.size > 0 && to.size > 0) this.zoom(from.size / to.size, to, page);
  }

  /** Gets closer if `by` is less than 1. */
  zoom(by: number, _at: Span, _page: Page): void {
    this.distance = Math.min(Math.max(this.distance * by, this.radius / 100), this.radius * 100);
  }

  /** Starts to move while a key is held, if it is one of those that do. */
  hold(_code: string): boolean {
    return false;
  }

  /** Stops what a key moves, or all of them. */
  release(_code?: string): void {}

  /** Moves for some seconds by the keys that are held. Returns false if there are none. */
  advance(_seconds: number): boolean {
    return false;
  }
}

/** Lets the pointer, the wheel and the keys of a canvas move the camera that it has at the time. */
export function steer(canvas: HTMLCanvasElement, current: () => Camera, onchange: () => void): void {
  const pointers = new Map<number, { x: number; y: number }>();
  const placeOf = (event: MouseEvent) => ({ x: event.offsetX - canvas.clientWidth / 2, y: event.offsetY - canvas.clientHeight / 2 });
  const spanOf = (): Span => {
    const [a, b = a] = pointers.values();
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, size: Math.hypot(b.x - a.x, b.y - a.y), angle: Math.atan2(b.y - a.y, b.x - a.x) };
  };
  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture(event.pointerId);
    if (pointers.size > 1) return;
    pointers.set(event.pointerId, placeOf(event));
    current().grab(spanOf(), canvas);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!pointers.has(event.pointerId)) return;
    const from = spanOf();
    pointers.set(event.pointerId, placeOf(event));
    const to = spanOf();
    if (pointers.size > 1) current().pinch(from, to, canvas);
    else if (event.shiftKey || event.buttons > 1) current().pan(from, to, canvas);
    else current().drag(from, to, canvas);
    onchange();
  });
  for (const type of ['pointerup', 'pointercancel'] as const) {
    canvas.addEventListener(type, (event) => {
      if (pointers.delete(event.pointerId) && pointers.size > 0) current().grab(spanOf(), canvas);
    });
  }
  canvas.addEventListener('contextmenu', (event) => event.preventDefault()); // or the right button can't drag

  canvas.addEventListener('wheel', (event) => {
    event.preventDefault();
    const pixels = Math.min(Math.max(event.deltaY * (event.deltaMode === 0 ? 1 : 16), -100), 100);
    // A pinch on a trackpad comes as a wheel with ctrlKey and small steps.
    current().zoom(Math.exp(pixels * (event.ctrlKey ? 0.01 : 0.002)), { ...MIDDLE, ...placeOf(event) }, canvas);
    onchange();
  }, { passive: false });

  let isAdvancing = false;
  let last = 0;
  /** Runs before each frame while keys are held. */
  const advance = (now: number) => {
    // A tab that was hidden doesn't make up for it.
    isAdvancing = current().advance(Math.min((now - last) / 1000, 0.1));
    last = now;
    if (!isAdvancing) return;
    onchange();
    requestAnimationFrame(advance);
  };
  canvas.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const arrow = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
    if (!event.shiftKey && current().hold(event.code)) {
      if (!isAdvancing) {
        isAdvancing = true;
        last = performance.now();
        requestAnimationFrame(advance);
      }
    } else if (arrow) {
      const to = { ...MIDDLE, x: arrow[0] * 20, y: arrow[1] * 20 };
      if (event.shiftKey) current().pan(MIDDLE, to, canvas);
      else current().drag(MIDDLE, to, canvas);
    } else if (event.key === '+' || event.key === '=') current().zoom(Math.exp(-0.1), MIDDLE, canvas);
    else if (event.key === '-') current().zoom(Math.exp(0.1), MIDDLE, canvas);
    else if (event.key === 'Home') current().reset();
    else return;
    event.preventDefault(); // or the page scrolls
    onchange();
  });
  canvas.addEventListener('keyup', (event) => current().release(event.code));
  // The keyup goes elsewhere then.
  canvas.addEventListener('blur', () => current().release());
}
