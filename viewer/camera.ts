// A camera that turns around a model. Positions are in voxels.

/** The tangent of half the angle of view, along the narrower side of the picture. */
const HALF_VIEW = 0.27;
/** Where the camera starts, in radians: around the model, and up. */
const START = { turn: Math.PI / 6, tilt: 0.25 };
/** How far it can tilt. */
const MAX_TILT = Math.PI / 2;

const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The tangents of half the angle of view, along the width and the height. */
const tangents = (aspect: number) => [HALF_VIEW * Math.max(aspect, 1), HALF_VIEW * Math.max(1 / aspect, 1)];

export class Camera {
  private turn = START.turn;
  private tilt = START.tilt;
  /** How far it is from what it looks at. */
  private distance = 1;
  private target = [0, 0, 0];
  /** The box around the model. */
  private min = [0, 0, 0];
  private max = [0, 0, 0];
  /** The width of the last picture, for a height of 1. */
  private aspect = 1;

  /** Of the ball around the model. */
  private get radius(): number {
    return Math.hypot(...this.max.map((v, a) => v - this.min[a])) / 2;
  }

  /** To the right and to the top of the picture, and the way that the camera looks. */
  private get axes(): { right: number[]; up: number[]; forward: number[] } {
    const [sin, cos] = [Math.sin(this.turn), Math.cos(this.turn)];
    const [height, side] = [Math.sin(this.tilt), Math.cos(this.tilt)];
    return { right: [cos, 0, -sin], up: [-height * sin, side, -height * cos], forward: [-side * sin, -height, -side * cos] };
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
    Object.assign(this, START);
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
    const eye = this.target.map((v, a) => v - forward[a] * this.distance);
    const planes = ([[right, across], [up, along]] as const).flatMap(([axis, tangent]) => [1, -1].map((side) => {
      const normal = forward.map((v, a) => v * tangent + axis[a] * side);
      return [...normal, -dot(normal, eye)];
    }));
    return { eye, spread: (2 * along) / height, right: right.map((v) => v * across), up: up.map((v) => v * along), forward, radius: this.radius, planes };
  }

  /** Lets the pointer, the wheel and the keys of a canvas move it. */
  listen(canvas: HTMLCanvasElement, onchange: () => void): void {
    // By pixels of the page.
    const orbit = (x: number, y: number) => {
      this.turn -= x * 0.007;
      this.tilt = Math.min(Math.max(this.tilt + y * 0.007, -MAX_TILT), MAX_TILT);
    };
    const pan = (x: number, y: number) => {
      const { right, up } = this.view(canvas.clientWidth, canvas.clientHeight);
      this.target = this.target.map((v, a) => v + 2 * this.distance * ((up[a] * y) / canvas.clientHeight - (right[a] * x) / canvas.clientWidth));
    };
    const zoom = (by: number) => {
      this.distance = Math.min(Math.max(this.distance * by, this.radius / 100), this.radius * 100);
    };

    const pointers = new Map<number, { x: number; y: number }>();
    /** The middle of the pointers, and how far apart they are. */
    const spanOf = () => {
      const [a, b = a] = pointers.values();
      return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, size: Math.hypot(a.x - b.x, a.y - b.y) };
    };
    canvas.addEventListener('pointerdown', (event) => {
      canvas.setPointerCapture(event.pointerId);
      if (pointers.size < 2) pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    });
    canvas.addEventListener('pointermove', (event) => {
      if (!pointers.has(event.pointerId)) return;
      const from = spanOf();
      pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      const to = spanOf();
      const move = pointers.size > 1 || event.shiftKey || event.buttons > 1 ? pan : orbit;
      move(to.x - from.x, to.y - from.y);
      if (from.size > 0 && to.size > 0) zoom(from.size / to.size);
      onchange();
    });
    for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, (event) => pointers.delete((event as PointerEvent).pointerId));
    canvas.addEventListener('contextmenu', (event) => event.preventDefault()); // the right button pans

    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      const pixels = Math.min(Math.max(event.deltaY * (event.deltaMode === 0 ? 1 : 16), -100), 100);
      // A pinch on a trackpad comes as a wheel with ctrlKey and small steps.
      zoom(Math.exp(pixels * (event.ctrlKey ? 0.01 : 0.002)));
      onchange();
    }, { passive: false });

    canvas.addEventListener('keydown', (event) => {
      const arrow = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[event.key];
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (arrow) (event.shiftKey ? pan : orbit)(arrow[0] * 20, arrow[1] * 20);
      else if (event.key === '+' || event.key === '=') zoom(0.9);
      else if (event.key === '-') zoom(1 / 0.9);
      else if (event.key === 'Home') this.reset();
      else return;
      event.preventDefault(); // or the page scrolls
      onchange();
    });
  }
}
