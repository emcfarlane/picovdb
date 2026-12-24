// Draws only when something changed. While it changes, frames are quick, with fewer pixels if the
// GPU is slow. Once nothing did for a moment, a still picture gets sharper sample by sample, and
// then the GPU rests.

/** What draws the pictures. */
export interface Picture {
  /** Draws a frame while something changes, with some pixels for each pixel of the page. */
  drawMoving(ratio: number): void;
  /** Starts the still picture, and returns how many rows it has. */
  startStill(): number;
  /** Adds a sample to some rows. They go on from the last row at the first one. */
  addSamples(row: number, count: number): void;
  /** Shows the mean of the samples so far. */
  showStill(): void;
  /** Resolves when the GPU has done all of this. */
  done(): Promise<unknown>;
}

/** The still picture is done after so many samples, or after so many milliseconds of the GPU if it has at least some. */
const MOST_SAMPLES = 64;
const FEWEST_SAMPLES = 8;
const LONGEST = 5000;
/** Milliseconds without a change until it starts. */
const REST = 150;
/** Milliseconds of the GPU that a frame should take, and what is too slow or has room for more pixels. */
const GOOD = 12;
const SLOW = 20;
const FAST = 8;
/** The fewest pixels for each pixel of the page. */
const LEAST_RATIO = 0.25;
/** Milliseconds of work that wait for the GPU when it draws all the time, so that it never rests. */
const QUEUE = 40;

export class Loop {
  private readonly picture: Picture;
  /** Gets the milliseconds that the GPU takes for a frame, about twice a second while it draws all the time. */
  private readonly onmeasure: (ms: number) => void;
  private isStopped = false;
  private isAlways = false;
  private isChanged = false;
  private isUpload = false;
  /** When the still picture starts, if nothing changes until then. */
  private restsAt = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private wanted = 0;
  /** Submissions that the GPU hasn't finished, and when it finished the last one. */
  private waiting = 0;
  private finishedAt = -Infinity;
  /** Pixels for each pixel of the page while something changes, and the milliseconds that a frame took. */
  private ratio = 1;
  private took = GOOD;
  /** The still picture: rows of one sample, rows done in all samples, rows to do at once, and milliseconds of the GPU. */
  private rows = 0;
  private row = 0;
  private batch = 1;
  private spent = 0;
  private measured = { frames: 0, ms: 0 };

  constructor(picture: Picture, onmeasure: (ms: number) => void) {
    this.picture = picture;
    this.onmeasure = onmeasure;
  }

  /** Call it when anything in the picture changed. An upload to the GPU slows the next frame, so that one isn't measured. */
  changed(isUpload = false): void {
    this.isChanged = true;
    this.isUpload ||= isUpload;
    this.row = 0;
    this.restsAt = performance.now() + REST;
    this.request();
  }

  /** Draws all the time to measure the GPU, one pixel for each of the page. Set it for each new scene too. */
  set always(isAlways: boolean) {
    this.isAlways = isAlways;
    this.measured = { frames: 0, ms: 0 };
    this.ratio = 1;
    this.changed(true); // a new scene comes with an upload
  }

  /** Draws nothing from now on. */
  stop(): void {
    this.isStopped = true;
  }

  // The browser asks for no frames in a hidden tab, so nothing is drawn there.
  private request(): void {
    // One submission may wait behind the one that is drawn. More would lag behind the pointer.
    if (this.isAlways || this.waiting < 2) this.wanted ||= requestAnimationFrame(() => this.draw());
  }

  private draw(): void {
    if (this.isStopped) return;
    this.wanted = 0;
    const now = performance.now();
    if (this.isAlways) this.drawAlways();
    else if (this.isChanged) this.drawChange(now);
    else if (now < this.restsAt) {
      clearTimeout(this.timer);
      this.timer = setTimeout(() => this.request(), this.restsAt - now);
    } else this.sharpen();
  }

  private drawAlways(): void {
    const most = Math.min(Math.ceil(QUEUE / this.took), 64);
    while (this.waiting < most) {
      this.picture.drawMoving(1);
      this.submitted((ms) => {
        this.took += (ms - this.took) / 10; // the GPU may report several at once
        const { measured } = this;
        measured.frames++;
        measured.ms += ms;
        if (measured.ms < 500) return;
        this.onmeasure(measured.ms / measured.frames);
        this.measured = { frames: 0, ms: 0 };
      });
    }
    this.request();
  }

  private drawChange(now: number): void {
    // The GPU is slow to start after a rest.
    const isFirst = this.waiting === 0 && now > this.finishedAt + 100;
    const { ratio, isUpload } = this;
    this.isChanged = this.isUpload = false;
    this.picture.drawMoving(ratio);
    this.submitted((ms) => {
      if (isFirst || isUpload) return;
      this.took = ms;
      if (ms > SLOW) this.ratio = Math.max(LEAST_RATIO, ratio * Math.sqrt(GOOD / ms));
    });
    this.request();
  }

  /** Adds as many rows to the still picture as the GPU can do in one frame, so that the page stays quick. */
  private sharpen(): void {
    const { picture } = this;
    if (this.row === 0) {
      if (this.took < FAST) this.ratio = Math.min(this.ratio * Math.sqrt(GOOD / this.took), devicePixelRatio); // for the next move
      this.took = GOOD;
      this.batch = Math.ceil(this.batch / 8); // the view may cost more than the last one
      this.rows = picture.startStill();
      this.spent = 0;
    }
    const samples = Math.floor(this.row / this.rows);
    if (samples >= MOST_SAMPLES || (samples >= FEWEST_SAMPLES && this.spent > LONGEST)) return;
    const rows = Math.min(this.batch, MOST_SAMPLES * this.rows - this.row);
    picture.addSamples(this.row, rows);
    this.row += rows;
    const after = Math.floor(this.row / this.rows);
    if (after > samples && after >= FEWEST_SAMPLES) picture.showStill();
    this.submitted((ms) => {
      this.spent += ms;
      this.batch = Math.max(1, Math.round(rows * Math.min(GOOD / ms, 2)));
    });
    this.request();
  }

  /** Measures what was just submitted. */
  private submitted(ondone: (ms: number) => void): void {
    const begin = performance.now();
    this.waiting++;
    void this.picture.done().then(() => {
      const end = performance.now();
      ondone(end - Math.max(begin, this.finishedAt));
      this.finishedAt = end;
      this.waiting--;
      this.request();
    }, () => {}); // the GPU is gone, and the page says so
  }
}
