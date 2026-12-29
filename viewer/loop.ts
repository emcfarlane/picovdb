// Draws only when something changed. While it changes, frames are quick, with fewer pixels if the
// GPU is slow. Once nothing did for a moment, a still picture gets sharper sample by sample, and
// then the GPU rests.

import type { Section } from './renderer.ts';

/** What draws the pictures. */
export interface Picture {
  /** The sections of a frame that take time, in order. */
  readonly sections: Section[];
  /** The least ratio that a frame gets on a slow GPU: pixels for each pixel of the page, along each side. */
  readonly leastRatio: number;
  /** How many samples a still picture needs until it looks better than such a frame. */
  readonly leastSamples: number;
  /** Draws a frame while something changes, with some pixels for each pixel of the page. It isn't shown if it stops before the last section. */
  drawMoving(ratio: number, last?: Section): void;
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
/** The next frames get fewer pixels if the median of the last SLOW_FRAMES is too slow, and more if that of the last FAST_FRAMES is fast. So a single late frame changes nothing, as the computer may just be busy. */
const SLOW_FRAMES = 3;
const FAST_FRAMES = 60;
/** Milliseconds of work that wait for the GPU when it draws all the time, so that it never rests. */
const QUEUE = 40;
/** Milliseconds of the GPU that a measurement is the mean of. */
const MEASURE = 1000;

const median = (all: number[]) => [...all].sort((a, b) => a - b)[all.length >> 1];

export class Loop {
  private readonly picture: Picture;
  /** Gets the milliseconds from the start of a frame to the end of each section, about once a second while it draws all the time. */
  private readonly onmeasure: (ends: Map<Section, number>) => void;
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
  /** Pixels for each pixel of the page while something changes, the milliseconds of the last frames with this ratio, and about what a frame takes now. */
  private ratio = 1;
  private times: number[] = [];
  private took = GOOD;
  /** The still picture: rows of one sample, rows done in all samples, rows to do at once, and milliseconds of the GPU. */
  private rows = 0;
  private row = 0;
  private batch = 1;
  private spent = 0;
  /** Frames sent, rounds of all sections that are done, and the sum of their milliseconds. */
  private measured = { sent: 0, rounds: 0, ms: new Map<Section, number>() };

  constructor(picture: Picture, onmeasure: (ends: Map<Section, number>) => void) {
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
    this.measured = { sent: 0, rounds: 0, ms: new Map() };
    this.ratio = 1;
    this.times = [];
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

  /** Draws frames that stop after each section in turn. A section takes as long as its frame takes longer than the one before. */
  private drawAlways(): void {
    const { measured, picture, picture: { sections } } = this;
    const most = Math.min(Math.ceil(QUEUE / this.took), 64);
    while (this.waiting < most) {
      const last = sections[measured.sent++ % sections.length];
      picture.drawMoving(1, last);
      this.submitted((ms) => {
        this.took += (ms - this.took) / 10; // the GPU may report several at once
        measured.ms.set(last, (measured.ms.get(last) ?? 0) + ms);
        if (measured !== this.measured || last !== sections.at(-1)) return;
        const rounds = ++measured.rounds;
        const ends = [...measured.ms];
        if (ends.reduce((sum, [, ms]) => sum + ms, 0) < MEASURE) return;
        this.onmeasure(new Map(ends.map(([section, ms]) => [section, ms / rounds])));
        this.measured = { sent: 0, rounds: 0, ms: new Map() };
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
      if (isFirst || isUpload || ratio !== this.ratio) return;
      const { times } = this;
      times.push(ms);
      this.took = median(times.slice(-SLOW_FRAMES));
      if (times.length >= SLOW_FRAMES && this.took > SLOW) this.fitPixels(this.took);
      else if (times.length === FAST_FRAMES) {
        // sharpen adds pixels too, but it waits for a rest, and a sequence that plays rarely has one.
        const most = Math.max(median(times), this.took); // the last ones count too, as the picture may take longer now
        if (most < FAST) this.fitPixels(most);
        else times.shift();
      }
    });
    this.request();
  }

  /** Gives the next frames as many pixels as should take GOOD milliseconds, if a frame takes `ms` now. That is at most those of the screen, and at least `leastRatio`. */
  private fitPixels(ms: number): void {
    this.ratio = Math.max(Math.min(this.ratio * Math.sqrt(GOOD / ms), devicePixelRatio), this.picture.leastRatio);
    this.times = [];
  }

  /** Adds as many rows to the still picture as the GPU can do in one frame, so that the page stays quick. */
  private sharpen(): void {
    const { picture } = this;
    if (this.row === 0) {
      if (this.took < FAST) this.fitPixels(this.took); // for the next move
      this.took = GOOD;
      this.batch = 1; // a row may cost more than one of the last picture
      this.rows = picture.startStill();
      this.spent = 0;
    }
    const samples = Math.floor(this.row / this.rows);
    if (samples >= MOST_SAMPLES || (samples >= FEWEST_SAMPLES && this.spent > LONGEST)) return;
    const rows = Math.min(this.batch, MOST_SAMPLES * this.rows - this.row);
    picture.addSamples(this.row, rows);
    this.row += rows;
    const after = Math.floor(this.row / this.rows);
    if (after > samples && after >= picture.leastSamples) picture.showStill();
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
