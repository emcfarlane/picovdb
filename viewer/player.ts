// Plays a sequence: which of its frames shows at what time.

import type { PicoVDBSequence } from '../ts/sequence.ts';

/** Milliseconds that a frame shows. A file doesn't say how many it has for a second, so it is 30. */
const PERIOD = 1000 / 30;

export class Player {
  /** The frame that shows, or will once it is loaded. */
  frame = 0;
  private readonly sequence: Pick<PicoVDBSequence, 'frameCount' | 'show'>;
  /** Called when another frame shows. */
  private readonly onframe: () => void;
  private isWaiting = false;
  /** When the next frame is due, and the request for the tick that looks. */
  private due = 0;
  private wanted = 0;

  constructor(sequence: Pick<PicoVDBSequence, 'frameCount' | 'show'>, onframe: () => void) {
    this.sequence = sequence;
    this.onframe = onframe;
  }

  get isPlaying(): boolean {
    return this.wanted !== 0;
  }

  play(): void {
    if (this.isPlaying) return;
    // From a refresh of the screen on, so that no frame is due close to one.
    this.wanted = requestAnimationFrame((now) => {
      this.due = now + PERIOD;
      this.tick(now);
    });
  }

  pause(): void {
    cancelAnimationFrame(this.wanted);
    this.wanted = 0;
  }

  /** Goes to a frame, and stays there. */
  seek(frame: number): void {
    this.pause();
    this.go(frame);
  }

  /** Call it when a frame arrives. */
  loaded(): void {
    if (this.isWaiting && !this.isPlaying) this.go(this.frame);
  }

  private go(frame: number): void {
    this.frame = frame;
    this.isWaiting = !this.sequence.show(frame);
    if (!this.isWaiting) this.onframe();
  }

  private tick(now: number): void {
    this.wanted = requestAnimationFrame((now) => this.tick(now));
    if (now < this.due - 5) return; // a screen isn't always on time
    // It leaves out no frame. If one isn't loaded in time, all that follow come later too.
    const next = this.isWaiting ? this.frame : (this.frame + 1) % this.sequence.frameCount;
    if (!this.sequence.show(next)) return;
    this.frame = next;
    this.isWaiting = false;
    this.due = Math.max(this.due + PERIOD, now);
    this.onframe();
  }
}
