// Decides which frame of a sequence shows, and when. The frames play in order, 30 per second, and
// start again after the last one. None is left out: if one isn't loaded in time, the one before
// stays, and all that follow come later.

import type { PicoVDBSequence } from '../ts/sequence.ts';

/** How long a frame shows, in milliseconds. A file doesn't store a frame rate. */
const PERIOD = 1000 / 30;

export class Player {
  /** The frame that shows, or the one of the last seek, which shows once it is loaded. */
  frame = 0;
  private readonly sequence: Pick<PicoVDBSequence, 'frameCount' | 'show'>;
  private readonly onframe: () => void;
  /** Whether the frame of the last seek isn't loaded yet. */
  private isWaiting = false;
  /** When the next frame is due, and the request for the next tick, or 0 while it is paused. */
  private due = 0;
  private wanted = 0;

  /** Starts paused at the first frame, which already shows. It calls onframe for each frame that it shows after that. Draw it then. */
  constructor(sequence: Pick<PicoVDBSequence, 'frameCount' | 'show'>, onframe: () => void) {
    this.sequence = sequence;
    this.onframe = onframe;
  }

  /** Also true while the next frame isn't loaded yet. It is false after a seek, which pauses. */
  get isPlaying(): boolean {
    return this.wanted !== 0;
  }

  play(): void {
    if (this.isPlaying) return;
    // Count from a refresh of the screen. At 60 Hz, a frame is then due at every second one.
    this.wanted = requestAnimationFrame((now) => {
      this.due = now + PERIOD;
      this.tick(now);
    });
  }

  pause(): void {
    cancelAnimationFrame(this.wanted);
    this.wanted = 0;
  }

  /** Pauses, and goes to a frame. If that isn't loaded yet, a call of loaded shows it later. */
  seek(frame: number): void {
    this.pause();
    this.go(frame);
  }

  /** Call it from onload of the sequence. A paused player then shows the frame that it waits for. */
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
    if (now < this.due - 5) return; // the time of a refresh varies
    // Ask for the same frame at each tick until it is loaded.
    const next = this.isWaiting ? this.frame : (this.frame + 1) % this.sequence.frameCount;
    if (!this.sequence.show(next)) return;
    this.frame = next;
    this.isWaiting = false;
    this.due = Math.max(this.due + PERIOD, now);
    this.onframe();
  }
}
