// Decides which frame shows, of a sequence or of a clip. Frames play in a loop. A sequence leaves
// none out: if one isn't loaded in time, the one before it stays and the rest come later.

import type { PicoVDBSequence } from '../ts/sequence.ts';

export class Player {
  /** The frame that shows, or the one of the last seek if that isn't loaded yet. */
  frame = 0;
  private readonly sequence: Pick<PicoVDBSequence, 'frameCount' | 'show'>;
  private readonly onframe: () => void;
  /** How long a frame shows, in milliseconds. */
  private readonly period: number;
  private readonly isSkipping: boolean;
  /** Whether the frame of the last seek isn't loaded yet. */
  private isWaiting = false;
  /** When the next frame is due, and the request for the next tick. The request is 0 while paused. */
  private due = 0;
  private wanted = 0;

  /**
   * Starts paused at the first frame, which already shows. It calls `onframe` for each frame after
   * that. Draw it then. `rate` is how many frames to show in a second, as a file doesn't say. With
   * `isSkipping`, the player leaves out frames when the page is slower than that.
   */
  constructor(sequence: Pick<PicoVDBSequence, 'frameCount' | 'show'>, onframe: () => void, { rate = 30, isSkipping = false } = {}) {
    this.sequence = sequence;
    this.onframe = onframe;
    this.period = 1000 / rate;
    this.isSkipping = isSkipping;
  }

  get frameCount(): number {
    return this.sequence.frameCount;
  }

  /** Whether it plays. Also true while the next frame isn't loaded yet. */
  get isPlaying(): boolean {
    return this.wanted !== 0;
  }

  play(): void {
    if (this.isPlaying) return;
    // Count from a refresh of the screen. At 60 Hz and a rate of 30, a frame is then due at every
    // second refresh.
    this.wanted = requestAnimationFrame((now) => {
      this.due = now + this.period;
      this.tick(now);
    });
  }

  pause(): void {
    cancelAnimationFrame(this.wanted);
    this.wanted = 0;
  }

  /** Pauses, and goes to a frame. If it isn't loaded yet, `loaded` shows it later. */
  seek(frame: number): void {
    this.pause();
    this.go(frame);
  }

  /** Shows the frame that a paused player waits for. Call it from `onload` of the sequence. */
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
    const late = now + 5 - this.due; // the time of a refresh varies
    if (late < 0) return;
    const steps = this.isSkipping ? 1 + Math.floor(late / this.period) : 1;
    // Ask for the same frame at each tick until it is loaded.
    const next = this.isWaiting ? this.frame : (this.frame + steps) % this.sequence.frameCount;
    if (!this.sequence.show(next)) return;
    this.frame = next;
    this.isWaiting = false;
    this.due = Math.max(this.due + steps * this.period, now);
    this.onframe();
  }
}
