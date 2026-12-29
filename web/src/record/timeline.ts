/** The timeline of a range, exactly as the reference makes it on its host (render.times, render.nearest,
 * episode._instants): each output's time and the frame it shows. */

/** a / b in lowest terms */
export type Fraction = [number, number]

/** Seconds per frame. Decimal 23.976 drifts about 1.4 ms from 24000/1001 over one episode.
 * Both describe the same drawing cadence. The input timestamps must fit one clock throughout. */
export const FILM_PERIODS = [1001 / 24000, 1 / 23.976] as const

const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : Math.abs(a))

/** fpsIn / fpsOut in lowest terms: source frames an output (2 / 5 from 24000/1001 to 60000/1001). */
export const stepOf = (fpsIn: Fraction, fpsOut: Fraction): Fraction => {
  const p = fpsIn[0] * fpsOut[1], q = fpsIn[1] * fpsOut[0]
  const g = gcd(p, q)
  return [p / g, q / g]
}

/** Pictures a second from 24 drawings a second. */
export type PictureRate = import('../stream/messages.ts').CadencePictureRate
/** The drawings from one picture to the next, in lowest terms. */
export const stepAt = (rate: PictureRate): Fraction => stepOf([24, 1], [rate, 1])
/** The step where none is given. */
export const STEP = stepAt(60)
/** Whether output k falls on a drawing. In lowest terms every q-th one does. */
export const onDrawing = (k: number, [, q]: Fraction = STEP) => k % q === 0
/** The step at which a shot is checked for pictures at `step`: the widest that has all of them, and two pictures or more of each
 * drawing, which the check for reversals compares. */
export const checkedAt = ([p, q]: Fraction): Fraction => [q === 5 && p % 2 === 0 ? 2 : 1, q]
/** Whether the checks for pictures at `step` are those of 120 a second. A computer that is too slow for them makes 60 or 30 from
 * the checks of 60. */
export const takesFiner = (step: Fraction = STEP) => step[1] === 5 && step[0] % 2 === 1

/** Output k's time on the range's timeline, in source frames: the double nearest k p / q (k p is an exact integer, and
 * one division rounds once, as float(Fraction(k p, q)) does). */
export const timeOf = (k: number, [p, q]: Fraction = STEP) => (k * p) / q

/** render.nearest: frame n is shown on [n - 0.5, n + 0.5), the last frame past the end. */
export const nearest = (t: number, count: number) => Math.min(count - 1, Math.floor(t + 0.5))

/** The shot's own instants, in its frames: each output's time less the shot's first frame (a double subtraction, as
 * the reference makes it). */
export const instantsOf = (a: number, first: number, outputs: number, step?: Fraction) =>
  Array.from({ length: outputs }, (_, j) => timeOf(first + j, step) - a)

/** evaluate._brackets, deduplicated as evaluate._readings reads them: frame floor(t) and the one after, each clamped to
 * the shot (past either end, the end frame once). */
export const bracketsOf = (t: number, count: number): number[] => {
  const a = Math.min(Math.max(Math.floor(t), 0), count - 1), b = Math.min(Math.max(Math.floor(t) + 1, 0), count - 1)
  return a === b ? [a] : [a, b]
}
