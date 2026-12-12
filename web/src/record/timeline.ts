/** The timeline of a range, exactly as the reference makes it on its host (render.times, render.nearest,
 * episode._instants, episode.shots): which output belongs to which shot, its time and the frame it shows. */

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

/** Output k's time on the range's timeline, in source frames: the double nearest k p / q (k p is an exact integer, and
 * one division rounds once, as float(Fraction(k p, q)) does). */
export const timeOf = (k: number, [p, q]: Fraction) => (k * p) / q

/** render.nearest: frame n is shown on [n - 0.5, n + 0.5), the last frame past the end. */
export const nearest = (t: number, count: number) => Math.min(count - 1, Math.floor(t + 0.5))

/** Per shot [a, b] (inclusive) in order, its first output and how many it has: the outputs whose time lies before b + 1
 * and whose nearest frame is in it, or, in the range's last shot, every one before b + 1 (episode._instants). */
export const outputsOf = (shots: [number, number][], step: Fraction): { first: number, outputs: number }[] => {
  const out: { first: number, outputs: number }[] = []
  let k = 0
  shots.forEach(([, b], i) => {
    const first = k
    const last = i === shots.length - 1
    for (let t = timeOf(k, step); t < b + 1 && (last || Math.floor(t + 0.5) < b + 1); t = timeOf(k, step)) k++
    out.push({ first, outputs: k - first })
  })
  return out
}

/** The shot's own instants, in its frames: each output's time less the shot's first frame (a double subtraction, as
 * the reference makes it). */
export const instantsOf = (a: number, first: number, outputs: number, step: Fraction) =>
  Array.from({ length: outputs }, (_, j) => timeOf(first + j, step) - a)

/** When output k is due: the media time T(k) = first / fpsIn + k / fpsOut seconds after the range's first frame. */
export const dueOf = (k: number, first: number, fpsIn: Fraction, fpsOut: Fraction) =>
  (first * fpsIn[1]) / fpsIn[0] + (k * fpsOut[1]) / fpsOut[0]

/** evaluate._brackets, deduplicated as evaluate._readings reads them: frame floor(t) and the one after, each clamped to
 * the shot (past either end, the end frame once). */
export const bracketsOf = (t: number, count: number): number[] => {
  const a = Math.min(Math.max(Math.floor(t), 0), count - 1), b = Math.min(Math.max(Math.floor(t) + 1, 0), count - 1)
  return a === b ? [a] : [a, b]
}
