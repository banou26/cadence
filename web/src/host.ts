/** The host's numbers, made with the reference's operations and roundings (doubles, then float32 where it rounds). */

export const f32 = Math.fround
/** x to a whole power k >= 0 by ordered products, left to right: ((1 x) x) ... (pin1: ECMA-262 leaves `**` and
 * Math.pow implementation-approximated; a product is one correctly rounded operation, and 1 x is x). For k <= 2 the
 * result is the correctly rounded x^k; for a power of two, or an integer whose powers stay under 2^53, it is exact. */
export const power = (x: number, k: number) => {
  if (!Number.isInteger(k) || k < 0) throw new RangeError(`a whole power is asked, not ${k}`)
  let r = 1
  for (let i = 0; i < k; i++) r *= x
  return r
}

export const W = 1920
export const H = 1080
export const PIXELS = W * H
export const POINTS = (W / 2) * (H / 2)

// src/cadence/tracks.py and evaluate.py at the snapshot
export const SUPPORT = 0.001
export const MOVES = 0.01
export const LEAST = 0.002
export const IDENTITY = 0.005
// A shot is stopped when what its candidates allow is under STOP_SEEDED, on the side that repeats less: a stop in the
// tab must mean the reference does not attempt the shot. The tab's reach is not the reference's: the luma the tab gets
// moved an attempted shot's reach by 0.905 at the least (P6), the port's arithmetic by 0.99 (spec 5.7), and 0.905 x
// 0.99 of 0.005 is 0.00448. It costs 14 of the reference's 225 stopped shots, time only (they go on to the linking).
export const STOP_SEEDED = 0.0045
// The bound B is at least what the candidates allow on the same luma (every pair's count is at least each candidate's
// support, over the same pairs at the same tau), so B under STOP_SEEDED implies the reach under it: one rule for both.
export const STOP = STOP_SEEDED
// The bound also rests on the shot being free in the reference: only then is tau 8/3 codes there and the stride the
// frame count's. On the luma the tab reads m4 moves too (by 0.1% of it at most on the served Y plane; by 12% on the
// 8 bit luma Chrome gives, where refused shot 526 turned free), and a shot free only here has another tau in the
// reference, where B bounds nothing. So the bound ends a shot only when every pick is under MOVES less the same margin.
export const SURE = MOVES - 0.0002
export const COARSE = 24
export const STRIDES = [1, 2, 4, 8]
export const LONGEST = 360
/** The follows word has four bits per moving track. The renderer also reads the identity. */
export const MOST_MOVING = 8
export const MOST_TRACKS = MOST_MOVING + 1

/** grid_sample's position for a double source coordinate on an axis of `size` pixels: normalized in doubles, rounded
 * to float32, unnormalized in float32 (align_corners), clipped to the border (geometry.sample, tracks._sample). */
export const unnormalized = (s: number, size: number) => {
  const g = f32(s * 2 / (size - 1) - 1)
  return Math.min(size - 1, Math.max(f32(f32(f32(g + 1) / 2) * (size - 1)), 0))
}

/** The identity's positions on an axis: what every pixel reads, whose centre is at its own index. */
export const positions = (size: number) => Float32Array.from({ length: size }, (_, x) => unnormalized(x, size))

/** Whether the bound ends a shot: no pick is near moving (every `m4`, a count of POINTS, under SURE) and the mean B over
 * its linked pairs is under STOP. */
export const ended = (m4: number[], mean: number) => m4.every((c) => share(c, POINTS) < SURE) && mean < STOP

/** A float32 mean of `count` of `total` ones (torch's mean of a bool mask, as the reference compares it). */
export const share = (count: number, total: number) => f32(count / total)

/** numpy's median of a few doubles. */
export const median = (values: number[]) => {
  const v = [...values].sort((a, b) => a - b)
  const m = v.length >> 1
  return v.length % 2 ? v[m]! : (v[m - 1]! + v[m]!) / 2
}

export const clip = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x))

/** torch.linspace(0, n - 2, k).long(): the float32 steps of the CUDA kernel, truncated. */
export const linspaceLong = (stop: number, k: number) => {
  const step = f32(stop / (k - 1))
  return Array.from({ length: k }, (_, i) => Math.trunc(i < k / 2 ? f32(i * step) : f32(stop - f32((k - 1 - i) * step))))
}

/** numpy's round half to even. */
export const roundEven = (x: number) => {
  const r = Math.round(x)
  return r - x === 0.5 && r % 2 !== 0 ? r - 1 : r
}

/** tracks._noise's threshold picks: couples of consecutive pairs spread over a shot of `n` frames. */
export const noisePicks = (n: number, count = 12) => {
  const stop = Math.max(n - 3, 0)
  const step = stop / (count - 1)
  const starts = [...new Set(Array.from({ length: count }, (_, i) => roundEven(i === count - 1 ? stop : i * step)))]
  return { starts, picks: [...new Set(starts.flatMap((q) => [q, q + 1]).filter((p) => p < n - 1))].sort((a, b) => a - b) }
}

/** tracks.candidates' stride for a shot that does not step. */
export const strideOf = (n: number) => Math.max(...STRIDES.filter((s) => s === 1 || Math.trunc((n - 1) / s) >= COARSE))

/** io.WHITE: where ffmpeg's scaler puts Y' 235 in 16 bit full range (its gain is 65282.5 / 219 a code), so where white
 * lies in the reference's frames and luma. (Until 2026-11-28 the scout's luma took 65280: the reference's luma of its own
 * decoded frames has the bits of 65283 / 65535 of (Y - 64) / 876 on 99.06% of pixels and those of 65280 on 93.31%,
 * check-web1.) */
export const WHITE = 65283

/** The luma of a limited range Y code, as the reference's luma is: WHITE / 65535 of (Y - 64) / 876 at 10 bits, rounded
 * to half precision as tracks._levels stores it. One entry a code. */
export const lumaTable = (bits: 8 | 10) => {
  const top = bits === 10 ? 876 : 219, black = bits === 10 ? 64 : 16
  return Uint16Array.from({ length: 1 << bits }, (_, y) => f16bits(Math.f16round(WHITE / 65535 * (y - black) / top)))
}

const scratch = new DataView(new ArrayBuffer(2))
export const f16bits = (x: number) => {
  scratch.setFloat16(0, x, true)
  return scratch.getUint16(0, true)
}
