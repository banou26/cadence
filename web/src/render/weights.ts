import { tapValues } from '../record/track.ts'

const BINS = 1024
/** Floats after the colour table for render.wgsl's preciseTaps. */
export const ZOOM_WORDS = BINS * 8 * 6
let weights: Float32Array<ArrayBuffer> | undefined

// The third difference amplifies a last-bit difference in Math.sin by about 1/h³. Reflect
// the grid points into [-½, ½] and evaluate sinc through degree 20 with fixed operations.
// The first omitted term is at most (π/2)^22 / 23! < 8.1e-19.
const gridSinc = (x: number) => {
  if (x === 0) return 1
  const n = Math.round(x), r = x - n
  const a = Math.PI * r, square = a * a
  let v = 1
  for (let k = 20; k >= 2; k -= 2) v = 1 - square * v / (k * (k + 1))
  return (n % 2 ? -r : r) / x * v
}

const grid = (f: number) => tapValues(f, gridSinc)

/** Cubics for the eight normalized Lanczos weights about the centre of each interval. Five point differences
 * give the three derivatives. Keep the rounding errors of the constant and linear terms for the last addition
 * on the card, where a single weight off by one float can change a decision at the edge. */
export const zoomWeights = () => {
  if (weights) return weights
  const values = new Float32Array(ZOOM_WORDS)
  const h = 0.25 / BINS
  for (let j = 0; j < BINS; j++) {
    const centre = (j + 0.5) / BINS
    const farLeft = grid(centre - 2 * h), left = grid(centre - h)
    const mid = grid(centre)
    const right = grid(centre + h), farRight = grid(centre + 2 * h)
    for (let k = 0; k < 8; k++) {
      const at = 6 * (8 * j + k)
      const a = mid[k]!, near = right[k]! - left[k]!, far = farRight[k]! - farLeft[k]!
      const b = (8 * near - far) / (12 * h)
      values[at] = a
      values[at + 1] = a - values[at]!
      values[at + 2] = b
      values[at + 3] = b - values[at + 2]!
      values[at + 4] = (16 * (right[k]! + left[k]!) - 30 * a - farLeft[k]! - farRight[k]!) / (24 * h * h)
      values[at + 5] = (far - 2 * near) / (12 * h * h * h)
    }
  }
  weights = values
  return values
}
