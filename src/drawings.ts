import type { Box } from './types.ts'

/** One drawing in layer-local coordinates. Visibility is separate from artwork identity. */
export type DrawingSample = { frame: number; box: Box; rgba: Uint16Array }

/** Evidence for or against reusing a held drawing; no image is averaged. */
export type DrawingComparison = { same: boolean; compared: number; changed: number; maskDisagreement: number; meanError: number }

/** Test an aligned drawing against its run's first exposure, not the preceding frame.
 * A single ambiguous or clipped sample is never used to prove a held run.
 */
export const compareDrawings = (a: DrawingSample, b: DrawingSample, tolerance = 12): DrawingComparison => {
  if (!(tolerance > 0 && Number.isFinite(tolerance))) throw new Error('Positive color tolerance required')
  const left = Math.max(a.box[0], b.box[0]), top = Math.max(a.box[1], b.box[1])
  const right = Math.min(a.box[0] + a.box[2], b.box[0] + b.box[2])
  const bottom = Math.min(a.box[1] + a.box[3], b.box[1] + b.box[3])
  let compared = 0, changed = 0, error = 0
  let countA = 0, countB = 0
  for (let i = 3; i < a.rgba.length; i += 4) if (a.rgba[i]) countA++
  for (let i = 3; i < b.rgba.length; i += 4) if (b.rgba[i]) countB++
  for (let y = top; y < bottom; y++) for (let x = left; x < right; x++) {
    const pa = ((y - a.box[1]) * a.box[2] + x - a.box[0]) * 4
    const pb = ((y - b.box[1]) * b.box[2] + x - b.box[0]) * 4
    const aa = a.rgba[pa + 3] > 0, ab = b.rgba[pb + 3] > 0
    if (!aa || !ab) continue
    compared++
    let difference = 0
    for (let c = 0; c < 3; c++) difference = Math.max(difference, Math.abs(a.rgba[pa + c] - b.rgba[pb + c]) / 257)
    error += difference
    if (difference > tolerance) changed++
  }
  // A newly revealed limb is not a duplicate merely because the old overlap agrees.
  const disagreement = countA + countB - 2 * compared
  const maskDisagreement = disagreement / Math.max(1, countA + countB - compared)
  return {
    same: compared >= 16 && compared === countA && compared === countB && changed === 0,
    compared, changed, maskDisagreement, meanError: compared ? error / compared : Infinity,
  }
}
