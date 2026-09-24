import { groupFrameVectors, type FrameVectorGroups } from './vector-frame-groups.ts'
import type { MotionCell, MotionGrid } from './regional-types.ts'
import type { AnalysisFrame } from './types.ts'

export type VectorBorderScore = {
  compared: number
  candidateVisible: number
  candidate: { mae: number; mse: number }
  reference: { mae: number; mse: number }
}
export type VectorBorderCorrection = {
  cell: number
  motionId: number
  original: { dx: number; dy: number }
  replacement: { dx: number; dy: number }
  footprint: VectorBorderScore
  context: VectorBorderScore
  /** Observed-only low-pass evidence, used only after raw relative/context gates pass. */
  filterRadius?: 2
  rawFootprint?: VectorBorderScore
  rawContext?: VectorBorderScore
}

type Motion = { dx: number; dy: number }
type Bounds = { left: number; top: number; right: number; bottom: number }
type Raster = { width: number; height: number; data: Uint8Array | Float32Array }

function interior(cell: MotionCell, width: number, height: number, margin: number): boolean {
  return cell.coherent && [0, 1].every(t => cell.x + t * cell.dx! >= margin && cell.y + t * cell.dy! >= margin
    && cell.x + cell.width + t * cell.dx! <= width - margin
    && cell.y + cell.height + t * cell.dy! <= height - margin)
}

function components(cells: number[], grid: MotionGrid): number[][] {
  const unseen = new Set(cells), result: number[][] = []
  for (const seed of cells) {
    if (!unseen.delete(seed)) continue
    const component = [seed]
    for (let cursor = 0; cursor < component.length; cursor++) {
      const x = component[cursor] % grid.columns, y = Math.floor(component[cursor] / grid.columns)
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        if (x + i < 0 || x + i >= grid.columns || y + j < 0 || y + j >= grid.rows) continue
        const next = (y + j) * grid.columns + x + i
        if (unseen.delete(next)) component.push(next)
      }
    }
    result.push(component)
  }
  return result
}

function lowpass(frame: AnalysisFrame): Raster {
  const { width, height, data } = frame, kernel = [1, 4, 6, 4, 1]
  const horizontal = new Float32Array(data.length), filtered = new Float32Array(data.length)
  for (let y = 0; y < height; y++) for (let x = 2; x < width - 2; x++) for (let c = 0; c < 3; c++) {
    const p = (y * width + x) * 3 + c
    for (let k = 0; k < 5; k++) horizontal[p] += data[p + (k - 2) * 3] * kernel[k] / 16
  }
  for (let y = 2; y < height - 2; y++) for (let x = 2; x < width - 2; x++) for (let c = 0; c < 3; c++) {
    const p = (y * width + x) * 3 + c
    for (let k = 0; k < 5; k++) filtered[p] += horizontal[p + (k - 2) * width * 3] * kernel[k] / 16
  }
  return { width, height, data: filtered }
}

function compare(a: Raster, b: Raster, bounds: Bounds, candidate: Motion, reference: Motion, margin = 0): VectorBorderScore {
  const { width, height } = a
  const visible = (x: number, y: number, motion: Motion) => x + motion.dx >= margin && x + motion.dx <= width - margin - 1
    && y + motion.dy >= margin && y + motion.dy <= height - margin - 1
  const sample = (x: number, y: number, c: number) => {
    const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1)
    const fx = x - x0, fy = y - y0
    return (b.data[(y0 * width + x0) * 3 + c] * (1 - fx) + b.data[(y0 * width + x1) * 3 + c] * fx) * (1 - fy)
      + (b.data[(y1 * width + x0) * 3 + c] * (1 - fx) + b.data[(y1 * width + x1) * 3 + c] * fx) * fy
  }
  let compared = 0, candidateVisible = 0, originalAbs = 0, originalSquare = 0, referenceAbs = 0, referenceSquare = 0
  for (let y = Math.max(margin, bounds.top); y < Math.min(height - margin, bounds.bottom); y++) {
    for (let x = Math.max(margin, bounds.left); x < Math.min(width - margin, bounds.right); x++) {
      if (!visible(x, y, candidate)) continue
      candidateVisible++
      if (!visible(x, y, reference)) continue
      compared++
      for (let c = 0; c < 3; c++) {
        const value = a.data[(y * width + x) * 3 + c]
        const originalError = value - sample(x + candidate.dx, y + candidate.dy, c)
        const referenceError = value - sample(x + reference.dx, y + reference.dy, c)
        originalAbs += Math.abs(originalError); originalSquare += originalError * originalError
        referenceAbs += Math.abs(referenceError); referenceSquare += referenceError * referenceError
      }
    }
  }
  const denominator = compared * 3 || 1
  return { compared, candidateVisible,
    candidate: { mae: originalAbs / denominator, mse: originalSquare / denominator },
    reference: { mae: referenceAbs / denominator, mse: referenceSquare / denominator } }
}

const improves = (score: VectorBorderScore) => score.candidate.mae - score.reference.mae >= .5
  && score.reference.mae <= score.candidate.mae * .5 && score.reference.mse <= score.candidate.mse * .5
const wins = (score: VectorBorderScore, minimum: number, maximumError: number) => score.compared >= minimum
  && score.reference.mae <= maximumError && improves(score)

function preservesPartition(before: FrameVectorGroups, after: FrameVectorGroups, corrected: Set<number>): boolean {
  const a = before.frames[0].labels, b = after.frames[0].labels
  const forward = new Map<number, number>(), backward = new Map<number, number>()
  for (const [index, old] of a.entries()) {
    const next = b[index]
    if (corrected.has(index)) { if (next !== 0) return false; continue }
    if (old < 0 || next < 0) { if (old !== next) return false; continue }
    if (old === 0 && next !== 0 || forward.has(old) && forward.get(old) !== next
      || backward.has(next) && backward.get(next) !== old) return false
    forward.set(old, next); backward.set(next, old)
  }
  return true
}

/**
 * Check border-only components against a well-supported interior motion.
 * Only genuinely observed pixels may overturn a candidate. Raw flow, the input
 * grid and coverage/confidence stay intact; explicit corrections describe the
 * derived grid. This is motion refinement, not a layer-ownership measurement.
 */
export function refineVectorBorders(a: AnalysisFrame, b: AnalysisFrame, grid: MotionGrid): {
  grid: MotionGrid; corrections: VectorBorderCorrection[]
} {
  const { width, height } = a
  if (![width, height].every(Number.isSafeInteger) || width < 1 || height < 1
    || b.width !== width || b.height !== height || a.data.length !== width * height * 3 || b.data.length !== a.data.length) {
    throw new RangeError('Border refinement requires matching analysis frames')
  }
  const sequence = (candidateGrid: MotionGrid) => ({ width, height, frameCount: 2,
    pairs: [{ frame: 0, flow: { width, height }, grids: [candidateGrid] }] })
  const coarseOptions = { splitSubtleMotion: false, splitDistantRegions: false }
  const grouped = groupFrameVectors(sequence(grid), coarseOptions)
  const output = { ...grid, cells: grid.cells.map(cell => ({ ...cell })) }, corrections: VectorBorderCorrection[] = []
  const groups = grouped.frames[0].observations, dominant = groups[0], margin = grid.cellSize * 2
  if (!dominant || dominant.cells.filter(index => interior(grid.cells[index], width, height, margin)).length < 12) {
    return { grid: output, corrections }
  }
  const reference = { dx: dominant.dx, dy: dominant.dy }
  let filtered: [Raster, Raster] | undefined
  for (const group of groups.slice(1)) for (const component of components(group.cells, grid)) {
    // A distant actor can share an edge error's velocity without supporting that
    // edge patch. Connectivity only determines eligibility; pixels decide the fit.
    if (component.some(index => interior(grid.cells[index], width, height, margin))) continue
    for (const index of component) {
      const cell = grid.cells[index]
      // An interior cell is never changed just because its small group is weak.
      if ([0, 1].every(t => cell.x + t * cell.dx! >= margin && cell.y + t * cell.dy! >= margin
        && cell.x + cell.width + t * cell.dx! <= width - margin && cell.y + cell.height + t * cell.dy! <= height - margin)) continue
      const original = { dx: cell.dx!, dy: cell.dy! }
      const bounds = { left: cell.x, top: cell.y, right: cell.x + cell.width, bottom: cell.y + cell.height }
      let footprint = compare(a, b, bounds, original, reference)
      // A model must not improve its score by moving the distinguishing pixels
      // offscreen. This matters for a genuinely entering foreground object.
      if (footprint.compared !== footprint.candidateVisible || footprint.compared < 8 || !improves(footprint)) continue
      const radius = Math.ceil(grid.cellSize * 1.5), cx = cell.x + cell.width / 2, cy = cell.y + cell.height / 2
      const contextBounds = { left: Math.floor(cx - radius), top: Math.floor(cy - radius),
        right: Math.ceil(cx + radius), bottom: Math.ceil(cy + radius) }
      let context = compare(a, b, contextBounds, original, reference)
      if (!wins(context, 32, 8)) continue
      const evidence: Pick<VectorBorderCorrection, 'filterRadius' | 'rawFootprint' | 'rawContext'> = {}
      if (!wins(footprint, 8, 4)) {
        // Sharp resampled outlines can fail raw absolute error despite decisive
        // raw relative/context evidence. Test a fixed descriptor, without padded
        // taps or uint8 rounding, and keep both support counts visible in the trace.
        filtered ??= [lowpass(a), lowpass(b)]
        Object.assign(evidence, { filterRadius: 2, rawFootprint: footprint, rawContext: context })
        footprint = compare(filtered[0], filtered[1], bounds, original, reference, 2)
        context = compare(filtered[0], filtered[1], contextBounds, original, reference, 2)
        if (footprint.compared !== footprint.candidateVisible || !wins(footprint, 8, 4) || !wins(context, 32, 8)) continue
      }
      output.cells[index] = { ...cell, ...reference }
      corrections.push({ cell: index, motionId: group.motionId, original, replacement: { ...reference }, footprint, context, ...evidence })
    }
  }
  if (corrections.length) {
    // Greedy velocity pooling can regroup untouched weak remnants when their
    // border witnesses move. Accept a batch only when no other partition changes,
    // both before and after the approved subtle-motion/proximity refinements.
    const changed = new Set(corrections.map(correction => correction.cell))
    if (!preservesPartition(grouped, groupFrameVectors(sequence(output), coarseOptions), changed)
      || !preservesPartition(groupFrameVectors(sequence(grid)), groupFrameVectors(sequence(output)), changed)) {
      for (const correction of corrections) output.cells[correction.cell] = { ...grid.cells[correction.cell] }
      return { grid: output, corrections: [] }
    }
  }
  return { grid: output, corrections }
}
