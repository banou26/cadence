/** Pool held silhouettes using fitted integer translations and one unresampled RGB source. */
import { createHash } from 'node:crypto'
import { cv, type Raster, raster, crop, mapImage, binary } from './wasm.ts'
import { type Entry } from './extract.ts'
import { type Placement } from './layer_files.ts'
import { type Move, roundEven } from './playground.ts'
import { requireValue } from './io.ts'

/** Original BGR samples. The returned states retain their source's element type. */
export type Original = Raster<Uint8Array | Uint16Array>
/** Integer-fit evidence in squared 0..255 colour codes and visible alpha pixels. */
export interface Fit { mse: number; visible: number; competing_mse_margin: number | null }
/** Evidence that a pooled silhouette still depicts the original drawing. */
export interface Identity { visible: number; wrong: number; mean_error: number }
/** A whole-run refusal with enough detail to split or inspect the input. */
export class GeometryRefusal extends Error {
  constructor(public reason: string, public details: Record<string, unknown> = {}) { super(reason); this.name = 'GeometryRefusal' }
}
/** Accepted single-source states, placements and explicit refusals; membership is never merged. */
export interface GeometryResult {
  states: [Original, Raster<Uint8Array>][]; placements: Placement[];
  diagnostics: GeometryDiagnostic[]; refusals: { run: number[]; attempts: HomeFailure[] }[]
}
/** Why a proposed original could not supply one complete held drawing. */
export interface HomeFailure { home: number; reason: string; [detail: string]: unknown }
/** Successful source choice, convergence history and per-frame identity evidence. */
export interface GeometryDiagnostic {
  run: number[]; home: number; source_origin: Move; rounds: number; alpha_pixels: number;
  fits: Record<number, Fit>; identity: Record<number, Identity>; rejected_homes: HomeFailure[]
}
/** Limits for integer search, visible support and acceptable drawing changes. */
export interface GeometryOptions {
  search?: number; maxRounds?: number; shows?: number; maxWrong?: number;
  maxWrongFraction?: number | null; ambiguityCodes?: number; minimumVisibleFraction?: number; maxHomes?: number
}
type Box = [number, number, number, number]
const visible = (frame: Raster, shape: Raster, x: number, y: number): Box | null => {
  const box: Box = [Math.max(0, x), Math.max(0, y), Math.min(frame.cols, x + shape.cols), Math.min(frame.rows, y + shape.rows)]
  return box[2] > box[0] && box[3] > box[1] ? box : null
}
const area = (mask: Raster<Uint8Array>) => mask.data.reduce((sum, v) => sum + v, 0)
const correlation = (image: Raster<Float32Array>, template: Raster<Float32Array>) => binary(image, template, (a, b, dst) => cv.matchTemplate(a, b, dst, cv.TM_CCORR)) as Raster<Float32Array>

/** Fit masked integer SSD, normalize by visible support, and refuse indistinguishable contenders. */
export function integerFit(frame: Original, rgb: Original, alpha: Raster<Uint8Array>, x: number, y: number,
  { search = 10, ambiguityCodes = .05, minimumVisibleFraction = .2 }: Pick<GeometryOptions, 'search' | 'ambiguityCodes' | 'minimumVisibleFraction'> = {}): { x: number; y: number; fit: Fit } {
  requireValue(Number.isSafeInteger(search) && search >= 0 && Number.isSafeInteger(x) && Number.isSafeInteger(y), 'Integer placement and nonnegative search required')
  requireValue(Number.isFinite(ambiguityCodes) && ambiguityCodes >= 0 && minimumVisibleFraction > 0 && minimumVisibleFraction <= 1, 'Invalid fit visibility or ambiguity threshold')
  requireValue(frame.channels === 3 && rgb.channels === 3 && frame.data.constructor === rgb.data.constructor && (frame.data instanceof Uint8Array || frame.data instanceof Uint16Array) && frame.data.length === frame.rows * frame.cols * 3 && rgb.data.length === rgb.rows * rgb.cols * 3, 'Matching uint8/uint16 BGR images required')
  requireValue(alpha.channels === 1 && alpha.rows === rgb.rows && alpha.cols === rgb.cols && alpha.data instanceof Uint8Array && alpha.data.length === alpha.rows * alpha.cols && alpha.data.every(v => v === 0 || v === 1), 'Template-sized binary alpha required')
  const count = area(alpha)
  if (!count) throw new GeometryRefusal('empty alpha')
  const left = x - search, top = y - search, scale = frame.data instanceof Uint16Array ? 257 : 1
  const roi = raster(alpha.rows + search * 2, alpha.cols + search * 2, 3, Float32Array), valid = raster(roi.rows, roi.cols, 1, Float32Array)
  const box = visible(frame, roi, left, top)
  if (!box) throw new GeometryRefusal('no visible search window')
  for (let py = box[1]; py < box[3]; py++) for (let px = box[0]; px < box[2]; px++) {
    const target = (py - top) * roi.cols + px - left, source = py * frame.cols + px
    valid.data[target] = 1
    for (let c = 0; c < 3; c++) roi.data[target * 3 + c] = frame.data[source * 3 + c] / scale
  }
  const template = mapImage(rgb, Float32Array, v => v / scale), mask = mapImage(alpha, Float32Array)
  const three = raster(alpha.rows, alpha.cols, 3, Float32Array), squares = raster(alpha.rows, alpha.cols, 1, Float32Array)
  for (let p = 0; p < mask.data.length; p++) {
    three.data.fill(mask.data[p], p * 3, p * 3 + 3)
    let sum = 0
    for (let c = 0; c < 3; c++) sum = Math.fround(sum + Math.fround(template.data[p * 3 + c] ** 2))
    squares.data[p] = sum * mask.data[p]
  }
  const counts = correlation(valid, mask), f2 = correlation(mapImage(roi, Float32Array, v => v * v), three)
  const cross = correlation(roi, mapImage(template, Float32Array, (v, i) => v * three.data[i])), s2 = correlation(valid, squares)
  const costs = new Float64Array(counts.data.length), minimumCount = Math.max(1, Math.ceil(count * minimumVisibleFraction))
  let uncertainty = 0
  for (let i = 0; i < costs.length; i++) {
    costs[i] = counts.data[i] < minimumCount ? Infinity : Math.max(Math.fround(Math.fround(f2.data[i] - Math.fround(2 * cross.data[i])) + s2.data[i]), 0) / (3 * Math.max(counts.data[i], 1))
    if (Number.isFinite(costs[i])) uncertainty = Math.max(uncertainty, 64 * 2 ** -23 * (Math.abs(f2.data[i]) + 2 * Math.abs(cross.data[i]) + Math.abs(s2.data[i])) / (3 * Math.max(counts.data[i], 1)))
  }
  const order = Array.from(costs.keys()).sort((a, b) => costs[a] - costs[b]), band = costs[order[0]] + 2 * uncertainty
  if (!Number.isFinite(costs[order[0]])) throw new GeometryRefusal('insufficient visible alpha')
  // Recheck every numerically plausible winner in double precision. A fixed
  // top-k can miss the true winner after float32 correlation cancellation.
  const direct: { mse: number; x: number; y: number; visible: number }[] = []
  for (const offset of order) {
    if (!Number.isFinite(costs[offset]) || costs[offset] > band && offset !== order[0] && offset !== order[1]) continue
    const px = left + offset % counts.cols, py = top + Math.floor(offset / counts.cols), overlap = visible(frame, alpha, px, py)
    if (!overlap) continue
    let sum = 0, samples = 0
    for (let y = overlap[1]; y < overlap[3]; y++) for (let x = overlap[0]; x < overlap[2]; x++) {
      const p = (y - py) * alpha.cols + x - px
      if (!alpha.data[p]) continue
      samples++
      for (let c = 0; c < 3; c++) sum += ((frame.data[(y * frame.cols + x) * 3 + c] - rgb.data[p * 3 + c]) / scale) ** 2
    }
    if (samples) direct.push({ mse: sum / (3 * samples), x: px, y: py, visible: samples })
  }
  direct.sort((a, b) => a.mse - b.mse || a.y - b.y || a.x - b.x)
  if (!direct.length) throw new GeometryRefusal('insufficient visible alpha')
  const best = direct[0], margin = direct.length > 1 ? direct[1].mse - best.mse : Infinity
  if (margin <= ambiguityCodes ** 2) throw new GeometryRefusal('ambiguous integer placement', { best_mse: best.mse, competing_mse: direct[1].mse, margin })
  return { x: best.x, y: best.y, fit: { mse: best.mse, visible: best.visible, competing_mse_margin: margin } }
}

/** Transfer raw masks into one RGB source using fitted seats; refuse any unsupported source pixel. */
export function poolInSource(entries: Entry[], placements: Map<number, Move>, sourceOrigin: Move, sourceShape: [number, number]): { origin: Move; alpha: Raster<Uint8Array> } {
  requireValue(sourceOrigin.every(Number.isSafeInteger) && sourceShape.every(v => Number.isSafeInteger(v) && v > 0), 'Integer source origin and positive source shape required')
  const xs: number[] = [], ys: number[] = []
  let missing = 0
  for (const entry of entries) {
    const seat = placements.get(entry.frame)
    requireValue(seat && seat.every(Number.isSafeInteger), 'Every pooled entry requires an integer fitted placement')
    for (let y = 0; y < entry.height; y++) for (let x = 0; x < entry.width; x++) if (entry.mask.data[y * entry.width + x]) {
      const px = x + entry.x - seat[0] + sourceOrigin[0], py = y + entry.y - seat[1] + sourceOrigin[1]
      xs.push(px); ys.push(py)
      if (px < 0 || py < 0 || px >= sourceShape[1] || py >= sourceShape[0]) missing++
    }
  }
  if (!xs.length) throw new GeometryRefusal('empty pooled silhouette')
  if (missing) throw new GeometryRefusal('source does not contain pooled silhouette', { missing_pixels: missing })
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
  xs.forEach((x, i) => { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, ys[i]); y1 = Math.max(y1, ys[i]) })
  const alpha = raster(y1 - y0 + 1, x1 - x0 + 1, 1, Uint8Array)
  xs.forEach((x, i) => { alpha.data[(ys[i] - y0) * alpha.cols + x - x0] = 1 })
  return { origin: [x0, y0], alpha }
}

const identity = (frame: Original, rgb: Original, alpha: Raster<Uint8Array>, x: number, y: number, shows: number): Identity => {
  const box = visible(frame, alpha, x, y)
  if (!box) throw new GeometryRefusal('no visible drawing')
  const scale = frame.data instanceof Uint16Array ? 257 : 1
  let count = 0, wrong = 0, sum = 0
  for (let py = box[1]; py < box[3]; py++) for (let px = box[0]; px < box[2]; px++) {
    const p = (py - y) * alpha.cols + px - x
    if (!alpha.data[p]) continue
    count++
    let worst = 0
    for (let c = 0; c < 3; c++) { const gap = Math.fround(Math.abs(frame.data[(py * frame.cols + px) * 3 + c] - rgb.data[p * 3 + c]) / scale); sum += gap; worst = Math.max(worst, gap) }
    if (worst > shows) wrong++
  }
  return { visible: count, wrong, mean_error: sum / (3 * count) }
}

/** Return one rectangular original crop per accepted run, or explicit whole-run refusals. */
export function statesInFittedCoordinates(frames: Original[], entries: Entry[], runs: number[][], spots: Move[], options: GeometryOptions = {}): GeometryResult {
  const { search = 10, maxRounds = 5, shows = 30, maxWrong = 1200, maxWrongFraction = .01, ambiguityCodes = .05, minimumVisibleFraction = .2, maxHomes = 5 } = options
  requireValue(frames.length > 0 && frames.every(f => f.channels === 3 && f.rows === frames[0].rows && f.cols === frames[0].cols && f.data.constructor === frames[0].data.constructor && (f.data instanceof Uint8Array || f.data instanceof Uint16Array) && f.data.length === f.rows * f.cols * 3), 'Matching uint8/uint16 BGR originals required')
  requireValue(spots.length === frames.length && spots.every(p => p.length === 2 && p.every(Number.isFinite)), 'One finite camera position per original required')
  requireValue([search, maxRounds, maxHomes, maxWrong].every(Number.isSafeInteger) && search >= 0 && maxRounds >= 1 && maxHomes >= 1 && maxWrong >= 0 && Number.isFinite(shows) && shows >= 0 && ambiguityCodes >= 0 && Number.isFinite(ambiguityCodes), 'Invalid search, iteration or identity budget')
  requireValue((maxWrongFraction === null || maxWrongFraction >= 0 && maxWrongFraction <= 1) && minimumVisibleFraction > 0 && minimumVisibleFraction <= 1, 'Invalid identity or visibility fraction')
  const at = new Map<number, Entry>()
  for (const e of entries) {
    requireValue([e.frame, e.x, e.y, e.width, e.height].every(Number.isSafeInteger) && !at.has(e.frame) && e.frame >= 0 && e.frame < frames.length && e.x >= 0 && e.y >= 0 && e.width > 0 && e.height > 0 && e.x + e.width <= frames[0].cols && e.y + e.height <= frames[0].rows && e.mask.rows === e.height && e.mask.cols === e.width && e.mask.channels === 1 && e.mask.data instanceof Uint8Array && e.mask.data.length === e.width * e.height && e.mask.data.every(v => v === 0 || v === 1) && e.mask.data.some(Boolean), 'Unique nonempty binary entries inside originals required')
    at.set(e.frame, e)
  }
  const flattened = runs.flat()
  requireValue(runs.every(run => run.length > 0) && new Set(flattened).size === flattened.length && flattened.every(i => at.has(i)), 'Runs require unique frames with raw entries')
  const result: GeometryResult = { states: [], placements: [], diagnostics: [], refusals: [] }
  for (const run of runs) {
    const failures: HomeFailure[] = [], candidates = run.slice().sort((a, b) => area(at.get(b)!.mask) - area(at.get(a)!.mask) || a - b)
    let accepted = false
    for (const home of candidates.slice(0, maxHomes)) {
      try {
        const entry = at.get(home)!
        let origin: Move = [entry.x, entry.y], alpha: Raster<Uint8Array> = mapImage(entry.mask, Uint8Array), rgb: Original = frames[home]
        let placements = new Map<number, Move>(), fits: Record<number, Fit> = {}, rounds = 0, converged = false
        const visited = new Set<string>()
        for (; rounds < maxRounds; rounds++) {
          const [hx, hy] = origin
          rgb = crop(frames[home], hx, hy, alpha.cols, alpha.rows); placements = new Map(); fits = {}
          for (const index of run) {
            if (index === home) { placements.set(index, origin); fits[index] = { mse: 0, visible: area(alpha), competing_mse_margin: null }; continue }
            const fit = integerFit(frames[index], rgb, alpha, hx + roundEven(spots[home][0] - spots[index][0]), hy + roundEven(spots[home][1] - spots[index][1]), { search, ambiguityCodes, minimumVisibleFraction })
            placements.set(index, [fit.x, fit.y]); fits[index] = fit.fit
          }
          // Single-frame runs keep the exact raw crop, including unused margins.
          if (run.length === 1) { converged = true; break }
          const updated = poolInSource(run.map(i => at.get(i)!), placements, origin, [frames[0].rows, frames[0].cols])
          if (updated.origin[0] === origin[0] && updated.origin[1] === origin[1] && updated.alpha.rows === alpha.rows && updated.alpha.cols === alpha.cols && updated.alpha.data.every((v, i) => v === alpha.data[i])) { converged = true; break }
          const signature = JSON.stringify([updated.origin, updated.alpha.rows, updated.alpha.cols, [...placements.values()]]) + createHash('sha256').update(updated.alpha.data).digest('hex')
          if (visited.has(signature)) throw new GeometryRefusal('mask and placement cycle', { rounds: rounds + 1 })
          visited.add(signature); origin = updated.origin; alpha = updated.alpha
        }
        if (!converged) throw new GeometryRefusal('mask and placement did not converge', { rounds: maxRounds })
        const identities: Record<number, Identity> = {}
        for (const index of run) {
          const evidence = identity(frames[index], rgb, alpha, ...placements.get(index)!, shows)
          const budget = maxWrongFraction === null ? maxWrong : Math.min(maxWrong, Math.floor(evidence.visible * maxWrongFraction))
          if (evidence.wrong > budget) throw new GeometryRefusal('expanded alpha changes drawing', { frame: index, wrong: evidence.wrong, budget, visible: evidence.visible })
          identities[index] = evidence
        }
        const state = result.states.length
        result.states.push([rgb, alpha])
        for (const index of run) { const [x, y] = placements.get(index)!; result.placements.push({ frame: index, state, x, y, error: roundEven(identities[index].mean_error * 1000) / 1000 }) }
        result.diagnostics.push({ run: run.slice(), home, source_origin: origin, rounds: run.length === 1 ? 0 : rounds + 1, alpha_pixels: area(alpha), fits: run.length === 1 ? {} : fits, identity: run.length === 1 ? {} : identities, rejected_homes: failures })
        accepted = true; break
      } catch (error) {
        if (!(error instanceof GeometryRefusal)) throw error
        failures.push({ home, reason: error.reason, ...error.details })
      }
    }
    if (!accepted) result.refusals.push({ run: run.slice(), attempts: failures })
  }
  result.placements.sort((a, b) => a.frame - b.frame)
  return result
}
