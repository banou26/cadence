/** Extract one translating plate and held foreground drawings from a native shot. */
import { mkdirSync, writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { parseArgs } from 'node:util'
import { cv, ROOT, type Raster, raster, mapImage, unary, binary, crop, components, morphology, toMat, fromMat, writeImage, isMain } from './wasm.ts'
import { type Move, roundEven, minimum } from './playground.ts'
import { readShot, cameraPath, placesOf, buildPlate, refine, patchRim, cropToSeen, agreement, fillHoles, flatRegions,
  sampleMap, take, viewOf, toleranceOf, difference, bounds, typicalError, median } from './reconstruct.ts'
import { markMissing } from './plate_alpha.ts'
import { writeNpz, asNpy } from './numpy.ts'
import { type Scene, type Layer, type Placement } from './layer_files.ts'
import { RESULT_ROOT, validateResultDirectory } from './result_paths.ts'

/** Exclusive rectangle endpoints in source coordinates. */
export type Box = [number, number, number, number]
/** One connected drawing observation in one source frame. */
export interface Entry { frame: number; x: number; y: number; width: number; height: number; mask: Raster<Uint8Array> }
/** Accumulated covered pixels in plate coordinates. */
export interface Footprint { x: number; y: number; mask: Raster<Uint8Array> }
/** Close a binary mask with a square kernel and the requested number of iterations. */
export function closeMask(mask: Raster<Uint8Array>, size: number, iterations = 1): Raster<Uint8Array> {
  const kernel = raster(size, size, 1, Uint8Array); kernel.data.fill(1)
  return binary(mask, kernel, (src, ker, dst) => cv.morphologyEx(src, dst, cv.MORPH_CLOSE, ker, { x: -1, y: -1 }, iterations)) as Raster<Uint8Array>
}
/** Keep connected mask components with at least the requested pixel area. */
export function keepComponents(mask: Raster<Uint8Array>, minimumArea: number, connectivity: 4 | 8 = 8): Raster<Uint8Array> {
  const parts = components(mask, connectivity)
  return mapImage(parts.labels, Uint8Array, v => Number(v > 0 && parts.areas[v] >= minimumArea))
}
/** Find large disputed plate regions with at least twenty independent observations. */
export function contestedOf(seen: Raster<Int32Array>, agree: Raster<Int32Array>): Raster<Uint8Array> {
  const raw = mapImage(seen, Uint8Array, (v, i) => Number(v >= 20 && agree.data[i] / Math.max(v, 1) < .9))
  return fillHoles(keepComponents(closeMask(raw, 9, 3), 2000))
}
/** Tight nonzero mask bounds expanded by padding and clipped to the supplied frame shape. */
export function boxesOf(mask: Raster, pad: number, shape: [number, number] = [mask.rows, mask.cols]): Box | null {
  const box = bounds(mask)
  return box ? [Math.max(0, box[0] - pad), Math.max(0, box[1] - pad), Math.min(shape[1], box[2] + pad), Math.min(shape[0], box[3] + pad)] : null
}
/** Small-window colour disagreement with circular shifts, matching the native slack search. */
export function gapWithin(here: Raster, there: Raster, slack: number): Raster<Float32Array> {
  const out = raster(here.rows, here.cols, 1, Float32Array)
  for (let y = 0; y < here.rows; y++) for (let x = 0; x < here.cols; x++) {
    const i = y * here.cols + x; let best = Infinity
    for (let dy = -slack; dy <= slack; dy++) for (let dx = -slack; dx <= slack; dx++) {
      const j = ((y - dy + here.rows) % here.rows) * here.cols + (x - dx + here.cols) % here.cols
      let gap = 0
      for (let c = 0; c < 3; c++) gap = Math.max(gap, Math.abs(Math.fround(here.data[i * 3 + c] - there.data[j * 3 + c])))
      best = Math.min(best, gap)
    }
    out.data[i] = best / 257
  }
  return out
}
/** Resample another frame onto a target box and report both changed pixels and full coverage. */
export function changedBetween(frames: Raster[], spots: Move[], target: number, other: number, box: Box, here: Raster, allowHere: Raster): {
  changed: Raster<Uint8Array>; whole: Raster<Uint8Array>
} {
  const dx = spots[target][0] - spots[other][0], dy = spots[target][1] - spots[other][1]
  const [mx, my] = sampleMap([-dx, -dy], box[0], box[2], box[1], box[3]), { piece, whole } = take(frames[other], mx, my)
  const allow = toleranceOf(mapImage(piece, Float32Array, v => Math.max(v, 0))), gap = gapWithin(here, piece, 1)
  return { changed: mapImage(gap, Uint8Array, (v, i) => Number(!!whole.data[i] && v > Math.max(allow.data[i], allowHere.data[i]))), whole }
}
/** Compare a layer's box with another frame, excluding the slack search's wrapped margin. */
export function against(frames: Raster[], spots: Move[], index: number, other: number, box: Box): [number, number] {
  const frame = frames[index], [x0, y0, x1, y1] = box
  const gx0 = Math.max(0, x0 - 4), gy0 = Math.max(0, y0 - 4), gx1 = Math.min(frame.cols, x1 + 4), gy1 = Math.min(frame.rows, y1 + 4)
  const here = mapImage(crop(frame, gx0, gy0, gx1 - gx0, gy1 - gy0), Float32Array)
  const { changed, whole } = changedBetween(frames, spots, index, other, [gx0, gy0, gx1, gy1], here, toleranceOf(here))
  let moved = 0, covered = 0
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const i = (y - gy0) * here.cols + x - gx0; moved += changed.data[i]; covered += whole.data[i] }
  return [moved, covered / ((x1 - x0) * (y1 - y0))]
}
/** Give ink pixels the nearest region verdict using OpenCV's labeled distance transform. */
export function nearestVerdict(regions: Raster<Int32Array>, verdict: Uint8Array, unknown: Raster<Uint8Array>): Raster<Uint8Array> {
  using src = toMat(unknown), distance = new cv.Mat(), labels = new cv.Mat()
  cv.distanceTransformWithLabels(src, distance, labels, cv.DIST_L2, 3, cv.DIST_LABEL_PIXEL)
  let maximum = 0
  for (const v of labels.data32S) maximum = Math.max(maximum, v)
  const lookup = new Uint8Array(maximum + 1), data = labels.data32S
  for (let i = 0; i < data.length; i++) if (!unknown.data[i]) lookup[data[i]] = verdict[regions.data[i]]
  return mapImage(unknown, Uint8Array, (_, i) => lookup[data[i]])
}
/** Close a proposed foreground mask, fill enclosed regions and retain sizeable parts within its envelope. */
export function cleaned(mark: Raster<Uint8Array>, here: Raster<Uint8Array>): Raster<Uint8Array> {
  return mapImage(keepComponents(fillHoles(closeMask(mark, 5)), 400), Uint8Array, (v, i) => Number(!!v && !!here.data[i]))
}
/** Separate a frame into whole colour regions using outside evidence before disputed plate colour. */
export function splitFrame(frame: Raster, window: Raster, here: Raster<Uint8Array>, trusted: Raster<Uint8Array>): {
  mark: Raster<Uint8Array>; matches: Raster<Uint8Array>; raw: Raster<Uint8Array>
} {
  const tolerance = toleranceOf(window), matches = mapImage(difference(window, frame), Uint8Array, (v, i) => Number(v <= tolerance.data[i]))
  const { count, regions, lines } = flatRegions(frame), sizes = new Int32Array(count), inside = new Int32Array(count)
  const agreeIn = new Int32Array(count), agreeOut = new Int32Array(count)
  for (let i = 0; i < regions.data.length; i++) {
    const r = regions.data[i]; sizes[r]++; inside[r] += here.data[i]
    if (matches.data[i]) { if (!here.data[i]) agreeOut[r]++; else if (trusted.data[i]) agreeIn[r]++ }
  }
  const drawing = new Uint8Array(count)
  for (let r = 1; r < count; r++) {
    const outside = sizes[r] - inside[r], speaks = outside >= 300 && outside >= .25 * Math.max(sizes[r], 1)
    drawing[r] = Number(!(speaks ? agreeOut[r] / Math.max(outside, 1) >= .6 : agreeIn[r] / Math.max(inside[r], 1) >= .8))
  }
  const nearest = nearestVerdict(regions, drawing, lines)
  const raw = mapImage(nearest, Uint8Array, (v, i) => Number(!!here.data[i] && (!!v || !!lines.data[i] && !matches.data[i])))
  return { mark: cleaned(raw, here), matches, raw }
}
/** Recover matching local subsets connected to uncontested background; does not erase drawing masks. */
export function localBackgroundClear(frame: Raster, window: Raster, here: Raster<Uint8Array>): Raster<Uint8Array> {
  const allowance = toleranceOf(window), matches = mapImage(difference(window, frame), Uint8Array, (v, i) => Number(v <= allowance.data[i]))
  const { lines } = flatRegions(frame), parts = components(mapImage(matches, Uint8Array, (v, i) => Number(!!v && !lines.data[i])))
  const outside = new Int32Array(parts.count), anchored = new Uint8Array(parts.count)
  for (let i = 0; i < here.data.length; i++) if (!here.data[i]) outside[parts.labels.data[i]]++
  for (let r = 1; r < parts.count; r++) anchored[r] = Number(outside[r] >= 300 && outside[r] >= .25 * Math.max(parts.areas[r], 1))
  const nearest = nearestVerdict(parts.labels, anchored, lines)
  return mapImage(here, Uint8Array, (v, i) => Number(!!v && (!lines.data[i] && !!anchored[parts.labels.data[i]] || !!lines.data[i] && !!matches.data[i] && !!nearest.data[i])))
}
/** Project a plate-space mask into a source frame using the native threshold. */
export function maskView(mask: Raster<Uint8Array>, spot: Move, rows: number, cols: number): Raster<Uint8Array> {
  return mapImage(viewOf(mapImage(mask, Float32Array, v => v * 255), ...spot, rows, cols), Uint8Array, v => Number(v > 127))
}
/** Split each source and measure painted pixels that overlap independently recovered background. */
export function splitShot(frames: Raster[], spots: Move[], plate: Raster, contested: Raster<Uint8Array>, trusted: Raster<Uint8Array>, boxes: (Box | null)[], recovered: Raster<Uint8Array>): {
  marks: Raster<Uint8Array>[]; seenBy: Raster<Uint8Array>[]; drift: number
} {
  const marks: Raster<Uint8Array>[] = [], seenBy: Raster<Uint8Array>[] = []; let painted = 0, drift = 0
  frames.forEach((frame, i) => {
    if (!boxes[i]) { marks.push(raster(frame.rows, frame.cols, 1, Uint8Array)); seenBy.push(raster(frame.rows, frame.cols, 1, Uint8Array)); return }
    const here = maskView(contested, spots[i], frame.rows, frame.cols), near = maskView(trusted, spots[i], frame.rows, frame.cols)
    const result = splitFrame(frame, viewOf(plate, ...spots[i], frame.rows, frame.cols), here, near), back = maskView(recovered, spots[i], frame.rows, frame.cols)
    marks.push(result.mark); seenBy.push(result.raw)
    for (let p = 0; p < result.mark.data.length; p++) if (result.mark.data[p]) { painted++; if (back.data[p] && result.matches.data[p]) drift++ }
  })
  return { marks, seenBy, drift: drift / Math.max(painted, 1) }
}
/** Connected mask patches of at least 400 pixels, in OpenCV label order. */
export function patchesOf(mask: Raster<Uint8Array>): Omit<Entry, 'frame'>[] {
  using src = toMat(mask), labels = new cv.Mat(), stats = new cv.Mat(), centres = new cv.Mat()
  const count = cv.connectedComponentsWithStats(src, labels, stats, centres, 8), found: Omit<Entry, 'frame'>[] = []
  for (let r = 1; r < count; r++) {
    const s = r * stats.cols
    if (stats.data32S[s + cv.CC_STAT_AREA] < 400) continue
    const [x, y, width, height] = Array.from(stats.data32S.subarray(s, s + 4)), piece = raster(height, width, 1, Uint8Array)
    for (let py = 0; py < height; py++) for (let px = 0; px < width; px++) piece.data[py * width + px] = Number(labels.data32S[(py + y) * mask.cols + px + x] === r)
    found.push({ x, y, width, height, mask: piece })
  }
  return found
}
/** Test whether a source patch touches pixels already covered by this layer's footprint. */
export function covers(shape: Footprint, x: number, y: number, mask: Raster<Uint8Array>): boolean {
  const x0 = Math.max(shape.x, x), y0 = Math.max(shape.y, y), x1 = Math.min(shape.x + shape.mask.cols, x + mask.cols), y1 = Math.min(shape.y + shape.mask.rows, y + mask.rows)
  for (let py = y0; py < y1; py++) for (let px = x0; px < x1; px++) if (shape.mask.data[(py - shape.y) * shape.mask.cols + px - shape.x] && mask.data[(py - y) * mask.cols + px - x]) return true
  return false
}
/** Union a mask at an integer origin into another mask, clipping to the destination. */
export function paintMask(destination: Raster<Uint8Array>, source: Raster<Uint8Array>, x: number, y: number): void {
  for (let py = Math.max(0, y); py < Math.min(destination.rows, y + source.rows); py++) for (let px = Math.max(0, x); px < Math.min(destination.cols, x + source.cols); px++) {
    destination.data[py * destination.cols + px] |= source.data[(py - y) * source.cols + px - x]
  }
}
/** Grow a layer footprint to include another observation in plate coordinates. */
export function absorb(shape: Footprint, x: number, y: number, mask: Raster<Uint8Array>): Footprint {
  const left = Math.min(shape.x, x), top = Math.min(shape.y, y), right = Math.max(shape.x + shape.mask.cols, x + mask.cols), bottom = Math.max(shape.y + shape.mask.rows, y + mask.rows)
  const grown = raster(bottom - top, right - left, 1, Uint8Array)
  paintMask(grown, shape.mask, shape.x - left, shape.y - top); paintMask(grown, mask, x - left, y - top)
  return { x: left, y: top, mask: grown }
}
/** Group observed patches by actual overlap in plate coordinates, largest frame populations first. */
export function layersOf(marks: Raster<Uint8Array>[], spots: Move[]): Entry[][] {
  const lines: Entry[][] = [], shapes: Footprint[] = []
  marks.forEach((mask, frame) => {
    for (const patch of patchesOf(mask)) {
      const x = patch.x + roundEven(spots[frame][0]), y = patch.y + roundEven(spots[frame][1]), entry = { frame, ...patch }
      const number = shapes.findIndex(shape => covers(shape, x, y, patch.mask))
      if (number >= 0) { lines[number].push(entry); shapes[number] = absorb(shapes[number], x, y, patch.mask) }
      else { lines.push([entry]); shapes.push({ x, y, mask: mapImage(patch.mask, Uint8Array) }) }
    }
  })
  return lines.sort((a, b) => new Set(b.map(e => e.frame)).size - new Set(a.map(e => e.frame)).size)
}
/** Merge a layer's pieces into one tightly cropped entry per source frame. */
export function perFrame(line: Entry[], shape: [number, number]): Entry[] {
  const held = new Map<number, Raster<Uint8Array>>()
  for (const entry of line) {
    let mask = held.get(entry.frame)
    if (!mask) { mask = raster(...shape, 1, Uint8Array); held.set(entry.frame, mask) }
    paintMask(mask, entry.mask, entry.x, entry.y)
  }
  return [...held].sort(([a], [b]) => a - b).map(([frame, mask]) => {
    const [x, y, right, bottom] = bounds(mask)!
    return { frame, x, y, width: right - x, height: bottom - y, mask: crop(mask, x, y, right - x, bottom - y) as Raster<Uint8Array> }
  })
}
/** Clip an entry to the contested envelope visible in its frame. */
export function layerBox(entry: Entry, box: Box | null): Box | null {
  if (!box) return null
  const x = Math.max(entry.x, box[0]), y = Math.max(entry.y, box[1]), right = Math.min(entry.x + entry.width, box[2]), bottom = Math.min(entry.y + entry.height, box[3])
  return right > x && bottom > y ? [x, y, right, bottom] : null
}
/** A hold is supported only by near-complete coverage and fewer than fifty changed pixels. */
export function stillHeld(frames: Raster[], spots: Move[], index: number, other: number, box: Box): boolean {
  const [changed, covered] = against(frames, spots, index, other, box)
  return covered >= .999 && changed < 50
}
/** Initial hold runs measured against each run's first frame to prevent accumulated drift. */
export function inOrder(entries: Entry[], boxes: (Box | null)[], frames: Raster[], spots: Move[]): number[][] {
  const runs: number[][] = []; let anchor = 0
  entries.forEach((entry, position) => {
    const box = layerBox(entry, boxes[entry.frame])
    if (position > 0 && entries[position - 1].frame === entry.frame - 1 && box && stillHeld(frames, spots, entry.frame, anchor, box)) runs.at(-1)!.push(entry.frame)
    else { runs.push([entry.frame]); anchor = entry.frame }
  })
  return runs
}
/** Pool a held drawing in plate space, then clip its shared silhouette back into each source. */
export function unionOverHold(entries: Entry[], runs: number[][], spots: Move[], shape: [number, number]): Entry[] {
  const at = new Map(entries.map(e => [e.frame, e])), fresh: Entry[] = []
  for (const run of runs) {
    if (run.length === 1) { fresh.push(at.get(run[0])!); continue }
    let pooled: Footprint | undefined
    for (const frame of run) {
      const e = at.get(frame)!, x = e.x + roundEven(spots[frame][0]), y = e.y + roundEven(spots[frame][1])
      pooled = pooled ? absorb(pooled, x, y, e.mask) : { x, y, mask: mapImage(e.mask, Uint8Array) }
    }
    for (const frame of run) {
      const piece = raster(...shape, 1, Uint8Array)
      paintMask(piece, pooled!.mask, pooled!.x - roundEven(spots[frame][0]), pooled!.y - roundEven(spots[frame][1]))
      const box = bounds(piece)
      if (!box) fresh.push(at.get(frame)!)
      else { const [x, y, right, bottom] = box; fresh.push({ frame, x, y, width: right - x, height: bottom - y, mask: crop(piece, x, y, right - x, bottom - y) as Raster<Uint8Array> }) }
    }
  }
  return fresh.sort((a, b) => a.frame - b.frame)
}
/** Place a drawing by masked template matching and report mean foreground residual in 8-bit codes. */
export function fit(frame: Raster, state: Raster, alpha: Raster<Uint8Array>, x: number, y: number): [number, number, number] {
  const left = Math.max(0, x - 10), top = Math.max(0, y - 10), right = Math.min(frame.cols, x + state.cols + 10), bottom = Math.min(frame.rows, y + state.rows + 10)
  if (bottom - top < state.rows || right - left < state.cols || !alpha.data.some(Boolean)) return [x, y, Infinity]
  const mask = raster(alpha.rows, alpha.cols, 3, Float32Array)
  for (let i = 0; i < mask.data.length; i++) mask.data[i] = alpha.data[Math.floor(i / 3)] ? 1 : 0
  using src = toMat(mapImage(crop(frame, left, top, right - left, bottom - top), Float32Array)), template = toMat(mapImage(state, Float32Array)), weight = toMat(mask), result = new cv.Mat()
  cv.matchTemplate(src, template, result, cv.TM_SQDIFF, weight)
  const error = mapImage(fromMat(result), Float32Array, v => Number.isFinite(v) ? v : Infinity), at = minimum(error)
  const px = left + at.x, py = top + at.y
  if (px < 0 || py < 0 || px + state.cols > frame.cols || py + state.rows > frame.rows) return [px, py, Infinity]
  let sum = 0, count = 0
  for (let y = 0; y < state.rows; y++) for (let x = 0; x < state.cols; x++) if (alpha.data[y * state.cols + x]) {
    for (let c = 0; c < 3; c++) sum += Math.abs(frame.data[((py + y) * frame.cols + px + x) * 3 + c] - state.data[(y * state.cols + x) * 3 + c])
    count += 3
  }
  return [px, py, sum / count / 257]
}
/** Count visibly wrong foreground pixels; null denotes an unplaceable drawing. */
export function getsWrong(frames: Raster[], state: Raster, alpha: Raster<Uint8Array>, entry: Entry): number | null {
  const frame = frames[entry.frame], [x, y] = fit(frame, state, alpha, entry.x, entry.y)
  if (x < 0 || y < 0 || x + state.cols > frame.cols || y + state.rows > frame.rows) return null
  const gap = difference(crop(frame, x, y, state.cols, state.rows), state)
  return gap.data.reduce((sum, v, i) => sum + Number(v > 30 && !!alpha.data[i]), 0)
}
/** A state is usable only if placeable and no more than 1200 foreground pixels visibly differ. */
export function fits(wrong: number | null): boolean { return wrong !== null && wrong <= 1200 }
const area = (mask: Raster<Uint8Array>) => mask.data.reduce((a, b) => a + Number(!!b), 0)
function sampleIndices(values: number[], maximum: number): number[] {
  const count = Math.min(values.length, maximum)
  return Array.from({ length: count }, (_, i) => values[roundEven(count === 1 ? 0 : i * (values.length - 1) / (count - 1))])
}
/** Select a fully visible run member whose drawing best explains sampled members of the hold. */
export function homeOf(run: number[], at: Map<number, Entry>, frames: Raster[]): number {
  const areas = new Map(run.map(i => [i, area(at.get(i)!.mask)])), top = Math.max(...areas.values()), full = run.filter(i => areas.get(i)! >= .999 * top)
  if (run.length < 3 || full.length < 2) return run.reduce((a, b) => areas.get(b)! > areas.get(a)! ? b : a)
  const ask = sampleIndices(run, 8), candidates = [...new Set(sampleIndices(full, 5))]
  let best = candidates[0], bestScore = Infinity
  for (const home of candidates) {
    const e = at.get(home)!, state = crop(frames[home], e.x, e.y, e.width, e.height)
    const score = ask.filter(i => i !== home).reduce((sum, i) => sum + (getsWrong(frames, state, e.mask, at.get(i)!) ?? area(e.mask)), 0)
    if (score < bestScore || score === bestScore && home < best) { best = home; bestScore = score }
  }
  return best
}
/** Recursively split a proposed hold until its selected state fits every member. */
export function againstItsState(run: number[], entries: Entry[], spots: Move[], frames: Raster[]): number[][] {
  const pooled = unionOverHold(entries, [run], spots, [frames[0].rows, frames[0].cols]), at = new Map(pooled.map(e => [e.frame, e]))
  const home = homeOf(run, at, frames), e = at.get(home)!, state = crop(frames[home], e.x, e.y, e.width, e.height)
  let low = run.indexOf(home), high = low
  while (low > 0 && fits(getsWrong(frames, state, e.mask, at.get(run[low - 1])!))) low--
  while (high + 1 < run.length && fits(getsWrong(frames, state, e.mask, at.get(run[high + 1])!))) high++
  return [...(low ? againstItsState(run.slice(0, low), entries, spots, frames) : []), run.slice(low, high + 1), ...(high + 1 < run.length ? againstItsState(run.slice(high + 1), entries, spots, frames) : [])]
}
/** Derive final hold runs using both sequential comparisons and each run's own saved drawing. */
export function holdsOf(entries: Entry[], boxes: (Box | null)[], frames: Raster[], spots: Move[]): number[][] {
  return inOrder(entries, boxes, frames, spots).flatMap(run => run.length === 1 ? [run] : againstItsState(run, entries, spots, frames))
}
/** One colour image and silhouette for each saved drawing. */
export interface State { image: Raster; alpha: Raster<Uint8Array> }
/** Cut one state per hold and place it in every member, retaining a source cut for clipped states. */
export function statesOf(frames: Raster[], entries: Entry[], runs: number[][]): { states: State[]; placements: Placement[] } {
  const at = new Map(entries.map(e => [e.frame, e])), states: State[] = [], placements: Placement[] = []
  for (const run of runs) {
    const members = run.filter(i => at.has(i)); if (!members.length) continue
    const home = homeOf(members, at, frames), e = at.get(home)!, number = states.length
    states.push({ image: crop(frames[home], e.x, e.y, e.width, e.height), alpha: mapImage(e.mask, Uint8Array) })
    for (const index of members) {
      const own = at.get(index)!, frame = frames[index], [x, y, residual] = fit(frame, states[number].image, e.mask, own.x, own.y)
      if (x >= 0 && y >= 0 && x + e.width <= frame.cols && y + e.height <= frame.rows) placements.push({ frame: index, state: number, x, y, error: Math.round(residual * 1000) / 1000 })
      else { states.push({ image: crop(frame, own.x, own.y, own.width, own.height), alpha: mapImage(own.mask, Uint8Array) }); placements.push({ frame: index, state: states.length - 1, x: own.x, y: own.y, error: 0 }) }
    }
  }
  return { states, placements }
}
/** A layer's observations after pooling and its final held-drawing runs. */
export interface HeldLayer { entries: Entry[]; runs: number[][] }
/** Extract persistent layers and their holds from per-frame foreground masks. */
export function layersFrom(frames: Raster[], spots: Move[], marks: Raster<Uint8Array>[], boxes: (Box | null)[]): HeldLayer[] {
  const shape: [number, number] = [frames[0].rows, frames[0].cols], layers: HeldLayer[] = []
  for (const line of layersOf(marks, spots)) {
    const entries = perFrame(line, shape); if (entries.length < 3) continue
    const runs = holdsOf(entries, boxes, frames, spots)
    layers.push({ entries: unionOverHold(entries, runs, spots, shape), runs })
    console.log(`Layer ${layers.length}: ${entries.length} frames in ${runs.length} held drawings`)
  }
  return layers
}
/** Write a prefixed flat state roster without removing historical or unrelated results. */
export function writeOut(out: string, shot: string, frames: Raster[], spots: Move[], plate: Raster, layers: HeldLayer[], prefix = 'wasm-'): Scene {
  out = validateResultDirectory(out); mkdirSync(out, { recursive: true })
  writeImage(join(out, `${prefix}layer-0-plate.png`), plate)
  const everything: Layer[] = layers.map(({ entries, runs }, index) => {
    const { states, placements } = statesOf(frames, entries, runs)
    const files = states.map((state, number) => {
      const name = `${prefix}layer-${index + 1}-state-${String(number).padStart(3, '0')}.png`, rgba = raster(state.image.rows, state.image.cols, 4, Uint16Array)
      for (let i = 0; i < state.alpha.data.length; i++) { for (let c = 0; c < 3; c++) rgba.data[i * 4 + c] = state.image.data[i * 3 + c]; rgba.data[i * 4 + 3] = state.alpha.data[i] ? 65535 : 0 }
      writeImage(join(out, name), rgba); return name
    })
    return { layer: index + 1, states: states.length, files, placements }
  })
  const scene: Scene = { shot: basename(shot), frames: frames.length, size: [frames[0].cols, frames[0].rows], plate: { file: `${prefix}layer-0-plate.png`, at: spots.map(([x, y]) => [roundEven(x * 100) / 100, roundEven(y * 100) / 100]) }, layers: everything }
  writeFileSync(join(out, `${prefix}layers.json`), JSON.stringify(scene, null, 1) + '\n')
  return scene
}
/** Save raw background observation counts; columns never recomputed remain -1. */
export function writePlateEvidence(out: string, contested: Raster<Uint8Array>, filled: Raster<Int32Array> | undefined, recovered: Raster<Uint8Array>, spots: Move[], band: [number, number], prefix = 'wasm-'): void {
  const clear = raster(contested.rows, contested.cols, 1, Int32Array); clear.data.fill(-1)
  if (filled) for (let y = 0; y < clear.rows; y++) for (let x = band[0]; x < band[1]; x++) clear.data[y * clear.cols + x] = filled.data[y * clear.cols + x]
  writeNpz(join(out, `${prefix}plate-evidence.npz`), { contested: asNpy(contested, true), clear_seen: asNpy(clear), recovered: asNpy(recovered, true), spots: { shape: [spots.length, 2], dtype: '<f8', data: Float64Array.from(spots.flat()) } })
}
/** Run the extraction pipeline; reject shots whose single-plate disagreement exceeds 25 percent. */
export function runExtraction(shot = join(ROOT, 'work/shots/market-pan'), out = join(RESULT_ROOT, 'aligned'), maxFrames = Infinity): Scene | null {
  validateResultDirectory(out)
  const start = performance.now(), { frames } = readShot(shot, maxFrames)
  console.log(`${basename(shot)}: ${frames.length} frames of ${frames[0].cols} x ${frames[0].rows}`)
  let spots = placesOf(cameraPath(frames)); console.log(`Camera path: ${((performance.now() - start) / 1000).toFixed(1)}s`)
  let { plate, seen } = buildPlate(frames, spots); console.log('Initial plate complete')
  for (let i = 0; i < 2; i++) { spots = refine(frames, spots, plate); ({ plate, seen } = buildPlate(frames, spots)); console.log(`Refinement ${i + 1} complete`) }
  patchRim(frames, spots, plate, seen); ({ plate, seen, spots } = cropToSeen(plate, seen, spots))
  const counts = agreement(frames, spots, plate), contested = contestedOf(counts.seen, counts.agree), share = area(contested) / contested.data.length
  console.log(`Plate ${plate.cols} x ${plate.rows}: typical error ${median(typicalError(frames, spots, plate))}; contested ${(share * 100).toFixed(3)}%`)
  if (share > .25) { console.log('Single translating plate refused; no extraction written'); return null }
  const envelope = bounds(contested), band: [number, number] = envelope ? [envelope[0], envelope[2]] : [0, 0]
  const boxes = frames.map((frame, i) => boxesOf(maskView(contested, spots[i], frame.rows, frame.cols), 12))
  let trusted = mapImage(contested, Uint8Array, (v, i) => Number(!v || counts.seen.data[i] >= 20 && counts.agree.data[i] / Math.max(counts.seen.data[i], 1) < .9))
  let recovered = raster(contested.rows, contested.cols, 1, Uint8Array), firstClearSeen: Raster<Int32Array> | undefined, marks: Raster<Uint8Array>[] = []
  for (let round = 0; round < 2; round++) {
    const split = splitShot(frames, spots, plate, contested, trusted, boxes, recovered); marks = split.marks
    console.log(`Split ${round + 1}: ${(marks.reduce((n, m) => n + area(m) / m.data.length, 0) / marks.length * 100).toFixed(3)}% foreground, ${(split.drift * 100).toFixed(3)}% background drift`)
    if (round === 1) break
    const patch = buildPlate(frames, spots, { masks: split.seenBy.map(m => morphology(m, 3, true)), columns: band, shape: [plate.rows, plate.cols] })
    firstClearSeen = patch.seen
    recovered = mapImage(contested, Uint8Array, (v, i) => Number(!!v && patch.seen.data[i] >= 10))
    for (let i = 0; i < recovered.data.length; i++) if (recovered.data[i]) for (let c = 0; c < 3; c++) plate.data[i * 3 + c] = patch.plate.data[i * 3 + c]
    trusted = mapImage(trusted, Uint8Array, (v, i) => Number(!!v || !!recovered.data[i]))
  }
  const scene = writeOut(out, shot, frames, spots, plate, layersFrom(frames, spots, marks, boxes))
  writePlateEvidence(out, contested, firstClearSeen, recovered, spots, band); markMissing(out, 'wasm-')
  console.log(`Wrote ${join(out, 'wasm-layers.json')} in ${((performance.now() - start) / 1000).toFixed(1)}s`)
  return scene
}
if (isMain(import.meta.url)) {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: { out: { type: 'string' }, 'max-frames': { type: 'string' } } })
  runExtraction(positionals[0], values.out, Number(values['max-frames'] ?? Infinity))
}
