/** Rebuild held drawings from neighbouring frames using independently measured layer motion. */
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { cv, ROOT, type Raster, raster, readImage, writeImage, unary, binary, mapImage, crop,
  gaussian, smooth, shift, components, morphology, distanceTransform, toMat, isMain } from './wasm.ts'

/** Translation in source pixels, x followed by y. */
export type Move = [number, number]
const SHOT = join(ROOT, 'work/shots/s1-day-pan')
const OUT = join(ROOT, 'test/out/layers-market-pan/diagnostics')
const BLOCK = 120, MARGIN = 200, SPAN = 24, EDGE = 40
/** Source triples whose middle frame provides an observed reconstruction target. */
export const TRIPLES = [[2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13], [17, 18, 19]] as const

/** Read an unchanged 16-bit BGR source frame from the requested shot. */
export function read(index: number, shot = SHOT): Raster { return readImage(join(shot, `f${String(index).padStart(5, '0')}.png`)) }
/** Subpixel parabolic minimum; flat or concave samples have no correction. */
export function peakOffset(low: number, middle: number, high: number): number {
  const bend = low - 2 * middle + high
  return bend <= 0 ? 0 : .5 * (low - high) / bend
}
/** Squared-difference template matching, keeping the native float32 error surface. */
export function match(a: Raster, b: Raster): Raster<Float32Array> {
  return binary(a, b, (src, template, dst) => cv.matchTemplate(src, template, dst, cv.TM_SQDIFF)) as Raster<Float32Array>
}
/** Replicate image borders without changing the source's depth. */
export function pad(image: Raster, top: number, bottom: number, left: number, right: number): Raster {
  return unary(image, (src, dst) => cv.copyMakeBorder(src, dst, top, bottom, left, right, cv.BORDER_REPLICATE))
}
/** Coordinates and value of a single-channel image's minimum. */
export function minimum(image: Raster): { value: number; x: number; y: number } {
  using mat = toMat(image)
  const result = cv.minMaxLoc(mat)
  return { value: result.minVal, x: result.minLoc.x, y: result.minLoc.y }
}
/** Vertical whole-image motion, measured coarse to fine for fast pans. */
export function coarseMotion(a: Raster, b: Raster, levels = 4, span = 16): number {
  const ta = [a], tb = [b]
  for (let i = 1; i < levels; i++) {
    ta.push(unary(ta[i - 1], (src, dst) => cv.pyrDown(src, dst)))
    tb.push(unary(tb[i - 1], (src, dst) => cv.pyrDown(src, dst)))
  }
  let dy = 0
  for (let level = levels - 1; level >= 0; level--) {
    dy *= 2
    const error = match(pad(shift(ta[level], 0, dy), span, span, 0, 0), tb[level])
    const { value, y } = minimum(error)
    dy += span - y
    if (y > 0 && y < error.rows - 1) dy -= peakOffset(error.data[y - 1], value, error.data[y + 1])
  }
  return dy
}
/** Round halfway values to the nearest even integer, matching Python and NumPy. */
export function roundEven(value: number): number {
  const lower = Math.floor(value), fraction = value - lower
  return fraction === .5 ? lower + (lower % 2 === 0 ? 0 : 1) : Math.round(value)
}
/** Textured block translations around a measured dominant vertical motion. */
export function blockMotions(a: Raster, b: Raster, seed: number): Move[] {
  const padded = pad(a, MARGIN, MARGIN, MARGIN, MARGIN), centre = roundEven(seed), found: Move[] = []
  for (let y = 0; y <= a.rows - BLOCK; y += BLOCK) for (let x = 0; x <= a.cols - BLOCK; x += BLOCK) {
    const block = crop(b, x, y, BLOCK, BLOCK)
    let sum = 0, square = 0
    for (const v of block.data) sum += v
    const mean = sum / block.data.length
    for (const v of block.data) square += (v - mean) ** 2
    if (Math.sqrt(square / block.data.length) / 257 < 4) continue
    const window = crop(padded, x + MARGIN - SPAN, y + MARGIN - centre - SPAN, BLOCK + 2 * SPAN, BLOCK + 2 * SPAN)
    const error = match(window, block), at = minimum(error), i = at.y * error.cols + at.x
    let dx = SPAN - at.x, dy = centre + SPAN - at.y
    if (at.x > 0 && at.x < error.cols - 1) dx -= peakOffset(error.data[i - 1], at.value, error.data[i + 1])
    if (at.y > 0 && at.y < error.rows - 1) dy -= peakOffset(error.data[i - error.cols], at.value, error.data[i + error.cols])
    found.push([dx, dy])
  }
  return found
}
function meanMove(group: Move[]): Move {
  return [group.reduce((sum, m) => sum + m[0], 0) / group.length, group.reduce((sum, m) => sum + m[1], 0) / group.length]
}
/** Cluster block translations into up to three motions with at least ten supporters each. */
export function layerMotions(a: Raster, b: Raster, seed: number, most = 3): Move[] {
  const groups: Move[][] = []
  for (const motion of blockMotions(a, b, seed)) {
    const group = groups.find(g => { const c = meanMove(g); return Math.abs(c[0] - motion[0]) <= .6 && Math.abs(c[1] - motion[1]) <= .6 })
    if (group) group.push(motion); else groups.push([motion])
  }
  const kept: Move[] = []
  for (const group of groups.filter(g => g.length >= 10).sort((a, b) => b.length - a.length)) {
    const centre = meanMove(group)
    if (kept.every(m => Math.abs(centre[0] - m[0]) > .8 || Math.abs(centre[1] - m[1]) > .8)) kept.push(centre)
    if (kept.length === most) break
  }
  return kept
}
/** Segment flat regions at grayscale Sobel edges, with four-neighbour connectivity. */
export function flatRegions(frame: Raster): { count: number; regions: Raster<Int32Array>; lines: Raster<Uint8Array> } {
  const gray = unary(frame, (src, dst) => cv.cvtColor(src, dst, cv.COLOR_BGR2GRAY))
  const blurred = gaussian(mapImage(gray, Uint8Array, v => v / 257), 1)
  const dx = unary(blurred, (src, dst) => cv.Sobel(src, dst, cv.CV_32F, 1, 0, 3))
  const dy = unary(blurred, (src, dst) => cv.Sobel(src, dst, cv.CV_32F, 0, 1, 3))
  const lines = mapImage(dx, Uint8Array, (v, i) => Number(Math.fround(Math.hypot(v, dy.data[i])) > 25))
  const { count, labels } = components(mapImage(lines, Uint8Array, v => 1 - v))
  return { count, regions: labels, lines }
}
/** Flip isolated regions smaller than 500 pixels in the two primary layers. */
export function despeckle(labels: Raster<Uint8Array>): Raster<Uint8Array> {
  const cleaned = mapImage(labels, Uint8Array)
  for (const value of [0, 1]) {
    const parts = components(mapImage(labels, Uint8Array, v => Number(v === value)))
    for (let i = 0; i < labels.data.length; i++) {
      const part = parts.labels.data[i]
      if (part > 0 && parts.areas[part] < 500) cleaned.data[i] = 1 - value
    }
  }
  return cleaned
}
/** Assign whole flat regions to the best supported motion, filling undecided regions by exact nearest evidence. */
export function splitLayers(frame: Raster, a: Raster, b: Raster, motions: Move[]): Raster<Uint8Array> {
  if (motions.length < 2) throw new Error('At least two measured motions are required to split layers')
  const costs = motions.map(([dx, dy]) => {
    const moved = shift(a, dx, dy)
    const delta = mapImage(moved, Float32Array, (v, i) => Math.fround(Math.abs(Math.fround(v - b.data[i]))) / 257)
    return unary(delta, (src, dst) => cv.boxFilter(src, dst, -1, { width: 9, height: 9 }))
  })
  const { count, regions, lines } = flatRegions(frame), n = lines.data.length
  const { distance } = distanceTransform(mapImage(lines, Uint8Array, v => 1 - v))
  const sizes = new Float64Array(count), totals = motions.map(() => new Float64Array(count))
  for (let i = 0; i < n; i++) if (distance[i] > 4) {
    const label = regions.data[i]; sizes[label]++
    for (let k = 0; k < motions.length; k++) totals[k][label] += costs[k].data[i]
  }
  const best = new Uint8Array(count), decided = new Uint8Array(count)
  for (let region = 0; region < count; region++) {
    const ranked = totals.map((t, k) => ({ value: t[region] / Math.max(sizes[region], 1), k })).sort((a, b) => a.value - b.value)
    best[region] = ranked[0].k
    decided[region] = Number(region !== 0 && sizes[region] > 200 && ranked[1].value - ranked[0].value > .15)
  }
  const labels = mapImage(regions, Uint8Array, region => best[region])
  const unknown = mapImage(regions, Uint8Array, region => 1 - decided[region])
  const { nearest } = distanceTransform(unknown)
  return despeckle(mapImage(labels, Uint8Array, (v, i) => unknown.data[i] ? labels.data[nearest[i] < 0 ? n + nearest[i] : nearest[i]] : v))
}
/** Measure a layer's vertical travel to a held middle frame on its eroded interior. */
export function layerStep(a: Raster, c: Raster, labels: Raster<Uint8Array>, layer: number, motion: Move): number {
  const mask = morphology(mapImage(labels, Uint8Array, v => Number(v === layer)), 9), scores = new Map<number, number>()
  for (let dy = Math.min(0, motion[1]) - 2; dy < Math.max(0, motion[1]) + 2; dy += .5) {
    const moved = shift(a, motion[1] ? motion[0] * dy / motion[1] : 0, dy)
    let sum = 0, count = 0
    for (let i = 0; i < mask.data.length; i++) if (mask.data[i]) { sum += Math.abs(Math.fround(moved.data[i] - c.data[i])); count++ }
    scores.set(dy, count ? sum / count : NaN)
  }
  let best = scores.keys().next().value!
  for (const [dy, score] of scores) if (score < scores.get(best)!) best = dy
  const low = scores.get(best - .5), high = scores.get(best + .5)
  if (low !== undefined && high !== undefined) best -= .5 * peakOffset(low, scores.get(best)!, high)
  return best
}
/** Translate each binary layer mask to an intermediate time using bilinear thresholding. */
export function masksOf(labels: Raster<Uint8Array>, motions: Move[], share: number): Raster<Uint8Array>[] {
  return motions.map(([dx, dy], layer) => mapImage(shift(mapImage(labels, Float32Array, v => Number(v === layer)), dx * share, dy * share), Uint8Array, v => Number(v > .5)))
}
/** Composite translated source layers, then fill uncovered pixels from the later source. */
export function compose(first: Raster, last: Raster, labels: Raster<Uint8Array>, motions: Move[], order: number[], share: number): {
  picture: Raster<Float32Array>; holes: Raster<Uint8Array>
} {
  const here = masksOf(labels, motions, share), picture = raster(labels.rows, labels.cols, 3, Float32Array)
  const covered = raster(labels.rows, labels.cols, 1, Uint8Array)
  const paint = (image: Raster, mask: Raster<Uint8Array>) => {
    for (let i = 0; i < mask.data.length; i++) if (mask.data[i]) {
      for (let c = 0; c < 3; c++) picture.data[i * 3 + c] = image.data[i * 3 + c]
      covered.data[i] = 1
    }
  }
  for (const layer of order) {
    const [dx, dy] = motions[layer]; paint(shift(first, dx * share, dy * share), here[layer])
  }
  const atLast = masksOf(labels, motions, 1)
  for (let position = 0; position < order.length; position++) {
    const [dx, dy] = motions[order[position]], above = raster(labels.rows, labels.cols, 1, Float32Array)
    for (const other of order.slice(position + 1)) for (let i = 0; i < above.data.length; i++) above.data[i] ||= atLast[other].data[i]
    const available = shift(mapImage(above, Float32Array, v => Number(!v)), dx * (share - 1), dy * (share - 1))
    const fill = mapImage(available, Uint8Array, (v, i) => Number(!covered.data[i] && v > .5))
    paint(shift(last, dx * (share - 1), dy * (share - 1)), fill)
  }
  return { picture, holes: mapImage(covered, Uint8Array, v => 1 - v) }
}
/** Mean reconstruction error in 8-bit codes after removing grain with a 1.5px Gaussian. */
export function errorOf(picture: Raster, truth: Raster): number {
  const a = gaussian(mapImage(picture, Float32Array), 1.5), b = gaussian(mapImage(truth, Float32Array), 1.5)
  let sum = 0, count = 0
  for (let y = EDGE; y < picture.rows - EDGE; y++) for (let x = EDGE; x < picture.cols - EDGE; x++) {
    let delta = 0
    for (let c = 0; c < 3; c++) { const i = (y * picture.cols + x) * 3 + c; delta += Math.abs(a.data[i] - b.data[i]) }
    sum += delta / 3 / 257; count++
  }
  return sum / count
}
function permutations(values: number[]): number[][] {
  return values.length ? values.flatMap((v, i) => permutations(values.filter((_, j) => i !== j)).map(rest => [v, ...rest])) : [[]]
}
/** Measurements from reconstructing an observed frame, including the inputs to the final score. */
export interface RebuildResult { frames: number[]; motions: Move[]; share: number; gap: number; single: number; layered: number; holes: number }
/** Reconstruct a real middle frame and compare every layer ordering against a single-motion control. */
export function rebuild(firstIndex: number, checkIndex: number, lastIndex: number): RebuildResult | null {
  const first = read(firstIndex), last = read(lastIndex), truth = read(checkIndex)
  const a = smooth(first), b = smooth(last), c = smooth(truth)
  const motions = layerMotions(a, b, coarseMotion(crop(a, 0, 0, 400, a.rows), crop(b, 0, 0, 400, b.rows)))
  if (motions.length < 2) return null
  const labels = splitLayers(first, a, b, motions)
  const shares = motions.flatMap((m, i) => Math.abs(m[1]) > 1e-6 ? [layerStep(a, c, labels, i, m) / m[1]] : [])
  const share = shares.reduce((a, b) => a + b, 0) / shares.length
  const single = Math.min(...motions.map(([dx, dy]) => errorOf(shift(first, dx * share, dy * share), truth)))
  let layered = Infinity, holes = 1
  for (const order of permutations(motions.map((_, i) => i))) {
    const composed = compose(first, last, labels, motions, order, share), error = errorOf(composed.picture, truth)
    if (error < layered) { layered = error; holes = composed.holes.data.reduce((a, b) => a + b, 0) / labels.data.length }
  }
  return { frames: [firstIndex, checkIndex, lastIndex], motions, share, gap: Math.abs(motions[0][1] - motions[1][1]), single, layered, holes }
}
/** Export four interpolated frames and a layer tint for the original playground pair. */
export function exportFrames(firstIndex = 5, lastIndex = 7, shares = [.2, .4, .6, .8], out = OUT): void {
  const first = read(firstIndex), last = read(lastIndex), a = smooth(first), b = smooth(last)
  const motions = layerMotions(a, b, coarseMotion(crop(a, 0, 0, 400, a.rows), crop(b, 0, 0, 400, b.rows)))
  const labels = splitLayers(first, a, b, motions), order = motions.map((_, i) => i)
  for (const share of shares) {
    const { picture, holes } = compose(first, last, labels, motions, order, share)
    const name = `wasm-playground-between-${firstIndex}-${lastIndex}-at-${share.toFixed(2)}.png`
    writeImage(join(out, name), mapImage(picture, Uint8Array, v => v / 257))
    console.log(`${name}: ${(holes.data.reduce((a, b) => a + b, 0) / holes.data.length * 100).toFixed(3)}% holes`)
  }
  const tint = raster(first.rows, first.cols, 3, Uint8Array), colours = [[90, 90, 250], [90, 230, 90], [250, 200, 90]]
  for (let i = 0; i < labels.data.length; i++) tint.data.set(colours[labels.data[i]], i * 3)
  writeImage(join(out, 'wasm-playground-layers.png'), binary(mapImage(first, Uint8Array, v => v / 257), tint,
    (a, b, dst) => cv.addWeighted(a, .55, b, .45, 0, dst)))
}

if (isMain(import.meta.url)) {
  mkdirSync(OUT, { recursive: true })
  const results = TRIPLES.map(([a, b, c]) => { const result = rebuild(a, b, c); console.log(JSON.stringify(result)); return result })
  writeFileSync(join(OUT, 'wasm-playground.json'), JSON.stringify({ opencv: cv.getVersionString(), results }, null, 2) + '\n')
  exportFrames()
}
