/** Experimental two-plane reconstruction, retained as a diagnostic rather than a quality claim. */
import { basename, join } from 'node:path'
import { parseArgs } from 'node:util'
import { cv, ROOT, type Raster, raster, crop, mapImage, unary, toMat, fromMat, writeImage, isMain } from './wasm.ts'
import { type Move, roundEven, pad, match } from './playground.ts'
import { readShot, finePeak, cameraPath, placesOf, buildPlate, smooth, flatRegions, toleranceOf, viewOf, difference, bounds, median } from './reconstruct.ts'

/** Textured block origin and measured two-dimensional translation. */
export type BlockMotion = [number, number, number, number]
/** Find textured 120px block motions around the dominant camera translation. */
export function blockMotions(a: Raster, b: Raster, seed: Move): BlockMotion[] {
  const cx = roundEven(seed[0]), cy = roundEven(seed[1]), margin = 48 + Math.max(Math.abs(cx), Math.abs(cy)), padded = pad(a, margin, margin, margin, margin), found: BlockMotion[] = []
  for (let y = 0; y <= a.rows - 120; y += 120) for (let x = 0; x <= a.cols - 120; x += 120) {
    const tile = crop(b, x, y, 120, 120); let sum = 0, variance = 0
    for (const v of tile.data) sum += v
    const mean = sum / tile.data.length
    for (const v of tile.data) variance += (v - mean) ** 2
    if (Math.sqrt(variance / tile.data.length) / 257 < 4) continue
    const window = crop(padded, x + margin - cx - 40, y + margin - cy - 40, 200, 200), [dx, dy] = finePeak(match(window, tile), 40)
    found.push([x, y, cx + dx, cy + dy])
  }
  return found
}
/** Group motions within 0.8px, retaining clusters supported by at least eight blocks. */
export function planesIn(found: BlockMotion[]): Move[] {
  const groups: Move[][] = [], mean = (g: Move[]): Move => [g.reduce((s, m) => s + m[0], 0) / g.length, g.reduce((s, m) => s + m[1], 0) / g.length]
  for (const [, , dx, dy] of found) {
    const group = groups.find(g => { const m = mean(g); return Math.abs(m[0] - dx) <= .8 && Math.abs(m[1] - dy) <= .8 })
    if (group) group.push([dx, dy]); else groups.push([[dx, dy]])
  }
  return groups.filter(g => g.length >= 8).sort((a, b) => b.length - a.length).map(mean)
}
/** Match a masked region near a seed translation; fewer than 4000 pixels gives no measurement. */
export function maskedMotion(a: Raster, b: Raster, mask: Raster<Uint8Array>, seed: Move, span = 48): Move | null {
  if (mask.data.reduce((s, v) => s + Number(!!v), 0) < 4000) return null
  const [x0, y0, x1, y1] = bounds(mask)!, cx = roundEven(seed[0]), cy = roundEven(seed[1]), margin = span + Math.max(Math.abs(cx), Math.abs(cy)) + 8
  const padded = pad(mapImage(a, Float32Array), margin, margin, margin, margin)
  const window = crop(padded, x0 + margin - cx - span, y0 + margin - cy - span, x1 - x0 + 2 * span, y1 - y0 + 2 * span)
  using src = toMat(window), template = toMat(mapImage(crop(b, x0, y0, x1 - x0, y1 - y0), Float32Array)), weight = toMat(mapImage(crop(mask, x0, y0, x1 - x0, y1 - y0), Float32Array)), error = new cv.Mat()
  cv.matchTemplate(src, template, error, cv.TM_SQDIFF, weight)
  const [dx, dy] = finePeak(mapImage(fromMat(error), Float32Array, v => Number.isFinite(v) ? v : Infinity), span)
  return [cx + dx, cy + dy]
}
/** Assign each flat colour region to the plate with lowest locally averaged excess error. */
export function assign(frames: Raster[], places: Move[][], plates: Raster[]): Raster<Int32Array>[] {
  return frames.map((frame, i) => {
    const costs = plates.map((plate, k) => {
      const window = viewOf(plate, ...places[k][i], frame.rows, frame.cols), allowance = toleranceOf(window), diff = difference(window, frame)
      return unary(mapImage(diff, Float32Array, (v, p) => Math.max(Math.fround(v - allowance.data[p]), 0)), (src, dst) => cv.boxFilter(src, dst, -1, { width: 9, height: 9 }))
    })
    const { count, regions, lines } = flatRegions(frame), sizes = new Int32Array(count), totals = costs.map(() => new Float64Array(count))
    for (let p = 0; p < regions.data.length; p++) { const r = regions.data[p]; sizes[r]++; costs.forEach((cost, k) => { totals[k][r] += cost.data[p] }) }
    const choice = new Int32Array(count)
    for (let r = 0; r < count; r++) { let best = Infinity; for (let k = 0; k < costs.length; k++) { const value = totals[k][r] / Math.max(sizes[r], 1); if (value < best) { best = value; choice[r] = k } } }
    const here = mapImage(regions, Int32Array, r => choice[r]), filtered = unary(mapImage(here, Uint8Array), (src, dst) => cv.medianBlur(src, dst, 5))
    for (let p = 0; p < here.data.length; p++) if (lines.data[p]) here.data[p] = filtered.data[p]
    return here
  })
}
/** Follow the residual region's motion, carrying the last observation when overlap is insufficient. */
export function secondPath(frames: Raster[], spots: Move[], plate: Raster, labels?: Raster<Int32Array>[]): Move[] {
  const masks = frames.map((frame, i) => {
    if (labels) return mapImage(labels[i], Uint8Array, v => Number(v === 1))
    const window = viewOf(plate, ...spots[i], frame.rows, frame.cols), allowance = toleranceOf(window), rough = mapImage(difference(window, frame), Uint8Array, (v, p) => v > allowance.data[p] ? 255 : 0)
    return mapImage(unary(rough, (src, dst) => cv.medianBlur(src, dst, 5)), Uint8Array, v => Number(v > 0))
  })
  const steps: Move[] = [[0, 0]]; let carried: Move = [0, 0]
  for (let i = 1; i < frames.length; i++) {
    const both = mapImage(masks[i], Uint8Array, (v, p) => Number(!!v && !!masks[i - 1].data[p])), seed: Move = [spots[i - 1][0] - spots[i][0], spots[i - 1][1] - spots[i][1]]
    carried = maskedMotion(smooth(frames[i - 1]), smooth(frames[i]), both, seed) ?? carried
    steps.push([steps.at(-1)![0] + carried[0], steps.at(-1)![1] + carried[1]])
  }
  return steps
}
/** Run three two-plane assignment/reconstruction passes and write diagnostic plate images. */
export function runPlanes(shot: string, maxFrames = Infinity): number[] {
  const { frames } = readShot(shot, maxFrames), first = placesOf(cameraPath(frames)); let places = [first], plates: Raster[] = [buildPlate(frames, first).plate], labels: Raster<Int32Array>[] | undefined
  for (let round = 0; round < 3; round++) {
    places = [first, placesOf(secondPath(frames, first, plates[0], labels))]
    if (plates.length < 2) plates.push(buildPlate(frames, places[1]).plate)
    labels = assign(frames, places, plates)
    plates = places.map((spots, slot) => buildPlate(frames, spots, { masks: labels!.map(label => mapImage(label, Uint8Array, v => Number(v !== slot))) }).plate)
    console.log(`Two-plane pass ${round + 1}/3`)
  }
  const scores = frames.map((frame, i) => {
    const image = raster(frame.rows, frame.cols, 3, Float32Array)
    plates.forEach((plate, slot) => { const window = viewOf(plate, ...places[slot][i], frame.rows, frame.cols); for (let p = 0; p < labels![i].data.length; p++) if (labels![i].data[p] === slot) for (let c = 0; c < 3; c++) image.data[p * 3 + c] = window.data[p * 3 + c] })
    const diff = difference(image, frame), interior = crop(diff, 40, 40, frame.cols - 80, frame.rows - 80)
    return median(mapImage(interior, Float32Array).data)
  })
  plates.forEach((plate, slot) => writeImage(join(ROOT, `test/out/layers-market-pan/diagnostics/wasm-${basename(shot)}-plane-${slot}.png`), mapImage(plate, Uint8Array, v => v / 257)))
  console.log(JSON.stringify({ frames: frames.length, median: median(scores.slice()), worst: Math.max(...scores), scope: 'experimental two-plane diagnostic, not a quality claim' }))
  return scores
}
if (isMain(import.meta.url)) {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: { 'max-frames': { type: 'string' } } })
  runPlanes(positionals[0] ?? join(ROOT, 'work/shots/cart-parallax'), Number(values['max-frames'] ?? Infinity))
}
