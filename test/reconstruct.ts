/** Recover a translating source plate from observed frames and measure its agreement. */
import { readdirSync } from 'node:fs'
import { join } from 'node:path'
import { cv, ROOT, type Raster, raster, mapImage, readImage, writeImage, unary, binary, crop,
  smooth, shift, remap, components, morphology, isMain } from './wasm.ts'
import { type Move, peakOffset, match, pad, minimum, flatRegions } from './playground.ts'
export { smooth, flatRegions }

/** Load all matching 16-bit BGR frames in lexical order, checking consistent dimensions. */
export function readShot(shot: string, limit = Infinity): { names: string[]; frames: Raster<Uint16Array>[] } {
  const paths = readdirSync(shot).filter(name => /^f.*\.png$/.test(name)).sort().slice(0, limit)
  if (!paths.length) throw new Error(`No frames in ${shot}`)
  const frames = paths.map(name => readImage(join(shot, name)))
  for (const frame of frames) if (frame.rows !== frames[0].rows || frame.cols !== frames[0].cols || frame.channels !== 3 || !(frame.data instanceof Uint16Array)) {
    throw new TypeError('Shot frames must have matching dimensions and 16-bit BGR pixels')
  }
  return { names: paths.map(name => name.slice(0, -4)), frames: frames as Raster<Uint16Array>[] }
}
/** Minimum of a template-match surface with independent parabolic x/y refinement. */
export function finePeak(error: Raster, span: number): Move {
  const at = minimum(error), i = at.y * error.cols + at.x
  let dx = span - at.x, dy = span - at.y
  if (at.x > 0 && at.x < error.cols - 1) dx -= peakOffset(error.data[i - 1], at.value, error.data[i + 1])
  if (at.y > 0 && at.y < error.rows - 1) dy -= peakOffset(error.data[i - error.cols], at.value, error.data[i + error.cols])
  return [dx, dy]
}
/** Dominant translation found through a Gaussian pyramid, in source-pixel coordinates. */
export function motionBetween(a: Raster, b: Raster, levels = 5, span = 12): Move {
  const ta = [a], tb = [b]
  for (let i = 1; i < levels; i++) {
    ta.push(unary(ta[i - 1], (src, dst) => cv.pyrDown(src, dst)))
    tb.push(unary(tb[i - 1], (src, dst) => cv.pyrDown(src, dst)))
  }
  let dx = 0, dy = 0
  for (let level = levels - 1; level >= 0; level--) {
    dx *= 2; dy *= 2
    const step = finePeak(match(pad(shift(ta[level], dx, dy), span, span, span, span), tb[level]), span)
    dx += step[0]; dy += step[1]
  }
  return [dx, dy]
}
/** Accumulate adjacent dominant translations relative to the first frame. */
export function cameraPath(frames: Raster[]): Move[] {
  if (!frames.length) throw new Error('Cannot measure an empty shot')
  const steps: Move[] = [[0, 0]]; let previous = smooth(frames[0])
  for (let i = 1; i < frames.length; i++) {
    const current = smooth(frames[i]), [dx, dy] = motionBetween(previous, current), last = steps.at(-1)!
    steps.push([last[0] + dx, last[1] + dy]); previous = current
  }
  return steps
}
/** Negate camera travel and normalize frame top-left placements to the plate origin. */
export function placesOf(path: Move[]): Move[] {
  const xmax = Math.max(...path.map(m => m[0])), ymax = Math.max(...path.map(m => m[1]))
  return path.map(([x, y]) => [xmax - x, ymax - y])
}
/** Float32 maps reading a plate window from a source at the supplied placement. */
export function sampleMap(spot: Move, x0: number, x1: number, y0: number, y1: number): [Raster<Float32Array>, Raster<Float32Array>] {
  const mx = raster(y1 - y0, x1 - x0, 1, Float32Array), my = raster(y1 - y0, x1 - x0, 1, Float32Array)
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    const i = (y - y0) * mx.cols + x - x0
    mx.data[i] = x - Math.fround(spot[0]); my.data[i] = y - Math.fround(spot[1])
  }
  return [mx, my]
}
/** Resample float32 source pixels and independently check complete bilinear coverage. */
export function take(frame: Raster, mx: Raster<Float32Array>, my: Raster<Float32Array>, keep?: Raster): {
  piece: Raster<Float32Array>; whole: Raster<Uint8Array>
} {
  const ones = keep ?? raster(frame.rows, frame.cols, 1, Float32Array)
  if (!keep) ones.data.fill(1)
  const cover = remap(ones, mx, my)
  return { piece: remap(mapImage(frame, Float32Array), mx, my) as Raster<Float32Array>, whole: mapImage(cover, Uint8Array, v => Number(v > .999)) }
}
/** Median with NumPy's midpoint convention; the input is partitioned in place. */
export function median(values: number[] | Float32Array | Float64Array): number {
  if (!values.length) return NaN
  if (values.some(Number.isNaN)) return NaN
  const select = (index: number) => {
    let low = 0, high = values.length - 1
    while (low < high) {
      const pivot = values[(low + high) >>> 1]; let left = low, right = high
      while (left <= right) {
        while (values[left] < pivot) left++
        while (values[right] > pivot) right--
        if (left <= right) { const v = values[left]; values[left++] = values[right]; values[right--] = v }
      }
      if (index <= right) high = right
      else if (index >= left) low = left
      else break
    }
    return values[index]
  }
  const mid = Math.floor(values.length / 2)
  const upper = select(mid)
  return values.length % 2 ? upper : (select(mid - 1) + upper) / 2
}
/** Build a plate by selecting the observed colour nearest each pixel's temporal median.
 * Processing uses bounded column bands. Masks mark pixels to exclude, and optional
 * columns restrict work while preserving the requested full canvas shape.
 */
export function buildPlate(frames: Raster[], spots: Move[], options: {
  masks?: Raster<Uint8Array>[]; columns?: [number, number]; shape?: [number, number]; band?: number
} = {}): { plate: Raster<Uint16Array>; seen: Raster<Int32Array> } {
  if (!frames.length || spots.length !== frames.length) throw new RangeError('Frame and placement counts must match')
  const height = frames[0].rows, width = frames[0].cols
  const rows = options.shape?.[0] ?? Math.ceil(Math.max(...spots.map(m => m[1]))) + height + 1
  const cols = options.shape?.[1] ?? Math.ceil(Math.max(...spots.map(m => m[0]))) + width + 1
  const plate = raster(rows, cols, 3, Uint16Array), seen = raster(rows, cols, 1, Int32Array)
  const [low, high] = options.columns ?? [0, cols], band = options.band ?? 64
  for (let start = low; start < high; start += band) {
    const stop = Math.min(start + band, high), bw = stop - start
    const members = spots.flatMap(([x], i) => x < stop && x + width > start ? [i] : [])
    const samples = members.map(index => {
      const [mx, my] = sampleMap(spots[index], start, stop, 0, rows)
      const keep = options.masks ? mapImage(options.masks[index], Float32Array, v => Number(!v)) : undefined
      return take(frames[index], mx, my, keep)
    })
    const scratch = [new Float32Array(samples.length), new Float32Array(samples.length), new Float32Array(samples.length)]
    const mid = new Float32Array(3)
    for (let p = 0; p < rows * bw; p++) {
      let count = 0
      for (const sample of samples) if (sample.whole.data[p]) {
        for (let c = 0; c < 3; c++) scratch[c][count] = sample.piece.data[p * 3 + c]
        count++
      }
      const dest = Math.floor(p / bw) * cols + start + p % bw
      seen.data[dest] = count
      if (!count) continue
      for (let c = 0; c < 3; c++) mid[c] = median(scratch[c].subarray(0, count))
      let best = Infinity, winner = -1
      for (let s = 0; s < samples.length; s++) if (samples[s].whole.data[p]) {
        const data = samples[s].piece.data
        const d0 = Math.abs(Math.fround(data[p * 3] - mid[0])), d1 = Math.abs(Math.fround(data[p * 3 + 1] - mid[1]))
        const d2 = Math.abs(Math.fround(data[p * 3 + 2] - mid[2])), distance = Math.fround(Math.fround(d0 + d1) + d2)
        if (distance < best) { best = distance; winner = s }
      }
      for (let c = 0; c < 3; c++) plate.data[dest * 3 + c] = samples[winner].piece.data[p * 3 + c]
    }
  }
  return { plate, seen }
}
/** Fill an uncovered one-pixel plate rim from nearest real samples, in source order. */
export function patchRim(frames: Raster[], spots: Move[], plate: Raster<Uint16Array>, seen: Raster<Int32Array>): void {
  for (let index = 0; index < frames.length; index++) {
    if (!seen.data.includes(0)) return
    const frame = frames[index], x0 = Math.floor(spots[index][0]), y0 = Math.floor(spots[index][1])
    const x1 = Math.min(plate.cols, x0 + frame.cols + 2), y1 = Math.min(plate.rows, y0 + frame.rows + 2)
    const [mx, my] = sampleMap(spots[index], x0, x1, y0, y1), ones = raster(frame.rows, frame.cols, 1, Float32Array)
    ones.data.fill(1)
    const cover = remap(ones, mx, my, cv.INTER_NEAREST), piece = remap(mapImage(frame, Float32Array), mx, my, cv.INTER_NEAREST)
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = y * plate.cols + x, j = (y - y0) * mx.cols + x - x0
      if (seen.data[i] === 0 && cover.data[j] > .5) {
        for (let c = 0; c < 3; c++) plate.data[i * 3 + c] = piece.data[j * 3 + c]
        seen.data[i] = 1
      }
    }
  }
}
/** Bounding rectangle of nonzero mask values, or null when there are none. */
export function bounds(mask: Raster): [number, number, number, number] | null {
  let x0 = mask.cols, y0 = mask.rows, x1 = 0, y1 = 0
  for (let y = 0; y < mask.rows; y++) for (let x = 0; x < mask.cols; x++) if (mask.data[y * mask.cols + x]) {
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x + 1); y1 = Math.max(y1, y + 1)
  }
  return x1 ? [x0, y0, x1, y1] : null
}
/** Remove unseen outer rows/columns and translate frame placements by the crop origin. */
export function cropToSeen(plate: Raster<Uint16Array>, seen: Raster<Int32Array>, spots: Move[]): {
  plate: Raster<Uint16Array>; seen: Raster<Int32Array>; spots: Move[]
} {
  const box = bounds(seen)
  if (!box) throw new Error('No source covers the plate')
  const [x0, y0, x1, y1] = box
  return { plate: crop(plate, x0, y0, x1 - x0, y1 - y0) as Raster<Uint16Array>, seen: crop(seen, x0, y0, x1 - x0, y1 - y0) as Raster<Int32Array>, spots: spots.map(([x, y]) => [x - x0, y - y0]) }
}
/** Read the plate window expected for a frame, using replicated boundaries. */
export function viewOf(plate: Raster, x: number, y: number, height: number, width: number): Raster<Float32Array> {
  const [mx, my] = sampleMap([-x, -y], 0, width, 0, height)
  return remap(mapImage(plate, Float32Array), mx, my, cv.INTER_LINEAR, cv.BORDER_REPLICATE) as Raster<Float32Array>
}
/** Refit every source to the plate to remove accumulated pairwise-motion drift. */
export function refine(frames: Raster[], spots: Move[], plate: Raster, span = 8): Move[] {
  const fixed = spots.map(([x, y], index): Move => {
    const frame = frames[index], window = viewOf(plate, x - span, y - span, frame.rows + 2 * span, frame.cols + 2 * span)
    const gray = unary(mapImage(window, Uint16Array), (src, dst) => cv.cvtColor(src, dst, cv.COLOR_BGR2GRAY))
    const [dx, dy] = finePeak(match(mapImage(gray, Float32Array), smooth(frame)), span)
    return [x - dx, y - dy]
  })
  const xmin = Math.min(...fixed.map(m => m[0])), ymin = Math.min(...fixed.map(m => m[1]))
  return fixed.map(([x, y]) => [x - xmin, y - ymin])
}
/** Per-pixel mismatch allowance, increasing near steep image edges. */
export function toleranceOf(window: Raster): Raster<Float32Array> {
  const gray = mapImage(unary(mapImage(window, Uint16Array), (src, dst) => cv.cvtColor(src, dst, cv.COLOR_BGR2GRAY)), Float32Array, v => v / 257)
  const dx = unary(gray, (src, dst) => cv.Sobel(src, dst, cv.CV_32F, 1, 0, 3)), dy = unary(gray, (src, dst) => cv.Sobel(src, dst, cv.CV_32F, 0, 1, 3))
  const steep = mapImage(dx, Float32Array, (v, i) => Math.hypot(v, dy.data[i])), kernel = raster(5, 5, 1, Uint8Array)
  kernel.data.fill(1)
  return mapImage(binary(steep, kernel, (src, ker, dst) => cv.dilate(src, dst, ker)), Float32Array, v => Math.fround(Math.fround(.35) * v) + 6)
}
/** Maximum per-channel difference expressed in 8-bit codes. */
export function difference(a: Raster, b: Raster): Raster<Float32Array> {
  if (a.rows !== b.rows || a.cols !== b.cols || a.channels !== b.channels) throw new RangeError('Image shapes differ')
  const out = raster(a.rows, a.cols, 1, Float32Array)
  for (let i = 0; i < out.data.length; i++) {
    let gap = 0
    for (let c = 0; c < a.channels; c++) gap = Math.max(gap, Math.abs(Math.fround(a.data[i * a.channels + c] - b.data[i * b.channels + c])))
    out.data[i] = gap / 257
  }
  return out
}
/** Count independently observed and colour-agreeing source samples at each plate pixel. */
export function agreement(frames: Raster[], spots: Move[], plate: Raster): { seen: Raster<Int32Array>; agree: Raster<Int32Array> } {
  const allowance = toleranceOf(plate), seen = raster(plate.rows, plate.cols, 1, Int32Array), agree = raster(plate.rows, plate.cols, 1, Int32Array)
  frames.forEach((frame, index) => {
    const x0 = Math.floor(spots[index][0]), y0 = Math.floor(spots[index][1])
    const x1 = Math.min(plate.cols, x0 + frame.cols + 2), y1 = Math.min(plate.rows, y0 + frame.rows + 2)
    const [mx, my] = sampleMap(spots[index], x0, x1, y0, y1), { piece, whole } = take(frame, mx, my)
    const gap = difference(piece, crop(plate, x0, y0, x1 - x0, y1 - y0))
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = y * plate.cols + x, j = (y - y0) * mx.cols + x - x0
      if (whole.data[j]) { seen.data[i]++; if (gap.data[j] <= allowance.data[i]) agree.data[i]++ }
    }
  })
  return { seen, agree }
}
/** Fill enclosed mask holes while retaining every component touching an image border. */
export function fillHoles(mask: Raster<Uint8Array>): Raster<Uint8Array> {
  const { labels, count } = components(mapImage(mask, Uint8Array, v => Number(!v))), edge = new Uint8Array(count)
  for (let y = 0; y < mask.rows; y++) { edge[labels.data[y * mask.cols]] = 1; edge[labels.data[(y + 1) * mask.cols - 1]] = 1 }
  for (let x = 0; x < mask.cols; x++) { edge[labels.data[x]] = 1; edge[labels.data[(mask.rows - 1) * mask.cols + x]] = 1 }
  return mapImage(mask, Uint8Array, (v, i) => Number(!!v || !edge[labels.data[i]]))
}
/** Grow supported foreground seeds to their flat regions, then include adjoining ink pixels. */
export function growToRegions(frame: Raster, seed: Raster<Uint8Array>): Raster<Uint8Array> {
  const { count, regions, lines } = flatRegions(frame), hits = new Int32Array(count), sizes = new Int32Array(count)
  for (let i = 0; i < regions.data.length; i++) { sizes[regions.data[i]]++; hits[regions.data[i]] += seed.data[i] }
  const grown = mapImage(regions, Uint8Array, r => Number(r !== 0 && sizes[r] > 0 && hits[r] / Math.max(sizes[r], 1) > .25 && sizes[r] < 6 * Math.max(hits[r], 1)))
  const dilated = morphology(grown, 5, true)
  return mapImage(grown, Uint8Array, (v, i) => Number(!!v || !!dilated.data[i] && !!lines.data[i]))
}
/** Detect sizeable foreground regions not explained by the current plate. */
export function strangers(frames: Raster[], spots: Move[], plate: Raster): Raster<Uint8Array>[] {
  return frames.map((frame, i) => {
    const window = viewOf(plate, ...spots[i], frame.rows, frame.cols), allowance = toleranceOf(window)
    const rough = mapImage(difference(window, frame), Uint8Array, (v, i) => v > allowance.data[i] ? 255 : 0)
    const filtered = unary(rough, (src, dst) => cv.medianBlur(src, dst, 5))
    const grown = growToRegions(frame, mapImage(filtered, Uint8Array, v => Number(!!v))), parts = components(grown, 8)
    return mapImage(parts.labels, Uint8Array, v => Number(v > 0 && parts.areas[v] >= 400))
  })
}
/** Interior median colour errors, one per source frame, excluding a 40px border. */
export function typicalError(frames: Raster[], spots: Move[], plate: Raster): number[] {
  return frames.map((frame, i) => {
    const gap = difference(viewOf(plate, ...spots[i], frame.rows, frame.cols), frame)
    return median(mapImage(crop(gap, 40, 40, frame.cols - 80, frame.rows - 80), Float32Array).data)
  })
}

if (isMain(import.meta.url)) {
  const shot = process.argv[2] ?? join(ROOT, 'work/shots/pan-clean'), limit = Number(process.argv[3] ?? Infinity)
  const { frames } = readShot(shot, limit)
  let spots = placesOf(cameraPath(frames)), { plate, seen } = buildPlate(frames, spots)
  for (let i = 0; i < 2; i++) { spots = refine(frames, spots, plate); ({ plate, seen } = buildPlate(frames, spots)) }
  patchRim(frames, spots, plate, seen); ({ plate, seen, spots } = cropToSeen(plate, seen, spots))
  let odd = strangers(frames, spots, plate)
  for (let i = 0; i < 3; i++) { ({ plate, seen } = buildPlate(frames, spots, { masks: odd })); odd = strangers(frames, spots, plate); console.log(`Settled pass ${i + 1}`) }
  writeImage(join(ROOT, 'test/out/layers-market-pan/diagnostics/wasm-reconstruct-plate.png'), mapImage(plate, Uint8Array, v => v / 257))
  console.log(JSON.stringify({ frames: frames.length, size: [plate.cols, plate.rows], errors: typicalError(frames, spots, plate) }))
}
