/** Score saved layers using explicit alpha coverage and an independently settled reference plate. */
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join, dirname, basename } from 'node:path'
import { parseArgs } from 'node:util'
import { createHash } from 'node:crypto'
import { type Raster, raster, mapImage, readImage, ROOT, isMain } from './wasm.ts'
import { readShot, cameraPath, placesOf, buildPlate, refine, patchRim, cropToSeen, strangers, agreement, viewOf, toleranceOf, median, fillHoles } from './reconstruct.ts'
import { closeMask, keepComponents, maskView } from './extract.ts'
import { type Move, roundEven } from './playground.ts'
import { readPlate, samplePlate, overState } from './plate_alpha.ts'
import { type Layer, type Scene, statePaths } from './layer_files.ts'
import { readNpz, writeNpz, asRaster, asNpy } from './numpy.ts'
import { resultDirectory } from './result_paths.ts'

/** A straight-alpha drawing and its integer frame-space placement. */
export type Piece = [Raster, number, number]
/** Background reference plus independent coverage, agreement and per-frame foreground masks. */
export interface Reference { spots: Move[]; plate: Raster<Uint16Array>; seen: Raster<Int32Array>; sampled: Raster<Int32Array>; agree: Raster<Int32Array>; odd: Raster<Uint8Array>[] }
/** Convert 8/16-bit source values to float32 values in the 0..255 code range. */
export function asCodes(image: Raster): Raster<Float32Array> { return mapImage(image, Float32Array, v => v / (image.data instanceof Uint16Array ? 257 : 1)) }
/** Load each declared state once, grouping its placements by source frame. */
export function paintedBy(out: string, layers: Layer[]): { pieces: Map<number, Piece[]>; used: number[] } {
  const pieces = new Map<number, Piece[]>(), used: number[] = []
  for (const layer of layers) {
    const loaded = statePaths(out, layer).map(readImage), counts = new Array<number>(loaded.length).fill(0)
    for (const placement of layer.placements) {
      if (!loaded[placement.state]) throw new Error('Placement names an undeclared state')
      counts[placement.state]++
      const list = pieces.get(placement.frame) ?? []
      list.push([loaded[placement.state], placement.x, placement.y]); pieces.set(placement.frame, list)
    }
    used.push(...counts)
  }
  return { pieces, used }
}
/** Composite declared states over a sampled plate, retaining painted and known-data masks. */
export function composePieces(rgb: Raster<Float32Array>, opacity: Raster<Float32Array>, pieces: Piece[]): {
  picture: Raster<Float32Array>; alpha: Raster<Float32Array>; painted: Raster<Uint8Array>
} {
  const picture = mapImage(rgb, Float32Array), alpha = mapImage(opacity, Float32Array), painted = raster(rgb.rows, rgb.cols, 1, Uint8Array)
  for (const [state, x, y] of pieces) {
    overState(picture, alpha, state, x, y)
    for (let py = Math.max(0, y); py < Math.min(rgb.rows, y + state.rows); py++) for (let px = Math.max(0, x); px < Math.min(rgb.cols, x + state.cols); px++) {
      if (state.data[((py - y) * state.cols + px - x) * 4 + 3] > 0) painted.data[py * rgb.cols + px] = 1
    }
  }
  return { picture, alpha, painted }
}
/** Pixel populations and colour error on fully observed interior pixels. */
export interface ErrorCounts {
  total_pixels: number; comparable_pixels: number; unknown_pixels: number; interior_pixels: number;
  interior_comparable_pixels: number; interior_unknown_pixels: number; median: number | null; over10_count: number; over30_count: number
}
/** Score RGB only at opacity exactly one; unknown data remains in explicit population counts. */
export function comparableErrors(picture: Raster, opacity: Raster<Float32Array>, original: Raster, edge = 40): { error: Raster<Float32Array>; counts: ErrorCounts } {
  const error = raster(picture.rows, picture.cols, 1, Float32Array), values: number[] = []
  const counts: ErrorCounts = { total_pixels: error.data.length, comparable_pixels: 0, unknown_pixels: 0, interior_pixels: 0, interior_comparable_pixels: 0, interior_unknown_pixels: 0, median: null, over10_count: 0, over30_count: 0 }
  for (let y = 0; y < picture.rows; y++) for (let x = 0; x < picture.cols; x++) {
    const i = y * picture.cols + x, valid = opacity.data[i] === 1, interior = edge === 0 || x >= edge && y >= edge && x < picture.cols - edge && y < picture.rows - edge
    if (valid) counts.comparable_pixels++; else counts.unknown_pixels++
    let gap = 0
    if (valid) for (let c = 0; c < 3; c++) gap = Math.max(gap, Math.abs(Math.fround(picture.data[i * 3 + c] - original.data[i * 3 + c])))
    error.data[i] = valid ? gap : NaN
    if (interior) {
      counts.interior_pixels++
      if (valid) { counts.interior_comparable_pixels++; values.push(error.data[i]); if (error.data[i] > 10) counts.over10_count++; if (error.data[i] > 30) counts.over30_count++ }
      else counts.interior_unknown_pixels++
    }
  }
  if (values.length) counts.median = median(values)
  return { error, counts }
}
/** Count unknown plate pixels enclosed away from the outer canvas boundary. */
export function interiorHoles(opacity: Raster<Float32Array>): number {
  const known = mapImage(opacity, Uint8Array, v => Number(v >= 1)), filled = fillHoles(known)
  return filled.data.reduce((sum, v, i) => sum + Number(!!v && !known.data[i]), 0)
}
/** Reference contradictions and their large closed envelopes. */
export function envelopeOf(sampled: Raster<Int32Array>, agree: Raster<Int32Array>): { contradicted: Raster<Uint8Array>; envelope: Raster<Uint8Array> } {
  const contradicted = mapImage(sampled, Uint8Array, (v, i) => Number(v >= 20 && agree.data[i] / Math.max(v, 1) < .9))
  return { contradicted, envelope: keepComponents(closeMask(contradicted, 9, 3), 2000) }
}
/** Fingerprint the ordered decoded source pixels, layout and reference algorithm revision. */
export function referenceIdentity(shot: string, frames: Raster[]): string {
  if (!frames.length) throw new Error('A reference requires at least one source frame')
  const hash = createHash('sha256').update(JSON.stringify({ revision: 1, shot, frames: frames.length }))
  for (const frame of frames) {
    hash.update(JSON.stringify([frame.rows, frame.cols, frame.channels, frame.data.constructor.name]))
    hash.update(new Uint8Array(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength))
  }
  return hash.digest('hex')
}
/** Reuse a reference only when its decoded source pixels, layout and algorithm revision match. */
export function referenceFor(shot: string, frames: Raster[], out: string): Reference {
  const identity = referenceIdentity(shot, frames)
  const path = join(out, 'wasm-reference.npz'), metadata = join(out, 'wasm-reference.json'), shape = [frames.length, frames[0].rows, frames[0].cols, frames[0].channels]
  if (existsSync(path) && existsSync(metadata)) {
    const meta = JSON.parse(readFileSync(metadata, 'utf8')) as { identity?: string }
    if (meta.identity === identity) {
      console.log('Reusing the reference for these exact source pixels')
      const data = readNpz(path), raw = data.spots.data as Float64Array, spots: Move[] = Array.from({ length: frames.length }, (_, i) => [raw[i * 2], raw[i * 2 + 1]])
      const odd = frames.map((frame, i) => ({ rows: frame.rows, cols: frame.cols, channels: 1, data: (data.odd.data as Uint8Array).slice(i * frame.rows * frame.cols, (i + 1) * frame.rows * frame.cols) }))
      return { spots, plate: asRaster(data.plate) as Raster<Uint16Array>, seen: asRaster(data.seen) as Raster<Int32Array>, sampled: asRaster(data.sampled) as Raster<Int32Array>, agree: asRaster(data.agree) as Raster<Int32Array>, odd }
    }
  }
  let spots = placesOf(cameraPath(frames)), { plate, seen } = buildPlate(frames, spots)
  console.log('Reference initial plate complete')
  for (let i = 0; i < 2; i++) { spots = refine(frames, spots, plate); ({ plate, seen } = buildPlate(frames, spots)); console.log(`Reference refinement ${i + 1}/2`) }
  patchRim(frames, spots, plate, seen); ({ plate, seen, spots } = cropToSeen(plate, seen, spots))
  let odd = strangers(frames, spots, plate)
  for (let i = 0; i < 4; i++) { ({ plate, seen } = buildPlate(frames, spots, { masks: odd, shape: [plate.rows, plate.cols] })); odd = strangers(frames, spots, plate); console.log(`Reference settling ${i + 1}/4`) }
  const counts = agreement(frames, spots, plate), allOdd = new Uint8Array(frames.length * frames[0].rows * frames[0].cols)
  odd.forEach((mask, i) => allOdd.set(mask.data, i * mask.data.length))
  mkdirSync(out, { recursive: true })
  writeNpz(path, { spots: { shape: [frames.length, 2], data: Float64Array.from(spots.flat()), dtype: '<f8' }, plate: asNpy(plate), seen: asNpy(seen), sampled: asNpy(counts.seen), agree: asNpy(counts.agree), odd: { shape: shape.slice(0, 3), data: allOdd, dtype: '|b1' } })
  writeFileSync(metadata, JSON.stringify({ shot, shape, identity }, null, 2) + '\n')
  return { spots, plate, seen, sampled: counts.seen, agree: counts.agree, odd }
}
/** Painted-area populations used to distinguish scenery, drift, unsupported areas and redundant painting. */
export interface Totals { painted: number; scenery: number; drift: number; blind: number; useless: number }
const rounded = (v: number, digits: number) => roundEven(v * 10 ** digits) / 10 ** digits
/** Convert raw populations to comparable whole-frame and painted-area shares. */
export function sharesOf(totals: Totals, frames: number, size: number): Record<string, number> {
  const total = frames * size, painted = Math.max(totals.painted, 1)
  return { painted: rounded(totals.painted / total, 5), scenery: rounded(totals.scenery / total, 5), drift: rounded(totals.drift / total, 5), blind: rounded(totals.blind / total, 5), leak: rounded((totals.scenery + totals.drift) / painted, 4), useless: rounded(totals.useless / painted, 4) }
}
/** Run alpha-aware recomposition and optional reference-based population controls for every frame. */
export function runScore(manifestPath: string, options: { output?: string; reference?: Reference; recompositionOnly?: boolean } = {}): Record<string, unknown> {
  const out = dirname(manifestPath), scene = JSON.parse(readFileSync(manifestPath, 'utf8')) as Scene
  const output = resultDirectory(out, options.output), { frames } = readShot(join(ROOT, 'work/shots', scene.shot), scene.frames)
  if (frames.length !== scene.frames) throw new Error('Source frame count differs from manifest')
  const plate = readPlate(join(out, scene.plate.file)), { pieces, used } = paintedBy(out, scene.layers)
  const held = options.recompositionOnly ? undefined : options.reference ?? referenceFor(scene.shot, frames, output)
  const reference = held ? asCodes(held.plate) : undefined, envelope = held ? envelopeOf(held.sampled, held.agree) : undefined
  const speaks = held && envelope ? mapImage(held.seen, Uint8Array, (v, i) => Number(v >= 10 && (!!envelope.contradicted.data[i] || !envelope.envelope.data[i]))) : undefined
  const arms = ['everything', 'the whole envelope', "the reference's residual", basename(out)]
  const totals = arms.map((): Totals => ({ painted: 0, scenery: 0, drift: 0, blind: 0, useless: 0 }))
  const comparisonRows: { frame: number; bare: ErrorCounts; recomposed: ErrorCounts }[] = [], middles: number[] = [], missedError: number[] = []
  let missedAll = 0, missedHit = 0, missedComparable = 0, missedUnknown = 0
  for (let index = 0; index < frames.length; index++) {
    const frame = frames[index], original = asCodes(frame), bare = samplePlate(plate.color, plate.alpha, ...scene.plate.at[index], frame.rows, frame.cols)
    const composed = composePieces(bare.color, bare.alpha, pieces.get(index) ?? [])
    const scored = comparableErrors(composed.picture, composed.alpha, original), bareRow = comparableErrors(bare.color, bare.alpha, original).counts
    comparisonRows.push({ frame: index, bare: bareRow, recomposed: scored.counts }); if (scored.counts.median !== null) middles.push(scored.counts.median)
    if (held && reference && envelope && speaks) {
      const window = viewOf(reference, ...held.spots[index], frame.rows, frame.cols), can = maskView(speaks, held.spots[index], frame.rows, frame.cols), env = maskView(envelope.envelope, held.spots[index], frame.rows, frame.cols)
      const allowance = toleranceOf(bare.color), masks = [undefined, env, held.odd[index], composed.painted]
      let missedSum = 0, missedCount = 0
      for (let i = 0; i < composed.alpha.data.length; i++) {
        let error = 0, idleError = 0
        for (let c = 0; c < 3; c++) { error = Math.max(error, Math.abs(Math.fround(window.data[i * 3 + c] - original.data[i * 3 + c]))); idleError = Math.max(idleError, Math.abs(Math.fround(bare.color.data[i * 3 + c] - original.data[i * 3 + c]))) }
        const matches = error <= 3, idle = bare.alpha.data[i] === 1 && idleError <= allowance.data[i]
        masks.forEach((mask, k) => { if (!mask || mask.data[i]) {
          const t = totals[k]; t.painted++; if (can.data[i] && matches) { if (env.data[i]) t.drift++; else t.scenery++ }
          if (env.data[i] && !can.data[i]) t.blind++; if (idle) t.useless++
        } })
        if (held.odd[index].data[i]) { missedAll++; if (!composed.painted.data[i]) { missedHit++; if (composed.alpha.data[i] === 1) { missedComparable++; missedSum += scored.error.data[i]; missedCount++ } else missedUnknown++ } }
      }
      if (missedCount) missedError.push(missedSum / missedCount)
    }
    if ((index + 1) % 20 === 0) console.log(`Scored ${index + 1}/${frames.length}`)
  }
  const comparable = comparisonRows.reduce((s, r) => s + r.recomposed.interior_comparable_pixels, 0), unknown = comparisonRows.reduce((s, r) => s + r.recomposed.unknown_pixels, 0)
  const report = { ...(held ? sharesOf(totals[3], frames.length, frames[0].rows * frames[0].cols) : {}), name: basename(out), layers: scene.layers.length, states: used.length, used_once: used.filter(n => n === 1).length,
    per_state: rounded(used.reduce((a, b) => a + b, 0) / Math.max(used.length, 1), 2), recompose_median: middles.length ? rounded(median(middles.slice()), 3) : null, recompose_worst: middles.length ? rounded(Math.max(...middles), 3) : null,
    over10: comparable ? rounded(comparisonRows.reduce((s, r) => s + r.recomposed.over10_count, 0) / comparable, 5) : null, over30: comparable ? rounded(comparisonRows.reduce((s, r) => s + r.recomposed.over30_count, 0) / comparable, 5) : null,
    ...(held ? { missed: rounded(missedHit / Math.max(missedAll, 1), 4), missed_error: missedError.length ? rounded(missedError.reduce((a, b) => a + b, 0) / missedError.length, 2) : null, missed_comparable_pixels: missedComparable, missed_unknown_pixels: missedUnknown, controls: Object.fromEntries(arms.slice(0, 3).map((arm, i) => [arm, sharesOf(totals[i], frames.length, frames[0].rows * frames[0].cols)])) } : {}),
    plate_hole: interiorHoles(plate.alpha), plate_unknown_pixels: plate.alpha.data.reduce((s, v) => s + Number(v < 1), 0), total_pixels: frames.length * frames[0].rows * frames[0].cols, comparable_pixels: frames.length * frames[0].rows * frames[0].cols - unknown, unknown_pixels: unknown, interior_comparable_pixels: comparable, frames_without_comparable_interior: frames.length - middles.length, comparison_rows: comparisonRows,
    rgb_error_scope: 'only opacity==1; unknown excluded from RGB scores, counted explicitly', reference_controls: !!held }
  mkdirSync(output, { recursive: true }); writeFileSync(join(output, 'wasm-scores.json'), JSON.stringify(report, null, 1) + '\n')
  return report
}
if (isMain(import.meta.url)) {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: { out: { type: 'string' }, 'recomposition-only': { type: 'boolean' } } })
  if (!positionals[0]) throw new Error('Usage: score.ts path/to/layers.json [--recomposition-only]')
  const result = runScore(positionals[0], { output: values.out, recompositionOnly: values['recomposition-only'] })
  console.log(JSON.stringify({ median: result.recompose_median, worst: result.recompose_worst, unknown_pixels: result.unknown_pixels }))
}
