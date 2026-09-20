/** Observed-data alpha and premultiplied compositing; absent artwork stays transparent. */
import { createHash, randomUUID } from 'node:crypto'
import { readFileSync, writeFileSync, renameSync, rmSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { type Raster, raster, readImage, writeImage, mapImage, remap, isMain } from './wasm.ts'
import { sampleMap } from './reconstruct.ts'
import { readNpz, asRaster } from './numpy.ts'
import { realPath } from './result_paths.ts'
import type { Scene } from './layer_files.ts'

/** Premultiplied BGR in 0..255 codes and independent 0..1 data coverage. */
export interface AlphaImage { color: Raster<Float32Array>; alpha: Raster<Float32Array> }
/** Convert an 8/16-bit BGR(A) image to premultiplied float32 colour and alpha. */
export function premultiply(image: Raster): AlphaImage {
  if (![3, 4].includes(image.channels) || !(image.data instanceof Uint8Array || image.data instanceof Uint16Array)) throw new TypeError('Expected 8/16-bit BGR or BGRA image')
  const max = image.data instanceof Uint16Array ? 65535 : 255
  const color = raster(image.rows, image.cols, 3, Float32Array), alpha = raster(image.rows, image.cols, 1, Float32Array)
  for (let i = 0; i < alpha.data.length; i++) {
    alpha.data[i] = image.channels === 4 ? image.data[i * 4 + 3] / max : 1
    for (let c = 0; c < 3; c++) color.data[i * 3 + c] = Math.fround(image.data[i * image.channels + c] / (max / 255)) * alpha.data[i]
  }
  return { color, alpha }
}
/** Read a plate preserving alpha and eliminating hidden RGB before interpolation. */
export function readPlate(path: string): AlphaImage { return premultiply(readImage(path)) }
/** Sample premultiplied colour and coverage together with a zero border. */
export function samplePlate(color: Raster<Float32Array>, alpha: Raster<Float32Array>, x: number, y: number, height: number, width: number): AlphaImage {
  const [mx, my] = sampleMap([-x, -y], 0, width, 0, height)
  return { color: remap(color, mx, my) as Raster<Float32Array>, alpha: remap(alpha, mx, my) as Raster<Float32Array> }
}
/** Paint a straight-alpha 8/16-bit BGRA drawing over a premultiplied destination in place. */
export function overState(color: Raster<Float32Array>, opacity: Raster<Float32Array>, state: Raster, x: number, y: number): void {
  if (state.channels !== 4 || !(state.data instanceof Uint8Array || state.data instanceof Uint16Array)) throw new TypeError('8/16-bit BGRA state required')
  if (!Number.isInteger(x) || !Number.isInteger(y)) throw new RangeError('Integer placement required')
  const x0 = Math.max(0, x), y0 = Math.max(0, y), x1 = Math.min(color.cols, x + state.cols), y1 = Math.min(color.rows, y + state.rows)
  const max = state.data instanceof Uint16Array ? 65535 : 255
  for (let py = y0; py < y1; py++) for (let px = x0; px < x1; px++) {
    const i = py * color.cols + px, j = (py - y) * state.cols + px - x
    const a = Math.fround(state.data[j * 4 + 3] / max), inverse = Math.fround(1 - a)
    for (let c = 0; c < 3; c++) {
      const rgb = Math.fround(state.data[j * 4 + c] / (max / 255))
      color.data[i * 3 + c] = Math.fround(rgb * a) + Math.fround(color.data[i * 3 + c] * inverse)
    }
    opacity.data[i] = a + Math.fround(opacity.data[i] * inverse)
  }
}
/** Composite a premultiplied image onto the standard 12px gray checkerboard. */
export function checkerboard(color: Raster<Float32Array>, opacity: Raster<Float32Array>): Raster<Float32Array> {
  return mapImage(color, Float32Array, (v, i) => {
    const p = Math.floor(i / 3), x = p % color.cols, y = Math.floor(p / color.cols)
    const gray = (Math.floor(x / 12) + Math.floor(y / 12)) % 2 ? 208 : 160
    return v + Math.fround(gray * Math.fround(1 - opacity.data[p]))
  })
}
/** Clear colour and alpha where contested plate pixels have no observed background sample. */
export function transparentPlate(plate: Raster, contested: Raster<Uint8Array>, clearSeen: Raster<Int32Array>): {
  image: Raster<Uint16Array>; unknown: Raster<Uint8Array>
} {
  if (!(plate.data instanceof Uint16Array) || ![3, 4].includes(plate.channels)) throw new TypeError('16-bit BGR/BGRA plate required')
  if (contested.rows !== plate.rows || contested.cols !== plate.cols || clearSeen.rows !== plate.rows || clearSeen.cols !== plate.cols || clearSeen.data.some(v => v < -1)) throw new Error('Plate-sized contested mask and clear-seen evidence required')
  const unknown = mapImage(contested, Uint8Array, (v, i) => Number(!!v && clearSeen.data[i] <= 0)), image = raster(plate.rows, plate.cols, 4, Uint16Array)
  for (let i = 0; i < unknown.data.length; i++) if (!unknown.data[i]) {
    for (let c = 0; c < 3; c++) image.data[i * 4 + c] = plate.data[i * plate.channels + c]
    image.data[i * 4 + 3] = plate.channels === 4 ? plate.data[i * 4 + 3] : 65535
  }
  return { image, unknown }
}
/** Add observed-data alpha to a generated plate after checking camera poses and lossless round-trip. */
export function markMissing(directory: string, prefix = ''): Record<string, unknown> {
  directory = realPath(directory)
  const scenePath = join(directory, `${prefix}layers.json`), raw = readFileSync(scenePath), scene = JSON.parse(raw.toString()) as Scene
  const platePath = realPath(join(directory, scene.plate.file)), evidencePath = join(directory, `${prefix}plate-evidence.npz`)
  if (dirname(platePath) !== directory) throw new Error('Plate must be inside extraction directory')
  const evidence = readNpz(evidencePath, ['contested', 'clear_seen', 'spots'])
  const spots = evidence.spots
  if (spots.shape.length !== 2 || spots.shape[0] !== scene.frames || spots.shape[1] !== 2 || scene.plate.at.length !== scene.frames || scene.plate.at.some((m, i) => m.length !== 2 || m.some((v, j) => !Number.isFinite(v) || !Number.isFinite(Number(spots.data[i * 2 + j])) || Math.abs(v - Number(spots.data[i * 2 + j])) > .005001))) throw new Error('Plate evidence and manifest camera poses differ')
  const contested = asRaster(evidence.contested) as Raster<Uint8Array>, counts = asRaster(evidence.clear_seen) as Raster<Int32Array>
  const { image } = transparentPlate(readImage(platePath), contested, counts), temporary = join(directory, `.plate-${randomUUID()}.png`)
  try {
    writeImage(temporary, image)
    const roundtrip = readImage(temporary)
    if (roundtrip.data.length !== image.data.length || roundtrip.data.some((v, i) => v !== image.data[i])) throw new Error('Transparent plate did not round trip exactly')
    if (!readFileSync(scenePath).equals(raw)) throw new Error('Manifest changed during alpha export')
    renameSync(temporary, platePath)
  } finally { rmSync(temporary, { force: true }) }
  const count = (fn: (v: number, i: number) => boolean) => contested.data.reduce((sum, v, i) => sum + Number(fn(v, i)), 0)
  const digest = (p: string) => createHash('sha256').update(readFileSync(p)).digest('hex')
  const report = { status: 'observed_background_alpha', plate: platePath,
    transparent_pixels: count((_, i) => image.data[i * 4 + 3] === 0), zero_clear_pixels: count((v, i) => !!v && counts.data[i] === 0),
    unmeasured_contested_pixels: count((v, i) => !!v && counts.data[i] === -1), one_to_nine_clear_pixels: count((v, i) => !!v && counts.data[i] >= 1 && counts.data[i] < 10),
    rule: 'transparent where contested and clear_seen<=0; -1 is unmeasured, not zero observations',
    limitation: 'Coverage follows inferred layer masks, not ground truth. Nonzero alpha does not guarantee correct background separation; 1-9 clear views remain low confidence.',
    synthesized_pixels: 0, foreground_and_manifest_unchanged: true, evidence_sha256: digest(evidencePath), plate_sha256: digest(platePath) }
  writeFileSync(join(directory, `${prefix}plate-support.json`), JSON.stringify(report, null, 2) + '\n')
  return report
}
if (isMain(import.meta.url)) console.log(JSON.stringify(markMissing(process.argv[2])))
