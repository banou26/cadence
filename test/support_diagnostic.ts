/** Audit geometric observations, alpha coverage and reconstruction errors from saved layers. */
import { mkdirSync, readdirSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { parseArgs } from 'node:util'
import { cv, type Raster, raster, mapImage, remap, isMain } from './wasm.ts'
import { type Move } from './playground.ts'
import { sampleMap, take } from './reconstruct.ts'
import { readPlate, samplePlate, overState } from './plate_alpha.ts'
import { manifest } from './compare_layers.ts'
import { requireValue, integer, picture, digest, verify, reviewOutputs, imageCache } from './io.ts'
import { resultDirectory, realPath } from './result_paths.ts'
import { writeNpz, asNpy } from './numpy.ts'
export { digest, verify, integer, picture }

/** Count fully observed plate samples from geometry alone, including fractional source borders. */
export function plateSeen(spots: Move[], frameShape: [number, number], plateShape: [number, number]): Raster<Int32Array> {
  const seen = raster(...plateShape, 1, Int32Array), ones = raster(...frameShape, 1, Float32Array); ones.data.fill(1)
  for (const spot of spots) {
    const x0 = Math.max(0, Math.floor(spot[0])), y0 = Math.max(0, Math.floor(spot[1])), x1 = Math.min(seen.cols, Math.floor(spot[0]) + ones.cols + 2), y1 = Math.min(seen.rows, Math.floor(spot[1]) + ones.rows + 2)
    if (x1 <= x0 || y1 <= y0) continue
    const { whole } = take(ones, ...sampleMap(spot, x0, x1, y0, y1))
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) seen.data[y * seen.cols + x] += whole.data[(y - y0) * whole.cols + x - x0]
  }
  return seen
}
/** Require every bilinear tap to have twenty observations; report geometric coverage independently. */
export function screenSupport(seen: Raster<Int32Array>, spot: Move, shape: [number, number]): { high: Raster<Uint8Array>; whole: Raster<Uint8Array> } {
  const [mx, my] = sampleMap([-spot[0], -spot[1]], 0, shape[1], 0, shape[0]), ones = raster(seen.rows, seen.cols, 1, Float32Array); ones.data.fill(1)
  return { high: mapImage(remap(mapImage(seen, Float32Array, v => Number(v >= 20)), mx, my), Uint8Array, v => Number(v === 1)), whole: mapImage(remap(ones, mx, my), Uint8Array, v => Number(v > .999)) }
}
/** Composite a saved state while accumulating painted alpha and fully restored observation support. */
export function alphaOver(image: Raster<Float32Array>, opacity: Raster<Float32Array>, painted: Raster<Float32Array>, supported: Raster<Uint8Array>, state: Raster<Uint16Array>, x: number, y: number): void {
  overState(image, opacity, state, x, y)
  for (let py = Math.max(0, y); py < Math.min(image.rows, y + state.rows); py++) for (let px = Math.max(0, x); px < Math.min(image.cols, x + state.cols); px++) {
    const i = py * image.cols + px, j = (py - y) * state.cols + px - x, alpha = Math.fround(state.data[j * 4 + 3] / 65535)
    painted.data[i] = alpha + Math.fround(Math.fround(1 - alpha) * painted.data[i]); if (alpha === 1) supported.data[i] = 1
  }
}
/** Error populations for a selected group, retaining unknown pixels in its denominator. */
export interface ErrorStats { pixels: number; comparable_pixels: number; unknown_pixels: number; sum_max_channel_error: number | null; max_error: number | null; over4: number; over10: number; over30: number }
/** Sum finite errors inside a mask; return null extrema and sum when nothing is comparable. */
export function errorStats(error: Raster, mask: Raster<Uint8Array>): ErrorStats {
  const out: ErrorStats = { pixels: 0, comparable_pixels: 0, unknown_pixels: 0, sum_max_channel_error: null, max_error: null, over4: 0, over10: 0, over30: 0 }
  for (let i = 0; i < mask.data.length; i++) if (mask.data[i]) {
    out.pixels++; const value = error.data[i]
    if (!Number.isFinite(value)) { out.unknown_pixels++; continue }
    out.comparable_pixels++; out.sum_max_channel_error = (out.sum_max_channel_error ?? 0) + value; out.max_error = Math.max(out.max_error ?? -Infinity, value)
    out.over4 += Number(value > 4); out.over10 += Number(value > 10); out.over30 += Number(value > 30)
  }
  return out
}
/** Exhaustive support/painting bins for a frame's bare and recomposed errors. */
export type FrameBins = Record<string, { bare: ErrorStats; recomposed: ErrorStats }>
/** Partition every pixel by observation count and positive foreground alpha. */
export function frameBins(bare: Raster, composed: Raster, high: Raster<Uint8Array>, painted: Raster<Float32Array>): FrameBins {
  const bins: FrameBins = {}
  for (const enough of [false, true]) for (const ink of [false, true]) {
    const mask = mapImage(high, Uint8Array, (v, i) => Number(!!v === enough && (painted.data[i] > 0) === ink))
    bins[`seen_${enough ? 'ge20' : 'lt20'}_${ink ? 'painted' : 'unpainted'}`] = { bare: errorStats(bare, mask), recomposed: errorStats(composed, mask) }
  }
  return bins
}
/** Audit every original frame against saved layers and persist exact support/error maps for selected controls. */
export function runSupport(shot: string, manifestPath: string, output?: string): Record<string, unknown> {
  shot = realPath(shot)
  const pack = manifest(dirname(manifestPath), basename(manifestPath)), out = resultDirectory(dirname(manifestPath), output), count = pack.scene.frames
  const [width, height] = pack.scene.size, sources = readdirSync(shot).filter(n => /^f.*\.png$/.test(n)).sort()
  requireValue(pack.scene.shot === basename(shot) && sources.length === count && sources.every((n, i) => n === `f${String(i).padStart(5, '0')}.png`), 'Source frame roster mismatch')
  const bindings = { ...pack.bindings, ...Object.fromEntries(sources.map(n => [join(shot, n), digest(join(shot, n))])) }
  const selected = [0, 22, 23].filter(i => i < count), names = ['wasm-support-plate-seen.npz', 'wasm-support-report.json', ...selected.map(i => `wasm-support-frame-${String(i).padStart(5, '0')}.npz`)]
  const files = reviewOutputs(out, names, Object.keys(bindings)); mkdirSync(out, { recursive: true })
  pack.states.forEach(p => picture(p, 4)); verify(bindings)
  const plate = readPlate(pack.plate), seen = plateSeen(pack.scene.plate.at, [height, width], [plate.alpha.rows, plate.alpha.cols]), stateImage = imageCache(), outputs: Record<string, string> = {}
  writeNpz(files['wasm-support-plate-seen.npz'], { seen: asNpy(seen) }); outputs[files['wasm-support-plate-seen.npz']] = digest(files['wasm-support-plate-seen.npz'])
  const frames: Record<string, unknown>[] = [], totals: FrameBins = {}
  for (let index = 0; index < count; index++) {
    const source = mapImage(picture(join(shot, sources[index]), 3), Float32Array, v => v / 257)
    requireValue(source.rows === height && source.cols === width, 'Source dimensions disagree with manifest')
    const bare = samplePlate(plate.color, plate.alpha, ...pack.scene.plate.at[index], height, width), screen = screenSupport(seen, pack.scene.plate.at[index], [height, width])
    const plateSupported = mapImage(screen.whole, Uint8Array, (v, i) => Number(!!v && bare.alpha.data[i] === 1)), supported = mapImage(plateSupported, Uint8Array)
    const color = mapImage(bare.color, Float32Array), opacity = mapImage(bare.alpha, Float32Array), painted = raster(height, width, 1, Float32Array)
    for (const [path, x, y] of pack.placements.get(index) ?? []) alphaOver(color, opacity, painted, supported, stateImage(path), x, y)
    for (let i = 0; i < supported.data.length; i++) supported.data[i] = Number(!!supported.data[i] && opacity.data[i] === 1)
    const error = (image: Raster, valid: Raster<Uint8Array>) => mapImage(valid, Float32Array, (v, i) => {
      if (!v) return NaN
      let maximum = 0; for (let c = 0; c < 3; c++) maximum = Math.max(maximum, Math.abs(Math.fround(image.data[i * 3 + c] - source.data[i * 3 + c])))
      return maximum
    })
    const bareError = error(bare.color, plateSupported), composedError = error(color, supported), bins = frameBins(bareError, composedError, screen.high, painted)
    requireValue(Object.values(bins).reduce((sum, b) => sum + b.bare.pixels, 0) === height * width, 'Incomplete pixel denominator')
    const absent = (m: Raster<Uint8Array>) => m.data.reduce((sum, v) => sum + Number(!v), 0)
    frames.push({ frame: index, bins, geometry_unsupported: absent(screen.whole), plate_unsupported: absent(plateSupported), recomposed_unsupported: absent(supported) })
    for (const [name, bin] of Object.entries(bins)) {
      if (!totals[name]) { totals[name] = { bare: { ...bin.bare }, recomposed: { ...bin.recomposed } }; continue }
      for (const arm of ['bare', 'recomposed'] as const) for (const field of Object.keys(bin[arm]) as (keyof ErrorStats)[]) {
        const value = bin[arm][field]
        if (value === null) continue
        totals[name][arm][field] = field === 'max_error' ? Math.max(totals[name][arm][field] ?? -Infinity, value) : (totals[name][arm][field] ?? 0) + value
      }
    }
    if (selected.includes(index)) {
      const path = files[`wasm-support-frame-${String(index).padStart(5, '0')}.npz`]
      writeNpz(path, { seen_ge20: asNpy(screen.high, true), painted_alpha: asNpy(painted), plate_opacity: asNpy(bare.alpha), recomposed_opacity: asNpy(opacity), plate_supported: asNpy(plateSupported, true), recomposed_supported: asNpy(supported, true), bare_error: asNpy(bareError), recomposed_error: asNpy(composedError) }); outputs[path] = digest(path)
    }
    if ((index + 1) % 20 === 0) console.log(`Support ${index + 1}/${count}`)
  }
  verify(bindings); verify(outputs)
  const report = { status: 'complete_source_only_support_diagnostic', shot: pack.scene.shot, size: [width, height], frame_count: count, frames, totals, total_pixels: count * height * width, input_bindings: bindings, output_bindings: outputs, runtime: { opencv: cv.getVersionString(), engine: 'WebAssembly' }, scope: { retiming: false, truth_or_artifact_verdict: false, full_frame_no_border_exclusion: true, error_units: 'maximum absolute BGR-channel difference in 0..255 codes', error_validity: 'only opacity==1 and full sampling support; unknown errors are NaN', witnesses: 20 } }
  writeFileSync(files['wasm-support-report.json'], JSON.stringify(report, null, 2) + '\n'); return report
}
if (isMain(import.meta.url)) {
  const { values } = parseArgs({ options: { shot: { type: 'string' }, layers: { type: 'string' }, out: { type: 'string' } } })
  requireValue(values.shot && values.layers, '--shot and --layers manifest required')
  runSupport(values.shot, values.layers, values.out)
}
