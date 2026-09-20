/** Produce aspect-preserving display sheets from saved artwork without changing the originals. */
import { mkdirSync, writeFileSync } from 'node:fs'
import { dirname, basename, join } from 'node:path'
import { parseArgs } from 'node:util'
import { cv, type Raster, raster, readImage, mapImage, unary, toMat, fromMat, writeImage, isMain } from './wasm.ts'
import { manifest, paste } from './compare_layers.ts'
import { premultiply } from './plate_alpha.ts'
import { roundEven } from './playground.ts'
import { requireValue, digest, verify, reviewOutputs } from './io.ts'
import { resultDirectory } from './result_paths.ts'
import { statePaths } from './layer_files.ts'

/** Standard 12px 8-bit BGR checkerboard for transparent artwork previews. */
export function checkerboard(size: [number, number]): Raster<Uint8Array> {
  const [width, height] = size, result = raster(height, width, 3, Uint8Array)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const value = (Math.floor(x / 12) + Math.floor(y / 12)) % 2 ? 208 : 160
    result.data.fill(value, (y * width + x) * 3, (y * width + x + 1) * 3)
  }
  return result
}
/** Center a drawing on a checkerboard, premultiplying before resizing so hidden RGB never bleeds. */
export function thumbnail(image: Raster, size: [number, number] = [320, 220]): Raster<Uint8Array> {
  requireValue(size.length === 2 && size.every(v => Number.isInteger(v) && v > 0), 'Positive thumbnail size required')
  const [width, height] = size, scale = Math.min(width / image.cols, height / image.rows, 1)
  const w = Math.max(1, roundEven(image.cols * scale)), h = Math.max(1, roundEven(image.rows * scale)), premultiplied = premultiply(image)
  // sheets.py multiplies by a float32 scale before premultiplication. Keep its
  // rounding order so previews at both source depths retain matching pixels.
  const maximum = image.data instanceof Uint16Array ? 65535 : 255, scale32 = Math.fround(255 / maximum)
  for (let i = 0; i < premultiplied.alpha.data.length; i++) for (let c = 0; c < 3; c++) premultiplied.color.data[i * 3 + c] = Math.fround(image.data[i * image.channels + c] * scale32) * premultiplied.alpha.data[i]
  const resize = (a: Raster) => unary(a, (src, dst) => cv.resize(src, dst, { width: w, height: h }, 0, 0, cv.INTER_AREA))
  const color = resize(premultiplied.color), alpha = resize(premultiplied.alpha), result = checkerboard(size), x = Math.floor((width - w) / 2), y = Math.floor((height - h) / 2)
  for (let py = 0; py < h; py++) for (let px = 0; px < w; px++) {
    const source = py * w + px, dest = (py + y) * width + px + x
    for (let c = 0; c < 3; c++) result.data[dest * 3 + c] = Math.max(0, Math.min(255, roundEven(Math.fround(color.data[source * 3 + c] + Math.fround(result.data[dest * 3 + c] * Math.fround(1 - alpha.data[source]))))))
  }
  return result
}
/** Write prefixed background and per-layer state sheets, including unused declared drawings. */
export function runSheets(manifestPath: string, output?: string, columns = 3): Record<string, unknown> {
  const root = dirname(manifestPath), pack = manifest(root, basename(manifestPath)), out = resultDirectory(root, output)
  requireValue(Number.isInteger(columns) && columns >= 1 && columns <= 6, 'Columns must be an integer between 1 and 6')
  const names = ['wasm-sheets-background.png', 'wasm-sheets-report.json', ...pack.scene.layers.map(l => `wasm-sheets-layer-${String(l.layer).padStart(3, '0')}.png`)]
  const files = reviewOutputs(out, names, Object.keys(pack.bindings)), outputs: Record<string, string> = {}, records: Record<string, unknown>[] = []
  mkdirSync(out, { recursive: true })
  const save = (name: string, image: Raster) => { writeImage(files[name], image); outputs[files[name]] = digest(files[name]); return { path: files[name], sha256: outputs[files[name]], width: image.cols, height: image.rows, dtype: 'uint8' } }
  const background = save('wasm-sheets-background.png', thumbnail(readImage(pack.plate), [1280, 720]))
  for (const layer of pack.scene.layers) {
    const paths = statePaths(root, layer), cols = Math.min(columns, Math.max(1, paths.length)), rows = Math.max(1, Math.ceil(paths.length / cols))
    const sheet = raster(44 + rows * 256, 10 + cols * 330, 3, Uint8Array); sheet.data.fill(38)
    const states: Record<string, unknown>[] = [], labels: { text: string; x: number; y: number; scale: number }[] = [{ text: `Layer ${layer.layer} | ${paths.length} saved states`, x: 10, y: 24, scale: .6 }]
    paths.forEach((path, state) => {
      const image = readImage(path); requireValue(image.channels === 4, 'Four-channel drawing required')
      const x = 10 + state % cols * 330, y = 44 + Math.floor(state / cols) * 256, uses = layer.placements.filter(p => p.state === state).length
      paste(sheet, thumbnail(image), x, y)
      labels.push({ text: `State ${String(state).padStart(3, '0')} | uses ${uses} | ${image.cols}x${image.rows}`, x, y: y + 239, scale: .43 })
      states.push({ state, use_count: uses, source: { path, sha256: digest(path), width: image.cols, height: image.rows, dtype: image.data instanceof Uint16Array ? 'uint16' : 'uint8' } })
    })
    if (!paths.length) labels.push({ text: 'No saved states', x: 10, y: 70, scale: .5 })
    using mat = toMat(sheet)
    for (const label of labels) cv.putText(mat, label.text, { x: label.x, y: label.y }, cv.FONT_HERSHEY_SIMPLEX, label.scale, [235, 235, 235, 0], 1, cv.LINE_AA)
    records.push({ layer: layer.layer, states, sheet: save(`wasm-sheets-layer-${String(layer.layer).padStart(3, '0')}.png`, fromMat(mat)) })
  }
  verify(pack.bindings); verify(outputs)
  const report = { status: 'complete_wasm_layer_display_sheets', shot: pack.scene.shot, source_manifest: pack.path, source_bindings: pack.bindings, output_bindings: outputs, plate: background, layers: records,
    state_count: pack.states.length, display_scope: '8-bit aspect-preserving thumbnails over a gray checkerboard; original 8/16-bit files unchanged', alpha: 'premultiplied color and alpha resized before checkerboard composition', inference: false, quality_claim: false, runtime: { opencv: cv.getVersionString(), engine: 'WebAssembly' } }
  writeFileSync(files['wasm-sheets-report.json'], JSON.stringify(report, null, 2) + '\n'); return report
}
if (isMain(import.meta.url)) {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: { out: { type: 'string' }, columns: { type: 'string' } } })
  requireValue(positionals[0], 'Usage: sheets.ts path/to/layers.json [--out directory]')
  console.log(JSON.stringify(runSheets(positionals[0], values.out, Number(values.columns ?? 3))))
}
