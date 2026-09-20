import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, symlinkSync, mkdirSync, writeFileSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { raster, mapImage, writeImage, readImage } from './wasm.ts'
import { statePaths, type Scene } from './layer_files.ts'
import { RESULT_ROOT, resultDirectory, validateResultDirectory } from './result_paths.ts'
import { transparentPlate } from './plate_alpha.ts'
import { composePieces, comparableErrors, interiorHoles, referenceIdentity } from './score.ts'
import { median } from './reconstruct.ts'
import { metrics, comparisonFrame, runComparison } from './compare_layers.ts'
import { thumbnail } from './sheets.ts'
import { plateSeen, screenSupport, errorStats, frameBins, runSupport } from './support_diagnostic.ts'

test('result paths use only the three stable folders', () => {
  assert.equal(resultDirectory(RESULT_ROOT), join(RESULT_ROOT, 'aligned'))
  for (const child of ['', 'run', '..trial', 'aligned/nested', 'diagnostics/version']) assert.throws(() => validateResultDirectory(join(RESULT_ROOT, child)))
  for (const child of ['original', 'aligned', 'diagnostics']) assert.equal(validateResultDirectory(join(RESULT_ROOT, child)), join(RESULT_ROOT, child))
})
test('declared drawing paths reject duplicates, parent paths and dangling outward symlinks', () => {
  const root = mkdtempSync(join(tmpdir(), 'cadence-paths-'))
  try {
    const layer = { layer: 1, states: 1, placements: [] }
    assert.deepEqual(statePaths(root, layer), [join(root, 'layer-1/state-000.png')])
    for (const name of ['../outside.png', '/tmp/outside.png', 'not.txt', '']) assert.throws(() => statePaths(root, { ...layer, files: [name] }))
    symlinkSync('/tmp/cadence-nonexistent-outside.png', join(root, 'linked.png'))
    assert.throws(() => statePaths(root, { ...layer, files: ['linked.png'] }))
    assert.throws(() => statePaths(root, { ...layer, states: 2, files: ['one.png', 'one.png'] }))
  } finally { rmSync(root, { recursive: true, force: true }) }
})
test('median agrees with sorted order statistics for odd, even, repeated and reverse inputs', () => {
  for (let n = 1; n <= 97; n++) {
    const data = Array.from({ length: n }, (_, i) => (i * 1347 + n * 97) % 53).reverse(), sorted = [...data].sort((a, b) => a - b)
    assert.equal(median(data), n % 2 ? sorted[Math.floor(n / 2)] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2)
  }
  assert.ok(Number.isNaN(median([])))
})
test('reference cache identity changes with source pixels, order, layout, dtype and shot', () => {
  const first = raster(2, 3, 1, Uint16Array), second = raster(2, 3, 1, Uint16Array)
  first.data.fill(7); second.data.fill(9)
  const identity = referenceIdentity('clip', [first, second])
  assert.equal(referenceIdentity('clip', [mapImage(first, Uint16Array), mapImage(second, Uint16Array)]), identity)
  assert.notEqual(referenceIdentity('clip', [second, first]), identity)
  assert.notEqual(referenceIdentity('other', [first, second]), identity)
  assert.notEqual(referenceIdentity('clip', [{ ...first, rows: 3, cols: 2 }, second]), identity)
  assert.notEqual(referenceIdentity('clip', [mapImage(first, Uint8Array), second]), identity)
  first.data[2]++
  assert.notEqual(referenceIdentity('clip', [first, second]), identity)
  assert.throws(() => referenceIdentity('empty', []), /at least one/)
})
test('soft alpha over unknown background remains unscored until fully observed', () => {
  const state = raster(1, 2, 4, Uint16Array); state.data.fill(20 * 257); state.data[3] = 32768; state.data[7] = 65535
  const base = raster(1, 2, 3, Float32Array), opacity = raster(1, 2, 1, Float32Array), original = mapImage(base, Float32Array, () => 20)
  const result = composePieces(base, opacity, [[state, 0, 0]]), score = comparableErrors(result.picture, result.alpha, original, 0)
  assert.ok(Number.isNaN(score.error.data[0])); assert.equal(score.error.data[1], 0)
  assert.equal(score.counts.total_pixels, 2); assert.equal(score.counts.comparable_pixels, 1); assert.equal(score.counts.unknown_pixels, 1)
  const unknown = comparableErrors(base, opacity, original, 0)
  assert.equal(unknown.counts.median, null); assert.equal(unknown.counts.unknown_pixels, 2)
})
test('negative placements clip soft drawings without making opaque black into a hole', () => {
  const state = raster(1, 2, 4, Uint8Array); state.data.fill(100); state.data[3] = state.data[7] = 128
  const color = raster(1, 2, 3, Float32Array), alpha = raster(1, 2, 1, Float32Array); color.data.fill(10); alpha.data.fill(1)
  const result = composePieces(color, alpha, [[state, -1, 0]])
  assert.ok(Math.abs(result.picture.data[0] - (100 * 128 / 255 + 10 * 127 / 255)) < .00001)
  assert.equal(result.picture.data[3], 10); assert.deepEqual([...result.painted.data], [1, 0]); assert.equal(interiorHoles(alpha), 0)
})
test('unmeasured contested pixels are transparent while observed black stays present', () => {
  const plate = raster(1, 4, 3, Uint16Array), contested = raster(1, 4, 1, Uint8Array), seen = raster(1, 4, 1, Int32Array)
  contested.data.set([1, 1, 1, 0]); seen.data.set([-1, 0, 1, -1])
  const result = transparentPlate(plate, contested, seen)
  assert.deepEqual([...result.unknown.data], [1, 1, 0, 0]); assert.deepEqual([3, 7, 11, 15].map(i => result.image.data[i]), [0, 0, 65535, 65535])
})
function repeated(values: number[]) {
  const out = raster(1, values.length, 3, Float32Array)
  values.forEach((v, i) => out.data.fill(v, i * 3, i * 3 + 3)); return out
}
test('comparison keeps strict crossings, healed pixels and newly observed errors distinct', () => {
  const row = metrics(repeated([0, 0, 0, 0]), repeated([10, 30, 31, 20]), repeated([11, 30, 20, 31]))
  assert.equal(row.before_mean_max_channel_error, 22.75); assert.equal(row.after_mean_max_channel_error, 23)
  assert.equal(row.new_bad_over10, 1); assert.equal(row.new_bad_over30, 1); assert.equal(row.healed_over30, 1); assert.equal(row.positive_error_increase_sum, 12)
  const ba = raster(1, 6, 1, Float32Array), aa = raster(1, 6, 1, Float32Array)
  ba.data.set([0, .5, 0, .5, 1, 0]); aa.data.set([1, 1, 1, 1, 1, .5])
  const added = metrics(repeated([0, 0, 0, 0, 0, 0]), repeated([0, 0, 0, 0, 0, 0]), repeated([0, 10, 30, 31, 100, 200]), ba, aa)
  assert.equal(added.newly_observed_pixels, 4); assert.equal(added.newly_observed_error_sum, 71); assert.equal(added.newly_observed_mean_max_channel_error, 17.75); assert.equal(added.compared_pixels, 1)
})
test('thumbnail resizing cannot leak hidden RGB across a transparent edge', () => {
  for (const Type of [Uint8Array, Uint16Array]) {
    const image = raster<Uint8Array | Uint16Array>(1, 2, 4, Type); image.data.set([255, 0, 0, 0, 0, 0, 255, 255].map(v => v * (Type === Uint16Array ? 257 : 1)))
    const output = thumbnail(image, [1, 1])
    assert.deepEqual([...output.data], [80, 80, 208])
  }
})
test('support requires all interpolation taps and includes unknown pixels in every denominator', () => {
  const seen = plateSeen([[.5, 0]], [2, 3], [2, 5])
  assert.deepEqual([...seen.data], [0, 1, 1, 0, 0, 0, 1, 1, 0, 0])
  const counts = raster(1, 3, 1, Int32Array); counts.data.set([20, 19, 20])
  const sampled = screenSupport(counts, [.5, 0], [1, 3]); assert.deepEqual([...sampled.high.data], [0, 0, 0])
  const error = raster(1, 4, 1, Float32Array); error.data.set([4, 10, 31, NaN])
  const mask = raster(1, 4, 1, Uint8Array); mask.data.fill(1)
  assert.deepEqual(errorStats(error, mask), { pixels: 4, comparable_pixels: 3, unknown_pixels: 1, sum_max_channel_error: 45, max_error: 31, over4: 2, over10: 1, over30: 1 })
  const bins = frameBins(error, error, mask, mapImage(mask, Float32Array))
  assert.equal(Object.values(bins).reduce((s, b) => s + b.bare.pixels, 0), 4)
})
test('real ffmpeg comparison validates all three frame timestamps and leaves source files unchanged', async () => {
  const root = mkdtempSync(join(tmpdir(), 'cadence-video-')), shot = join(root, 'clip'), layers = join(root, 'layers'), out = join(root, 'review')
  try {
    mkdirSync(shot); mkdirSync(layers)
    const frame = raster(3, 4, 3, Uint16Array); frame.data.fill(100 * 257)
    for (let i = 0; i < 3; i++) writeImage(join(shot, `f${String(i).padStart(5, '0')}.png`), frame)
    writeImage(join(layers, 'plate.png'), frame)
    const scene: Scene = { shot: 'clip', frames: 3, size: [4, 3], plate: { file: 'plate.png', at: [[0, 0], [0, 0], [0, 0]] }, layers: [] }, path = join(layers, 'layers.json')
    writeFileSync(path, JSON.stringify(scene)); const original = readFileSync(path)
    const report = await runComparison(shot, path, path, { output: out, panelWidth: 64, hideBaseline: false })
    assert.equal(report.frame_count, 3); assert.equal((report.movie as { clock_verified: boolean }).clock_verified, true)
    assert.equal((report.totals as Record<string, number>).after_error_sum, 0); assert.ok(readFileSync(path).equals(original))
    const still = readImage(join(out, 'wasm-worst-new-damage.png')); assert.deepEqual([still.rows, still.cols], [35, 12])
    const support = runSupport(shot, path, out)
    const totals = support.totals as Record<string, { bare: { pixels: number }; recomposed: { pixels: number } }>
    assert.equal(Object.values(totals).reduce((sum, row) => sum + row.bare.pixels, 0), 36)
    assert.equal(Object.values(totals).reduce((sum, row) => sum + row.recomposed.pixels, 0), 36)
  } finally { rmSync(root, { recursive: true, force: true }) }
})
