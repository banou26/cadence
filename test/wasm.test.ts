import { test } from 'node:test'
import assert from 'node:assert/strict'
import { join } from 'node:path'
import { readFileSync } from 'node:fs'
import { cv, ROOT, type Raster, readImage, mapImage, crop, smooth, shift, distanceTransform, toMat, fromMat } from './wasm.ts'
import { readNpz, asRaster, encodeNpy, decodeNpy, asNpy } from './numpy.ts'
import { flatRegions } from './playground.ts'
import { type Move } from './playground.ts'
import { toleranceOf, fillHoles, growToRegions, buildPlate, agreement, refine, motionBetween, strangers } from './reconstruct.ts'
import { readPlate, samplePlate, overState, checkerboard } from './plate_alpha.ts'
import { splitFrame, localBackgroundClear, gapWithin, contestedOf, fit } from './extract.ts'
import { assign, maskedMotion, planesIn } from './planes.ts'
import { statesInFittedCoordinates } from './state_geometry.ts'

// Frozen native outputs keep ordinary TypeScript tests independent of Python.
// Regenerate explicitly with npm run fixtures:python when updating the oracle.
const folder = join(ROOT, 'test/fixtures/wasm-reference')
const reference = readNpz(join(folder, 'reference.npz'))
const frame = readImage(join(folder, 'frame.png')), rgba = readImage(join(folder, 'rgba.png'))
const ref = (name: string) => asRaster(reference[name])
function near(actual: Raster, name: string, tolerance = 0): void {
  const expected = ref(name)
  assert.deepEqual([actual.rows, actual.cols, actual.channels], [expected.rows, expected.cols, expected.channels], name)
  let max = 0, bad = 0
  for (let i = 0; i < actual.data.length; i++) {
    const delta = Math.abs(actual.data[i] - expected.data[i]); max = Math.max(max, delta)
    if (!(delta <= tolerance || Number.isNaN(actual.data[i]) && Number.isNaN(expected.data[i]))) bad++
  }
  assert.equal(bad, 0, `${name}: ${bad} values differ, maximum ${max}, tolerance ${tolerance}`)
}
test('16-bit PNG and NPY preserve every component', () => {
  const decoded = asRaster(decodeNpy(encodeNpy(asNpy(frame))))
  assert.deepEqual(decoded.data, frame.data)
  assert.ok(frame.data instanceof Uint16Array)
})
test('strided native regions copy their visible pixels without retaining a shared handle', () => {
  using native = toMat(frame), roi = native.roi({ x: 11, y: 7, width: 13, height: 9 })
  assert.equal(roi.isContinuous(), false)
  const copy = fromMat(roi), expected = crop(frame, 11, 7, 13, 9)
  assert.deepEqual(copy.data, expected.data)
  copy.data[0] = 123
  assert.notEqual(roi.data16U[0], 123)
  using empty = new cv.Mat()
  assert.equal(fromMat(empty).data.length, 0)
})
test('grayscale, Gaussian blur, remap and edge tolerance agree with native Python', () => {
  // Native SIMD and WASM accumulate float32 filters in a different order.
  // 0.02 raw 16-bit units is below 0.00008 of an 8-bit colour code.
  near(smooth(frame), 'smooth', .02)
  near(shift(frame, 1.375, -2.125), 'shift')
  near(toleranceOf(frame), 'tolerance', .0001)
  const actual = readImage(join(folder, 'actual.png'))
  near(smooth(actual), 'actual_smooth', .02)
  near(toleranceOf(actual), 'actual_tolerance', .0001)
})
test('connected regions and binary morphology agree with Python', () => {
  const regions = flatRegions(frame), mask = ref('edt_mask') as Raster<Uint8Array>
  near(regions.lines, 'lines'); near(regions.regions, 'regions')
  near(fillHoles(mask), 'filled'); near(growToRegions(frame, mask), 'grown')
})
test('exact distance transform matches SciPy distances and nearest-pixel tie decisions', () => {
  const mask = ref('edt_mask') as Raster<Uint8Array>, { distance, nearest } = distanceTransform(mask)
  assert.deepEqual(distance, reference.edt.data)
  const expected = reference.nearest.data
  for (let i = 0; i < nearest.length; i++) assert.equal(nearest[i], Number(expected[i]) * mask.cols + Number(expected[i + nearest.length]))
})
test('plate temporal median selects the same observed colour and coverage as Python', () => {
  const frames = [0, 1, 2].map(index => {
    const data = (reference.frames.data as Uint16Array).slice(index * frame.data.length, (index + 1) * frame.data.length)
    return { ...frame, data }
  })
  const spots: Move[] = [[0, 0], [1.375, .625], [2.75, 1.25]]
  const { plate, seen } = buildPlate(frames, spots, { band: 17 })
  near(plate, 'plate'); near(seen, 'seen')
  const counts = agreement(frames, spots, plate)
  near(counts.seen, 'sampled'); near(counts.agree, 'agree')
  const refined = refine(frames, spots, plate).flat()
  for (let i = 0; i < refined.length; i++) assert.ok(Math.abs(refined[i] - Number(reference.refined.data[i])) < .0002, `refined placement ${i}`)
  const motion = motionBetween(smooth(frames[0]), smooth(frames[1]))
  // Five pyramid levels amplify float32 correlation roundoff; retain a 0.001px bound.
  motion.forEach((v, i) => assert.ok(Math.abs(v - Number(reference.motion.data[i])) < .001, `motion ${i}: WASM ${v}, Python ${reference.motion.data[i]}`))
  const odd = strangers(frames, spots, plate)
  odd.forEach((mask, k) => assert.deepEqual(mask.data, (reference.strangers.data as Uint8Array).slice(k * mask.data.length, (k + 1) * mask.data.length)))
})
test('premultiplied alpha, clipped placement and checkerboard agree with Python', () => {
  const { color, alpha } = readPlate(join(folder, 'rgba.png'))
  near(color, 'color'); near(alpha, 'alpha')
  const sampled = samplePlate(color, alpha, -1.125, 2.375, 99, 105)
  near(sampled.color, 'sample_color', .00005); near(sampled.alpha, 'sample_alpha', .0000001)
  near(checkerboard(color, alpha), 'checkerboard')
  const rgb = mapImage(color, Float32Array), opacity = mapImage(alpha, Float32Array)
  overState(rgb, opacity, crop(rgba, 0, 0, 17, 13), -3, 7)
  near(rgb, 'over_color'); near(opacity, 'over_alpha')
})
test('foreground split, local evidence, slack comparison and masked template fit match Python', () => {
  const here = ref('here') as Raster<Uint8Array>, trusted = ref('trusted') as Raster<Uint8Array>, window = ref('window')
  const split = splitFrame(frame, window, here, trusted)
  near(split.mark, 'split_mark'); near(split.matches, 'split_matches'); near(split.raw, 'split_raw')
  near(localBackgroundClear(frame, window, here), 'local_clear')
  near(gapWithin(frame, window, 1), 'gap_within')
  near(contestedOf(mapImage(here, Int32Array, () => 25), mapImage(here, Int32Array, v => v ? 2 : 25)), 'contested')
  const placement = fit(frame, crop(frame, 25, 20, 40, 40), crop(here, 25, 20, 40, 40) as Raster<Uint8Array>, 27, 19)
  assert.deepEqual(placement, Array.from(reference.fit.data as Float64Array))
})
test('two-plane assignment and masked motion agree with Python', () => {
  const frames = [0, 1, 2].map(index => ({ ...frame, data: (reference.frames.data as Uint16Array).slice(index * frame.data.length, (index + 1) * frame.data.length) }))
  const spots: Move[] = [[0, 0], [1.375, .625], [2.75, 1.25]], plate = ref('plate')
  const rolled = mapImage(plate, Uint16Array, (_, i) => {
    const c = i % 3, p = Math.floor(i / 3), x = p % plate.cols, y = Math.floor(p / plate.cols)
    return plate.data[(y * plate.cols + (x - 3 + plate.cols) % plate.cols) * 3 + c]
  })
  const labels = assign(frames, [spots, spots], [plate, rolled])
  labels.forEach((label, i) => assert.deepEqual(label.data, (reference.plane_labels.data as Int32Array).slice(i * label.data.length, (i + 1) * label.data.length)))
  const motion = maskedMotion(smooth(frames[0]), smooth(frames[1]), ref('here') as Raster<Uint8Array>, [0, 0], 4)!
  motion.forEach((value, i) => assert.ok(Math.abs(value - Number(reference.masked_motion.data[i])) < .001))
  assert.deepEqual(planesIn(Array.from({ length: 8 }, (_, i) => [i, 0, 2, -1])), [[2, -1]])
})
test('fitted silhouette pooling agrees with Python on a real 16-bit footage crop', () => {
  const frames = [0, 1, 2].map(index => ({ rows: 128, cols: 160, channels: 3, data: (reference.geometry_frames.data as Uint16Array).slice(index * 128 * 160 * 3, (index + 1) * 128 * 160 * 3) }))
  const entries = frames.map((_, index) => ({ frame: index, x: 50 + index * 2, y: 40, width: 27, height: 24, mask: { rows: 24, cols: 27, channels: 1, data: (reference.geometry_masks.data as Uint8Array).slice(index * 24 * 27, (index + 1) * 24 * 27) } }))
  const result = statesInFittedCoordinates(frames, entries, [[0, 1, 2]], [[0, 0], [.51, 0], [0, 0]], { search: 6, maxWrong: 0 })
  const expected = JSON.parse(readFileSync(join(folder, 'geometry.json'), 'utf8'))
  assert.deepEqual(result.refusals, []); assert.equal(result.states.length, 1)
  near(result.states[0][0], 'geometry_rgb'); near(result.states[0][1], 'geometry_alpha')
  assert.deepEqual(result.placements, expected.placements)
  assert.equal(result.diagnostics[0].home, expected.home); assert.equal(result.diagnostics[0].rounds, expected.rounds)
})
