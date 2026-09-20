import { test } from 'node:test'
import assert from 'node:assert/strict'
import { raster, mapImage, crop } from './wasm.ts'
import { overState } from './plate_alpha.ts'
import { phaseSample, overPhase } from './source_phase_render.ts'

function drawing(rows = 3, cols = 4) {
  const image = raster(rows, cols, 4, Uint16Array)
  for (let i = 0; i < image.data.length; i++) image.data[i] = (i * 1777 + 1399) % 65536
  return image
}
test('zero phase agrees exactly with the existing compositor at clipped placements', () => {
  for (const [x, y] of [[2, 3], [-2, -1], [7, 8], [40, 40]]) {
    const state = drawing(), color = raster(9, 10, 3, Float32Array), alpha = raster(9, 10, 1, Float32Array)
    color.data.fill(90); alpha.data.fill(.7)
    const expected = mapImage(color, Float32Array), coverage = mapImage(alpha, Float32Array)
    overState(expected, coverage, state, x, y); overPhase(color, alpha, phaseSample(state), x, y)
    assert.deepEqual(color, expected); assert.deepEqual(alpha, coverage)
  }
})
test('integer phase is an exact translation with the correct source-reading sign', () => {
  const state = drawing(), sample = phaseSample(state, 2, -3), zero = phaseSample(state)
  assert.deepEqual(sample.offset, [-2, 3]); assert.deepEqual(sample.color, zero.color); assert.deepEqual(sample.alpha, zero.alpha)
})
test('half-pixel sampling preserves both edges with known weights', () => {
  const state = raster(1, 2, 4, Uint16Array); state.data.set([10, 20, 30, 255, 110, 120, 130, 255].map(v => v * 257))
  const sample = phaseSample(state, .5)
  assert.deepEqual(sample.offset, [-1, 0]); assert.deepEqual([...sample.color.data], [5, 10, 15, 60, 70, 80, 55, 60, 65])
  assert.deepEqual([...sample.alpha.data], [.5, 1, .5]); assert.deepEqual([...sample.sourceValidity.data], [.5, 1, .5]); assert.deepEqual([...sample.identitySupport.data], [0, 1, 0])
})
test('a single pixel shifted on both axes keeps its total alpha', () => {
  const state = raster(1, 1, 4, Uint16Array); state.data.set([40, 80, 120, 255].map(v => v * 257))
  const sample = phaseSample(state, .5, -.5)
  assert.deepEqual([...sample.alpha.data], [.25, .25, .25, .25]); assert.deepEqual([...sample.color.data], [10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30])
})
test('hidden RGB does not leak from transparent source pixels', () => {
  const state = raster(1, 2, 4, Uint16Array); state.data.set([0, 0, 255, 255, 255, 0, 0, 0].map(v => v * 257))
  const sample = phaseSample(state, -.5)
  for (let i = 0; i < sample.alpha.data.length; i++) { assert.equal(sample.color.data[i * 3], 0); assert.equal(sample.color.data[i * 3 + 2], 255 * sample.alpha.data[i]) }
  assert.equal(sample.sourceValidity.data[1], 1); assert.equal(sample.alpha.data[1], .5); assert.equal(sample.identitySupport.data[1], 0)
})
test('partial foreground over known and unknown backgrounds retains distinct coverage', () => {
  const state = raster(1, 1, 4, Uint16Array); state.data.fill(65535)
  for (const known of [0, 1]) {
    const color = raster(1, 4, 3, Float32Array), alpha = raster(1, 4, 1, Float32Array); alpha.data.fill(known)
    overPhase(color, alpha, phaseSample(state, .5), 2, 0)
    assert.deepEqual([...alpha.data], known ? [1, 1, 1, 1] : [0, .5, .5, 0])
  }
})
test('phase clipping agrees with cropping a larger compositing canvas', () => {
  const sample = phaseSample(drawing(4, 5), .5, -.5)
  for (const [x, y] of [[-3, -2], [-1, 2], [4, 3], [20, 20]]) {
    const large = raster(30, 30, 3, Float32Array), la = raster(30, 30, 1, Float32Array), small = raster(5, 6, 3, Float32Array), sa = raster(5, 6, 1, Float32Array)
    large.data.fill(40); small.data.fill(40); la.data.fill(1); sa.data.fill(1)
    overPhase(large, la, sample, x + 10, y + 10); overPhase(small, sa, sample, x, y)
    assert.deepEqual(small, crop(large, 10, 10, 6, 5)); assert.deepEqual(sa, crop(la, 10, 10, 6, 5))
  }
})
test('tiny outside phases never round up to whole source identity', () => {
  const state = raster(4, 4, 4, Uint16Array); state.data.fill(65535)
  const sample = phaseSample(state, -1e-8, 0)
  for (let y = 0; y < 4; y++) { assert.equal(sample.sourceWhole.data[y * sample.alpha.cols], 0); assert.equal(sample.identitySupport.data[y * sample.alpha.cols], 0) }
})
test('tiny nonopaque interpolation taps never become opaque identity', () => {
  const state = raster(4, 4, 4, Uint16Array); state.data.fill(65535)
  for (let y = 0; y < 4; y++) state.data[y * 16 + 3] = 65534
  const sample = phaseSample(state, -1e-7, 0)
  for (let y = 0; y < 4; y++) { assert.equal(sample.sourceWhole.data[y * sample.alpha.cols + 1], 1); assert.equal(sample.opaqueSource.data[y * sample.alpha.cols + 1], 0) }
})
test('invalid phases, depths and fractional placements are rejected', () => {
  const state = drawing()
  for (const phase of [NaN, Infinity]) assert.throws(() => phaseSample(state, phase))
  assert.throws(() => phaseSample(mapImage(state, Uint8Array)))
  assert.throws(() => overPhase(raster(5, 5, 3, Float32Array), raster(5, 5, 1, Float32Array), phaseSample(state), .5, 0))
})
