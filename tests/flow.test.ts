import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV, Mat, matFromArray, CV_8UC3, GaussianBlur, BORDER_REFLECT_101 } from '@banou/opencv-wasm'
import { estimateDenseMotion, poolMotion } from '../src/flow.ts'
import type { DenseMotion } from '../src/regional-types.ts'
import type { AnalysisFrame } from '../src/types.ts'

before(async () => { await initOpenCV() })

function texture(seed = 7): AnalysisFrame {
  const width = 256, height = 192, data = new Uint8Array(width * height * 3)
  let state = seed
  for (let y = 0; y < height; y += 8) for (let x = 0; x < width; x += 8) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    const value = 35 + (state >>> 24) % 180
    for (let yy = y; yy < y + 8; yy++) for (let xx = x; xx < x + 8; xx++) data.fill(value, (yy * width + xx) * 3, (yy * width + xx) * 3 + 3)
  }
  return { width, height, data }
}

function translate(frame: AnalysisFrame, dx: number, dy: number): AnalysisFrame {
  const data = new Uint8Array(frame.data.length)
  for (let y = 0; y < frame.height; y++) for (let x = 0; x < frame.width; x++) {
    const sx = x - dx, sy = y - dy
    if (sx < 0 || sy < 0 || sx >= frame.width || sy >= frame.height) continue
    const p = (sy * frame.width + sx) * 3
    data.set(frame.data.subarray(p, p + 3), (y * frame.width + x) * 3)
  }
  return { ...frame, data }
}

function median(values: number[]): number { values.sort((a, b) => a - b); return values[Math.floor(values.length / 2)] }
function close(a: number, b: number, tolerance = .2): void { assert(Math.abs(a - b) < tolerance, `${a} differs from ${b}`) }
function region(flow: DenseMotion, left: number, top: number, right: number, bottom: number): [number, number] {
  const xs: number[] = [], ys: number[] = []
  for (let y = top; y < bottom; y++) for (let x = left; x < right; x++) {
    const p = y * flow.width + x
    if (flow.valid[p]) { xs.push(flow.vectors[p * 2]); ys.push(flow.vectors[p * 2 + 1]) }
  }
  assert(xs.length >= 32, 'Region needs measured support')
  return [median(xs), median(ys)]
}

test('dense WASM field measures A-to-B translation and does not modify analysis pixels', () => {
  const a = texture(), saved = a.data.slice(), b = translate(a, 5, -3)
  const flow = estimateDenseMotion(a, b)
  const [dx, dy] = region(flow, 48, 48, 208, 144)
  close(dx, 5); close(dy, -3)
  assert.equal(flow.pan.used, true)
  assert.deepEqual(a.data, saved)
  for (const size of [96, 48, 24, 12, 8]) {
    const grid = poolMotion(flow, size)
    assert.equal(grid.cells.length, grid.columns * grid.rows)
    assert(grid.cells.some(cell => cell.coherent))
  }
})

test('stationary textured artwork with independent grain remains near zero', () => {
  const a = texture()
  const b = { ...a, data: a.data.map((value, i) => Math.max(0, Math.min(255, value + i * 13 % 7 - 3))) }
  const [dx, dy] = region(estimateDenseMotion(a, b), 40, 40, 216, 152)
  close(dx, 0); close(dy, 0)
})

test('opposed regional motions survive without a global-translation refusal', () => {
  const a = texture(), b = translate(a, 4, 0), other = translate(a, -4, 0)
  for (let y = 0; y < a.height; y++) {
    const start = (y * a.width + a.width / 2) * 3
    b.data.set(other.data.subarray(start, (y + 1) * a.width * 3), start)
  }
  const flow = estimateDenseMotion(a, b)
  const [left] = region(flow, 36, 36, 88, 156), [right] = region(flow, 168, 36, 220, 156)
  close(left, 4, .4); close(right, -4, .4)
})

test('flat images remain unknown rather than measured stationary', () => {
  const a = { width: 96, height: 80, data: new Uint8Array(96 * 80 * 3).fill(120) }
  const flow = estimateDenseMotion(a, a)
  assert.equal(flow.valid.reduce((sum, value) => sum + Number(value !== 0), 0), 0)
  assert(poolMotion(flow, 24).cells.every(cell => cell.dx === null && cell.dy === null && !cell.coherent))
})

test('independent grain on a flat field cannot certify stationary artwork', () => {
  const noisy = (seed: number, amplitude: number): AnalysisFrame => {
    let state = seed
    return { width: 128, height: 96, data: Uint8Array.from({ length: 128 * 96 * 3 }, () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0
      return 120 + (state >>> 24) % (amplitude * 2 + 1) - amplitude
    }) }
  }
  for (const amplitude of [1, 3, 6, 10]) {
    const flow = estimateDenseMotion(noisy(42, amplitude), noisy(83, amplitude))
    assert.equal(flow.valid.reduce((sum, value) => sum + Number(value !== 0), 0), 0, `Grain amplitude ${amplitude}`)
    assert(poolMotion(flow, 8).cells.every(cell => !cell.coherent && cell.dx === null))
  }
})

function grainTexture(seed: number, amplitude: number, contrast = 0, shift = 0): AnalysisFrame {
  const width = 128, height = 96, data = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const pattern = (((x - shift) >> 3) ^ (y >> 3)) & 1
    for (let c = 0; c < 3; c++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
      data[(y * width + x) * 3 + c] = 128 + (pattern ? contrast : -contrast) + (seed >>> 24) % (amplitude * 2 + 1) - amplitude
    }
  }
  return { width, height, data }
}

test('spatially correlated independent grain remains unknown at two correlation scales', () => {
  const smooth = (frame: AnalysisFrame, size: number): AnalysisFrame => {
    using source = matFromArray(frame.height, frame.width, CV_8UC3, frame.data)
    using out = new Mat()
    GaussianBlur(source, out, { width: size, height: size }, 0, 0, BORDER_REFLECT_101)
    return { ...frame, data: out.data.slice() }
  }
  for (const amplitude of [3, 6, 10, 20, 40]) for (const size of [3, 5]) {
    const flow = estimateDenseMotion(smooth(grainTexture(11, amplitude), size), smooth(grainTexture(123, amplitude), size))
    assert.equal(flow.valid.reduce((sum, v) => sum + Number(v !== 0), 0), 0, `Grain amplitude ${amplitude}, blur ${size}`)
    assert(poolMotion(flow, 8).cells.every(cell => cell.dx === null && !cell.coherent))
  }
})

test('translated structured artwork retains support above the conservative grain floor', () => {
  for (const contrast of [24, 60]) {
    const a = grainTexture(11, 3, contrast), b = grainTexture(123, 3, contrast, 1)
    const flow = estimateDenseMotion(a, b), [dx, dy] = region(flow, 24, 24, 104, 72)
    assert(flow.valid.reduce((sum, v) => sum + Number(v !== 0), 0) > 3000)
    close(dx, 1); close(dy, 0)
  }
})

test('clipped boundaries and failed round trips cannot count as observed support', () => {
  const a = texture(), flow = estimateDenseMotion(a, translate(a, 20, 0))
  let accepted = 0
  for (let y = 0; y < a.height; y++) for (let x = 0; x < a.width; x++) {
    const p = y * a.width + x
    if (x < 17 || y < 17 || x >= a.width - 17 || y >= a.height - 17) assert.equal(flow.valid[p], 0)
    if (flow.valid[p]) {
      accepted++
      assert(Number.isFinite(flow.roundTrip[p]) && flow.roundTrip[p] <= 1.5)
      const qx = x + flow.vectors[p * 2], qy = y + flow.vectors[p * 2 + 1]
      assert(qx >= 17 && qx <= a.width - 18 && qy >= 17 && qy <= a.height - 18)
    }
  }
  assert(accepted > 100)
  assert.equal(estimateDenseMotion(a, translate(a, 5, 0), { roundTrip: 0 }).valid.reduce((sum, v) => sum + Number(v > 0), 0), 0)
})

test('mixed-vector pooling exposes spread instead of inventing one coherent layer', () => {
  const flow: DenseMotion = { width: 8, height: 8, vectors: new Float32Array(128), valid: new Uint8Array(64).fill(255), roundTrip: new Float32Array(64), pan: { dx: 0, dy: 0, response: 0, used: false } }
  for (let p = 0; p < 64; p++) { flow.vectors[p * 2] = p % 8 < 4 ? -4 : 4; flow.vectors[p * 2 + 1] = 2 }
  const original = flow.vectors.slice(), cell = poolMotion(flow, 8).cells[0]
  assert.equal(cell.dx, 0); assert.equal(cell.dy, 2); assert.equal(cell.spread, 4); assert.equal(cell.coherent, false)
  assert.deepEqual(flow.vectors, original)
  flow.valid.fill(0); flow.valid.fill(255, 0, 7)
  assert.equal(poolMotion(flow, 8).cells[0].dx, null)
})

test('invalid geometry and estimator settings are rejected before native calls', () => {
  const a = texture()
  assert.throws(() => estimateDenseMotion(a, { ...a, data: new Uint8Array(1) }), RangeError)
  assert.throws(() => estimateDenseMotion(a, { width: 32, height: 32, data: new Uint8Array(32 * 32 * 3) }), RangeError)
  for (const options of [{ window: 24 }, { levels: 0 }, { roundTrip: -1 }, { textureFraction: 0 }]) assert.throws(() => estimateDenseMotion(a, a, options), RangeError)
  const empty: DenseMotion = { width: 8, height: 8, vectors: new Float32Array(1), valid: new Uint8Array(64), roundTrip: new Float32Array(64), pan: { dx: 0, dy: 0, response: 0, used: false } }
  assert.throws(() => poolMotion(empty, 8), RangeError)
  assert.throws(() => poolMotion({ ...empty, vectors: new Float32Array(128) }, 0), RangeError)
})
