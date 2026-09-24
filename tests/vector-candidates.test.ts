import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { estimateDenseMotion } from '../src/flow.ts'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import type { DenseMotion } from '../src/regional-types.ts'
import type { AnalysisFrame } from '../src/types.ts'

before(async () => { await initOpenCV() })

function texture(): AnalysisFrame {
  const width = 128, height = 96, data = new Uint8Array(width * height * 3)
  let seed = 7
  for (let y = 0; y < height; y += 8) for (let x = 0; x < width; x += 8) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    const value = 35 + (seed >>> 24) % 180
    for (let yy = y; yy < y + 8; yy++) for (let xx = x; xx < x + 8; xx++) data.fill(value, (yy * width + xx) * 3, (yy * width + xx) * 3 + 3)
  }
  return { width, height, data }
}

function shift(frame: AnalysisFrame, dx: number, dy: number): AnalysisFrame {
  const data = new Uint8Array(frame.data.length)
  for (let y = 0; y < frame.height; y++) for (let x = 0; x < frame.width; x++) {
    const sx = x - dx, sy = y - dy
    if (sx < 0 || sy < 0 || sx >= frame.width || sy >= frame.height) continue
    const source = (sy * frame.width + sx) * 3
    data.set(frame.data.subarray(source, source + 3), (y * frame.width + x) * 3)
  }
  return { ...frame, data }
}

const count = (flow: DenseMotion) => flow.valid.reduce((sum, value) => sum + Number(value !== 0), 0)
function motion(flow: DenseMotion, left: number, right: number): [number, number] {
  const xs: number[] = [], ys: number[] = []
  for (let y = 24; y < flow.height - 24; y++) for (let x = left; x < right; x++) {
    const p = y * flow.width + x
    if (flow.valid[p]) { xs.push(flow.vectors[p * 2]); ys.push(flow.vectors[p * 2 + 1]) }
  }
  assert(xs.length > 32)
  xs.sort((a, b) => a - b); ys.sort((a, b) => a - b)
  return [xs[Math.floor(xs.length / 2)], ys[Math.floor(ys.length / 2)]]
}
const close = (actual: number, expected: number, tolerance = .3) => assert(Math.abs(actual - expected) < tolerance, `${actual} differs from ${expected}`)

test('prefab proposals recover translation without changing source pixels or strict estimator behavior', () => {
  const a = texture(), b = shift(a, 3, -2), savedA = a.data.slice(), savedB = b.data.slice()
  const baseline = estimateDenseMotion(a, b), flow = estimateVectorCandidates(a, b)
  const [dx, dy] = motion(flow, 24, 104)
  close(dx, 3); close(dy, -2)
  assert(flow.pan.used)
  assert.deepEqual(a.data, savedA); assert.deepEqual(b.data, savedB)
  assert.deepEqual(estimateDenseMotion(a, b), baseline)
  for (const size of [96, 48, 24, 12, 8]) {
    const grid = poolVectorCandidates(flow, size)
    assert.equal(grid.cells.length, grid.columns * grid.rows)
    assert(grid.cells.some(cell => cell.dx !== null))
  }
})

test('opposed regional motions remain distinct proposals', () => {
  const a = texture(), b = shift(a, 3, 0), right = shift(a, -3, 0)
  for (let y = 0; y < a.height; y++) {
    const start = (y * a.width + a.width / 2) * 3
    b.data.set(right.data.subarray(start, (y + 1) * a.width * 3), start)
  }
  const flow = estimateVectorCandidates(a, b)
  close(motion(flow, 20, 44)[0], 3, .5)
  close(motion(flow, 84, 108)[0], -3, .5)
})

test('flat input is unsupported even without the strict grain floor', () => {
  const a = { width: 96, height: 80, data: new Uint8Array(96 * 80 * 3).fill(120) }
  const flow = estimateVectorCandidates(a, a)
  assert.equal(count(flow), 0)
  assert(poolVectorCandidates(flow, 8).cells.every(cell => cell.dx === null && !cell.coherent))
})

test('relative texture can admit grain proposals that strict measurement correctly rejects', () => {
  const noise = (seed: number): AnalysisFrame => ({ width: 128, height: 96, data: Uint8Array.from({ length: 128 * 96 * 3 }, () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return 120 + (seed >>> 24) % 7 - 3
  }) })
  const a = noise(42), b = noise(83)
  assert.equal(count(estimateDenseMotion(a, b)), 0)
  assert(count(estimateVectorCandidates(a, b)) > 100, 'Proposals must not be presented as grain-validated measurements')
})

test('reflected boundary proposals remain separate from strict observed-patch support', () => {
  const a = texture(), b = shift(a, 3, 0)
  const strict = estimateDenseMotion(a, b), proposed = estimateVectorCandidates(a, b)
  let edgeProposals = 0
  for (let y = 0; y < a.height; y++) for (let x = 0; x < a.width; x++) {
    const p = y * a.width + x
    if (x < 17 || y < 17 || x >= a.width - 17 || y >= a.height - 17) {
      assert.equal(strict.valid[p], 0)
      if (proposed.valid[p]) edgeProposals++
    }
    if (proposed.valid[p]) {
      assert(proposed.roundTrip[p] <= 1.5)
      const qx = x + proposed.vectors[p * 2], qy = y + proposed.vectors[p * 2 + 1]
      assert(qx >= 0 && qx <= a.width - 1 && qy >= 0 && qy <= a.height - 1)
    }
  }
  assert(edgeProposals > 100)
})

test('median candidates retain mixed-motion displacement and expose its spread', () => {
  const flow: DenseMotion = { width: 8, height: 8, vectors: new Float32Array(128), valid: new Uint8Array(64).fill(255), roundTrip: new Float32Array(64), pan: { dx: 0, dy: 0, response: 0, used: false } }
  for (let p = 0; p < 64; p++) { flow.vectors[p * 2] = p % 8 < 4 ? -4 : 4; flow.vectors[p * 2 + 1] = 2 }
  const original = flow.vectors.slice(), cell = poolVectorCandidates(flow, 8).cells[0]
  assert.equal(cell.dx, 0); assert.equal(cell.dy, 2); assert.equal(cell.spread, 4); assert.equal(cell.coherent, false)
  assert.deepEqual(flow.vectors, original)
  flow.valid.fill(0); flow.valid.fill(255, 0, 7)
  assert.equal(poolVectorCandidates(flow, 8).cells[0].dx, null)
  flow.valid[7] = 255
  assert.notEqual(poolVectorCandidates(flow, 8).cells[0].dx, null)
})

test('candidate estimator validates geometry and options before invoking OpenCV', () => {
  const a = texture()
  assert.throws(() => estimateVectorCandidates(a, { ...a, data: new Uint8Array(1) }), RangeError)
  assert.throws(() => estimateVectorCandidates(a, { width: 8, height: 8, data: new Uint8Array(192) }), RangeError)
  assert.throws(() => estimateVectorCandidates({ width: 4, height: 4, data: new Uint8Array(48) }, a), RangeError)
  for (const options of [{ window: 24 }, { window: Infinity }, { levels: 0 }, { levels: NaN }, { roundTrip: -1 }, { textureFraction: 0 }, { textureFraction: NaN }]) {
    assert.throws(() => estimateVectorCandidates(a, a, options), RangeError)
  }
  const flow: DenseMotion = { width: 8, height: 8, vectors: new Float32Array(128), valid: new Uint8Array(64), roundTrip: new Float32Array(64), pan: { dx: 0, dy: 0, response: 0, used: false } }
  assert.throws(() => poolVectorCandidates(flow, 0), RangeError)
  assert.throws(() => poolVectorCandidates({ ...flow, vectors: new Float32Array(1) }, 8), RangeError)
})
