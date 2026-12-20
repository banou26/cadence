import { expect, it } from 'vite-plus/test'
import { carry, costs, free, held, measureStep, measureSums, pooled, project, reduced, strict, votes } from '../harness/link-model.ts'
import { f16bits, H, unnormalized, W } from '../src/host.ts'
import { identityGrid, matrixWords, voteBytes } from '../src/link/card.ts'
import { measureConstants, measureJob, measureMatrix, putMeasureState, updateOf } from '../src/link/measure.ts'
import { IDENTITY_MATRIX } from '../src/seeds/host.ts'

it('rounds the two grids like a double projection, including the four boundaries', () => {
  const m = matrixWords(IDENTITY_MATRIX)
  const inv = new Float32Array(voteBytes(0.033, {}).buffer, 48)
  expect(Array.from(inv)).toEqual([W, H, 240, 135].map((n) => Math.fround(1 / (n - 1))))
  for (const [w, h] of [[W, H], [240, 135]] as const) {
    const expected: number[] = [], got: number[] = []
    for (let i = 0; i < w; i++) {
      const p = project(m, i, i % h, w, h)
      got.push(p.x, p.y)
      expected.push(unnormalized(i, w), unnormalized(i % h, h))
    }
    expect(got).toEqual(expected)
    if (w === W) expect(got).toEqual(Array.from({ length: w }, (_, i) => [identityGrid[i], identityGrid[w + i % h]]).flat())
    const edge = matrixWords([1, 0, -(2 ** -24), 0, 1, 2 ** -24, 0, 0, 1])
    expect(project(edge, 0, h - 1, w, h)).toMatchObject({ x: 0, y: h - 1, insideX: false, insideY: false })
  }
})

it('carries a ramp by a fractional cell and uses enter outside the grid', () => {
  const m = matrixWords([1, 0, 0.125, 0, 1, 0.5, 0, 0, 1])
  const field = Float32Array.from({ length: 32_400 }, (_, i) => i)
  const out = carry(m, field, -1)
  expect(out[0]).toBeCloseTo(120.125, 3)
  expect(out[239]).toBe(-1)
  expect(out[134 * 240]).toBe(-1)
})

it('reduces the strided lanes before joining the two halves of the tree', () => {
  // The unit after 2^24 in lane zero rounds away. A contiguous sum would keep it after cancellation.
  expect(reduced(257, (i) => i === 0 ? 16777216 : i === 1 ? -16777216 : i === 256 ? 1 : 0)).toBe(0)
})

it('counts only in-bounds costs, with a known minimum one quarter pixel to the right', () => {
  const a = new Float32Array(480 * 270), b = a.slice()
  b.fill(0.5)
  b[1] = 0
  const points = new Int32Array([0, 0, 0, 0])
  const table = costs(a, b, points, 1, 2)
  expect(Array.from(table)).toEqual([
    0, 0, 0, 0, 0, 0,
    0, 0, 0.125, 1, 0, 1,
    0, 0, 0.125, 1, 0.125, 1,
  ])
})

it('an eight-pixel shift contradicts the stationary stripes while the identity accounts for them', () => {
  // Exact halves. Alternate eight-pixel stripes so the second motion exchanges light and dark.
  const frame = Uint32Array.from({ length: W * 32 / 2 }, (_, k) => f16bits((k & 4) ? 0.75 : 0.25) * 65537)
  const base = matrixWords(IDENTITY_MATRIX), shifted = matrixWords([1, 0, 8, 0, 1, 0, 0, 0, 1])
  const region = new Float32Array(32400).fill(1)
  expect(Array.from(pooled(frame, 4, 1).subarray(0, 4))).toEqual([0.25, 0.25, 0.75, 0.75])
  const mask = free(frame, frame, [base, shifted], 0.02, 4)
  expect(mask.mask.every((v) => v === 0)).toBe(true)
  const cells = held(frame, frame, [base, shifted], 0.02, 240)
  expect(cells[0]).toBeLessThan(0.5)
  expect(cells[239]).toBe(1)
  const parts = strict(frame, frame, [base, base, base], region, 0.02, 1)
  expect(parts[0]).toBeGreaterThan(0)
  expect(parts[1]).toBe(0)
  const vote = votes(frame, frame, [base, shifted, base], region, 0.02, 1)
  expect(vote.counts[0]).toBeGreaterThan(0)
  expect(vote.counts[0]).toBe(vote.counts[1])
  expect(vote.counts[2]!).toBeLessThan(vote.counts[1]!)
  expect(vote.sums[7]).toBe(32400)
})

it('adds only the chosen points with nonzero weights to the normal equations', () => {
  const w = 19, h = 17, size = w * h, at = 8 * w + 9
  const la = new Float32Array(size).fill(0.5)
  const lb = new Float32Array(size)
  for (let i = 0; i < size; i++) lb[i] = 0.75 + ((i % w) - 9) / 64 + (Math.floor(i / w) - 8) / 32
  const weights = new Float32Array(size).fill(1)
  weights[at - 1] = 0
  const jobs = new Float32Array(measureJob(IDENTITY_MATRIX, 0, 4, 0, w, 1, 0, 0).buffer)
  const sums = measureSums(w, h, false, la, lb, new Uint32Array([at - 1, at]), jobs, weights)
  // One residual of 1/4, gradient (1/64, 1/32), weight (1 + (4/4)^2)^-2 = 1/4.
  expect(Array.from(sums.subarray(0, 6))).toEqual([1 / 16384, 1 / 8192, 1 / 256, 1 / 4096, 1 / 128, 1 / 4])
  expect(Array.from(sums.subarray(15, 18))).toEqual([1 / 1024, 1 / 512, 1 / 16])
  expect(sums.slice(18).every((v) => v === 0)).toBe(true)
})

it('keeps the small perspective correction through an alignment step', () => {
  const term = 1.25e-26
  const state = new Float32Array(40)
  putMeasureState(state, 0, IDENTITY_MATRIX)
  putMeasureState(state, 20, [1, 0, 0, 0, 1, 0, term, 0, 1])
  const partial = new Float32Array(2 * 128 * 20)
  for (const at of [0, 128 * 20]) {
    partial[at] = partial[at + 3] = partial[at + 5] = 1
    partial[at + 16] = 1.1e-7
  }
  const got = measureStep(false, partial, state, new Float32Array(40), measureConstants({ w: W, h: H }), 0)
  const dy = measureMatrix(got.state, 0)[5]!
  // Left multiplication by a translation adds dy times the last row to the second.
  const m = measureMatrix(got.state, 20)
  expect(Math.abs(m[3]! / (dy * term) - 1)).toBeLessThan(2 ** -44)
  expect(m[5]).toBe(dy)
  expect(Math.abs(got.state[32]!)).toBeGreaterThan(2 ** -126)
  expect(got.jobs[23]).toBe(Math.fround(m[3]!))
})

it('keeps the alignment state in its own slot and leaves very large values unscaled', () => {
  const states = new Float32Array(296).fill(12)
  const m = [1, 0, 2 ** 90, 0, 1, 0, -0.125, 0, 1]
  putMeasureState(states, 276, m)
  expect(states.slice(0, 276).every((x) => x === 12)).toBe(true)
  expect(states[294]).toBe(12)
  expect(states[295]).toBe(1)
  expect(measureMatrix(states, 276)).toEqual(m)
})

it.for([false, true])('solves the damped system including a row interchange, similarity %s', (similarity) => {
  const w = 113, h = 77, n = similarity ? 5 : 3
  const step = [0.0625, -0.125, 0.5, 0.25, -0.03125].slice(0, n)
  const partial = new Float32Array(128 * 20)
  const a = Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) =>
    r === c ? (r === 1 ? 8 : 1) : r + c === 1 ? 2 : 0))
  const eps = 1e-6 * (n + 7) / n + 1e-12
  let k = 0
  a.forEach((row, r) => {
    for (let c = r; c < n; c++) partial[k++] = row[c]!
    const rhs = row.reduce<number>((s, v, i) => s + v * step[i]!, eps * step[r]!)
    partial[15 + r] = Math.fround(rhs)
    partial[20 + 15 + r] = rhs - partial[15 + r]!
  })
  const state = new Float32Array(20)
  putMeasureState(state, 0, IDENTITY_MATRIX)
  const got = measureStep(similarity, partial, state, new Float32Array(20), measureConstants({ w, h }), 4)
  const expected = updateOf(step.map((v) => -v), similarity ? 'similarity' : 'translation', w, h)
  const matrix = measureMatrix(got.state, 0)
  expected.forEach((v, i) => {
    expect(matrix[i]).toBeCloseTo(v, 11)
    expect(got.jobs[i]).toBe(Math.fround(v))
  })
  expect(got.jobs[9]).toBe(-step[n - 1]!)
  expect(got.jobs[10]).toBe(4)
})
