import { expect, it } from 'vite-plus/test'
import { measureStep, measureSums } from '../harness/link-model.ts'
import { measureConstants, measureJob, updateOf } from '../src/link/measure.ts'
import { IDENTITY_MATRIX } from '../src/seeds/host.ts'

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
  state.set(IDENTITY_MATRIX)
  const got = measureStep(similarity, partial, state, new Float32Array(20), measureConstants({ w, h }), 4)
  const expected = updateOf(step.map((v) => -v), similarity ? 'similarity' : 'translation', w, h)
  expected.forEach((v, i) => {
    expect(got.state[i]! + got.state[i + 9]!).toBeCloseTo(v, 11)
    expect(got.jobs[i]).toBe(Math.fround(v))
  })
  expect(got.jobs[9]).toBe(-step[n - 1]!)
  expect(got.jobs[10]).toBe(4)
})
