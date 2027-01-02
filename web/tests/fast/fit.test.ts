import { expect, it, vi } from 'vite-plus/test'
import { fitSimilarity, fitTranslation } from '../../src/fast/index.ts'

const layers = (n: number) => {
  const x = Float32Array.from({ length: n }, (_, i) => 40 * (i % 6) + 30)
  const y = Float32Array.from({ length: n }, (_, i) => 70 * Math.floor(i / 6) + 40)
  const moved = x.map((v, i) => v + (i % 4 < 2 ? -4 : 4))
  return { x, y, moved }
}

it('lets a translation with the same support win only on smaller clipped residual', () => {
  const { x, y, moved } = layers(24)
  const fit = () => fitTranslation(x, y, moved, y, x.length)
  expect(fit().m[2]).toBe(-4)
  moved[0] = moved[0]! + 0.25
  expect(fit().m[2]).toBe(4)
})

it('keeps the first 12-point similarity when a second layer ties it', () => {
  const { x, y, moved } = layers(24)
  const fit = fitSimilarity(x, y, moved, y, x.length)
  expect(fit?.inliers).toBe(12)
  expect(fit?.m[2]).toBeCloseTo(-4, 8)
  expect(fit?.mask).toEqual(Uint8Array.from(x, (_, i) => i % 4 < 2 ? 1 : 0))
})

it('respects a cutoff inside the unit-weight radius and an inclusive boundary', () => {
  const x = new Float32Array(6)
  const moved = new Float32Array([0, 0.25, 0.25, 0.25, 0.25, 0.25])
  expect(fitTranslation(x, x, moved, x, 6, 0.125).m[2]).toBe(0.25)
  expect(fitTranslation(x, x, moved, x, 6, 0.25).m[2]).toBe(1.25 / 6)
})

it('checks likely outliers early when each camera guess misses the same final layer', () => {
  const n = 320
  const x = Float32Array.from({ length: n }, (_, i) => 32 * (i % 16) + 40)
  const y = Float32Array.from(x, (_, i) => 12 * Math.floor(i / 16) + 5)
  const moved = x.map((v, i) => v + (i >= n * 7 / 8 ? -5 : 3))
  let reads = 0
  const observed = new Proxy(x, { get(target, key) { reads++; return Reflect.get(target, key) } })
  const fit = fitSimilarity(observed, y, moved, y, n)
  expect(fit?.inliers).toBe(280)
  expect(fit?.m[2]).toBeCloseTo(3, 8)
  expect(reads).toBeLessThan(40000)
})

it('preserves sample and refit order when the scoring order changes', () => {
  const { x, y, moved } = layers(24)
  moved[12] = moved[12]! - 0.75
  const fit = fitSimilarity(x, y, moved, y, x.length)
  expect(fit?.inliers).toBe(12)
  expect(fit?.m[2]).toBe(-4.057554875534479)
  expect(fit?.sumSq).toBe(7.231248316354762)
})

it('counts an exact threshold match in the leading group of likely outliers', () => {
  const { x, y, moved } = layers(28)
  moved[2] = moved[2]! + 0.75
  const fit = fitSimilarity(x, y, moved, y, x.length)
  expect(fit?.inliers).toBe(14)
  expect(fit?.m[2]).toBeCloseTo(4.098254358341857, 10)
})

it('keeps tied translations and exact cutoff matches among the first votes checked', () => {
  const moved = new Float32Array([-0.875, -0.625, 0, 0, 0, 0.875, 0.125])
  const zero = new Float32Array(moved.length)
  const fit = fitTranslation(zero, zero, moved, zero, moved.length)
  expect(fit.mask).toEqual(new Uint8Array([0, 1, 1, 1, 1, 0, 1]))
  expect(fit.m[2]).toBeCloseTo(-0.054666853018906274, 12)
})

it('rejects translations that miss the final point before summing all residuals', () => {
  const n = 320
  const moved = Float32Array.from({ length: n }, (_, i) => i === n - 1 ? -0.625 : i % 4 === 0 ? 0.25 : 0)
  const zero = new Float32Array(n)
  using roots = vi.spyOn(Math, 'sqrt')
  const fit = fitTranslation(zero, zero, moved, zero, n)
  expect(fit.inliers).toBe(n)
  expect(roots.mock.calls.length).toBeLessThan(n * 8)
})

it('scores only the strongest sampled translations when the median has many misses', () => {
  const n = 320, zero = new Float32Array(n)
  const x = Float32Array.from(zero, (_, i) => i < 128 ? -5 : i % 4 === 0 ? 3.25 : i === n - 1 ? 2.375 : 3)
  using roots = vi.spyOn(Math, 'sqrt')
  const fit = fitTranslation(zero, zero, x, zero, n)
  expect(fit.inliers).toBe(192)
  expect(fit.m[2]).toBeCloseTo(3.0609947631320065, 12)
  expect(roots.mock.calls.length).toBeLessThan(n * 8)
})

it('includes the last sampled translation without admitting an unsampled neighbour', () => {
  // Step two makes index 160 the only candidate in the final group.
  const n = 162, zero = new Float32Array(n)
  const x = Float32Array.from(zero, (_, i) => i % 2 ? 8 : i < 80 ? 0 : 4)
  const fit = () => fitTranslation(zero, zero, x, zero, n)
  expect(fit()).toMatchObject({ inliers: 41, m: [1, 0, 4, 0, 1, 0] })
  x[159] = 4
  x[160] = 8
  expect(fit()).toMatchObject({ inliers: 81, m: [1, 0, 8, 0, 1, 0] })
})

it('counts an exact cutoff match before breaking a support tie on clipped distance', () => {
  const x = new Float32Array([-4, -4, -3.25, 0, 3.5, 4, 4.5])
  const zero = new Float32Array(x.length)
  const fit = fitTranslation(zero, zero, x, zero, x.length)
  expect(fit.mask).toEqual(new Uint8Array([1, 1, 1, 0, 0, 0, 0]))
  expect(fit.m[2]).toBeCloseTo(-3.826709480819069, 12)
})

it('bounds the clipped cost of a tied translation away from the median', () => {
  const n = 320, zero = new Float32Array(n)
  const x = Float32Array.from(zero, (_, i) => [0.25, 0, -0.25, 0][i % 4]!)
  const y = Float32Array.from(zero, (_, i) => [0, 0.25, 0, -0.25][i % 4]!)
  using roots = vi.spyOn(Math, 'sqrt')
  const fit = fitTranslation(zero, zero, x, y, n)
  expect(fit.m).toEqual([1, 0, 0, 0, 1, 0])
  expect(fit.inliers).toBe(n)
  expect(fit.sumSq).toBe(n / 16)
  expect(roots.mock.calls.length).toBeLessThan(n * 8)
})

it('keeps a better translation when the probes leave room to improve support', () => {
  const x = new Float32Array([0, 0.375, 0.125, -0.375, 0.125, 0.625, -0.25, -0.625, -0.125])
  const zero = new Float32Array(x.length)
  const fit = fitTranslation(zero, zero, x, x.map(v => -v), x.length)
  expect(fit.mask).toEqual(new Uint8Array([1, 1, 1, 1, 1, 0, 1, 0, 1]))
  expect(fit.m[2]).toBeCloseTo(-0.027968836324285092, 12)
  expect(fit.m[5]).toBeCloseTo(0.027968836324285092, 12)
})

it('scales the residual bound down for a long offset from the median', () => {
  const x = new Float32Array([0, -0.5, -0.375, 0.5, -0.5, 0.375])
  const y = new Float32Array([-0.125, 0, 0.125, -0.125, 0, -0.125])
  const zero = new Float32Array(x.length)
  const fit = fitTranslation(zero, zero, x, y, x.length)
  expect(fit.inliers).toBe(x.length)
  expect(fit.m[2]).toBeCloseTo(-0.14074055082600354, 12)
  expect(fit.m[5]).toBeCloseTo(-0.03167021341656379, 12)
})

it('omits the final residual pass when a similarity is too close to translation', () => {
  const { x, y } = layers(20)
  const moved = x.map(v => v + 3)
  using roots = vi.spyOn(Math, 'sqrt')
  const fit = fitSimilarity(x, y, moved, y, x.length)
  expect(fit?.inliers).toBe(20)
  const complete = roots.mock.calls.length
  roots.mockClear()
  expect(fitSimilarity(x, y, moved, y, x.length, 0.75, 0.00025)).toBeUndefined()
  expect(roots.mock.calls.length).toBe(complete - x.length)
})

it('requires strictly greater deviation in either scale or rotation after both refits', () => {
  const { x, y } = layers(20)
  for (const [a, b] of [[0.984375, 0], [1, -0.015625]] as const) {
    const u = x.map((v, i) => a * v - b * y[i]!)
    const v = y.map((w, i) => b * x[i]! + a * w)
    const fit = fitSimilarity(x, y, u, v, x.length)!
    expect(fit.inliers).toBe(20)
    const limit = Math.max(Math.abs(fit.scale - 1), Math.abs(fit.sinAngle))
    expect(fitSimilarity(x, y, u, v, x.length, 0.75, limit)).toBeUndefined()
    expect(fitSimilarity(x, y, u, v, x.length, 0.75, limit * 0.99)).toEqual(fit)
  }
})

it('bounds point reads on two contiguous layers when the best fit misses a third', () => {
  const n = 144
  const x = Float32Array.from({ length: n }, (_, i) => 28 * (i % 6) + 26)
  const y = Float32Array.from(x, (_, i) => 20 * Math.floor(i / 6) + 19)
  const u = x.map((v, i) => v + (i < 48 ? 4 : -4))
  let reads = 0
  const observed = new Proxy(x, { get(target, key) { reads++; return Reflect.get(target, key) } })
  const fit = fitSimilarity(observed, y, u, y, n)
  expect(fit?.inliers).toBe(96)
  expect(fit?.m[2]).toBeCloseTo(-4, 10)
  expect(reads).toBeLessThan(13000)
})

it.for([
  [17, 0, 4.586160810800333],
  [18, 0, 4.4935143971520795],
  [18, 1, 4.549451363972007],
  [19, 1, 4.115932839144936],
] as const)('keeps the first qualifying fit at the inclusive cutoff (%i points, offset %i)', ([n, shift, tx]) => {
  const x = Float32Array.from({ length: n }, (_, i) => 28 * (i % 6) + 26)
  const y = Float32Array.from(x, (_, i) => 30 * Math.floor(i / 6) + 19)
  const u = x.map((v, i) => v + ((i + shift) % 3 < 2 ? 4 : -4) + (i % 5 === 2 ? 0.75 : 0))
  if (n === 19) u[n - 1] = NaN
  else u[0] = u[0]! + 1
  const fit = fitSimilarity(x, y, u, y, n)
  expect(fit?.inliers).toBe(12)
  expect(fit?.m[2]).toBeCloseTo(tx, 10)
})

it('fits a split cloud without copying the three median inputs', () => {
  const n = 128, zero = new Float32Array(n)
  const x = Float32Array.from(zero, (_, i) => i % 2 ? 1.875 : 2.125)
  const y = Float32Array.from(zero, (_, i) => i % 4 < 2 ? 3.125 : 2.875)
  using slices = vi.spyOn(Float32Array.prototype, 'slice')
  const fit = fitTranslation(zero, zero, x, y, n)
  expect(slices).not.toHaveBeenCalled()
  expect(fit.inliers).toBe(n)
  expect(fit.m).toEqual([1, 0, 2, 0, 1, 3])
  expect(fit.medErr).toBe(Math.fround(Math.sqrt(1 / 32)))
  expect(fit.sumSq).toBe(n / 32)
})

it('takes both middle errors only among the accepted offsets', () => {
  const x = new Float32Array([2.125, 7, 1.875, 1.75, 7, 2.25, 2, NaN])
  const zero = new Float32Array(x.length)
  const y = new Float32Array(x.length).fill(1)
  const even = fitTranslation(zero, zero, x, y, 6)
  const odd = fitTranslation(zero, zero, x, y, 7)
  expect(even.m).toEqual([1, 0, 2, 0, 1, 1])
  expect(odd.m).toEqual(even.m)
  expect(even.mask).toEqual(new Uint8Array([1, 0, 1, 1, 0, 1]))
  expect(odd.inliers).toBe(5)
  expect(even.medErr).toBe(0.1875)
  expect(odd.medErr).toBe(0.125)
})

it('keeps the typed median order for a nonfinite translation sample', () => {
  const x = new Float32Array([-0.75, NaN, 0.5, 0.75, -1.625, -0.375])
  const zero = new Float32Array(x.length)
  const fit = fitTranslation(zero, zero, x, zero, x.length)
  expect(fit.m[2]).toBeCloseTo(0.41312800217762535, 12)
  expect(fit.medErr).toBe(0.21187200397253036)
})

it('bounds partition work on mirrored errors and keeps the original median ranks', () => {
  const n = 1020, zero = new Float32Array(n)
  const x = Float32Array.from(zero, (_, i) => (i < n / 2 ? i + 1 : i - n) / 2048)
  const y = new Float32Array(n).fill(1)
  using sort = vi.spyOn(Float32Array.prototype, 'sort')
  const fit = fitTranslation(zero, zero, x, y, n)
  // Each partition removes two endpoints. Only eight scans fit.
  expect(sort).toHaveBeenCalledOnce()
  expect(sort.mock.contexts[0]).toHaveLength(n - 16)
  expect(fit.inliers).toBe(n)
  expect(fit.m).toEqual([1, 0, 0, 0, 1, 1])
  expect(fit.medErr).toBe(255.5 / 2048)
})

it.for([
  [19, 3, 0, 13, 4.467064741232817],
  [21, 9, 1, 13, 4.405845586670512],
  [24, 6, 1, 12, -3.930553315049771],
] as const)('scores paired similarities and the last single hypothesis in order (%i points)', ([n, period, shift, inliers, tx]) => {
  const x = Float32Array.from({ length: n }, (_, i) => 28 * (i % 6) + 26)
  const y = Float32Array.from(x, (_, i) => 30 * Math.floor(i / 6) + 19)
  const u = x.map((v, i) => v + ((i + shift) % period < period / 2 ? 4 : -4) + (i % 5 === 2 ? 0.75 : 0))
  if (n !== 24) u[0] = u[0]! + 1
  const fit = fitSimilarity(x, y, u, y, n)
  expect(fit?.inliers).toBe(inliers)
  expect(fit?.m[2]).toBeCloseTo(tx, 10)
})

it('sets aside close translation points when the entire grid stays inside the similarity cutoff', () => {
  const n = 64
  const x = Float32Array.from({ length: n }, (_, i) => 32 * (i % 16) + 40)
  const y = Float32Array.from(x, (_, i) => 12 * Math.floor(i / 16) + 5)
  const u = x.map((v, i) => v + 4 + (i % 13 === 1 ? 0.875 : (i % 4) * 0.0625))
  const tr = fitTranslation(x, y, u, y, n)
  const full = fitSimilarity(x, y, u, y, n)
  let reads = 0
  const observed = new Proxy(x, { get(target, key) { reads++; return Reflect.get(target, key) } })
  expect(fitSimilarity(observed, y, u, y, n, 0.75, undefined, tr)).toEqual(full)
  expect(full?.inliers).toBe(61)
  expect(reads).toBeLessThan(600)
})

it.for([
  [13, 5, 0.75, 1, false, 0.75],
  [14, 4, 0.75, 0, false, 0.75],
  [13, 4, -0.75, 2, true, 0.75],
  [80, 5, 0.75, 0, true, 0.45],
] as const)('keeps distant votes separate from nearby points (%i points, period %i)', ([n, period, offset, phase, wide, threshold]) => {
  const x = Float32Array.from({ length: n }, (_, i) => 31 * (i % 14) + 40)
  const y = Float32Array.from(x, (_, i) => 25 * Math.floor(i / 14) + 18)
  if (wide) {
    x[n - 1] = 16384
    y[n - 1] = 32768
  }
  const u = x.map((v, i) => v + 4 + (i % period === phase ? offset : i % 5 === 3 ? 0.25 : i % 5 === 1 ? -0.125 : 0))
  const v = y.map((w, i) => w + (i % 3 === 1 ? 0.125 : i % 7 === 0 ? -0.125 : 0))
  const tr = fitTranslation(x, y, u, v, n, threshold)
  const full = fitSimilarity(x, y, u, v, n, threshold)
  expect(full).toBeDefined()
  expect(fitSimilarity(x, y, u, v, n, threshold, undefined, tr)).toEqual(full)
})
