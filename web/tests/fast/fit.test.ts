import { expect, it } from 'vite-plus/test'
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
