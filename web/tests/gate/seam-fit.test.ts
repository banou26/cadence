import { describe, expect, it } from 'vite-plus/test'

import { fit, scenes, stepOf } from './seam-fit.ts'

describe('the shift of a piece of the edge', () => {
  it('clips the step per image axis after turning it back from the principal directions', () => {
    expect(stepOf([9, 8, 9], [-100, 0], [5, 1], 3).next).toEqual([7, -1])
    expect(stepOf([10, -8, 10], [100, 0], [0, 0], 3).next).toEqual([-2, -2])
  })

  it('steps only above both bounds and keeps only the trusted part of the result', () => {
    expect(stepOf([1000, 0, 1], [1000, 1], [3, 4], 1)).toEqual({ next: [2, 4], reading: 2 })
    expect(stepOf([1e-6, 0, 0], [1, 1], [0, 0], 1).next).toEqual([0, 0])
    expect(stepOf([200, 0, 150], [0, 0], [3, 4], 1).reading).toBeNull()
    expect(stepOf([400, 400, 400], [0, 0], [3, 4], 1).reading).toBeCloseTo(7 / Math.SQRT2)
  })

  it('finds a shift within a quarter pixel, removes tone and refuses weak directions or too little overlap', () => {
    const a = scenes.map((s) => fit(s))
    for (const i of [0, 1, 2, 3]) {
      const [x, y] = scenes[i]!.shift
      expect(Math.hypot(a[i]!.d[0] - x, a[i]!.d[1] - y)).toBeLessThan(0.25)
      expect(Math.abs(a[i]!.reading! - Math.hypot(x, y))).toBeLessThan(0.25)
    }
    expect(a[0]!.reading).toBeCloseTo(a[1]!.reading!, 3)
    expect(a[0]!.mismatch).toBeCloseTo(a[1]!.mismatch, 3)
    expect(a[3]!.mismatch).toBeLessThan(0.1)
    expect(a[4]!.reading).toBeNull()
    expect(a[5]!.reading).toBeCloseTo(2.5, 1)
    expect(a[6]!.cover).toBe(512)
    expect(a[6]!.reading).toBeCloseTo(3, 1)
    expect(a[7]!.cover).toBe(448)
    expect(a[7]!.reading).toBeNull()
    expect(a[7]!.mismatch).toBeGreaterThan(3)
    expect(a[8]!.reading).toBeNull()
  })
})
