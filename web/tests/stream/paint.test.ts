import { describe, expect, it } from 'vite-plus/test'
import { FAR } from '../../src/render/host.ts'
import { LAYERS } from '../../src/render/index.ts'
import { requiredRange } from '../../src/stream/paint.ts'

describe('the frames for a checked output', () => {
  it('keeps every possible supplier, even after skipping a run of held outputs', () => {
    for (const count of [4, 32, 101, 360]) {
      for (const stride of [1, 4, 23, 64]) {
        let through = -1
        const store = new Map<number, number>()
        for (let k = 0; k < count * 2.5; k += stride) {
          const t = 0.4 * k
          const n = Math.min(count - 1, Math.round(t))
          const range = requiredRange(n, count, through)
          if (range) {
            expect(range.first).toBeGreaterThan(through)
            expect(range.last).toBeLessThan(count)
            for (let i = range.first; i <= range.last; i++) store.set(i % LAYERS, i)
            through = range.last
          }
          for (let i = Math.max(0, Math.ceil(t - FAR)); i <= Math.min(count - 1, t + FAR); i++) {
            if (store.get(i % LAYERS) !== i) throw new Error(`missing supplier ${i} at ${t}`)
          }
        }
      }
    }
  })
})
