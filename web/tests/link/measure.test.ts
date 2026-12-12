import { describe, expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { alignmentTimes, alignOn } from '../../src/link/measure.ts'
import { IDENTITY_MATRIX } from '../../src/seeds/host.ts'
import { recorder } from '../render/recorder.ts'

describe('the alignments on a recording card', () => {
  it.for([5000, 200000])('carries the measured pace across shots at %i ns per group of sums', async (ns) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? ns : 100 })
    const times = alignmentTimes()
    const map = storage(r.g.device, 16 * 16 * 4)
    const shot = async () => {
      const al = await alignOn(r.g, undefined, times)
      await al.align({ w: 16, h: 16, a: map, b: map }, [{ m: IDENTITY_MATRIX, map, width: 16, factor: 1, cells: 256 }], 'translation', 0.02, 6)
      al.destroy()
      return al.stats
    }
    const cold = await shot(), warm = await shot()
    map.destroy()
    expect(cold.steps).toBe(6)
    expect(warm.steps).toBe(cold.steps)
    expect(warm.gpuMs).toBeCloseTo(cold.gpuMs, 8)
    if (ns === 5000) {
      expect(warm.packs).toBe(true)
      expect(warm.submits).toBeLessThan(cold.submits)
    } else {
      expect(cold.packs).toBe(false)
      expect(warm.packs).toBe(false)
      expect(cold.submits).toBe(31)
      expect(warm.submits).toBe(31)
    }
  })

  it.for([true, false])('one wait per submit, including the last states of each group (timestamps %s)', async (timestamps) => {
    const r = recorder({ timestamps, rate: (label) => label === 'measure sums' ? 5000 : 100 })
    const al = await alignOn(r.g, () => undefined)
    const map = storage(r.g.device, 16 * 16 * 4)
    const level = { w: 16, h: 16, a: map, b: map }
    const job = { m: IDENTITY_MATRIX, map, width: 16, factor: 1, cells: 256 }
    const chunks = Array.from({ length: 65 }, () => [job])
    const results = await al.alignMany(level, chunks, 'translation', 0.02, 1)
    al.destroy()
    map.destroy()
    expect(results).toHaveLength(65)
    expect(results.every(([m]) => m?.length === 9 && m.every(Number.isFinite))).toBe(true)
    const { submits, reads, timed, paced, readBytes, gpuMs } = al.stats
    const maps = r.calls.filter((c) => c.startsWith('mapAsync')).length
    const waits = r.calls.filter((c) => c === 'onSubmittedWorkDone').length
    expect(maps + waits).toBe(submits)
    expect(maps).toBe(timestamps ? submits : reads)
    expect(timed).toBe(timestamps ? submits : 0)
    expect(paced).toBe(submits)
    expect(reads).toBe(2)
    expect(readBytes).toBe(65 * 1024 + 16 * timed)
    if (timestamps) expect(gpuMs).toBeCloseTo(r.now(), 8)
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})
