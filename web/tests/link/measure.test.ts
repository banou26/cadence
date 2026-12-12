import { describe, expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { alignOn } from '../../src/link/measure.ts'
import { IDENTITY_MATRIX } from '../../src/seeds/host.ts'
import { recorder } from '../render/recorder.ts'

describe('the alignments on a recording card', () => {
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
