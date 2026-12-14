import { describe, expect, it } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { alignmentTimes, alignOn, sumGrid } from '../../src/link/measure.ts'
import { IDENTITY_MATRIX } from '../../src/seeds/host.ts'
import { recorder } from '../render/recorder.ts'

describe('the alignments on a recording card', () => {
  it('releases the shot and carried buffers even when the player cancels at the first submit', async () => {
    const r = recorder({ timestamps: true })
    const al = await alignOn(r.g, () => { throw new Error('left') })
    const map = storage(r.g.device, 16 * 16 * 4)
    const level = { w: 16, h: 16, a: map, b: map }
    const job = { m: IDENTITY_MATRIX, map, width: 16, factor: 1, cells: 256 }
    let released = 0
    await expect(al.align(level, [job], 'translation', 0.02, 1, { buffers: [], done: () => { released++ } })).rejects.toThrow('left')
    al.destroy()
    map.destroy()
    expect(released).toBe(1)
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('requires resident alignment maps to match the offsets of their jobs', async () => {
    const r = recorder()
    const al = await alignOn(r.g)
    const map = storage(r.g.device, 16 * 16 * 4)
    const level = { w: 16, h: 16, a: map, b: map }
    const job = { m: IDENTITY_MATRIX, map: al.weights, width: 16, factor: 1, cells: 256 }
    await expect(al.align(level, [job, job], 'translation', 0.02, 1)).rejects.toThrow('Misplaced alignment weights')
    expect(al.stats.submits).toBe(0)
    await al.align(level, [job, { ...job, at: 256 }], 'translation', 0.02, 1)
    expect(r.calls.filter((c) => c.startsWith('copyBufferToBuffer ') && c.endsWith(' 1024'))).toHaveLength(1)
    al.destroy()
    map.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('shares the two sides of neighbouring pairs and protects frames needed later in a chunk', async () => {
    const { g, calls, device, made } = recorder()
    const al = await alignOn(g)
    const size = 32 * 16
    const frames = Array.from({ length: 9 }, () => storage(g.device, size * 4))
    const weights = storage(g.device, 4 * 8)
    const offsets: number[][] = []
    const save = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, from, bytes) => {
      if (data instanceof Uint8Array && data.byteLength === 4 * 80) {
        const words = new Uint32Array(data.buffer, data.byteOffset, data.length / 4)
        offsets.push(Array.from(words.filter((_, i) => i % 20 === 15 || i % 20 === 16), (n) => n / size))
      }
      save(b, at, data, from, bytes)
    }
    const pair = (a: number, b: number) => ({
      m: IDENTITY_MATRIX, a: frames[a]!, b: frames[b]!, map: weights, width: 4, cells: 8, factor: 8,
    })
    const first = [pair(0, 1), pair(1, 2), pair(2, 3), pair(3, 4)]
    const second = [pair(5, 6), pair(6, 7), pair(7, 8), pair(8, 0)]
    const level = { w: 32, h: 16 }
    const copies = () => calls.filter((c) => c.startsWith('copyBufferToBuffer ') && c.endsWith(' 2048')).length
    await al.alignMany(level, [first, second, second], 'translation', 0.02, 1)
    expect(copies()).toBe(9)
    expect(offsets).toEqual([[0, 1, 1, 2, 2, 3, 3, 4], [5, 6, 6, 7, 7, 1, 1, 0], [5, 6, 6, 7, 7, 1, 1, 0]])
    await al.align(level, [pair(7, 8)], 'translation', 0.02, 1)
    expect(copies()).toBe(9)
    await al.align(level, first, 'translation', 0.02, 1)
    expect(copies()).toBe(14)
    al.destroy()
    weights.destroy()
    frames.forEach((b) => b.destroy())
    expect(made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('tests the union once per common weight cell, including partial groups and mismatched grids', async () => {
    const { g, calls } = recorder()
    const al = await alignOn(g)
    const frame = storage(g.device, 16), map = storage(g.device, 960 * 540 * 4)
    const run = async (w: number, h: number, factors: number[]) => {
      const jobs = factors.map((factor) => ({
        m: IDENTITY_MATRIX, map, width: w / factor, factor, cells: w / factor * Math.ceil(h / factor),
      }))
      const from = calls.length
      await al.align({ w, h, a: frame, b: frame }, jobs, 'translation', 0.02, 1)
      return calls.slice(from).find((x) => x.startsWith('  dispatchWorkgroups'))
    }
    expect(await run(1920, 1080, [8, 8])).toBe('  dispatchWorkgroups 15 9')
    expect(await run(960, 540, [4])).toBe('  dispatchWorkgroups 15 9')
    expect(await run(960, 540, [1, 4])).toBe('  dispatchWorkgroups 60 34')
    expect(await run(960, 537, [4])).toBe('  dispatchWorkgroups 60 34')
    al.destroy()
    frame.destroy()
    map.destroy()
  })

  it('covers each quarter exactly once when a submit starts or ends within a job', () => {
    for (let jobs = 1; jobs <= 8; jobs++) {
      for (let start = 0; start < 4 * jobs; start++) {
        for (let stop = start + 1; stop <= 4 * jobs; stop++) {
          const work: number[] = []
          for (let q = start; q < stop;) {
            const [width, height] = sumGrid(jobs, q, stop - q)
            expect(width * height).toBeGreaterThan(0)
            expect(q % 4 + width).toBeLessThanOrEqual(4)
            for (let row = 0; row < height; row++) {
              for (let col = 0; col < width; col++) work.push(q + 4 * row + col)
            }
            q += width * height
          }
          expect(work).toEqual(Array.from({ length: stop - start }, (_, i) => start + i))
        }
      }
      // The next solve and any later steps can share the submit, never the dispatch.
      expect(sumGrid(jobs, 0, 4 * jobs + 5)).toEqual([4, jobs])
    }
  })

  it('on a warm card, runs a chunk together and never replaces its shared maps mid-submit', async () => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 5000 : 100 })
    const times = alignmentTimes()
    for (let i = 0; i < 3; i++) times.packer.seen(1, 0.16, true)
    times.packer.seen(20, 20, false, 20)
    times.levels.set(960, { prep: 0.25, step: 0.1, quarter: 0.2 })
    const al = await alignOn(r.g, undefined, times)
    const map = storage(r.g.device, 960 * 540 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 960, factor: 1, cells: 960 * 540 }
    const chunks = Array.from({ length: 16 }, () => Array.from({ length: 4 }, () => job))
    await al.alignMany({ w: 960, h: 540, a: map, b: map }, chunks, 'translation', 0.02, 6)
    al.destroy()
    map.destroy()
    expect(al.stats.submits).toBe(chunks.length)
    expect(r.calls.filter((c) => c.startsWith('beginComputePass'))).toHaveLength(chunks.length)
    expect(r.calls.filter((c) => c.startsWith('  dispatchWorkgroups'))).toHaveLength(chunks.length * (5 + 6 * 2))
    expect(r.calls.filter((c) => c === '  dispatchWorkgroups 128 4')).toHaveLength(chunks.length * 6)
    expect(al.stats.steps).toBe(chunks.length * 6)
    expect(al.stats.reads).toBe(1)
    expect(al.stats.longestGpu).toBeLessThan(40)
    expect(al.stats.readBytes).toBe(chunks.length * (1024 + 16))
  })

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
    // The recording card leaves the point count at zero. Each first quarter still needs measuring.
    expect(readBytes).toBe(65 * 1024 + 16 * timed + (timestamps ? 65 * 4 : 0))
    if (timestamps) expect(gpuMs).toBeCloseTo(r.now(), 8)
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})
