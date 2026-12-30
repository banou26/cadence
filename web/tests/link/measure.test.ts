import { describe, expect, it, vi } from 'vite-plus/test'

import { storage } from '../../src/device.ts'
import { alignmentTimes, alignOn, sumGrid } from '../../src/link/measure.ts'
import { IDENTITY_MATRIX } from '../../src/seeds/host.ts'
import { queuedMs, recorder, selectedPoints, watch } from '../render/recorder.ts'

/** How many submits left before each wait. */
const waitsOf = (calls: string[]) => {
  const out: number[] = []
  let sent = 0
  for (const call of calls) {
    if (call.startsWith('submit ')) sent++
    if (call.startsWith('mapAsync ')) { out.push(sent); sent = 0 }
  }
  return out
}

/** The sums of these levels always sent whole, or always in pieces, where the card would try both. */
const always = (pieces: boolean, times = alignmentTimes()) => {
  for (const w of [512, 960, 1920]) times.ways.set(w, () => ({ pieces, took: () => false }))
  return times
}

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

  it('keeps fixed bindings while consecutive calls replace pictures and regions', async () => {
    const r = recorder({ timestamps: true, rate: () => 100 })
    selectedPoints(r, 131071)
    const al = await alignOn(r.g, undefined, always(false))
    const maps = Array.from({ length: 6 }, () => storage(r.g.device, 32400 * 4))
    const run = async (i: number, model: string, scale: number, steps: number) => {
      const start = r.calls.length
      const job = { m: IDENTITY_MATRIX, map: maps[i]!, width: 240, factor: 8, cells: 32400 }
      await al.align({ w: 1920, h: 1080, a: maps[i + 1], b: maps[i + 2] }, [job], model, scale, steps)
      const calls = r.calls.slice(start)
      return { writes: calls.filter((x) => x.startsWith('writeBuffer ')).length, groups: calls.filter((x) => x.startsWith('createBindGroup ')).length }
    }
    using bindings = vi.spyOn(r.device, 'createBindGroup')
    const first = await run(0, 'translation', 0.02, 6)
    const groups = bindings.mock.calls.map(([d]) => new Map([...d.entries].map((e) => [e.binding, (e.resource as GPUBufferBinding).buffer])))
    const head = groups.find((g) => g.has(7) && g.has(9))?.get(7)
    const steps = groups.filter((g) => g.has(13))
    expect(head).toBeDefined()
    expect(steps).toHaveLength(6)
    for (const step of steps) expect(step.get(7)).toBe(head)
    const gathers = groups.filter((g) => g.has(15))
    expect(gathers).toHaveLength(1)
    const samples = gathers[0]!.get(15)
    expect(gathers[0]!.get(1)).toBe(maps[1])
    expect(samples).toBeDefined()
    const sums = groups.filter((g) => g.has(14))
    expect(sums.length).toBeGreaterThan(0)
    for (const sum of sums) {
      expect(sum.get(1)).toBe(samples)
      expect(sum.get(2)).toBe(maps[2])
    }
    bindings.mockClear()
    const repeated = await run(3, 'translation', 0.02, 6)
    const inputs = bindings.mock.calls.map(([d]) => [...d.entries]).filter((row) => row.some((e) => e.binding === 15))
    expect(inputs).toHaveLength(1)
    expect((inputs[0]!.find((e) => e.binding === 1)!.resource as GPUBufferBinding).buffer).toBe(maps[4])
    expect(repeated.writes).toBe(2)
    // Gathering the new first picture needs one fresh binding. Keep the original limit for all other passes.
    expect((inputs[0]!.find((e) => e.binding === 15)!.resource as GPUBufferBinding).buffer).toBe(samples)
    expect(repeated.groups - inputs.length).toBeLessThanOrEqual(5)
    expect(first.groups).toBeGreaterThan(repeated.groups)
    expect((await run(0, 'similarity', 0.02, 6)).writes).toBeGreaterThan(2)
    expect((await run(0, 'translation', 0.04, 6)).writes).toBeGreaterThan(2)
    expect((await run(0, 'translation', 0.02, 10)).writes).toBeGreaterThan(2)
    expect(r.stale).toEqual([])
    al.destroy()
    for (const map of maps) map.destroy()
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

  it('binds each picture directly, sharing the point ranks and adjacent equal second pictures', async () => {
    const r = recorder({ timestamps: true, rate: () => 100 })
    const { g, calls, device, made } = r
    const settings = watch(r, 0), starts = watch(r, 14)
    const times = always(false, alignmentTimes(12))
    times.levels.set(1920, { prep: 0.2, step: 0.1, quarter: 0.1 })
    for (let i = 0; i < 4; i++) times.packer.seen(1, 0.1, true)
    times.packer.seen(60, 6, false, 6)
    const al = await alignOn(g, undefined, times)
    const frames = Array.from({ length: 7 }, () => storage(g.device, 1920 * 1080 * 4))
    const weights = storage(g.device, 4 * 32400)
    const pair = (a: number, b: number) => ({
      m: IDENTITY_MATRIX, a: frames[a]!, b: frames[b]!, map: weights, width: 240, cells: 32400, factor: 8,
    })
    const mixed = [pair(0, 1), pair(1, 5), pair(2, 5), pair(3, 6)]
    const common = [pair(3, 0), pair(3, 1), pair(3, 2), pair(3, 4)]
    using bindings = vi.spyOn(device, 'createBindGroup')
    await al.alignMany({ w: 1920, h: 1080 }, [mixed, common], 'translation', 0.02, 2)
    expect(calls.filter((c) => c.startsWith('copyBufferToBuffer ') && c.endsWith(' 8294400'))).toHaveLength(0)
    expect(made.some((b) => b.bytes === 8 * 1920 * 1080 * 4)).toBe(false)
    const groups = bindings.mock.calls.map(([d]) => new Map([...d.entries].map((e) => [e.binding, e.resource as GPUBufferBinding])))
    const lists = groups.filter((group) => group.has(15))
    expect(lists.map((group) => [1, 16, 17, 18].map((b) => frames.indexOf(group.get(b)!.buffer))))
      .toEqual([[0, 1, 2, 3], [3, 3, 3, 3]])
    expect(lists.every((group) => group.size === 9 && group.get(9)!.buffer.size >= (18 * 1080 + 1) * 4)).toBe(true)
    const jobs = (label: string) => settings().filter((s) => s.label === 'measure ' + label).map((s) => s.words[3])
    expect(jobs('unite')).toEqual([4, 4])
    expect(jobs('listRows')).toEqual([4, 4])
    const sums = groups.filter((group) => group.has(14))
    expect(sums.every((group) => group.get(1)!.buffer === lists[0]!.get(15)!.buffer)).toBe(true)
    expect(sums.map((group) => frames.indexOf(group.get(2)!.buffer))).toEqual([1, 5, 6, 0, 1, 2, 4])
    const sent = starts().map(({ words, across, down }) => [words[0], words[1], across, down])
    const first = [[0, 0, 128, 1], [1, 0, 128, 2], [3, 0, 128, 1]]
    const second = [0, 1, 2, 3].map((i) => [i, 0, 128, 1])
    expect(sent).toEqual([...first, ...first, ...second, ...second])
    await expect(al.align({ w: 1920, h: 1080 }, [mixed[0]!, { ...mixed[1]!, a: undefined }], 'translation', 0.02, 1))
      .rejects.toThrow('Incomplete alignment pictures')
    al.destroy()
    weights.destroy()
    frames.forEach((b) => b.destroy())
    expect(r.stale).toEqual([])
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
      return calls.slice(from).filter((x) => x.startsWith('  dispatchWorkgroups')).slice(0, 4)
        .map((x) => x.trim().split(' ').slice(1).map(Number))
    }
    // Mark cells, count four grid rows per group, scan once, then gather every pixel row.
    expect(await run(1920, 1080, [8, 8])).toEqual([[15, 9], [34, 1], [1, 1], [270, 1]])
    expect(await run(960, 540, [4])).toEqual([[15, 9], [34, 1], [1, 1], [135, 1]])
    expect(await run(960, 540, [1, 4])).toEqual([[60, 34], [135, 1], [1, 1], [135, 1]])
    expect(await run(960, 537, [4])).toEqual([[60, 34], [135, 1], [1, 1], [135, 1]])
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

  it.for([
    { w: 1920, h: 1080, most: 16 },
    { w: 960, h: 540, most: 32 },
  ])('in pieces, sends each workgroup of every job once and in order at a width of $w', async ({ w, h, most }) => {
    const run = async (pieces: boolean) => {
      const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 5000 : 100 })
      selectedPoints(r, 131071)
      const sums = watch(r, 14)
      const al = await alignOn(r.g, undefined, always(pieces))
      const map = storage(r.g.device, 32400 * 4)
      const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
      await al.align({ w, h, a: map, b: map }, [job, job, job], 'translation', 0.02, 4)
      al.destroy()
      map.destroy()
      expect(r.made.filter((b) => !b.destroyed)).toEqual([])
      const sent = sums()
      return { sent, steps: al.stats.steps, groups: sent.flatMap(({ words: [job, first], across, down }) =>
        Array.from({ length: down }, (_, y) => Array.from({ length: across }, (_, x) => 128 * (job! + y) + first! + x)).flat()) }
    }
    const whole = await run(false), small = await run(true)
    expect(small.steps).toBe(4)
    expect(small.groups).toEqual(Array.from({ length: 4 * 3 * 128 }, (_, i) => i % (3 * 128)))
    expect([...whole.groups].sort((a, b) => a - b)).toEqual([...small.groups].sort((a, b) => a - b))
    expect(small.sent.every((x) => x.across === most && x.down === 1)).toBe(true)
    expect(Math.max(...whole.sent.map((x) => x.across))).toBe(128)
  })

  it.for([
    { w: 1920, h: 1080, most: 16, better: true, timestamps: true },
    { w: 1920, h: 1080, most: 16, better: false, timestamps: true },
    { w: 1920, h: 1080, most: 16, better: true, timestamps: false },
    { w: 480, h: 270, most: 127, better: true, timestamps: true },
  ])('tries both ways, then keeps what this card finishes sooner: %o', async ({ w, h, most, better, timestamps }) => {
    const r = recorder({ timestamps, rate: (label, groups) => label === 'measure sums' ? (groups <= most) === better ? 4000 : 9000 : 100 })
    selectedPoints(r, 131071)
    const sums = watch(r, 14)
    const times = alignmentTimes()
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    // Two shots of one device. A fast card's submit holds a whole alignment, and each is one reading of 16.
    const shot = async (turns: number) => {
      const from = r.calls.length
      const al = await alignOn(r.g, undefined, times)
      for (let i = 0; i < turns; i++) await al.align({ w, h, a: map, b: map }, [job, job], 'translation', 0.02, 6)
      al.destroy()
      const pieces = sums(from).map((x) => x.across === most)
      return { any: pieces.some(Boolean), all: pieces.every(Boolean) }
    }
    const tries = timestamps && w === 1920
    expect(await shot(20)).toEqual({ any: tries, all: false })
    expect(await shot(4)).toEqual({ any: tries && better, all: tries && better })
    map.destroy()
  })

  it('in pieces, sends the empty workgroups with the last piece that holds points', async () => {
    for (const [points, sizes] of [[0, [128]], [16384, [128]], [16385, [16, 112]], [40000, [16, 16, 96]], [114688, [16, 16, 16, 16, 16, 16, 32]]] as const) {
      // (slow enough that a quarter goes alone: a chunk sent at once does not know its points yet)
      const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 200000 : 100 })
      selectedPoints(r, points)
      const sums = watch(r, 14)
      const al = await alignOn(r.g, undefined, always(true))
      const map = storage(r.g.device, 32400 * 4)
      const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
      await al.align({ w: 1920, h: 1080, a: map, b: map }, [job, job], 'translation', 0.02, 3)
      al.destroy()
      // the chunk's first quarter brings the number of points: the steps after it know the empty rest
      const last = sums().slice(-2 * sizes.length)
      expect(last.map((x) => x.across), `${points} points`).toEqual([...sizes, ...sizes])
      expect(last.map((x) => x.words[1]!)).toEqual([...sizes, ...sizes].map((_, i, all) => all.slice(i - i % sizes.length, i).reduce((a, b) => a + b, 0)))
    }
  })

  it.for([
    // A lone quarter of a half size level is one piece either way. So is a small region's whole job.
    { w: 960, h: 540, points: 131071, ns: 200000, differ: false },
    { w: 1920, h: 1080, points: 16384, ns: 5000, differ: false, jobs: 1 },
    { w: 1920, h: 1080, points: 131071, ns: 200000, differ: true },
    { w: 960, h: 540, points: 131071, ns: 5000, differ: true },
  ])('takes a reading only where the two ways send different work: %o', async ({ w, h, points, ns, differ, jobs = 2 }) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? ns : 100 })
    selectedPoints(r, points)
    const times = alignmentTimes()
    let told = 0
    times.ways.set(w, () => ({ pieces: false, took: () => { told++; return false } }))
    const al = await alignOn(r.g, undefined, times)
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    for (let i = 0; i < 4; i++) await al.align({ w, h, a: map, b: map }, Array.from({ length: jobs }, () => job), 'translation', 0.02, 4)
    al.destroy()
    if (differ) expect(told).toBeGreaterThan(3)
    else expect(told).toBe(0)
  })

  it('leaves the number of packs sharing a wait to the diagnostic flight policy', async () => {
    const r = recorder({ timestamps: true, rate: () => 100 })
    const times = always(false, alignmentTimes(0.25))
    times.levels.set(1920, { prep: 0.125, step: 0.125, quarter: 0.125 })
    times.packer.room = () => 0.25
    times.flight.fits = () => true
    const al = await alignOn(r.g, undefined, times)
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    try {
      await al.align({ w: 1920, h: 1080, a: map, b: map }, [job], 'translation', 0.02, 9)
      expect(waitsOf(r.calls)).toEqual([23])
    } finally { al.destroy(); map.destroy() }
  })

  it('stops pricing the layout once settled while continuing to time and pace every submit', async () => {
    const r = recorder({ timestamps: true, rate: (name) => name === 'measure sums' ? 4000 : 100 })
    selectedPoints(r, 131071)
    const times = alignmentTimes()
    let told = 0, paced = 0
    times.ways.set(1920, () => ({ pieces: false, settled: true, took: () => { told++; return false } }))
    const al = await alignOn(r.g, () => { paced++; return undefined }, times)
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    await al.align({ w: 1920, h: 1080, a: map, b: map }, [job, job], 'translation', 0.02, 6)
    expect(al.stats.steps).toBe(6)
    expect(al.stats.timed).toBeGreaterThan(1)
    expect(al.stats.timed).toBe(al.stats.submits)
    expect(al.stats.paced).toBe(al.stats.submits)
    expect(paced).toBeGreaterThanOrEqual(al.stats.submits)
    expect(told).toBe(0)
    al.destroy()
    map.destroy()
  })

  it('tells a way what one workgroup with points took, whatever a submit holds', async () => {
    const told: number[] = []
    const run = async (rate: (group: number) => number, points: number, calls: number[]) => {
      let sent = 0
      const r = recorder({ timestamps: true, rate: (label, groups) => {
        if (label !== 'measure sums') return 0
        const ns = rate(sent)
        sent += groups
        return ns
      } })
      selectedPoints(r, points)
      const times = alignmentTimes(12)
      told.length = 0
      times.ways.set(1920, () => ({ pieces: false, took: (ms) => { told.push(ms); return false } }))
      const al = await alignOn(r.g, () => undefined, times)
      const map = storage(r.g.device, 32400 * 4)
      const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
      for (const jobs of calls) await al.align({ w: 1920, h: 1080, a: map, b: map }, Array.from({ length: jobs }, () => job), 'translation', 0.02, 6)
      al.destroy()
      return al.stats
    }
    // a fast card: whole alignments of one, four and two jobs in a submit, always 5 us a workgroup
    const fast = await run(() => 5000, 131071, [1, 4, 2, 4, 1])
    expect(fast.packs).toBe(true)
    expect(told.length).toBeGreaterThan(4)
    for (const ms of told) expect(ms).toBeCloseTo(0.005, 9)
    // a slower one: quarters that wait together, each at a price of its own
    const price = (group: number) => 34000 + 300 * (Math.floor(group / 32) % 7)
    const slow = await run(price, 131071, [2, 2])
    expect(slow.packs).toBe(false)
    expect(slow.submits).toBeGreaterThan(80)
    expect(told).toHaveLength(2 * 6 * 8)
    told.forEach((ms, quarter) => expect(ms, `quarter ${quarter}`).toBeCloseTo(price(32 * quarter) / 1e6, 9))
  })

  it.for([960, 1920])('keeps a full quarter price only when both layouts use one dispatch at width %i', async (w) => {
    const r = recorder({ timestamps: true, rate: (name) => name === 'measure sums' ? 3000 : 100 })
    const choose = selectedPoints(r, 69923)
    const times = alignmentTimes(12)
    const map = storage(r.g.device, 32400 * 4)
    const level = { w, h: w * 9 / 16, a: map, b: map }
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: w / 240, cells: 32400 }
    let settle = false, settled = false
    times.ways.set(w, () => ({
      pieces: false,
      took: () => {
        if (!settle || settled) return false
        settled = true
        return true
      },
    }))
    const al = await alignOn(r.g, undefined, times)
    await al.align(level, [job], 'translation', 0.02, 10)
    const price = times.levels.get(w)!.quarter!
    expect(price).toBeGreaterThanOrEqual(0.096)
    settle = true
    await al.align(level, [job], 'translation', 0.02, 10)
    expect(settled).toBe(true)
    // Every remaining list is too short to measure a new full quarter.
    choose(1100)
    for (let i = 0; i < 5; i++) await al.align(level, [job], 'translation', 0.02, 10)
    if (w === 960) {
      expect(times.levels.get(w)!.quarter).toBe(price)
      expect(al.whole([[w, 10]]).fits()).toBe(true)
    } else {
      expect(times.levels.get(w)!.quarter).toBeUndefined()
      expect(al.whole([[w, 10]]).fits()).toBe(false)
    }
    al.destroy()
    map.destroy()
  })

  it('forgets the price of a quarter when the way is settled', async () => {
    // whole quarters stay under the packer's 1 ms a unit, quarters in pieces do not
    const r = recorder({ timestamps: true, rate: (label, groups) => label === 'measure sums' ? groups <= 16 ? 36000 : 24000 : 100 })
    selectedPoints(r, 131071)
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    const last = async (times: ReturnType<typeof alignmentTimes>) => {
      const al = await alignOn(r.g, undefined, times)
      let submits = 0
      for (let i = 0; i < 40; i++) {
        const before = al.stats.submits
        await al.align({ w: 1920, h: 1080, a: map, b: map }, [job, job], 'translation', 0.02, 6)
        submits = al.stats.submits - before
      }
      al.destroy()
      return submits
    }
    expect(await last(alignmentTimes(12))).toBe(await last(always(false, alignmentTimes(12))))
  })

  it('limits a live alignment when warm estimates understate the cost of a packed job', async () => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 60000 : 100 })
    selectedPoints(r, 131071)
    const times = alignmentTimes(12)
    for (let i = 0; i < 3; i++) times.packer.seen(1, 0.6, true)
    times.packer.seen(40, 20, false, 20)
    times.levels.set(1920, { prep: 0.25, step: 0.1, quarter: 0.6 })
    const al = await alignOn(r.g, undefined, times)
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    await al.align({ w: 1920, h: 1080, a: map, b: map }, [job, job, job, job], 'translation', 0.02, 6)
    al.destroy()
    map.destroy()
    expect(al.stats.steps).toBe(6)
    expect(al.stats.timed).toBe(al.stats.submits)
    expect(al.stats.gpuMs).toBeCloseTo(r.now(), 8)
    expect(al.stats.longestGpu).toBeLessThan(100)
    expect(al.stats.longestEstimate).toBeLessThanOrEqual(12)
  })

  it('on a warm card, runs a chunk together and never replaces its shared maps mid-submit', async () => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 5000 : 100 })
    const times = always(false)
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
    expect(r.calls.filter((c) => c.startsWith('  dispatchWorkgroups'))).toHaveLength(chunks.length * (4 + 6 * 2))
    expect(r.calls.filter((c) => c === '  dispatchWorkgroups 128 4')).toHaveLength(chunks.length * 6)
    expect(al.stats.steps).toBe(chunks.length * 6)
    expect(al.stats.reads).toBe(1)
    expect(al.stats.longestGpu).toBeLessThan(40)
    expect(al.stats.readBytes).toBe(chunks.length * (1024 + 16))
  })

  // The first case replays shot 204 on integrated AMD. The last 768 points and
  // the empty quarter each took one timer tick. Also try cheap work first and reuse the estimates.
  it.for([
    { count: 66304, ns: [3801088, 3932160, 65536, 65536], steps: 6, calls: 1 },
    { count: 131071, ns: [131072, 3932160, 3932160, 3932160], steps: 6, calls: 1 },
    { count: 65536, ns: [105760, 2500000, 6000, 6000], steps: 10, calls: 4 },
  ])('paces uneven alignment work on a warm device with $count selected points', async ({ count, ns, steps, calls }) => {
    let quarters = 0
    const r = recorder({ timestamps: true, step: 65536, rate: (label, groups) => {
      if (label !== 'measure sums') return label === 'measure step' ? 40000 : 250
      let cost = 0
      for (let i = 0; i < groups; i += 32) cost += ns[quarters++ % 4]!
      return cost / groups
    } })
    selectedPoints(r, count)
    const times = always(false)
    for (let i = 0; i < 16; i++) times.packer.seen(1, 0.065536, true)
    times.packer.seen(20, 6, false, 6)
    times.levels.set(1920, { prep: 0.3, step: 0.07 })
    const al = await alignOn(r.g, undefined, times)
    const map = storage(r.g.device, 32400 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 240, factor: 8, cells: 32400 }
    for (let i = 0; i < calls; i++) await al.align({ w: 1920, h: 1080, a: map, b: map }, [job, job, job, job], 'translation', 0.02, steps)
    al.destroy()
    map.destroy()
    expect(quarters).toBe(16 * steps * calls)
    expect(al.stats.steps).toBe(steps * calls)
    expect(al.stats.longestGpu).toBeLessThan(100)
    if (count === 66304) expect(al.stats.submits).toBe(1 + 6 * (4 * 3 + 1))
  })

  it.for([
    { count: 0, widths: [128] },
    { count: 32768, widths: [128] },
    { count: 32769, widths: [32, 96] },
    { count: 65536, widths: [32, 96] },
    { count: 65537, widths: [32, 32, 64] },
    { count: 98304, widths: [32, 32, 64] },
    { count: 98305, widths: [32, 32, 32, 32] },
  ])('writes the empty tail with the last occupied quarter for $count points', async ({ count, widths }) => {
    const groups: number[] = []
    const r = recorder({ timestamps: true, rate: (label, n) => {
      if (label !== 'measure sums') return 100
      groups.push(n)
      return 200000
    } })
    selectedPoints(r, count)
    const al = await alignOn(r.g, undefined, always(false))
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await al.align({ w: 512, h: 256, a: map, b: map }, [job, job], 'translation', 0.02, 2)
    al.destroy()
    map.destroy()
    // The initial probe returns the point count, so its first 32 groups always run alone.
    const first = widths.length === 1 ? [32, 96] : widths
    expect(groups).toEqual([...first, ...widths, ...widths, ...widths])
  })

  it('can start grouping when the first fast quarter costs more than the median', async () => {
    let first = true
    const r = recorder({ timestamps: true, rate: (label) => {
      if (label !== 'measure sums') return 100
      const rate = first ? 9100 : 4600
      first = false
      return rate
    } })
    selectedPoints(r, 131071)
    const al = await alignOn(r.g)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await al.align({ w: 512, h: 256, a: map, b: map }, [job, job, job, job], 'translation', 0.02, 6)
    al.destroy()
    map.destroy()
    expect(al.stats.steps).toBe(6)
    expect(waitsOf(r.calls).length).toBeLessThanOrEqual(10)
  })

  it.for([
    // chunks of 0.4 and 1.6 ms, a pack each
    { ns: 500, waits: [16, 16, 8] },
    { ns: 2000, waits: [7, 7, 7, 7, 7, 5] },
  ])('lets packs follow each other across chunks behind one wait, 16 of them or 12 ms, priced by the call before ($ns ns)', async ({ ns, waits }) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? ns : 100 })
    selectedPoints(r, 32768)
    const times = always(false, alignmentTimes(12))
    for (let i = 0; i < 3; i++) times.packer.seen(1, 0.16, true)
    times.packer.seen(20, 20, false, 20)
    const al = await alignOn(r.g, () => undefined, times)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    const align = () => al.alignMany({ w: 512, h: 256, a: map, b: map }, Array.from({ length: 40 }, () => [job]), 'translation', 0.02, 6)
    await align()
    const from = r.calls.length
    const results = await align()
    al.destroy()
    map.destroy()
    expect(results).toHaveLength(40)
    expect(al.stats.steps).toBe(2 * 40 * 6)
    expect(al.stats.paced).toBe(al.stats.submits)
    expect(al.stats.timed).toBe(al.stats.submits)
    expect(waitsOf(r.calls.slice(from))).toEqual(waits)
  })

  it('queues no more than 48 ms behind packs over few points, though the next hold all of them', async () => {
    // a full quarter of a job takes 0.6 ms, one of the first chunks' a thirtieth
    let chunk = 0, few = 0
    const r = recorder({ timestamps: true, rate: (label) => {
      if (label === 'measure unite') points(chunk++ < few ? 1000 : 131072)
      return label === 'measure sums' ? (chunk > few ? 600_000 : 20_000) / 32 : 100
    } })
    const points = selectedPoints(r), ms = queuedMs(r)
    const al = await alignOn(r.g, undefined, always(false, alignmentTimes(12)))
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    const most = async (chunks: number) => {
      chunk = ms.length = 0
      await al.alignMany({ w: 512, h: 256, a: map, b: map }, Array.from({ length: chunks }, () => [job, job, job, job]), 'translation', 0.02, 6)
      return Math.max(...ms)
    }
    expect(await most(6)).toBeLessThan(12)
    const behind = []
    for (few = 1; few <= 6; few++) behind.push(await most(few + 6))
    al.destroy()
    map.destroy()
    expect(Math.max(...behind)).toBeGreaterThan(24)
    expect(Math.max(...behind)).toBeLessThan(48)
  })

  it('waits for every pack without GPU timestamps', async () => {
    const r = recorder({ rate: (label) => label === 'measure sums' ? 500 : 100 })
    using _clock = vi.spyOn(performance, 'now').mockImplementation(r.now)
    const al = await alignOn(r.g)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await al.align({ w: 512, h: 256, a: map, b: map }, [job, job, job, job], 'translation', 0.02, 6)
    al.destroy()
    map.destroy()
    const passes = r.calls.filter((c) => c.startsWith('beginComputePass')).length
    expect(passes).toBeLessThan((1 + 6 * 17) / 4)
    expect(r.calls.filter((c) => c.startsWith('onSubmittedWorkDone') || c.startsWith('mapAsync'))).toHaveLength(passes)
  })

  it('lets nothing follow the rest of a job before its busier quarters are timed', async () => {
    // The first job is small: it prices a pack and no quarter of another job. The first quarter of the second is cheap.
    let job = 0, quarters = 0
    const r = recorder({ timestamps: true, rate: (label, groups) => {
      if (label === 'measure unite') {
        quarters = 0
        points([1000, 131071][job++]!)
      }
      if (label !== 'measure sums') return 100
      const from = quarters
      quarters += groups / 32
      return job === 2 && from ? 4e6 / 32 : 3000
    } })
    const points = selectedPoints(r), ms = queuedMs(r)
    const times = always(false)
    for (let i = 0; i < 3; i++) times.packer.seen(1, 0.1, true)
    const al = await alignOn(r.g, undefined, times)
    const map = storage(r.g.device, 512 * 256 * 4)
    const one = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await al.alignMany({ w: 512, h: 256, a: map, b: map }, [[one], [one]], 'translation', 0.02, 6)
    al.destroy()
    map.destroy()
    expect(al.stats.steps).toBe(12)
    // the other three quarters of that job
    expect(Math.max(...ms)).toBeCloseTo(12, 6)
  })

  it('measures the rest of a new job after a cheap first quarter without GPU timestamps', async () => {
    let phase: 'warm' | 'first' | 'busy' = 'warm'
    const r = recorder({ rate: (label) => {
      if (label !== 'measure sums') return 100
      if (phase === 'busy') return 125000
      if (phase === 'first') phase = 'busy'
      return 4000
    } })
    using _clock = vi.spyOn(performance, 'now').mockImplementation(r.now)
    const al = await alignOn(r.g)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    const run = () => al.align({ w: 512, h: 256, a: map, b: map }, [job, job, job, job], 'translation', 0.02, 6)
    await run()
    phase = 'first'
    await run()
    al.destroy()
    map.destroy()
    expect(al.stats.steps).toBe(12)
    expect(al.stats.longestSubmit).toBeGreaterThan(0)
    expect(al.stats.longestSubmit).toBeLessThan(100)
  })

  it.for([5000, 200000])('carries the measured pace across shots at %i ns per group of sums', async (ns) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? ns : 100 })
    selectedPoints(r, 131071)
    const times = alignmentTimes()
    const map = storage(r.g.device, 512 * 256 * 4)
    const shot = async () => {
      const al = await alignOn(r.g, undefined, times)
      await al.align({ w: 512, h: 256, a: map, b: map }, [{ m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }], 'translation', 0.02, 6)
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

  it.for([
    { points: 131071, span: 4 },
    { points: 77000, span: 3 },
    { points: 49000, span: 2 },
  ])('reads adjacent timestamps together after probing the first job with $points points', async ({ points, span }) => {
    let q = 0
    const r = recorder({ timestamps: true, rate: (label, groups) => {
      if (label !== 'measure sums') return 100
      // Different timestamps expose a missing pair or a repeated read.
      return (1100000 + 10000 * (q++ % 4)) / groups
    } })
    selectedPoints(r, points)
    const al = await alignOn(r.g, () => undefined, always(false))
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await al.align({ w: 512, h: 256, a: map, b: map }, [job, job], 'translation', 0.02, 2)
    al.destroy()
    map.destroy()
    const reads = []
    let submitted = 0
    for (const call of r.calls) {
      if (call.startsWith('resolveQuerySet ')) submitted++
      if (call.startsWith('mapAsync ')) { reads.push(submitted); submitted = 0 }
    }
    const probe = Array<number>(Math.ceil(points / 32768)).fill(1)
    // The first solve runs alone to learn its price. Then a whole step shares one wait.
    expect(reads).toEqual([1, ...probe, span, 1, 2 * span + 1])
    expect(al.stats.timed).toBe(al.stats.submits)
    expect(al.stats.paced).toBe(al.stats.submits)
    expect(al.stats.gpuMs).toBeCloseTo(r.now(), 8)
    expect(al.stats.longestGpu).toBeCloseTo(1.13, 6)
    expect(al.stats.reads).toBe(1)
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('keeps checking for cancellation between quarters that share a readback', async () => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 50000 : 100 })
    selectedPoints(r, 131071)
    const al = await alignOn(r.g, () => {
      if (r.calls.filter((c) => c.startsWith('submit ')).length === 6) throw new Error('film stopped')
    })
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await expect(al.align({ w: 512, h: 256, a: map, b: map }, [job, job], 'translation', 0.02, 2))
      .rejects.toThrow('film stopped')
    al.destroy()
    map.destroy()
    expect(al.stats.submits).toBe(6)
    expect(al.stats.steps).toBe(0)
    expect(r.calls.filter((c) => c.startsWith('mapAsync '))).toHaveLength(5)
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })

  it('paces later work by the slowest quarter even when the last one was fast', async () => {
    let q = 0
    const r = recorder({ timestamps: true, rate: (label) => {
      if (label !== 'measure sums') return 100
      return q++ === 5 ? 200000 : 50000
    } })
    selectedPoints(r, 131071)
    const al = await alignOn(r.g)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    await al.align({ w: 512, h: 256, a: map, b: map }, [job, job, job], 'translation', 0.02, 2)
    al.destroy()
    map.destroy()
    expect(al.stats.longestGpu).toBeCloseTo(6.4)
    expect(al.stats.gpuMs).toBeCloseTo(r.now(), 8)
    expect(al.stats.submits).toBe(27)
    // Only the four quarters containing the slowdown shared a readback.
    expect(r.calls.filter((c) => c.startsWith('mapAsync '))).toHaveLength(24)
  })

  it.for([
    { what: 'a light first job', ms: [0.1, 6.1, 6.1, 6.1] },
    { what: 'a heavy last job of two', ms: [1.3, 6.1] },
  ])('never queues unmeasured jobs together after $what', async ({ ms }) => {
    let quarters = 0, before = 0, most = 0
    const r = recorder({ timestamps: true, rate: (label, groups) =>
      label === 'measure sums' ? ms[Math.floor(quarters++ / 4) % ms.length]! * 1e6 / groups : 100 })
    selectedPoints(r, 131071)
    const al = await alignOn(r.g, () => undefined)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    const push = r.calls.push.bind(r.calls)
    r.calls.push = (...lines) => {
      for (const line of lines) if (line.startsWith('mapAsync ')) { most = Math.max(most, r.now() - before); before = r.now() }
      return push(...lines)
    }
    // The second call knows what a solve costs, so a series could run on through it.
    for (let i = 0; i < 2; i++) await al.align({ w: 512, h: 256, a: map, b: map }, ms.map(() => job), 'translation', 0.02, 3)
    al.destroy()
    map.destroy()
    // One job of four quarters at the most, as when each job had its own wait.
    expect(most).toBeLessThan(4 * 6.1 + 1)
    expect(al.stats.steps).toBe(6)
  })

  it('reads the states once, after the last solve, and keeps every preparation and first job apart', async () => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? 40000 : 100 })
    selectedPoints(r, 131071)
    const times = alignmentTimes(12)
    for (let i = 0; i < 32; i++) times.packer.seen(1, 2, true)
    const seen = vi.spyOn(times.packer, 'seen')
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    const device = r.device as unknown as {
      createBuffer: (d: GPUBufferDescriptor) => { size: number, getMappedRange: () => ArrayBuffer }
      queue: { submit: (buffers: GPUCommandBuffer[]) => void }
    }
    const create = device.createBuffer, submit = device.queue.submit
    const words: ReturnType<typeof create>[] = []
    device.createBuffer = (d) => {
      const b = create(d)
      if (d.size === 64 * 1024) words.push(b)
      return b
    }
    const al = await alignOn(r.g, () => undefined, times)
    const from = r.calls.length
    // The card runs no shader here. Let every submit leave its number where the first job's state begins:
    // the words of the jobs come first, then their states.
    let submits = 0
    device.queue.submit = (buffers) => {
      new Float32Array(words[1]!.getMappedRange())[0] = ++submits
      submit(buffers)
    }
    // As many chunks as one read-back holds, so the states and the stamps of a series fill the whole buffer.
    const [first] = await al.alignMany({ w: 512, h: 256, a: map, b: map }, Array.from({ length: 64 }, () => [job, job]), 'translation', 0.02, 6)
    expect(first![0]![0]).toBe(submits)
    const lines = r.calls.slice(from)
    const copies = lines.flatMap((c, i) => /^copyBufferToBuffer .* 65536$/.test(c) ? [i] : [])
    expect(copies).toHaveLength(1)
    expect(copies[0]!).toBeGreaterThan(lines.lastIndexOf('  end'))
    expect(seen.mock.calls.filter(([n, , lone]) => n === 1 && lone)).toHaveLength(64 * 4)
    const unite = r.calls.find((c) => c.includes(' measure unite layout '))!.split(' ')[1]
    const reads: { prep: boolean, count: number }[][] = [[]]
    for (const c of lines) {
      if (c.startsWith('beginComputePass')) reads.at(-1)!.push({ prep: false, count: 0 })
      if (c === `  setPipeline ${unite}`) reads.at(-1)!.at(-1)!.prep = true
      if (c.startsWith('  dispatchWorkgroups')) reads.at(-1)!.at(-1)!.count++
      if (c.startsWith('mapAsync')) reads.push([])
    }
    const preparations = reads.filter((passes) => passes.some((p) => p.prep))
    expect(preparations).toHaveLength(64)
    expect(preparations.every((x) => x.length === 1 && x[0]!.count === 4)).toBe(true)
    al.destroy()
    map.destroy()
  })

  it.for([
    // A quarter of 1.28 ms: the time ends a series. One of 0.32 ms: the number of submits does.
    { ns: 40000, longest: 11 },
    { ns: 10000, longest: 16 },
  ])('shares a wait across steps within 12 ms and 16 submits at %o', async ({ ns, longest }) => {
    const r = recorder({ timestamps: true, rate: (label) => label === 'measure sums' ? ns : 100 })
    selectedPoints(r, 131071)
    const times = alignmentTimes(12)
    // A card this slow never packs, even when the quarters of one chunk are cheap.
    for (let i = 0; i < 32; i++) times.packer.seen(1, 2, true)
    const map = storage(r.g.device, 512 * 256 * 4)
    const job = { m: IDENTITY_MATRIX, map, width: 512, factor: 1, cells: 512 * 256 }
    const al = await alignOn(r.g, () => undefined, times)
    const align = () => al.align({ w: 512, h: 256, a: map, b: map }, [job, job], 'translation', 0.02, 6)
    await align()
    const first = { ...al.stats }, from = r.calls.length
    await align()
    al.destroy()
    map.destroy()
    const series = []
    let submits = 0
    for (const call of r.calls.slice(from)) {
      if (call.startsWith('submit ')) submits++
      if (call.startsWith('mapAsync ')) { series.push(submits); submits = 0 }
    }
    // Each of the 6 steps still takes 8 quarters and a solve, after one preparation.
    expect(series.reduce((a, b) => a + b)).toBe(1 + 6 * 9)
    expect(al.stats.submits - first.submits).toBe(1 + 6 * 9)
    expect(Math.max(...series)).toBe(longest)
    // The preparation and the first job's quarters are measured alone. No later submit is.
    expect(series.slice(0, 5)).toEqual([1, 1, 1, 1, 1])
    expect(Math.min(...series.slice(5))).toBeGreaterThan(1)
    expect(al.stats.steps).toBe(12)
    expect(al.stats.timed).toBe(al.stats.submits)
    expect(al.stats.gpuMs).toBeCloseTo(r.now(), 8)
    expect(al.stats.reads).toBe(2)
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

it('refreshes high parts, remainders and every offset in a reused pair of upload arrays', async () => {
  const { g, device, stale } = recorder()
  const al = await alignOn(g)
  const map = storage(g.device, 128 * 4), a = storage(g.device, 32 * 16 * 4), b = storage(g.device, 32 * 16 * 4)
  const sources = new Set<ArrayBufferLike>()
  const written: { at: number, words: Uint8Array, state: boolean }[] = []
  const original = device.queue.writeBuffer
  device.queue.writeBuffer = (target, at, data, from, size) => {
    if (target === al.jobs || target === al.states) {
      if (!ArrayBuffer.isView(data)) throw new Error('Expected a typed view')
      sources.add(data.buffer)
      written.push({ at, words: new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(), state: target === al.states })
    }
    original(target, at, data, from, size)
  }
  const chunks = [8, 1, 3, 4].map((count, c) => Array.from({ length: count }, (_, k) => ({
    m: [1, -0, (c + k) / 7, 0, 1 + 2 ** -30, (c - k) / 11, 1e-30, -1e-30, 1],
    cells: 128, factor: 2, width: 16, map,
    ...(c === 2 ? { a: k === 0 ? a : b, b: k === 0 ? b : a } : {}),
  })))
  try {
    await al.alignMany({ w: 32, h: 16, a, b }, chunks, 'similarity', 0.02, 2)
    expect(sources.size).toBe(2)
    expect(written).toHaveLength(2 * chunks.length)
    for (const [c, chunk] of chunks.entries()) {
      for (const row of written.slice(2 * c, 2 * c + 2)) {
        expect(row.at).toBe(1024 * c)
        expect(row.words.byteLength).toBe(80 * chunk.length)
        const f = new Float32Array(row.words.buffer), u = new Uint32Array(row.words.buffer)
        for (const [k, job] of chunk.entries()) {
          const at = 20 * k
          expect([...f.subarray(at, at + 9)]).toEqual(job.m.map(Math.fround))
          if (row.state) {
            expect([...f.subarray(at + 9, at + 18)]).toEqual(job.m.map(v => Math.fround(v - Math.fround(v))))
            expect([...u.subarray(at + 18, at + 20)]).toEqual([0, 0])
          } else {
            expect([...u.subarray(at + 11, at + 20)]).toEqual([0, k * 128, 16, 2, 0, 0, 0, 0, 0])
          }
        }
      }
    }
    expect(stale).toEqual([])
  } finally { al.destroy(); map.destroy(); a.destroy(); b.destroy() }
})

it.for([false, true])('shares consecutive first samples only with an identical whole group, opt in %s', async (shareSamples) => {
  const r = recorder({ timestamps: true, rate: () => 50 })
  const seen = watch(r, 0)
  selectedPoints(r, 67000)
  const al = await alignOn(r.g, undefined, always(false))
  // The recorder runs copies but leaves writes to the test. Returning the starts
  // from distinct slots exposes a failure to restore the caller's order.
  const write = r.device.queue.writeBuffer
  r.device.queue.writeBuffer = (buffer, at, data, offset, size) => {
    if (buffer === al.states && data instanceof Float32Array) new Float32Array(al.states.getMappedRange(), at).set(data)
    write(buffer, at, data, offset, size)
  }
  const [a, b, c, x, y] = Array.from({ length: 5 }, () => storage(r.g.device, 1024 * 4))
  const pair = (m: number, map: GPUBuffer, source = a!, target = b!) => ({
    a: source, b: target, m: [1, 0, m, 0, 1, -m, 0, 0, 1], map, width: 16, factor: 1, cells: 256,
  })
  const batches = [
    [pair(1, x!), pair(2, y!)],
    [pair(3, y!), pair(4, x!)],
    [pair(5, x!, a!, c!), pair(6, y!)],
    [pair(7, x!), pair(8, y!, c!)],
    [pair(9, x!), pair(10, x!, c!)],
    [pair(11, x!), { ...pair(12, x!, c!), at: 16 }],
    [pair(13, x!), { ...pair(14, x!, c!), at: 16, cells: 288 }],
    [pair(15, x!), { ...pair(16, x!, c!), at: 16, cells: 288, width: 17 }],
    [pair(17, x!), { ...pair(18, x!, c!), at: 16, cells: 288, width: 17, factor: 2 }],
    [pair(19, x!)],
  ]
  try {
    const got = await al.alignMany({ w: 16, h: 16, shareSamples }, batches, 'translation', 0.02, 2)
    expect(got).toEqual(batches.map((jobs) => jobs.map((j) => j.m)))
    const counts = seen().map((s) => s.label)
    for (const stage of ['unite', 'rowCounts', 'scan', 'listRows']) {
      expect(counts.filter((s) => s === 'measure ' + stage)).toHaveLength(batches.length - Number(shareSamples))
    }
    expect(al.stats.steps).toBe(2 * batches.length)
  } finally {
    al.destroy()
    for (const buffer of [a, b, c, x, y]) buffer!.destroy()
  }
  expect(r.stale).toEqual([])
  expect(r.made.every((b) => b.destroyed)).toBe(true)
})

it('gathers again at each group boundary and leaves prepared pictures in order', async () => {
  const r = recorder({ timestamps: true, rate: () => 20 })
  selectedPoints(r, 131071)
  const seen = watch(r, 0), times = always(false, alignmentTimes(12))
  times.levels.set(16, { prep: 0.01, step: 0.01, quarter: 0.01 })
  for (let i = 0; i < 3; i++) times.packer.seen(1, 0.1, true)
  const al = await alignOn(r.g, undefined, times)
  const map = storage(r.g.device, 16 * 16 * 4)
  const level = { w: 16, h: 16, shareSamples: true }
  const job = { m: IDENTITY_MATRIX, map, width: 16, factor: 1, cells: 256, a: map, b: map }
  const count = () => seen().filter((s) => s.label === 'measure listRows').length
  try {
    await al.alignMany(level, Array.from({ length: 65 }, () => [job]), 'translation', 0.02, 1)
    expect(count()).toBe(2)
    const prepared: number[] = []
    const items = [0, 1, 2].map((i) => [{ ...job, prepare: () => { prepared.push(i) } }])
    await al.alignMany(level, items, 'translation', 0.02, 1)
    expect(prepared).toEqual([0, 1, 2])
    expect(count()).toBe(5)
    const scratch = { ...job, map: al.weights }
    await al.alignMany(level, [[scratch], [scratch]], 'translation', 0.02, 1)
    expect(count()).toBe(7)
  } finally {
    al.destroy()
    map.destroy()
  }
  expect(r.stale).toEqual([])
  expect(r.made.every((b) => b.destroyed)).toBe(true)
})

it('keeps eight jobs, ten steps and all 64 alignment slots distinct through a readback boundary', async () => {
  const r = recorder({ timestamps: true, rate: () => 10 })
  selectedPoints(r, 131071)
  const starts = watch(r, 14), times = always(false, alignmentTimes(12))
  // Preparation and 30 quarters cost 11.99 ms, so part 30 starts a new submission.
  times.levels.set(16, { prep: 0.08, step: 0.07, quarter: 0.397 })
  for (let i = 0; i < 3; i++) times.packer.seen(1, 0.1, true)
  times.packer.seen(60, 6, false, 6)
  const al = await alignOn(r.g, undefined, times)
  const map = storage(r.g.device, 16 * 16 * 4)
  const jobs = Array.from({ length: 65 }, (_, index) => Array.from({ length: 8 }, (_, q) => ({
    m: [1, 0, index, 0, 1, q, 0, 0, 1], map, width: 16, factor: 1, cells: 256,
  })))
  const slots = new Set<number>()
  const bind = r.device.createBindGroup
  r.device.createBindGroup = (d) => {
    const state = [...d.entries].find((e) => e.binding === 11)?.resource as GPUBufferBinding | undefined
    if (state?.buffer === al.states) slots.add(state.offset! / 1024)
    return bind(d)
  }
  // Return the starting state of each job from its own slot.
  const write = r.device.queue.writeBuffer
  r.device.queue.writeBuffer = (buffer, at, data, offset, size) => {
    if (buffer === al.states && data instanceof Float32Array) new Float32Array(al.states.getMappedRange(), at).set(data)
    write(buffer, at, data, offset, size)
  }
  try {
    const out = await al.alignMany({ w: 16, h: 16, a: map, b: map }, jobs, 'translation', 0.02, 10)
    expect(out).toEqual(jobs.map((group) => group.map((item) => item.m)))
    expect([...slots]).toEqual(Array.from({ length: 64 }, (_, i) => i))
    const totals = Array<number>(8).fill(0)
    for (const { words, across, down } of starts()) {
      for (let j = words[0]!; j < words[0]! + down; j++) {
        expect(words[1]).toBe(totals[j]! % 128)
        totals[j]! += across
      }
    }
    expect(totals).toEqual(Array<number>(8).fill(65 * 10 * 128))
    expect(al.stats).toMatchObject({ reads: 2, steps: 650 })
    expect(al.stats.longestEstimate).toBeLessThanOrEqual(12)
  } finally {
    al.destroy()
    map.destroy()
  }
  expect(r.stale).toEqual([])
  expect(r.made.every((b) => b.destroyed)).toBe(true)
})
