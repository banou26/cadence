import type { Gpu } from '../src/device.ts'

import { setImmediate as nextTurn } from 'node:timers/promises'
import { expect, it, vi } from 'vite-plus/test'
import { pacer } from '../src/pace.ts'
import { submitter, tally } from '../src/submit.ts'
import { recorder } from './render/recorder.ts'

const rig = () => {
  const done: PromiseWithResolvers<void>[] = []
  // the submissions that hold work, not the empty ones of a wait
  const submit = vi.fn()
  const queue = {
    submit: (list: GPUCommandBuffer[]) => { if (list.length) submit(list) },
    onSubmittedWorkDone: () => {
      const slot = Promise.withResolvers<void>()
      done.push(slot)
      return slot.promise
    },
  }
  const gpu = { timestamps: false, device: {
    queue, createCommandEncoder: () => ({ beginComputePass: () => ({ end: vi.fn() }), finish: vi.fn() }),
  } } as unknown as Gpu
  return { gpu, done, submit }
}

it('honours the player between scout submissions even on a device without timestamps', async () => {
  const r = rig()
  const pause = Promise.withResolvers<void>()
  let hidden = true
  const sender = submitter(r.gpu, pacer(), () => hidden ? pause.promise : undefined)
  const stats = tally()
  const run = sender.group('sample', [() => {}], stats)
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(r.submit).not.toHaveBeenCalled()
  hidden = false
  pause.resolve()
  await run
  expect(r.submit).toHaveBeenCalledOnce()
  r.done[0]!.resolve()
  await sender.settle(stats)
})

it('bounds outstanding live work across groups without delaying an isolated job', async () => {
  const r = rig()
  const sender = submitter(r.gpu, pacer(), () => undefined)
  const stats = tally()
  for (let k = 0; k < 4; k++) await sender.group('sample', [() => {}], stats)
  const next = sender.group('second', [() => {}], stats)
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(r.submit).toHaveBeenCalledTimes(4)
  r.done[0]!.resolve()
  await next
  expect(r.submit).toHaveBeenCalledTimes(5)
  for (const slot of r.done) slot.resolve()
  expect((await sender.settle(stats)).submits).toBe(5)
})

it('keeps fixed transforms behind queued work and an active display draw', async () => {
  const r = rig()
  const draw = Promise.withResolvers<void>()
  let painting = false
  const sender = submitter(r.gpu, pacer(), () => painting ? draw.promise : undefined)
  const stats = tally()
  for (let k = 0; k < 4; k++) await sender.fixed([['levels', () => {}]], stats)
  const next = sender.fixed([['scale rows', () => {}]], stats)
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(r.submit).toHaveBeenCalledTimes(4)
  painting = true
  r.done[0]!.resolve()
  await new Promise((resolve) => setTimeout(resolve, 0))
  expect(r.submit).toHaveBeenCalledTimes(4)
  draw.resolve()
  await next
  expect(r.submit).toHaveBeenCalledTimes(5)
  for (const slot of r.done) slot.resolve()
  expect((await sender.settle(stats)).submits).toBe(5)
})

it('keeps independent submissions asynchronous outside live playback', async () => {
  const r = rig()
  const sender = submitter(r.gpu, pacer())
  const stats = tally()
  for (let k = 0; k < 9; k++) await sender.group('sample', [() => {}], stats)
  expect(r.submit).toHaveBeenCalledTimes(9)
  for (const slot of r.done) slot.resolve()
  await sender.settle(stats)
})

it('groups only neighbouring fast transforms, in order, and splits a slow group again', async () => {
  const r = rig()
  let now = 0, delay = 0.5, turns = 0
  using _clock = vi.spyOn(performance, 'now').mockImplementation(() => now)
  r.gpu.device.queue.onSubmittedWorkDone = async () => { now += delay }
  const sender = submitter(r.gpu, pacer(), () => { turns++ })
  const run = async (...names: string[]) => {
    const stats = tally(), order: string[] = []
    const before = turns
    await sender.fixed(names.map(name => [name, () => order.push(name)]), stats)
    const { submits } = await sender.settle(stats)
    expect(order).toEqual(names)
    expect(turns - before).toBe(submits)
    return submits
  }
  for (let i = 0; i < 3; i++) expect(await run('a', 'b', 'c', 'd')).toBe(4)
  expect(await run('a', 'b', 'c', 'd')).toBe(2)
  expect(await run('a', 'b', 'cold', 'c', 'd')).toBe(3)
  delay = 6.1
  expect(await run('a', 'b')).toBe(1)
  delay = 0.5
  expect(await run('a', 'b', 'c', 'd')).toBe(3)
})

it('requires three consecutive positive wall readings per transform and keeps diagnostics separate', async () => {
  const r = rig()
  let now = 0, delay = 1
  using _clock = vi.spyOn(performance, 'now').mockImplementation(() => now)
  r.gpu.device.queue.onSubmittedWorkDone = async () => { now += delay }
  const jobs: [string, () => void][] = [['a', () => {}], ['b', () => {}]]
  for (const live of [true, false]) {
    const sender = submitter(r.gpu, pacer(), live ? () => undefined : undefined)
    const run = async (ms: number) => {
      delay = ms
      const stats = tally()
      await sender.fixed(jobs, stats)
      return (await sender.settle(stats)).submits
    }
    for (const ms of [1, 1, 0, 1, 1, 4, 1, 1, 1]) expect(await run(ms)).toBe(2)
    expect(await run(1)).toBe(live ? 1 : 2)
  }
})

it.for([true, false])('tells a group what one unit of all its work took on the card, once (timestamps %s)', async (timestamps) => {
  const r = recorder({ timestamps, rate: () => 1000 })
  const [pipe, bound] = [{ label: 'sums' }, {}] as unknown as [GPUComputePipeline, GPUBindGroup]
  const job = (groups: number) => (pass: GPUComputePassEncoder) => {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bound)
    pass.dispatchWorkgroups(groups)
  }
  const pace = pacer()
  const sender = submitter(r.g, pace)
  const run = async (settles: boolean) => {
    const stats = tally()
    const told: number[] = []
    // 6,000 groups at 1 us each over 10 units, no two jobs at one price, in as many submits as the pace asks for
    await sender.group('sums', [[job(1000), 5], [job(2000), 4], [job(3000), 1]], stats, { pieces: false, took: (ms) => { told.push(ms); return settles } })
    const { submits } = await sender.settle(stats)
    return { told, submits }
  }
  const first = await run(false)
  expect(first.submits).toBeGreaterThan(1)
  expect(first.told).toEqual(timestamps ? [0.6] : [])
  if (!timestamps) return
  // the price is kept while the ways are tried, and forgotten when the question is settled
  const known = sender.fits('sums')
  expect(known).toBeGreaterThan(1)
  expect((await run(false)).told).toEqual([0.6])
  expect(sender.fits('sums')).toBe(known)
  await run(true)
  expect(sender.fits('sums')).toBe(1)
})

it('keeps a separate clock for each pass and charges their full span to the submission', async () => {
  const r = recorder({ timestamps: true, rate: () => 1000 })
  const pace = pacer(12)
  for (const name of ['levels', 'zoom Q', 'zoom H']) pace.took(name, 1, 0.25, true, true)
  const turns = vi.fn(), report = vi.fn((_ms: number) => true)
  const sender = submitter(r.g, pace, turns)
  const stats = tally()
  const job = (n: number) => (pass: GPUComputePassEncoder) => pass.dispatchWorkgroups(n)
  await sender.series([
    ['levels', [job(100), job(100)]],
    ['zoom Q', [job(300)]],
    ['zoom H', [[job(600), 3]], { pieces: true, took: report }],
  ], stats)
  const done = await sender.settle(stats)
  expect(done.submits).toBe(1)
  expect(turns).toHaveBeenCalledOnce()
  expect(done.gpu).toEqual({ levels: 0.2, 'zoom Q': 0.3, 'zoom H': 0.6 })
  expect(done.longestGpu).toBeCloseTo(1.1)
  expect(done.longestJob).toBe(0.6)
  expect(report).toHaveBeenCalledOnce()
  expect(report.mock.calls[0]![0]).toBeCloseTo(0.2)
  expect(sender.fits('zoom H')).toBe(1)
})

it.for([1, 2, 3].flatMap((passes) => ['abandon', 'late', 'failed', 'normal'].map((end) => ({ passes, end }))))(
  'observes the last $passes timing reads when settlement is $end', async ({ passes, end }) => {
    const { device, g, made } = recorder({ timestamps: true, rate: () => 1000 })
    const maps: { size: number, read: PromiseWithResolvers<undefined> }[] = []
    const create = device.createBuffer
    device.createBuffer = (d) => {
      const b = create(d)
      if (d.usage & GPUBufferUsage.MAP_READ) b.mapAsync = () => {
        const read = Promise.withResolvers<undefined>()
        maps.push({ size: d.size, read })
        return read.promise
      }
      return b
    }
    const sender = submitter(g, { ...pacer(12), size: () => 100 }, () => undefined)
    const stats = tally()
    const names = ['bound', 'zoom Q', 'zoom H'].slice(0, passes)
    const job = (pass: GPUComputePassEncoder) => pass.dispatchWorkgroups(100)
    const unhandled = vi.fn()
    process.on('unhandledRejection', unhandled)
    try {
      if (passes === 1) await sender.group('bound', [job], stats)
      else await sender.series(names.map((name) => [name, [job]]), stats)
      const data = g.device.createBuffer({ size: 376, usage: GPUBufferUsage.COPY_SRC })
      const failure = end === 'failed' ? new Error('timestamp read failed') : new DOMException('device closed', 'AbortError')
      const interrupted = end === 'abandon' || end === 'late'
      const reading = sender.readBack(stats, [[data, 376]])
      const received = interrupted ? expect(reading).rejects.toBe(failure) : expect(reading).resolves.toHaveProperty('byteLength', 376)
      for (let i = 0; i < 8 && stats.submits.length < 2; i++) await Promise.resolve()
      expect(maps.map((m) => m.size)).toEqual([...Array(passes).fill(16), 376])
      for (const { size, read } of maps) {
        if (interrupted || (size === 16 && end === 'failed')) read.reject(failure)
        else read.resolve(undefined)
      }
      await received
      await nextTurn()
      expect(unhandled).not.toHaveBeenCalled()
      if (end === 'normal') {
        const result = await sender.settle(stats)
        expect(result.submits).toBe(2)
        expect(result.gpu).toEqual(Object.fromEntries(names.map((name) => [name, 0.1])))
      } else if (end !== 'abandon') await expect(sender.settle(stats)).rejects.toBe(failure)
      expect(made.filter((m) => m.bytes === 376 && !m.destroyed)).toHaveLength(1)
      data.destroy()
    } finally {
      process.off('unhandledRejection', unhandled)
    }
  })

it.for(['fixed', 'read', 'manual'])('keeps a failed queue wait observable to a later settlement (%s)', async (kind) => {
  const { g, device } = recorder()
  const sender = submitter(g, pacer(), () => undefined), stats = tally()
  const failure = new Error('queue closed')
  const done = Promise.withResolvers<undefined>()
  device.queue.onSubmittedWorkDone = () => done.promise
  const unhandled = vi.fn()
  process.on('unhandledRejection', unhandled)
  try {
    if (kind === 'fixed') await sender.fixed([['levels', () => {}]], stats)
    else if (kind === 'read') await sender.readBack(stats, [])
    else stats.submits.push(sender.submit([]))
    done.reject(failure)
    await nextTurn()
    expect(unhandled).not.toHaveBeenCalled()
    await expect(sender.settle(stats)).rejects.toBe(failure)
  } finally { process.off('unhandledRejection', unhandled) }
})

it('checks the price again after a display pause and skips an empty level pass', async () => {
  const r = recorder({ timestamps: true, rate: () => 1000 })
  const pace = pacer(12), stats = tally()
  for (const name of ['a', 'b']) pace.took(name, 1, 1, true, true)
  const gate = Promise.withResolvers<void>()
  const turns = vi.fn(() => gate.promise)
  const sender = submitter(r.g, pace, turns)
  const job = (pass: GPUComputePassEncoder) => pass.dispatchWorkgroups(1)
  const work = sender.series([['empty', []], ['a', [job]], ['b', [job]]], stats)
  expect(stats.submits).toHaveLength(0)
  pace.took('a', 1, 6, true, true)
  gate.resolve()
  await work
  expect((await sender.settle(stats)).submits).toBe(2)
  expect(turns).toHaveBeenCalledTimes(2)
})

it('keeps unknown, untimed, diagnostic and over-budget fits separate', async () => {
  for (const kind of ['unknown', 'no timestamps', 'diagnostic', 'over budget', 'four', 'ready']) {
    const r = recorder({ timestamps: kind !== 'no timestamps', rate: () => 1000 })
    const pace = pacer(12), stats = tally()
    const sender = submitter(r.g, pace, kind === 'diagnostic' ? undefined : () => undefined)
    const names = kind === 'four' ? ['a', 'b', 'c', 'd'] : ['a', 'b', 'c']
    if (kind !== 'unknown') for (const name of names) pace.took(name, 1, kind === 'over budget' ? 1.01 : 1, true, true)
    const order: string[] = []
    await sender.series(names.map((name) => [name, [(pass) => { order.push(name); pass.dispatchWorkgroups(1) }]]), stats)
    expect((await sender.settle(stats)).submits).toBe(kind === 'ready' ? 1 : names.length)
    expect(order).toEqual(names)
  }
})

it('cancels an entire measured series before encoding any of it', async () => {
  const r = recorder({ timestamps: true })
  const pace = pacer(12), stats = tally()
  for (const name of ['a', 'b']) pace.took(name, 1, 1, true, true)
  const sender = submitter(r.g, pace, () => { throw new Error('left') })
  const job = vi.fn()
  await expect(sender.series([['a', [job]], ['b', [job]]], stats)).rejects.toThrow('left')
  expect(job).not.toHaveBeenCalled()
  expect(stats.submits).toHaveLength(0)
})

it.for(['group', 'series', 'partial', 'two ready', 'cancel'] as const)('checks display work again after a pending timestamp in %s', async (mode) => {
  const r = recorder({ timestamps: true, rate: () => 1000 })
  const pace = pacer(12), stats = tally()
  for (const name of ['a', 'b']) pace.took(name, 1, 1, true, true)
  const mapping = Promise.withResolvers<undefined>(), draw = Promise.withResolvers<void>()
  const create = r.device.createBuffer
  let slots = 0
  r.device.createBuffer = (d) => {
    const b = create(d)
    if (d.size === 16 && (d.usage & GPUBufferUsage.MAP_READ) && slots++ === 0) b.mapAsync = () => mapping.promise
    return b
  }
  let painting = false, turns = 0
  const sender = submitter(r.g, pace, () => {
    turns++
    if (painting && mode === 'cancel') throw new Error('left')
    return painting ? draw.promise : undefined
  })
  expect(slots).toBe(64)
  const prefetched = mode === 'partial' ? 1 : mode === 'two ready' ? 2 : 0
  const sent = slots - prefetched
  for (let i = 0; i < sent; i++) await sender.group('a', [() => {}], stats)
  const job = vi.fn()
  const names = mode === 'two ready' ? ['a', 'b', 'a'] : ['a', 'b']
  const work = mode === 'group' ? sender.group('b', [job], stats) : sender.series(names.map((name) => [name, [job]]), stats)
  const outcome = work.catch((e: Error) => e.message)
  await new Promise((resolve) => setTimeout(resolve, 0))
  const issued = job.mock.calls.length
  painting = true
  mapping.resolve(undefined)
  await new Promise((resolve) => setTimeout(resolve, 0))
  const atDraw = job.mock.calls.length
  draw.resolve()
  expect(await outcome).toBe(mode === 'cancel' ? 'left' : undefined)
  const result = await sender.settle(stats)
  expect(issued).toBe(prefetched)
  expect(atDraw).toBe(issued)
  const count = mode === 'group' ? 1 : mode === 'cancel' ? 0 : names.length
  expect(job).toHaveBeenCalledTimes(count)
  expect(result.submits).toBe(sent + count)
  expect(turns).toBeGreaterThanOrEqual(result.submits + 1)
})

it('does not qualify unknown work by giving it a fractional weight', async () => {
  const r = recorder({ timestamps: true })
  const sender = submitter(r.g, pacer(12), () => undefined)
  const stats = tally()
  await sender.series([['a', [[() => {}, 0.1]]], ['b', [[() => {}, 0.1]]]], stats)
  expect((await sender.settle(stats)).submits).toBe(2)
})

it.for(['reversed', 'overlap', 'backwards'])('preserves valid individual prices without an invalid combined span (%s)', async (kind) => {
  const r = recorder({ timestamps: true })
  const pace = pacer(12), stats = tally()
  for (const name of ['a', 'b', 'c']) pace.took(name, 1, 1, true, true)
  const took = vi.spyOn(pace, 'took')
  const values = [
    [7000000n, 7100000n],
    kind === 'reversed' ? [8000000n, 7900000n] : [7050000n, 7150000n],
    kind === 'backwards' ? [5000000n, 5100000n] : [9000000n, 9100000n],
  ]
  const create = r.device.createBuffer
  r.device.createBuffer = (d) => {
    const b = create(d)
    if (d.size === 16 && (d.usage & GPUBufferUsage.MAP_READ)) {
      const pair = values.shift()
      if (pair) b.getMappedRange = () => BigUint64Array.from(pair).buffer
    }
    return b
  }
  const sender = submitter(r.g, pace, () => undefined)
  const job = () => {}
  await sender.series([['a', [job]], ['b', [job]], ['c', [job]]], stats)
  const result = await sender.settle(stats)
  expect(result.submits).toBe(1)
  expect(result.longestGpu).toBeCloseTo(0.1)
  expect(took.mock.calls.map(([name]) => name)).toEqual(kind === 'reversed' ? ['a', 'c'] : ['a', 'b', 'c'])
  expect((await Promise.all(stats.gpu)).every((p) => p?.span === undefined)).toBe(true)
})
