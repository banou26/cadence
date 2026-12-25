import type { Gpu } from '../src/device.ts'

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
