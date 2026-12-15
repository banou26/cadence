import type { Gpu } from '../src/device.ts'

import { expect, it, vi } from 'vite-plus/test'
import { pacer } from '../src/pace.ts'
import { submitter, tally } from '../src/submit.ts'

const rig = () => {
  const done: PromiseWithResolvers<void>[] = []
  const queue = {
    submit: vi.fn(),
    onSubmittedWorkDone: () => {
      const slot = Promise.withResolvers<void>()
      done.push(slot)
      return slot.promise
    },
  }
  const gpu = { timestamps: false, device: {
    queue, createCommandEncoder: () => ({ beginComputePass: () => ({ end: vi.fn() }), finish: vi.fn() }),
  } } as unknown as Gpu
  return { gpu, done, submit: queue.submit }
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
  for (let k = 0; k < 4; k++) await sender.fixed('levels', () => {}, stats)
  const next = sender.fixed('scale rows', () => {}, stats)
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
