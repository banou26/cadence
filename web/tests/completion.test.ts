import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import type { Gpu } from '../src/device.ts'
import { checkCompletion, delayedReports, gpuWait, mapForRead } from '../src/completion.ts'
import { pacer } from '../src/pace.ts'
import { submitter, tally } from '../src/submit.ts'

beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal('GPUBufferUsage', { MAP_READ: 1, COPY_DST: 8 })
  vi.stubGlobal('GPUMapMode', { READ: 1 })
})
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })

const probe = (delays: number[]) => {
  const submit = vi.fn()
  const buffer = {
    mapAsync: () => new Promise<void>((resolve) => setTimeout(resolve, delays.shift()!)),
    unmap: vi.fn(), destroy: vi.fn(),
  }
  const device = {
    queue: { submit }, createBuffer: () => buffer, createCommandEncoder: () => ({ clearBuffer: () => {}, finish: () => ({}) }),
  } as unknown as GPUDevice
  const result = checkCompletion(device)
  return { result, device, submit, buffer }
}

describe('reading a mapped analysis buffer', () => {
  const mapping = () => {
    const data = new ArrayBuffer(16)
    const buffer = { size: 32, mapAsync: vi.fn(async () => {}), getMappedRange: vi.fn(() => data), unmap: vi.fn() }
    return { buffer, device: {} as GPUDevice, staging: buffer as unknown as GPUBuffer }
  }

  it('keeps the mapping time separate from a pending display draw', async () => {
    const { buffer, device, staging } = mapping()
    const displayed = Promise.withResolvers<void>()
    const reading = mapForRead(device, staging, () => displayed.promise, 16)
    await vi.advanceTimersByTimeAsync(200)
    expect(buffer.getMappedRange).not.toHaveBeenCalled()
    displayed.resolve()
    const result = await reading
    expect(performance.now() - result.ready).toBe(200)
    expect(buffer.mapAsync).toHaveBeenCalledExactlyOnceWith(GPUMapMode.READ, 0, 16)
    expect(buffer.getMappedRange).toHaveBeenCalledExactlyOnceWith(0, 16)
    expect(result.data.byteLength).toBe(16)
    expect(buffer.unmap).not.toHaveBeenCalled()
  })

  it.for(['cancel', 'rejection'])('unmaps without reading on %s', async (reason) => {
    const { buffer, device, staging } = mapping()
    await expect(mapForRead(device, staging, () => {
      if (reason === 'cancel') throw new Error(reason)
      return Promise.reject(new Error(reason))
    })).rejects.toThrow(reason)
    expect(buffer.getMappedRange).not.toHaveBeenCalled()
    expect(buffer.unmap).toHaveBeenCalledOnce()
  })
})

describe('making the browser look for finished work', () => {
  const card = () => {
    const submit = vi.fn()
    return { submit, device: { queue: { submit } } as unknown as GPUDevice }
  }

  it('asks every millisecond until the last wait ends, whichever way', async () => {
    const { submit, device } = card()
    const a = Promise.withResolvers<number>(), b = Promise.withResolvers<void>()
    const first = gpuWait(device, a.promise), last = gpuWait(device, b.promise)
    expect(submit).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(3)
    expect(submit.mock.calls).toEqual([[[]], [[]], [[]]])
    a.resolve(3)
    expect(await first).toBe(3)
    expect(vi.getTimerCount()).toBe(1)
    b.reject(new Error('device lost'))
    await expect(last).rejects.toThrow('device lost')
    expect(vi.getTimerCount()).toBe(0)
  })

  it('sends nothing for an answer within the millisecond', async () => {
    const { submit, device } = card()
    expect(await gpuWait(device, Promise.resolve(4))).toBe(4)
    expect(vi.getTimerCount()).toBe(0)
    await vi.advanceTimersByTimeAsync(5)
    expect(submit).not.toHaveBeenCalled()
  })

  it('gives up on a wedged request 24 looks after the latest wait began', async () => {
    const { submit, device } = card()
    const stuck = Promise.withResolvers<void>()
    const first = gpuWait(device, stuck.promise)
    await vi.advanceTimersByTimeAsync(20)
    const second = gpuWait(device, stuck.promise)
    expect(vi.getTimerCount()).toBe(1)
    await vi.advanceTimersByTimeAsync(500)
    expect(submit).toHaveBeenCalledTimes(20 + 24)
    expect(vi.getTimerCount()).toBe(0)
    const third = gpuWait(device, stuck.promise)
    await vi.advanceTimersByTimeAsync(2)
    expect(submit).toHaveBeenCalledTimes(20 + 24 + 2)
    stuck.resolve()
    await Promise.all([first, second, third])
    expect(vi.getTimerCount()).toBe(0)
  })

  it('looks on one card only for that card', async () => {
    const one = card(), other = card()
    const work = Promise.withResolvers<void>()
    const wait = gpuWait(one.device, work.promise)
    await gpuWait(other.device, Promise.resolve())
    await vi.advanceTimersByTimeAsync(2)
    expect(one.submit).toHaveBeenCalledTimes(2)
    expect(other.submit).not.toHaveBeenCalled()
    work.resolve()
    await wait
  })
})

describe('a browser whose reports are late', () => {
  it.for([
    ['a single long first read', [100, 1, 1], 3, false],
    ['three reads just quick enough', [29, 29, 29], 3, false],
    ['one fast read of three', [1, 30, 30, 2], 4, true],
    ['a card that stays slow when the browser is made to look', [95, 100, 101, 88], 4, false],
    ['a report that comes once the browser looks', [55, 100, 100, 2], 4, true],
  ] as const)('%s', async ([, delays, reads, late]) => {
    const { result, device, submit, buffer } = probe([...delays])
    await vi.runAllTimersAsync()
    await result
    expect(delayedReports(device)).toBe(late)
    // no look of ours may shorten the reads that are to show how late a report comes
    expect(submit.mock.calls.filter(([list]) => list.length)).toHaveLength(reads)
    expect(submit.mock.calls.slice(0, 3).every(([list]) => list.length === 1)).toBe(true)
    expect(submit.mock.calls.some(([list]) => !list.length)).toBe(reads === 4)
    expect(buffer.destroy).toHaveBeenCalledOnce()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('keeps a bounded group in flight when device completion reports are delayed', async () => {
    const { result, device } = probe([100, 95, 99, 2])
    await vi.runAllTimersAsync()
    await result
    expect(delayedReports(device)).toBe(true)
    const pending = Promise.withResolvers<void>()
    Object.assign(device.queue, { onSubmittedWorkDone: () => pending.promise })
    Object.assign(device, { createCommandEncoder: () => ({
      beginComputePass: () => ({ end: vi.fn() }), finish: vi.fn(),
    }) })
    const sender = submitter({ device, timestamps: false } as Gpu, pacer(), () => undefined)
    const stats = tally()
    const run = async () => {
      for (let k = 0; k < 33; k++) await sender.group('sample', [() => {}], stats)
    }
    const work = run()
    await vi.advanceTimersByTimeAsync(0)
    const count = stats.submits.length
    pending.resolve()
    await work
    await sender.settle(stats)
    expect(count).toBe(32)
    expect(stats.submits).toHaveLength(33)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('keeps individual transforms on the longer queue even after fast completions', async () => {
    const { result, device } = probe([100, 95, 99, 2])
    await vi.runAllTimersAsync()
    await result
    expect(delayedReports(device)).toBe(true)
    Object.assign(device.queue, { onSubmittedWorkDone: async () => { vi.advanceTimersByTime(1) } })
    Object.assign(device, { createCommandEncoder: () => ({
      beginComputePass: () => ({ end() {} }), finish: () => ({}),
    }) })
    const sender = submitter({ device, timestamps: false } as Gpu, pacer(), () => undefined)
    for (let i = 0; i < 5; i++) {
      const stats = tally()
      await sender.fixed([['levels', () => {}], ['frame', () => {}]], stats)
      expect((await sender.settle(stats)).submits).toBe(2)
    }
    expect(vi.getTimerCount()).toBe(0)
  })
})
