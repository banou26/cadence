import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import type { Gpu } from '../src/device.ts'
import { checkCompletion, delayedReports, mapForRead } from '../src/completion.ts'
import { clocked, pacer } from '../src/pace.ts'
import { submitter, tally } from '../src/submit.ts'

const FIREFOX = 'Mozilla/5.0 (X11; Linux x86_64; rv:161.0) Gecko/20100101 Firefox/161.0'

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
    return { buffer, device: { queue: {} } as GPUDevice, staging: buffer as unknown as GPUBuffer }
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
    const submit = vi.fn(), ask = vi.fn(async () => {})
    return { submit, ask, device: { queue: { submit, onSubmittedWorkDone: ask } } as unknown as GPUDevice }
  }

  const read = (device: GPUDevice, mapped: Promise<void>) => mapForRead(device, {
    size: 4, mapAsync: () => mapped, getMappedRange: () => new ArrayBuffer(4),
  } as unknown as GPUBuffer)

  it('shares a single timer between a submission and a read until the last wait ends', async () => {
    const { ask, submit, device } = card()
    const a = Promise.withResolvers<void>(), b = Promise.withResolvers<void>()
    const commands = [{} as GPUCommandBuffer]
    ask.mockReturnValueOnce(a.promise)
    const first = clocked(device)(commands), last = read(device, b.promise)
    expect(ask).toHaveBeenCalledOnce()
    expect(vi.getTimerCount()).toBe(1)
    await vi.advanceTimersByTimeAsync(3)
    expect(ask).toHaveBeenCalledTimes(4)
    a.resolve()
    expect(await first).toMatchObject({ ms: 3, clean: true })
    expect(vi.getTimerCount()).toBe(1)
    b.reject(new Error('device lost'))
    await expect(last).rejects.toThrow('device lost')
    expect(vi.getTimerCount()).toBe(0)
    expect(submit).toHaveBeenCalledExactlyOnceWith(commands)
  })

  it('submits nothing at all to make Firefox look, where a question does not help', async () => {
    vi.stubGlobal('navigator', { userAgent: FIREFOX })
    const { ask, submit, device } = card()
    const work = Promise.withResolvers<void>()
    const wait = read(device, work.promise)
    await vi.advanceTimersByTimeAsync(3)
    work.resolve()
    await wait
    expect(submit.mock.calls).toEqual([[[]], [[]], [[]]])
    expect(ask).not.toHaveBeenCalled()
  })

  it('sends nothing for an answer within the millisecond', async () => {
    const { ask, device } = card()
    expect((await read(device, Promise.resolve())).data.byteLength).toBe(4)
    expect(vi.getTimerCount()).toBe(0)
    await vi.advanceTimersByTimeAsync(5)
    expect(ask).not.toHaveBeenCalled()
  })

  it('looks ever less often until the answer comes, and at once again for a new wait', async () => {
    const { ask, device } = card()
    const long = Promise.withResolvers<void>()
    const first = read(device, long.promise)
    await vi.advanceTimersByTimeAsync(1000)
    const looks = ask.mock.calls.length
    // a millisecond apart up to 10 ms, then a tenth of the time waited
    expect(looks).toBeGreaterThan(40)
    expect(looks).toBeLessThan(70)
    await vi.advanceTimersByTimeAsync(1000)
    expect(ask.mock.calls.length - looks).toBeGreaterThan(5)
    expect(ask.mock.calls.length - looks).toBeLessThan(10)
    const again = ask.mock.calls.length, second = read(device, long.promise)
    expect(vi.getTimerCount()).toBe(1)
    await vi.advanceTimersByTimeAsync(3)
    expect(ask).toHaveBeenCalledTimes(again + 3)
    long.resolve()
    await Promise.all([first, second])
    expect(vi.getTimerCount()).toBe(0)
  })

  it('leaves the end of the card to the answer itself', async () => {
    const { device } = card()
    let asked = 0
    // A plain function: a mock handles the refusals it returns, and one that nobody handles has to fail this run.
    device.queue.onSubmittedWorkDone = () => { asked++; return Promise.reject(new Error('the graphics process ended')) }
    const work = Promise.withResolvers<void>()
    const wait = read(device, work.promise)
    await vi.advanceTimersByTimeAsync(2)
    expect(asked).toBe(2)
    work.reject(new Error('device lost'))
    await expect(wait).rejects.toThrow('device lost')
  })

  it('looks on one card only for that card', async () => {
    const one = card(), other = card()
    const work = Promise.withResolvers<void>()
    const wait = read(one.device, work.promise)
    await read(other.device, Promise.resolve())
    await vi.advanceTimersByTimeAsync(2)
    expect(one.ask).toHaveBeenCalledTimes(2)
    expect(other.ask).not.toHaveBeenCalled()
    work.resolve()
    await wait
  })
})

describe('a browser whose reports are late', () => {
  beforeEach(() => { vi.stubGlobal('navigator', { userAgent: FIREFOX }) })

  it.for([
    ['a single long first read', [100, 1, 1], 3, false],
    ['two fast reads make the third irrelevant', [29, 29, 100], 2, false],
    ['two reads at the threshold still need the third', [30, 30, 1, 2], 4, true],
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
