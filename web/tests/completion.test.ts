import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'
import type { Gpu } from '../src/device.ts'
import { checkCompletion, gpuWait, mapForRead } from '../src/completion.ts'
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

describe('slow WebGPU completions', () => {
  it('uses no extra submits on ordinary devices or after a single long first read', async () => {
    const { result, device, submit, buffer } = probe([100, 1, 1])
    await vi.runAllTimersAsync()
    expect(await result).toBe(false)
    const original = Promise.resolve(3)
    expect(gpuWait(device, original)).toBe(original)
    expect(submit).toHaveBeenCalledTimes(3)
    expect(buffer.destroy).toHaveBeenCalledOnce()
  })

  it('stops helping a slow device when the extra submits make little difference', async () => {
    const { result, device, submit } = probe([95, 100, 101, 88])
    await vi.runAllTimersAsync()
    expect(await result).toBe(false)
    submit.mockClear()
    expect(await gpuWait(device, Promise.resolve(4))).toBe(4)
    expect(submit).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('shares one timer, preserves rejection and stops on completion or a wedged request', async () => {
    const { result, device, submit } = probe([55, 100, 100, 2])
    await vi.runAllTimersAsync()
    expect(await result).toBe(true)
    submit.mockClear()
    const a = Promise.withResolvers<number>(), b = Promise.withResolvers<void>()
    const first = gpuWait(device, a.promise), last = gpuWait(device, b.promise)
    expect(vi.getTimerCount()).toBe(1)
    expect(submit).toHaveBeenCalledExactlyOnceWith([])
    await vi.advanceTimersByTimeAsync(6)
    expect(submit).toHaveBeenCalledTimes(4)
    a.resolve(3)
    expect(await first).toBe(3)
    expect(vi.getTimerCount()).toBe(1)
    b.reject(new Error('device lost'))
    await expect(last).rejects.toThrow('device lost')
    expect(vi.getTimerCount()).toBe(0)
    const stuck = Promise.withResolvers<void>()
    const wait = gpuWait(device, stuck.promise)
    await vi.advanceTimersByTimeAsync(500)
    expect(vi.getTimerCount()).toBe(0)
    stuck.resolve()
    await wait
  })

  it('keeps helping overlapping submissions but stops when no new work arrives', async () => {
    const { result, device, submit } = probe([100, 95, 99, 2])
    await vi.runAllTimersAsync()
    expect(await result).toBe(true)
    submit.mockClear()
    const pending = Promise.withResolvers<void>()
    const first = gpuWait(device, pending.promise)
    await vi.advanceTimersByTimeAsync(40)
    const second = gpuWait(device, pending.promise)
    expect(vi.getTimerCount()).toBe(1)
    await vi.advanceTimersByTimeAsync(20)
    expect(submit.mock.calls.length).toBeGreaterThan(24)
    await vi.advanceTimersByTimeAsync(100)
    expect(vi.getTimerCount()).toBe(0)
    const count = submit.mock.calls.length
    const last = gpuWait(device, pending.promise)
    expect(submit.mock.calls.length).toBe(count + 1)
    expect(vi.getTimerCount()).toBe(1)
    pending.resolve()
    await Promise.all([first, second, last])
    expect(vi.getTimerCount()).toBe(0)
  })

  it('keeps a bounded group in flight when device completion reports are delayed', async () => {
    const { result, device } = probe([100, 95, 99, 2])
    await vi.runAllTimersAsync()
    expect(await result).toBe(true)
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
    expect(await result).toBe(true)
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
