import { readFileSync, readdirSync } from 'node:fs'
import { describe, expect, it, vi } from 'vite-plus/test'

import { bind, caught, compute, moduleOf, NoAdapter, open, pipeline, scoped } from '../src/device.ts'

it('distinguishes an absent adapter from a refused request or a fallback device', async () => {
  const requestAdapter = vi.fn()
    .mockResolvedValueOnce(null)
    .mockRejectedValueOnce(new Error('permission refused'))
    .mockResolvedValueOnce({ info: { isFallbackAdapter: true } })
  vi.stubGlobal('navigator', { gpu: { requestAdapter } })
  try {
    await expect(open('default')).rejects.toBeInstanceOf(NoAdapter)
    await expect(open('default')).rejects.toThrow('permission refused')
    await expect(open('low-power')).rejects.toThrow('fallback adapter')
    expect(requestAdapter.mock.calls).toEqual([[{}], [{}], [{ powerPreference: 'low-power' }]])
  } finally { vi.unstubAllGlobals() }
})

it('shaders can be validated without unrestricted storage pointer parameters (Firefox)', () => {
  const dir = new URL('../src/wgsl/', import.meta.url)
  const unsupported = readdirSync(dir).filter((name) => name.endsWith('.wgsl') &&
    /ptr\s*<\s*storage\b/.test(readFileSync(new URL(name, dir), 'utf8')))
  expect(unsupported).toEqual([])
})

// (wire3, the review of 5c6c457, 2) `caught`: the scopes a shot's linking runs in. A device that records the scopes
// pushed and answers each pop with the error its filter caught, if any.
const deviceOf = (raised: Partial<Record<GPUErrorFilter, string>>) => {
  const stack: GPUErrorFilter[] = []
  return {
    pushed: stack,
    pushErrorScope: (f: GPUErrorFilter) => { stack.push(f) },
    popErrorScope: async () => {
      const f = stack.pop()!
      return raised[f] === undefined ? null : ({ message: raised[f] } as GPUError)
    },
  }
}

describe('overlapping GPU work', () => {
  it.for(['caught', 'scoped'])('%s releases all three scopes before awaiting the first response', async (kind) => {
    const device = deviceOf({})
    const first = Promise.withResolvers<GPUError | null>()
    const original = device.popErrorScope
    let pops = 0
    device.popErrorScope = async () => {
      const answer = original()
      return ++pops === 1 ? first.promise : answer
    }
    const running = kind === 'caught'
      ? caught({ device, uncaptured: [] }, async () => 7)
      : scoped(device as unknown as GPUDevice, 'test', async () => 7)
    await Promise.resolve()
    const before = [...device.pushed]
    device.pushErrorScope('internal')
    first.resolve(null)
    await running
    expect(before).toEqual([])
    expect(device.pushed).toEqual(['internal'])
  })
})

describe('caught: a card error of any kind, scoped or delivered uncaught, is an error of the run', () => {
  it('an internal error ends it', async () => {
    const g = { device: deviceOf({ internal: 'an internal error' }), uncaptured: [] as string[] }
    const r = await caught(g, async () => 7)
    expect(r.errors).toEqual(['an internal error'])
    expect(g.uncaptured).toEqual(['an internal error'])
    expect(g.device.pushed).toEqual([])
  })

  it('validation and out-of-memory errors end it, the innermost first', async () => {
    const g = { device: deviceOf({ validation: 'invalid', 'out-of-memory': 'no memory' }), uncaptured: [] as string[] }
    const r = await caught(g, async () => 7)
    expect(r.errors).toEqual(['invalid', 'no memory'])
  })

  it('an error recorded uncaught while it ran ends it; one recorded before does not', async () => {
    const g = { device: deviceOf({}), uncaptured: ['before'] }
    const r = await caught(g, async () => { g.uncaptured.push('late'); return 7 })
    expect(r.errors).toEqual(['late'])
    expect(r.value).toBe(7)
    const quiet = await caught({ device: deviceOf({}), uncaptured: ['before'] }, async () => 8)
    expect(quiet).toEqual({ value: 8, thrown: undefined, errors: [] })
  })

  it('what it threw is kept beside the errors, the scopes popped all the same', async () => {
    const g = { device: deviceOf({}), uncaptured: [] as string[] }
    const boom = new Error('boom')
    const r = await caught(g, async () => { throw boom })
    expect(r.thrown).toBe(boom)
    expect(r.errors).toEqual([])
    expect(g.device.pushed).toEqual([])
  })
})

it.for(['ok', 'warning', 'error', 'read failed', 'build failed', 'both failed'])(
  'starts compute pipelines during the module check but publishes only verified programs (%s)', async outcome => {
    const info = Promise.withResolvers<{ messages: { type: string, message: string }[] }>()
    const source = { getCompilationInfo: vi.fn(() => info.promise) }
    const made = { name: 'pipeline' }
    const build = vi.fn(async () => {
      if (outcome === 'build failed' || outcome === 'both failed') throw new Error('bad pipeline')
      return made
    })
    const d = { createShaderModule: vi.fn(() => source), createComputePipelineAsync: build } as unknown as GPUDevice
    const first = pipeline(d, 'one', 'shared'), second = pipeline(d, 'two', 'shared')
    const m = moduleOf(d, 'three', 'shared'), again = moduleOf(d, 'four', 'shared')
    const programs = Promise.allSettled([first, second, m, again])
    let done = false
    const publish = () => { done = true }
    void first.then(publish, publish)
    await new Promise(resolve => setTimeout(resolve))
    const started = build.mock.calls.length
    expect(done).toBe(false)
    if (outcome === 'read failed') info.reject(new Error('read failed'))
    else {
      const type = outcome === 'warning' ? 'warning' : ['error', 'both failed'].includes(outcome) ? 'error' : 'info'
      info.resolve({ messages: [{ type, message: 'shader issue' }] })
    }
    const results = await programs
    expect(first).toBe(second)
    expect(m).toBe(again)
    expect(started).toBe(1)
    expect(build).toHaveBeenCalledOnce()
    expect(source.getCompilationInfo).toHaveBeenCalledOnce()
    for (const [i, result] of results.entries()) {
      if (outcome === 'ok' || outcome === 'build failed' && i >= 2) {
        expect(result).toEqual({ status: 'fulfilled', value: i >= 2 ? source : made })
      } else {
        const error = outcome === 'read failed' ? 'read failed' : outcome === 'build failed' ? 'bad pipeline' : 'shader issue'
        expect(result).toMatchObject({ status: 'rejected', reason: { message: expect.stringContaining(error) } })
      }
    }
  })

it.for([false, true])('skips queued builds on a failed shader, delayed slot release %s', async delayed => {
  const info = Promise.withResolvers<{ messages: never[] }>(), pending = Promise.withResolvers<number>()
  const labels: string[] = []
  const d = {
    createShaderModule: ({ code }: { code: string }) => ({ getCompilationInfo: () => code === 'bad' ? info.promise : { messages: [] } }),
    createComputePipelineAsync: ({ label }: { label: string }) => {
      labels.push(label)
      return pending.promise
    },
  } as unknown as GPUDevice
  const failed = Array.from({ length: 11 }, (_, i) => pipeline(d, String(i), 'bad', {}, String(i)))
  const valid = pipeline(d, 'ok', 'good')
  const all = Promise.allSettled(failed)
  await new Promise(resolve => setTimeout(resolve))
  expect(labels).toEqual(['0', '1', '2', '3'])
  let returned = false
  void all.then(() => { returned = true })
  info.reject(new Error('module failed'))
  if (delayed) await new Promise(resolve => setTimeout(resolve))
  expect(returned).toBe(false)
  pending.resolve(42)
  await expect(valid).resolves.toBe(42)
  const results = await all
  expect(results).toHaveLength(11)
  for (const result of results) expect(result).toMatchObject({ status: 'rejected', reason: { message: 'module failed' } })
  expect(labels).toEqual(['0', '1', '2', '3', 'ok'])
})

it('reports synchronous shader creation failures as rejected requests and retries the source', async () => {
  const source = { getCompilationInfo: async () => ({ messages: [] }) }
  const createShaderModule = vi.fn().mockImplementationOnce(() => { throw new Error('create failed') }).mockReturnValue(source)
  const d = { createShaderModule, createComputePipelineAsync: async () => 123 } as unknown as GPUDevice
  await expect(pipeline(d, 'one', 'source')).rejects.toThrow('create failed')
  await expect(pipeline(d, 'two', 'source')).resolves.toBe(123)
  expect(createShaderModule).toHaveBeenCalledTimes(2)
})

it('shares one checked shader across entry points and constants, retrying only what failed', async () => {
  let count = 0, attempts = 0
  const make = () => ({
    ...deviceOf({}),
    createShaderModule: () => {
      const id = ++count
      return { getCompilationInfo: async () => ({ messages: id === 1 ? [{ type: 'error', message: 'bad module' }] : [] }) }
    },
    createComputePipelineAsync: async () => {
      if (++attempts === 3) throw new Error('bad pipeline')
      return { attempts }
    },
  }) as unknown as GPUDevice
  const d = make()
  const first = pipeline(d, 'first', 'source', {}, 'a')
  const other = pipeline(d, 'other', 'source', {}, 'b')
  await expect(Promise.all([first, other])).rejects.toThrow(/bad module/)
  expect([count, attempts]).toEqual([1, 2])
  await expect(pipeline(d, 'retry', 'source', {}, 'a')).rejects.toThrow(/bad pipeline/)
  const a = await pipeline(d, 'ok', 'source', {}, 'a')
  expect(await pipeline(d, 'again', 'source', {}, 'a')).toBe(a)
  expect(await pipeline(d, 'constant', 'source', { W: 1 }, 'a')).not.toBe(a)
  expect(await pipeline(d, 'other', 'source', {}, 'b')).not.toBe(a)
  expect([count, attempts]).toEqual([2, 6])
  await pipeline(d, 'another source', 'new')
  await pipeline(make(), 'another device', 'source')
  expect([count, attempts]).toEqual([4, 8])
})

it('makes four programs at a time in the order asked, and goes on after those that fail', async () => {
  const turn = () => new Promise((r) => setTimeout(r)), asked: string[] = []
  const ends: PromiseWithResolvers<string>[] = []
  const device = { createComputePipelineAsync: ({ label }: { label: string }) => {
    asked.push(label)
    ends.push(Promise.withResolvers())
    return ends.at(-1)!.promise
  } } as unknown as GPUDevice
  const made = Promise.allSettled('abcdefghij'.split('').map((label) => compute(device, { label } as GPUComputePipelineDescriptor)))
  await turn()
  expect(asked.join('')).toBe('abcd')
  for (const e of ends.slice(0, 4)) e.reject(new Error('no'))
  await turn()
  expect(asked.join('')).toBe('abcdefgh')
  ends[5]!.resolve('f')
  await turn()
  expect(asked.join('')).toBe('abcdefghi')
  for (const e of ends) e.resolve('made')
  await turn()
  ends[9]!.resolve('j')
  expect((await made).map((x) => x.status === 'fulfilled' ? x.value : 'failed')).toEqual(['failed', 'failed', 'failed', 'failed', 'made', 'f', 'made', 'made', 'made', 'j'])
})

it('reuses the default layout per pipeline and keeps the caller’s binding numbers and ranges', () => {
  class TestBuffer {}
  vi.stubGlobal('GPUBuffer', TestBuffer)
  try {
    const layout = vi.fn((group: number) => ({ group }))
    const a = { getBindGroupLayout: layout } as unknown as GPUComputePipeline
    const b = { getBindGroupLayout: layout } as unknown as GPUComputePipeline
    const createBindGroup = vi.fn((group: GPUBindGroupDescriptor) => group)
    const device = { createBindGroup } as unknown as GPUDevice
    const buffer = new TestBuffer() as GPUBuffer
    const range = { buffer, offset: 256, size: 16 }
    const view = {} as GPUTextureView
    bind(device, a, [buffer, undefined, range, view])
    bind(device, a, [undefined, undefined, buffer])
    bind(device, b, [buffer])
    bind(device, a, [range], 1)
    bind(device, a, [view])
    expect(layout.mock.calls).toEqual([[0], [0], [1]])
    expect(createBindGroup).toHaveBeenCalledTimes(5)
    const made = createBindGroup.mock.calls.map(([group]) => group)
    expect(made[0]!.layout).toBe(made[4]!.layout)
    expect(made[2]!.layout).not.toBe(made[0]!.layout)
    expect(made[3]!.layout).toEqual({ group: 1 })
    expect(made[0]!.entries).toEqual([
      { binding: 0, resource: { buffer } }, { binding: 2, resource: range }, { binding: 3, resource: view },
    ])
    expect(made[1]!.entries).toEqual([{ binding: 2, resource: { buffer } }])
  } finally { vi.unstubAllGlobals() }
})
