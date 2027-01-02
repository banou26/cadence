import { describe, expect, it, vi } from 'vite-plus/test'

import { compileAhead, compileTextureScan } from '../src/analyse/compile.ts'
import { cutsOn } from '../src/analyse/cuts-gpu.ts'
import { storage } from '../src/device.ts'
import { gateOn } from '../src/gate/card.ts'
import { orderOn } from '../src/gate/evidence.ts'
import { cardOn } from '../src/link/card.ts'
import { exactOf } from '../src/link/exact.ts'
import { tracksOn } from '../src/link/tracks.ts'
import { engine } from '../src/render/index.ts'
import { scout } from '../src/scout/index.ts'
import { seedPipes, seedsOn } from '../src/seeds/index.ts'
import { transformPipes } from '../src/seeds/transform.ts'
import { units16 } from '../src/source/host.ts'
import { cutInput } from '../src/source/i420.ts'
import { measureOn } from '../src/stream/measure.ts'
import { recorder } from './render/recorder.ts'

vi.mock('../src/link/exact.ts', () => ({ exactOf: vi.fn(async () => ({ exact: true })) }))

const turn = () => new Promise((r) => setTimeout(r))

/** A recording card with a stack of error scopes, whose compiles end only when they are let go. */
const slowCard = () => {
  const r = recorder()
  const scopes: string[] = []
  const waiting = new Map<string, () => void>()
  const failing = new Set<string>()
  const { createComputePipelineAsync: compile } = r.device
  const device = Object.assign(r.device, {
    pushErrorScope: (filter: string) => void scopes.push(filter),
    popErrorScope: async () => { scopes.pop(); return null },
    createComputePipelineAsync: async (d: GPUComputePipelineDescriptor) => {
      await new Promise<void>((go) => waiting.set(d.label!, go))
      if (failing.has(d.label!)) throw new Error(`no ${d.label}`)
      return compile(d)
    },
  })
  /** Let go of all the compiles in flight, again and again until `work` has ended and none is left: how many there were
   * each time. No error scope is open meanwhile: it would take the errors of the work around them. */
  const rounds = async (work: Promise<unknown>) => {
    const out: number[] = []
    let ended = false
    const end = () => { ended = true }
    work.then(end, end)
    for (await turn(); !ended || waiting.size; await turn()) {
      if (out.length > 200) throw new Error('Pipeline compilation did not settle.')
      expect(scopes).toEqual([])
      out.push(waiting.size)
      for (const [label, go] of waiting) { waiting.delete(label); go() }
    }
    return out
  }
  return { ...r, device: device as unknown as GPUDevice, failing, rounds }
}
type Slow = ReturnType<typeof slowCard>
type Stage = { name: string, count: number, fails: [string, string], ready: (r: Slow) => Promise<() => Promise<unknown>> }

/** What `work` gives, all its compiles let go. */
const done = async <T>(r: Slow, work: Promise<T>) => { await r.rounds(work); return work }
const chains = (r: Slow, frame = storage(r.device, 16)) => cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400), undefined, undefined, true, 0, false)

const searching: Stage[] = [
  { name: 'cuts', count: 17, fails: ['cuts cells', 'cuts cols 135'], ready: async (r) => () => cutsOn(r.g) },
  { name: 'native cuts', count: 12, fails: ['cuts highpass', 'cuts peaks'], ready: async (r) => () => cutsOn(r.g, false, 'planes') },
  { name: 'scout', count: 6, fails: ['count', 'bound'], ready: async (r) => () => scout(r.g) },
  { name: 'seeds', count: 46, fails: ['cols 540', 'ranks'], ready: async (r) => () => seedsOn(r.g) },
]
// as a live shot asks for them
const judging: Stage[] = [
  { name: 'chains', count: 11, fails: ['vote', 'zero'], ready: async (r) => { const frame = storage(r.device, 16); return () => chains(r, frame) } },
  {
    name: 'tracks', count: 17, fails: ['tracks free', 'measure step'],
    ready: async (r) => {
      const frame = storage(r.device, 16), card = await done(r, chains(r, frame))
      return () => tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    },
  },
  { name: 'order', count: 19, fails: ['evidence warpRows', 'evidence countGraphic'], ready: async (r) => () => orderOn(r.g, units16()) },
  { name: 'engine', count: 18, fails: ['prepare', 'u16s:repeat'], ready: async (r) => () => engine(r.g, 'reference', units16()) },
  {
    name: 'checks', count: 36, fails: ['gateMasks', 'seamRefine'],
    ready: async (r) => { const e = await done(r, engine(r.g, 'reference', units16())); return () => gateOn(r.g, e, { seam: 'full' }) },
  },
]
const stages = [...searching, ...judging]

describe.for(stages)('the pipelines of $name', ({ count, fails, ready }) => {
  it('are asked for together and made four at a time', async () => {
    const r = slowCard()
    const start = await ready(r)
    expect(await r.rounds(start())).toEqual(Array.from({ length: Math.ceil(count / 4) }, (_, i) => Math.min(4, count - 4 * i)))
  })

  it('leave no buffer or unhandled rejection when two of them cannot be made', async () => {
    const unhandled = vi.fn()
    process.on('unhandledRejection', unhandled)
    try {
      const r = slowCard()
      const start = await ready(r)
      const before = r.made.length
      for (const label of fails) r.failing.add(label)
      const work = start()
      const seen = work.catch((error: Error) => error.message)
      await r.rounds(work)
      expect(await seen).toBe(`no ${fails[0]}`)
      expect(r.made.slice(before).filter((b) => !b.destroyed)).toEqual([])
      await turn()
      expect(unhandled).not.toHaveBeenCalled()
    } finally { process.off('unhandledRejection', unhandled) }
  })

})

it('creates extra native cut programs on demand and retries only a failed program', async () => {
  const r = slowCard()
  const scan = await done(r, cutsOn(r.g, false, 'planes'))
  try {
    for (const n of [0, 1]) {
      scan.send(n, { kind: 'planes', encode: () => {} })
      await scan.ops.frame(n)
    }
    const starts = () => r.calls.filter(c => c.startsWith('createComputePipelineAsync') && /cuts (two|zoomed|cells) /.test(c))
    expect(starts()).toHaveLength(0)
    r.failing.add('cuts two')
    const motion = scan.ops.motion(0, 1)
    const failure = expect(motion).rejects.toThrow('no cuts two')
    expect(await r.rounds(motion)).toEqual([2])
    await failure
    r.failing.clear()
    expect(await done(r, scan.peek.two(0))).toHaveLength(480)
    expect(await done(r, scan.peek.zoomed(1, 0))).toHaveLength(135 * 240)
    expect((await done(r, scan.ops.cells(0, new Uint8Array(480)))).colours).toHaveLength(144)
    expect(starts()).toHaveLength(3)
  } finally {
    scan.destroy()
  }
  expect(r.made.filter(x => !x.destroyed)).toEqual([])
})

it.for(['show', 'cancel', 'close'])('waits for display after compiling a late cut program, %s', async (action) => {
  const r = slowCard()
  const resumed = Promise.withResolvers<void>()
  const wait = vi.fn(() => resumed.promise)
  const scan = await done(r, cutsOn(r.g, false, 'planes', wait))
  try {
    scan.send(0, { kind: 'planes', encode: () => {} })
    await scan.ops.frame(0)
    const before = r.calls.length
    const work = scan.ops.cells(0, new Uint8Array(480))
    const result = work.then(() => 'read', (e: Error) => e.message)
    await turn()
    expect(wait).not.toHaveBeenCalled()
    if (action === 'close') scan.destroy()
    // Let the pending compile finish without releasing the display hold.
    await r.rounds(Promise.resolve())
    await turn()
    const wrote = () => r.calls.slice(before).some(c => c.startsWith('writeBuffer ') || c.startsWith('submit '))
    expect(wrote()).toBe(false)
    if (action === 'cancel') resumed.reject(new Error('Closed'))
    else resumed.resolve()
    expect(await result).toBe(action === 'show' ? 'read' : 'Closed')
    expect(wrote()).toBe(action === 'show')
  } finally {
    resumed.resolve()
    if (action !== 'close') scan.destroy()
  }
  expect(r.made.filter(x => !x.destroyed)).toEqual([])
})

it.for(['retirement', 'pending', 'cached'])('checks the display gate at the final cut submission (%s)', async (action) => {
  const r = slowCard()
  const resumed = Promise.withResolvers<void>()
  let blocked = false
  const scan = await done(r, cutsOn(r.g, false, 'planes', () => blocked ? resumed.promise : undefined))
  let closed = false
  try {
    scan.send(0, { kind: 'planes', encode: () => {} })
    await scan.ops.frame(0)
    const cells = () => scan.ops.cells(0, new Uint8Array(480))
    if (action === 'cached') await done(r, cells())
    blocked = true
    const at = r.calls.length
    const work = cells().then(() => 'read', (e: Error) => e.message)
    await r.rounds(Promise.resolve())
    await turn()
    const writes = (i: number) => r.calls.slice(i).filter(c => c.startsWith('writeBuffer ') || c.startsWith('submit '))
    expect(writes(at)).toEqual([])
    let retiredAt = -1
    const retire = () => {
      scan.destroy()
      closed = true
      retiredAt = r.calls.length
    }
    if (action === 'pending') retire()
    blocked = false
    resumed.resolve()
    if (action === 'retirement') queueMicrotask(retire)
    const result = await work
    if (action === 'pending') expect(result).toBe('Closed')
    if (action === 'cached') {
      expect(result).toBe('read')
      expect(writes(at)).toHaveLength(2)
    } else {
      expect(retiredAt).toBeGreaterThan(at)
      expect(writes(retiredAt)).toEqual([])
      expect(r.stale).toEqual([])
    }
  } finally {
    resumed.resolve()
    if (!closed) scan.destroy()
  }
})

it.for(judging)('a live shot finds the pipelines of $name made ahead', async ({ ready }) => {
  const r = slowCard()
  await r.rounds(compileAhead(r.device))
  const start = await ready(r)
  expect(await r.rounds(start())).toEqual([])
})

it('compiles the motion search without storage and shares it with the first shot', async () => {
  const r = slowCard()
  const before = r.made.length
  const first = seedPipes(r.device)
  expect(seedPipes(r.device)).toBe(first)
  const rounds = await r.rounds(first)
  expect(rounds.reduce((sum, n) => sum + n, 0)).toBe(46)
  expect(Math.max(...rounds)).toBeLessThanOrEqual(4)
  expect(r.made).toHaveLength(before)
  const run = seedsOn(r.g)
  expect(await r.rounds(run)).toEqual([])
  await run
})

it('retries a failed early motion program only when the shot asks for it', async () => {
  const r = slowCard()
  r.failing.add('ranks')
  const first = seedPipes(r.device)
  const check = expect(first).rejects.toThrow('no ranks')
  await r.rounds(first)
  await check
  r.failing.clear()
  const run = seedsOn(r.g)
  expect(await r.rounds(run)).toEqual([1])
  await run
})

it('shares the five existing cut transforms with motion search on the same device', async () => {
  const r = slowCard()
  const compile = vi.spyOn(r.device, 'createComputePipelineAsync')
  const cuts = await done(r, cutsOn(r.g, false, 'planes'))
  const created = new Map(compile.mock.calls.map(([d], i) => [d.label, compile.mock.results[i]!.value]))
  const transform = await done(r, transformPipes(r.device))
  expect(transform.windowMeans).toBe(await created.get('cuts windowMeans 240'))
  expect(transform.rowsForward[240]).toBe(await created.get('cuts rowsForward 240'))
  expect(transform.rowsInverse[240]).toBe(await created.get('cuts rowsInverse 240'))
  expect(transform.cols[135]).toBe(await created.get('cuts cols 135'))
  expect(transform.crossCols[135]).toBe(await created.get('cuts crossCols 135'))
  expect(transform.cols[540]).not.toBe(transform.cols[135])
  expect(transform.rowsForward[480]).not.toBe(transform.rowsForward[240])
  cuts.destroy()
})

it.for(['supported', 'denied', 'failed', 'cancelled'])('compiles common cuts during a %s texture check', async state => {
  const r = slowCard()
  const choice = Promise.withResolvers<VideoDecoderConfig | undefined>()
  const controller = new AbortController()
  const size = { width: 1920, height: 1080 }
  const work = compileTextureScan(r.device, size, 8, choice.promise, controller.signal)
  await turn()
  const early = [...r.calls]
  if (state === 'cancelled') controller.abort()
  if (state === 'failed' || state === 'cancelled') choice.reject(new Error('no texture'))
  else choice.resolve(state === 'supported' ? { codec: 'avc1.640028' } : undefined)
  const rounds = await r.rounds(work)
  await work
  const planes = state === 'denied' || state === 'failed'
  expect(early.some(c => c.startsWith('createShaderModule ') && c.includes('cuts lumaHalf'))).toBe(true)
  expect(early.some(c => c.includes('I420 cuts and luma'))).toBe(false)
  expect(rounds).toEqual(planes ? [4, 4, 4, 1] : [4, 4, 4])
  const count = () => r.calls.filter(c => c.startsWith('createComputePipelineAsync ') && c.includes('I420 cuts and luma')).length
  expect(count()).toBe(Number(planes))
  if (state === 'cancelled') return
  const input = await done(r, cutInput(r.g, 8, size))
  input.destroy()
  expect(count()).toBe(1)
})

it('can start a live scan without the RGBA inputs or luma stillness pipelines', async () => {
  const r = slowCard()
  for (const name of ['cuts smallFull', 'cuts smallRgba', 'count', 'samples', 'choose', 'histogram']) r.failing.add(name)
  const source = { track: { config: { codec: 'avc1.640028' } } }
  const scan = await done(r, measureOn(r.g, source as never, {
    active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') },
  }))
  await scan.destroy()
})

it.for([[1920, 1080, 8], [1920, 1080, 10], [854, 478, 8]] as const)(
  'compiles the native scan while checking arithmetic, before allocating frame storage at %i by %i, %i bit', async ([width, height, depth]) => {
    const r = slowCard()
    const source = { track: { config: { codec: 'avc1.640028', codedWidth: width, codedHeight: height }, depth } }
    const block = Promise.withResolvers<void>()
    const check = vi.mocked(exactOf)
    const current = check.getMockImplementation()!
    check.mockImplementationOnce(async (...args) => { await block.promise; return current(...args) })
    const work = measureOn(r.g, source as never, { active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') } })
    await turn()
    const early = r.calls.filter(c => c.startsWith('createShaderModule '))
    const buffers = r.made.length
    block.resolve()
    const rounds = await r.rounds(work)
    const scan = await work
    await scan.destroy()
    expect(early.some(c => c.includes('cuts lumaHalf'))).toBe(true)
    expect(early.some(c => c.includes('reading'))).toBe(true)
    expect(early.some(c => c.includes('I420 cuts and luma'))).toBe(true)
    expect(buffers).toBe(0)
    expect(rounds).toEqual([4, 4, 4, 3])
    const input = await done(r, cutInput(r.g, depth, { width, height }))
    input.destroy()
    expect(r.calls.filter(c => c.startsWith('createComputePipelineAsync ') && c.includes('I420 cuts and luma'))).toHaveLength(1)
  })

it.for(['native', 'simd', 'portable'])('uses Wasm for the arithmetic check only when allowed (%s)', async (reader) => {
  const r = slowCard()
  const source = { track: { config: { codec: 'avc1.640028' } }, planes: reader === 'portable' ? () => {} : undefined }
  const scan = await done(r, measureOn(r.g, source as never, {
    active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') }, simd: reader === 'simd',
  }))
  await scan.destroy()
  expect(vi.mocked(exactOf).mock.calls.at(-1)?.[2]).toBe(reader !== 'native')
})

it.for([false, true])('keeps the arithmetic verdict when compilation also fails, arithmetic error %s', async (failed) => {
  const r = slowCard()
  r.failing.add('bound')
  if (failed) vi.mocked(exactOf).mockRejectedValueOnce(new Error('arithmetic failed'))
  const work = measureOn(r.g, { track: { config: { codec: 'avc1.640028' } } } as never, { active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') } })
  const seen = work.catch((error: Error) => error.message)
  await r.rounds(work)
  expect(await seen).toBe(failed ? 'arithmetic failed' : 'no bound')
  expect(r.made).toEqual([])
})
