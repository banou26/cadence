import { describe, expect, it, vi } from 'vite-plus/test'

import { compileAhead } from '../src/analyse/compile.ts'
import { cutsOn } from '../src/analyse/cuts-gpu.ts'
import { scoped, storage } from '../src/device.ts'
import { gateOn } from '../src/gate/card.ts'
import { orderOn } from '../src/gate/evidence.ts'
import { cardOn } from '../src/link/card.ts'
import { tracksOn } from '../src/link/tracks.ts'
import { engine } from '../src/render/index.ts'
import { scout } from '../src/scout/index.ts'
import { seedsOn } from '../src/seeds/index.ts'
import { units16 } from '../src/source/host.ts'
import { measureOn } from '../src/stream/measure.ts'
import { recorder } from './render/recorder.ts'

vi.mock('../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: true }) }))

const turn = () => new Promise((r) => setTimeout(r))

/** A recording card with a real stack of error scopes, whose compiles end only when they are let go. */
const slowCard = () => {
  const r = recorder()
  const scopes: { filter: string, error?: Error }[] = []
  const waiting = new Map<string, () => void>()
  const failing = new Set<string>()
  // how many scopes were open as each module was made
  const modules: number[] = []
  const { createComputePipelineAsync: compile, createShaderModule } = r.device
  const device = Object.assign(r.device, {
    pushErrorScope: (filter: string) => void scopes.push({ filter }),
    popErrorScope: async () => scopes.pop()!.error ?? null,
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      modules.push(scopes.length)
      return createShaderModule(d)
    },
    createComputePipelineAsync: async (d: GPUComputePipelineDescriptor) => {
      await new Promise<void>((go) => waiting.set(d.label!, go))
      if (failing.has(d.label!)) throw new Error(`no ${d.label}`)
      return compile(d)
    },
  })
  const raise = (filter: string, message: string) => { scopes.findLast((s) => s.filter === filter)!.error ??= new Error(message) }
  const letGo = (label: string) => {
    waiting.get(label)!()
    waiting.delete(label)
  }
  /** Let go of all the compiles in flight, again and again until `work` ends: how many there were each time. */
  const rounds = async (work: Promise<unknown>) => {
    const out: number[] = []
    let ended = false
    const end = () => { ended = true }
    work.then(end, end)
    for (await turn(); !ended; await turn()) {
      out.push(waiting.size)
      for (const label of waiting.keys()) letGo(label)
    }
    return out
  }
  return { ...r, device: device as unknown as GPUDevice, scopes, waiting, failing, modules, raise, letGo, rounds }
}
type Slow = ReturnType<typeof slowCard>
type Stage = { name: string, count: number, fails: [string, string], ready: (r: Slow) => Promise<() => Promise<unknown>> }

/** What `work` gives, all its compiles let go. */
const done = async <T>(r: Slow, work: Promise<T>) => { await r.rounds(work); return work }
const chains = (r: Slow, frame = storage(r.device, 16)) => cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400), undefined, undefined, true)

const searching: Stage[] = [
  { name: 'cuts', count: 18, fails: ['cuts cells', 'cuts cols 135'], ready: async (r) => () => cutsOn(r.g) },
  { name: 'scout', count: 6, fails: ['count', 'bound'], ready: async (r) => () => scout(r.g) },
  { name: 'seeds', count: 44, fails: ['cols 540', 'ranks'], ready: async (r) => () => seedsOn(r.g) },
]
// as a live shot asks for them
const judging: Stage[] = [
  { name: 'chains', count: 12, fails: ['vote', 'arith'], ready: async (r) => { const frame = storage(r.device, 16); return () => chains(r, frame) } },
  {
    name: 'tracks', count: 16, fails: ['tracks free', 'measure step'],
    ready: async (r) => {
      const frame = storage(r.device, 16), card = await done(r, chains(r, frame))
      return () => tracksOn(r.g, card, [frame, frame], () => frame, 0.02)
    },
  },
  { name: 'order', count: 18, fails: ['evidence warpRows', 'evidence countGraphic'], ready: async (r) => () => orderOn(r.g, units16()) },
  { name: 'engine', count: 18, fails: ['prepare', 'u16s:repeat'], ready: async (r) => () => engine(r.g, 'reference', units16()) },
  {
    name: 'checks', count: 35, fails: ['gateMasks', 'seamRefine'],
    ready: async (r) => { const e = await done(r, engine(r.g, 'reference', units16())); return () => gateOn(r.g, e, { seam: 'full' }) },
  },
]
const stages = [...searching, ...judging]

describe.for(stages)('the pipelines of $name', ({ count, fails: [early, late], ready }) => {
  it('are asked for together and made four at a time', async () => {
    const r = slowCard()
    const start = await ready(r)
    expect(await r.rounds(start())).toEqual(Array.from({ length: Math.ceil(count / 4) }, (_, i) => Math.min(4, count - 4 * i)))
    expect(r.scopes).toEqual([])
    expect(new Set(r.modules)).toEqual(new Set([0]))
  })

  it.for([[early, late], [late]])('leave no scope, buffer or unhandled rejection when %s cannot be made', async (fails) => {
    const unhandled = vi.fn()
    process.on('unhandledRejection', unhandled)
    try {
      const r = slowCard()
      const start = await ready(r)
      const before = r.made.length
      for (const label of fails) r.failing.add(label)
      const work = start()
      const open: number[] = []
      const seen = work.catch((error: Error) => { open.push(r.scopes.length); return error.message })
      await turn()
      // the failures end first, the last one asked for before the others
      for (const label of fails.toReversed()) if (r.waiting.has(label)) r.letGo(label)
      await r.rounds(work)
      expect(await seen).toBe(`no ${fails[0]}`)
      expect(open).toEqual([0])
      expect(r.made.slice(before).filter((b) => !b.destroyed)).toEqual([])
      await turn()
      expect(unhandled).not.toHaveBeenCalled()
    } finally { process.off('unhandledRejection', unhandled) }
  })

  it('leave the error of the work around them to its own scope when one cannot be made', async () => {
    const r = slowCard()
    const start = await ready(r)
    r.failing.add(early)
    const work = scoped(r.device, 'around', () => {
      r.raise('out-of-memory', 'no room for a frame')
      return start()
    })
    const seen = work.catch((error: Error) => error.message)
    await turn()
    if (r.waiting.has(early)) r.letGo(early)
    await r.rounds(work)
    expect(await seen).toBe('around: Error: no room for a frame')
    expect(r.scopes).toEqual([])
  })

  it('hold no error scope open meanwhile', async () => {
    const r = slowCard()
    const start = await ready(r)
    const work = start()
    await turn()
    expect(r.waiting.size).toBe(4)
    expect(r.scopes).toEqual([])
    await r.rounds(work)
  })
})

it.for(judging)('a live shot finds the pipelines of $name made ahead', async ({ ready }) => {
  const r = slowCard()
  await r.rounds(compileAhead(r.device))
  const start = await ready(r)
  expect(await r.rounds(start())).toEqual([])
})

it('releases the cut finder when a pipeline of the scout cannot be made', async () => {
  const r = slowCard()
  r.failing.add('count')
  const work = measureOn(r.g, {} as never, { active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') } })
  const seen = work.catch((error: Error) => error.message)
  await r.rounds(work)
  expect(await seen).toBe('no count')
  expect(r.made.length).toBeGreaterThan(0)
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})
