import { describe, expect, it, vi } from 'vite-plus/test'

import { compileAhead } from '../src/analyse/compile.ts'
import { cutsOn } from '../src/analyse/cuts-gpu.ts'
import { storage } from '../src/device.ts'
import { gateOn } from '../src/gate/card.ts'
import { orderOn } from '../src/gate/evidence.ts'
import { cardOn } from '../src/link/card.ts'
import { tracksOn } from '../src/link/tracks.ts'
import { engine } from '../src/render/index.ts'
import { scout } from '../src/scout/index.ts'
import { seedsOn } from '../src/seeds/index.ts'
import { transformPipes } from '../src/seeds/transform.ts'
import { units16 } from '../src/source/host.ts'
import { measureOn } from '../src/stream/measure.ts'
import { recorder } from './render/recorder.ts'

vi.mock('../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: true }) }))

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
const chains = (r: Slow, frame = storage(r.device, 16)) => cardOn(r.g, [frame, frame], 0.02, () => new Float32Array(32400), undefined, undefined, true)

const searching: Stage[] = [
  { name: 'cuts', count: 17, fails: ['cuts cells', 'cuts cols 135'], ready: async (r) => () => cutsOn(r.g) },
  { name: 'native cuts', count: 15, fails: ['cuts two', 'cuts zoomed'], ready: async (r) => () => cutsOn(r.g, false, 'planes') },
  { name: 'scout', count: 6, fails: ['count', 'bound'], ready: async (r) => () => scout(r.g) },
  { name: 'seeds', count: 44, fails: ['cols 540', 'ranks'], ready: async (r) => () => seedsOn(r.g) },
]
// as a live shot asks for them
const judging: Stage[] = [
  { name: 'chains', count: 11, fails: ['vote', 'zero'], ready: async (r) => { const frame = storage(r.device, 16); return () => chains(r, frame) } },
  {
    name: 'tracks', count: 18, fails: ['tracks free', 'measure step'],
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

it.for(judging)('a live shot finds the pipelines of $name made ahead', async ({ ready }) => {
  const r = slowCard()
  await r.rounds(compileAhead(r.device))
  const start = await ready(r)
  expect(await r.rounds(start())).toEqual([])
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

it('can start a live scan without the RGBA inputs or luma stillness pipelines', async () => {
  const r = slowCard()
  for (const name of ['cuts smallFull', 'cuts smallRgba', 'count', 'samples', 'choose', 'histogram']) r.failing.add(name)
  const source = { track: { config: { codec: 'avc1.640028' } } }
  const scan = await done(r, measureOn(r.g, source as never, {
    active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') },
  }))
  await scan.destroy()
})

it('releases the cut finder when a required pipeline of the scout cannot be made', async () => {
  const r = slowCard()
  r.failing.add('bound')
  const work = measureOn(r.g, {} as never, { active: () => true, yield: () => undefined, decision: () => {}, head: () => { throw new Error('no clock') } })
  const seen = work.catch((error: Error) => error.message)
  await r.rounds(work)
  expect(await seen).toBe('no bound')
  expect(r.made.length).toBeGreaterThan(0)
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})
