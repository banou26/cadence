import type { Gpu, Power } from '../src/device.ts'
import type { Scouted } from '../src/scout/index.ts'

import { open, storage } from '../src/device.ts'
import { ended } from '../src/host.ts'
import { pacer } from '../src/pace.ts'
import { scout } from '../src/scout/index.ts'
import { blocker, secondDevice } from './load.ts'
import { golden, goldenBytes, goldenJson } from './golden.ts'

// The scout against the reference's golden cases (its own luma, uploaded).

// `whole` is the first pass's way on a card it did not know for integrated: every group of passes in one submit, never
// awaited. It is kept to time the measured pace against, in the same page, on the same device.
type Paced = 'measured' | 'whole'
const devices = new Map<Power, Promise<Gpu>>()
const gpus = new Map<string, Promise<{ g: Gpu, s: Awaited<ReturnType<typeof scout>> }>>()
const ready = (power: Power, paced: Paced = 'measured') => {
  if (!devices.has(power)) devices.set(power, open(power))
  const key = `${power} ${paced}`
  if (!gpus.has(key)) {
    gpus.set(key, (async () => {
      const g = await devices.get(power)!
      return { g, s: await scout(g, paced === 'whole' ? { size: (_, left) => left, took: () => {}, forget: () => {} } : pacer()) }
    })())
  }
  return gpus.get(key)!
}

// Every submit of a device timed by the harness, apart from the engine's own clock, from its submit (or the end of the
// one before it) to its work done. The pace and `longestSubmit` both rest on that clock: one that read short would cut
// nothing and report nothing long.
const stamped = (device: GPUDevice) => {
  const queue = device.queue
  const submit = queue.submit.bind(queue)
  let previous = 0
  let longest = 0
  queue.submit = (buffers) => {
    const t0 = performance.now()
    submit(buffers)
    void queue.onSubmittedWorkDone().then(() => {
      const t1 = performance.now()
      longest = Math.max(longest, t1 - Math.max(t0, previous))
      previous = t1
    })
  }
  return async () => {
    await queue.onSubmittedWorkDone()
    queue.submit = submit
    return longest
  }
}

type Case = Record<string, unknown> & { n: number, 'still pairs': number[], 'still lows': number[], 'still tau': number, 'still counts': number[],
  'luma still': boolean, picks: number[], m4: number[], free: boolean, 'B source'?: string, 'B tau'?: number, stride?: number, B?: number[], 'B mean'?: number }

const verdictOf = (c: Case) =>
  c.n < 2 ? 'one frame' : c.n <= 3 ? 'short' : c.n > 360 ? 'passed' : c['luma still'] ? 'still' : ended(c.m4, c['B mean'] ?? 1) ? 'bound' : 'goes on'

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** Differences between the scout's numbers and a golden case's, field by field (class 1: every one must be equal). */
export const differences = (c: Case, got: Scouted) => {
  const out: Record<string, unknown> = {}
  const check = (name: string, want: unknown, have: unknown) => { if (!same(want, have)) out[name] = { want, have } }
  check('verdict', verdictOf(c), got.verdict)
  if (c.n > 3 && c.n <= 360) {
    check('still pairs', c['still pairs'], got.still?.pairs)
    check('still lows', c['still lows'], got.still?.lows)
    check('still tau', c['still tau'], got.still?.tau)
    check('still counts', c['still counts'], got.still?.counts)
    check('luma still', c['luma still'], got.still?.still)
    check('picks', c.picks, got.picks)
    check('m4', c.m4, got.m4)
    check('free', c.free, got.free)
    if (c.B) {
      check('stride', c.stride, got.bound?.stride)
      check('B', c.B, got.bound?.counts)
      check('B mean', c['B mean'], got.bound?.mean)
    }
  }
  return out
}

/** What runs beside the scout: the page's main thread taken `blockMs` of every `blockMs + idleMs`, and another device on
 * the same adapter submitting passes of `busyMs` of GPU time back to back. `fresh` gives the runs a scout whose pace has
 * measured nothing yet, as a viewer's tab starts: a pace that first learned on a quiet page keeps much of what it
 * learned. */
export type Load = { blockMs?: number, idleMs?: number, busyMs?: number, fresh?: boolean }

/** One golden shot on one adapter: the reference's luma uploaded, the scout run, every number compared. `stamp` times
 * every submit here as well (a callback more a submit: a test asks for it, a timing does not). `load` runs beside the
 * runs, not beside the upload. */
export const scoutCase = async (shot: number, power: Power, runs = 1, paced: Paced = 'measured', stamp = false, load: Load = {}) => {
  const { g, s: cached } = await ready(power, paced)
  const s = load.fresh ? await scout(g) : cached
  const c = await goldenJson<Case>(`cases/${shot}/case.json`)
  const frames: GPUBuffer[] = []
  const t0 = performance.now()
  for (let i = 0; i < c.n; i++) frames.push(storage(g.device, await goldenBytes(`cases/${shot}/full-${i}.f16`)))
  await g.device.queue.onSubmittedWorkDone()
  const upload = performance.now() - t0
  const given = c['B source'] === 'reference' ? { tau: c['B tau']!, stride: c.stride! } : undefined
  const pick = c['r0 pick'] as number | undefined
  let r0: { pick: number, differing: number, largest: number, first: number } | undefined
  if (pick !== undefined) {
    const want = new Float32Array(await golden(`cases/${shot}/r0-${pick}.f32`))
    const have = await s.reading(frames[pick]!, frames[pick + 1]!)
    const wantBits = new Uint32Array(want.buffer), haveBits = new Uint32Array(have.buffer)
    let differing = 0, largest = 0, first = -1
    for (let i = 0; i < want.length; i++) {
      if (wantBits[i] !== haveBits[i]) {
        differing++
        largest = Math.max(largest, Math.abs(want[i]! - have[i]!))
        if (first < 0) first = i
      }
    }
    r0 = { pick, differing, largest, first }
  }
  const results: Scouted[] = []
  const stopBusy = load.busyMs ? await secondDevice(power, load.busyMs) : undefined
  const stopBlock = load.blockMs ? blocker(load.blockMs, load.idleMs ?? load.blockMs) : undefined
  const stamps = stamp ? stamped(g.device) : undefined
  for (let i = 0; i < runs; i++) results.push(await s.run(frames, given))
  const longestStamped = await stamps?.()
  const blocked = stopBlock?.()
  const busy = await stopBusy?.()
  for (const f of frames) f.destroy()
  const last = results.at(-1)!
  return {
    shot,
    power,
    info: g.info,
    n: c.n,
    upload,
    differences: results.map((r) => differences(c, r)),
    r0,
    verdict: last.verdict,
    walls: results.map((r) => r.ms.wall),
    gpu: results.map((r) => r.ms.gpu),
    paced,
    waits: last.waits,
    submits: results.map((r) => r.submits),
    awaited: results.map((r) => r.awaited),
    longestSubmits: results.map((r) => r.longestSubmit),
    longestSubmit: Math.max(...results.map((r) => r.longestSubmit)),
    longestGpus: results.map((r) => r.longestGpu),
    longestGpu: Math.max(0, ...results.map((r) => r.longestGpu ?? 0)),
    longestStamped,
    load,
    blocked,
    busy,
    uncaptured: [...g.uncaptured],
  }
}
