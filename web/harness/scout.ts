import type { Gpu, Power } from '../src/device.ts'
import type { Scouted } from '../src/scout/index.ts'

import { bind, open, pipeline, scoped, storage } from '../src/device.ts'
import { ended, H, lumaTable, W } from '../src/host.ts'
import { pacer } from '../src/pace.ts'
import { scout } from '../src/scout/index.ts'
import { blocker, secondDevice } from './load.ts'
import { arithmetic } from '../src/wgsl/arithmetic.ts'
import levelsWgsl from '../src/wgsl/levels.wgsl?raw'

// The scout against the reference's golden cases (its own luma, uploaded), and over the episode on the Y plane the dev
// server decodes with ffmpeg (spec 2.3, rule 3: no way Chrome offers for the HEVC Main 10 source keeps its 10 bits).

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

const fetchBytes = async (url: string) => {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${url}: ${response.status} ${await response.text()}`)
  return response.arrayBuffer()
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
  const c = await (await fetch(`/golden/cases/${shot}/case.json`)).json() as Case
  const frames: GPUBuffer[] = []
  const t0 = performance.now()
  for (let i = 0; i < c.n; i++) frames.push(storage(g.device, new Uint16Array(await fetchBytes(`/golden/cases/${shot}/full-${i}.f16`))))
  await g.device.queue.onSubmittedWorkDone()
  const upload = performance.now() - t0
  const given = c['B source'] === 'reference' ? { tau: c['B tau']!, stride: c.stride! } : undefined
  const pick = c['r0 pick'] as number | undefined
  let r0: { pick: number, differing: number, largest: number, first: number } | undefined
  if (pick !== undefined) {
    const want = new Float32Array(await fetchBytes(`/golden/cases/${shot}/r0-${pick}.f32`))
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

const levelsFor = async (g: Gpu) => {
  const pipe = await pipeline(g.device, 'levels', arithmetic() + '\n' + levelsWgsl)
  const table = storage(g.device, lumaTable(10))
  return { pipe, table }
}
const levels = new Map<Power, ReturnType<typeof levelsFor>>()

/** The scout on the episode's shots, on luma made on the card from the Y plane the dev server decodes. */
export const scoutTable = async (shots: { shot: number, first: number, n: number }[], power: Power, seeds = false) => {
  const { g, s } = await ready(power)
  const { device } = g
  if (!levels.has(power)) levels.set(power, levelsFor(g))
  const { pipe, table } = await levels.get(power)!
  const size = W * H * 2
  const rows = []
  for (const { shot, first, n } of shots) {
    if (n <= 3 || n > 360) {
      rows.push({ shot, n, verdict: (await s.run(Array.from({ length: n }, () => table))).verdict })
      continue
    }
    const t0 = performance.now()
    const frames = await scoped(device, 'levels', async () => {
      const response = await fetch(`/y/${first}/${n}`)
      if (!response.ok || !response.body) throw new Error(`/y/${first}/${n}: ${response.status}`)
      const reader = response.body.getReader()
      const out: GPUBuffer[] = []
      const pending = new Uint8Array(size)
      let filled = 0
      while (out.length < n) {
        const { done, value } = await reader.read()
        if (done) break
        let at = 0
        while (at < value.length) {
          const take = Math.min(size - filled, value.length - at)
          pending.set(value.subarray(at, at + take), filled)
          filled += take
          at += take
          if (filled === size) {
            const codes = storage(device, pending)
            const frame = storage(device, size)
            const encoder = device.createCommandEncoder()
            const pass = encoder.beginComputePass()
            pass.setPipeline(pipe)
            pass.setBindGroup(0, bind(device, pipe, [codes, table, frame]))
            pass.dispatchWorkgroups(Math.min(65535, Math.ceil(size / 4 / 256)), Math.ceil(size / 4 / 256 / 65535))
            pass.end()
            device.queue.submit([encoder.finish()])
            codes.destroy()
            out.push(frame)
            filled = 0
          }
        }
      }
      if (out.length !== n) throw new Error(`shot ${shot}: ${out.length} frames of ${n}`)
      return out
    })
    await device.queue.onSubmittedWorkDone()
    const decode = performance.now() - t0
    const r = await s.run(frames, undefined, { seeds })
    for (const f of frames) f.destroy()
    rows.push({
      shot, n, verdict: r.verdict, decode, wall: r.ms.wall, waits: r.waits, submits: r.submits, awaited: r.awaited, longestSubmit: r.longestSubmit,
      longestGpu: r.longestGpu, gpu: r.ms.gpu,
      stillTau: r.still?.tau, stillLows: r.still?.lows, stillCounts: r.still?.counts, picks: r.picks, m4: r.m4, free: r.free,
      stride: r.stride ?? r.bound?.stride, B: r.bound?.counts, Bmean: r.bound?.mean,
      ...seedsRow(r),
    })
  }
  return { power, info: g.info, rows, uncaptured: [...g.uncaptured] }
}

/** What the seeds found for a shot, as a row of a table: tau, stepped, the reach, and per linked pair its B, whether it
 * was skipped, and its strongest moving support (a count) with that candidate's model. */
export const seedsRow = (r: Scouted) => r.pairs && {
  tau: r.noise?.tau, stepped: r.noise?.stepped, moves: r.noise?.moves, rounds: r.noise?.rounds, allows: r.allows,
  linked: r.pairs.map((p) => {
    const moving = p.candidates.slice(1)
    const best = moving.length ? moving.reduce((b, c) => (c.support > b.support ? c : b)) : undefined
    return { B: p.B, skipped: p.skipped, k: p.candidates.length, best: best?.support, model: best?.model }
  }),
}
