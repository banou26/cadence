import type { Gpu } from '../device.ts'
import type { Pace, Timed } from '../pace.ts'

import { bind, pipeline, scoped, storage, uniform } from '../device.ts'
import { clocked, pacer } from '../pace.ts'
import { clip, ended, f32, H, IDENTITY, LONGEST, median, MOVES, noisePicks, PIXELS, POINTS, positions, share, strideOf, SUPPORT, W, linspaceLong } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import identityWgsl from '../wgsl/identity.wgsl?raw'
import selectWgsl from '../wgsl/select.wgsl?raw'
import stillWgsl from '../wgsl/still.wgsl?raw'

/** What the scout decides for a shot before any seed: one frame, `short` (3 frames or fewer: no chain of 3 moves fits),
 * `passed` (over LONGEST frames: the caller passes it through), `still` (the luma still test, spec 3.2), `bound` (no pick
 * is near moving, so tau is 8/3 codes, and the bound B over the linked pairs is under STOP: `ended`), or `goes on` (seeds
 * needed). */
export type Verdict = 'one frame' | 'short' | 'passed' | 'still' | 'bound' | 'goes on'

/** Every number the scout made, in the units the reference's golden cases hold (counts, float32 values). */
export type Scouted = {
  n: number
  verdict: Verdict
  still?: { pairs: number[], lows: number[], tau: number, threshold: number, counts: number[], still: boolean }
  picks?: number[]
  m4?: number[]
  free?: boolean
  bound?: { tau: number, stride: number, counts: number[], mean: number, source: 'free' | 'given' }
  waits: number
  ms: { wall: number, gpu: Record<string, number> }
  /** Every submit of the run, the read-backs' included; `awaited` of them were waited for before the next one was made
   * (the cuts the pace asked for, and every submit of a timed run). */
  submits: number
  awaited: number
  /** The longest submit in wall time, from its submit (or the end of the one before it) to its work done. */
  longestSubmit: number
}

const STILL_LEN = Math.ceil(PIXELS / 7)
const FOUR = f32(4 / 255)

/** The seed-free scout on one adapter: pipelines and tables made once, then `run` a shot at a time. Its submits are cut
 * by `pace`, which learns from every submit of every run what a kind of pass costs on this device. */
export const scout = async (g: Gpu, pace: Pace = pacer()) => {
  const { device } = g
  const submit = clocked(device)
  const make = (code: string, entry: string) => pipeline(device, entry, arithmetic + '\n' + code, {}, entry)
  const pipes = {
    samples: await make(stillWgsl, 'samples'),
    count: await make(stillWgsl, 'count'),
    histogram: await make(selectWgsl, 'histogram'),
    choose: await make(selectWgsl, 'choose'),
    reading: await make(identityWgsl, 'reading'),
    bound: await make(identityWgsl, 'bound'),
  }
  const xs = storage(device, new Float32Array([...positions(W), ...positions(H)]))
  const keys = storage(device, 8 * STILL_LEN * 4)
  const hist = storage(device, 8 * 256 * 4)
  const state = storage(device, 8 * 16)
  const r0 = storage(device, POINTS * 4)
  const unused = storage(device, 16)
  const rounds = [24, 16, 8, 0].map((shift) => uniform(device, new Uint32Array([STILL_LEN, Math.floor(0.3 * STILL_LEN), shift, 0])))
  const zero = 0
  const querySet = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 16 }) : undefined
  // resolveQuerySet writes at offsets that are multiples of 256
  const resolved = device.createBuffer({ size: 256 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })

  type Job = (pass: GPUComputePassEncoder) => void
  type Tally = { submits: Promise<Timed>[], awaited: number }
  // A group of passes goes out in submits of the size the pace gives; a submit with passes of the group after it is
  // awaited (the measure the next size needs), the last one is not.
  const group = async (name: string, jobs: Job[], slot: number, clock: Scouted['ms']['gpu'] | undefined, tally: Tally) => {
    const timed = querySet && clock
    for (let first = 0; first < jobs.length;) {
      const count = pace.size(name, jobs.length - first)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass(timed ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * slot, endOfPassWriteIndex: 2 * slot + 1 } } : undefined)
      for (const job of jobs.slice(first, first + count)) job(pass)
      pass.end()
      first += count
      const read = timed ? device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : undefined
      if (timed && read) {
        encoder.resolveQuerySet(querySet, 2 * slot, 2, resolved, 256 * slot)
        encoder.copyBufferToBuffer(resolved, 256 * slot, read, 0, 16)
      }
      const done = submit([encoder.finish()]).then((t) => (pace.took(name, count, t.ms, t.clean), t))
      tally.submits.push(done)
      if (first < jobs.length || read) {
        tally.awaited++
        await done
        if (read && clock) {
          await read.mapAsync(GPUMapMode.READ)
          const [a, b] = new BigUint64Array(read.getMappedRange())
          clock[name] = (clock[name] ?? 0) + Number(b! - a!) / 1e6
          read.unmap()
          read.destroy()
        }
      }
    }
  }

  const readBack = async (tally: Tally, pairs: [GPUBuffer, number][]) => {
    const size = pairs.reduce((s, [, n]) => s + n, 0)
    const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const encoder = device.createCommandEncoder()
    let offset = 0
    for (const [buffer, n] of pairs) {
      encoder.copyBufferToBuffer(buffer, 0, staging, offset, n)
      offset += n
    }
    tally.submits.push(submit([encoder.finish()]))
    await staging.mapAsync(GPUMapMode.READ)
    const out = staging.getMappedRange().slice(0)
    staging.unmap()
    staging.destroy()
    return out
  }

  /** The scout on a shot's luma frames (one buffer each, two half precision values a word). `given` is the tau and
   * stride the bound is computed at when the shot is not free (the reference's, in a golden check); without it a shot
   * that is not free goes on with no bound. `timed` adds timestamp queries around each group of passes. */
  const run = async (frames: GPUBuffer[], given?: { tau: number, stride: number }, timed = false): Promise<Scouted> => {
    const n = frames.length
    const gpu: Record<string, number> = {}
    const tally: Tally = { submits: [], awaited: 0 }
    const base = { n, waits: 0, ms: { wall: 0, gpu }, submits: 0, awaited: 0, longestSubmit: 0 }
    if (n < 2) return { ...base, verdict: 'one frame' }
    if (n <= 3) return { ...base, verdict: 'short' }
    if (n > LONGEST) return { ...base, verdict: 'passed' }
    const clock = timed ? gpu : undefined
    const t0 = performance.now()
    return scoped(device, 'scout', async () => {
      const stillPairs = linspaceLong(n - 2, 8)
      const { picks } = noisePicks(n)
      const counts = storage(device, Math.max(16, 4 * (n - 1)))
      const m4s = storage(device, 4 * picks.length)
      const params = (values: number[], ints: number[]) => {
        const data = new DataView(new ArrayBuffer(32))
        values.forEach((v, i) => data.setFloat32(4 * i, v, true))
        ints.forEach((v, i) => data.setUint32(4 * (values.length + i), v, true))
        return uniform(device, new Uint8Array(data.buffer))
      }
      const made: GPUBuffer[] = [counts, m4s]
      const keep = (b: GPUBuffer) => (made.push(b), b)

      // phase 1: the still test's eight 30th percentiles, and m4 of every threshold pick
      const sampleJobs: Job[] = stillPairs.map((k, pick) => (pass) => {
        pass.setPipeline(pipes.samples)
        pass.setBindGroup(0, bind(device, pipes.samples, [frames[k]!, frames[k + 1]!, keep(params([0, zero], [pick, STILL_LEN])), keys]))
        pass.dispatchWorkgroups(Math.min(65535, Math.ceil(STILL_LEN / 256)), Math.ceil(STILL_LEN / 256 / 65535))
      })
      const selectJobs: Job[] = rounds.flatMap((u): Job[] => [
        (pass) => {
          pass.setPipeline(pipes.histogram)
          pass.setBindGroup(0, bind(device, pipes.histogram, [keys, u, hist, state]))
          pass.dispatchWorkgroups(64, 8)
        },
        (pass) => {
          pass.setPipeline(pipes.choose)
          pass.setBindGroup(0, bind(device, pipes.choose, [undefined, u, hist, state]))
          pass.dispatchWorkgroups(8)
        },
      ])
      const pickJobs: Job[] = picks.map((p, slot) => (pass) => {
        pass.setPipeline(pipes.reading)
        pass.setBindGroup(0, bind(device, pipes.reading, [frames[p]!, frames[p + 1]!, keep(params([FOUR, 0, 0, 0, zero], [slot])), xs, r0, m4s]))
        pass.dispatchWorkgroups(960 / 16, Math.ceil(540 / 16))
      })
      await group('still percentiles', [...sampleJobs, ...selectJobs], 0, clock, tally)
      await group('picks', pickJobs, 1, clock, tally)
      const first = await readBack(tally, [[state, 8 * 16], [m4s, 4 * picks.length]])
      base.waits++
      const words = new Uint32Array(first)
      const lows = Array.from({ length: 8 }, (_, i) => new Float32Array(new Uint32Array([words[4 * i]!]).buffer)[0]!)
      const m4 = [...words.subarray(32, 32 + picks.length)]
      const tauS = clip(3.6 * median(lows), 3 / 255, 8 / 255)
      const threshold = f32(tauS)
      const free = m4.every((c) => share(c, POINTS) < MOVES)
      const bound = free ? { tau: 8 / 3 / 255, stride: strideOf(n), source: 'free' as const } : given && { ...given, source: 'given' as const }

      // phase 2: the still test's counts on every consecutive pair, and the bound on every linked pair
      const countJobs: Job[] = Array.from({ length: n - 1 }, (_, k) => (pass) => {
        pass.setPipeline(pipes.count)
        pass.setBindGroup(0, bind(device, pipes.count, [frames[k]!, frames[k + 1]!, keep(params([threshold, zero], [k, 0])), undefined, xs, counts]))
        pass.dispatchWorkgroups(W / 16, Math.ceil(H / 16))
      })
      await group('still counts', countJobs, 2, clock, tally)
      const linked = bound ? Math.ceil(n / bound.stride) - 1 : 0
      const bs = storage(device, Math.max(16, 4 * linked))
      made.push(bs)
      if (bound) {
        const tau = f32(bound.tau)
        const u = (q: number) => keep(params([FOUR, tau, f32(bound.tau * bound.tau), f32(1 / tau), zero], [q]))
        const boundJobs: Job[] = Array.from({ length: linked }, (_, q): Job[] => {
          const p = u(q)
          return [
            (pass) => {
              pass.setPipeline(pipes.reading)
              pass.setBindGroup(0, bind(device, pipes.reading, [frames[q * bound.stride]!, frames[(q + 1) * bound.stride]!, p, xs, r0, unused]))
              pass.dispatchWorkgroups(960 / 16, Math.ceil(540 / 16))
            },
            (pass) => {
              pass.setPipeline(pipes.bound)
              pass.setBindGroup(0, bind(device, pipes.bound, [undefined, undefined, p, undefined, r0, bs]))
              pass.dispatchWorkgroups(240 / 16, Math.ceil(135 / 16))
            },
          ]
        }).flat()
        await group('bound', boundJobs, 3, clock, tally)
      }
      const second = new Uint32Array(await readBack(tally, [[counts, 4 * (n - 1)], [bs, 4 * linked]]))
      base.waits++
      const stillCounts = [...second.subarray(0, n - 1)]
      const isStill = stillCounts.every((c) => share(c, PIXELS) <= SUPPORT)
      const bCounts = [...second.subarray(n - 1, n - 1 + linked)]
      let mean = 0
      for (const c of bCounts) mean += share(c, POINTS)
      mean /= Math.max(1, linked)
      for (const b of made) b.destroy()
      const verdict: Verdict = isStill ? 'still' : ended(m4, mean) ? 'bound' : 'goes on'
      const wall = performance.now() - t0
      const submits = await Promise.all(tally.submits)
      return {
        ...base,
        verdict,
        still: { pairs: stillPairs, lows, tau: tauS, threshold, counts: stillCounts, still: isStill },
        picks,
        m4,
        free,
        bound: bound && { tau: bound.tau, stride: bound.stride, counts: bCounts, mean, source: bound.source },
        ms: { wall, gpu },
        submits: submits.length,
        awaited: tally.awaited,
        longestSubmit: Math.max(...submits.map((t) => t.ms)),
      }
    })
  }

  /** The identity's residual r0 of a pair at every point, read back: for the golden checks. */
  const reading = async (a: GPUBuffer, b: GPUBuffer) => scoped(device, 'reading', async () => {
    const counts = storage(device, 16)
    const data = new DataView(new ArrayBuffer(32))
    data.setFloat32(0, FOUR, true)
    const p = uniform(device, new Uint8Array(data.buffer))
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipes.reading)
    pass.setBindGroup(0, bind(device, pipes.reading, [a, b, p, xs, r0, counts]))
    pass.dispatchWorkgroups(960 / 16, Math.ceil(540 / 16))
    pass.end()
    const tally: Tally = { submits: [submit([encoder.finish()])], awaited: 0 }
    const out = new Float32Array(await readBack(tally, [[r0, POINTS * 4]]))
    for (const x of [counts, p]) x.destroy()
    return out
  })

  return { run, reading, identity: IDENTITY }
}
