import type { Gpu, Pace as BeforeSubmit } from '../device.ts'
import type { Pace } from '../pace.ts'
import type { Found, Linked, Noise } from '../seeds/index.ts'
import type { Job } from '../submit.ts'

import { allOf, bind, pipeline, scoped, storage, uniform } from '../device.ts'
import { clip, COARSE, ended, f32, H, IDENTITY, LONGEST, median, MOVES, noisePicks, PIXELS, POINTS, share, STOP_SEEDED, strideOf, SUPPORT, W, linspaceLong } from '../host.ts'
import { pacer } from '../pace.ts'
import { identityJobs, identityTable, samplePositions, seedsOn } from '../seeds/index.ts'
import { tapOn, tapStage } from '../stages.ts'
import { submitter, tally as newTally } from '../submit.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import identityWgsl from '../wgsl/identity.wgsl?raw'
import intervalWgsl from '../wgsl/interval.wgsl?raw'
import selectWgsl from '../wgsl/select.wgsl?raw'
import stillWgsl from '../wgsl/still.wgsl?raw'

/** What the scout decides for a shot: one frame, `short` (3 frames or fewer: no chain of 3 moves fits), `passed` (over
 * LONGEST frames: the caller passes it through), `still` (the luma still test, spec 3.2), `bound` (no pick is near
 * moving, so tau is 8/3 codes, and the bound B over the linked pairs is under STOP: `ended`), `stopped` (what its
 * candidates allow is under the stop, STOP_SEEDED: no moving track can carry 0.5% of the frame, on the side that
 * repeats less), or `goes on` (to the linking; without the seeds, every shot the seed-free part does not end). */
export type Verdict = 'one frame' | 'short' | 'passed' | 'still' | 'bound' | 'stopped' | 'goes on'

/** Every number the scout made, in the units the reference's golden cases hold (counts, float32 values), and what the
 * slices that follow read of a shot that goes on: its threshold, its stride, its pairs' candidates (spec 9). */
export type Scouted = {
  n: number
  verdict: Verdict
  still?: { pairs: number[], lows: number[], tau: number, threshold: number, counts: number[], still: boolean }
  picks?: number[]
  m4?: number[]
  free?: boolean
  bound?: { tau: number, stride: number, counts: number[], mean: number, source: 'free' | 'given' }
  /** With the seeds: tracks._noise's threshold and steps, the stride, the linked pairs and their candidates. */
  noise?: Noise
  stride?: number
  pairs?: Linked[]
  /** What the candidates allow (tracks.reach); absent on a shot ended before the seeds. */
  allows?: number
  /** The pairs searched for them, and the ms that took without the making of the search's programs. */
  searched?: number
  searchMs?: number
  /** Only when asked (`keep`): the decisive count of each cell (0 .. 16), K x 135 x 240 u32 a pair; the caller destroys. */
  cells?: GPUBuffer[]
  waits: number
  /** The wall time of the run, and each kind's passes on the GPU's clock: summed (`gpu`) and the longest submit's. */
  ms: { wall: number, gpu: Record<string, number>, longest?: Record<string, number> }
  /** Every submit of the run, the read-backs' included; `awaited` of them were waited for before the next one was made
   * (the cuts the pace asked for). */
  submits: number
  awaited: number
  /** The longest submit in wall time, from its submit (or the end of the one before it) to its work done: what the
   * page feels. */
  longestSubmit: number
  /** The longest measured submission span on the GPU clock in ms, and the longest pass with a single job.
   * Without timestamps the span is unknown. */
  longestGpu?: number
  longestJob?: number
}

/** `seeds`: go on past the seed-free part to the seeds and the reach; `stop` the reach under which a shot is stopped;
 * `keep` the decisive cells. `deferStill` leaves the stationary test to the RGB evidence before conversion. `closer`
 * takes the pairs of an earlier scout of the shot and links every frame to the next one where the picture moves. */
export type Options = { seeds?: boolean, stop?: number, keep?: boolean, deferStill?: boolean, debug?: Record<string, unknown>[], closer?: Linked[] }

const STILL_LEN = Math.ceil(PIXELS / 7)
const FOUR = f32(4 / 255)
const FREE = 8 / 3 / 255

/** The two identity checks needed at the start of a live scan, without the later motion search. */
export const scoutPipes = (device: GPUDevice) => {
  const code = [arithmetic, intervalWgsl, identityWgsl].join('\n')
  return allOf({ reading: pipeline(device, 'reading', code, {}, 'reading'), bound: pipeline(device, 'bound', code, {}, 'bound') })
}

/** The scout on one adapter: pipelines and tables made once, then `run` a shot at a time. Its submits are cut by `pace`,
 * which learns from every submit of every run what a kind of pass costs on this device.
 * With deferStill, wait for a request for the luma still test before compiling its pipelines. */
export const scout = async (g: Gpu, pace: Pace = pacer(), before?: BeforeSubmit, deferStill = false) => {
  const { device } = g
  const make = (code: string, entry: string) => pipeline(device, entry, arithmetic + '\n' + code, {}, entry)
  const stillPipes = () => allOf({
    samples: make(intervalWgsl + '\n' + stillWgsl, 'samples'),
    count: make(intervalWgsl + '\n' + stillWgsl, 'count'),
    histogram: make(selectWgsl, 'histogram'),
    choose: make(selectWgsl, 'choose'),
  })
  const [still, identity] = await Promise.all([deferStill ? undefined : stillPipes(), scoutPipes(device)])
  const sub = submitter(g, pace, before)
  const pipes = { still, ...identity }
  const xs = samplePositions(device)
  const stillTest = (programs: Awaited<ReturnType<typeof stillPipes>>) => ({
    ...programs,
    keys: storage(device, 8 * STILL_LEN * 4), hist: storage(device, 8 * 256 * 4), state: storage(device, 8 * 16),
    rounds: [24, 16, 8, 0].map((shift) => uniform(device, new Uint32Array([STILL_LEN, Math.floor(0.3 * STILL_LEN), shift, 0]))),
  })
  let saved: ReturnType<typeof stillTest> | undefined
  // A fixed threshold can share its pair indices across shots. Other thresholds stay local.
  let pickSettings: GPUBuffer | undefined, boundSettings: GPUBuffer | undefined
  const zero = 0
  let seeds: Awaited<ReturnType<typeof seedsOn>> | undefined
  const group = sub.group
  const readBack = sub.readBack

  /** The scout on a shot's luma frames (one buffer each, two half precision values a word). `given` is the tau and
   * stride the bound is computed at when the shot is not free (the reference's, in a golden check); without it a shot
   * that is not free has no bound. `ms.gpu` sums each kind's passes on the GPU's clock, where it has one. */
  const run = async (frames: GPUBuffer[], given?: { tau: number, stride: number }, options: Options = {}): Promise<Scouted> => {
    const n = frames.length
    const gpu: Record<string, number> = {}
    const tally = newTally()
    const base = { n, waits: 0, ms: { wall: 0, gpu }, submits: 0, awaited: 0, longestSubmit: 0 }
    if (n < 2) return { ...base, verdict: 'one frame' }
    if (n <= 3) return { ...base, verdict: 'short' }
    if (n > LONGEST) return { ...base, verdict: 'passed' }
    const test = options.deferStill ? undefined : (pipes.still ??= await stillPipes())
    const t0 = performance.now()
    const made: GPUBuffer[] = []
    let found: Found | undefined
    return scoped(device, 'scout', async () => {
      const still = test && (saved ??= stillTest(test))
      const stillPairs = still ? linspaceLong(n - 2, 8) : []
      const tested = still ? n - 1 : 0
      const { picks } = noisePicks(n)
      const m4s = storage(device, 4 * picks.length)
      const params = (values: number[], ints: number[]) => {
        const data = new DataView(new ArrayBuffer(32))
        values.forEach((v, i) => data.setFloat32(4 * i, v, true))
        ints.forEach((v, i) => data.setUint32(4 * (values.length + i), v, true))
        return uniform(device, new Uint8Array(data.buffer))
      }
      made.push(m4s)
      const keep = (b: GPUBuffer) => (made.push(b), b)

      // phase 1: the still test's eight 30th percentiles, and m4 of every threshold pick
      const firstRead: [GPUBuffer, number][] = []
      if (still) {
        const sampleJobs: Job[] = stillPairs.map((k, pick) => (pass) => {
          pass.setPipeline(still.samples)
          pass.setBindGroup(0, bind(device, still.samples, [frames[k]!, frames[k + 1]!, keep(params([0, zero], [pick, STILL_LEN])), still.keys]))
          pass.dispatchWorkgroups(Math.min(65535, Math.ceil(STILL_LEN / 256)), Math.ceil(STILL_LEN / 256 / 65535))
        })
        // A kind's jobs cost alike: on the GPU's clock a group of a cheap pass alone would found a cost that a group of
        // costly ones then overruns (the bound's readings and counts as two kinds of job: 85 ms on the AMD part).
        const selectJobs: Job[] = still.rounds.map((u): Job => (pass) => {
          const { keys, hist, state } = still
          pass.setPipeline(still.histogram)
          pass.setBindGroup(0, bind(device, still.histogram, [keys, u, hist, state]))
          pass.dispatchWorkgroups(64, 8)
          pass.setPipeline(still.choose)
          pass.setBindGroup(0, bind(device, still.choose, [undefined, u, hist, state]))
          pass.dispatchWorkgroups(8)
        })
        await group('still samples', sampleJobs, tally)
        await group('still select', selectJobs, tally)
        firstRead.push([still.state, 16 * stillPairs.length])
      }
      const settings = picks.length <= COARSE ? pickSettings ??= identityTable(device, COARSE, FOUR) : FOUR
      const pickJobs = identityJobs(device, pipes.reading, frames, picks.map((p) => [p, p + 1]), settings, xs, made, m4s)
      await group('picks', pickJobs, tally)
      firstRead.push([m4s, 4 * picks.length])
      const first = await readBack(tally, firstRead)
      const words = new Uint32Array(first)
      const lows = stillPairs.map((_, i) => new Float32Array(new Uint32Array([words[4 * i]!]).buffer)[0]!)
      const m4 = [...words.subarray(4 * stillPairs.length)]
      const tauS = tested ? clip(3.6 * median(lows), 3 / 255, 8 / 255) : 0
      const threshold = f32(tauS)
      const free = m4.every((c) => share(c, POINTS) < MOVES)
      const bound = free ? { tau: FREE, stride: strideOf(n), source: 'free' as const } : given && { ...given, source: 'given' as const }

      // phase 2: the still test's counts on every consecutive pair, and the bound on every linked pair
      const secondRead: [GPUBuffer, number][] = []
      if (still) {
        const counts = keep(storage(device, Math.max(16, 4 * tested)))
        const countJobs: Job[] = Array.from({ length: tested }, (_, k) => (pass) => {
          pass.setPipeline(still.count)
          pass.setBindGroup(0, bind(device, still.count, [frames[k]!, frames[k + 1]!, keep(params([threshold, zero], [k, 0])), undefined, xs, counts]))
          pass.dispatchWorkgroups(W / 16, Math.ceil(H / 16))
        })
        await group('still counts', countJobs, tally)
        secondRead.push([counts, 4 * tested])
      }
      const linked = bound ? Math.ceil(n / bound.stride) - 1 : 0
      if (bound) {
        const bs = keep(storage(device, Math.max(16, 4 * linked)))
        const fails = keep(storage(device, Math.max(16, 4 * linked)))
        const pairs = Array.from({ length: linked }, (_, q): [number, number] => [q * bound.stride, (q + 1) * bound.stride])
        const settings = free && linked <= 2 * COARSE ? boundSettings ??= identityTable(device, 2 * COARSE, FREE) : bound.tau
        await group('bound', identityJobs(device, pipes.bound, frames, pairs, settings, xs, made, bs, fails), tally)
        secondRead.push([bs, 4 * linked], [fails, 4 * linked])
      }
      const second = tested || linked ? new Uint32Array(await readBack(tally, secondRead)) : new Uint32Array()
      const stillCounts = [...second.subarray(0, tested)]
      const isStill = tested > 0 && stillCounts.every((c) => share(c, PIXELS) <= SUPPORT)
      const bCounts = [...second.subarray(tested, tested + linked)]
      const failCounts = [...second.subarray(tested + linked)]
      let mean = 0
      for (const c of bCounts) mean += share(c, POINTS)
      mean /= Math.max(1, linked)
      for (const b of made.splice(0)) b.destroy()
      let verdict: Verdict = isStill ? 'still' : ended(m4, mean) ? 'bound' : 'goes on'
      if (tapOn()) tapStage('scout', { n, verdict, picks, m4, free, tauS, still: stillCounts, bound: bound ? { tau: bound.tau, stride: bound.stride, counts: bCounts, mean, fails: failCounts } : null })
      let searchMs: number | undefined
      if (verdict === 'goes on' && options.seeds) {
        seeds ??= await seedsOn(g, xs)
        const began = performance.now()
        found = await seeds.run(frames, m4, free, free ? bCounts : undefined, sub, tally, options.keep, options.debug, free ? failCounts : undefined, options.closer)
        searchMs = performance.now() - began
        verdict = found.allows < (options.stop ?? STOP_SEEDED) ? 'stopped' : 'goes on'
      }
      const wall = performance.now() - t0
      const settled = await sub.settle(tally)
      Object.assign(gpu, settled.gpu)
      return {
        ...base,
        verdict,
        ...(tested && { still: { pairs: stillPairs, lows, tau: tauS, threshold, counts: stillCounts, still: isStill } }),
        picks,
        m4,
        free,
        bound: bound && { tau: bound.tau, stride: bound.stride, counts: bCounts, mean, source: bound.source },
        ...found,
        ...(found && { searchMs }),
        ms: { wall, gpu, longest: settled.longest },
        waits: settled.waits,
        submits: settled.submits,
        awaited: settled.awaited,
        longestSubmit: settled.longestSubmit,
        longestGpu: settled.longestGpu,
        longestJob: settled.longestJob,
      }
    }).catch((error: unknown) => {
      for (const b of made) b.destroy()
      for (const cell of found?.cells ?? []) cell?.destroy()
      throw error
    })
  }

  /** The identity's residual r0 of a pair at every point, read back: for the golden checks. */
  const reading = async (a: GPUBuffer, b: GPUBuffer) => scoped(device, 'reading', async () => {
    const code = [arithmetic, intervalWgsl, identityWgsl].join('\n')
    const pipe = await pipeline(device, 'residuals', code, {}, 'residuals')
    const data = new DataView(new ArrayBuffer(32))
    data.setFloat32(16, 0, true)
    const p = uniform(device, new Uint8Array(data.buffer))
    const r0 = storage(device, POINTS * 4)
    try {
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipe)
      pass.setBindGroup(0, bind(device, pipe, [a, b, p, xs, undefined, undefined, r0]))
      pass.dispatchWorkgroups(960 / 64, 540 / 4)
      pass.end()
      const tally = newTally()
      tally.submits.push(sub.submit([encoder.finish()]))
      return new Float32Array(await readBack(tally, [[r0, POINTS * 4]]))
    } finally {
      r0.destroy()
      p.destroy()
    }
  })

  const pending = new Set<Promise<unknown>>()
  let closing: Promise<void> | undefined
  const track = <A extends unknown[], T>(operation: (...args: A) => Promise<T>) => (...args: A) => {
    if (closing) return Promise.reject<T>(new Error('Closed scout.'))
    const result = operation(...args)
    pending.add(result)
    const done = () => { pending.delete(result) }
    void result.then(done, done)
    return result
  }
  /** Let active reads finish and release this scout's storage without closing its device. */
  const destroy = () => closing ??= Promise.resolve().then(async () => {
    // A submission callback can request closure before its call returns the promise to track.
    await Promise.allSettled(pending)
    seeds?.destroy()
    xs.destroy()
    pickSettings?.destroy()
    boundSettings?.destroy()
    if (saved) for (const b of [saved.keys, saved.hist, saved.state, ...saved.rounds]) b.destroy()
    await sub.destroy?.()
  })
  return { run: track(run), reading: track(reading), identity: IDENTITY, destroy }
}
