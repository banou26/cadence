/** Isolated GPU timestamps for the links on the local Apple GPU. On a shared PC use the real
 * shot's paced submissions instead. A timing loop is not a safe proxy for those workloads. */
import { bind, open, pipeline, read, scoped, storage, uniform } from '../src/device.ts'
import { H, POINTS, W } from '../src/host.ts'
import { identityGrid, matrixWords, voteBytes } from '../src/link/card.ts'
import { measureCall, measureConstants, measureJob, putMeasureState } from '../src/link/measure.ts'
import { lossInvs } from '../src/loss.ts'
import { IDENTITY_MATRIX, translation } from '../src/seeds/host.ts'
import type { Fused } from '../src/wgsl/arithmetic.ts'
import { framePair, kernelArithmetic } from './kernels.ts'
import { pooled } from './link-model.ts'

/** The same kernel sources used by the worker. Older builds had no shared double-float file. */
export type LinkSources = { normal: string, measure: string, vote: string, tracks: string, double: string }
type Work = (pass: GPUComputePassEncoder) => void

/** Time a fixed workload in each version. Only the alignment writes its own inputs. Restore those
 * before each timing. No two timed passes are in flight at the same time. */
export const linkKernelCost = async (sources: LinkSources, mode: Fused, runs: number, reverse: boolean) => {
  const g = await open('default'), { device } = g
  try {
    if (!g.timestamps || g.info.vendor !== 'apple') throw new Error('Link timings require Apple GPU timestamps')
    return await scoped(device, 'link kernel timings', async () => {
      const lib = [kernelArithmetic(mode), sources.double]
      const vote = [...lib, sources.vote].join('\n')
      const tracks = vote + '\n' + sources.tracks
      const measure = [...lib, sources.normal, sources.measure].join('\n')
      const kernel = async (code: string, entry: string, buffers: Record<number, GPUBuffer | undefined>, x: number, y = 1): Promise<Work> => {
        const pipe = await pipeline(device, entry, code, {}, entry)
        const list: (GPUBuffer | undefined)[] = []
        for (const [i, b] of Object.entries(buffers)) list[Number(i)] = b
        const group = bind(device, pipe, list)
        return (pass) => {
          pass.setPipeline(pipe)
          pass.setBindGroup(0, group)
          pass.dispatchWorkgroups(x, y)
        }
      }
      const store = (x: ArrayBufferView | number) => storage(device, x)
      const tau = 0.012713
      const params = (p: Parameters<typeof voteBytes>[1]) => uniform(device, voteBytes(tau, p))
      let seed = 123417
      const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0)
      const { fa, fb } = framePair(next)
      const a = store(fa), b = store(fb), region = store(new Float32Array(32400).fill(0.75))
      const parts = store(8100 * 7 * 4), counts = store(32), sums = store(32), cell = store(32400 * 4)
      const axes = store(3 * 960 * 16)
      const matrices = translation(3.25, -1.5)
      const mats = (...ms: number[][]) => store(Float32Array.from(ms.flatMap((m) => Array.from(matrixWords(m)))))
      const pair = mats(IDENTITY_MATRIX, matrices)
      const diagonal = mats(...[-0.25, 0, 0.25].map((v) => translation(3.25 + v, -1.5 + v)))
      const base = { 1: a, 2: b, 3: pair, 18: axes }
      const u = params({ count: 2, axes: 3 }), plain = params({})
      const zero = await kernel(vote, 'zero', { 0: params({ count: 1 }), 6: counts }, 1)
      const prepare = await kernel(vote, 'prepareAxes', { 0: u, 3: pair, 18: axes }, 15, 2)
      const prepare3 = await kernel(vote, 'prepareAxes', { 0: params({ axes: 7 }), 3: diagonal, 18: axes }, 15, 3)
      const table = sources.double ? uniform(device, identityGrid) : undefined
      const sample = await kernel(vote, 'vote', { ...base, 0: params({ axes: 3, hold: 1 }), 4: region, 5: parts, 6: counts, 19: table }, 60, 135)
      const reduce = await kernel(vote, 'reduce', { 0: u, 5: parts, 7: sums }, 1, 7)
      const total = await kernel(vote, 'total', { 0: u, 4: region, 7: sums }, 1)
      const owned = await kernel(vote, 'owned', { ...base, 0: u, 6: counts }, 60, 135)
      const carry = await kernel(vote, 'carry', { 0: plain, 3: mats(translation(0.40625, -0.1875)), 4: region, 8: cell }, 15, 9)
      const strict = await kernel(tracks, 'strict', { ...base, 0: params({ axes: 7, keep: 0.1 }), 3: diagonal, 4: region, 5: parts }, 60, 135)
      const held = await kernel(tracks, 'held', { ...base, 0: params({ axes: 3, p2: 1 / tau, p3: tau * tau }), 8: cell }, 507)
      const free = await kernel(tracks, 'free', { ...base, 0: u, 10: store(POINTS * 4) }, 60, 34)
      const map = store(W * H * 4)
      const quarter = await kernel(tracks, 'quarter', { 0: sources.double ? plain : undefined, 1: a, 8: map }, 30, 17)
      const half = await kernel(tracks, 'level', { 0: plain, 1: a, 8: map }, 60, 34)
      const full = await kernel(tracks, 'level', { 0: params({ hold: 1 }), 1: a, 8: map }, 120, 68)
      const pts = new Int32Array(4096 * 4)
      for (let i = 0; i < pts.length; i += 4) {
        const x = next() % 480, y = next() % 270
        pts.set([x, y, x + 1, y], i)
      }
      const cost = await kernel(tracks, 'cost', { 0: params({ p2: 1 / (2 * tau) }), 11: store(pooled(fa, 4, 270)),
        12: store(pooled(fb, 4, 270)), 13: store(pts), 14: store(17 * 17 * 8), 15: uniform(device, Int32Array.of(8, 4096, 0, 0)) }, 17, 17)

      const level = { w: W, h: H }, invs = lossInvs(tau, 6)
      const call = uniform(device, measureCall(level, 'similarity', 1, 8))
      const job = measureJob(matrices, 0, invs[0]!, 0, 240, 8, 0, 0)
      const state = new Float32Array(20)
      if (sources.double) putMeasureState(state, 0, matrices)
      else state.set(matrices)
      const st = store(state), jobs = store(job), partial = store(128 * 20 * 4)
      const fit = await kernel(measure, 'sums', { 0: call, 1: store(pooled(fa, 1, H)), 2: store(pooled(fb, 1, H)),
        3: store(Uint32Array.from({ length: 65536 }, (_, i) => Math.floor(i * W * H / 65536))), 4: jobs, 5: region, 6: partial,
        7: store(Uint32Array.of(65536, 1, 65536)), 14: uniform(device, new Uint32Array(4)) }, 128)
      const constants = store(measureConstants(level))
      const solve = await Promise.all(invs.map((_, i) => kernel(measure, 'step', {
        0: call, 6: partial, 10: jobs, 11: st, 12: constants, 13: uniform(device, Float32Array.of(invs[i + 1] ?? 0, 0, 0, 0)),
      }, 1)))

      const set = device.createQuerySet({ type: 'timestamp', count: 2 })
      const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
      const samples: Record<string, number[]> = {}
      const groups: { name: string, body: Work[], before?: Work[], repeat?: number, reset?: boolean }[] = [
        { name: 'prepareAxes', body: [prepare], repeat: 8 },
        { name: 'vote', before: [zero, prepare], body: [sample] },
        { name: 'reduce', before: [zero, prepare, sample], body: [reduce], repeat: 8 },
        { name: 'total', body: [total], repeat: 8 },
        { name: 'owned', before: [zero, prepare], body: [owned] },
        { name: 'carry', body: [carry], repeat: 4 },
        { name: 'strict', before: [prepare3], body: [strict] },
        { name: 'held', before: [prepare], body: [held] },
        { name: 'free', before: [prepare], body: [free] },
        { name: 'quarter', body: [quarter], repeat: 4 },
        { name: 'half', body: [half], repeat: 4 },
        { name: 'full', body: [full], repeat: 4 },
        { name: 'cost', body: [cost] },
        { name: 'sums', body: [fit], reset: true },
        { name: 'step', before: [fit], body: [solve[0]!], reset: true },
        { name: 'one vote', body: [zero, total, prepare, sample, reduce] },
        { name: 'one alignment', body: solve.flatMap((s) => [fit, s]), reset: true },
      ]
      if (reverse) groups.reverse()
      for (let i = 0; i <= runs; i++) {
        for (const { name, before, body, repeat = 1, reset } of groups) {
          if (reset) {
            device.queue.writeBuffer(jobs, 0, job)
            device.queue.writeBuffer(st, 0, state)
          }
          if (before) {
            const prep = device.createCommandEncoder()
            const pass = prep.beginComputePass()
            for (const run of before) run(pass)
            pass.end()
            device.queue.submit([prep.finish()])
            await device.queue.onSubmittedWorkDone()
          }
          const encoder = device.createCommandEncoder()
          const pass = encoder.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
          for (let j = 0; j < repeat; j++) for (const run of body) run(pass)
          pass.end()
          encoder.resolveQuerySet(set, 0, 2, resolve, 0)
          device.queue.submit([encoder.finish()])
          const stamps = new BigUint64Array(await read(device, resolve, 16))
          const ms = Number(stamps[1]! - stamps[0]!) / 1e6
          if (ms < 0 || ms > 100) throw new Error(`${name} timing outside the submission budget: ${ms} ms`)
          if (i) (samples[name] ??= []).push(ms / repeat)
        }
      }
      return { info: g.info, samples, errors: [...g.uncaptured] }
    })
  } finally {
    device.destroy()
  }
}
