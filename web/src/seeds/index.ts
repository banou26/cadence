import type { Gpu } from '../device.ts'
import type { Job, Submitter, Tally, Weighted } from '../submit.ts'
import type { Matrix, Model, Seed, Six, Slot } from './host.ts'
import type { Frame } from './transform.ts'

import { allOf, bind, oncePerDevice, pipeline, storage, uniform } from '../device.ts'
import { H, LEAST, median, noisePicks, POINTS, positions, share, strideOf, W } from '../host.ts'
import { fasterOf } from '../pace.ts'
import { h64, tapOn, tapRead, tapStage } from '../stages.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import identityWgsl from '../wgsl/identity.wgsl?raw'
import intervalWgsl from '../wgsl/interval.wgsl?raw'
import pairSource from '../wgsl/pairs.wgsl?raw'
import selectWgsl from '../wgsl/select.wgsl?raw'
import { alignOn, alignPipes, sixOfJob, SMALL } from './align.ts'
import { best, cover, IDENTITY_MATRIX, matrixOf, moves, pairBytes, quantile, reachOf, SCALES, seedsOf, sixOf, weakest, zoomStart } from './host.ts'
import { transformOn, transformPipes } from './transform.ts'

/** What a shot's candidates hold for the slices that follow (spec 9): per linked pair its frames, whether the bound
 * skipped it (B under LEAST: the identity alone, by proof), its B, and its candidates (0 the identity) with their
 * full resolution matrices in doubles and their supports as counts of POINTS. A pair left with the identity alone
 * (skipped, or every other candidate pruned) holds the identity's support as tracks._decisive gives it for one
 * candidate: its points within tau (link1: what estimate's identity track reads). */
export type Candidate = { model: Model, matrix: Matrix, support: number }
export type Linked = { a: number, b: number, skipped: boolean, B: number, candidates: Candidate[] }
/** tracks._noise: the threshold, whether the shot steps, which picks move (undefined: cannot, m4 under MOVES), and tau
 * after each round. */
export type Noise = { tau: number, stepped: boolean, picks: number[], moves: boolean[], gains: (number | undefined)[], rounds: number[] }
/** `searched`: the pairs of frames whose moves were searched, the search's whole cost. */
export type Found = { noise: Noise, stride: number, pairs: Linked[], allows: number, searched: number, cells?: GPUBuffer[] }

/** The pair passes share the direct interval read with the identity bound. */
export const pairsWgsl = intervalWgsl + '\n' + pairSource

const CELLS = 32400
const SLOT_BYTES = 112 * 16
const JOB_STRIDE = 256
const SEGMENT = 64
const CHUNK = 8
const MODEL: Record<Model, number> = { identity: 0, translation: 1, similarity: 2 }
/** The share of its points that a pair at rest holds still. */
const REST = 0.9
/** Whether each step between two frames lies within a linked pair at rest: what stood still from the first to the last
 * of a few pictures stood still between them. */
export const restingIn = (pairs: Linked[]) =>
  pairs.flatMap((p) => Array.from({ length: p.b - p.a }, () => share(p.candidates[0]!.support, POINTS) >= REST))

// a pair's candidates as pairs.wgsl reads them: 13 (six numbers, model), then kept and alive, 16 each
const candsData = (seeds: { model: Model, six: Six }[]) => {
  const data = new ArrayBuffer(13 * 32 + 64 + 64)
  const f = new Float32Array(data), u = new Uint32Array(data)
  seeds.forEach(({ model, six }, k) => {
    f.set([six[0], six[1], six[2], six[3], six[4], six[5], MODEL[model], 0], 8 * k)
    u[104 + k] = k
    u[120 + k] = k
  })
  return { data, f, u }
}
const IDENTITY_SIX: Six = [1, 0, 0, 0, 1, 0]
const sixOfSeed = (s: Seed): Six => (s.model === 'identity' ? IDENTITY_SIX : sixOf(s.matrix))

/** Immutable settings for the first count identity tests at the same threshold. */
export const identityTable = (device: GPUDevice, count: number, tau: number) => {
  const data = new DataView(new ArrayBuffer((count - 1) * JOB_STRIDE + 32))
  // The reciprocal and square are rounded from the original double, before rounding tau.
  for (let i = 0; i < count; i++) {
    const at = i * JOB_STRIDE
    data.setFloat32(at, tau, true)
    data.setFloat32(at + 4, tau, true)
    data.setFloat32(at + 8, tau * tau, true)
    data.setFloat32(at + 12, 1 / tau, true)
    data.setFloat32(at + 16, 0, true)
    data.setUint32(at + 20, i, true)
  }
  return uniform(device, data)
}

/** Read every pair once, with a single immutable table of parameters for the whole list.
 * Pass a fixed table or a threshold. A new table goes into made for release after submission. */
export const identityJobs = (
  device: GPUDevice, pipe: GPUComputePipeline, frames: GPUBuffer[], pairs: [number, number][],
  settings: number | GPUBuffer, xs: GPUBuffer, made: GPUBuffer[], counts: GPUBuffer, failures?: GPUBuffer,
): Job[] => {
  if (!pairs.length) return []
  const buffer = typeof settings === 'number' ? identityTable(device, pairs.length, settings) : settings
  if (typeof settings === 'number') made.push(buffer)
  return pairs.map(([a, b], i) => (pass) => {
    const params = { buffer, offset: i * JOB_STRIDE, size: 32 }
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, [frames[a]!, frames[b]!, params, xs, counts, failures]))
    pass.dispatchWorkgroups(960 / 64, 540 / 4)
  })
}

/** Identity sampling positions shared by a scout and its motion search. */
export const samplePositions = (device: GPUDevice) => {
  const data = new Float32Array(W + H)
  data.set(positions(W))
  data.set(positions(H), W)
  return storage(device, data)
}

/** Compile the motion search without allocating its frame buffers. */
export const seedPipes = oncePerDevice(async (device: GPUDevice) => {
  const make = (code: string, entry: string) => pipeline(device, entry, arithmetic + '\n' + code, {}, entry)
  // The transform and the alignment find theirs made. If one fails, no buffer has been made yet.
  const { pipes } = await allOf({
    transform: transformPipes(device),
    align: alignPipes(device),
    pipes: allOf({
      prepRange: make(pairsWgsl, 'prepRange'), prepAround: make(pairsWgsl, 'prepAround'),
      energies: make(pairsWgsl, 'energies'),
      direct: pipeline(device, 'direct energies', arithmetic + '\n' + pairsWgsl, { DIRECT_RANGE: 1 }, 'energies'),
      decisive: make(pairsWgsl, 'decisive'),
      rbest: make(pairsWgsl, 'rbest'), okKeys: make(pairsWgsl, 'okKeys'), ranks: make(pairsWgsl, 'ranks'),
      histogram: make(selectWgsl, 'histogram'), choose: make(selectWgsl, 'choose'),
      bound: make(intervalWgsl + '\n' + identityWgsl, 'bound'),
    }),
  })
  return pipes
})

/** The seeds and the reach on one adapter: pipelines and tables made once. */
export const seedsOn = async (g: Gpu, samples?: GPUBuffer) => {
  const { device } = g
  const pipes = await seedPipes(device)
  const t = await transformOn(device)
  const al = await alignOn(device)
  const xs = samples ?? samplePositions(device)
  const dummy = storage(device, 16)
  const keys = storage(device, POINTS * 4)
  const hist = storage(device, 2 * 256 * 4)
  const rounds = [24, 16, 8, 0].map((shift) => uniform(device, new Uint32Array([POINTS, 0, shift, 1])))
  const work = Array.from({ length: 2 }, () => ({ half: storage(device, POINTS * 4), quarter: storage(device, POINTS) }))
  // the sums over two half lumas, whole or in pieces, whichever this card finishes sooner
  const zoomWay = fasterOf(g.timestamps), refineWay = fasterOf(g.timestamps)
  // Only a run over the same immutable frames can reuse these slots. The preceding alignment
  // is already in the queue when a new pair overwrites the slot it no longer needs.
  const levelsFor = (frames: GPUBuffer[], zoom: boolean) => {
    let left = { ...work[0]!, n: -1 }, right = { ...work[1]!, n: -1 }
    return (a: number, b: number) => {
      if (a === right.n || b === left.n) [left, right] = [right, left]
      const jobs = []
      if (a !== left.n) jobs.push(t.halves(frames[a]!, left.half, zoom ? left.quarter : undefined))
      if (b !== right.n) jobs.push(t.halves(frames[b]!, right.half, zoom ? right.quarter : undefined))
      left.n = a
      right.n = b
      return [left, right, jobs] as const
    }
  }
  const dispatch = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, resources: (GPUBuffer | GPUBufferBinding | undefined)[], x: number, y = 1, z = 1) => {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, resources as (GPUBuffer | undefined)[]))
    pass.dispatchWorkgroups(x, y, z)
  }
  // The submitter keeps band order even when it splits a pair across submissions.
  // The first band prepares one table for all candidates. Only decisive also needs the mean. (pin1 step 5) The pair's
  // uniform is bound for its zero (pairs.wgsl's prepare reads `pair.zero`).
  const prepareB = (pass: GPUComputePassEncoder, u: GPUBuffer, frame: GPUBuffer, table: GPUBuffer, mean = false) =>
    dispatch(pass, mean ? pipes.prepAround : pipes.prepRange, [u, undefined, frame, undefined, undefined, table], W / 32, Math.ceil(H / 16))
  const scratch = () => {
    const made: GPUBuffer[] = []
    const allocate = (data: ArrayBufferView | number) => {
      const buffer = storage(device, data)
      made.push(buffer)
      return buffer
    }
    const release = () => {
      for (const b of made) b.destroy()
      made.length = 0
    }
    return { made, allocate, release }
  }
  const pairUniforms = (made: GPUBuffer[]) => {
    const settings = new Map<string, GPUBuffer>()
    return (tau: number, k: number, kept: number, cells: boolean, band: [number, number] = [0, 135], reuseIdentity = false) => {
      const key = [tau, k, kept, cells, ...band, reuseIdentity].join()
      let u = settings.get(key)
      if (!u) {
        u = uniform(device, pairBytes(tau, k, kept, cells, band, reuseIdentity))
        settings.set(key, u)
        made.push(u)
      }
      return u
    }
  }
  const cleared = new Uint32Array(1 << 13)
  // A pass over a pair of K candidates in bands of cell rows, about four candidates' worth of the frame a job, so that
  // no job of a pair of 13 runs long (40 ms on the AMD part as one job). Each band: its rows and its weight.
  const bands = (k: number): { band: [number, number], weight: number }[] => {
    const n = Math.max(1, Math.ceil(k / 4))
    const h = Math.ceil(135 / n)
    return Array.from({ length: n }, (_, i): { band: [number, number], weight: number } => ({ band: [i * h, Math.min(135, (i + 1) * h)], weight: k / n }))
      .filter((b) => b.band[0] < b.band[1])
  }

  /** The seeds of pairs of frames (tracks._seeds, spec 4.3 to 4.6): the 64 slots and the scale search on the card, read
   * back (one wait); the best scale and its start on the host; the zoom refined on the card, read back (one wait); the
   * dedupe on the host. Frames are made once though two pairs read them. */
  const seedsFor = async (frames: GPUBuffer[], list: [number, number][], sub: Submitter, tally: Tally) => {
    if (!list.length) return []
    const slots = storage(device, list.length * SLOT_BYTES)
    const made = new Map<number, Frame>()
    const spare: Frame[] = []
    let raw: Float32Array
    const release = t.reuse()
    try {
      for (const [i, [a, b]] of list.entries()) {
        const jobs: [string, Job][] = []
        for (const k of [a, b]) {
          if (!made.has(k)) {
            const u = t.frameUnits(frames[k]!, spare.pop())
            made.set(k, u.frame)
            jobs.push(...u.jobs)
          }
        }
        const units = t.pairUnits(made.get(a)!, made.get(b)!, slots, i * SLOT_BYTES)
        await sub.fixed([...jobs, ...units.windows, ...units.scales], tally)
        const next = list[i + 1]
        for (const [k, f] of made) {
          if (!next || (k !== next[0] && k !== next[1])) {
            spare.push(f)
            made.delete(k)
          }
        }
      }
      raw = new Float32Array(await sub.readBack(tally, [[slots, list.length * SLOT_BYTES]]))
    } finally {
      release()
      for (const f of [...made.values(), ...spare]) {
        for (const x of [f.half, f.quarter, f.highH, f.highQ, f.means, ...f.specs]) x.destroy()
      }
      slots.destroy()
    }
    const found = list.map((_, i) => {
      const at = (k: number) => i * 112 * 4 + 4 * k
      const slot: Slot[] = Array.from({ length: 64 }, (_, k): Slot => [raw[at(k)]!, raw[at(k) + 1]!, raw[at(k) + 2]!])
      const heights = Array.from({ length: 41 }, (_, j) => raw[at(64 + j) + 2]!)
      const j = best(heights)
      return { slots: slot, best: j, start: zoomStart(SCALES[j]!, raw[at(64 + j)]!, raw[at(64 + j) + 1]!) }
    })
    if (tapOn()) tapStage('seeds.fft', { list, found: found.map((f) => ({ slots: f.slots, best: f.best, start: f.start })) })
    // the zoom seeds refined: on the quarter lumas at every point, then on the half lumas at every 7th
    const starts = new Float32Array(list.length * JOB_STRIDE / 4)
    found.forEach((f, i) => starts.set(f.start, i * JOB_STRIDE / 4))
    const jobs = storage(device, starts)
    let zooms: Float32Array
    try {
      const levels = levelsFor(frames, true)
      for (const [i, [a, b]] of list.entries()) {
        const one = { buffer: jobs, offset: i * JOB_STRIDE, size: 32 } as unknown as GPUBuffer
        const [left, right, prep] = levels(a, b)
        const way = zoomWay()
        await sub.series([
          ['halves', prep],
          ['zoom Q', al.everywhere('Q', left.quarter, right.quarter, one, 1, 1, 2 / 255)],
          ['zoom H', al.everywhere('H', left.half, right.half, one, 1, 7, 2 / 255, way.pieces ? SMALL : undefined), way],
        ], tally)
      }
      zooms = new Float32Array(await sub.readBack(tally, [[jobs, list.length * JOB_STRIDE]]))
    } finally {
      jobs.destroy()
      al.release()
    }
    const out = found.map((f, i) => {
      const zoom = matrixOf(sixOfJob(zooms.subarray(i * JOB_STRIDE / 4), 0))
      return { ...f, zoom, seeds: seedsOf(f.slots, zoom) }
    })
    if (tapOn()) {
      tapStage('seeds.zoom', { list, zooms: out.map((f) => f.zoom) })
      tapStage('seeds.list', { list, seeds: out.map((f) => f.seeds) })
    }
    return out
  }

  /** tracks._noise on a shot that is not free (spec 4.10): the picks that may move get their seeds; their gains, the
   * residual under the seed of each cell and round 1 of the quantile on the card, read back once; round 2 on the picks
   * that move, read back once. */
  const noise = async (frames: GPUBuffer[], m4: number[], sub: Submitter, tally: Tally, pickSeeds: Map<number, Seed[]>) => {
    const { starts, picks } = noisePicks(frames.length)
    const may = picks.filter((_, i) => !(share(m4[i]!, POINTS) < 0.01))
    const seeded = await seedsFor(frames, may.map((p) => [p, p + 1]), sub, tally)
    may.forEach((p, i) => pickSeeds.set(p, seeded[i]!.seeds))
    const tau0 = 8 / 3 / 255
    const { made, allocate, release } = scratch()
    try {
      const per = may.map((p) => {
        const seeds = pickSeeds.get(p)!
        const c = candsData(seeds.map((s) => ({ model: s.model, six: sixOfSeed(s) })))
        return { p, k: seeds.length, cands: allocate(new Uint8Array(c.data)), gains: allocate(64), rbest: allocate(POINTS * 4),
          count: allocate(16), state: allocate(32) }
      })
      const aroundB = allocate(W * H * 4)
      const uni = pairUniforms(made)
      await sub.group('rbest', per.flatMap((x) => bands(x.k).map(({ band, weight }, bi): Weighted => {
        const u = uni(tau0, x.k, 0, false, band)
        return [(pass) => {
          if (bi === 0) prepareB(pass, u, frames[x.p + 1]!, aroundB)
          dispatch(pass, pipes.rbest, [u, frames[x.p]!, undefined, xs, x.cands, aroundB, undefined, x.gains, x.rbest], 15, Math.ceil((band[1] - band[0]) / 16))
        }, weight + (bi === 0 ? 1 : 0)]
      })), tally)
      // a round: ok at 3 tau, its count, the two order statistics of rbest there by radix select
      const round = async (tau: number, list: typeof per) => {
        for (const x of list) device.queue.writeBuffer(x.count, 0, cleared, 0, 4)
        await sub.group('quantile', list.map((x): Weighted => {
          const u = uni(tau, x.k, 0, false)
          return (pass) => {
            dispatch(pass, pipes.okKeys, [u, undefined, undefined, undefined, undefined, undefined, undefined, x.count, x.rbest, undefined, keys], 15, 34)
            dispatch(pass, pipes.ranks, [undefined, undefined, undefined, undefined, undefined, undefined, undefined, x.count, undefined, undefined, undefined, x.state], 1)
            for (const r of rounds) {
              dispatch(pass, pipes.histogram, [keys, r, hist, x.state], 64, 2)
              dispatch(pass, pipes.choose, [undefined, r, hist, x.state], 2)
            }
          }
        }), tally)
        const raw = new Uint32Array(await sub.readBack(tally, list.flatMap((x): [GPUBuffer, number][] => [[x.gains, 64], [x.count, 16], [x.state, 32]])))
        return list.map((x, i) => {
          const at = i * (16 + 4 + 8)
          const n = raw[at + 16]!
          const fl = (bits: number) => new Float32Array(new Uint32Array([bits]).buffer)[0]!
          return { gain: Math.max(0, ...Array.from(raw.subarray(at + 1, at + x.k))), n, q: n ? quantile(n, fl(raw[at + 20]!), fl(raw[at + 24]!)) : 3 * tau }
        })
      }
      const first = await round(tau0, per)
      if (tapOn()) tapStage('noise.round1', { picks: per.map((x) => x.p), first })
      const moving = per.map((x, i) => moves(first[i]!.gain))
      const taus = [tau0]
      let tau = tau0
      const movers = per.filter((_, i) => moving[i])
      if (movers.length) {
        tau = median(first.filter((_, i) => moving[i]).map((r) => r.q))
        taus.push(tau)
        const second = await round(tau, movers)
        if (tapOn()) tapStage('noise.round2', { tau, picks: movers.map((x) => x.p), second })
        tau = median(second.map((r) => r.q))
        taus.push(tau)
      }
      const moveOf = new Map(may.map((p, i) => [p, moving[i]!]))
      const movesAll = picks.map((p) => moveOf.get(p) ?? false)
      const stepped = starts.filter((q) => (moveOf.get(q) ?? false) !== (picks.includes(q + 1) ? (moveOf.get(q + 1) ?? false) : (moveOf.get(q) ?? false))).length >= 3
      return { tau: Math.max(tau, 0.25 / 255), stepped, picks, moves: movesAll, gains: picks.map((p) => (moveOf.has(p) ? first[may.indexOf(p)]!.gain : undefined)), rounds: taus }
    } finally {
      release()
    }
  }

  /** B of every linked pair at tau (the bound of identity.wgsl), and the points the identity fails at tau: read back
   * once. */
  const bounds = async (frames: GPUBuffer[], linked: [number, number][], tau: number, sub: Submitter, tally: Tally) => {
    const { made, allocate, release } = scratch()
    try {
      const bs = allocate(Math.max(16, 4 * linked.length))
      const fails = allocate(Math.max(16, 4 * linked.length))
      await sub.group('bound', identityJobs(device, pipes.bound, frames, linked, tau, xs, made, bs, fails), tally)
      const words = new Uint32Array(await sub.readBack(tally, [[bs, 4 * linked.length], [fails, 4 * linked.length]]))
      return { bs: [...words.subarray(0, linked.length)], fails: [...words.subarray(linked.length)] }
    } finally {
      release()
    }
  }

  type PassLog = { q: number, pass: number, into: number, cover: [number, number][], keep: number[], prunes: number[][] }
  type Active = {
    q: number, a: number, b: number, k: number, models: Model[], alive: number[], kept: number[], supports: number[],
    indices: Uint32Array, cands: GPUBuffer, energy: GPUBuffer, table: GPUBuffer, sup: GPUBuffer, mask: GPUBuffer, cells?: GPUBuffer, done: boolean,
    final?: Float32Array, log?: PassLog,
  }

  /** tracks._pairs on the pairs that hold a candidate besides the identity (spec 4.8, 4.9), in segments of 64: three
   * passes of energies, cover (on the host, from each pair's table of patterns), decisive and pruning (the host picks
   * the weakest; a pair with one to drop is asked again), and between them the refinements of every chunk of 8.
   * `rounds` refinements, so `rounds` + 1 passes: the reference's 2, or 0 to judge the candidates given as they are (a
   * check fed the reference's own). `debug` gets every pass of a pair (its cover's steps, what the cover kept, the
   * supports of each pruning) and every refinement's union. */
  const pairsPasses = async (frames: GPUBuffer[], seeds: Seed[][], linked: [number, number][], tau: number, keep: boolean, sub: Submitter, tally: Tally, debug?: Record<string, unknown>[], rounds = 2) => {
    const result: (Candidate[] | undefined)[] = linked.map(() => undefined)
    const unions: Record<string, unknown>[] = []
    const cellsOut: GPUBuffer[] = []
    const which = linked.map((_, q) => q).filter((q) => seeds[q] && seeds[q]!.length > 1)
    // a segment holds whole chunks: a chunk's refinement shares one list of points (spec 4.9), and cut in two it makes
    // two unions (shot 6: 4,568 and 50,437 points for the reference's one of 51,816)
    const segments: number[][] = []
    for (const q of which) {
      const last = segments.at(-1)
      if (last && (Math.floor(last.at(-1)! / CHUNK) === Math.floor(q / CHUNK) || last.length + CHUNK <= SEGMENT)) last.push(q)
      else segments.push([q])
    }
    if (!segments.length) return { result, cells: keep ? cellsOut : undefined }
    const aroundB = storage(device, W * H * 4)
    const levels = levelsFor(frames, false)
    // Refinement writes the 13 candidates, never the index lists behind
    // them. Each pass reads only the current prefix of the relevant list.
    const writeIndices = (p: Active, offset: 0 | 16, list: number[]) => {
      if (list.every((k, i) => p.indices[offset + i] === k)) return
      p.indices.set(list, offset)
      device.queue.writeBuffer(p.cands, 13 * 32 + 4 * offset, p.indices, offset, list.length)
    }
    const passBuffers = scratch(), batch = scratch()
    const scale = tau / 2
    const measure = async (live: Active[], it: number) => {
      for (const p of live) {
        writeIndices(p, 16, p.alive)
        if (it) device.queue.writeBuffer(p.table, 0, cleared, 0, 1 << p.alive.length)
      }
      const uni = pairUniforms(passBuffers.made)
      await sub.group('energies', live.flatMap((p) => bands(p.alive.length).map(({ band, weight }, bi): Weighted => {
        const reuse = it > 0 && p.models[p.alive[0]!] === 'identity'
        const direct = reuse && p.alive.length === 2
        const u = uni(tau, p.alive.length, 0, false, band, reuse)
        return [(pass) => {
          if (bi === 0 && !direct) prepareB(pass, u, frames[p.b]!, aroundB)
          // The direct pass already knows the identity. Each lane fits the one motion.
          const span = direct ? 256 : Math.floor(256 / p.alive.length)
          const cells = (band[1] - band[0]) * (W / 8)
          dispatch(pass, direct ? pipes.direct : pipes.energies,
            [u, frames[p.a]!, frames[p.b]!, xs, p.cands, aroundB, p.energy, p.table, p.mask], Math.ceil(cells / span))
        }, weight + (bi === 0 && !direct ? 1 : 0)]
      })), tally)
      let preparedMean = -1
      const decide = async (asking: Active[]) => {
        for (const p of asking) {
          if (keep && it === rounds) p.cells ??= storage(device, p.kept.length * CELLS * 4)
          writeIndices(p, 0, p.kept)
          device.queue.writeBuffer(p.sup, 0, cleared, 0, 16)
        }
        await sub.group('decisive', asking.flatMap((p) => {
          const needPrep = p.b !== preparedMean
          preparedMean = p.b
          return bands(p.kept.length).map(({ band, weight }, bi): Weighted => {
            const u = uni(tau, p.alive.length, p.kept.length, keep && it === rounds, band)
            const prep = bi === 0 && needPrep
            return [(pass) => {
              if (prep) prepareB(pass, u, frames[p.b]!, aroundB, true)
              dispatch(pass, pipes.decisive, [u, undefined, undefined, xs, p.cands, aroundB, p.energy, p.sup, p.mask, p.cells ?? dummy], 60, band[1] - band[0])
            }, weight + (prep ? 1 : 0)]
          })
        }), tally)
      }
      const reads = (asking: Active[]) => asking.flatMap((p): [GPUBuffer, number][] =>
        it === rounds ? [[p.sup, 64], [p.cands, 13 * 32]] : [[p.sup, 64]])
      const stride = 16 + (it === rounds ? 13 * 8 : 0)
      const prune = (p: Active, sups: Uint32Array, start: number) => {
        p.supports = Array.from(sups.subarray(start, start + p.kept.length))
        p.log?.prunes.push(p.supports)
        if (it === rounds) {
          const offset = 4 * (start + 16)
          p.final = new Float32Array(sups.buffer.slice(offset, offset + 13 * 32))
        }
        const w = weakest(p.supports)
        if (w === undefined) return false
        p.kept = p.kept.filter((_, i) => i !== w)
        if (p.kept.length > 1) return true
        p.supports = [p.supports[0]!]
        return false
      }
      // After refinement the cover usually keeps the entire list. Measure
      // that list while the table is still on the device, then check it.
      const early = it > 0 && !tapOn()
      const entries = live.map((p): [GPUBuffer, number] => [p.table, 4 << p.alive.length])
      let tableWords: Map<number, string> | undefined
      if (early) {
        await decide(live)
        entries.push(...reads(live))
      }
      const tables = await sub.readBack(tally, entries)
      let at = 0
      for (const p of live) {
        const table = new Uint32Array(tables, at, 1 << p.alive.length)
        at += 4 << p.alive.length
        if (tapOn()) (tableWords ??= new Map()).set(p.q, h64(table))
        const covered = cover(table, p.alive.length)
        p.kept = covered.keep
        p.log = { q: p.q, pass: it, into: p.alive.length, cover: covered.steps, keep: covered.keep, prunes: [] }
        debug?.push(p.log)
      }
      const first = new Uint32Array(tables)
      let asking = live.filter((p, i) => {
        // Cover returns a sorted subset. Equal lengths prove equal slots.
        if (early && p.kept.length === p.alive.length) return prune(p, first, at / 4 + i * stride)
        // A new comparison replaces the winner but uses the original 26
        // proof bits. Size the final grid for the actual cover.
        p.cells?.destroy()
        p.cells = undefined
        if (p.kept.length > 1) return true
        p.supports = []
        return false
      })
      while (asking.length) {
        await decide(asking)
        const sups = new Uint32Array(await sub.readBack(tally, reads(asking)))
        asking = asking.filter((p, i) => prune(p, sups, i * stride))
      }
      for (const p of live) {
        // the candidates kept are the pair's from now on
        p.alive = p.kept.map((i) => p.alive[i]!)
        p.kept = p.alive.map((_, i) => i)
        if (p.alive.length <= 1) p.done = true
      }
      if (tapOn()) tapStage('pairs.pass', { it, pairs: live.map((p) => ({ log: p.log ?? null, table: tableWords?.get(p.q) ?? null, alive: p.alive })) })
      if (it === rounds) return
      // Make every union before reading the lengths together. Each model
      // and chunk of eight pairs shares its own list of chosen points.
      const calls: { model: 'translation' | 'similarity', members: Active[], lists: ReturnType<typeof al.lists> }[] = []
      for (const model of ['translation', 'similarity'] as const) {
        const chunks = new Map<number, Active[]>()
        for (const p of live.filter((x) => !x.done && x.alive.slice(1).some((k) => x.models[k] === model))) {
          const c = Math.floor(p.q / CHUNK)
          chunks.set(c, [...(chunks.get(c) ?? []), p])
        }
        for (const members of chunks.values()) {
          const lists = al.lists(passBuffers.allocate)
          const bitsOf = (p: Active) => p.alive.reduce((bits, k, i) => (i > 0 && p.models[k] === model ? bits | (1 << i) : bits), 0)
          await sub.group('union', [al.union(members.map((p) => ({ mask: p.mask, bits: bitsOf(p) })), lists.marks, lists.rows, lists.points, lists.header)], tally)
          calls.push({ model, members, lists })
        }
      }
      const heads = calls.length ? new Uint32Array(await sub.readBack(tally, calls.map((c): [GPUBuffer, number] => [c.lists.header, 16]))) : new Uint32Array(0)
      for (const [ci, { model, members, lists }] of calls.entries()) {
        if (debug) unions.push({ first: Math.floor(members[0]!.q / CHUNK) * CHUNK, pass: it, model, union: heads[4 * ci]!, k: heads[4 * ci + 1]! })
        const length = heads[4 * ci + 2]!
        for (const p of members) {
          const jobs = p.alive.map((k, i) => ({ k, i })).filter(({ k, i }) => i > 0 && p.models[k] === model)
          const jobsBuf = passBuffers.allocate(Math.max(16, 32 * jobs.length))
          const whichBuf = passBuffers.allocate(Uint32Array.from(jobs.map(({ k, i }) => k | (i << 16))))
          const [left, right, prep] = levels(p.a, p.b)
          const way = refineWay()
          const { steps, largest } = al.chosen(model, left.half, right.half, lists, jobsBuf, jobs.length, scale, length,
            Math.max(8, Math.floor(0.75 * sub.fits('refine'))), way.pieces ? SMALL : undefined)
          const load = al.loadJobs(p.cands, whichBuf, jobsBuf, jobs.length, p.mask, lists, length)
          const store = al.storeJobs(p.cands, whichBuf, jobsBuf, jobs.length)
          const units: Weighted[] = steps.flatMap((pieces, step) => pieces.map(([job, weight], i): Weighted => [(pass) => {
            if (step === 0 && i === 0) load(pass)
            job(pass)
            if (step === steps.length - 1 && i === pieces.length - 1) store(pass)
          }, weight]))
          await sub.series([['half', prep], ['refine', units, largest > SMALL ? way : undefined]], tally)
        }
      }
      if (tapOn()) {
        const left = live.filter((p) => !p.done)
        const read = await tapRead(device, left.map((p) => p.cands), 13 * 32)
        tapStage('pairs.refine', { it, heads: Array.from(heads), cands: left.map((p, i) => ({ q: p.q, alive: p.alive, f: Array.from(new Float32Array(read[i]!, 0, 13 * 8)) })) })
      }
    }
    try {
      for (const segment of segments) {
        const active: Active[] = segment.map((q) => {
          const list = seeds[q]!
          const c = candsData(list.map((s) => ({ model: s.model, six: sixOfSeed(s) })))
          return {
            q, a: linked[q]![0], b: linked[q]![1], k: list.length, models: list.map((s) => s.model), alive: list.map((_, i) => i), kept: [], supports: [],
            indices: c.u.subarray(104), cands: batch.allocate(new Uint8Array(c.data)), energy: batch.allocate(list.length * CELLS * 4), table: batch.allocate(Math.max(16, 4 << list.length)),
            sup: batch.allocate(64), mask: batch.allocate(POINTS * 4), done: false,
          }
        })
        try {
          for (let it = 0; it <= rounds; it++) {
            const live = active.filter((p) => !p.done)
            if (!live.length) break
            try {
              await measure(live, it)
            } finally {
              al.release()
              passBuffers.release()
            }
          }
          for (const p of active) {
            if (p.alive.length > 1 && p.final) {
              result[p.q] = p.alive.map((k, i): Candidate => {
                const six = Array.from(p.final!.subarray(8 * k, 8 * k + 6)) as Six
                return { model: p.models[k]!, matrix: p.models[k] === 'identity' ? IDENTITY_MATRIX : matrixOf(six), support: p.supports[i]! }
              })
            }
            if (p.cells && result[p.q]) {
              cellsOut[p.q] = p.cells
              p.cells = undefined
            }
          }
        } finally {
          for (const p of active) p.cells?.destroy()
        }
        batch.release()
      }
    } catch (error) {
      batch.release()
      for (const b of cellsOut) b?.destroy()
      throw error
    } finally {
      aroundB.destroy()
    }
    if (debug) debug.push(...unions)
    return { result, cells: keep ? cellsOut : undefined }
  }

  /** The seeds and the reach of a shot that goes on past the seed-free scout. `m4` are the scout's counts of its picks;
   * `free` whether every pick is under MOVES (tau is then 8/3 codes and the shot does not step); `B` the bound's counts
   * when the scout made them (a free shot: at 8/3 codes and the frame count's stride). `closer`: the pairs of an earlier
   * run over the same frames. Then each frame is linked to the next one, and what was at rest is not searched. */
  const run = async (frames: GPUBuffer[], m4: number[], free: boolean, B: number[] | undefined, sub: Submitter, tally: Tally, keep = false, debug?: Record<string, unknown>[], fails?: number[], closer?: Linked[]): Promise<Found> => {
    const n = frames.length
    const pickSeeds = new Map<number, Seed[]>()
    const { picks } = noisePicks(n)
    const nz: Noise = free
      ? { tau: 8 / 3 / 255, stepped: false, picks, moves: picks.map(() => false), gains: picks.map(() => undefined), rounds: [8 / 3 / 255] }
      : await noise(frames, m4, sub, tally, pickSeeds)
    const stride = nz.stepped || closer ? 1 : strideOf(n)
    const linked = Array.from({ length: Math.ceil(n / stride) - 1 }, (_, q): [number, number] => [q * stride, (q + 1) * stride])
    const made0 = free && !closer && B && fails ? { bs: B, fails } : await bounds(frames, linked, nz.tau, sub, tally)
    const bs = made0.bs
    if (tapOn()) tapStage('bounds', { tau: nz.tau, stride, bs, fails: made0.fails })
    const resting = closer && restingIn(closer)
    const skipped = bs.map((c, q) => share(c, POINTS) < LEAST || !!resting?.[q])
    const seeds: (Seed[] | undefined)[] = linked.map(([a], q) => (skipped[q] ? undefined : stride === 1 ? pickSeeds.get(a) : undefined))
    const todo = linked.map((_, q) => q).filter((q) => !skipped[q] && !seeds[q])
    const made = await seedsFor(frames, todo.map((q) => linked[q]!), sub, tally)
    const searched = pickSeeds.size + todo.length
    todo.forEach((q, i) => { seeds[q] = made[i]!.seeds })
    const { result, cells } = await pairsPasses(frames, seeds.map((s) => s ?? []), linked, nz.tau, keep, sub, tally, debug)
    const pairs = linked.map(([a, b], q): Linked => ({
      a, b, skipped: skipped[q]!, B: bs[q]!,
      candidates: result[q] ?? [{ model: 'identity', matrix: IDENTITY_MATRIX, support: POINTS - made0.fails[q]! }],
    }))
    const allows = reachOf(pairs.map((p) => (p.candidates.length > 1 ? Math.max(...p.candidates.slice(1).map((c) => c.support)) : undefined)))
    return { noise: nz, stride, pairs, allows, searched, cells }
  }

  /** Release the search workspace after its last run. Supplied positions and returned cells stay with the caller. */
  const destroy = () => {
    t.destroy()
    al.destroy()
    if (!samples) xs.destroy()
    for (const b of [dummy, keys, hist, ...rounds]) b.destroy()
    for (const level of work) {
      level.half.destroy()
      level.quarter.destroy()
    }
  }
  return { run, seedsFor, noise, bounds, pairsPasses, destroy }
}
