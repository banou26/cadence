import type { Six } from './host.ts'
import type { Job } from './transform.ts'

import { allOf, bind, compute, moduleOf, oncePerDevice, pipeline, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import { lossInvs } from '../loss.ts'
import alignWgsl from '../wgsl/align.wgsl?raw'
import normal from '../wgsl/normal.wgsl?raw'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'

/** A level of a frame: half resolution (540 x 960) or quarter (270 x 480), with its centre and its unit (half its
 * width), the same six numbers serving both (spec 4.0). */
export type Level = 'H' | 'Q'
export const LEVELS = { H: { w: 960, h: 540, s: 480, cx: 479.5, cy: 269.5 }, Q: { w: 480, h: 270, s: 240, cx: 239.5, cy: 134.5 } }
const LANES = 128 * 8
/** At most this many chosen points (spec 4.9: k = max(1, union // 65536) leaves under 131072). */
const CHOSEN = 131072
const PACKED = 8
const SEGMENTS = 16
export const MOST_JOBS = 16
const PIECE = 8   // blocks of jobs a piece while the pace knows nothing
// the least a piece weighs: a few blocks fill too little of a GPU to cost less than this many (the AMD part)
const FLOOR = 16
/** Blocks sent at once where a card is faster in pieces (src/pace.ts fasterOf): the parts of both half lumas under them
 * are 1 to 2 MB, about the cache of the Radeon 890M, which took up to 2.7 times as long over a whole step at once. */
export const SMALL = 32

/** `n` blocks from `first` on, at most `most` at once. */
const cut = (n: number, most: number, first = 0) =>
  Array.from({ length: Math.ceil(n / most) }, (_, i) => ({ first: first + i * most, n: Math.min(most, n - i * most) }))

/** Jobs of a refinement as the card holds them: six numbers, the offset, the job's bit in its pair's decisive mask. */
export const jobData = (jobs: { six: Six, bit?: number }[]) => {
  const data = new Float32Array(8 * jobs.length)
  jobs.forEach(({ six, bit }, i) => data.set([six[0], six[1], six[2], six[3], six[4], six[5], 0, bit ?? 0], 8 * i))
  return data
}
export const sixOfJob = (data: Float32Array, i: number): Six => [data[8 * i]!, data[8 * i + 1]!, data[8 * i + 2]!, data[8 * i + 3]!, data[8 * i + 4]!, data[8 * i + 5]!]

/** align.wgsl's Call as the library writes it: the level, the model, every (0: the chosen list), weighted, the jobs and
 * blocks of the call; s, the centre, f32(1 / s), the zero (the bits of +0: the pinned functions' barrier), the damping
 * and the tiny (harness/kernels.ts writes the same bytes). */
export const callData = (level: Level, model: 'translation' | 'similarity', every: number, weighted: boolean, jobs: number, blocks: number) => {
  const l = LEVELS[level]
  const d = new DataView(new ArrayBuffer(64))
  ;[l.w, l.h, model === 'similarity' ? 1 : 0, every, weighted ? 1 : 0, jobs, blocks, 0].forEach((v, i) => d.setUint32(4 * i, v, true))
  ;[l.s, l.cx, l.cy, f32(1 / l.s), 0, f32(1e-6), f32(1e-12), 0].forEach((v, i) => d.setFloat32(32 + 4 * i, v, true))
  return new Uint8Array(d.buffer)
}
/** align.wgsl's Iter: the loss scale's f32 reciprocal at step `it`, the step, the piece's first block */
export const iterData = (inv: number, it: number, first: number) => {
  const d = new DataView(new ArrayBuffer(16))
  d.setFloat32(0, inv, true)
  d.setUint32(4, it, true)
  d.setUint32(8, first, true)
  return new Uint8Array(d.buffer)
}

// WebGPU aligns dynamic uniform offsets to 256 bytes. A piece binds one
// schedule and selects a 16-byte Iter for each of its ten steps.
const STEP_STRIDE = 256
const STEPS = 10

const code = [arithmetic, normal, alignWgsl].join('\n')
const stepPipe = oncePerDevice(async (device, entryPoint: 'sums' | 'solve') => {
  const module = await moduleOf(device, entryPoint, code)
  const slots = entryPoint === 'solve' ? [0, 1, 6, 7] : [0, 1, 2, 3, 5, 6, 7, 8]
  const entries = slots.map((binding) => {
    const type: GPUBufferBindingType = binding < 2 ? 'uniform' : binding === 6 || binding === 7 ? 'storage' : 'read-only-storage'
    return { binding, visibility: 4, buffer: { type, hasDynamicOffset: binding === 1, minBindingSize: binding === 1 ? 16 : 0 } }
  })
  const group = device.createBindGroupLayout({ entries })
  const layout = device.createPipelineLayout({ bindGroupLayouts: [group] })
  return compute(device, { label: entryPoint, layout, compute: { module, entryPoint } })
})

/** What `alignOn` runs, asked for at once. A caller can wait for them with its own. */
export const alignPipes = oncePerDevice((device) => {
  const make = (entry: string) => pipeline(device, entry, code, {}, entry)
  return allOf({
    sums: stepPipe(device, 'sums'), solve: stepPipe(device, 'solve'), clearUnion: make('clearUnion'), uniteJobs: make('uniteJobs'),
    rowCounts: make('rowCounts'), scan: make('scan'), listRows: make('listRows'), load: make('load'), store: make('store'),
  })
})

/** tracks._align on the card (spec 4.5): ten steps, each a sums pass and a solve pass, one job of the pace a step. */
export const alignOn = async (device: GPUDevice) => {
  const pipes = await alignPipes(device)
  const partial = storage(device, MOST_JOBS * (CHOSEN / LANES) * 20 * 4)
  const none = storage(device, 16)
  const dispatch = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, resources: (GPUBuffer | undefined)[], x: number, y = 1) => {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, resources))
    pass.dispatchWorkgroups(x, y)
  }
  const made: GPUBuffer[] = []
  const keep = (b: GPUBuffer) => (made.push(b), b)
  const calls = new Map<string, GPUBuffer>()
  const steps = new Map<string, GPUBufferBinding>()
  const unionBits = new Map<number, GPUBuffer>()
  const callUniform = (level: Level, model: 'translation' | 'similarity', every: number, weighted: boolean, jobs: number, blocks: number) => {
    const key = [level, model, every, weighted, jobs, blocks].join()
    const cached = calls.get(key)
    if (cached) return cached
    const u = keep(uniform(device, callData(level, model, every, weighted, jobs, blocks)))
    calls.set(key, u)
    return u
  }
  const iterations = (scale: number, first = 0) => {
    const key = scale + ',' + first
    const cached = steps.get(key)
    if (cached) return cached
    // (pin1) 8 ** (1 - it / 9) baked (src/baked.ts STEPS_8 of 10 steps): a fractional power is approximated
    const data = new Uint8Array(STEPS * STEP_STRIDE)
    lossInvs(scale, STEPS).forEach((inv, it) => data.set(iterData(inv, it, first), it * STEP_STRIDE))
    const slot = { buffer: keep(uniform(device, data)), size: 16 }
    steps.set(key, slot)
    return slot
  }
  const step = (pipe: GPUComputePipeline, u: GPUBuffer, scale: number, first: number, maps: (GPUBuffer | undefined)[], x: number, y: number) => {
    const group = bind(device, pipe, [u, iterations(scale, first), ...maps])
    return (pass: GPUComputePassEncoder, i: number) => {
      pass.setPipeline(pipe)
      pass.setBindGroup(0, group, [i * STEP_STRIDE])
      pass.dispatchWorkgroups(x, y)
    }
  }
  const solve = (u: GPUBuffer, scale: number, jobs: GPUBuffer, count: number) =>
    step(pipes.solve, u, scale, 0, [undefined, undefined, undefined, undefined, jobs, partial], count, 1)

  /** Ten steps on every `every`-th point of the level (the zoom: weight 1 everywhere), jobs in `jobs`, the sums of at most
   * `most` blocks at once. */
  const everywhere = (level: Level, a: GPUBuffer, b: GPUBuffer, jobs: GPUBuffer, count: number, every: number, scale: number, most?: number): Job[] => {
    const l = LEVELS[level]
    const blocks = Math.ceil(Math.ceil(l.w * l.h / every) / LANES)
    const u = callUniform(level, 'similarity', every, false, count, blocks)
    const parts = cut(blocks, most ?? blocks).map((p) =>
      step(pipes.sums, u, scale, p.first, [a, b, undefined, none, jobs, partial, none], p.n, count))
    const finish = solve(u, scale, jobs, count)
    return Array.from({ length: STEPS }, (_, i): Job => (pass) => {
      for (const part of parts) part(pass, i)
      finish(pass, i)
    })
  }

  /** The same storage holds the packed union, then one index and weight mask per chosen point. */
  const lists = (allocate = (bytes: number) => storage(device, bytes)) => ({
    marks: allocate(CHOSEN * 4), rows: allocate((2 + SEGMENTS) * LEVELS.H.h * 4),
    points: allocate(CHOSEN * 4), header: allocate(16),
  })
  type List = ReturnType<typeof lists>

  /** Ten steps on a chosen list with the weights prepared by loadJobs for this pair.
   * A step is cut into pieces of at most PIECE blocks of 1024 points (a job each, weighing
   * the points of its blocks times jobs, so that a short piece at a list's end founds no low cost), the solve with the
   * last: one step of 12 jobs over 131,071 points went out as one job of 217 ms on the AMD part. Each piece sends the
   * sums of at most `most` blocks at once. `largest`: the blocks of its largest piece. */
  const chosen = (model: 'translation' | 'similarity', a: GPUBuffer, b: GPUBuffer, list: List, jobs: GPUBuffer,
    count: number, scale: number, length: number, units = PIECE, most?: number) => {
    // the partial sums of the blocks used only: the solve adds `blocks` of them, in order
    const used = Math.max(1, Math.ceil(length / LANES))
    const u = callUniform('H', model, 0, true, count, used)
    // `units` blocks of jobs a piece at most (the pace's fit; one block of 12 jobs is 12 of them), never under one block
    const size = Math.max(1, Math.floor(units / count))
    const pieces = cut(used, size).map((p) => ({ ...p, parts: cut(p.n, most ?? p.n, p.first).map((x) =>
      step(pipes.sums, u, scale, x.first, [a, b, undefined, list.marks, jobs, partial, list.header], x.n, count)) }))
    const finish = solve(u, scale, jobs, count)
    const steps = Array.from({ length: STEPS }, (_, it) => pieces.map((p, i): [Job, number] => [(pass) => {
      for (const part of p.parts) part(pass, it)
      if (i === pieces.length - 1) finish(pass, it)
    }, Math.max(FLOOR, Math.min(p.n * LANES, length - p.first * LANES) / LANES * count)]))
    return { steps, largest: pieces[0]!.n }
  }

  /** The chosen list of a call: the union of the jobs' grown decisive points over the pairs of a chunk (`masks` and the
   * bits of the call's jobs in each), every k-th of it. One job. */
  const union = (masks: { mask: GPUBuffer, bits: number }[], marks: GPUBuffer, rows: GPUBuffer, points: GPUBuffer, header: GPUBuffer): Job => {
    const u = callUniform('H', 'translation', 0, true, 0, 0)
    const unites = masks.map(({ bits }) => {
      if (!unionBits.has(bits)) unionBits.set(bits, keep(uniform(device, new Uint32Array([bits, 0, 0, 0]))))
      return unionBits.get(bits)!
    })
    const across = Math.ceil(LEVELS.H.w / PACKED / 16), down = Math.ceil(LEVELS.H.h / 16)
    const groups = Math.ceil(LEVELS.H.h * SEGMENTS / 64)
    return (pass) => {
      dispatch(pass, pipes.clearUnion, [u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, marks], across, down)
      masks.forEach(({ mask }, i) => dispatch(pass, pipes.uniteJobs, [u, undefined, undefined, undefined, undefined, mask, undefined, undefined, undefined, unites[i], marks], across, down))
      dispatch(pass, pipes.rowCounts, [u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, marks, rows], groups)
      dispatch(pass, pipes.scan, [u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, rows, undefined, header], 1)
      dispatch(pass, pipes.listRows, [u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, marks, rows, points, header], groups)
    }
  }

  /** Load the pair's candidates and its own weights at every point in the shared list, including zero weights. */
  const loadJobs = (cands: GPUBuffer, which: GPUBuffer, jobs: GPUBuffer, count: number, mask: GPUBuffer, list: List, length: number): Job => {
    const u = callUniform('H', 'translation', 0, true, count, 0)
    return (pass) => dispatch(pass, pipes.load, [
      u, undefined, undefined, undefined, list.points, mask, jobs, undefined, list.header, undefined, list.marks,
      undefined, undefined, undefined, cands, which,
    ], Math.ceil(Math.max(count, length) / 64))
  }
  const storeJobs = (cands: GPUBuffer, which: GPUBuffer, jobs: GPUBuffer, count: number): Job => {
    const u = callUniform('H', 'translation', 0, true, count, 0)
    return (pass) => dispatch(pass, pipes.store, [u, undefined, undefined, undefined, undefined, undefined, jobs, undefined, undefined, undefined, undefined, undefined, undefined, undefined, cands, which], Math.ceil(count / 64))
  }

  /** Frees the uniforms made since the last call. */
  const release = () => {
    calls.clear()
    steps.clear()
    unionBits.clear()
    for (const b of made.splice(0)) b.destroy()
  }

  /** Retire the alignment workspace after the last batch. */
  const destroy = () => {
    release()
    partial.destroy()
    none.destroy()
  }
  return { everywhere, chosen, union, lists, loadJobs, storeJobs, release, destroy }
}
