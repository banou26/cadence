/** The order of the modes on the card (src/wgsl/evidence.wgsl; analysis1 spec 2.4, 2.5, slice 5; order1): tau
 * (layers.noise: eight pairs' differences, every 7th inside, their exact 30th percentiles) and each
 * sampled frame's `front` count (layers.evidence against its two neighbours). One read-back per sampling batch
 * and one for tau. The host decides what the reference decides in doubles
 * (src/gate/order.ts); the card's passes cover a band of rows whose height follows its kind's measured time (start
 * small: 64 rows), every band its own pass, timed on every card; the bands ride in submits as src/gate/submits.ts plans
 * them (one a submit on a card that may not pack, where a few of these share a wait). */

import type { Gpu, Pace } from '../device.ts'
import type { Matrix } from '../record/track.ts'
import type { Repair } from '../source/host.ts'
import type { At, Band, Packer } from './submits.ts'
import type { FrontSample, Look } from './order.ts'

import { mapAsync, onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { allOf, bind, eachOf, pipeline, storage, uniform } from '../device.ts'
import { H, SUPPORT, unnormalized, W } from '../host.ts'
import { GAIN, repairMatrix, scale16Of, UNIT } from '../source/host.ts'
import { SERIES } from '../link/measure.ts'
import { axisOf, IDENTITY, isTranslation, normalized, taps } from '../record/track.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import colourBuffer from '../wgsl/colour-buffer.wgsl?raw'
import evidenceWgsl from '../wgsl/evidence.wgsl?raw'
import graphicWgsl from '../wgsl/graphic.wgsl?raw'
import holdsWgsl from '../wgsl/holds.wgsl?raw'
import ranges from '../wgsl/ranges.wgsl?raw'
import selectWgsl from '../wgsl/select.wgsl?raw'
import shift from '../wgsl/shift.wgsl?raw'
import stillRgb from '../wgsl/still-rgb.wgsl?raw'
import { CH, CW, finished, frontOf, GRID, kth, lastingOf, longOf, meanOf, noiseOf, OFF, rankOf, SAMPLE } from './order.ts'
import { AIM, CAP, learn, nextSubmit, packerFor, tell, wholeOf } from './submits.ts'
import { kindsText, tapOn, tapSubmit } from '../stages.ts'

const comparison = [arithmetic, ranges, evidenceWgsl].join('\n')
/** Colour checks read packed buffers during the motion comparison. */
export const evidenceShader = comparison + '\n' + colourBuffer
/** The stationary proof reads the same samples from the renderer's texture. */
export const holdsShader = [comparison, shift, holdsWgsl].join('\n')

/** every 7th of a frame's pixels at most: tau's list a pair */
const LIST = Math.ceil((W * H) / 7)

/** A missing, empty or incomplete noise measurement cannot support a conversion. */
export const NO_NOISE = new Error('Incomplete RGB noise measurement.')

/** Decline a shot if a neighbour's lighting grid could not be verified. */
export const NO_GRID = new Error('Incomplete RGB lighting grid.')

const selected = (data: ArrayBuffer, pairs: number, motion: boolean) => {
  if (data.byteLength !== pairs * 16 + (motion ? 4 : 0)) throw NO_NOISE
  const words = new Uint32Array(data), values = new Float32Array(data)
  return Array.from({ length: pairs }, (_, i) => {
    const at = 4 * i
    const rank = words[at + 1]!, population = words[at + 2]!, progress = words[at + 3]!
    const inside = progress & 0xffffff, count = Math.ceil(inside / 7), k = rankOf(count)
    // Equal keys form a run of population values, starting rank places before k. Both ends must fit.
    if ((progress >>> 24) !== 4 || !inside || inside > W * H || words[at]! >= 0x7f800000 ||
      rank >= population || rank >= k || population - rank > count - k + 1) throw NO_NOISE
    return { inside, count, k, low: values[at]! }
  })
}

/** The blocks of 16 x 16 given, a bit each, row by row, and the eight about each. */
export const around = (blocks: Uint32Array) => {
  const wide = W / 16, high = Math.ceil(H / 16), near = new Uint32Array(256)
  for (let y = 0; y < high; y++) for (let x = 0; x < wide; x++) {
    const at = y * wide + x
    if (!(blocks[at >> 5]! >>> (at & 31) & 1)) continue
    for (let j = Math.max(0, y - 1); j <= Math.min(high - 1, y + 1); j++) {
      for (let i = Math.max(0, x - 1); i <= Math.min(wide - 1, x + 1); i++) near[(j * wide + i) >> 5]! |= 1 << ((j * wide + i) & 31)
    }
  }
  return near
}

/** Whether a matrix's grid positions are separable: its entries 1, 3, 6, 7 exactly 0 (geometry.grid then adds 0). */
export const separable = (m: Matrix) => m[1] === 0 && m[3] === 0 && m[6] === 0 && m[7] === 0

/** Word counts for a motion header and its optional three samples and inside flag per column and row. */
export const MOTION_WORDS = 32
export const POSITION_WORDS = 4 * (W + H)

// Round each translated matrix offset before adding the scaled coordinate.
// Adding a quarter pixel after division can change the final float32.
const axisBlock = (out: Float32Array, at: number, inside: number, size: number, scale: number, shift: number, z: number) => {
  const low = shift - 0.25 * z, high = shift + 0.25 * z
  const translation = scale === 1 && z === 1
  for (let j = 0; j < size; j++) {
    const x = scale * j
    const s = translation ? j + shift : (x + shift) / z
    out[at + j] = unnormalized(translation ? j + low : (x + low) / z, size)
    out[at + size + j] = unnormalized(s, size)
    out[at + 2 * size + j] = unnormalized(translation ? j + high : (x + high) / z, size)
    out[inside + j] = s >= -0.5 && s <= size - 0.5 ? 1 : 0
  }
}

// A graphic reads the centre and inside flags at their usual positions.
const centreBlock: typeof axisBlock = (out, at, inside, size, scale, shift, z) => {
  for (let j = 0; j < size; j++) {
    const s = (scale * j + shift) / z
    out[at + size + j] = unnormalized(s, size)
    out[inside + j] = s >= -0.5 && s <= size - 0.5 ? 1 : 0
  }
}

const writeMotion = (f: Float32Array, u: Uint32Array, at: number, m: Matrix) => {
  const r = normalized(m)
  const ax = axisOf(r[2]!), ay = axisOf(r[5]!)
  u[at] = isTranslation(r) ? 0 : 1
  u[at + 1] = ay.whole ? 1 : 0
  u[at + 2] = ax.whole ? 1 : 0
  u[at + 3] = ay.base
  u[at + 4] = ax.base
  if (!ay.whole) f.set(taps(ay.frac), at + 5)
  if (!ax.whole) f.set(taps(ax.frac), at + 13)
  f.set([r[0]! - 1, r[1]!, r[2]!, r[3]!, r[4]! - 1, r[5]!, r[6]!, r[7]!], at + 21)
}

/** Write one move into a zeroed plan through two views of the same words.
 * Return the next free position block. Only separable moves consume one.
 * For a graphic, leave the unused quarter-pixel positions at zero. */
export const writeRecord = (f: Float32Array, u: Uint32Array, at: number, block: number, offset: number, m: Matrix, centreOnly = false) => {
  writeMotion(f, u, at, m)
  if (!separable(m)) {
    u[at + 30] = 1
    return block
  }
  u[at + 29] = offset + block
  const axis = centreOnly ? centreBlock : axisBlock
  axis(f, block, block + 3 * W + 3 * H, W, m[0]!, m[2]!, m[8]!)
  axis(f, block + 3 * W, block + 4 * W + 3 * H, H, m[4]!, m[5]!, m[8]!)
  return block + POSITION_WORDS
}

const completeMatrix = (m: Matrix) => {
  if (m.length !== 9) return false
  for (let i = 0; i < 9; i++) if (!Number.isFinite(m[i])) return false
  return true
}

/** The moves of a call laid out in one buffer: records first, then the position blocks. */
const planOf = (moves: Matrix[], kind?: 'fronts' | 'graphic', direct?: ReturnType<typeof noiseRect>[]) => {
  let block = MOTION_WORDS * moves.length
  // At most 32 transforms. Only equal doubles, including the signs of zeros, share a position block.
  const source = kind === 'fronts' ? moves.map((m, k) => {
    if (!completeMatrix(m)) return k
    for (let i = 0; i < k; i++) if (moves[i]!.length === 9 && m.every((x, j) => Object.is(x, moves[i]![j]))) return i
    return k
  }) : undefined
  const blocks = moves.filter((m, k) => !direct?.[k] && (!source || source[k] === k) && separable(m)).length
  const out = new Float32Array(block + blocks * POSITION_WORDS)
  const words = new Uint32Array(out.buffer)
  for (let k = 0; k < moves.length; k++) {
    const at = MOTION_WORDS * k
    if (direct?.[k]) writeMotion(out, words, at, moves[k]!)
    else if (source && source[k] !== k) {
      const first = MOTION_WORDS * source[k]!
      words.copyWithin(at, first, first + MOTION_WORDS)
    } else block = writeRecord(out, words, at, block, 0, moves[k]!, kind === 'graphic')
  }
  return out
}

// Search in increasing source order, but evaluate the original double expression at each destination index.
const noiseSpan = (size: number, scale: number, shift: number, z: number) => {
  const reverse = (scale < 0) !== (z < 0)
  const edge = (end: boolean) => {
    let lo = 0, hi = size
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      const j = reverse ? size - 1 - mid : mid
      const s = (scale * j + shift) / z
      if (end ? s <= size - 0.5 : s < -0.5) lo = mid + 1
      else hi = mid
    }
    return lo
  }
  const a = edge(false), b = edge(true)
  return [reverse ? size - b : a, b - a] as const
}

const noiseRect = (m: Matrix) => {
  const z = m[8]!
  if (!separable(m) || !m[0] || !m[4] || !z || !completeMatrix(m)) return
  if (!m.every((v) => Number.isFinite(Math.fround(v / z)))) return
  const [x0, width] = noiseSpan(W, m[0]!, m[2]!, z)
  const [y0, height] = noiseSpan(H, m[4]!, m[5]!, z)
  if (width && height) return { x0, y0, width, height }
}

type Kind = 'warpRows' | 'warpColumns' | 'noiseDiff' | 'noiseSample' | 'lightDiff' | 'cellMedians' | 'holdsGrid' | 'pairBits' | 'frontCounts' | 'scan' | 'noiseSelect' | 'stillCounts' | 'motionRows' | 'markGraphic' | 'countGraphic'
/** A unit of card work: its kind, how many rows (cell rows for the medians) it spans, and how it is encoded for a band. */
type Unit = { kind: Kind, rows: number, encode: (pass: GPUComputePassEncoder, y0: number, rows: number) => void }

/** A frame for the card: the reference's uint16 RGB (H x W x 3) as two words a pixel. */
export const frameWords = (u16: Uint16Array) => {
  const out = new Uint32Array(2 * W * H)
  for (let i = 0; i < W * H; i++) {
    out[2 * i] = u16[3 * i]! | (u16[3 * i + 1]! << 16)
    out[2 * i + 1] = u16[3 * i + 2]!
  }
  return out
}

/** (wire2) The table of the tab's own frames (evidence.wgsl TAB): a byte's c / 255, the repair's rows and offsets
 * (src/source/host.ts repairMatrix, as the renderer reads the tab's frames), the gain. */
export const tabTable = (repair: Repair) => {
  const { m, o } = repairMatrix(repair)
  return Float32Array.from([...UNIT, ...m.flat(), ...o, GAIN])
}

const PASSES = ['warpRows', 'warpColumns', 'noiseDiff', 'noiseSample', 'rowCounts', 'rowScan', 'scanRows', 'listRows', 'lightDiff', 'cellMedians', 'pairBits', 'frontCounts'] as const

/** What `orderOn` runs over frames of the reference (`unit16` the scale of their codes) or, without one, of the tab. A caller
 * can ask for it ahead of the first shot that needs it. */
export const orderPipes = (device: GPUDevice, unit16?: number) => {
  const code = evidenceShader, select = arithmetic + '\n' + selectWgsl, graphic = code + '\n' + graphicWgsl
  const make = (entry: string, source: string, constants: Record<string, number> = unit16 === undefined ? { TAB: 1 } : { UNIT16: unit16 }) =>
    pipeline(device, `evidence ${entry}`, source, constants, entry)
  return allOf({
    passes: eachOf(PASSES, (e) => make(e, code)),
    noiseRanks: make('noiseRanks', code, {}), histogram: make('histogram', select, {}), choose: make('choose', select, {}),
    holdsGrid: make('holdsGrid', holdsShader, { HOLDS: 0, TAG: 0 }),
    stillCounts: make('stillCounts', code + '\n' + stillRgb),
    markGraphic: make('markGraphic', graphic), countGraphic: make('countGraphic', graphic),
  })
}

/** The order's card over frames of the reference (`table` its to_float of the 65,536 codes, frames as `frameWords`
 * makes them) or, `tab`, of the tab's own RGBA bytes (`table` from `tabTable`). */
/** (wire3, cut 3) `perRow`: the slowest ms a row of each kind measured, kept by the caller across shots (else each
 * shot learns it again from bands of FIRST rows, a submit each). (speed-ev) `packer`: how much this card packs
 * (src/gate/submits.ts `packerFor`), kept by the caller across shots likewise (else each shot's first bands go alone).
 * `hostNoise` retains the full readback and CPU selection for comparisons on the same device.
 * `hostGrid` finishes lighting on the host for comparison. `readGrids` includes the device grids with the results.
 * `stats`: `submits` every submit (each paced, `paced`); `reads` the calls' read-backs (one a call, riding
 * in its last submit where the card has timestamps, else a submit of their own); `timed` the submits measured (all but
 * the reads' own); `bands` the passes; `gpuMs` and `longestGpu` the submits' card time (the GPU's clock from a submit's
 * first pass to its last's end, else the wall from submit to work done), summed and the longest; `long` the submits
 * over twice the aim (the stop rule of the packing's timing run); `longestOf` a kind's longest band; `perRow` its slowest ms a row; `over` the packs that ran over their estimate; `waitMs` the walls from
 * submit to the data mapped (one for the submits that share a wait, with any hold of the pace between them); `readBytes` the bytes mapped. */
export const orderOn = async (g: Gpu, table: Float32Array, opt: {
  tab?: boolean, pace?: Pace, perRow?: Record<string, number>, packer?: Packer, hostNoise?: boolean, hostGrid?: boolean, readGrids?: boolean
  /** For live playback, also test stationary detail that repeats at the exact camera step. */
  periodic?: 'plain' | 'filtered'
  /** Consume the number of preceding conversions sharing this call's first timestamp read. */
  takeUploads?: () => number
} = {}) => {
  const { device } = g
  const pipes = await orderPipes(device, opt.tab ? undefined : scale16Of(table))
  const diagnostic = opt.hostNoise || opt.hostGrid || opt.readGrids
  const tableBuf = storage(device, table)
  const tmp = storage(device, W * H * 16)
  const warped = storage(device, 2 * W * H * 16)
  const diff = storage(device, W * H * 16)
  const masks = storage(device, 2 * W * H * 4)
  const rows = storage(device, (2 * H * 16 + 2 * H + 16) * 4)
  const stats = { reads: 0, submits: 0, paced: 0, waitMs: 0, readBytes: 0, timed: 0, longestGpu: 0, gpuMs: 0, longestOf: {} as Record<string, number>, perRow: opt.perRow ?? {} as Record<string, number>, wall: 0, bands: 0, over: 0, long: 0 }
  const packer = opt.packer ?? packerFor()
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 * CAP }) : undefined
  const resolved = query && device.createBuffer({ size: 16 * CAP, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })

  const values = new Float32Array(16)
  const fields = new Uint32Array(values.buffer)
  const uniforms: GPUBuffer[] | undefined = query && !diagnostic ? [] : undefined
  let entry = 0
  /** a dispatch's uniform (U of evidence.wgsl) */
  const params = (made: GPUBuffer[], p: Partial<Record<'thr' | 'y0' | 'rows' | 'slot' | 'back' | 'front' | 'side' | 'at' | 'move' | 'grid' | 'marked', number>>) => {
    const thr = p.thr ?? 0
    values[0] = thr
    values[1] = 2 * thr
    values[2] = 4 * thr
    values[3] = OFF
    fields[5] = p.y0 ?? 0
    fields[6] = p.rows ?? H
    fields[7] = p.slot ?? 0
    fields[8] = p.back ?? 0
    fields[9] = p.front ?? 0
    fields[10] = p.side ?? 0
    fields[11] = p.at ?? 0
    fields[12] = p.move ?? 0
    fields[13] = p.grid ?? 0
    fields[14] = p.marked ?? 0
    const buffers = uniforms ?? made
    const i = uniforms ? entry++ : buffers.length
    const b = buffers[i] ??= device.createBuffer({ size: fields.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    try {
      device.queue.writeBuffer(b, 0, fields)
      return b
    } catch (error) {
      if (uniforms) {
        b.destroy()
        uniforms.splice(i, 1)
      }
      throw error
    }
  }
  const run = (pass: GPUComputePassEncoder, e: typeof PASSES[number], res: (GPUBuffer | undefined)[], x: number, y = 1) => {
    pass.setPipeline(pipes.passes[e])
    pass.setBindGroup(0, bind(device, pipes.passes[e], res))
    pass.dispatchWorkgroups(x, y)
  }

  const paced = async () => {
    if (opt.pace) {
      stats.paced++
      const w = opt.pace()
      if (w) await w
    }
  }

  /** Units in order, every band of rows its own pass timed (the GPU's clock where the adapter has timestamps, else the
   * wall from its submit to its work done), its height from its kind's slowest measured ms a row (wire2: on every card,
   * never by the power asked for), in submits as src/gate/submits.ts plans them; then `reads` copied and read back
   * once: in the last submit where the card has timestamps, else in a submit of their own. */
  const runUnits = async (units: Unit[], reads: [GPUBuffer, number][]) => {
    // each kind's slowest whole unit on the card's clock, which the packs are estimated by (never told without timestamps)
    const whole = wholeOf(packer.units)
    const total = reads.reduce((s, [, n]) => s + n, 0)
    // Submits that leave before one wait: every band its own pass and pair of stamps, all the stamps in one staging, and
    // after them, with `ride`, the reads copied behind the last band. Without timestamps a band is measured by the wait
    // for its work, and the reads come as a submit without bands.
    const send = async (submits: { bands: Band[], n: number, sum: number }[], ride: boolean) => {
      const stampBytes = query ? 16 * submits.reduce((s, { bands }) => s + bands.length, 0) : 0
      const bytes = stampBytes + (ride ? total : 0)
      let staging: GPUBuffer | undefined
      let w0 = 0, off = 0
      try {
        for (const [i, { bands, n }] of submits.entries()) {
          if (bytes) await paced()
          const enc = device.createCommandEncoder()
          // With timestamps there is no wait between writing these slots and submitting their consumer.
          entry = 0
          bands.forEach((b, j) => {
            const pass = enc.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: 2 * j, endOfPassWriteIndex: 2 * j + 1 } } : undefined)
            units[b.unit]!.encode(pass, b.y0, b.rows)
            pass.end()
          })
          // a band measured by its wait is paced once it is encoded: only its submit follows
          if (!bytes) await paced()
          if (query) enc.resolveQuerySet(query, 0, 2 * n, resolved!, 0)
          if (bytes) staging ??= device.createBuffer({ size: Math.max(16, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
          if (query) { enc.copyBufferToBuffer(resolved!, 0, staging!, off, 16 * n); off += 16 * n }
          if (ride && i === submits.length - 1) for (const [b, k] of reads) { enc.copyBufferToBuffer(b, 0, staging!, off, k); off += k }
          if (!i) w0 = performance.now()
          device.queue.submit([enc.finish()])
          stats.submits++
        }
        await (staging ? mapAsync(staging, device.queue, GPUMapMode.READ) : onSubmittedWorkDone(device.queue))
        const wall = performance.now() - w0
        stats.waitMs += wall
        stats.readBytes += bytes
        const mapped = staging?.getMappedRange()
        const t = new BigUint64Array(mapped?.slice(0, stampBytes) ?? new ArrayBuffer(0))
        const data = ride ? mapped!.slice(stampBytes, bytes) : undefined
        staging?.unmap()
        const between = (a: number, b: number) => (t[b]! >= t[a]! ? Number(t[b]! - t[a]!) / 1e6 : undefined)
        let at = 0
        const times: number[] = []
        for (const [i, { bands, n, sum }] of submits.entries()) {
          const first = at, last = at + 2 * n - 1
          at += 2 * n
          const readBytes = (query ? 16 * n : 0) + (ride && i === submits.length - 1 ? total : 0)
          if (!n) {
            if (tapOn()) tapSubmit({ where: 'evidence', kind: 'reads', size: { readBytes }, ms: wall, clock: 'wall' })
            continue
          }
          // The wall of several submits times none of their bands: one without a reading keeps its kind's price.
          const ms = bands.map((b, j) => between(first + 2 * j, first + 2 * j + 1) ??
            (submits.length > 1 ? stats.perRow[units[b.unit]!.kind]! * b.rows : wall))
          const took = n > 1 ? between(first, last) ?? wall : ms[0]!
          times.push(took)
          stats.timed++
          stats.bands += n
          stats.gpuMs += took
          stats.longestGpu = Math.max(stats.longestGpu, took)
          if (took > 2 * AIM) stats.long++
          bands.forEach((b, j) => { const k = units[b.unit]!.kind; stats.longestOf[k] = Math.max(stats.longestOf[k] ?? 0, ms[j]!) })
          if (n > 1 && took > sum) stats.over++
          learn(stats.perRow, units, bands, ms)
          if (query) {
            whole(units, bands, ms, between(first, first + 1) !== undefined)
            // Only the first submit left an idle queue. What a lone band reads behind others does not say that the card may pack.
            if (!i || n > 1) tell(packer, units, bands, ms, took, sum)
          }
          if (tapOn()) {
            tapSubmit({
              where: 'evidence', kind: kindsText(bands.map((b) => units[b.unit]!.kind)), est: sum,
              size: { bands: n, rows: bands.reduce((s, b) => s + b.rows, 0), y0: bands[0]!.y0, readBytes }, ms: took, clock: between(first, last) !== undefined ? 'gpu' : 'wall',
            })
          }
        }
        if (query) packer.flight.landed(submits, times)
        return data
      } finally {
        staging?.destroy()
      }
    }
    let at: At = { unit: 0, y0: 0 }
    let uploads = query ? opt.takeUploads?.() ?? 0 : 0
    let rode: ArrayBuffer | undefined
    while (at.unit < units.length) {
      // a card without timestamps never packs: its measure is the wall of a submit, which a pack would blur
      const room = query ? packer.room() : 0
      const submits = [nextSubmit(units, stats.perRow, at, room, packer.units)]
      while (query && uploads + submits.length < SERIES && !submits.at(-1)!.last) {
        const s = nextSubmit(units, stats.perRow, submits.at(-1)!.next, room, packer.units)
        if (!packer.flight.fits(submits, s)) break
        submits.push(s)
      }
      const { next, last } = submits.at(-1)!
      at = next
      rode = await send(submits, !!query && last)
      uploads = 0
    }
    if (!total) return new ArrayBuffer(0)
    stats.reads++
    return rode ?? (await send([{ bands: [], n: 0, sum: 0 }], true))!
  }

  const execute = async (units: Unit[], made: GPUBuffer[], reads: [GPUBuffer, number][]) => {
    try {
      return await runUnits(units, reads)
    } finally {
      for (const b of made) b.destroy()
    }
  }

  const band = (rows: number) => Math.ceil(rows / 16)
  // Lighting can read a whole-pixel shift from the neighbour directly.
  // The full noise scan needs its warped image in slot zero.
  const warpUnits = (made: GPUBuffer[], plan: GPUBuffer, c: GPUBuffer, o: number, m: Matrix, slot?: number): Unit[] => {
    const r = normalized(m)
    const general = !isTranslation(r)
    if (slot !== undefined && !general && axisOf(r[2]!).whole && axisOf(r[5]!).whole) return []
    const rowsU: Unit = { kind: 'warpRows', rows: H, encode: (p, y0, n) => run(p, 'warpRows', [params(made, { y0, rows: n, move: o, slot }), tableBuf, undefined, c, plan, tmp, warped], W / 16, band(n)) }
    if (general) return [rowsU]
    return [rowsU, { kind: 'warpColumns', rows: H, encode: (p, y0, n) => run(p, 'warpColumns', [params(made, { y0, rows: n, move: o, slot }), undefined, undefined, undefined, plan, tmp, warped], W / 16, band(n)) }]
  }

  // Short and full comparisons have separate timing histories. Either
  // can be split into bands, always in full-picture coordinates.
  const stillUnit = (made: GPUBuffer[], frame: (q: number) => GPUBuffer, n: number, plan: GPUBuffer,
    counts: GPUBuffer, slot: number, thr: number, height = H): Unit => ({
    kind: height === H ? 'stillCounts' : 'motionRows', rows: height, encode: (p, start, rows) => {
      const u = params(made, { thr, y0: (H - height) / 2 + start, rows, slot })
      const pipe = pipes.stillCounts
      p.setPipeline(pipe)
      p.setBindGroup(0, bind(device, pipe, [u, tableBuf, frame(n), frame(n + 1), plan, undefined, undefined, undefined, undefined, undefined, undefined, counts]))
      p.dispatchWorkgroups(W / 16, band(rows))
    },
  })

  /** The RGB pixels that fail the interval test under the identity, one count per pair. */
  const outside = async (frame: (q: number) => GPUBuffer, pairs: number[], thr: number) => {
    if (!pairs.length) return []
    const plan = storage(device, planOf([IDENTITY]))
    const counts = storage(device, pairs.length * 4)
    const made = [plan, counts]
    const units = pairs.map((n, slot) => stillUnit(made, frame, n, plan, counts, slot, thr))
    return [...new Uint32Array(await execute(units, made, [[counts, pairs.length * 4]]))]
  }

  const withBuffers = async <T>(work: (made: GPUBuffer[], keep: (b: GPUBuffer) => GPUBuffer) => Promise<T>) => {
    const made: GPUBuffer[] = []
    try {
      return await work(made, (b) => { made.push(b); return b })
    } finally {
      for (const b of made) b.destroy()
    }
  }

  /** Estimate noise on the measured steps. On full-detail input, a
   * positive identity test can prove motion during this same read. */
  const noise = (frame: (q: number) => GPUBuffer, pairs: number[], steps: Matrix[], proveMotion = false) => withBuffers(async (made, keep) => {
    if (!pairs.length || pairs.length > 16 || steps.length !== pairs.length) throw NO_NOISE
    const t0 = performance.now()
    const rects = opt.hostNoise ? undefined : steps.map(noiseRect)
    const plan = keep(storage(device, planOf(steps, undefined, rects)))
    const list = keep(storage(device, pairs.length * LIST * 4))
    const units: Unit[] = []
    pairs.forEach((n, k) => {
      const o = MOTION_WORDS * k
      const rect = rects?.[k]
      if (rect) {
        const { x0, y0, width, height } = rect
        units.push({ kind: 'noiseSample', rows: height, encode: (p, start, length) => {
          const first = Math.ceil(start * width / 7)
          const count = Math.ceil((start + length) * width / 7) - first
          const u = params(made, { y0: first, rows: count, slot: k, back: x0, front: y0, side: width, at: k * LIST, move: o, grid: width * height })
          run(p, 'noiseSample', [u, tableBuf, frame(n), frame(n + 1), plan, undefined, undefined, undefined, undefined, undefined, undefined, undefined, list, rows], Math.max(1, Math.ceil(count / 256)))
        } })
        return
      }
      units.push(...warpUnits(made, plan, frame(n + 1), o, steps[k]!))
      units.push({ kind: 'noiseDiff', rows: H, encode: (p, y0, r) => run(p, 'noiseDiff', [params(made, { y0, rows: r, move: o }), tableBuf, frame(n), undefined, plan, undefined, warped, diff], W / 16, band(r)) })
      units.push({
        kind: 'scan', rows: 1, encode: (p) => {
          const u = params(made, { slot: k, at: k * LIST, marked: opt.hostNoise ? 0 : 1 })
          run(p, 'rowCounts', [undefined, undefined, undefined, undefined, undefined, undefined, undefined, diff, undefined, undefined, undefined, undefined, undefined, rows], Math.ceil((H * 16) / 64))
          run(p, 'rowScan', [undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, rows], Math.ceil(H / 64))
          run(p, 'scanRows', [u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, rows], 1)
          run(p, 'listRows', [u, undefined, undefined, undefined, undefined, undefined, undefined, diff, undefined, undefined, undefined, undefined, list, rows], Math.ceil((H * 16) / 64))
        },
      })
    })
    let lows, motion = false
    if (!opt.hostNoise) {
      const { noiseRanks: ranks, histogram, choose } = pipes
      const state = keep(storage(device, pairs.length * 16))
      const hist = keep(storage(device, pairs.length * 257 * 4))
      const rounds = [24, 16, 8, 0].map((shift) => keep(uniform(device, new Uint32Array([LIST, 0, shift, 2]))))
      units.push({ kind: 'noiseSelect', rows: 1, encode: (p) => {
        p.setPipeline(ranks)
        p.setBindGroup(0, bind(device, ranks, [...Array<undefined>(11), state, undefined, rows]))
        p.dispatchWorkgroups(pairs.length)
        for (const round of rounds) {
          p.setPipeline(histogram)
          p.setBindGroup(0, bind(device, histogram, [list, round, hist, state]))
          p.dispatchWorkgroups(64, pairs.length)
          p.setPipeline(choose)
          p.setBindGroup(0, bind(device, choose, [undefined, round, hist, state]))
          p.dispatchWorkgroups(pairs.length)
        }
      } })
      const bytes = pairs.length * 16
      const reads: [GPUBuffer, number][] = [[state, bytes]]
      const height = 32
      if (proveMotion) {
        const n = pairs[pairs.length >> 1]!
        const identity = keep(storage(device, planOf([IDENTITY])))
        const counts = keep(storage(device, 4))
        units.push(stillUnit(made, frame, n, identity, counts, 0, 8 / 255, height))
        reads.push([counts, 4])
      }
      const data = await runUnits(units, reads)
      lows = selected(data, pairs.length, proveMotion)
      if (proveMotion) {
        const changed = new Uint32Array(data, bytes, 1)[0]!
        if (changed > W * height) throw NO_NOISE
        // The band is a subset. Compare its count against the entire
        // picture at the highest possible stationary noise threshold.
        motion = meanOf(changed, W * H) > SUPPORT
      }
    } else {
      const data = await runUnits(units, [[rows, rows.size], [list, list.size]])
      const head = new Uint32Array(data, 0, rows.size / 4)
      const values = new Float32Array(data, rows.size)
      lows = pairs.map((_, i) => {
        const inside = head[2 * H * 16 + 2 * H + i]!
        if (!inside || inside > W * H) throw NO_NOISE
        const count = Math.ceil(inside / 7), k = rankOf(count)
        const low = kth(values.subarray(i * LIST, i * LIST + count), k)
        if (!Number.isFinite(low) || low < 0) throw NO_NOISE
        return { inside, count, k, low }
      })
    }
    stats.wall += performance.now() - t0
    return { tau: noiseOf(lows.map((l) => l.low)), lows, ...(motion && { motion }) }
  })

  let tag = 1
  /** Count both neighbours of each sample. Only the lead motion is common to all samples. */
  const fronts = (frame: (q: number) => GPUBuffer, picks: FrontSample[], back: (n: number, m: number) => Matrix, thr: number) => withBuffers(async (owned, keep) => {
    const t0 = performance.now()
    if (!picks.length) return []
    const grid = opt.hostGrid ? undefined : pipes.holdsGrid
    const slots = picks.flatMap(({ n, step }) => [n - 1, n + 1].map((m) => ({ n, m, step })))
    // the lighting's cells of every sampled frame and neighbour
    const made: GPUBuffer[] = grid ? owned : []
    const moves = slots.flatMap(({ n, m, step }) => [back(n, m), step(n, m)])
    const plan = keep(storage(device, planOf(moves, diagnostic ? undefined : 'fronts')))
    const cells = keep(storage(device, slots.length * GRID * 2 * 4))
    const units: Unit[] = []
    // Visit the same neighbour together. Only a new lead warp writes slot zero.
    // The grid and count offsets still refer to the original sample order.
    const sides = slots.map(({ n, m }, s) => ({ n, m, s })).sort((a, b) => a.n - b.n || a.m - b.m)
    sides.forEach(({ n, m, s }, i) => {
      const ob = 32 * 2 * s, of = ob + 32
      const slot = grid ? ++tag : 0
      const previous = sides[i - 1]
      if (previous?.n !== n || previous.m !== m) units.push(...warpUnits(made, plan, frame(m), ob, moves[2 * s]!, 0))
      units.push(...warpUnits(made, plan, frame(m), of, moves[2 * s + 1]!, 1))
      units.push({ kind: 'lightDiff', rows: H, encode: (p, y0, r) => run(p, 'lightDiff', [params(made, { thr, y0, rows: r, back: ob, front: of, slot }), tableBuf, frame(n), frame(m), plan, undefined, warped, diff], W / 16, band(r)) })
      units.push({ kind: 'cellMedians', rows: CH, encode: (p, y0, r) => run(p, 'cellMedians', [params(made, { y0, at: s * GRID * 2, slot }), undefined, undefined, undefined, undefined, undefined, undefined, diff, cells], CW * r, 3) })
    })
    let grids: Float32Array | undefined
    if (!grid) {
      // The comparison needs the plan and cells through its second submission.
      const raw = new Float32Array(await execute(units, made, [[cells, cells.size]]))
      grids = new Float32Array(slots.length * GRID)
      for (let s = 0; s < slots.length; s++) grids.set(finished(raw, s * GRID * 2), s * GRID)
      units.length = 0
    }
    const start = grid ? 8 + slots.length * 4 : 0
    const gridBuf = keep(storage(device, grids ?? slots.length * GRID * 4))
    const countWords = start + picks.length * 16
    const counts = keep(storage(device, grid ? countWords * 4 : new Uint32Array(countWords)))
    if (grid) units.push({ kind: 'holdsGrid', rows: slots.length, encode: (p, y0, r) => {
      const resources = [params(owned, { side: y0, at: y0 * GRID * 2, grid: y0 * GRID, marked: 1 })]
      resources[8] = cells
      resources[17] = counts
      resources[18] = gridBuf
      p.setPipeline(grid)
      p.setBindGroup(0, bind(device, grid, resources))
      p.dispatchWorkgroups(3, r)
    } })
    picks.forEach(({ n, moving }, i) => {
      const marked = moving || !opt.periodic ? 0 : opt.periodic === 'filtered' ? 2 : 1
      for (const side of [0, 1]) {
        const s = 2 * i + side, ob = 32 * 2 * s, of = ob + 32
        units.push({ kind: 'pairBits', rows: H, encode: (p, y0, r) => run(p, 'pairBits', [params(owned, { thr, y0, rows: r, back: ob, front: of, side, grid: s * GRID, marked }), tableBuf, frame(n), frame(slots[s]!.m), plan, undefined, undefined, undefined, undefined, gridBuf, masks], W / 16, band(r)) })
      }
      units.push({ kind: 'frontCounts', rows: H, encode: (p, y0, r) => run(p, 'frontCounts', [params(owned, { y0, rows: r, at: start + 16 * i }), undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, masks, counts], W / 16, band(r)) })
    })
    const reads: [GPUBuffer, number][] = [[counts, counts.size]]
    if (grid && opt.readGrids) reads.push([gridBuf, gridBuf.size])
    const data = await runUnits(units, reads)
    const words = new Uint32Array(data, 0, countWords)
    for (let i = 8; i < start; i += 4) {
      if (words[i + 3] !== 3 || words[i]! > W * H || words[i] !== words[i + 1] || words[i] !== words[i + 2]) throw NO_GRID
    }
    if (grid && opt.readGrids) grids = new Float32Array(data, words.byteLength)
    const c = words.subarray(start)
    stats.wall += performance.now() - t0
    return picks.map(({ n, moving }, i) => {
      const k = c.subarray(16 * i, 16 * i + 16)
      const side = (j: number) => ({ inside: k[8 + j]!, proven: k[10 + j]!, follows: k[12 + j]!, off: k[14 + j]! })
      return { n, counts: Array.from(k.subarray(0, 8)), ...frontOf(k, moving), sides: [side(0), side(1)], grids: grids?.subarray(2 * i * GRID, 2 * i * GRID + 2 * GRID) }
    })
  })

  /** The pixels of a graphic that keeps its place over the moving picture (src/wgsl/graphic.wgsl), how many of them last (all of them in
   * a shot too short to tell), and as `zone` a bit for each block of 16 x 16 near them. `looks` are the pairs of frames to compare
   * (src/gate/order.ts `looksOf`), and `step(n, m)` is the lead's step from frame n to m. `held` is waited on before each eight looks. */
  const graphic = async (
    frame: (q: number) => GPUBuffer, looks: readonly Look[], step: (n: number, m: number) => Matrix, held?: (looks: readonly Look[]) => Promise<void>,
  ): Promise<{ pixels: number, lasting: number, zone?: Uint32Array }> => {
    if (!looks.length) return { pixels: 0, lasting: 0 }
    const [back, front, side] = longOf(looks)
    const { markGraphic: mark, countGraphic: count } = pipes
    const marks = storage(device, W * H * 4)
    let words = new Uint32Array(1)
    try {
      for (let i = 0; i < looks.length; i += SAMPLE) {
        const batch = looks.slice(i, i + SAMPLE)
        await held?.(batch)
        const plan = storage(device, planOf(batch.flatMap(([n, m]) => [step(n, m), step(m, n)]), diagnostic ? undefined : 'graphic'))
        const made = [plan]
        const units: Unit[] = batch.map(([n, m], k) => ({ kind: 'markGraphic', rows: H, encode: (p, y0, r) => {
          const u = params(made, { y0, rows: r, back: 64 * k, front: 64 * k + 32, slot: i + k })
          p.setPipeline(mark)
          p.setBindGroup(0, bind(device, mark, [u, tableBuf, frame(n), frame(m), plan, ...Array<undefined>(7), marks]))
          p.dispatchWorkgroups(W / 16, band(r))
        } }))
        // Every batch adds bits to the same mask. Only the last can determine which pixels last.
        if (i + batch.length < looks.length) {
          await execute(units, made, [])
          continue
        }
        const counts = storage(device, 4 * (2 + 256))
        made.push(counts)
        units.push({ kind: 'countGraphic', rows: Math.ceil(H / 16), encode: (p, y0, r) => {
          p.setPipeline(count)
          p.setBindGroup(0, bind(device, count, [params(made, { y0: 16 * y0, at: lastingOf(looks), back, front, side }), ...Array<undefined>(10), counts, marks]))
          p.dispatchWorkgroups(W / 16, r)
        } })
        words = new Uint32Array(await execute(units, made, [[counts, counts.size]]))
      }
    } finally {
      marks.destroy()
    }
    const pixels = words[0]!
    return { pixels, lasting: back || front || side ? words[1]! : pixels, ...(pixels && { zone: around(words.subarray(2)) }) }
  }

  const destroy = () => { for (const b of [tableBuf, tmp, warped, diff, masks, rows, resolved, ...(uniforms ?? [])]) b?.destroy(); query?.destroy() }
  return { noise, fronts, outside, graphic, stats, destroy }
}
