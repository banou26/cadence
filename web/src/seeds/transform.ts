import { allOf, bind, oncePerDevice, pipeline, storage, uniform } from '../device.ts'
import { TWIDDLES } from '../baked.ts'
import { f32, H, unnormalized, W } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import fftWgsl from '../wgsl/fft.wgsl?raw'
import mapsWgsl from '../wgsl/maps.wgsl?raw'
import peakAxis from '../wgsl/peak-axis.wgsl?raw'
import peaksWgsl from '../wgsl/peaks.wgsl?raw'
import { hann, SCALES, WINDOWS } from './host.ts'

/** A pass of work for the pace: one or more dispatches encoded into the submit's compute pass. */
export type Job = (pass: GPUComputePassEncoder) => void

/** The prime factors of a line's length, every 2, then every 3, then every 5 (the stages of the transform). */
export const radices = (n: number) => {
  const out: number[] = []
  for (const p of [2, 3, 5]) {
    while (n % p === 0) {
      out.push(p)
      n /= p
    }
  }
  if (n !== 1) throw new Error('a length that is not 2^a 3^b 5^c')
  return out
}

/** perm[i]: the point of the line that stands at place i before the first stage (decimation in time). */
export const permutation = (n: number) => {
  const factors = radices(n)
  const order = new Uint32Array(n)
  // Each new radix appends copies of the existing prefix at successively larger offsets.
  let count = 1
  for (const radix of factors) {
    const stride = n / (count * radix)
    for (let j = 1; j < radix; j++) {
      for (let i = 0; i < count; i++) order[j * count + i] = order[i]! + j * stride
    }
    count *= radix
  }
  return order
}

/** exp(-2 pi i k / n) made in doubles and rounded: (cos, -sin) a point. (pin1) Baked (src/baked.ts, made by
 * tools/bake.ts from Math.cos and Math.sin, which ECMA-262 leaves implementation-approximated): a length baked there
 * only. */
export const twiddles = (n: number) => {
  const t = TWIDDLES[n]
  if (!t) throw new RangeError(`no twiddles of length ${n} are baked (tools/bake.ts LENGTHS)`)
  return new Float32Array(t)
}

/** The window shapes of the seeds: whole, bands of rows, bands of columns, tiles (and the quarter frame, 270 x 480). */
export const SHAPES = [{ h: 540, w: 960 }, { h: 135, w: 960 }, { h: 540, w: 240 }, { h: 270, w: 480 }] as const
export const LENGTHS = [960, 540, 480, 270, 240, 135]
const shapeOf = (h: number, w: number) => SHAPES.findIndex((s) => s.h === h && s.w === w)
/** Which shape and which slot of it each of the 24 windows takes; the quarter frame is slot 9 of the tiles' shape. */
export const PLACES = WINDOWS.map((w, i) => ({ shape: shapeOf(w.h, w.w), slot: WINDOWS.slice(0, i).filter((v) => v.h === w.h && v.w === w.w).length }))
export const QUARTER_SLOT = 9
const SLOTS_OF = [1, 7, 7, 10]

/** The workgroups for `lines` rows or columns: fft.wgsl transforms two in each. */
export const linePairs = (lines: number) => Math.ceil(lines / 2)
const binsOf = (w: number) => w / 2 + 1
/** The bytes of a window's spectrum: its rows of pairs of bins (fft.wgsl). */
export const spectrumBytes = (h: number, w: number) => h * linePairs(binsOf(w)) * 16

const CX = 239.5, CY = 134.5
/** Where the 41 zoomed maps of the scale search read the quarter frame's high pass: the columns of every scale, then the
 * rows, as tracks._sample places them (k x + (c - k c) in doubles, then grid_sample's own float32 steps). */
export const zoomPlaces = () => {
  const out = new Float32Array(SCALES.length * (480 + 270))
  SCALES.forEach((k, j) => {
    const tx = CX - k * CX, ty = CY - k * CY
    for (let x = 0; x < 480; x++) out[j * 480 + x] = unnormalized(k * x + tx, 480)
    for (let y = 0; y < 270; y++) out[SCALES.length * 480 + j * 270 + y] = unnormalized(k * y + ty, 270)
  })
  return out
}

type Item = { map: number, r0: number, c0: number, mean: number, a: number, b: number, out: number }
const items = (device: GPUDevice, list: Item[]) => {
  const data = new Uint32Array(8 * list.length)
  list.forEach((it, i) => data.set([it.map, it.r0, it.c0, it.mean, it.a, it.b, it.out, 0], 8 * i))
  return storage(device, data)
}

/** A frame's levels and spectra: half and quarter resolution luma, both high passes, the 24 windows' spectra (and the
 * quarter frame's, the scale search's `ha`) in four buffers by shape, and the 25 means. */
export type Frame = { half: GPUBuffer, quarter: GPUBuffer, highH: GPUBuffer, highQ: GPUBuffer, specs: GPUBuffer[], means: GPUBuffer }

/** A pair's surfaces: the 24 windows' (by shape) and the 41 of the scale search; and the peaks they give: 64 slots
 * then 41, (dx, dy, height, 0) each. */
export type Surfaces = { surfaces: GPUBuffer[], zoom: GPUBuffer, slots: GPUBuffer }

/** Common transform program for the motion search, cut finder and reversal checks. */
export const fftCode = [arithmetic, peakAxis, fftWgsl].join('\n')
const mapsCode = arithmetic + '\n' + mapsWgsl
const peakCode = [arithmetic, peakAxis, peaksWgsl].join('\n')

/** Share the cut and search transforms on one device. The means read both
 * dimensions from the batch and have a fixed workgroup size. */
export const fftPipe = (device: GPUDevice, entry: string, n: number, prefix = '') => {
  const constants: Record<string, number> = entry === 'windowMeans' ? {} : { N: n, LANES: n < 540 ? 64 : 128 }
  return pipeline(device, `${prefix}${entry} ${n}`, fftCode, constants, entry)
}

/** What `transformOn` runs, asked for at once. A caller can wait for them with its own. */
export const transformPipes = oncePerDevice((device) => {
  const fft = (entry: string, n: number) => fftPipe(device, entry, n)
  const maps = (entry: string) => pipeline(device, entry, mapsCode, {}, entry)
  const peak = (entry: string) => pipeline(device, entry, peakCode, {}, entry)
  const each = (entry: string, lengths: number[]) => allOf(Object.fromEntries(lengths.map((n) => [n, fft(entry, n)])))
  const widths = [960, 480, 240], heights = [540, 270, 135]
  return allOf({
    halveFrame: maps('halveFrame'), halveMap: maps('halveMap'), highpass: maps('highpass'), means: maps('means'),
    zoomed: maps('zoomed'), windowMeans: fft('windowMeans', 960), tiles: peak('tiles'), merge: peak('merge'),
    rowsForward: each('rowsForward', widths), cols: each('cols', LENGTHS),
    scaleColumns: fft('scaleColumns', 270), scaleRows: fft('scaleRows', 480), scalePeak: fft('scalePeak', 480),
    crossCols: each('crossCols', heights), rowsInverse: each('rowsInverse', widths),
  })
})

/** The maps, the transform and the peaks on one device: pipelines and tables made once. */
export const transformOn = async (device: GPUDevice) => {
  const zero = 0
  const pipes = await transformPipes(device)
  const tables = new Map(LENGTHS.map((n) => [n, { perm: storage(device, permutation(n)), tw: storage(device, twiddles(n)), hann: storage(device, hann(n)) }]))
  const size = (w: number, h: number, count = 0, first = 0) => {
    const d = new DataView(new ArrayBuffer(32))
    d.setUint32(0, w, true)
    d.setUint32(4, h, true)
    d.setUint32(8, count, true)
    d.setFloat32(12, zero, true)
    d.setUint32(16, first, true)
    return uniform(device, new Uint8Array(d.buffer))
  }
  // `full`: halveFrame and means read only its zero (pin1, step 3: their sums are pinned)
  const sizes = { full: size(W, H), half: size(960, 540), quarter: size(480, 270), zoom: size(480, 270, SCALES.length) }
  const zoomOne = [sizes.zoom]
  const zoomSize = (j: number) => {
    if (!Number.isInteger(j) || j < 0 || j >= SCALES.length) throw new RangeError('Invalid zoom index.')
    return zoomOne[j] ??= size(480, 270, SCALES.length, j)
  }
  const places = storage(device, zoomPlaces())
  const batchOf = new Map<string, GPUBuffer>()
  const batch = (h: number, w: number, mapW: number, inverse: boolean) => {
    const key = `${h} ${w} ${mapW} ${inverse}`
    if (!batchOf.has(key)) {
      const d = new DataView(new ArrayBuffer(32))
      ;[h, w, binsOf(w), mapW, inverse ? 1 : 0].forEach((v, i) => d.setUint32(4 * i, v, true))
      d.setFloat32(20, zero, true)
      d.setFloat32(24, f32(1 / (h * w)), true)
      d.setFloat32(28, f32(1e-12), true)
      batchOf.set(key, uniform(device, new Uint8Array(d.buffer)))
    }
    return batchOf.get(key)!
  }
  const peaksOf = new Map<string, GPUBuffer>()
  const peaksUniform = (h: number, w: number, count: number) => {
    const key = `${h} ${w} ${count}`
    if (!peaksOf.has(key)) {
      const d = new DataView(new ArrayBuffer(48))
      ;[h, w, count, Math.ceil(h * w / 2048)].forEach((v, i) => d.setUint32(4 * i, v, true))
      ;[zero, f32(-1e-9), w / 2, h / 2, w / 3, h / 3].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
      peaksOf.set(key, uniform(device, new Uint8Array(d.buffer)))
    }
    return peaksOf.get(key)!
  }

  // the windows of a frame by shape: [shape][slot] -> item
  const frameItems = SHAPES.map((s, shape) => {
    const list: Item[] = []
    WINDOWS.forEach((w, i) => {
      if (PLACES[i]!.shape === shape) list.push({ map: 0, r0: w.r0, c0: w.c0, mean: i, a: 0, b: 0, out: PLACES[i]!.slot })
    })
    return { shape, s, list: items(device, list), count: list.length }
  })
  const quarterItem = items(device, [{ map: 0, r0: 0, c0: 0, mean: 24, a: 0, b: 0, out: QUARTER_SLOT }])
  const pairItems = SHAPES.map((_, shape) => {
    const n = frameItems[shape]!.count
    return items(device, Array.from({ length: n }, (_, i) => ({ map: 0, r0: 0, c0: 0, mean: 0, a: i, b: i, out: i })))
  })
  const zoomItems = items(device, Array.from({ length: SCALES.length }, (_, j) => ({ map: j * 129600, r0: 0, c0: 0, mean: j, a: QUARTER_SLOT, b: j, out: j })))
  const zoomPeakItems = storage(device, Uint32Array.from({ length: 4 * SCALES.length }, (_, i) => (i % 4 === 0 ? i / 4 : i % 4 === 1 ? 64 + (i - 1) / 4 : 0)))

  // where each window's peaks go among the 64 slots
  const slotBase = WINDOWS.map((_, i) => WINDOWS.slice(0, i).reduce((s, w) => s + w.count, 0))
  const surfacePeakItems = SHAPES.map((_, shape) => {
    const data: number[] = []
    WINDOWS.forEach((_, i) => {
      if (PLACES[i]!.shape === shape) data.push(PLACES[i]!.slot, slotBase[i]!, 0, 0)
    })
    return storage(device, Uint32Array.from(data))
  })

  type Resources = (GPUBuffer | undefined)[]
  type Bindings = { resources: Resources, group: GPUBindGroup }[]
  let fixed: Map<GPUComputePipeline, Bindings> | undefined
  /** Reuse the bindings of one pair list's two slots until the caller releases their scratch buffers. */
  const reuse = () => {
    fixed = new Map()
    return () => { fixed = undefined }
  }
  const groupOf = (pipe: GPUComputePipeline, resources: Resources) => {
    // The first reduction reads a new picture. Each merge writes a new slot offset.
    if (!fixed || pipe === pipes.halveFrame || pipe === pipes.merge || pipe === pipes.scalePeak) return bind(device, pipe, resources)
    let sets = fixed.get(pipe)
    if (!sets) fixed.set(pipe, sets = [])
    const hit = sets.find((s) => s.resources.length === resources.length && resources.every((b, i) => s.resources[i] === b))
    if (hit) return hit.group
    const group = bind(device, pipe, resources)
    sets.push({ resources, group })
    return group
  }
  const dispatch = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, resources: Resources, x: number, y = 1, z = 1) => {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, groupOf(pipe, resources))
    pass.dispatchWorkgroups(x, y, z)
  }

  const levelBuffers = () => ({
    half: storage(device, 540 * 960 * 4), quarter: storage(device, 270 * 480 * 4),
    highH: storage(device, 540 * 960 * 4), highQ: storage(device, 270 * 480 * 4),
  })
  const frameBuffers = (): Frame => ({
    ...levelBuffers(),
    specs: SHAPES.map((s, shape) => storage(device, SLOTS_OF[shape]! * spectrumBytes(s.h, s.w))),
    means: storage(device, 25 * 4),
  })

  /** The levels of a frame: half and quarter resolution and both high passes. One job. */
  const levels = (frame: GPUBuffer, buffers = levelBuffers()) => {
    const { half, quarter, highH, highQ } = buffers
    const job: Job = (pass) => {
      dispatch(pass, pipes.halveFrame, [frame, undefined, half, sizes.full], 960 / 16, Math.ceil(540 / 16))
      dispatch(pass, pipes.halveMap, [undefined, half, quarter, sizes.quarter], 480 / 16, Math.ceil(270 / 16))
      dispatch(pass, pipes.highpass, [undefined, half, highH, sizes.half], 960 / 16, Math.ceil(540 / 16))
      dispatch(pass, pipes.highpass, [undefined, quarter, highQ, sizes.quarter], 480 / 16, Math.ceil(270 / 16))
    }
    return { buffers, job }
  }

  /** The 3 x 3 mean of a frame (for the golden check; the readings make it where they read). */
  const means3 = (frame: GPUBuffer, out: GPUBuffer): Job => (pass) => dispatch(pass, pipes.means, [frame, undefined, out, sizes.full], W / 16, Math.ceil(H / 16))

  /** The 41 zoomed maps of a quarter frame's high pass, or the one of scale `j`. */
  const zoomed = (highQ: GPUBuffer, out: GPUBuffer, j?: number): Job => (pass) =>
    dispatch(pass, pipes.zoomed, [undefined, highQ, out, j === undefined ? sizes.zoom : zoomSize(j), places], Math.ceil(480 / 64), Math.ceil(270 / 4), j === undefined ? SCALES.length : 1)

  // a forward 2D transform of a batch of windows: their means, the rows, the columns
  const forwardJobs = (h: number, w: number, mapW: number, list: GPUBuffer, n: number, map: GPUBuffer, means: GPUBuffer, spec: GPUBuffer): Job[] => {
    const t = tables.get(w)!, c = tables.get(h)!
    const u = batch(h, w, mapW, false)
    return [
      (pass) => dispatch(pass, pipes.windowMeans, [u, list, undefined, undefined, map, undefined, undefined, undefined, undefined, undefined, undefined, means], n),
      (pass) => dispatch(pass, pipes.rowsForward[w]!, [u, list, t.perm, t.tw, map, means, c.hann, t.hann, spec], linePairs(h), n),
      (pass) => dispatch(pass, pipes.cols[h]!, [u, list, c.perm, c.tw, undefined, undefined, undefined, undefined, spec], linePairs(binsOf(w)), n),
    ]
  }

  /** A frame: its levels and the forward transforms of its 24 windows and of its quarter frame. */
  const frame = (luma: GPUBuffer) => {
    const f = frameBuffers()
    const lv = levels(luma, f)
    const { specs, means } = f
    const jobs: Job[] = [lv.job]
    SHAPES.forEach((s, shape) => {
      const fi = frameItems[shape]!
      jobs.push(...forwardJobs(s.h, s.w, 960, fi.list, fi.count, lv.buffers.highH, means, specs[shape]!))
    })
    jobs.push(...forwardJobs(270, 480, 480, quarterItem, 1, lv.buffers.highQ, means, specs[3]!))
    return { frame: f, jobs }
  }

  // an inverse 2D transform of a batch of cross powers: the columns loaded as the cross power of two spectra, the rows
  const inverseJobs = (h: number, w: number, list: GPUBuffer, n: number, specA: GPUBuffer, specB: GPUBuffer, cross: GPUBuffer, surface: GPUBuffer): Job[] => {
    const t = tables.get(w)!, c = tables.get(h)!
    const u = batch(h, w, w, true)
    return [
      (pass) => dispatch(pass, pipes.crossCols[h]!, [u, list, c.perm, c.tw, undefined, undefined, undefined, undefined, cross, specA, specB], linePairs(binsOf(w)), n),
      (pass) => dispatch(pass, pipes.rowsInverse[w]!, [u, list, t.perm, t.tw, undefined, undefined, undefined, undefined, cross, undefined, undefined, surface], linePairs(h), n),
    ]
  }

  const peakJobs = (h: number, w: number, count: number, list: GPUBuffer, n: number, surface: GPUBuffer, best: GPUBuffer, slots: GPUBuffer): Job[] => {
    const u = peaksUniform(h, w, count)
    const tiles = Math.ceil(h * w / 2048)
    return [
      (pass) => dispatch(pass, pipes.tiles, [u, list, surface, best], tiles, n),
      (pass) => dispatch(pass, pipes.merge, [u, list, surface, best, slots], n),
    ]
  }

  // Each window shape finishes its inverse and peaks before the next.
  // The two buffers then hold the 41 scaled maps and their row transforms.
  // The column pass can overwrite the maps once the rows have read them.
  const scratchBytes = SCALES.length * spectrumBytes(270, 480)
  const work = {
    maps: storage(device, scratchBytes),
    rows: storage(device, scratchBytes),
    movedMeans: storage(device, SCALES.length * 4),
    // The largest diagnostic batch has 41 surfaces with 64 tiles each.
    // Live scales need only 135 entries per surface, one per row pair.
    best: storage(device, SCALES.length * 64 * 4 * 8),
  }

  /** The surfaces of a pair of frames (24 windows and the 41 of the scale search) and their peaks into `out` (105
   * slots). Jobs in order: the zoomed maps, their transforms, the 24 cross powers and inverses, the 41, the peaks. */
  const pair = (a: Frame, b: Frame, out: Surfaces) => {
    const jobs: Job[] = [zoomed(b.highQ, work.maps)]
    jobs.push(...forwardJobs(270, 480, 480, zoomItems, SCALES.length, work.maps, work.movedMeans, work.rows))
    SHAPES.forEach((s, shape) => {
      const n = frameItems[shape]!.count
      jobs.push(...inverseJobs(s.h, s.w, pairItems[shape]!, n, a.specs[shape]!, b.specs[shape]!, work.maps, out.surfaces[shape]!))
    })
    jobs.push(...inverseJobs(270, 480, zoomItems, SCALES.length, a.specs[3]!, work.rows, work.maps, out.zoom))
    SHAPES.forEach((s, shape) => {
      const n = frameItems[shape]!.count
      const count = WINDOWS[WINDOWS.findIndex((_, i) => PLACES[i]!.shape === shape)]!.count
      jobs.push(...peakJobs(s.h, s.w, count, surfacePeakItems[shape]!, n, out.surfaces[shape]!, work.best, out.slots))
    })
    jobs.push(...peakJobs(270, 480, 1, zoomPeakItems, SCALES.length, out.zoom, work.best, out.slots))
    return jobs
  }

  /** Finish each shape before the scale search reuses its buffers. Only the 105
   * peaks survive the pair, starting at the 256-byte aligned offset in the list. */
  const pairUnits = (a: Frame, b: Frame, output: GPUBuffer, slotOffset = 0) => {
    const slots = { buffer: output, offset: slotOffset, size: 112 * 16 } as unknown as GPUBuffer
    const all = (list: Job[]): Job => (pass) => { for (const job of list) job(pass) }
    const windows: [string, Job][] = SHAPES.map((s, shape) => {
      const n = frameItems[shape]!.count
      const count = WINDOWS[WINDOWS.findIndex((_, i) => PLACES[i]!.shape === shape)]!.count
      return [`windows ${s.h}x${s.w}`, all([
        ...inverseJobs(s.h, s.w, pairItems[shape]!, n, a.specs[shape]!, b.specs[shape]!, work.maps, work.rows),
        ...peakJobs(s.h, s.w, count, surfacePeakItems[shape]!, n, work.rows, work.best, slots),
      ])]
    })
    // the scale search a stage at a time over its 41 maps: one job a stage (on the AMD part the longest, the rows, is
    // 12.6 ms; one scale a job made 8 dispatches of one to 270 workgroups each and left the 5090 idle)
    const [means, rows] = forwardJobs(270, 480, 480, zoomItems, SCALES.length, work.maps, work.movedMeans, work.rows)
    const table = tables.get(480)!
    const inverse = [batch(270, 480, 480, true), undefined, table.perm, table.tw, undefined, undefined, undefined, undefined,
      work.maps, undefined, undefined, work.best]
    const scales: [string, Job][] = [
      ['scale maps', all([zoomed(b.highQ, work.maps), means!])], ['scale rows', rows!], ['scale columns', (pass) => {
        const c = tables.get(270)!
        dispatch(pass, pipes.scaleColumns, [batch(270, 480, 480, true), zoomItems, c.perm, c.tw, undefined, undefined, undefined, undefined,
          work.maps, a.specs[3]!, work.rows], linePairs(binsOf(480)), SCALES.length)
      }],
      ['scale inverse', (pass) => dispatch(pass, pipes.scaleRows, inverse, 135, SCALES.length)],
      ['scale peaks', (pass) => dispatch(pass, pipes.scalePeak, [...inverse, slots], SCALES.length)],
    ]
    return { windows, scales }
  }

  /** Half resolution luma and, for the zoom search, the quarter level made from it. */
  const halves = (frame: GPUBuffer, half: GPUBuffer, quarter?: GPUBuffer): Job => (pass) => {
    dispatch(pass, pipes.halveFrame, [frame, undefined, half, sizes.full], 960 / 16, Math.ceil(540 / 16))
    if (quarter) dispatch(pass, pipes.halveMap, [undefined, half, quarter, sizes.quarter], 480 / 16, Math.ceil(270 / 16))
  }

  const surfaces = (): Surfaces => ({
    surfaces: SHAPES.map((s, shape) => storage(device, (SLOTS_OF[shape]! - (shape === 3 ? 1 : 0)) * s.h * s.w * 4)),
    zoom: storage(device, SCALES.length * 129600 * 4),
    slots: storage(device, 112 * 16),
  })

  const lineItems = new Map<number, GPUBuffer>()
  /** Lines of n complex points transformed in place, forward or inverse: for the transform's own test. `count` pairs of
   * them, one after another, a pair's lines point by point beside each other. */
  const lines = (n: number, count: number, data: GPUBuffer, inverse: boolean): Job => {
    const t = tables.get(n)!
    const u = batch(n, 2, 0, inverse)
    let list = lineItems.get(count)
    if (!list) {
      list = items(device, Array.from({ length: count }, (_, i) => ({ map: 0, r0: 0, c0: 0, mean: 0, a: 0, b: 0, out: i })))
      lineItems.set(count, list)
    }
    return (pass) => dispatch(pass, pipes.cols[n]!, [u, list, t.perm, t.tw, undefined, undefined, undefined, undefined, data], 1, count)
  }

  /** Overwrite every level, mean and spectrum in order. The previous pair must already be submitted. */
  const frameUnits = (luma: GPUBuffer, frame = frameBuffers()) => {
    const lv = levels(luma, frame)
    const { specs, means } = frame
    const all = (list: Job[]): Job => (pass) => { for (const job of list) job(pass) }
    const jobs: [string, Job][] = [['levels', lv.job]]
    SHAPES.forEach((s, shape) => {
      const fi = frameItems[shape]!
      const list = forwardJobs(s.h, s.w, 960, fi.list, fi.count, lv.buffers.highH, means, specs[shape]!)
      if (shape === 3) list.push(...forwardJobs(270, 480, 480, quarterItem, 1, lv.buffers.highQ, means, specs[3]!))
      jobs.push([`frame ${s.h}x${s.w}`, all(list)])
    })
    return { frame, jobs }
  }

  /** Release this transform's tables and scratch. Frame and surface buffers belong to their callers. */
  const destroy = () => {
    fixed = undefined
    for (const t of tables.values()) for (const b of Object.values(t)) b.destroy()
    for (const b of [
      ...Object.values(work), places, sizes.full, sizes.half, sizes.quarter, ...zoomOne,
      ...batchOf.values(), ...peaksOf.values(), ...lineItems.values(), ...frameItems.map((item) => item.list),
      quarterItem, ...pairItems, zoomItems, zoomPeakItems, ...surfacePeakItems,
    ]) b?.destroy()
  }
  return { reuse, levels, means3, zoomed, frame, frameUnits, pair, pairUnits, halves, surfaces, lines, peakJobs, work, destroy }
}
