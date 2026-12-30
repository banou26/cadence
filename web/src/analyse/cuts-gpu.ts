/** The cut finder on the card (analysis1 spec 2.1, slice 2): the measurements of src/analyse/cuts.ts made by
 * src/wgsl/small.wgsl and the phase correlation at 135 x 240 by the seeds' transform (src/wgsl/fft.wgsl, the tables of
 * src/seeds/transform.ts), and the one plain entry the scan calls: frames in, in order; each frame's verdict
 * out the moment it is certain (no later frame changes it), with the shot it finishes.
 *
 * A frame costs one submit and one read-back: its small frame, luma, textured blocks and layout cells, the forward
 * transform of its luma, and the measurements of the pair it makes with the frame before (the state always judges
 * that pair). The rarer questions (a pair against the last rich frame, alone, the camera's motion across a called cut,
 * the scene's colours under an overlay) cost a submit and a read-back each. */

import type { Gpu } from '../device.ts'
import type { CutWriter } from '../source/i420.ts'
import type { Repair } from '../source/host.ts'
import type { Cells, Mask, Measured, Motion, Ops, Pair, Shift, State, Zoomed } from './cuts.ts'

import { mapAsync, onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { allOf, bind, pipeline, storage, uniform } from '../device.ts'
import { stamps } from '../pace.ts'
import { hann } from '../seeds/host.ts'
import { fftPipe, linePairs, permutation, spectrumBytes, twiddles } from '../seeds/transform.ts'
import { repairMatrix, UNIT } from '../source/host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import smallWgsl from '../wgsl/small.wgsl?raw'
import { aloneOf, BLOCKS, f32, judgeOf, layoutOf, LH, LW, motionOf, placesOf, REF, shareOf, start, step, WEIGHTS } from './cuts.ts'

/** A frame as the scan takes it: the reference's small frame (uint16, 3 x 270 x 480), or the tab's RGBA bytes with the
 * repair of its kind (one pixel a word, as VideoFrame.copyTo gives them). */
export type Input = { kind: 'small', data: Uint16Array } | { kind: 'rgba', bytes: Uint8Array, repair: Repair }
  /** the tab's RGBA bytes already on this device (a frame source's buffer, src/source/index.ts `onCard`): copied on the
   * card in the frame's submit, in the queue's order, so that the bytes cross to the GPU process once (wire1) */
  | { kind: 'card', buffer: GPUBuffer, repair: Repair }
  /** The converted 16 bit picture, RGBA interleaved, bound directly for this frame's submit. */
  | { kind: 'rgba16', buffer: GPUBuffer }
  /** A native scan writes the small picture and luma in this frame's submission. */
  | { kind: 'planes', encode: CutWriter }
  /** a luma made elsewhere (135 x 240, float32): for the checks on a run's stored lumas; no small frame, no layout */
  | { kind: 'luma', data: Float32Array }

const SMALL_WORDS = 194400
const LUMA = LH * LW
const INFO = 624
const BINS = LW / 2 + 1
/** Frames the state may hold at once (four held, four behind, the last rich one, the stage, and the one coming in),
 * and the slots of the four zoomed maps after them. */
const FRAMES = 20
const ZOOM0 = FRAMES
const SLOTS = FRAMES + 4
/** Shifts offered at most (41e39a5, small.wgsl MOST): a top lies within 2 of its kept peak, so every peak's and top's
 * nine lie in three 7 x 7 squares: 147 and the identity, reached by three lone peaks apart whose windows all reach TOP
 * (the made-up surfaces of cuts.gpu.test.ts). Words of a measurement's offer (count, peaks count, 3 peaks, MOST shifts,
 * then at TOPS the count of the tops and up to 75 of them). */
const MOST = 148
const OFFER = 456
const TOPS = 304
const MEASURES = REF.ZOOMS.length

/** The scan's submits: their GPU time by kind (timestamps), their wall time by kind (submit to read-back, the page's own
 * waits included), the longest of each. */
export type Stats = { frames: number, submits: number, reads: number, gpu: Record<string, number>, wall: Record<string, number>, longestSubmit: number, longestGpu: number }

/** Compile the cut kernels without allocating the scan window or submitting work.
 * A native scan requests the zoom, gradient and overlay kernels only if a decision needs them. */
export const cutPipes = async (device: GPUDevice, source?: 'planes') => {
  const code = arithmetic + '\n' + smallWgsl
  const core = ['lumaHalf', 'highpass', 'textured', 'layoutCells', 'partialPeaks', 'peaks', 'blockScores'] as const
  const other = ['smallFull', 'smallRgba', 'cells', 'two', 'zoomed'] as const
  const names = [...core, ...(source ? [] : other)]
  const make = (n: typeof names[number]) => pipeline(device, `cuts ${n}`, code, {}, n)
  const small = Object.fromEntries(names.map((n) => [n, make(n)])) as Record<typeof core[number], Promise<GPUComputePipeline>>
  const fft = (entry: string, n: number) => fftPipe(device, entry, n, 'cuts ')
  const { pipes, ff } = await allOf({
    pipes: allOf(small),
    ff: allOf({ means: fft('windowMeans', 240), rows: fft('rowsForward', 240), cols: fft('cols', 135), cross: fft('crossCols', 135), inverse: fft('rowsInverse', 240) }),
  })
  const ready: typeof pipes & Partial<Record<typeof other[number], GPUComputePipeline>> = pipes
  return { names, pipes: ready, ff, make }
}

/** The measurements on one device. With `planes` the native writer supplies every small picture.
 * `debug` keeps the surfaces, scores and lumas for comparison. */
export const cutsOn = async (g: Gpu, debug = false, source?: 'planes', hold?: () => Promise<void> | undefined) => {
  const { device } = g
  const { names, pipes, ff, make } = await cutPipes(device, source)

  const buf = {
    small: storage(device, SLOTS * SMALL_WORDS * 4),
    lumas: storage(device, SLOTS * LUMA * 4),
    info: storage(device, SLOTS * INFO * 4),
    input: undefined as GPUBuffer | undefined,
    // `cells` also reads the row of blocks past the scene, and ignores its value
    scene: storage(device, 17 * 30 * 4),
    unit: source ? undefined : storage(device, UNIT),
    thumb: storage(device, (LUMA + 3 * 54 * 96) * 4),
    surface: storage(device, LUMA * 4),
    offered: storage(device, MEASURES * OFFER * 4),
    okBits: storage(device, MEASURES * MOST * 15 * 4),
    scores: storage(device, MEASURES * MOST * BLOCKS * 4),
    out: storage(device, 1024 * 4),
    spec: storage(device, SLOTS * spectrumBytes(LH, LW)),
    cross: storage(device, spectrumBytes(LH, LW)),
    means: storage(device, SLOTS * 4),
    perm240: storage(device, permutation(240)), tw240: storage(device, twiddles(240)), hann240: storage(device, hann(240)),
    perm135: storage(device, permutation(135)), tw135: storage(device, twiddles(135)), hann135: storage(device, hann(135)),
    places: REF.ZOOMS.map((s) => storage(device, placesOf(s))),
  }
  // The live scan binds its frames directly and never needs this buffer.
  const inputBuffer = () => (buf.input ??= storage(device, 1080 * 1920 * 4))
  const clock = g.timestamps ? stamps(device) : undefined
  const stats: Stats = { frames: 0, submits: 0, reads: 0, gpu: {}, wall: {}, longestSubmit: 0, longestGpu: 0 }
  /** the most shifts and tops any measurement offered, how many were read, and how many offered more than the 28 of the
   * rule before 41e39a5 (link1: what a real film asks of MOST) */
  const largest = { shifts: 0, tops: 0, measured: 0, over28: 0 }

  // For a fixed pipeline only the slot parameters or FFT item vary. Register just
  // these finite sets, never the caller's picture or a variable colour repair.
  const groups = new Map<GPUBuffer, Map<GPUComputePipeline, GPUBindGroup>>()
  const group = (pipe: GPUComputePipeline, key: GPUBuffer | undefined, make: () => GPUBindGroup) => {
    const entries = key && groups.get(key)
    if (!entries) return make()
    let found = entries.get(pipe)
    if (!found) {
      found = make()
      entries.set(pipe, found)
    }
    return found
  }

  // the uniforms of small.wgsl: one a (slot, other, out, repair) used
  const params = new Map<string, GPUBuffer>()
  const paramsOf = (slot: number, other = 0, out = 0, repair?: Repair) => {
    const key = `${slot} ${other} ${out} ${repair ? JSON.stringify(repair) : ''}`
    if (!params.has(key)) {
      const d = new DataView(new ArrayBuffer(128))
      ;[slot, other, out].forEach((v, i) => d.setUint32(4 * i, v, true))
      ;[0, f32(REF.FLAT * REF.FLAT), f32(REF.MATCH), f32(REF.TWO), ...WEIGHTS, f32(65283 / 65535)].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
      d.setInt32(48, REF.FAR, true)
      const { m, o } = repair ? repairMatrix(repair) : { m: [[0, 0, 0], [0, 0, 0], [0, 0, 0]], o: [0, 0, 0] }
      ;[...m[0]!, 0, ...m[1]!, 0, ...m[2]!, 0, ...o, 0].forEach((v, i) => d.setFloat32(64 + 4 * i, v, true))
      const p = uniform(device, new Uint8Array(d.buffer))
      params.set(key, p)
      if (!repair) groups.set(p, new Map())
    }
    return params.get(key)!
  }
  // the bindings each entry point reads (a layout made by the compiler holds those alone)
  const USES: Record<typeof names[number], number[]> = {
    smallFull: [1, 4], smallRgba: [1, 4, 5], lumaHalf: [1, 6], highpass: [2, 6], textured: [2, 3],
    layoutCells: [1, 3, 6], cells: [1, 4, 12], partialPeaks: [7, 8], peaks: [7, 8], blockScores: [2, 8, 9, 10], two: [2, 12], zoomed: [2, 11],
  }
  const entryOf = new Map<GPUComputePipeline, typeof names[number]>(names.map((n) => [pipes[n]!, n]))
  let closed = false
  const extra = async (name: 'cells' | 'two' | 'zoomed') => {
    if (closed) throw new Error('Closed')
    const p = pipes[name] ?? await make(name)
    pipes[name] = p
    entryOf.set(p, name)
    return p
  }
  const resources = (pipe: GPUComputePipeline, p: GPUBuffer, places?: GPUBuffer, pixels?: GPUBuffer) => {
    const name = entryOf.get(pipe)!
    const used = new Set([0, ...USES[name]])
    const input = name === 'cells' ? buf.scene : used.has(4) ? pixels ?? inputBuffer() : undefined
    const all = [p, buf.small, buf.lumas, buf.info, input, buf.unit, buf.thumb, buf.surface, buf.offered, buf.okBits, buf.scores, places, buf.out]
    return all.map((b, i) => (used.has(i) ? b : undefined))
  }
  const run = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, p: GPUBuffer, x: number, y = 1, places?: GPUBuffer, pixels?: GPUBuffer) => {
    pass.setPipeline(pipe)
    const key = places || pixels ? undefined : p
    pass.setBindGroup(0, group(pipe, key, () => bind(device, pipe, resources(pipe, p, places, pixels))))
    pass.dispatchWorkgroups(x, y)
  }

  // the transform's uniforms and items
  const batchOf = (inverse: boolean) => {
    const d = new DataView(new ArrayBuffer(32))
    ;[LH, LW, BINS, LW, inverse ? 1 : 0].forEach((v, i) => d.setUint32(4 * i, v, true))
    d.setFloat32(20, 0, true)
    d.setFloat32(24, f32(1 / (LH * LW)), true)
    d.setFloat32(28, f32(1e-12), true)
    return uniform(device, new Uint8Array(d.buffer))
  }
  const forwardBatch = batchOf(false), inverseBatch = batchOf(true)
  const items = new Map<string, GPUBuffer>()
  const itemOf = (map: number, mean: number, a: number, b: number, out: number) => {
    const key = `${map} ${mean} ${a} ${b} ${out}`
    if (!items.has(key)) {
      const item = storage(device, Uint32Array.from([map, 0, 0, mean, a, b, out, 0]))
      items.set(key, item)
      groups.set(item, new Map())
    }
    return items.get(key)!
  }
  const ffRun = (pass: GPUComputePassEncoder, pipe: GPUComputePipeline, r: (GPUBuffer | undefined)[], x: number, y = 1) => {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, group(pipe, r[1], () => bind(device, pipe, r)))
    pass.dispatchWorkgroups(x, y)
  }
  /** the windowed spectrum of luma slot s into spectrum slot s */
  const forward = (pass: GPUComputePassEncoder, s: number) => {
    const it = itemOf(s * LUMA, s, 0, 0, s)
    ffRun(pass, ff.means, [forwardBatch, it, undefined, undefined, buf.lumas, undefined, undefined, undefined, undefined, undefined, undefined, buf.means], 1)
    ffRun(pass, ff.rows, [forwardBatch, it, buf.perm240, buf.tw240, buf.lumas, buf.means, buf.hann135, buf.hann240, buf.spec], linePairs(LH))
    ffRun(pass, ff.cols, [forwardBatch, it, buf.perm135, buf.tw135, undefined, undefined, undefined, undefined, buf.spec], linePairs(BINS))
  }
  const peaksOn = (pass: GPUComputePassEncoder, m: number) => {
    const params = paramsOf(0, 0, m)
    run(pass, pipes.partialPeaks, params, 16)
    run(pass, pipes.peaks, params, 1)
  }
  /** a pair's surface, its peaks and offered shifts, and its block scores, as measurement m; or the scores of shifts
   * the host wrote into measurement m's offered list (`given`) */
  const measure = (pass: GPUComputePassEncoder, a: number, b: number, m: number, given = false) => {
    if (!given) {
      const it = itemOf(0, 0, a, b, 0)
      ffRun(pass, ff.cross, [inverseBatch, it, buf.perm135, buf.tw135, undefined, undefined, undefined, undefined, buf.cross, buf.spec, buf.spec], linePairs(BINS))
      ffRun(pass, ff.inverse, [inverseBatch, it, buf.perm240, buf.tw240, undefined, undefined, undefined, undefined, buf.cross, undefined, undefined, buf.surface], linePairs(LH))
      peaksOn(pass, m)
    }
    run(pass, pipes.blockScores, paramsOf(a, b, m), Math.ceil(BLOCKS / 64), MOST)
  }

  const frameBytes = (INFO + OFFER + MOST * 15) * 4
  const usage = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
  type Answer = PromiseWithResolvers<ArrayBuffer>
  let batch: { buffer: GPUBuffer, count: number, answers: Answer[], end: () => void } | undefined
  // A new group may open while a previous staging buffer is still mapping.
  const pendingGroups = new Set<(reason: unknown) => void>()

  /** Keep one submission per input. The last submission starts the shared read.
   * End a shorter group before waiting for the queue. Cancel discarded reads
   * without starting a new map or relying on a pending one to complete. */
  const frameGroup = (count: number, signal?: AbortSignal) => {
    signal?.throwIfAborted()
    if (batch || closed || !Number.isInteger(count) || count < 1 || count > AHEAD) throw new Error('Unexpected cut batch.')
    if (!source || clock || debug) return
    const buffer = device.createBuffer({ size: count * frameBytes, usage })
    const answers: Answer[] = []
    let released = false
    const release = () => {
      if (released) return
      released = true
      if (batch?.buffer === buffer) batch = undefined
      pendingGroups.delete(cancel)
      signal?.removeEventListener('abort', abort)
      buffer.destroy()
    }
    const cancel = (error: unknown) => {
      for (const answer of answers) answer.reject(error)
      release()
    }
    const abort = () => cancel(signal!.reason)
    const read = async () => {
      try {
        if (!answers.length) return
        await mapAsync(buffer, device.queue, GPUMapMode.READ)
        if (released) return
        const data = buffer.getMappedRange()
        stats.reads++
        for (let i = 0; i < answers.length; i++) answers[i]!.resolve(data.slice(i * frameBytes, (i + 1) * frameBytes))
      } catch (error) {
        cancel(error)
      } finally {
        release()
      }
    }
    const end = () => {
      if (batch?.buffer !== buffer) return
      batch = undefined
      void read()
    }
    batch = { count, buffer, answers, end }
    pendingGroups.add(cancel)
    signal?.addEventListener('abort', abort, { once: true })
    return { end, cancel }
  }
  const flushFrames = () => batch?.end()

  /** One submit made at once (no wait before it: a timestamp slot still being read leaves it untimed); its read-back
   * (or its work done) and its times taken in the background: the answer's promise. */
  const send = (kind: string, encode: (pass: GPUComputePassEncoder, encoder: GPUCommandEncoder) => void, reads: [GPUBuffer, number, number][], slot = clock?.takeNow()): Promise<ArrayBuffer> => {
    const w0 = performance.now()
    const encoder = device.createCommandEncoder()
    encoder.clearBuffer(buf.okBits)
    const pass = encoder.beginComputePass(slot ? { timestampWrites: slot.writes } : undefined)
    encode(pass, encoder)
    pass.end()
    slot?.encode(encoder)
    const size = reads.reduce((s, [, , n]) => s + n, 0)
    const group = kind === 'frame' ? batch : undefined
    if (group && size !== frameBytes) throw new Error('Unexpected cut result size.')
    const staging = group?.buffer ?? (size ? device.createBuffer({ size, usage }) : undefined)
    let times: Promise<[bigint, bigint]> | undefined
    let answer: Promise<ArrayBuffer>
    try {
      let at = group ? group.answers.length * frameBytes : 0
      for (const [b, offset, n] of reads) {
        encoder.copyBufferToBuffer(b, offset, staging!, at, n)
        at += n
      }
      device.queue.submit([encoder.finish()])
      stats.submits++
      times = slot?.read()
      if (group) {
        const result = Promise.withResolvers<ArrayBuffer>()
        answer = result.promise
        group.answers.push(result)
        if (group.answers.length === group.count) group.end()
      } else answer = staging
        ? mapAsync(staging, device.queue, GPUMapMode.READ).then(() => {
          const data = staging.getMappedRange().slice(0)
          stats.reads++
          return data
        }).finally(() => staging.destroy())
        : onSubmittedWorkDone(device.queue).then(() => new ArrayBuffer(0))
    } catch (error) {
      if (!group) staging?.destroy()
      throw error
    }
    return answer.then(async (data) => {
      const ms = performance.now() - w0
      stats.wall[kind] = (stats.wall[kind] ?? 0) + ms
      stats.longestSubmit = Math.max(stats.longestSubmit, ms)
      if (times) {
        const [t0, t1] = await times
        if (t1 >= t0) {
          const gms = Number(t1 - t0) / 1e6
          stats.gpu[kind] = (stats.gpu[kind] ?? 0) + gms
          stats.longestGpu = Math.max(stats.longestGpu, gms)
        }
      }
      return data
    })
  }
  /** A submit made at once and its answer awaited. No await may come between an op's writes (buf.scene, buf.offered) and
   * its submit: a frame pushed meanwhile would write over them first (wire1: waiting for a timestamp slot there let
   * frames given ahead change the cells' scene and the share's shifts on the 5090). A slot still being read leaves the
   * submit untimed. */
  const submit = async (kind: string, encode: (pass: GPUComputePassEncoder, encoder: GPUCommandEncoder) => void, reads: [GPUBuffer, number, number][]) => {
    // Compilation or a preceding read can outlast the scan's turn on the card.
    const wait = !closed && hold?.()
    if (wait) await wait
    if (closed) throw new Error('Closed')
    return send(kind, encode, reads)
  }

  // frames by index: their slots
  const slotOf = new Map<number, number>()
  const free = Array.from({ length: FRAMES }, (_, i) => FRAMES - 1 - i)
  const own = new Map<number, Mask>()
  const cellsOf = new Map<number, Cells>()
  const measured = new Map<string, Measured>()
  let pending: Input | undefined

  const offeredOf = (words: Int32Array, m: number): { peaks: Shift[], tops: Shift[], offered: Shift[] } => {
    const o = m * OFFER
    const count = words[o]!, found = words[o + 1]!, tops = words[o + TOPS]!
    if (count > MOST || tops > 75) throw new Error(`the cut finder offered ${count} shifts and ${tops} tops: over ${MOST} and 75`)
    largest.shifts = Math.max(largest.shifts, count)
    largest.tops = Math.max(largest.tops, tops)
    largest.measured++
    if (count > 28) largest.over28++
    const peaks = Array.from({ length: found }, (_, q): Shift => [words[o + 2 + 2 * q]!, words[o + 3 + 2 * q]!])
    const offered = Array.from({ length: count }, (_, q): Shift => [words[o + 8 + 2 * q]!, words[o + 9 + 2 * q]!])
    return { peaks, tops: Array.from({ length: tops }, (_, q): Shift => [words[o + TOPS + 1 + 2 * q]!, words[o + TOPS + 2 + 2 * q]!]), offered }
  }
  const okOf = (bits: Uint32Array, m: number, count: number) => bits.subarray(m * MOST * 15, (m * MOST + count) * 15)
  const tellsOf = (a: number, b: number) => {
    // Both masks start at byte zero. AND combines four neighbouring flags in either byte order.
    const x = new Uint32Array(own.get(a)!.buffer), y = new Uint32Array(own.get(b)!.buffer)
    const out = new Uint32Array(BLOCKS / 4)
    for (let i = 0; i < BLOCKS / 4; i++) out[i] = x[i]! & y[i]!
    return new Uint8Array(out.buffer)
  }
  // the offers and blocks at MATCH of the first n measurements (a frame reads one, a motion reads the four zooms)
  const results = (data: ArrayBuffer, at: number, n = 1) => ({
    offered: new Int32Array(data, at, n * OFFER),
    bits: new Uint32Array(data, at + n * OFFER * 4, n * MOST * 15),
  })
  const resultReads = (n = 1): [GPUBuffer, number, number][] => [[buf.offered, 0, n * OFFER * 4], [buf.okBits, 0, n * MOST * 15 * 4]]

  /** what the tests compare: the last frame's luma, textured blocks and pair measured, its surface and scores */
  const last = { luma: new Float32Array(0), surface: new Float32Array(0), scores: new Float32Array(0), own: new Uint8Array(0), measured: undefined as Measured | undefined }

  // a frame's submit, made the moment it is given (wire1: frame n + 1's work is queued before frame n's answer is read
  // back, so that the scan's read-backs overlap); its answer is read when the state asks for the frame
  const sent = new Map<number, { answer: Promise<ArrayBuffer>, paired: boolean }>()
  /** Frame n's measurements submitted now: its input written (the caller's bytes are its own again when this returns),
   * its small frame, luma, textured blocks, layout cells, transform and the pair it makes with frame n - 1. */
  const sendFrame = (n: number, input: Input) => {
    if (closed) throw new Error('Closed')
    if (source && input.kind !== source) throw new Error('Expected a native cut writer.')
    const s = free.at(-1)
    if (s === undefined) throw new Error('the cut finder holds too many frames')
    if (input.kind === 'rgba') device.queue.writeBuffer(inputBuffer(), 0, input.bytes)
    else if (input.kind === 'card') {
      const copy = device.createCommandEncoder(), to = inputBuffer()
      copy.copyBufferToBuffer(input.buffer, 0, to, 0, Math.min(input.buffer.size, to.size))
      device.queue.submit([copy.finish()])
    }
    else if (input.kind === 'small') device.queue.writeBuffer(buf.small, s * SMALL_WORDS * 4, input.data)
    else if (input.kind === 'luma') device.queue.writeBuffer(buf.lumas, s * LUMA * 4, input.data)
    const rgba = input.kind === 'rgba' || input.kind === 'card'
    const p = paramsOf(s, 0, 0, rgba ? input.repair : undefined)
    const before = slotOf.get(n - 1)
    const reads: [GPUBuffer, number, number][] = [[buf.info, s * INFO * 4, INFO * 4], ...resultReads()]
    if (debug) reads.push([buf.lumas, s * LUMA * 4, LUMA * 4], [buf.surface, 0, LUMA * 4], [buf.scores, 0, MOST * BLOCKS * 4])
    const answer = send('frame', (pass) => {
      if (input.kind === 'planes') input.encode(pass, buf.small, p)
      if (rgba) run(pass, pipes.smallRgba!, p, 240 / 16, Math.ceil(270 / 16))
      if (input.kind === 'rgba16') run(pass, pipes.smallFull!, p, 240 / 16, Math.ceil(270 / 16), undefined, input.buffer)
      if (input.kind !== 'luma') {
        run(pass, pipes.lumaHalf, p, LW / 16, Math.ceil(LH / 16))
        run(pass, pipes.highpass, p, LW / 16, Math.ceil(LH / 16))
      }
      run(pass, pipes.textured, p, Math.ceil(BLOCKS / 64))
      if (input.kind !== 'luma') run(pass, pipes.layoutCells, p, 3 * 6 * 8)
      forward(pass, s)
      if (before !== undefined) measure(pass, before, s, 0)
    }, reads)
    // A native writer can throw synchronously. Only a submitted frame owns a slot.
    free.pop()
    slotOf.set(n, s)
    // Losing the device can reject later reads before their turn, or stop judgment before it reaches them.
    void answer.catch(() => undefined)
    sent.set(n, { paired: before !== undefined, answer })
  }

  const frame = async (n: number): Promise<Mask> => {
    if (pending) {
      sendFrame(n, pending)
      pending = undefined
    }
    const given = sent.get(n)
    if (!given) throw new Error(`frame ${n} was not given`)
    sent.delete(n)
    const data = await given.answer
    stats.frames++
    const info = new Uint32Array(data, 0, INFO)
    const mask = new Uint8Array(info.subarray(0, BLOCKS))
    own.set(n, mask)
    cellsOf.set(n, new Float32Array(info.buffer.slice(BLOCKS * 4, INFO * 4)))
    const r = results(data, INFO * 4)
    if (debug) {
      const at = INFO * 4 + (OFFER + MOST * 15) * 4
      last.luma = new Float32Array(data.slice(at, at + LUMA * 4))
      last.surface = new Float32Array(data.slice(at + LUMA * 4, at + 2 * LUMA * 4))
      last.scores = new Float32Array(data.slice(at + 2 * LUMA * 4, at + 2 * LUMA * 4 + MOST * BLOCKS * 4))
    }
    last.own = mask
    last.measured = undefined
    if (given.paired) {
      const { peaks, tops, offered } = offeredOf(r.offered, 0)
      last.measured = { peaks, tops, offered, ok: okOf(r.bits, 0, offered.length), tells: tellsOf(n - 1, n) }
      measured.set(`${n - 1} ${n}`, last.measured)
    }
    return mask
  }

  /** the peaks, offered shifts and blocks at MATCH of the pair (a, b), measured once */
  const pairOf = async (a: number, b: number, kind: string): Promise<Measured> => {
    const key = `${a} ${b}`
    if (!measured.has(key)) {
      const data = await submit(kind, (pass) => measure(pass, slotOf.get(a)!, slotOf.get(b)!, 0), resultReads())
      const r = results(data, 0)
      const { peaks, tops, offered } = offeredOf(r.offered, 0)
      measured.set(key, { peaks, tops, offered, ok: okOf(r.bits, 0, offered.length), tells: tellsOf(a, b) })
    }
    return measured.get(key)!
  }

  const write = (m: number, shifts: Shift[]) =>
    device.queue.writeBuffer(buf.offered, m * OFFER * 4, Int32Array.from([shifts.length, 0, 0, 0, 0, 0, 0, 0, ...shifts.flat()]))

  const ops: Ops = {
    frame,
    judge: async (a, b, back) => judgeOf(await pairOf(a, b, 'judge'), back),
    alone: async (a, b, scene) => {
      const m = await pairOf(a, b, 'alone')
      const mine = scene ? own.get(a)!.map((v, i) => v & scene[i]!) : own.get(a)!
      return aloneOf(mine, m.ok)
    },
    motion: async (a, b) => {
      const first = await pairOf(a, b, 'motion')
      const [axes, zoomed] = await Promise.all([extra('two'), extra('zoomed')])
      const sa = slotOf.get(a)!, sb = slotOf.get(b)!
      const data = await submit('motion', (pass) => {
        run(pass, axes, paramsOf(sa, 0, 0), Math.ceil(BLOCKS / 64))
        run(pass, axes, paramsOf(sb, 0, 1), Math.ceil(BLOCKS / 64))
        REF.ZOOMS.forEach((_, j) => {
          run(pass, zoomed, paramsOf(sb, 0, ZOOM0 + j), LW / 16, Math.ceil(LH / 16), buf.places[j])
          forward(pass, ZOOM0 + j)
          measure(pass, sa, ZOOM0 + j, j)
        })
      }, [...resultReads(MEASURES), [buf.out, 0, 2 * BLOCKS * 4]])
      const r = results(data, 0, MEASURES)
      const twos = new Float32Array(data, (MEASURES * OFFER + MEASURES * MOST * 15) * 4, 2 * BLOCKS)
      const two = new Uint8Array(BLOCKS).map((_, i) => (Math.min(twos[i]!, twos[BLOCKS + i]!) >= f32(REF.TWO) ? 1 : 0))
      const zooms: Zoomed[] = Array.from({ length: MEASURES }, (_, m) => {
        const { peaks, offered } = offeredOf(r.offered, m)
        return { peaks, offered, ok: okOf(r.bits, m, offered.length) }
      })
      return motionOf(first.tells, two, [first, ...zooms])
    },
    share: async (c, d, motion: Motion) => shareOf(await pairOf(c, d, 'share'), motion, async (shifts) => {
      const sc = slotOf.get(c)!, sd = slotOf.get(d)!
      const j = REF.ZOOMS.findIndex((z) => z === motion[0])
      const zoomed = j < 0 ? undefined : await extra('zoomed')
      const data = await submit('share', (pass) => {
        write(0, shifts)
        if (zoomed) run(pass, zoomed, paramsOf(sd, 0, ZOOM0 + j), LW / 16, Math.ceil(LH / 16), buf.places[j])
        measure(pass, sc, j < 0 ? sd : ZOOM0 + j, 0, true)
      }, [[buf.okBits, 0, shifts.length * 15 * 4]])
      return new Uint32Array(data)
    }),
    layout: async (a, b) => layoutOf(cellsOf.get(a)!, cellsOf.get(b)!),
    cells: async (a, scene) => {
      const cells = await extra('cells')
      const data = await submit('cells', (pass) => {
        device.queue.writeBuffer(buf.scene, 0, Uint32Array.from(scene))
        run(pass, cells, paramsOf(slotOf.get(a)!), 3)
      }, [[buf.out, 0, 192 * 4]])
      const v = new Float32Array(data)
      return { colours: v.slice(0, 144), weights: Uint8Array.from(v.subarray(144, 192), (x) => (x >= 0.5 ? 1 : 0)) }
    },
    keep: (alive) => {
      const keep = new Set(alive)
      for (const [n, s] of slotOf) {
        // a frame given ahead (its answer not read yet) is the state's next
        if (keep.has(n) || sent.has(n)) continue
        slotOf.delete(n)
        own.delete(n)
        cellsOf.delete(n)
        free.push(s)
      }
      for (const k of measured.keys()) {
        const [a, b] = k.split(' ').map(Number)
        if (!keep.has(a!) || !keep.has(b!)) measured.delete(k)
      }
    },
  }

  /** the tests' reads of a frame's slot: its small frame, its `_two`, its luma zoomed by ZOOMS[j] */
  const peek = {
    cells: (n: number) => cellsOf.get(n)!,
    thumb: async () => new Float32Array(await submit('peek', () => undefined, [[buf.thumb, LUMA * 4, 3 * 54 * 96 * 4]])),
    /** the peaks kernel alone on a surface given (LH x LW): its peaks, their tops and the shifts offered */
    offer: async (surface: Float32Array) => {
      return offeredOf(new Int32Array(await submit('peek', (pass) => {
        device.queue.writeBuffer(buf.surface, 0, surface)
        peaksOn(pass, 0)
      }, [[buf.offered, 0, OFFER * 4]])), 0)
    },
    small: async (n: number) => new Uint16Array(await submit('peek', () => undefined, [[buf.small, slotOf.get(n)! * SMALL_WORDS * 4, SMALL_WORDS * 4]])),
    two: async (n: number) => {
      const two = await extra('two')
      return new Float32Array(await submit('peek', (pass) => run(pass, two, paramsOf(slotOf.get(n)!, 0, 0), Math.ceil(BLOCKS / 64)), [[buf.out, 0, BLOCKS * 4]]))
    },
    zoomed: async (n: number, j: number) => {
      const zoomed = await extra('zoomed')
      return new Float32Array(await submit('peek', (pass) =>
        run(pass, zoomed, paramsOf(slotOf.get(n)!, 0, ZOOM0 + j), LW / 16, Math.ceil(LH / 16), buf.places[j]), [[buf.lumas, (ZOOM0 + j) * LUMA * 4, LUMA * 4]]))
    },
  }
  const give = (input: Input) => { pending = input }
  const forget = () => {
    if (sent.size) throw new Error('the cut finder forgets frames whose answers are not read')
    for (const s of slotOf.values()) free.push(s)
    slotOf.clear()
    own.clear()
    cellsOf.clear()
    measured.clear()
    last.measured = undefined
    pending = undefined
  }
  const destroy = () => {
    if (closed) return
    closed = true
    for (const cancel of pendingGroups) cancel(new DOMException('Closed', 'AbortError'))
    sent.clear()
    groups.clear()
    for (const b of Object.values(buf)) for (const x of Array.isArray(b) ? b : [b]) x?.destroy()
    for (const b of [...params.values(), ...items.values(), forwardBatch, inverseBatch]) b.destroy()
    // A timed standalone scan can close with a query still mapped. The pool waits for it.
    void clock?.destroy()
  }
  return { ops, give, frameGroup, flushFrames, send: sendFrame, forget, destroy, stats, last, peek, largest }
}


/** What a frame's verdict tells the loop: whether a shot starts at it (`cut`: by the rule, or by construction at the
 * scan's first frame; `found`: by the rule), the pair it closed, and the shot it finishes: frames [a, b] of the file
 * (its last the frame before this one), `whole` when its first frame is a cut the rule found or one known when the
 * scan was started there (a bound of a shot in the record). */
export type Verdict = { n: number, cut: boolean, found: boolean, pair: Pair | null, rich: number, finished?: { frames: [number, number], whole: boolean } }

/** Frames the scan may be given ahead of their verdicts: their submits overlap their read-backs (each a slot of the 20,
 * the state holding at most eleven). */
export const AHEAD = 6

/** The one entry: frames of the file in order from the frame of the last `restart`, each judged at once. `push` makes
 * the frame's submit before it returns (the bytes are the caller's again then) and answers once the frame is judged;
 * up to AHEAD frames may be pushed before the first of them is answered (wire1: the scan's wall was its read-back, a
 * frame at a time). The verdicts come in order and none changes after. A shot's first frame is a cut found by the
 * reference's rule, but for the frame of a `restart` (a seek, a refused range, the file's first frame): the scan starts there as the reference starts a range, and that frame is a cut only by construction (unless
 * the caller knows it is one). `hold` is waited on before each frame is judged (the player's word).
 * `decisionsOnly` allows an unused camera or overlay measurement to stay null outside diagnostics. */
export const cutScan = async (g: Gpu, debug = false, hold?: () => Promise<void> | undefined, source?: 'planes', decisionsOnly = false) => {
  const on = await cutsOn(g, debug, source, hold)
  on.ops.decisionsOnly = decisionsOnly && !debug
  let state: State = start()
  let first = 0, given = 0, waiting = 0
  let open: { at: number, whole: boolean } | undefined
  let chain: Promise<unknown> = Promise.resolve()
  const answered = () => { waiting-- }
  /** frames `at` on; `whole`: frame `at` is a cut known already (a bound of a shot in the record) */
  const restart = (at: number, whole = false) => {
    if (waiting) throw new Error('the cut finder restarted with frames not answered: await idle() first')
    on.forget()
    state = start()
    first = at
    given = 0
    open = { at, whole }
  }
  /** frame `first + given` given; its verdict once it is judged */
  const push = (input: Input): Promise<Verdict> => {
    if (waiting >= AHEAD) throw new Error(`the cut finder was given more than ${AHEAD} frames ahead`)
    const k = given
    on.send(k, input)
    given++
    waiting++
    const judged = chain.then(async (): Promise<Verdict> => {
      const h = hold?.()
      if (h) await h
      const r = await step(state, on.ops)
      state = r.state
      const n = first + k
      const found = r.cut && k > 0
      let finished: Verdict['finished']
      if (found) {
        if (open) finished = { frames: [open.at, n - 1], whole: open.whole }
        open = { at: n, whole: true }
      }
      return { n, cut: r.cut, found, pair: r.pair, rich: r.rich, finished }
    })
    // Observe both outcomes immediately. Keep the original rejection for the caller and all following frames.
    void judged.then(answered, answered)
    chain = judged
    return judged
  }
  /** every frame given judged */
  const idle = async () => { on.flushFrames(); await chain.catch(() => undefined) }
  /** the shot open when the reading stops at frame `last` (the file's end): whole only if the file ends there */
  const end = (last: number): Verdict['finished'] => (open === undefined ? undefined : { frames: [open.at, last], whole: open.whole })
  return { push, frameGroup: on.frameGroup, restart, idle, end, waiting: () => waiting, stats: on.stats, last: on.last, largest: on.largest, destroy: on.destroy }
}
