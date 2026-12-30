/** The tab's first pictures (spec 6): frames in a store on the card, a moved shot's output made from the store and a
 * plan the host makes (host.ts), its codes left in a buffer the caller owns, and a canvas that shows them. */

import type { Gpu } from '../device.ts'
import type { Weighted } from '../submit.ts'
import type { Kept, Move, Plan, Positions, Sampling, Way } from './host.ts'
import type { Repair } from '../source/host.ts'

import { compute, eachOf, moduleOf, oncePerDevice } from '../device.ts'
import { cellSize, largePicture, REFERENCE, type Size } from '../source/size.ts'
import { repairMatrix, scale16Of, UNIT, units16 } from '../source/host.ts'
import { DISPLAY, FAR, GAIN, MOST_STEPS, NEAR32, RING, positionsOf, sidesOf, sxOf, syOf } from './host.ts'
import { CANDIDATES, drawShader, liveShader, READINGS, renderShader, smearShader } from './shaders.ts'
import { ZOOM_WORDS, zoomWeights } from './weights.ts'

/** Frames live on the card in a texture array of LAYERS layers, frame n in layer n mod LAYERS: an output reads frames
 * within FAR (12) of its time, so 25 are live. */
export const LAYERS = 32
// At UHD each extra slot costs another 16 MiB. Keep exactly the full lookback and lookahead.
const layersOf = (size: Size) => largePicture(size) ? 2 * FAR + 1 : LAYERS
export const MOVE_WORDS = 36
const CANDIDATE_WORDS = 4 + 2 * MOVE_WORDS
/** The plan's words up to those of a kept graphic (render.wgsl `beside`, `zone`), which only its own plans write. */
const READINGS_AT = 8 + MOVE_WORDS + CANDIDATES * CANDIDATE_WORDS
const KEPT_AT = READINGS_AT + READINGS * (8 + MOVE_WORDS)
const ZONE_AT = KEPT_AT + 2 * CANDIDATE_WORDS
const PLAN_WORDS = ZONE_AT + 256
// One sample position per column and row, followed by three words per side coordinate.
const layoutOf = ({ width, height }: Size) => {
  const POSITIONS = width + height
  return { POSITIONS, POSITION_WORDS: (READINGS + CANDIDATES + 3) * POSITIONS }
}
/** The border's judging (render.wgsl `tally`): 12 words, then 4 a frame's offset from n (25 of them) and side. */
const TALLY_WORDS = 12 + 4 * 4 * 25
/** Plans in flight by default (the player's): every job written before a submit needs its own slot, since writeBuffer
 * lands before the submit runs. */
export const SLOTS = 32

/** A move as render.wgsl's Move (36 words from `at`, through three views of one buffer): `rect` the output pixels it
 * shows when known (`shows` then reads it), `inner` a rectangle a zoom surely shows, `own` the lead's thin sides
 * in bits 0 to 3, a request to measure the open edge in bit 4 and the gate's reach addresses above them. */
export const writeMove = (u: Uint32Array, f: Float32Array, i: Int32Array, at: number, m: Move, rect?: [number, number, number, number], inner?: [number, number, number, number], own = 0) => {
  const general = !m.translation
  u[at] = general ? 1 : 0
  u[at + 1] = m.y.whole ? 1 : 0
  u[at + 2] = m.x.whole ? 1 : 0
  u[at + 3] = rect ? 1 : 0
  i[at + 4] = m.y.base
  i[at + 5] = m.x.base
  if (rect) i.set(rect, at + 6)
  else if (inner) {
    i.set(inner, at + 6)
    u[at + 10] = 1
  }
  u[at + 11] = own
  if (general) {
    // A zoom makes its weights per pixel. Use its unused row for the low parts of e = r - identity.
    for (let k = 0; k < 8; k++) f[at + 12 + k] = m.r[k]! - (k === 0 || k === 4 ? 1 : 0) - m.e[k]!
  } else f.set(m.y.w, at + 12)
  f.set(m.x.w, at + 20)
  f.set(m.e, at + 28)
}

export type Source = 'reference' | 'tab'
type Store = Source | 'i420'
type Mode = Store | 'display'

/** The bytes `engine(g, source, table, slots)` allocates (its `bytes`), from the sizes alone, before anything is made:
 * the store's texture and every buffer it owns. */
export const engineBytes = (source: Store, slots = SLOTS, size: Size = REFERENCE) => {
  const { width: W, height: H } = size
  const { POSITION_WORDS } = layoutOf(size)
  const reference = source !== 'tab'
  const store = source === 'i420' ? cellSize(size) : size
  const sized = (bytes: number) => Math.max(16, Math.ceil(bytes / 16) * 16)
  return store.width * store.height * layersOf(size) * (reference ? 8 : 4)
    + sized(((reference ? 65536 : 256) + ZOOM_WORDS) * 4) + 80 + (source === 'i420' ? 4 : 5) * sized(W * H * 16) + sized(TALLY_WORDS * 4) + 6 * 16
    + slots * sized((PLAN_WORDS + POSITION_WORDS) * 4)
}

const STORAGE = 0x80, COPY_DST = 0x08, COPY_SRC = 0x04, UNIFORM = 0x40

const DRAW_PASSES = ['prepare', 'rows', 'columns', 'zoom', 'clearTally', 'clearRefused', 'need', 'judge', 'fill', 'borderA', 'borderB', 'compare', 'label', 'keep'] as const
const DISPLAY_PASSES = DRAW_PASSES.filter(name => name !== 'clearRefused')
const PASSES = [...DRAW_PASSES, 'codes', 'repeated', 'u16s', 'u16s:repeat'] as const

/** What `engine` runs, and their one bind group layout: an engine made per attempt costs its buffers only. A caller can
 * ask for it ahead of the first attempt. Not device.ts's `pipeline`: its pipelines have layout 'auto'. */
export const enginePipes = oncePerDevice(async (device, source: Mode, size: Size) => {
  const reference = source !== 'tab'
  const raster: Record<string, number> = size.width === REFERENCE.width && size.height === REFERENCE.height ? {} : { W: size.width, H: size.height }
  if (source === 'i420' || source === 'display') raster.PACKED_420 = 1
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
      { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: 4, buffer: { type: 'uniform' } },
      { binding: 3, visibility: 4, buffer: { type: 'read-only-storage' } },
      ...[5, 6, 7, 8, 9, 10].map((binding) => ({ binding, visibility: 4, buffer: { type: 'storage' as const } })),
    ],
  })
  const module = await moduleOf(device, 'render.wgsl', renderShader)
  const common = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const pipes = await eachOf(source === 'display' ? DISPLAY_PASSES : PASSES, (label) => {
    const [entryPoint, repeat] = label.split(':')
    return compute(device, {
      label, layout: common,
      compute: { module, entryPoint, constants: { REFERENCE: reference ? 1 : 0, ...raster, ...(repeat && { REPEAT: 1 }) } },
    })
  })
  return { layout, pipes }
})

/** The engine on one device: its pipelines made once a device and source, its store and buffers its own. `source`
 * 'reference': frames are the reference's uint16 (rgba16uint, read through its own to_float table, given as `table`);
 * 'i420': lossless 2 by 2 cells for display pictures, read through the same colour filter and table.
 * 'tab': the bytes VideoFrame.copyTo gives (rgba8uint), put right by `repair`. `slots`: the jobs that may be written
 * before their submit (a job written past them is refused when it is encoded, never run on another job's plan).
 * `beforeAllocate` can throw after compilation to stop an expired request before it takes a frame store.
 * `destroy` frees every buffer and the texture it made (`bytes` of them), but not the buffers `buffer` gives: those are
 * the caller's. After it, every call that would touch the card throws. */
export const engine = (g: Gpu, source: Store, table?: Float32Array, slots = SLOTS, size: Size = REFERENCE, beforeAllocate?: () => void) =>
  makeEngine(g, source, table, slots, size, beforeAllocate)

/** Direct canvas playback uses the compact store and never writes an output buffer. */
export const displayEngine = async (g: Gpu, size: Size, beforeAllocate?: () => void) => {
  const { inStore, forget, putCells, prepare, outputDirect, destroy, sides } = await makeEngine(g, 'display', units16(), 2, size, beforeAllocate)
  return { inStore, forget, putCells, prepare, outputDirect, destroy, prepared: sides.P }
}

const makeEngine = async (g: Gpu, mode: Mode, table: Float32Array | undefined, slots: number, size: Size, beforeAllocate?: () => void) => {
  const source = mode === 'display' ? 'i420' : mode
  const { device } = g
  const { width: W, height: H } = size
  const { POSITIONS, POSITION_WORDS } = layoutOf(size)
  const raster: [number, number] = [H, W]
  const RING_GROUPS = Math.ceil(RING * Math.max(W, H) / 256)
  const reference = source !== 'tab'
  if (!Number.isInteger(slots) || slots < 1) throw new Error(`render: ${slots} plan slots`)
  const values = reference ? table! : UNIT
  // (slice 6, step 8a) before anything is made: a throw after the store was made would leave it allocated
  if (values?.length !== (reference ? 65536 : 256)) throw new Error('render: the table of values has the wrong length')
  const { layout, pipes } = await enginePipes(device, mode, size)
  beforeAllocate?.()

  const per = reference ? 8 : 4
  const layers = layersOf(size)
  const { width, height } = source === 'i420' ? cellSize(size) : size
  const store = device.createTexture({
    size: [width, height, layers], format: source === 'i420' ? 'rg32uint' : reference ? 'rgba16uint' : 'rgba8uint',
    usage: 0x02 /* COPY_DST */ | 0x04 /* TEXTURE_BINDING */ | (source === 'i420' ? 0x08 /* STORAGE_BINDING */ : 0),
  })
  const view = store.createView({ dimension: '2d-array' })
  const inStore = new Int32Array(layers).fill(-1)
  const buffer = (size: number, usage = STORAGE | COPY_DST | COPY_SRC) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage })
  const weights = zoomWeights()
  const unit16 = scale16Of(values)
  const tableBuffer = buffer(values.byteLength + weights.byteLength)
  device.queue.writeBuffer(tableBuffer, 0, values)
  device.queue.writeBuffer(tableBuffer, values.byteLength, weights)
  const colour = buffer(80, UNIFORM | COPY_DST)
  const picture = () => buffer(W * H * 16)
  // On display the temporary filter and graphic labels are finished before
  // filling any border. The full engine keeps the border for diagnostic reads.
  const P = picture(), tmp = picture(), movedBuffer = picture()
  const sideV = source === 'i420' ? tmp : picture(), sideN = picture()
  const dummies = Array.from({ length: 6 }, () => buffer(16))
  // `job`: the last job written into the slot, so that a job sees at its encoding whether its plan is still there
  const plans = Array.from({ length: slots }, () => ({
    plan: buffer((PLAN_WORDS + POSITION_WORDS) * 4), job: 0,
    groups: new Map<string, { src?: GPUBuffer, bind: GPUBindGroup }>(),
  }))
  const tally = buffer(TALLY_WORDS * 4)
  // writeBuffer copies the source at the call. Only the destination must survive until submission.
  const positions = new Float32Array(POSITION_WORDS)
  const words = new ArrayBuffer(PLAN_WORDS * 4)
  const u = new Uint32Array(words), f = new Float32Array(words), i = new Int32Array(words)
  let slot = 0, jobs = 0
  // (in the order the player's engine has always destroyed them: tests/render/calls.test.ts holds it)
  const owned = [tableBuffer, colour, P, tmp, movedBuffer, ...(sideV === tmp ? [] : [sideV]), sideN, tally, ...dummies, ...plans.map((x) => x.plan)]
  const bytes = width * height * layers * per + owned.reduce((sum, b) => sum + b.size, 0)
  let destroyed = false
  const alive = () => {
    if (destroyed) throw new Error('render: the engine was destroyed')
  }

  /** The repair of the tab's frames (ignored for the reference's). */
  const setColour = (repair?: Repair) => {
    alive()
    const data = new Float32Array(20)
    if (repair && !reference) {
      const { m, o } = repairMatrix(repair)
      data.set([...m[0]!, 0, ...m[1]!, 0, ...m[2]!, 0, ...o, 0])
    }
    data.set([GAIN, DISPLAY, 0, unit16], 16)
    device.queue.writeBuffer(colour, 0, data)
  }
  setColour(undefined)

  /** Frame `n` into its layer, tightly packed in the store's format. */
  const put = (n: number, data: Uint8Array | Uint16Array) => {
    alive()
    const layer = n % layers
    device.queue.writeTexture({ texture: store, origin: [0, 0, layer] }, data, { bytesPerRow: width * per, rowsPerImage: height }, [width, height, 1])
    inStore[layer] = n
  }
  /** Submit one history copy, including the conversion when supplied.
   * Publish the layer only after the command has entered the queue. */
  const putFromCard = (n: number, from: GPUBuffer | ((encoder: GPUCommandEncoder) => GPUBuffer)) => {
    alive()
    const layer = n % layers
    const encoder = device.createCommandEncoder()
    const bytesPerRow = Math.ceil(width * per / 256) * 256
    inStore[layer] = -1
    const buffer = typeof from === 'function' ? from(encoder) : from
    encoder.copyBufferToTexture({ buffer, bytesPerRow, rowsPerImage: height }, { texture: store, origin: [0, 0, layer] }, [width, height, 1])
    device.queue.submit([encoder.finish()])
    inStore[layer] = n
  }
  const destinations: GPUTextureView[] = []
  /** Queue the compact picture directly into its layer before publishing the new frame number. */
  const putCells = (n: number, write: (target: GPUTextureView) => void) => {
    alive()
    if (source !== 'i420') throw new Error('render: packed cells require I420 history')
    const layer = n % layers
    const target = destinations[layer] ??= store.createView({ dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1 })
    inStore[layer] = -1
    write(target)
    inStore[layer] = n
  }
  /** Nothing in the store any more: a new shot or range whose frames are numbered from 0 again. */
  const forget = () => inStore.fill(-1)
  const layerOf = (n: number) => {
    const layer = n % layers
    if (inStore[layer] !== n) throw new Error(`render: frame ${n} is not in the store (layer ${layer} holds ${inStore[layer]})`)
    return layer
  }

  /** Whether the lead's move of an output is no move at all: P is then the moved picture. */
  const still = (plan: Plan) => plan.lead.translation && plan.lead.x.whole && plan.lead.y.whole && plan.lead.x.base === 0 && plan.lead.y.base === 0

  // Only the compact display finishes a shift at the point of use. The checks
  // read a complete moved buffer and a graphic must be repaired before display.
  const finalAxis = (p: Plan) => source === 'i420' && !p.kept && p.lead.translation && !still(p)
    ? p.lead.x.whole ? 4 : 2
    : 0
  const pictureOf = (p: Plan) => still(p) || (finalAxis(p) !== 0 && (p.lead.x.whole || p.lead.y.whole)) ? P : movedBuffer

  /** The plan's words, into the next slot; `n` the frame whose layer is `plan.layer`. A plan's frames are its shot's,
   * the store's are `base` + those. */
  const writePlan = (n: number, plan?: Plan, tau = 0, base = 0, reach = 0, leadOnly = false, kept = plan?.kept, borderFlags = 0) => {
    alive()
    const s = plans[slot]!
    slot = (slot + 1) % slots
    s.job = ++jobs
    if (plan && (plan.candidates.length + (plan.borderHistory?.length ?? 0) > CANDIDATES || plan.readings.length > READINGS)) {
      throw new Error('render: too many candidates or readings')
    }
    const count = kept ? PLAN_WORDS : !plan ? 4 : leadOnly ? 8 + MOVE_WORDS : READINGS_AT + plan.readings.length * (8 + MOVE_WORDS)
    u.fill(0, 0, count)
    f[1] = tau
    f[2] = NEAR32
    u[3] = layerOf(base + n)
    kept?.beside.forEach((b, k) => {
      const at = KEPT_AT + k * CANDIDATE_WORDS
      u[at] = layerOf(base + b.m)
      i[at + 1] = b.m - n
      if (b.move) writeMove(u, f, i, at + 4, b.move)
      writeMove(u, f, i, at + 4 + MOVE_WORDS, b.judge)
    })
    if (kept) u.set(kept.zone, ZONE_AT)
    if (plan) {
      if (plan.borderHistory) for (const { m } of plan.borderHistory) layerOf(base + m)
      u[6] = finalAxis(plan) | borderFlags
      u[4] = plan.candidates.length
      u[5] = plan.readings.length
      writeMove(u, f, i, 8, plan.lead, plan.rect, plan.inner, plan.own | (plan.measureEdge ? 16 : 0) | reach)
      if (leadOnly) {
        device.queue.writeBuffer(s.plan, 0, words, 0, count * 4)
        return { plan: s.plan, slot: s, job: s.job }
      }
      // Only separable moves read a table. Repeated identity readings share one.
      const offsets = new Map<Positions, number>()
      let end = 0
      const append = (at: number, { positions: p, positionMatrix }: Sampling) => {
        if (!p && !positionMatrix) return
        u[at] = 1
        const prior = p && offsets.get(p)
        u[at + 1] = prior ?? end
        if (prior !== undefined) return
        if (p) {
          positions.set(p.xs, end)
          positions.set(p.ys, end + W)
          offsets.set(p, end)
        } else positionsOf(positionMatrix!, raster, positions.subarray(end))
        end += POSITIONS
      }
      plan.candidates.forEach((c, k) => {
        const at = 8 + MOVE_WORDS + k * CANDIDATE_WORDS
        u[at] = layerOf(base + c.m)
        i[at + 1] = c.m - plan.n
        append(at + 2, c)
        writeMove(u, f, i, at + 4, c.move, c.rect)
        writeMove(u, f, i, at + 4 + MOVE_WORDS, c.judge, c.reach)
      })
      plan.readings.forEach((r, k) => {
        const at = READINGS_AT + k * (8 + MOVE_WORDS)
        u[at] = layerOf(base + r.frame)
        u[at + 1] = r.kind === 'own' ? 0 : r.kind === 'stands' ? 1 : 2
        u[at + 2] = r.frame === plan.n && r.track === plan.leadTrack ? 1 : 0
        append(at + 3, r)
        writeMove(u, f, i, at + 8, r.move)
      })
      if (plan.sides || plan.sideMatrix) {
        u[6]! |= 1
        u[7] = end
        if (plan.sides) {
          positions.set(plan.sides.x, end)
          positions.set(plan.sides.y, end + 3 * W)
        } else sidesOf(plan.sideMatrix!, raster, positions.subarray(end))
        end += 3 * POSITIONS
      }
      if (end) device.queue.writeBuffer(s.plan, PLAN_WORDS * 4, positions, 0, end)
    }
    device.queue.writeBuffer(s.plan, 0, words, 0, count * 4)
    return { plan: s.plan, slot: s, job: s.job }
  }
  type Written = ReturnType<typeof writePlan>
  /** Checked as a job is encoded: its submit runs on the slot's plan as it is then. */
  const current = (s: Written) => {
    alive()
    if (s.slot.job !== s.job) throw new Error(`render: more than ${slots} jobs written before this one was encoded: its plan slot holds a later one's`)
  }

  const group = (s: { plan: GPUBuffer }, b: { src?: GPUBuffer, dst?: GPUBuffer, moved?: GPUBuffer, v?: GPUBuffer, n?: GPUBuffer, out?: GPUBuffer }) =>
    device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: view },
        { binding: 1, resource: { buffer: tableBuffer } },
        { binding: 2, resource: { buffer: colour } },
        { binding: 3, resource: { buffer: s.plan } },
        ...[b.src, b.dst, b.moved, b.v, b.n, b.out].map((x, k) => ({ binding: 5 + k, resource: { buffer: x ?? dummies[k]! } })),
      ],
    })
  // Each use of a slot has fixed working buffers except for the caller's
  // reach table on a border pass. Never cache an external output target.
  const bindingsFor = (s: Written) => (name: string, b: Parameters<typeof group>[1]) => {
    let held = s.slot.groups.get(name)
    if (!held || held.src !== b.src) {
      held = { src: b.src, bind: group(s, b) }
      s.slot.groups.set(name, held)
    }
    return held.bind
  }
  type Entry = keyof typeof pipes
  const run = (pass: GPUComputePassEncoder, entry: Entry, bindGroup: GPUBindGroup, groups: [number, number?, number?]) => {
    pass.setPipeline(pipes[entry])
    pass.setBindGroup(0, bindGroup)
    pass.dispatchWorkgroups(...groups)
  }
  const frame16: [number, number] = [Math.ceil(W / 16), Math.ceil(H / 16)]

  /** The working values of frame n into P: once a source frame. The border's judging starts afresh with it (a frame's
   * judging holds for every output of frame n, render.wgsl), and so do the marks of a graphic that keeps its place.
   * Set copied only when the immediately preceding lighting proof wrote this entire drawing to P. */
  const prepare = (n: number, base = 0, kept?: Kept, copied = false): Weighted => {
    const s = writePlan(n, undefined, 0, base, 0, false, kept)
    const buffers = bindingsFor(s)
    const bindGroup = !copied && buffers('prepare', { dst: P })
    const clear = buffers('clear', { out: tally })
    const marks = kept ? buffers('marks', { src: P, dst: tmp, out: tally }) : undefined
    return (pass) => {
      current(s)
      if (bindGroup) run(pass, 'prepare', bindGroup, frame16)
      run(pass, 'clearTally', clear, [Math.ceil(TALLY_WORDS / 256)])
      if (marks) for (const entry of ['compare', 'label'] as const) run(pass, entry, marks, frame16)
    }
  }

  /** One moved output (P must hold frame plan.n), its codes into `target` (W x H words). */
  const output = (plan: Plan, tau: number, target: GPUBuffer, base = 0): Weighted => outputOn(plan, tau, target, base).job

  // The projected bounds retain every possible winner, including rounded ties.
  // Each separable coordinate is monotone, including a reversed axis.
  const borderSides = (plan: Plan, checkEmpty = false) => {
    if (!plan.candidates.length && !checkEmpty) return 0
    let sides = plan.projectedSides ?? 15
    const a = plan.sideMatrix
    if (a && plan.rect && !plan.sides && a[8] && Number.isFinite(a[8])) {
      const x = sxOf(a, 0), u = sxOf(a, W - 1), y = syOf(a, 0), v = syOf(a, H - 1)
      if (Number.isFinite(x) && Number.isFinite(u) && Number.isFinite(y) && Number.isFinite(v)) {
        sides = Number(Math.min(x, u) < 0) | (Number(Math.max(x, u) > W - 1) << 1)
          | (Number(Math.min(y, v) < 0) << 2) | (Number(Math.max(y, v) > H - 1) << 3)
      }
    }
    return sides & ~plan.own
  }

  type Reach = { buffer: GPUBuffer, at: number, counter: number }

  /** Return the job and its plan slot. The gate reads the moved picture and borderA's values and flags.
   * Display also needs the guarded edge. A buffer target gets the final packed codes.
   * `reach` records the filled pieces of the edge at word `at` and their count at word `counter`.
   * The gate can supply its own two-axis shift from P into moved before checking the border. */
  const outputOn = (plan: Plan, tau: number, target: GPUBuffer | 'gate' | 'display', base = 0, reach?: Reach,
    shift?: (pass: GPUComputePassEncoder, plan: GPUBuffer) => void) => {
    const packed = target !== 'gate' && target !== 'display'
    let address = 0
    if (reach) {
      const { at, counter } = reach
      if (!(at > 0 && at < 4 * 65536 && at % 4 === 0 && Number.isInteger(counter) && counter >= 0 && counter < 2048)) {
        throw new Error(`render: invalid reach addresses ${at}, ${counter}`)
      }
      address = ((at / 4) << 16) | (counter << 5)
    }
    const box = plan.rect ?? plan.inner
    const borderCount = box ? W * H - (box[1] - box[0]) * (box[3] - box[2]) : W * H
    // Even with no border samples to upload, the gate requires the entire frame history.
    if (target === 'gate' && !borderCount) {
      for (const c of plan.candidates) layerOf(base + c.m)
      for (const r of plan.readings) layerOf(base + r.frame)
    }
    const compact = mode === 'display' && target === 'display'
    const sides = (target === 'gate' || compact) && borderCount ? borderSides(plan) : undefined
    const flags = sides === undefined ? 0 : 8 | (sides << 4)
    // Without a supplier or a reach measurement, only the own-edge choice
    // uses the side table. Encode a constant choice only when all sides agree.
    const fixed = compact && sides === 0 && !plan.measureEdge && !plan.candidates.length &&
      plan.rect && plan.sideMatrix && !plan.sides && (!plan.own || borderSides(plan, true) === 0)
    const upload = fixed ? { ...plan, own: plan.own ? 15 : 0, sideMatrix: undefined } : plan
    const s = writePlan(plan.n, upload, tau, base, address, !packed && borderCount === 0, plan.kept, flags)
    const buffers = bindingsFor(s)
    const passes: [Entry, GPUBindGroup, [number, number?, number?]][] = []
    const moved = pictureOf(plan)
    const diagonal = target === 'gate' && plan.lead.translation && !plan.lead.x.whole && !plan.lead.y.whole ? shift : undefined
    if (moved !== P && !diagonal) {
      if (!plan.lead.translation) passes.push(['zoom', buffers('move', { src: P, dst: movedBuffer }), frame16])
      else if (finalAxis(plan) || (!packed && plan.lead.x.whole && plan.lead.x.base === 0)) passes.push(['rows', buffers('move', { src: P, dst: movedBuffer }), frame16])
      else if (!packed && plan.lead.y.whole && plan.lead.y.base === 0) passes.push(['columns', buffers('move', { src: P, dst: movedBuffer }), frame16])
      else passes.push(['rows', buffers('rows', { src: P, dst: tmp }), frame16], ['columns', buffers('columns', { src: tmp, dst: movedBuffer }), frame16])
    }
    if (borderCount) {
      // (the judging is held in the `out` binding, which the border's passes do not write otherwise)
      const b = buffers(moved === P ? 'stillBorder' : 'border', { src: reach?.buffer, moved, v: sideV, n: sideN, out: tally })
      const groups: [number] = [Math.ceil(borderCount / 256)]
      // the fill (render._single at 72d69fd): which candidates each side needs judged, their judging on the ring, the
      // fill a pixel at a time; then the guard
      if (sides === undefined) passes.push(['clearRefused', b, [1]])
      if (sides !== 0) {
        passes.push(['need', b, groups])
        if (sides === undefined) {
          const count = packed ? CANDIDATES : plan.candidates.length
          if (count) passes.push(['judge', b, [RING_GROUPS, count * 4]])
        } else {
          let count = 0
          for (let bits = sides; bits; bits &= bits - 1) count++
          const across = sides & 3 ? Math.min(RING, W) * H : 0
          const down = sides & 12 ? Math.min(RING, H) * W : 0
          passes.push(['judge', b, [Math.ceil(Math.max(across, down) / 256), plan.candidates.length, count]])
        }
        passes.push(['fill', b, groups])
      }
      passes.push(['borderA', b, groups])
      if (target !== 'gate') passes.push(['borderB', b, groups])
    }
    if (plan.kept && moved !== P) passes.push(['keep', buffers('keep', { src: P, moved, out: tally }), frame16])
    if (packed) passes.push(['codes', group(s, { moved, v: sideV, n: sideN, out: target }), frame16])
    const job: Weighted = [(pass) => {
      current(s)
      diagonal?.(pass, s.plan)
      for (const [entry, b, groups] of passes) run(pass, entry, b, groups)
    }, 1]
    return { job, plan: s.plan, current: () => current(s), moved, compute: !!diagonal || passes.length > 0 || finalAxis(plan) !== 0 }
  }

  /** Supply the final axis input and guarded border for the canvas. Only an
   * unmoved drawing with no border work is eligible for direct entry. */
  const outputDirect = (plan: Plan, tau: number, base = 0) => {
    const o = outputOn(plan, tau, 'display', base)
    return { ...o, job: o.compute ? o.job : undefined, colour, sideN }
  }

  /** The written picture after a packed or display output, as uint16 into `target` (W x H x 2 words). */
  const u16 = (plan: Plan, target: GPUBuffer, base = 0): Weighted => {
    const s = writePlan(plan.n, plan, 0, base)
    const moved = pictureOf(plan)
    const b = group(s, { moved, v: sideV, n: sideN, out: target })
    return (pass) => {
      current(s)
      run(pass, 'u16s', b, frame16)
    }
  }

  /** A repeated frame (P must hold it): its codes, or its uint16 values. */
  const repeated = (n: number, target: GPUBuffer, values = false, base = 0): Weighted => {
    const s = writePlan(n, undefined, 0, base)
    const b = group(s, { src: P, out: target })
    return (pass) => {
      current(s)
      run(pass, values ? 'u16s:repeat' : 'repeated', b, frame16)
    }
  }

  /** Frees what the engine made; again, nothing. */
  const destroy = () => {
    if (destroyed) return
    destroyed = true
    for (const b of owned) b.destroy()
    store.destroy()
  }

  return {
    put, putFromCard, putCells, inStore, forget, prepare, output, outputOn, outputDirect, u16, repeated, setColour, destroy,
    /** What the gate's passes and the tests read of the output just made: the border's side buffers (v and flags, then
     * near or what is written), the moved picture (P itself when the lead does not move: `movedOf`), P (frame n's
     * working values), the border's judging, and the store (frame m in layer `layerOf(m)`); `table` and `colour`, what
     * texel() reads a frame through. For compact display, movedOf supplies the input of the final axis. */
    sides: { v: sideV, n: sideN, moved: movedBuffer, tmp, P, tally, store: view, table: tableBuffer, colour, unit16 },
    movedOf: pictureOf,
    layerOf, buffer, source, bytes, slots,
  }
}
export type Engine = Awaited<ReturnType<typeof engine>>

const colours = { bt709: 0, bt601: 1, 'bt601-truncated': 2, 'bt709-srgb': 3, 'bt709-srgb-truncated': 4 }
type Colour = keyof typeof colours

type Drawn = [GPURenderPipeline, GPUBindGroup]
const cover = (encoder: GPUCommandEncoder, view: GPUTextureView, ...drawn: Drawn[]) => {
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] })
  for (const [pipe, group] of drawn) {
    pass.setPipeline(pipe)
    pass.setBindGroup(0, group)
    pass.draw(3)
  }
  pass.end()
}

const smearPipes = oncePerDevice(async (device, format: GPUTextureFormat) => {
  const module = await moduleOf(device, 'smear.wgsl', smearShader)
  const pipe = (entryPoint: string, writeMask: number) => device.createRenderPipelineAsync({
    layout: 'auto', vertex: { module, entryPoint: 'vertex' }, fragment: { module, entryPoint, targets: [{ format, writeMask }] },
    primitive: { topology: 'triangle-list' },
  })
  return Promise.all([pipe('smear', 0xf), pipe('mark', 0x8)])
})

/** Compile the blur passes without allocating a picture until the caller confirms the shot. */
export const compileSmear = async (g: Gpu) => {
  const { device } = g
  const format = navigator.gpu.getPreferredCanvasFormat()
  const [smearPipe, maskPipe] = await smearPipes(device, format)
  return (size: Size, prepared: GPUBuffer) => makeSmear(device, size, prepared, format, smearPipe, maskPipe)
}

/** Draw one finished picture into a temporary texture. Protect marks in the prepared drawing
 * before sampling that same texture along the camera path. Release the texture on destruction. */
export const smearer = async (g: Gpu, size: Size, prepared: GPUBuffer) => (await compileSmear(g))(size, prepared)

const makeSmear = (device: GPUDevice, size: Size, prepared: GPUBuffer, format: GPUTextureFormat, smearPipe: GPURenderPipeline, maskPipe: GPURenderPipeline) => {
  const light = `${format}-srgb` as GPUTextureFormat
  const texture = device.createTexture({
    size: [size.width, size.height], format, viewFormats: [light], usage: 0x10 /* RENDER_ATTACHMENT */ | 0x04 /* TEXTURE_BINDING */,
  })
  let allocated: GPUBuffer | undefined
  const destroy = () => { texture.destroy(); allocated?.destroy() }
  try {
    const way = allocated = device.createBuffer({ size: 16 + 48 * MOST_STEPS, usage: UNIFORM | COPY_DST })
    const drawn = (pipe: GPURenderPipeline, bound: [number, GPUBindingResource][]): Drawn => [pipe, device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: way } }, ...bound.map(([binding, resource]) => ({ binding, resource }))],
    })]
    const smear = drawn(smearPipe, [[2, texture.createView({ format: light })], [3, device.createSampler({ magFilter: 'linear', minFilter: 'linear' })]])
    const marks = drawn(maskPipe, [[4, { buffer: prepared }]])
    const words = new Float32Array(4 + 12 * MOST_STEPS)
    const head = new Uint32Array(words.buffer, 0, 4)
    const encode = (encoder: GPUCommandEncoder, onto: GPUTextureView, { steps, weights, stands, margin }: Way) => {
      head.set([steps.length, size.width, stands, margin])
      for (let k = 0; k < steps.length; k++) {
        const m = steps[k]!, base = 4 + 12 * k
        words[base] = m[0]!
        words[base + 1] = m[1]!
        words[base + 2] = m[2]!
        words[base + 3] = weights[k]!
        words[base + 4] = m[3]!
        words[base + 5] = m[4]!
        words[base + 6] = m[5]!
        words[base + 7] = 0
        words[base + 8] = m[6]!
        words[base + 9] = m[7]!
        words[base + 10] = m[8]!
        words[base + 11] = 0
      }
      device.queue.writeBuffer(way, 0, words, 0, 4 + 12 * steps.length)
      cover(encoder, onto, smear)
    }
    return { picture: texture.createView(), marks, encode, destroy }
  } catch (error) {
    destroy()
    throw error
  }
}
export type Smear = Way & { by: Awaited<ReturnType<typeof smearer>> }

const canvasOn = async (g: Gpu, canvas: HTMLCanvasElement | OffscreenCanvas, colorSpace: PredefinedColorSpace, live: boolean, size: Size = REFERENCE, beforeAllocate?: () => void) => {
  const { device } = g
  const context = canvas.getContext('webgpu') as GPUCanvasContext
  const format = navigator.gpu.getPreferredCanvasFormat()
  const configure = () => context.configure({ device, format, colorSpace, alphaMode: 'opaque' })
  const code = live ? liveShader(size) : drawShader
  const module = await moduleOf(device, 'draw.wgsl', code)
  const pipe = await device.createRenderPipelineAsync({
    layout: 'auto', vertex: { module, entryPoint: 'vertex' }, fragment: { module, entryPoint: live ? 'live' : 'fragment', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  })
  beforeAllocate?.()
  const layout = pipe.getBindGroupLayout(0)
  configure()
  let view: GPUBuffer
  try { view = device.createBuffer({ size: 32, usage: UNIFORM | COPY_DST }) }
  catch (error) { context.unconfigure(); throw error }
  const bind = (buffers: [number, GPUBuffer][]) => device.createBindGroup({
    layout, entries: [{ binding: 1, resource: { buffer: view } }, ...buffers.map(([binding, buffer]) => ({ binding, resource: { buffer } }))],
  })
  let last: Uint32Array<ArrayBuffer> | undefined
  const encode = (encoder: GPUCommandEncoder, group: GPUBindGroup, x0: number, y0: number, colour: Colour, smear?: Smear) => {
    // Firefox 161 clears the WebGPU configuration when an OffscreenCanvas transfers an ImageBitmap.
    if (context.getConfiguration?.() === null) configure()
    if (!last || last[2] !== x0 || last[3] !== y0 || last[4] !== colours[colour]) {
      const next = new Uint32Array([size.width, size.height, x0, y0, colours[colour]])
      device.queue.writeBuffer(view, 0, next)
      last = next
    }
    const onto = context.getCurrentTexture().createView()
    cover(encoder, smear?.by.picture ?? onto, [pipe, group], ...(smear?.stands ? [smear.by.marks] : []))
    smear?.by.encode(encoder, onto, smear)
  }
  return { encode, bind, format, destroy: () => { view.destroy(); context.unconfigure() } }
}

/** Show an output's codes in a canvas at the frame size or a view from (x0, y0). */
export const drawer = async (g: Gpu, canvas: HTMLCanvasElement | OffscreenCanvas, colorSpace: PredefinedColorSpace = 'srgb', size: Size = REFERENCE) => {
  const d = await canvasOn(g, canvas, colorSpace, false, size)
  const groups = new WeakMap<GPUBuffer, GPUBindGroup>()
  const show = (codes: GPUBuffer, x0 = 0, y0 = 0, colour: Colour = 'bt709') => {
    let group = groups.get(codes)
    if (!group) {
      group = d.bind([[0, codes]])
      groups.set(codes, group)
    }
    const encoder = g.device.createCommandEncoder()
    d.encode(encoder, group, x0, y0, colour)
    g.device.queue.submit([encoder.finish()])
  }
  return { show, format: d.format, unconfigure: d.destroy }
}

/** Finish one output in the same encoder that moved it. Submit before writing another view. */
export const directDrawer = async (g: Gpu, canvas: HTMLCanvasElement | OffscreenCanvas, size: Size = REFERENCE, beforeAllocate?: () => void) => {
  const d = await canvasOn(g, canvas, 'srgb', true, size, beforeAllocate)
  const groups = new WeakMap<GPUBuffer, Map<GPUBuffer, GPUBindGroup>>()
  const encode = (encoder: GPUCommandEncoder, out: ReturnType<Engine['outputDirect']>, colour: Colour = 'bt709', smear?: Smear) => {
    out.current()
    let slot = groups.get(out.plan)
    if (!slot) {
      slot = new Map()
      groups.set(out.plan, slot)
    }
    let group = slot.get(out.moved)
    if (!group) {
      group = d.bind([[0, out.moved], [2, out.colour], [3, out.plan], [4, out.sideN]])
      slot.set(out.moved, group)
    }
    d.encode(encoder, group, 0, 0, colour, smear)
  }
  return { encode, format: d.format, destroy: d.destroy }
}
