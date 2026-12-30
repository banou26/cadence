import type { Gpu, Power } from '../src/device.ts'
import type { Engine } from '../src/render/index.ts'
import type { MotionBlur, Moved, Plan } from '../src/render/host.ts'
import type { Track } from '../src/record/track.ts'
import type { Size } from '../src/source/size.ts'
import type { Weighted } from '../src/submit.ts'
import type { Kind } from '../src/source/index.ts'

import { bind, dispatch, open, pipeline, read, storage, uniform } from '../src/device.ts'
import { gateOn } from '../src/gate/card.ts'
import { H, unnormalized, W } from '../src/host.ts'
import { pacer } from '../src/pace.ts'
import { instantsOf, stepOf } from '../src/record/timeline.ts'
import { curveOf, inv3, matrixOf, mul, sample, taps } from '../src/record/track.ts'
import { BLUR_MODES, keptOf, moveOf, planOf, rgbOf, RING, shotOf, smearOf, sourcePlan, texelOf } from '../src/render/host.ts'
import { directDrawer, displayEngine, drawer, engine, smearer, writeMove } from '../src/render/index.ts'
import { zoomWeights } from '../src/render/weights.ts'
import { repairMatrix, repairOf, units16 } from '../src/source/host.ts'
import { cellsOn } from '../src/source/i420.ts'
import { i420Layout } from '../src/source/size.ts'
import { frameSource } from '../src/source/index.ts'
import { submitter, tally } from '../src/submit.ts'
import arithmetic from '../src/wgsl/arithmetic.wgsl?raw'
import { renderShader } from '../src/render/shaders.ts'
import { coverOf, frameAt, FRAMES, pictureAt, sizeOf, trackOf, zoneOf, type Scene } from '../tests/render/kept.ts'
import { still, translation, zoom } from '../tests/render/plans.ts'
import { parseShot } from './record.ts'
import { windowMost } from './windows.ts'
import { feedOf } from './source.ts'
import { golden, goldenFrame, goldenGz, goldenJson } from './golden.ts'

// The tab's first pictures held to the golden cases (tools/record.py case): a shot's frames as the reference read them
// into the store, every output made and compared with the reference's by its hashes, the outputs stored whole value by
// value with the border's map and the frame that filled each pixel. Every entry takes and returns JSON.

const FRAME16 = W * H * 3 * 2

const engines = new Map<string, Promise<{ g: Gpu, e: Engine, table?: Float32Array }>>()
const gpus = new Map<Power, Promise<Gpu>>()
const gpuOf = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

/** Check each pixel's bilinear sampling position against the host, including subpixel displacements at both borders. */
export const renderPositions = async (power: Power) => {
  const g = await gpuOf(power)
  const { device } = g
  const pipe = await pipeline(device, 'sample positions', arithmetic + `
    @group(0) @binding(0) var<storage, read_write> values: array<f32>;
    @group(0) @binding(1) var<uniform> zero: f32;
    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      let k = id.x;
      if (k >= arrayLength(&values)) { return; }
      let n = k % (W + H);
      let w = select(H, W, n < W);
      values[k] = samplePosition(i32(select(n - W, n, n < W)), vec2f(values[k], 0.0), f32(w - 1u), zero);
    }`)
  // Include exact halfway cases as well as motion smaller than an ulp at the far edge and shifts beyond the frame.
  const offsets = Float32Array.from({ length: (W + H) * 512 }, (_, k) => k < W + H ? 0 : Math.imul(k, 2654435761) / 2 ** (20 + ((k * 17) % 26)))
  const buffer = storage(device, offsets)
  const zero = uniform(device, new Float32Array(4))
  try {
    dispatch(device, pipe, bind(device, pipe, [buffer, zero]), [Math.ceil(offsets.length / 256)])
    const back = new Float32Array(await read(device, buffer, offsets.byteLength))
    let wrong = 0, largest = 0
    for (const [k, d] of offsets.entries()) {
      const i = k % (W + H)
      const want = i < W ? unnormalized(i + d, W) : unnormalized(i - W + d, H)
      if (back[k] !== want) {
        wrong++
        largest = Math.max(largest, Math.abs(back[k]! - want))
      }
    }
    return { wrong, largest, count: offsets.length, uncaptured: [...g.uncaptured] }
  } finally {
    buffer.destroy()
    zero.destroy()
  }
}

/** A projective move on a synthetic grid. Check both bilinear reads and all sixteen Lanczos weights against
 * positions calculated directly from the original double precision matrix. */
export const renderZoom = async (power: Power) => {
  const { device, uncaptured } = await gpuOf(power)
  const pipe = await pipeline(device, 'zoom weights', renderShader + `
    @compute @workgroup_size(256)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      let i = (id.x * 64109u) % (W * H);
      let x = i32(i % W);
      let y = i32(i / W);
      let p = readPosition(plan.lead, x, y);
      let k = kernelOf(plan.lead, x, y);
      let at = 5u * id.x;
      dst[at] = vec4f(p.x, p.y, f32(k.bx), f32(k.by));
      dst[at + 1u] = vec4f(k.wx[0], k.wx[1], k.wx[2], k.wx[3]);
      dst[at + 2u] = vec4f(k.wx[4], k.wx[5], k.wx[6], k.wx[7]);
      dst[at + 3u] = vec4f(k.wy[0], k.wy[1], k.wy[2], k.wy[3]);
      dst[at + 4u] = vec4f(k.wy[4], k.wy[5], k.wy[6], k.wy[7]);
    }`)
  const m = moveOf([1.0015079183, -6.1312323e-7, -1.44223234, 6.33344556e-6, 1.0014460123, -0.8113954520722141, 8.085243021930562e-8, -1.747166785384185e-8, 1])
  const words = new Float32Array(4096)
  writeMove(new Uint32Array(words.buffer), words, new Int32Array(words.buffer), 8, m)
  const weights = zoomWeights()
  const count = 32768
  const plan = storage(device, words), table = storage(device, 256 * 4 + weights.byteLength), dst = storage(device, count * 20 * 4)
  try {
    device.queue.writeBuffer(table, 256 * 4, weights)
    dispatch(device, pipe, bind(device, pipe, [undefined, table, undefined, plan, undefined, undefined, dst]), [count / 256])
    const back = new Float32Array(await read(device, dst, dst.size))
    let positions = 0, bases = 0, changed = 0, largest = 0
    const a = m.r
    for (let k = 0; k < count; k++) {
      const i = (k * 64109) % (W * H)
      const x = i % W, y = Math.floor(i / W)
      const q = a[6]! * x + a[7]! * y + a[8]!
      for (let axis = 0; axis < 2; axis++) {
        const j = 3 * axis
        const v = (a[j]! * x + a[j + 1]! * y + a[j + 2]!) / q
        const at = 20 * k
        if (back[at + axis] !== unnormalized(v, axis ? H : W)) positions++
        if (back[at + 2 + axis] !== Math.floor(v)) bases++
        for (const [t, want] of taps(v - Math.floor(v)).entries()) {
          const got = back[at + 4 + 8 * axis + t]!
          if (got !== want) changed++
          largest = Math.max(largest, Math.abs(got - want))
        }
      }
    }
    return { count, positions, bases, changed, largest, uncaptured: [...uncaptured] }
  } finally {
    plan.destroy()
    table.destroy()
    dst.destroy()
  }
}

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
const sha = async (b: Uint8Array) => hex(await crypto.subtle.digest('SHA-256', b as BufferSource))

const referenceEngine = (power: Power) => {
  const key = `reference ${power}`
  if (!engines.has(key)) {
    engines.set(key, (async () => {
      const g = await gpuOf(power)
      const table = new Float32Array(await golden('to_float.f32'))
      return { g, e: await engine(g, 'reference', table), table }
    })())
  }
  return engines.get(key)!
}

type Case = {
  fill?: 'own' | 'neighbour'
  set: string, shot: number, frames: [number, number], count: number, tau: number, zoom: boolean, stored: number[], floats: number[]
  record: unknown, outputs: { k: number, t: number, n: number, u16: string, codes: string, missing: number, translation: boolean }[]
}

const inCase = (set: string, shot: number, file: string) => `cases/${set}/${shot}/${file}`

const loadShot = async (set: string, shot: number) => {
  const c = await goldenJson<Case>(inCase(set, shot, 'case.json'))
  const record = parseShot(c.record)
  const ts = instantsOf(c.frames[0], record.first, record.outputs, stepOf([24000, 1001], [60000, 1001]))
  return { c, s: shotOf(record, c.fill), ts }
}

/** frame n of a case as 4 uint16 a pixel (R, G, B, 0) for the store */
const frameOf = (set: string, shot: number, n: number) => goldenFrame(inCase(set, shot, 'frames.u16'), n)

// what the card wrote as uint16 (two words a pixel) and as codes (one word), row major R G B
const hwc16 = (words: Uint32Array) => {
  const out = new Uint16Array(W * H * 3)
  for (let i = 0; i < W * H; i++) {
    out[3 * i] = words[2 * i]! & 0xffff
    out[3 * i + 1] = words[2 * i]! >>> 16
    out[3 * i + 2] = words[2 * i + 1]! & 0xffff
  }
  return out
}

// An output as the reference hashes it: R G B of every pixel as uint16, then as codes, without gaps. The card packs it:
// a loop over the pixels and copies of what is read back took half of the time here.
const PACKED = `
  @group(0) @binding(0) var<storage, read> wide: array<vec2u>;
  @group(0) @binding(1) var<storage, read> codes: array<u32>;
  @group(0) @binding(2) var<storage, read_write> packed: array<u32>;
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
    let p = 4u * id.x;
    for (var j = 0u; j < 4u; j += 2u) {
      let a = wide[p + j];
      let b = wide[p + j + 1u];
      let at = (p + j) / 2u * 3u;
      packed[at] = a.x;
      packed[at + 1u] = (a.y & 0xffffu) | (b.x << 16u);
      packed[at + 2u] = (b.x >> 16u) | (b.y << 16u);
    }
    let at = ${FRAME16 / 4}u + 3u * id.x;
    packed[at] = (codes[p] & 0xffffffu) | (codes[p + 1u] << 24u);
    packed[at + 1u] = ((codes[p + 1u] >> 8u) & 0xffffu) | (codes[p + 2u] << 16u);
    packed[at + 2u] = ((codes[p + 2u] >> 16u) & 0xffu) | (codes[p + 3u] << 8u);
  }`

/** The frames a plan reads: n, the fill's candidates, the readings' frames. */
const framesOf = (plan: Plan) => [...new Set([plan.n, ...plan.candidates.map((c) => c.m), ...plan.readings.map((r) => r.frame)])]

/** follow1: the border's judging of output k of a case (render.wgsl's tally): per frame judged and side, the ring's pixels
 * that lie inside the frame as the card counted them, and as the host counts them from the frame's judging positions
 * (frame n's RING outer columns or rows, read at M(m) M(n)^-1, inside where both its column and its row are). */
export const renderTally = async (power: Power, set: string, shot: number, k: number) => {
  const { g, e } = await referenceEngine(power)
  e.forget()
  const { s, ts } = await loadShot(set, shot)
  const plan = planOf(s, ts[k]!)
  for (const m of framesOf(plan)) e.put(m, (await frameOf(set, shot, m)).rgba)
  const sub = submitter(g, pacer())
  const t = tally()
  const target = e.buffer(W * H * 4)
  await sub.group('prepare', [e.prepare(plan.n)], t)
  await sub.group(plan.lead.translation ? 'pan' : 'zoom', [e.output(plan, s.tau, target)], t)
  const words = new Uint32Array(await sub.readBack(t, [[e.sides.tally, e.sides.tally.size]]))
  target.destroy()
  const count = (from: number, to: number, positions: Float32Array) => {
    let n = 0
    for (let i = from; i < to; i++) if (positions[i]! >= 0) n++
    return n
  }
  const rows: { m: number, side: number, card: number, host: number | null }[] = []
  for (const cand of plan.candidates) {
    const o = cand.m - plan.n + 12
    for (let side = 0; side < 4; side++) {
      if (!((words[5 + side]! >>> o) & 1)) continue
      const p = cand.positions
      const host = p ? (side < 2 ? count(side === 0 ? 0 : W - RING, side === 0 ? RING : W, p.xs) * count(0, H, p.ys) : count(0, W, p.xs) * count(side === 2 ? 0 : H - RING, side === 2 ? RING : H, p.ys)) : null
      rows.push({ m: cand.m, side, card: words[12 + 4 * (4 * o + side)]!, host })
    }
  }
  return { n: plan.n, refused: words[4], rows, uncaptured: [...g.uncaptured] }
}

type Detail = {
  k: number
  // values that differ from the reference's uint16, by where the pixel is: inside (frame n shows it), filled (missing,
  // neither bad nor a ghost in the reference's map), guarded (bad or a ghost); the largest difference of each
  differ: { inside: number, filled: number, guarded: number }
  largest: { inside: number, filled: number, guarded: number }
  over2: number
  // pixels whose map bit differs (1 missing, 2 bad, 4 ghost, 8 fits), and whose filling frame differs
  map: { missing: number, bad: number, ghost: number, fits: number }
  from: number
  // the float pictures, bit for bit: moved inside, and the image (render.at's) on the border
  moved?: number
  image?: number
}

/** One golden shot through the tab's engine fed the reference's own frames: every output's uint16 and codes by their
 * hashes; with `detail`, the outputs stored whole value by value. `only`: these outputs alone. */
export const renderCase = async (power: Power, set: string, shot: number, detail = true, only?: number[]) => {
  const { g, e } = await referenceEngine(power)
  const { device } = g
  e.forget()
  const { c, s, ts } = await loadShot(set, shot)
  const sub = submitter(g, pacer())
  const t = tally()
  const codesTarget = e.buffer(W * H * 4), u16Target = e.buffer(W * H * 8), packed = e.buffer(W * H * 9)
  const staging = device.createBuffer({ size: W * H * 9, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const pack = await pipeline(device, 'pack an output', PACKED), given = bind(device, pack, [u16Target, codesTarget, packed])
  const own: number[] = []
  let prepared = -1
  const unequal: number[] = [], codesUnequal: number[] = [], details: Detail[] = []
  const t0 = performance.now()
  let outputs = 0
  for (let k = 0; k < ts.length; k++) {
    if (only && !only.includes(k)) continue
    const plan = planOf(s, ts[k]!)
    own.push(plan.own)
    for (const m of framesOf(plan)) {
      if (e.inStore[m % 32] !== m) e.put(m, (await frameOf(set, shot, m)).rgba)
    }
    if (plan.n !== prepared) {
      await sub.group('prepare', [e.prepare(plan.n)], t)
      prepared = plan.n
    }
    const stored = detail && c.stored.includes(k)
    if (stored) {
      const encoder = device.createCommandEncoder()
      encoder.clearBuffer(e.sides.v)
      device.queue.submit([encoder.finish()])
    }
    await sub.group(plan.lead.translation ? 'pan' : 'zoom', [e.output(plan, s.tau, codesTarget)], t)
    await sub.group('u16', [e.u16(plan, u16Target)], t)
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass()
    pass.setPipeline(pack)
    pass.setBindGroup(0, given)
    pass.dispatchWorkgroups(W * H / 256)
    pass.end()
    encoder.copyBufferToBuffer(packed, 0, staging, 0, W * H * 9)
    device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const back = staging.getMappedRange()
    const [u16, codes] = await Promise.all([sha(new Uint8Array(back, 0, FRAME16)), sha(new Uint8Array(back, FRAME16))])
    const want = c.outputs[k]!
    if (u16 !== want.u16) unequal.push(k)
    if (codes !== want.codes) codesUnequal.push(k)
    outputs++
    if (stored) details.push(await compare(e, sub, t, set, shot, c, k, plan, new Uint16Array(back, 0, W * H * 3)))
    staging.unmap()
  }
  const ms = performance.now() - t0
  const settled = await sub.settle(t)
  for (const b of [codesTarget, u16Target, packed, staging]) b.destroy()
  return {
    info: g.info, set, shot, outputs, zoom: c.zoom, own, unequal, codesUnequal, details, ms, longestSubmit: settled.longestSubmit,
    longestGpu: settled.longestGpu, uncaptured: [...g.uncaptured],
  }
}

const compare = async (e: Engine, sub: ReturnType<typeof submitter>, t: ReturnType<typeof tally>, set: string, shot: number, c: Case, k: number, plan: Plan, ours: Uint16Array): Promise<Detail> => {
  const want = new Uint16Array(await golden(inCase(set, shot, `out/${k}.u16`)))
  const map = new Uint8Array(await goldenGz(inCase(set, shot, `out/${k}.map.gz`)))
  const from = new Int8Array(await goldenGz(inCase(set, shot, `out/${k}.from.gz`)))
  const back = await sub.readBack(t, [[e.sides.v, W * H * 16], [e.sides.n, W * H * 16]])
  const v = new Float32Array(back, 0, W * H * 4), vu = new Uint32Array(back, 0, W * H * 4)
  const nu = new Uint32Array(back, W * H * 16, W * H * 4)
  const d: Detail = {
    k, differ: { inside: 0, filled: 0, guarded: 0 }, largest: { inside: 0, filled: 0, guarded: 0 }, over2: 0,
    map: { missing: 0, bad: 0, ghost: 0, fits: 0 }, from: 0,
  }
  for (let i = 0; i < W * H; i++) {
    const where = from[i] === -128 ? 'inside' : (map[i]! & 6) ? 'guarded' : 'filled'
    for (let ch = 0; ch < 3; ch++) {
      const diff = Math.abs(ours[3 * i + ch]! - want[3 * i + ch]!)
      if (diff) {
        d.differ[where]++
        d.largest[where] = Math.max(d.largest[where], diff)
        if (diff > 2) d.over2++
      }
    }
    const flags = vu[4 * i + 3]!
    const missing = (flags & 32) !== 0
    const ourMap = (missing ? 1 : 0) | (missing && flags & 2 ? 2 : 0) | (missing && flags & 4 ? 4 : 0) | (missing && nu[4 * i + 3]! & 16 ? 8 : 0)
    const diffMap = ourMap ^ map[i]!
    if (diffMap & 1) d.map.missing++
    if (diffMap & 2) d.map.bad++
    if (diffMap & 4) d.map.ghost++
    if (diffMap & 8) d.map.fits++
    const came = (flags >>> 8) & 255
    const ourFrom = !missing ? -128 : came === 0 ? 127 : came - 64
    if (ourFrom !== from[i]) d.from++
  }
  if (c.floats.includes(k)) {
    const movedWant = new Float32Array(await golden(inCase(set, shot, `out/${k}.moved.f32`)))
    const imageWant = new Float32Array(await golden(inCase(set, shot, `out/${k}.image.f32`)))
    const movedBack = new Float32Array(await sub.readBack(t, [[plan.lead.translation && plan.lead.x.whole && plan.lead.y.whole && !plan.lead.x.base && !plan.lead.y.base ? e.sides.P : e.sides.moved, W * H * 16]]))
    let moved = 0, image = 0
    for (let i = 0; i < W * H; i++) {
      for (let ch = 0; ch < 3; ch++) {
        if (from[i] === -128 && !Object.is(movedBack[4 * i + ch], movedWant[3 * i + ch])) moved++
        if (from[i] !== -128 && !Object.is(v[4 * i + ch], imageWant[3 * i + ch])) image++
      }
    }
    d.moved = moved
    d.image = image
  }
  return d
}

/** Step 3: the reference's frames through the store come back as their uint16 (prepare, then the repeated frame's
 * values), and the codes of a repeated frame equal the case's codes of the whole-instant outputs from it whose lead
 * does not move them. */
export const renderFrames = async (power: Power, set: string, shot: number, frames: number[]) => {
  const { g, e, table } = await referenceEngine(power)
  e.forget()
  const sub = submitter(g, pacer())
  const t = tally()
  const c = await goldenJson<Case>(inCase(set, shot, 'case.json'))
  const target = e.buffer(W * H * 8), codesTarget = e.buffer(W * H * 4)
  const rows = []
  for (const n of frames) {
    const f = await frameOf(set, shot, n)
    e.put(n, f.rgba)
    await sub.group('prepare', [e.prepare(n)], t)
    // the working values: the reference's to_float of each value, to the bit
    const P = new Float32Array(await sub.readBack(t, [[e.sides.P, W * H * 16]]))
    let off = 0
    for (let i = 0; i < W * H; i++) for (let ch = 0; ch < 3; ch++) if (!Object.is(P[4 * i + ch], table![f.rgb[3 * i + ch]!])) off++
    await sub.group('repeat', [e.repeated(n, target, true), e.repeated(n, codesTarget)], t)
    const back = await sub.readBack(t, [[target, W * H * 8], [codesTarget, W * H * 4]])
    const ours = hwc16(new Uint32Array(back, 0, W * H * 2))
    let differing = 0
    for (let i = 0; i < ours.length; i++) if (ours[i] !== f.rgb[i]) differing++
    const codes = await sha(rgbOf(new Uint32Array(back, W * H * 8, W * H)))
    const values = await sha(new Uint8Array(ours.buffer))
    const still = c.outputs.filter((o) => o.n === n && o.t === Math.floor(o.t) && o.missing === 0)
    rows.push({ n, differing, P: off, stillOutputs: still.map((o) => o.k), codesEqual: still.map((o) => o.codes === codes), u16Equal: still.map((o) => o.u16 === values) })
  }
  target.destroy()
  codesTarget.destroy()
  await sub.settle(t)
  return { info: g.info, rows, uncaptured: [...g.uncaptured] }
}

/** Compare a sequence of live gate borders with the complete display check.
 * Alternate the exposed edges of one drawing without clearing its history. */
export const compareBorders = async (power: Power) => {
  const g = await open(power)
  const { device } = g
  const size = { width: 160, height: 96 }
  const e = await engine(g, 'reference', units16(), 2, size)
  const matrices = Array.from({ length: 5 }, (_, n) => [1, 0, 73 * n, 0, 1, 45 * n, 0, 0, 1]).flat()
  const model = shotOf(parseShot({
    frames: [0, 4], first: 0, outputs: 13, verdict: 'moved',
    moved: { tau: 0.02, lead: 0, tracks: [{ model: 'translation', support: 1, matrices }] },
  }), 'neighbour', size)
  const move = (t: number) => {
    const plan = planOf({ ...model, readingsOnly: true, measureEdge: true }, t, false, 2)
    if (!plan.sideMatrix || !plan.candidates.length) throw new Error('Expected a live grid and neighbours.')
    return plan
  }
  const left = move(2.4), right = move(1.6)
  const cases = [left, { ...right, candidates: [] }, right, { ...left, own: 15 }, { ...left, own: 1 }, { ...right, own: 8 }]
  const collect = async (target: 'gate' | 'display') => {
    const list = []
    const track: Track = {
      model: 'homography', support: 1, size: [size.height, size.width], frames: 5,
      matrices: Float64Array.from(Array.from({ length: 5 }, (_, n) => [1, 0, 8 * (n - 2), 0, 1, 3 * (n - 2), 0, 0, 1]).flat()),
    }
    const project = (x: number, y: number) => {
      const a = [0.97, 0.0001, x, -0.0001, 0.97, y, -0.00001, 0, 1]
      const curves = [{ times: [0], values: [inv3(a)], plain: false, cs: [] }]
      return planOf({ tracks: [track], lead: 0, count: 5, tau: 0.02, fill: 'own', curves,
        readingsOnly: target === 'gate', measureEdge: true }, 2.4, false, 2)
    }
    const inward = project(2, 1.25), left = project(-2.5, 1.25), narrow = project(-1.25, 1.25)
    const corner = project(7, -2.25), mixed = project(-1.25, 5.5)
    const zooms = [left, inward, narrow, corner, mixed]
    if (target === 'gate' && (!inward.rect || left.projectedSides !== 1 || narrow.own !== 1 ||
      narrow.candidates.length || corner.projectedSides !== 6 || mixed.projectedSides !== 9 ||
      mixed.own !== 1 || !mixed.candidates.length)) throw new Error('Missing projected border case.')
    for (const [i, plan] of [...cases, ...zooms].entries()) {
      const enc = device.createCommandEncoder()
      enc.clearBuffer(e.sides.v)
      enc.clearBuffer(e.sides.moved)
      const pass = enc.beginComputePass()
      const jobs = i && i !== cases.length ? [] : [e.prepare(plan.n)]
      jobs.push(e.outputOn(plan, 0.02, target).job)
      for (const job of jobs) (typeof job === 'function' ? job : job[0])(pass)
      pass.end()
      device.queue.submit([enc.finish()])
      const flags = new Uint32Array(await read(device, e.sides.v))
      const history = new Uint32Array(await read(device, e.sides.tally))
      const moved = new Uint32Array(await read(device, e.movedOf(plan)))
      list.push({ flags, history, moved, inward: plan === inward })
    }
    return list
  }
  try {
    for (let n = 0; n < 5; n++) {
      const frame = new Uint16Array(size.width * size.height * 4)
      // Spatial detail distinguishes a moved edge from a repeated sample.
      // Keep even drawings within two codes so they still supply each other.
      for (let i = 0; i < frame.length; i++) frame[i] = (n % 2 ? 52000 : 8000) + (i * 71 % 509)
      e.put(n, frame)
    }
    const full = await collect('display')
    const gate = await collect('gate')
    let different = 0, missing = 0, bare = 0, filled = 0
    const zooms = []
    for (const [k, { flags, history, moved, inward }] of gate.entries()) {
      const want = full[k]!
      for (let i = 0; i < moved.length; i++) if (moved[i] !== want.moved[i]) different++
      // A borderless output does not use the refusal word. The next border has to clear it.
      for (let i = 0; i < history.length; i++) if (!(inward && i === 4) && history[i] !== want.history[i]) different++
      const before = { missing, bare, filled }
      for (let i = 0; i < flags.length; i++) {
        if (flags[i] !== want.flags[i]) different++
        if (i % 4 !== 3) continue
        if (flags[i]! & 32) missing++
        if (flags[i]! & 128) bare++
        if (flags[i]! >>> 8) filled++
      }
      if (k >= cases.length) zooms.push({ missing: missing - before.missing, bare: bare - before.bare, filled: filled - before.filled })
    }
    return { different, missing, filled, bare, zooms, refused: gate.map(x => x.history[4]), uncaptured: [...g.uncaptured] }
  } finally { e.destroy(); device.destroy() }
}

/** Compare the two display paths on the same adapter. Use a texture in the canvas format so the
 * low-power adapter can run the check even when it cannot present a canvas. */
export const renderDirect = async (power: Power) => {
  const g = await open(power)
  const { device } = g
  const output = device.createTexture({
    size: [W, H], format: navigator.gpu.getPreferredCanvasFormat(),
    usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const canvas = { getContext: () => ({ configure: () => {}, unconfigure: () => {}, getCurrentTexture: () => output }) } as unknown as OffscreenCanvas
  const target = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const capture = async () => {
    const enc = device.createCommandEncoder()
    enc.copyTextureToBuffer({ texture: output }, { buffer: target, bytesPerRow: W * 4 }, [W, H])
    device.queue.submit([enc.finish()])
    await target.mapAsync(GPUMapMode.READ)
    const hash = await sha(new Uint8Array(target.getMappedRange()))
    target.unmap()
    return hash
  }
  try {
    const e = await engine(g, 'reference', units16(), 2)
    const slow = await drawer(g, canvas)
    const live = await directDrawer(g, canvas)
    const codes = e.buffer(W * H * 4)
    const data = new Uint16Array(W * H * 4)
    let state = 83
    for (let n = 0; n < 3; n++) {
      for (let j = 0; j < data.length; j++) {
        state = Math.imul(state, 1664525) + 1013904223
        data[j] = state >>> 16
      }
      // a square that keeps its place
      for (let y = 512; y < 560; y++) data.fill(40_000, 4 * (y * W + 704), 4 * (y * W + 736))
      e.put(n, data)
    }
    const compute = (enc: GPUCommandEncoder, ...jobs: Weighted[]) => {
      const pass = enc.beginComputePass()
      for (const j of jobs) (typeof j === 'function' ? j : j[0])(pass)
      pass.end()
    }
    const wrong: string[] = []
    const unique = new Set<string>()
    // The ninth track fills the final pair of readings next to the border position tables.
    const tracks = Array.from({ length: 8 }, (_, k) => ({
      model: 'translation', support: 0.1,
      matrices: [0, 1, 2].flatMap((n) => [1, 0, n * (k + 2), 0, 1, 0, 0, 0, 1]),
    }))
    const full = shotOf(parseShot({
      frames: [0, 2], first: 0, outputs: 8, verdict: 'moved',
      moved: { tau: 0.02, lead: 7, tracks: [...tracks, { model: 'identity', support: 0.2 }] },
    }))
    const thin = { ...full, lead: 0, fill: 'own' as const }
    const marked = { ...full, zone: new Uint32Array(256).fill(0xffffffff) }
    const plans = {
      whole: still(1), both: translation(1), x: translation(1, -4.25, 0), y: translation(1, 0, 2.75),
      zoom: zoom(1), held: sourcePlan(2), full: planOf(full, 1.4),
      kept: planOf(marked, 1.4), thin: planOf(thin, 1.4),
    }
    const compact = {
      full: planOf({ ...full, readingsOnly: true }, 1.4, false, 2),
      kept: planOf({ ...marked, readingsOnly: true }, 1.4, false, 1),
      thin: planOf({ ...thin, readingsOnly: true }, 1.4, false, 2),
    }
    if (!plans.thin.candidates.length || compact.thin.candidates.length ||
        compact.thin.borderHistory?.length !== plans.thin.candidates.length) wrong.push('thin border history')
    if (!compact.full.readings.some(r => r.positionMatrix) || !compact.thin.sideMatrix) wrong.push('compact grids')
    const colours = ['bt709', 'bt601', 'bt601-truncated', 'bt709-srgb', 'bt709-srgb-truncated'] as const
    for (const [name, plan] of Object.entries(plans)) {
      const a = device.createCommandEncoder()
      compute(a, e.prepare(plan.n, 0, plan.kept), name === 'held' ? e.repeated(2, codes) : e.output(plan, 0.02, codes))
      device.queue.submit([a.finish()])
      const b = device.createCommandEncoder()
      const prep = e.prepare(plan.n, 0, plan.kept)
      const display = name === 'full' || name === 'kept' || name === 'thin' ? compact[name] : plan
      const out = e.outputDirect(display, 0.02)
      if (name === 'held' && out.job) wrong.push('held drawing was resampled')
      compute(b, prep, ...out.job ? [out.job] : [])
      for (const colour of colours) {
        slow.show(codes, 0, 0, colour)
        const want = await capture()
        unique.add(want)
        const enc = colour === 'bt709' ? b : device.createCommandEncoder()
        live.encode(enc, out, colour)
        device.queue.submit([enc.finish()])
        if (await capture() !== want) wrong.push(`${name} ${colour}`)
      }
    }
    slow.unconfigure()
    live.destroy()
    codes.destroy()
    e.destroy()
    return { wrong, unique: unique.size, uncaptured: [...g.uncaptured] }
  } finally {
    device.destroy()
  }
}

/** A still graphic over a carried picture (tests/render/kept.ts), with the blocks near it given to the engine or not, and
 * what the gate counts in each output of the analysis raster's size, as in live playback. Of the picture, away from the
 * frame's edge and what the graphic covers in part: the graphic's pixels off by over 2 codes and twice the grain, the most
 * pixels in one of the gate's windows off by over 24 without a doubt (`wrong`), and how many pixels a neighbour lent, right
 * within 2 codes where frame n's own are off by over 4. `side`: the picture's pixels off by over 8 codes that lie within 5
 * of the frame's left or right side. `misled`: mended pixels whose fourth value is not 1 + the change the camera alone would
 * make. */
export const renderKept = async (power: Power, scene: Scene, ts: number[], zone = true) => {
  const g = await gpuOf(power)
  const size = sizeOf(scene), { width, height } = size, pixels = width * height
  const e = await engine(g, 'reference', units16(), 2, size)
  const card = width === W && height === H ? await gateOn(g, e, { readingsOnly: true }) : undefined
  try {
    const s = shotOf({ frames: [0, FRAMES - 1], first: 0, outputs: 0, verdict: 'moved',
      moved: { tracks: [trackOf(scene)], lead: 0, tau: 0.02, ...(zone && { zone: zoneOf(scene) }) } }, undefined, size)
    const frames = Array.from({ length: FRAMES }, (_, n) => frameAt(scene, n)), { cover: covered } = coverOf(scene)
    frames.forEach((f, n) => e.put(n, f))
    const sub = submitter(g, pacer()), t = tally()
    const target = e.buffer(pixels * 8), codes = e.buffer(pixels * 4)
    const outputs = []
    for (const at of ts) {
      const plan = planOf(s, at)
      card?.forget()
      const [gate] = await card?.batch([{ plan, tau: s.tau, shot: { tracks: s.tracks, count: FRAMES }, k: 0 }]) ?? []
      await sub.group('prepare', [e.prepare(plan.n, 0, plan.kept)], t)
      await sub.group('pan', [e.output(plan, s.tau, codes)], t)
      await sub.group('u16', [e.u16(plan, target)], t)
      // one after the other: in 4K the three together are over the largest buffer
      const got = new Uint16Array(await sub.readBack(t, [[target, pixels * 8]]))
      const told = new Float32Array(await sub.readBack(t, [[e.movedOf(plan), pixels * 16]])), source = new Float32Array(await sub.readBack(t, [[e.sides.P, pixels * 16]]))
      await sub.group('carried', [e.output(planOf({ ...s, zone: undefined }, at), s.tau, codes)], t)
      const carried = new Float32Array(await sub.readBack(t, [[e.movedOf(plan), pixels * 16]]))
      const want = pictureAt(scene, at, plan.n), own = frames[plan.n]!
      const most = (a: Uint16Array | Float32Array, b: Uint16Array | Float32Array, i: number) =>
        Math.max(Math.abs(a[4 * i]! - b[4 * i]!), Math.abs(a[4 * i + 1]! - b[4 * i + 1]!), Math.abs(a[4 * i + 2]! - b[4 * i + 2]!))
      const wrong = new Uint8Array(pixels), doubted = new Uint8Array(pixels)
      let graphic = 0, lent = 0, misled = 0, side = 0
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const i = y * width + x, a = told[4 * i + 3]!, cover = covered[i]!
        if (a <= -1) doubted[i] = 1
        if (Math.abs(a) >= 1 && Math.abs(Math.abs(a) - 1 - most(carried, source, i)) > 1e-6) misled++
        const d = most(got, want, i) / 257
        if (!cover && d > 8 && Math.min(x, width - 1 - x) < 5) side++
        if (cover === 1 && d > 2 + 2 * (scene.grain ?? 0)) graphic++
        if (cover % 1 || Math.min(x, y, width - 1 - x, height - 1 - y) < 16) continue
        if (a > -1 && d > 24) wrong[i] = 1
        if (!cover && Math.abs(a) >= 1 && d <= 2 && most(own, want, i) / 257 > 4) lent++
      }
      outputs.push({ n: plan.n, graphic, wrong: windowMost(wrong, width, height), doubted: windowMost(doubted, width, height), lent, side, misled, gate })
    }
    return { outputs, gpu: (await sub.settle(t)).gpu, uncaptured: [...g.uncaptured] }
  } finally {
    card?.destroy()
    e.destroy()
  }
}

/** A canvas whose pictures can be read back, with what draws and smears on it. */
const smearRig = async (g: Gpu, size: Size) => {
  const { device } = g, { width, height } = size
  const output = device.createTexture({
    size: [width, height], format: navigator.gpu.getPreferredCanvasFormat(), usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const canvas = { getContext: () => ({ configure: () => {}, unconfigure: () => {}, getCurrentTexture: () => output }) } as unknown as OffscreenCanvas
  const target = device.createBuffer({ size: width * height * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const e = await engine(g, 'reference', units16(), 2, size), d = await directDrawer(g, canvas, size), by = await smearer(g, size, e.sides.P)
  /** The codes of an output with motion blur mode `blur`, and into how many parts its way was cut. */
  const drawn = async (s: Moved, t: number, blur: MotionBlur, mark = true, way = smearOf(s, t, blur)) => {
    const plan = planOf(s, t)
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass(), out = e.outputDirect(plan, s.tau)
    for (const job of [e.prepare(plan.n, 0, plan.kept), out.job]) if (job) (typeof job === 'function' ? job : job[0])(pass)
    pass.end()
    d.encode(encoder, out, 'bt709', way && { ...way, stands: mark ? way.stands : 0, by })
    encoder.copyTextureToBuffer({ texture: output }, { buffer: target, bytesPerRow: width * 4 }, [width, height])
    device.queue.submit([encoder.finish()])
    await target.mapAsync(GPUMapMode.READ)
    const codes = new Uint8Array(target.getMappedRange()).slice()
    target.unmap()
    return { codes, steps: way?.steps.length }
  }
  return { e, drawn, destroy: () => { for (const made of [by, d, e, target, output]) made.destroy() } }
}

/** Only two substeps at one extreme of the shutter reach the top left pixel. */
export const renderShutterEnds = async (power: Power) => {
  const g = await gpuOf(power), size = { width: 64, height: 64 }
  const { e, drawn, destroy } = await smearRig(g, size)
  try {
    const track: Track = { model: 'translation', support: 1, size: [64, 64], frames: 3,
      matrices: Float64Array.from([0, 22, 44].flatMap((x) => [1, 0, x, 0, 1, 0, 0, 0, 1])) }
    const s = shotOf({ frames: [0, 2], first: 0, outputs: 0, verdict: 'moved', moved: { lead: 0, tau: 0.02, tracks: [track] } })
    const data = new Uint16Array(64 * 64 * 4)
    data.fill(40000, 4 * 16, 4 * 64)
    for (let i = 0; i < 3; i++) e.put(i, data)
    const sharp = await drawn(s, 1, 'off')
    const ends = []
    for (const direction of [1, -1]) {
      const way = smearOf(s, 1, 'sphinx30')!
      // Read black at x = 0, grey at 32, then continue outside the picture.
      for (let i = 0; i < way.steps.length; i++) way.steps[i]![2] = 112 + 256 * (direction === 1 ? i : way.steps.length - i - 1)
      ends.push((await drawn(s, 1, 'sphinx30', true, { ...way, margin: 0 })).codes[1]!)
    }
    return { ends, high: sharp.codes[4 * 32 + 1]!, uncaptured: [...g.uncaptured] }
  } finally { destroy() }
}

/** Motion blur against plain arithmetic: the weighted mean light of 128 or more places on the camera's way, read between the pixels
 * of the picture that the card draws without blur, for every pixel in a third of the rows. */
export const renderSmear = async (power: Power, camera: { x?: number, y?: number, zoom?: number, turn?: number, lean?: number, back?: boolean }, blur: MotionBlur, margin = 0) => {
  const g = await gpuOf(power), size = { width: 512, height: 288 }, { width, height } = size, t = 2.4, frames = 6
  const { x = 0, y = 0, zoom = 0, turn = 0, lean = 0, back } = camera, cx = (W - 1) / 2, cy = (H - 1) / 2
  const track: Track = {
    model: lean ? 'homography' : zoom || turn ? 'similarity' : 'translation', support: 1, size: [H, W], frames,
    matrices: Float64Array.from(Array.from({ length: frames }, (_, n) => {
      const u = back ? Math.abs(n - 2) : n, f = Math.exp(zoom * u), c = f * Math.cos(turn * u), s = f * Math.sin(turn * u)
      return [c, -s, x * u + cx - c * cx + s * cy, s, c, y * u + cy - s * cx - c * cy, lean * u, -lean * u, 1]
    }).flat()),
  }
  const { e, drawn, destroy } = await smearRig(g, size)
  try {
    const data = new Uint16Array(width * height * 4)
    for (let row = 0; row < height; row++) for (let col = 0; col < width; col++) {
      const i = row * width + col, stripe = ((col >> 3) + (row >> 3)) % 2, edge = Math.abs(col - width / 2) < 3 || Math.abs(row - height / 2) < 3
      const r = edge ? 65535 : stripe ? 52000 : 8000, gr = Math.round(32767 + 28000 * Math.sin(col * 0.08 + row * 0.05)), b = ((col * 17 + row * 31) % 256) * 256
      data.set([r, gr, b, 65535], 4 * i)
      if (Math.min(col, width - 1 - col, row, height - 1 - row) < margin) data.fill(0, 4 * i, 4 * i + 3)
    }
    for (let n = 0; n < frames; n++) e.put(n, data)
    const s = shotOf({ frames: [0, frames - 1], first: 0, outputs: 0, verdict: 'moved', moved: { lead: 0, tau: 0.02, tracks: [track] } }, undefined, size)
    const light = (codes: Uint8Array) => Float64Array.from(codes, (c) => (c / 255 <= 0.04045 ? c / 255 / 12.92 : ((c / 255 + 0.055) / 1.055) ** 2.4))
    // Round the independent reference to the same eight-bit display before measuring error.
    const display = light(Uint8Array.from({ length: 256 }, (_, i) => i))
    const { codes, steps } = await drawn(s, t, blur), sharp = light((await drawn(s, t, 'off')).codes), got = light(codes)
    const { open: shutter, bell } = BLUR_MODES[blur]
    const curve = curveOf(track), wide = W / width, high = H / height, now = sample(track, t, curve)
    const many = Math.max(Math.abs(x), Math.abs(y)) > 200 ? 512 : 128
    const way = Array.from({ length: many }, (_, k) => {
      const u = (k + 0.5) / many
      const x = Math.PI * 1.4302966531242027 * (2 * u - 1)
      const weight = bell ? 3 * (Math.sin(x) - x * Math.cos(x)) / (x * x * x) : 1
      return { m: mul(now, inv3(sample(track, t + shutter * (u - 0.5), curve, 1))), weight }
    })
    let off = 0, most = 0, edge = 0, apart = 0, count = 0
    for (let row = 0; row < height; row += 3) for (let column = 0; column < width; column++) {
      const u = (column + 0.5) * wide - 0.5, v = (row + 0.5) * high - 0.5, sum = [0, 0, 0]
      let inside = 0, total = 0
      for (const { m, weight } of way) {
        const z = m[6]! * u + m[7]! * v + m[8]!
        const px = ((m[0]! * u + m[1]! * v + m[2]!) / z + 0.5) / wide - 0.5, py = ((m[3]! * u + m[4]! * v + m[5]!) / z + 0.5) / high - 0.5
        if (px < -0.5 || py < -0.5 || px > width - 0.5 || py > height - 0.5) continue
        inside++
        total += weight
        const x0 = Math.floor(px), y0 = Math.floor(py), fx = px - x0, fy = py - y0
        for (const [dx, dy, w] of [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]] as const) {
          const i = 4 * (Math.min(height - 1, Math.max(0, y0 + dy)) * width + Math.min(width - 1, Math.max(0, x0 + dx)))
          for (let c = 0; c < 3; c++) sum[c]! += weight * w * sharp[i + c]!
        }
      }
      for (let c = 0; c < 3; c++, count++) {
        const i = 4 * (row * width + column) + c, mean = sum[c]! / total
        const code = Math.round(255 * (mean <= 0.0031308 ? 12.92 * mean : 1.055 * mean ** (1 / 2.4) - 0.055))
        const expected = display[code]!, wrong = Math.abs(got[i]! - expected)
        off += wrong
        apart += Math.abs(sharp[i]! - expected)
        if (inside === many) most = Math.max(most, wrong)
        else edge = Math.max(edge, wrong)
      }
    }
    const gives = [sharp, got].map((values) => values.reduce((a, v, i) => i % 4 === 3 ? a : a + v, 0))
    return { steps, off: off / count, apart: apart / count, most, edge, gives, uncaptured: [...g.uncaptured] }
  } finally { destroy() }
}

/** Motion blur behind a graphic that keeps its place (tests/render/kept.ts), and `blind` with only the blur mask disabled. */
export const renderSmearKept = async (power: Power, scene: Scene, t: number, blur: MotionBlur) => {
  const g = await gpuOf(power), size = sizeOf(scene), pixels = size.width * size.height
  const { e, drawn, destroy } = await smearRig(g, size)
  try {
    const s = shotOf({ frames: [0, FRAMES - 1], first: 0, outputs: 0, verdict: 'moved',
      moved: { tracks: [trackOf(scene)], lead: 0, tau: 0.02, zone: zoneOf(scene) } }, undefined, size)
    for (let n = 0; n < FRAMES; n++) e.put(n, frameAt(scene, n))
    const sharp = (await drawn(s, t, 'off')).codes, { codes, steps } = await drawn(s, t, blur), without = (await drawn(s, t, blur, false)).codes, { cover } = coverOf(scene)
    let low = 255, high = 0
    for (let i = 0; i < pixels; i++) if (!cover[i]) { low = Math.min(low, sharp[4 * i + 1]!); high = Math.max(high, sharp[4 * i + 1]!) }
    const off = (codes: Uint8Array, i: number) => Math.abs(codes[4 * i + 1]! - sharp[4 * i + 1]!)
    const count = (codes: Uint8Array) => {
      let graphic = 0, picture = 0, mixed = 0, stuck = 0
      for (let i = 0; i < pixels; i++) {
        const got = codes[4 * i + 1]!, changed = off(codes, i) > 2
        if (cover[i] === 1 && changed) graphic++
        if (cover[i]) continue
        if (changed) picture++
        if (got < low - 4 || got > high + 4) mixed++
        if (!off(codes, i) && off(without, i) > 4) stuck++
      }
      return { graphic, picture, mixed, stuck }
    }
    // A short shutter can mix a stroke into the background without exceeding the picture's range.
    // Compare the same drawing with only the stationary mask removed.
    let protectedPixels = 0
    for (let i = 0; i < pixels; i++) {
      if (!cover[i] && Math.abs(codes[4 * i + 1]! - without[4 * i + 1]!) > 4) protectedPixels++
    }
    return { steps, low, high, ...count(codes), blind: count(without), protectedPixels, uncaptured: [...g.uncaptured] }
  } finally { destroy() }
}

/** The canvas: an output's codes drawn on a canvas of the frame's size at the page's top left, for the caller to
 * screenshot (default adapter only: on the low-power adapter a canvas loses the device in this rig, spec 5.5). */
export const renderCanvas = async (set: string, shot: number, k: number, colorSpace: PredefinedColorSpace = 'srgb') => {
  const { g, e } = await referenceEngine('default')
  e.forget()
  const sub = submitter(g, pacer())
  const t = tally()
  const { s, ts } = await loadShot(set, shot)
  const plan = planOf(s, ts[k]!)
  for (const m of framesOf(plan)) if (e.inStore[m % 32] !== m) e.put(m, (await frameOf(set, shot, m)).rgba)
  await sub.group('prepare', [e.prepare(plan.n)], t)
  const codesTarget = e.buffer(W * H * 4)
  await sub.group('pan', [e.output(plan, s.tau, codesTarget)], t)
  const codes = rgbOf(new Uint32Array(await sub.readBack(t, [[codesTarget, W * H * 4]])))
  for (const old of document.querySelectorAll('canvas')) old.remove()
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  canvas.style.cssText = `position:fixed;left:0;top:0;width:${W}px;height:${H}px`
  document.body.style.margin = '0'
  document.body.append(canvas)
  const d = await drawer(g, canvas, colorSpace)
  d.show(codesTarget)
  await g.device.queue.onSubmittedWorkDone()
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))
  await sub.settle(t)
  // the codes for the caller to compare with its screenshot, as base64 of R G B rows
  let text = ''
  for (let i = 0; i < codes.length; i += 0x8000) text += String.fromCharCode(...codes.subarray(i, i + 0x8000))
  codesTarget.destroy()
  return { info: g.info, format: d.format, devicePixelRatio, codes: btoa(text), uncaptured: [...g.uncaptured] }
}

const tabEngine = (power: Power) => {
  const key = `tab ${power}`
  if (!engines.has(key)) engines.set(key, (async () => { const g = await gpuOf(power); return { g, e: await engine(g, 'tab') } })())
  return engines.get(key)!
}

/** Step 3 on the tab's own frames: the source reads `frames` of a clip into the store, `prepare` makes their working
 * values, and every value equals the host's model of texel() (repair, offsets and gain included) to the bit. */
export const renderTab = async (power: Power, clip: string, accel: HardwareAcceleration, frames: number[]) => {
  const { g, e } = await tabEngine(power)
  e.forget()
  const sub = submitter(g, pacer())
  const t = tally()
  const kept = new Map<number, { rgba: Uint8Array, kind: Kind }>()
  const src = await frameSource(g, await feedOf(clip, accel), {
    into: (n, rgba, _row, kind) => {
      e.put(n, rgba)
      kept.set(n, { rgba: rgba.slice(), kind })
    },
  })
  const rows = []
  try {
    for (const n of frames) {
      const got = await src.range(n, n)
      for (const b of got.luma) b.destroy()
      const f = kept.get(n)
      if (got.verdict !== 'frames' || !f) {
        rows.push({ n, verdict: got.verdict })
        continue
      }
      const repair = repairOf(f.kind)
      e.setColour(repair)
      const { m, o } = repairMatrix(repair)
      await sub.group('prepare', [e.prepare(n)], t)
      const P = new Float32Array(await sub.readBack(t, [[e.sides.P, W * H * 16]]))
      let differing = 0, first = -1
      for (let i = 0; i < W * H; i++) {
        const want = texelOf(f.rgba, i, m, o)
        for (let c = 0; c < 3; c++) {
          if (!Object.is(P[4 * i + c], want[c])) {
            differing++
            if (first < 0) first = i
          }
        }
      }
      rows.push({ n, verdict: got.verdict, format: f.kind.format, matrix: f.kind.matrix, repair, differing, first })
    }
  } finally {
    src.close()
  }
  await sub.settle(t)
  return { info: g.info, rows, uncaptured: [...g.uncaptured] }
}

/** Compare the compact display to the complete I420 renderer on exactly the same
 * device, including every final canvas pixel and guard word across consecutive poses. */
export const compareDisplayEdges = async (power: Power, depth: 8 | 10) => {
  const g = await open(power)
  const { device } = g
  const size = { width: 128, height: 96 }
  const { width: w, height: h } = size, pixels = w * h
  const canvasFrame = device.createTexture({
    size: [w, h], format: navigator.gpu.getPreferredCanvasFormat(), usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
  })
  const canvas = { getContext: () => ({ configure() {}, unconfigure() {}, getCurrentTexture: () => canvasFrame }) } as unknown as OffscreenCanvas
  const batch = 3, stride = pixels * 36 + 256
  const staging = device.createBuffer({ size: batch * stride, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  type Snapshot = { words: Uint32Array, edge: boolean, projected: boolean }
  const render = async (compact: boolean) => {
    // Observe the private display bindings in this harness only. The two guard
    // buffers and the history are fixed for the lifetime of a display engine.
    const borders = new WeakMap<GPUBuffer, { first: GPUBuffer, tally: GPUBuffer }>()
    const capture = (d: GPUBindGroupDescriptor) => {
      const entries = [...d.entries]
      const buffer = (n: number) => (entries.find(e => e.binding === n)?.resource as GPUBufferBinding | undefined)?.buffer
      const first = buffer(8), final = buffer(9), tally = buffer(10)
      if (first && final && tally && final.size === pixels * 16) borders.set(final, { first, tally })
      return device.createBindGroup({ ...d, entries })
    }
    const observed = new Proxy(device, {
      get(target, key) {
        if (key === 'createBindGroup') return capture
        const value = Reflect.get(target, key, target)
        return typeof value === 'function' ? value.bind(target) : value
      },
    })
    const e = compact ? await displayEngine({ ...g, device: observed }, size) : await engine(g, 'i420', units16(), 2, size)
    const input = await cellsOn(g, depth, size, size)
    const draw = await directDrawer(g, canvas, size)
    const by = await smearer(g, size, 'prepared' in e ? e.prepared : e.sides.P)
    const frames: Snapshot[] = []
    const queued: { edge: boolean, projected: boolean }[] = []
    try {
      const bytes = new Uint8Array(i420Layout(size, depth).bytes)
      const samples = depth === 8 ? bytes : new Uint16Array(bytes.buffer)
      for (let n = 0; n < 5; n++) {
        for (let i = 0; i < samples.length; i++) samples[i] = ((i * 53 + n * 91) ^ (i >> 5) ^ (i >> 9)) & ((1 << depth) - 1)
        e.putCells(n, layer => input.pack(bytes, layer))
      }
      for (const [dx, dy, graphic] of [[9, -5, false], [8, 0, false], [0, -7, false], [5, 5, true]] as const) {
        const track: Track = {
          model: 'translation', frames: 5, size: [h, w], support: 1,
          matrices: Float64Array.from([0, 1, 2, 3, 4].flatMap(n => [1, 0, dx * n, 0, 1, dy * n, 0, 0, 1])),
        }
        const model = { ...shotOf({
          frames: [0, 4], first: 0, outputs: 13, verdict: 'moved',
          moved: { lead: 0, tracks: [track], tau: 0.02, ...(graphic && { zone: new Uint32Array(256).fill(0xffffffff) }) },
        }, 'neighbour'), readingsOnly: true }
        const left = planOf(model, 1.6, false, 2), right = planOf(model, 2.4, false, 3)
        if (!left.sideMatrix || !right.sideMatrix || !left.candidates.length || !right.candidates.length) throw new Error('Missing edge inputs.')
        const kept = { ...right, candidates: [], own: 15 }
        const openEdge = { ...left, candidates: [] }
        const mixed = { ...right, own: 3 }
        const a = [1.02, 0.002, -2.75, -0.001, 1.018, 1.25, 0.00005, -0.00004, 1]
        const curves = [{ times: [2], values: [mul(inv3(a), matrixOf(track, 2))], plain: false, cs: [] }]
        const projected = planOf({ ...model, curves }, 2.4, false, 3)
        if (projected.rect || projected.lead.translation || !projected.candidates.length) throw new Error('Missing projected edge.')
        const list = [left, kept, right, openEdge, mixed, { ...mixed, candidates: [] }, left, sourcePlan(2, size), right,
          projected, { ...projected, candidates: [], own: 15 }, projected]
        for (const [k, plan] of list.entries()) {
          const encoder = device.createCommandEncoder()
          const prep = !k ? e.prepare(2, 0, keptOf(model, 2)) : undefined
          const out = e.outputDirect(plan, 0.02)
          if (prep || out.job) {
            const pass = encoder.beginComputePass()
            for (const job of [prep, out.job]) if (job) (typeof job === 'function' ? job : job[0])(pass)
            pass.end()
          }
          const way = k === 6 || k === 8 ? smearOf(model, plan.t, k === 6 ? 'light' : 'sphinx30') : undefined
          if ((k === 6 || k === 8) && !way) throw new Error('Missing shutter samples.')
          draw.encode(encoder, out, k % 2 ? 'bt601' : 'bt709', way && { ...way, by })
          const at = queued.length * stride
          encoder.copyTextureToBuffer({ texture: canvasFrame }, { buffer: staging, offset: at, bytesPerRow: w * 4 }, [w, h])
          encoder.copyBufferToBuffer(out.sideN, 0, staging, at + pixels * 4, pixels * 16)
          const box = plan.rect ?? plan.inner
          const edge = !box || (box[1] - box[0]) * (box[3] - box[2]) < pixels
          if (edge) {
            const buffers = 'sides' in e ? { first: e.sides.v, tally: e.sides.tally } : borders.get(out.sideN)
            if (!buffers || buffers.first.size !== pixels * 16 || buffers.tally.size < 20) throw new Error('Missing display guard bindings.')
            encoder.copyBufferToBuffer(buffers.first, 0, staging, at + pixels * 20, pixels * 16)
            encoder.copyBufferToBuffer(buffers.tally, 16, staging, at + pixels * 36, 4)
          }
          device.queue.submit([encoder.finish()])
          queued.push({ edge, projected: !plan.lead.translation })
          if (queued.length < batch && k + 1 < list.length) continue
          await staging.mapAsync(GPUMapMode.READ)
          try {
            const bytes = staging.getMappedRange()
            for (const [i, state] of queued.entries()) {
              const words = new Uint32Array(bytes, i * stride, pixels * 9 + 1).slice()
              frames.push({ words, ...state })
            }
          } finally { staging.unmap() }
          queued.length = 0
        }
      }
      return frames
    } finally {
      by.destroy()
      draw.destroy()
      input.destroy()
      e.destroy()
    }
  }
  try {
    const original = await render(false), compact = await render(true)
    let different = 0, changedGuards = 0, firstWords = 0, flags = 0, refusals = 0
    let edges = 0, projections = 0, refused = 0, cleared = 0
    const failed: number[] = []
    const unique = new Set<string>()
    const compare = (frame: Uint32Array, now: Uint32Array, edge: boolean) => {
      const changes = [0, 0, 0, 0, 0]
      for (let i = 0; i < pixels; i++) if (frame[i] !== now[i]) changes[0]!++
      for (let i = pixels; i < pixels * 5; i++) if (frame[i] !== now[i]) changes[1]!++
      if (edge) {
        for (let i = pixels * 5; i < pixels * 9; i++) if (frame[i] !== now[i]) changes[i % 4 === 3 ? 3 : 2]!++
        if (frame[pixels * 9] !== now[pixels * 9]) changes[4]!++
      }
      return changes
    }
    if (original.length !== compact.length) throw new Error('Missing queued draw.')
    for (const [k, { words: frame, edge, projected }] of original.entries()) {
      const other = compact[k]!
      if (edge !== other.edge || projected !== other.projected) throw new Error('Different display plans.')
      const changes = compare(frame, other.words, edge)
      if (changes.some(n => n > 0)) failed.push(k)
      different += changes[0]!
      changedGuards += changes[1]!
      firstWords += changes[2]!
      flags += changes[3]!
      refusals += changes[4]!
      if (edge) {
        edges++
        if (projected) projections++
        if (frame[pixels * 9]) refused++
        else if (k && original[k - 1]!.edge && original[k - 1]!.words[pixels * 9]) cleared++
      }
      unique.add(await sha(new Uint8Array(frame.buffer, 0, pixels * 4)))
    }
    // Each independent control changes one bit of one captured value.
    const sample = original.find(f => f.projected && f.edge)!.words
    const controls = [0, pixels, 5 * pixels, 5 * pixels + 3, 9 * pixels].map(index => {
      const changed = sample.slice()
      changed[index]! ^= 1
      return compare(sample, changed, true)
    })
    return { frames: original.length, pixels: original.length * pixels, unique: unique.size, different, changedGuards,
      firstWords, flags, refusals, edges, projections, refused, cleared, failed, controls, uncaptured: [...g.uncaptured] }
  } finally {
    staging.destroy()
    canvasFrame.destroy()
    device.destroy()
  }
}
