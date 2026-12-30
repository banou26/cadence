import type { Gpu, Power } from '../src/device.ts'
import type { Frames, MovedShot, Seen } from '../src/gate/attempt.ts'
import type { Costs, GateCard } from '../src/gate/card.ts'
import type { Shot } from '../src/gate/follows.ts'
import type { Decision } from '../src/gate/moved.ts'
import type { Engine } from '../src/render/index.ts'
import type { Track } from '../src/record/track.ts'

import { open, read } from '../src/device.ts'
import { attempt } from '../src/gate/attempt.ts'
import { DEFAULT } from '../src/gate/policy.ts'
import { gateOn, learn, MASK, RECENT } from '../src/gate/card.ts'
import { BAND_WORDS, readBands } from '../src/gate/seam.ts'
import { seamOn } from '../src/gate/seam-card.ts'
import { repairOf, units16 } from '../src/source/host.ts'
import { HEIGHT, pictures, scenes, WIDTH } from '../tests/gate/seam-fit.ts'
import { frameAt, HOLDS, movingOf, outputAt } from '../src/gate/follows.ts'
import { H, W } from '../src/host.ts'
import { planOf } from '../src/render/host.ts'
import { engine } from '../src/render/index.ts'
import { AUTO_CARRY, leadReading } from '../src/gate/holds.ts'
import { curveOf } from '../src/record/track.ts'
import { instantsOf, nearest, stepOf } from '../src/record/timeline.ts'
import { MADE_UP, madeUpAt, madeUpTrack, TWO, twoAt, twoTracks } from '../tests/gate/made-up.ts'
import { callsOf, DETAIL_ROWS, GROUP, PEAK, R, RECORD, spreadOf, standardCalls, TEXTURED_PIXELS, TILES } from '../src/gate/drag.ts'
import { compareCall, GOLDEN_TILE } from '../tests/gate/drag-compare.ts'
import { parseShot } from './record.ts'
import { windowMost } from './windows.ts'
import { golden, goldenFrame, goldenGz, goldenJson } from './golden.ts'

// The gate's page of the harness (slice 6, steps 4 and 5): the rows of a moved attempt made on the card
// (src/gate/card.ts) beside the engine's outputs, fed a golden case of the reference's gate (web/tools/analysis.py gate,
// served from $CADENCE_GOLDEN/gate/<run>-<shot>/): its uint16 frames, tracks, tau and instants. Every output's counts and
// window maxima come back; for the outputs whose masks the case stores, the masks bad, ghost, apart, stuck and torn are
// compared bit for bit with the reference's and the window maxima made again from the card's own masks; every source
// frame's follows word is read and each moving track's strict, may and lone masks hashed as the case hashes them
// (`gateCase`). And the made-up cases of tests/gate/made-up.ts (`madeUp`). (Step 7) Every output carries its place `k`;
// comparing, every `dragged` call's tiles are read back after its batch and held against the case's drag.f32 here in
// the page (tests/gate/drag-compare.ts): the differing peaks come back, with their margins. (Step 8a) Each case runs as
// one attempt of src/gate/attempt.ts, the product's, with the golden frames as its provider; what the page compares it
// reads between batches (the attempt's `seen`), and a comparing case cuts its batches at each source frame and stored
// output (`cut`). `attemptCase`: an attempt as play runs it, stopped or not, and what it left on the device.

const KEPT = ['bad', 'ghost', 'apart', 'stuck', 'torn', 'carried'] as const
const BITS = ['strict', 'may', 'lone'] as const

type GateCase = {
  count: number, size: [number, number], instants: number[], tau: number, lead: number | null,
  tracks: { model: string, support: number }[], masks: { outputs: number[], order: string[], bytes: number } | null,
  drags: { output: number, dragged: number, judged: number, tiles: number, offset: number }[],
}

// per adapter: its device (its buffers, textures and query sets counted as they are made and destroyed: `ledger`), the
// reference's table of values and the gate's measured costs, which carry from case to case as an analyst's would (the
// banded cards' too). Each case is one attempt of src/gate/attempt.ts, which makes its engine (32 plan slots, the
// player's) and its card and destroys them before it returns. The made-up cases keep an engine and a card of their own.
type Ledger = { live: Map<object, number>, made: number, bytes: number, peak: number }
const kept = new Map<Power, Promise<{ g: Gpu, table: Float32Array, costs: Costs, ledger: Ledger }>>()
const counted = (g: Gpu): Ledger => {
  const ledger: Ledger = { live: new Map(), made: 0, bytes: 0, peak: 0 }
  const d = g.device as unknown as Record<string, (x: never) => { destroy: () => void }>
  const watch = (name: string, size: (x: never) => number) => {
    const create = d[name]!.bind(g.device)
    d[name] = (desc: never) => {
      const made = create(desc), bytes = size(desc)
      const destroy = made.destroy.bind(made)
      ledger.live.set(made, bytes)
      ledger.made++
      ledger.bytes += bytes
      ledger.peak = Math.max(ledger.peak, ledger.bytes)
      made.destroy = () => {
        if (ledger.live.has(made)) {
          ledger.bytes -= ledger.live.get(made)!
          ledger.live.delete(made)
        }
        destroy()
      }
      return made
    }
  }
  watch('createBuffer', (x: GPUBufferDescriptor) => x.size)
  watch('createTexture', (x: GPUTextureDescriptor) => {
    const [w, h, l] = x.size as number[]
    return w! * (h ?? 1) * (l ?? 1) * (x.format === 'rgba16uint' ? 8 : 4)
  })
  watch('createQuerySet', (x: GPUQuerySetDescriptor) => 8 * x.count)
  return ledger
}
const onCard = (power: Power) => {
  if (!kept.has(power)) {
    kept.set(power, (async () => {
      const g = await open(power)
      const ledger = counted(g)
      return { g, table: units16(), costs: {} as Costs, ledger }
    })())
  }
  return kept.get(power)!
}
// the made-up cases' own engine and cards (whole, and in bands), on the same costs
const madeKept = new Map<Power, Promise<{ e: Engine, card: GateCard, banded: Map<number, Promise<GateCard>> }>>()
const madeOn = (power: Power) => {
  if (!madeKept.has(power)) {
    madeKept.set(power, (async () => {
      const { g, table, costs } = await onCard(power)
      const e = await engine(g, 'reference', table)
      return { e, card: await gateOn(g, e, { costs }), banded: new Map<number, Promise<GateCard>>() }
    })())
  }
  return madeKept.get(power)!
}

/** A golden case's shot as the attempt takes it, and its case. */
const shotOf = async (name: string) => {
  const base = `gate/${name}`
  const c = await goldenJson<GateCase>(`${base}/case.json`)
  if (c.lead === null) throw new Error(`${name}: no lead`)
  const f64 = new Float64Array(await golden(`${base}/tracks.f64`))
  const tracks: Track[] = c.tracks.map((t, i) => ({
    model: t.model as Track['model'], support: t.support, size: c.size, frames: c.count, matrices: f64.subarray(9 * c.count * i, 9 * c.count * (i + 1)),
  }))
  return { c, base, shot: { tracks, lead: c.lead, tau: c.tau, count: c.count, instants: c.instants } as MovedShot }
}

/** The golden frames as the attempt's provider: frames.u16 of the case (W x H x 3 uint16 a frame, the reference's), each
 * frame of a range fetched and put into the store as RGBA uint16. In play the shadow's fourth read takes its place. */
export const goldenFrames = (base: string): Frames => ({
  range: async (from, to, store) => {
    for (let m = from; m < to; m++) store.put(m, (await goldenFrame(`${base}/frames.u16`, m)).rgba)
    return undefined
  },
})

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
/** A buffer of W x H words (or `words`) read back. */
const wordsOf = async (device: GPUDevice, buffer: GPUBuffer, size = W * H, offset = 0) =>
  new Uint32Array(await read(device, buffer, size * 4, offset * 4))
/** Bit b of each word, as the case's masks are kept: one byte a pixel, row major. */
const bitOf = (words: Uint32Array, b: number) => {
  const m = new Uint8Array(words.length)
  for (let i = 0; i < m.length; i++) m[i] = (words[i]! >>> b) & 1
  return m
}
/** A mask as the case keeps it: how many pixels are set, and the SHA-256 of its bytes. */
const toldOf = async (m: Uint8Array<ArrayBuffer>): Promise<[number, string]> => {
  let count = 0
  for (let i = 0; i < m.length; i++) count += m[i]!
  return [count, hex(await crypto.subtle.digest('SHA-256', m))]
}
/** The holds plane (one bit a pixel, pixel i at bit i % 32 of word i / 32) of the follow buffer: count and SHA-256 of its
 * bool bytes, as the case hashes `_holds`' mask. */
const planeOf = async (device: GPUDevice, follow: GPUBuffer) => {
  const w = await wordsOf(device, follow, W * H / 32, HOLDS)
  const m = new Uint8Array(W * H)
  for (let i = 0; i < m.length; i++) m[i] = (w[i >>> 5]! >>> (i & 31)) & 1
  return toldOf(m)
}
/** Each moving track's strict, may and lone of the follows word, by the track's index: count and SHA-256. */
const followsOf = async (words: Uint32Array, moving: number[]) => Object.fromEntries(await Promise.all(moving.map(async (i, s) => [String(i), Object.fromEntries(await Promise.all(BITS.map(async (name, b) =>
  [name, await toldOf(bitOf(words, 4 * s + b))] as const)))] as const))) as Record<string, Record<typeof BITS[number], [number, string]>>

type Stored = {
  k: number, t: number,
  // pixels whose bit differs from the reference's, and the first of them (x, y, ours)
  differ: Record<typeof KEPT[number], number>, where: Record<typeof KEPT[number], [number, number, number][]>,
  // the window maxima made again on the host from the card's own masks, beside the card's
  windows: Record<'bad' | 'ghost' | 'stuck' | 'torn' | 'carried', [number, number]>,
}

/** What an attempt left on the device: the buffers, textures and query sets it made that are still alive (by the
 * ledger), and the most bytes alive at once during it beyond what was alive before. */
const watched = async <T>(ledger: Ledger, fn: () => Promise<T>) => {
  const before = new Set(ledger.live.keys()), base = ledger.bytes, made = ledger.made
  ledger.peak = ledger.bytes
  const value = await fn()
  const left = [...ledger.live.keys()].filter((x) => !before.has(x))
  return { value, alive: { left: left.length, leftBytes: left.reduce((s, x) => s + ledger.live.get(x)!, 0), made: ledger.made - made, peak: ledger.peak - base } }
}

/** One golden case of the gate as an attempt (src/gate/attempt.ts) on `power`, every output scored (`stop: false`), its
 * frames the case's golden frames: every output's counts (`only`: the instants up to the largest named), the stored
 * outputs' masks bit for bit, and what the card cost. `compare` false: no batch ends at a stored output and no mask is
 * read, the batches as an attempt runs them. `band`: every pass cut in bands of at most that many rows, so that the band
 * edges are compared too. `bare`: a card that makes no proof (what the proofs cost, measured against it). */
export const gateCase = async (power: Power, name: string, only?: number, compare = true, band?: number, bare = false) => {
  const { g, table, costs, ledger } = await onCard(power)
  const { device } = g
  const { c, base, shot: whole } = await shotOf(name)
  const last = only ?? c.instants.length - 1
  const shot = { ...whole, instants: c.instants.slice(0, last + 1) }
  const moving = movingOf(shot.tracks)
  const ns = shot.instants.map((t) => nearest(t, c.count))
  const stored = new Set(compare ? c.masks?.outputs ?? [] : [])
  const masks = c.masks ? new Uint8Array(await goldenGz(`${base}/masks.bits.gz`)) : undefined
  // (step 7) every call's tiles as the reference made them
  const goldenTiles = compare && c.drags.length ? new Float32Array(await golden(`${base}/drag.f32`)) : undefined
  const goldenOf = new Map(c.drags.map((d) => [d.output, d]))

  const compared: Stored[] = []
  const follows: { n: number, tracks: Awaited<ReturnType<typeof followsOf>> }[] = []
  // every proof the card made, read once its batch came back (comparing: one source frame a batch, so one proof)
  const holds: { n: number, mask: [number, string] }[] = []
  // (step 7) comparing: each call the card made, against the reference's at the same output
  const drags: { k: number, card: readonly [number, number], golden: [number, number] | null, compared?: ReturnType<typeof compareCall> }[] = []
  let tag: number | undefined, proofBytes: Record<string, number> = {}, dragBytes: Record<string, number> = {}
  // comparing: a batch holds one source frame's outputs, a stored output last (so that each frame's follows word and
  // each stored output's masks are read after its batch)
  const cut = compare ? (k0: number, k: number) => ns[k] !== ns[k0] || stored.has(k - 1) : undefined
  const seen = async ({ k0: k, reads: got, card }: Seen) => {
    proofBytes = card.proofBytes
    dragBytes = card.dragBytes
    if (compare && card.calls.length) {
      const calls = card.calls
      const rec = new Float32Array((await wordsOf(device, card.records!, calls.length * TILES * RECORD)).buffer)
      for (const { output, call } of calls) {
        const at = k + output, gd = goldenOf.get(at)
        const mine = rec.subarray(call * TILES * RECORD, (call + 1) * TILES * RECORD)
        drags.push({
          k: at, card: got[output]!.drag!, golden: gd ? [gd.dragged, gd.judged] : null,
          ...(gd && goldenTiles && gd.tiles === TILES && { compared: compareCall(mine, goldenTiles.subarray(gd.offset, gd.offset + gd.tiles * GOLDEN_TILE), TILES) }),
        })
      }
    }
    // the follows word holds the batch's source frame: read once a frame
    if (compare && follows.at(-1)?.n !== ns[k]) follows.push({ n: ns[k]!, tracks: await followsOf(await wordsOf(device, card.follow!), moving) })
    const plane = card.plane
    if (compare && plane && plane.tag !== tag) holds.push({ n: plane.n, mask: await planeOf(device, card.follow!) })
    tag = plane?.tag
    const end = k + got.length - 1
    if (stored.has(end) && masks) {
      const words = await wordsOf(device, card.mask)
      const at = c.masks!.outputs.indexOf(end) * c.masks!.order.length
      const differ = { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0, carried: 0 }, where: Stored['where'] = { bad: [], ghost: [], apart: [], stuck: [], torn: [], carried: [] }
      for (const name of KEPT) {
        const bit = MASK[name]
        const ref = masks.subarray((at + c.masks!.order.indexOf(name)) * c.masks!.bytes, (at + c.masks!.order.indexOf(name) + 1) * c.masks!.bytes)
        for (let i = 0; i < W * H; i++) {
          const ours = (words[i]! >>> bit) & 1, theirs = (ref[i >> 3]! >>> (i & 7)) & 1
          if (ours !== theirs) {
            differ[name]++
            if (where[name].length < 40) where[name].push([i % W, Math.floor(i / W), ours])
          }
        }
      }
      const most = (b: number, card: number): [number, number] => [windowMost(bitOf(words, b), W, H), card]
      const r = got.at(-1)!
      compared.push({ k: end, t: shot.instants[end]!, differ, where, windows: { bad: most(MASK.bad, r.badMost), ghost: most(MASK.ghost, r.ghostMost), stuck: most(MASK.stuck, r.stuckMost), torn: most(MASK.torn, r.tornMost), carried: most(MASK.carried, r.carriedMost) } })
    }
  }

  const t0 = performance.now()
  const { value: a, alive } = await watched(ledger, () => attempt({ g, source: 'reference', table }, shot, goldenFrames(base), {
    stop: false, costs, card: { band, ...(bare && { proofs: false }) }, cut, seen,
  }))
  const ms = performance.now() - t0
  if (a.stage !== 'judged') throw new Error(`${name}: the attempt ended ${a.stage}: ${a.words}`)
  const reads = a.outputs.map((o) => ({ ...o.read, k: o.k, t: o.t }))
  const st = a.cost
  return {
    info: g.info, name, outputs: reads.length, reads, compared, follows, holds, drags, ms,
    cost: {
      submits: st.submits, batches: st.batches, longestGpu: st.longestGpu, longestWall: st.longestWall,
      ms: st.ms, pieces: st.pieces, encoded: st.encoded, bytes: st.cardBytes, engineBytes: st.engineBytes,
      longestOf: st.longestOf, proofBytes, dragBytes, proofs: st.proofs, calls: st.calls,
      attemptBytes: st.bytes, ranges: st.ranges, frames: st.frames,
    },
    alive,
    costs: { ...costs },
    uncaptured: [...g.uncaptured],
  }
}

/** (step 8a) One golden case as an attempt on `power`, as play runs it (`stop` true) or with every output scored: what
 * the attempt gives (its stage, words, decision and unstopped decision, every output scored with its read and row, the
 * stop's place, its cost) and what it left on the device (`alive`, by the ledger). */
export const attemptCase = async (power: Power, name: string, stop: boolean) => {
  const { g, table, costs, ledger } = await onCard(power)
  const { base, shot } = await shotOf(name)
  const seen = g.uncaptured.length
  const { value: a, alive } = await watched(ledger, () => attempt({ g, source: 'reference', table }, shot, goldenFrames(base), { stop, costs }))
  const strip = (d: Decision | undefined) => d && { verdict: d.verdict, why: d.why, lines: d.lines, stop: d.stop, rows: d.rows, scores: d.scores }
  return {
    info: g.info, name, stage: a.stage, verdict: a.verdict, why: a.why, words: a.words,
    decision: strip(a.decision), unstopped: strip(a.unstopped), stop: a.stop,
    reads: a.outputs.map((o) => ({ ...o.read, k: o.k, t: o.t })), rows: a.outputs.flatMap((o) => (o.row ? [{ k: o.k, row: o.row }] : [])),
    cost: a.cost, alive, uncaptured: g.uncaptured.slice(seen),
    // (the review of step 8a) the masks pass's cost the next attempt starts from: its piece's rows and its last readings
    masks: costs.masks && { rows: costs.masks.rows, seen: [...(costs.masks.seen ?? [costs.masks.ms])] },
  }
}

/** Judge a moved render case on the same frames and track as tools/record.py. Keep every reading, including
 * whole instants, so the policy can be checked at several depths from the same run. */
export const edgeCase = async (power: Power, set: string, number: number) => {
  const { g, table, costs, ledger } = await onCard(power)
  const base = `cases/${set}/${number}`
  const c = await goldenJson<{ record: unknown, fill: string, count: number }>(`${base}/case.json`)
  if (c.fill !== 'own') throw new Error(`${set} ${number}: the case needs the frame's own edge`)
  const record = parseShot(c.record)
  const { tracks, lead, tau } = record.moved!
  const instants = instantsOf(record.frames[0], record.first, record.outputs, stepOf([24000, 1001], [60000, 1001]))
  const shot = { tracks, lead, tau, count: c.count, instants }
  const seen = g.uncaptured.length
  let pairs = 0
  const { value: a, alive } = await watched(ledger, () => attempt({ g, source: 'reference', table }, shot, goldenFrames(base), {
    stop: false, fill: 'own', costs, policy: DEFAULT, seen: async ({ card }) => { pairs = card.stats.seams },
  }))
  return {
    info: g.info, stage: a.stage, verdict: a.verdict, why: a.why, words: a.words,
    held: a.held?.map((h) => [h.k, h.check, h.why]),
    pairs, reads: a.outputs.map((o) => ({ k: o.k, t: o.t, read: o.read, fault: o.fault })),
    cost: a.cost, alive, uncaptured: g.uncaptured.slice(seen),
  }
}

/** A made-up case of tests/gate/made-up.ts on `power` (every pass in bands of `band` rows when given): the first (one
 * track), or with `two` the second (two tracks at the frame's edge). Each output in a batch of its own, then its counts,
 * its bad, stuck and torn pixels, and its frame's strict, may and lone pixels of each moving track (by the track's
 * index), as lists of pixel indices. */
export const madeUp = async (power: Power, band?: number, two = false) => {
  const { g, costs } = await onCard(power)
  const on = await madeOn(power)
  const { e, banded } = on
  if (band !== undefined && !banded.has(band)) banded.set(band, gateOn(g, e, { costs, band }))
  const card = band === undefined ? on.card : await banded.get(band)!
  e.forget()
  card.forget()
  const tracks = two ? twoTracks(W, H) : [madeUpTrack(W, H)]
  const c = two ? TWO : MADE_UP
  const shot: Shot = { tracks, count: c.count }
  const moved = { tracks, lead: 0, tau: c.tau, curves: tracks.map((t) => curveOf(t)), count: c.count }
  for (let k = 0; k < c.count; k++) {
    const rgba = new Uint16Array(W * H * 4)
    for (let i = 0; i < W * H; i++) rgba.fill(two ? twoAt(k, i % W, Math.floor(i / W)) : madeUpAt(k, i % W, Math.floor(i / W)) * 65535, 4 * i, 4 * i + 3)
    e.put(k, rgba)
  }
  const list = (words: Uint32Array, b: number) => {
    const out: number[] = []
    words.forEach((w, i) => { if ((w >>> b) & 1) out.push(i) })
    return out
  }
  const e0 = { ...card.stats.encoded }
  const outputs = []
  for (const t of c.instants) {
    const [read] = await card.batch([{ plan: planOf(moved, t), tau: c.tau, shot, k: c.instants.indexOf(t) }])
    const mask = await wordsOf(g.device, card.mask), follow = await wordsOf(g.device, card.follow!)
    const follows = tracks.map((_, s) => ({ strict: list(follow, 4 * s), may: list(follow, 4 * s + 1), lone: list(follow, 4 * s + 2) }))
    outputs.push({ t, read: read!, bad: list(mask, MASK.bad), ghost: list(mask, MASK.ghost), stuck: list(mask, MASK.stuck), torn: list(mask, MASK.torn), ...follows[0]!, follows })
  }
  e.forget()
  card.forget()
  const encoded = Object.fromEntries(Object.entries(card.stats.encoded).map(([k, v]) => [k, v - (e0[k as keyof typeof e0] ?? 0)]))
  return { info: g.info, outputs, encoded, uncaptured: [...g.uncaptured] }
}

/** Compare every mask word on clipped stripes with a nearby held patch, with a zoom or one or two translations. */
export const selectedMotion = async (power: Power, band?: number, mode: 'zoom' | 'slow' | 'last' | 'pan' | 'rest' | 'graphic' = 'zoom') => {
  const { g } = await onCard(power)
  const { e } = await madeOn(power)
  const track = madeUpTrack(W, H)
  const tracks = [track]
  const slow = mode === 'slow' || mode === 'last'
  if (slow) {
    track.matrices = track.matrices!.map((v, i) => i % 9 === 2 ? 61 * Math.floor(i / 9) : v)
    const other = twoTracks(W, H)[1]!
    other.matrices = other.matrices!.map((v, i) => i % 9 === 5 ? Math.floor(i / 9) : v)
    tracks.push(other)
    if (mode === 'last') tracks.reverse()
  } else if (mode === 'rest') {
    track.matrices![11] = 12
  } else if (mode === 'zoom') {
    track.model = 'similarity'
    track.matrices = track.matrices!.map((v, i) => i % 9 === 0 || i % 9 === 4 ? v + Math.floor(i / 9) / 100000 : v)
  }
  const single = mode === 'pan' || mode === 'rest' || mode === 'graphic'
  const shot = { tracks, count: MADE_UP.count, ...(single && { carry: AUTO_CARRY }) }
  const zone = mode === 'graphic' ? new Uint32Array(256).fill(0xffffffff) : undefined
  const moved = { ...shot, lead: tracks.indexOf(track), curves: tracks.map(curveOf), tau: MADE_UP.tau, zone }
  const plans = (single ? [0.6, 1.4] : [0.4, 0.6, 1.4]).map((t) => planOf(moved, t))
  const run = async (readingsOnly: boolean) => {
    const card = await gateOn(g, e, { readingsOnly, drags: false, band })
    const uploads: number[] = []
    const queue = g.device.queue
    const original = Object.getOwnPropertyDescriptor(queue, 'writeBuffer')
    const write = queue.writeBuffer.bind(queue)
    const moving = movingOf(tracks).length
    queue.writeBuffer = (...args) => {
      const [buffer, at] = args
      if (buffer === card.follow && at >= 4 * frameAt(0, moving) && at < 4 * outputAt(0, moving)) uploads.push(at)
      write(...args)
    }
    try {
      const outputs = []
      for (const plan of plans) {
        const [read] = await card.batch([{ plan, shot, tau: MADE_UP.tau }])
        const mask = await wordsOf(g.device, card.mask)
        outputs.push({ read: read!, mask })
      }
      return { outputs, uploads, stuck: card.stats.encoded.stuck ?? 0, follows: card.stats.encoded.follows ?? 0, proofs: card.stats.proofs, dilation: card.stats.encoded.heldRows ?? 0 }
    } finally {
      if (original) Object.defineProperty(queue, 'writeBuffer', original)
      else Reflect.deleteProperty(queue, 'writeBuffer')
      card.destroy()
    }
  }
  e.forget()
  try {
    for (let n = 0; n < shot.count; n++) {
      const rgba = new Uint16Array(W * H * 4)
      if (slow) {
        // Two white columns then two black. At a 24.4 pixel shift the filter
        // overshoots on alternate columns. The neighbours see grey in place.
        rgba.fill(32768)
        const left = 600 + 61 * n
        for (let y = 0; y < H; y++) for (let x = left; x < left + 56; x++) {
          const at = 4 * (y * W + x)
          rgba.fill((x - left) & 2 ? 65535 : 0, at, at + 3)
        }
      } else {
        const drawing = mode === 'rest' ? (n === 0 ? -1 : 1) : n
        for (let i = 0; i < W * H; i++) rgba.fill(madeUpAt(drawing, i % W, Math.floor(i / W)) * 65535, 4 * i, 4 * i + 3)
      }
      e.put(n, rgba)
    }
    const full = await run(false), live = await run(true)
    const equal = full.outputs.every(({ mask }, k) => mask.every((v, i) => v === live.outputs[k]!.mask[i]))
    return {
      uploads: [full.uploads, live.uploads],
      equal, full: full.outputs.map((o) => o.read), live: live.outputs.map((o) => o.read),
      stuck: live.stuck, follows: live.follows, proofs: live.proofs,
      protected: plans.filter(plan => plan.kept).length, checks: full.stuck,
      dilation: [full.dilation, live.dilation], uncaptured: [...g.uncaptured],
    }
  } finally {
    e.forget()
  }
}

/** Two clipped stripes cross a band boundary with held pixels from different tracks. */
export const isolatedTracks = async (power: Power) => {
  const { g, table } = await onCard(power)
  const e = await engine(g, 'reference', table, 4)
  const tracks = twoTracks(W, H)
  const shot = { tracks, count: MADE_UP.count }
  const tau = MADE_UP.tau
  const plan = planOf({ ...shot, lead: 0, curves: tracks.map(curveOf), tau }, 1.4)
  const run = async (readingsOnly: boolean) => {
    const c = await gateOn(g, e, { readingsOnly, drags: false, band: 125 })
    try {
      const [row] = await c.batch([{ plan, shot, tau }])
      const mask = await wordsOf(g.device, c.mask)
      const follow = await wordsOf(g.device, c.follow!, W * H)
      const at = (x: number, y: number) => follow[y * W + x]!
      let held = 0
      for (let y = 494; y <= 506; y++) for (let x = 954; x <= 966; x++) held |= at(x, y) & 0x88
      const result = {
        row, held, bars: [at(955, 496) & 0x88, at(977, 496) & 0x88],
        lone: [at(960, 500) & 0x44, at(974, 500) & 0x44],
        torn: [960, 974].map(x => !!(mask[500 * W + x]! & (1 << MASK.torn))),
        dilation: [c.stats.encoded.heldRows ?? 0, c.stats.encoded.heldColumns ?? 0],
      }
      return { mask, result }
    } finally {
      c.destroy()
    }
  }
  try {
    for (let n = 0; n < shot.count; n++) {
      const rgba = new Uint16Array(W * H * 4)
      // The bar above the first stripe follows the horizontal step but holds
      // against the vertical one. The bar over the second stays in place.
      const left = 946 + 6 * (n - 1)
      for (let y = 495; y < 538; y++) for (let x = 936; x < 992; x++) {
        const bar = y < 498 && ((x >= left && x < left + 13) || (x >= 976 && x < 979))
        if (bar || madeUpAt(n, x, y)) rgba.fill(65535, 4 * (y * W + x), 4 * (y * W + x) + 3)
      }
      e.put(n, rgba)
    }
    const full = await run(false), live = await run(true)
    const equal = full.mask.every((v, i) => v === live.mask[i])
    return { full: full.result, live: live.result, equal, uncaptured: [...g.uncaptured] }
  } finally {
    e.destroy()
  }
}

/** Compare an output with the two-axis display filter and the stationary
 * proof with separate lighting passes, including both clamped edges. */
export const diagonalChecks = async (power: Power, extra?: 'many' | 'hold' | 'colour') => {
  const { g, table } = await onCard(power)
  const { device } = g
  const e = await engine(g, 'reference', table, 4)
  const track = madeUpTrack(W, H)
  const colour = extra === 'colour'
  for (let n = 0; n < track.frames; n++) {
    track.matrices![9 * n + 2] = (colour ? -7.9999375 : 6.875) * n
    track.matrices![9 * n + 5] = (colour ? 12.375 : -2.125) * n
  }
  const tracks = [track]
  if (extra && !colour) {
    const shifts: [number, number][] = extra === 'many' ? [[-7.5, 2.5], [16.125, -7.875], [-6.9999997, 9.0000003],
      [-15.25, -11.125], [6.75, -2.375], [17.5, -16.5], [-13.125, 12.5]] : [[8.125, 3.25]]
    for (const [dx, dy] of shifts) {
      const other = madeUpTrack(W, H)
      for (let n = 0; n < track.frames; n++) {
        const k = extra === 'hold' ? Math.min(n, 1) : n
        other.matrices![9 * n + 2] = dx * k
        other.matrices![9 * n + 5] = dy * k
      }
      tracks.push(other)
    }
  }
  if (extra === 'many') tracks.reverse()
  const shot = { tracks, count: track.frames, carry: AUTO_CARRY }
  const tau = 0.02
  const plan = planOf({ ...shot, lead: tracks.indexOf(track), curves: tracks.map(curveOf), tau }, 1.4)
  const digest = async (b: GPUBuffer) => hex(await crypto.subtle.digest('SHA-256', await read(device, b)))
  const size = e.sides.n.size
  const field = async (lighting: GPUBuffer, side: number) => {
    const data = await read(device, lighting, size, side * size)
    const pixels = new Float32Array(data)
    for (let i = 3; i < pixels.length; i += 4) {
      const tag = Math.abs(pixels[i]!)
      if (tag !== 4 + 2 * side && tag !== 5 + 2 * side) throw new Error(`Incomplete lighting on side ${side}`)
    }
    return hex(await crypto.subtle.digest('SHA-256', data))
  }
  const run = async (readingsOnly: boolean) => {
    const lighting = device.createBuffer({ size: 2 * size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
    let c: GateCard | undefined
    try {
      // A previous run on this engine already prepared exactly this drawing.
      if (readingsOnly) device.queue.writeBuffer(e.sides.P, 0, new Float32Array(W * H * 4).fill(2))
      c = await gateOn(g, e, { drags: false, readingsOnly, band: 123, lighting })
      const [row] = await c.batch([{ plan, shot, tau }])
      const words = extra && !colour && await wordsOf(device, c.follow!, W * H)
      // The held neighbour needs only strict matches and their possible carriers.
      if (extra === 'hold' && words) for (let i = 0; i < words.length; i++) {
        const w = words[i]!
        words[i] = w & 0x11111111 ? w & 0x33333333 : 0
      }
      return {
        row, prepared: await digest(e.sides.P), moved: await digest(e.movedOf(plan)), lighting: [await field(lighting, 0), await field(lighting, 1)],
        holds: await planeOf(device, c.follow!), frame: c.plane?.n, warp: c.stats.encoded.warpRows ?? 0,
        shifts: c.stats.encoded.holdsShift ?? 0,
        ...(words && {
          tracks: words.reduce((a, b) => (a | b) >>> 0, 0),
          flags: hex(await crypto.subtle.digest('SHA-256', words)),
          mask: await digest(c.mask),
        }),
      }
    } finally {
      c?.destroy()
      lighting.destroy()
    }
  }
  try {
    const rgba = new Uint16Array(W * H * 4)
    for (let n = 0; n < track.frames; n++) {
      for (let i = 0; i < W * H; i++) {
        const x = i % W, y = Math.floor(i / W)
        const k = Math.imul((x - n * 7) >> 2, 1936293) ^ Math.imul((y + n * 2) >> 2, 83473)
        rgba.fill(x > 900 && x < 980 && y > 500 && y < 520 ? 65535 : k & 32767, 4 * i, 4 * i + 3)
        if (colour || extra === 'many') {
          rgba[4 * i + 1] = x % 23 === 22 ? 65535 : 0
          rgba[4 * i + 2] = y % 23 === 22 ? 1 : (k >>> 10) & 65535
        }
      }
      e.put(n, rgba)
    }
    const full = await run(false), live = await run(true)
    const output = e.outputDirect(plan, tau)
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass()
    output.job![0](pass)
    pass.end()
    device.queue.submit([enc.finish()])
    return { full, live, display: await digest(output.moved), uncaptured: [...g.uncaptured] }
  } finally {
    e.destroy()
  }
}

/** Count moved neighbours and the bracketing reads in the middle drawing's mask.
 * The high bits of the single-track follow and mask words are unused. */
export const followReads = async (power: Power) => {
  const { table } = await onCard(power)
  const g = await open(power)
  const make = g.device.createShaderModule.bind(g.device)
  const change = (code: string, from: string, to: string) => {
    if (code.split(from).length !== 2) throw new Error(`not once in the module: ${from}`)
    return code.replace(from, to)
  }
  g.device.createShaderModule = (d) => {
    if (!d.code.includes('fn followsCore(')) return make(d)
    let code = change(d.code, 'fn movedAt(',
      'var<private> made: u32;\nfn movedAt(layer: u32, m: Move, x: i32, y: i32) -> vec3f { made++; return readMoved(layer, m, x, y); }\nfn readMoved(')
    code = change(code, 'follow[y * W + g.x] = word;', 'follow[y * W + g.x] = word | (made << 16u);')
    code = change(code, 'fn texel(',
      'var<private> fetched: u32;\nfn texel(layer: u32, x: i32, y: i32) -> vec3f { fetched++; return fetchPixel(layer, x, y); }\nfn fetchPixel(')
    code = change(code, 'mask[i] = bits;', 'mask[i] = bits | (fetched << 16u);')
    return make({ ...d, code })
  }
  const e = await engine(g, 'reference', table)
  const card = await gateOn(g, e, { drags: false })
  try {
    const track = { ...madeUpTrack(W, H), model: 'similarity' as const }
    track.matrices = track.matrices!.map((v, i) => i % 9 === 0 || i % 9 === 4 ? v + Math.floor(i / 9) / 100000 : v)
    const shot = { tracks: [track], count: MADE_UP.count }
    for (let n = 0; n < shot.count; n++) {
      const rgba = new Uint16Array(W * H * 4)
      for (let i = 0; i < W * H; i++) rgba.fill(madeUpAt(n, i % W, Math.floor(i / W)) * 65535, 4 * i, 4 * i + 3)
      e.put(n, rgba)
    }
    const run = async (t: number) => {
      const plan = planOf({ ...shot, lead: 0, curves: [curveOf(track)], tau: MADE_UP.tau }, t)
      const [seen] = await card.batch([{ plan, shot, tau: MADE_UP.tau }])
      let once = 0, twice = 0, missing = 0
      for (const word of await wordsOf(g.device, card.mask, W * H)) {
        const times = word >>> 16
        if (times === 1) once++
        if (times === 2) twice++
        if (times !== 2 && (word & (1 << MASK.apart))) missing++
      }
      return { seen: seen!, reads: { once, twice, missing } }
    }
    const { seen, reads } = await run(1.4)
    const words = await wordsOf(g.device, card.follow!, W * H)
    let made = 0, told = 0
    for (const w of words) {
      made += (w >>> 16) & 3
      if (w & 15) told++
    }
    const brackets = [reads, (await run(0.6)).reads]
    return { made, told, brackets, pixels: W * H, stuck: seen.stuck, torn: seen.torn, uncaptured: [...g.uncaptured] }
  } finally {
    card.destroy()
    e.destroy()
    g.device.destroy()
  }
}

/** A stationary patch is held only if neither the lead nor any other moving
 * track explains it. Exercise either neighbour and both sides of the noise limit. */
export const heldPatches = async (power: Power) => {
  const { g, table } = await onCard(power)
  const { e, card } = await madeOn(power)
  const track = (x: number, y: number): Track => ({
    model: 'translation', support: 0.5, size: [H, W], frames: 3,
    matrices: Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, x, 0, 1, y, 0, 0, 1, 1, 0, 2 * x, 0, 1, 2 * y, 0, 0, 1]),
  })
  const tau = Math.fround(table[65535]! - table[64511]!)
  const patches = [[932, 500], [127, 210], [251, 64], [192, 0], [310, H - 9], [W - 11, 760]] as const
  const rgba = new Uint16Array(W * H * 4)
  for (const [x, y] of patches) {
    for (let j = y; j < y + 9; j++) {
      const start = 4 * (j * W + x)
      rgba.fill(65535, start, start + 4 * 11)
    }
  }
  // Leave the centre black so the two positions disagree by more than 2 tau.
  // Its surrounding pixels put the interval residual just below, at and above tau.
  const before = rgba.slice()
  const centres = patches.map(([x, y]) => (y + 4) * W + x + 5)
  for (const [k, centre] of centres.slice(0, 3).entries()) {
    for (const dx of [-24, 24]) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) {
      if (x === 0 && y === 0) continue
      const start = 4 * (centre + dx + y * W + x)
      before.fill(64512 - k, start, start + 3)
    }
  }
  e.forget()
  card.forget()
  e.put(0, before)
  e.put(1, rgba)
  e.put(2, rgba)
  const lead = track(24, 0)
  const results = []
  try {
    for (const tracks of [[lead], [lead, track(0, 2)], [lead, track(0, 24)], [track(24.25, -0.125)]]) {
      const shot = { tracks, count: 3 }
      const plan = planOf({ ...shot, lead: 0, tau, curves: tracks.map(curveOf) }, 1.4)
      await card.batch([{ plan, tau, shot, k: 0 }])
      const mask = await wordsOf(g.device, card.follow!, W * H / 32, HOLDS)
      const bits = centres.map((i) => (mask[i >>> 5]! >>> (i & 31)) & 1)
      results.push({ frame: card.plane?.n, bits })
      card.forget()
    }
    return { results, uncaptured: [...g.uncaptured] }
  } finally {
    e.forget()
    card.forget()
  }
}

/** Still lines that a pan of 4 px a frame and a turn of up to 9 carry: the pixels the gate counts and the least of their ways, with live
 * Auto's floor and with the reference's. */
export const carriedLines = async (power: Power) => {
  const { g } = await onCard(power)
  const { e, card } = await madeOn(power)
  const rgba = new Uint16Array(W * H * 4)
  for (let i = 0; i < W * H; i++) if (Math.abs(i % W % 40 - 20) < 2) rgba.fill(65535, 4 * i, 4 * i + 3)
  const leadOf = (model: Track['model'], at: (n: number) => number[]): Track => ({ model, support: 0.5, size: [H, W], frames: 3, matrices: Float64Array.from([0, 1, 2].flatMap(at)) })
  const x = (W - 1) / 2, y = (H - 1) / 2
  const turn = (n: number) => {
    const c = Math.cos(0.0082 * n), s = Math.sin(0.0082 * n)
    return [c, -s, x - c * x + s * y, s, c, y - s * x - c * y, 0, 0, 1]
  }
  e.forget()
  card.forget()
  for (let n = 0; n < 3; n++) e.put(n, rgba)
  const results = []
  const live = await gateOn(g, e, { readingsOnly: true, drags: false })
  try {
    const pan = leadOf('translation', (n) => [1, 0, 4 * n, 0, 1, 0, 0, 0, 1]), turned = leadOf('similarity', turn)
    for (const [lead, t, carry] of [[pan, 1.4, AUTO_CARRY], [pan, 1.4], [turned, 1.2, AUTO_CARRY], [turned, 1.4]] as const) {
      const shot = { tracks: [lead], count: 3, carry }
      const plan = planOf({ ...shot, lead: 0, tau: 4 / 255, curves: [curveOf(lead)] }, t)
      const [read] = await card.batch([{ plan, tau: 4 / 255, shot, k: 0 }])
      const a = leadReading(shot, plan)
      let least = Infinity
      ;(await wordsOf(g.device, card.mask)).forEach((m, i) => {
        const u = i % W, v = Math.floor(i / W)
        if ((m >>> MASK.carried) & 1) least = Math.min(least, Math.hypot(a[0]! * u + a[1]! * v + a[2]! - u, a[3]! * u + a[4]! * v + a[5]! - v))
      })
      const before = live.stats.encoded.follows ?? 0
      const [checked] = await live.batch([{ plan, tau: 4 / 255, shot }])
      results.push({ pixels: read!.carried, least, checked: checked!.carried, follows: (live.stats.encoded.follows ?? 0) - before })
      card.forget()
    }
    return { results, uncaptured: [...g.uncaptured] }
  } finally {
    live.destroy()
    e.forget()
    card.forget()
  }
}

/** Compare shared and independent reversal checks during a rest followed by a translation. */
export const restingTriples = async (power: Power) => {
  const { g, table } = await onCard(power)
  const count = 6
  const track: Track = { ...madeUpTrack(W, H), frames: count,
    matrices: Float64Array.from(Array.from({ length: count }, (_, i) => [1, 0, i === count - 1 ? 5 : 0, 0, 1, 0, 0, 0, 1]).flat()) }
  const shot = { count, tracks: [track], lead: 0, tau: MADE_UP.tau, zone: new Uint32Array(256).fill(0xffffffff),
    firstOutput: 0, instants: Array.from({ length: 15 }, (_, i) => i / 5) }
  const data = new Uint16Array(W * H * 4)
  const frames: Frames = { range: async (a, b, store) => {
    for (let n = a; n < b; n++) {
      let seed = 13 + n
      for (let i = 0; i < data.length; i += 4) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
        data.fill(seed >>> 16, i, i + 3)
      }
      store.put(n, data)
    }
    return undefined
  } }
  const run = async (readingsOnly: boolean) => {
    const result = await attempt({ g, source: 'reference', table }, shot, frames, {
      stop: false, policy: DEFAULT, card: { readingsOnly },
    })
    if (result.stage !== 'judged') throw new Error(result.words ?? result.why)
    return { calls: result.cost.calls, readings: result.outputs.map((o) => o.read.drag), held: result.held }
  }
  return { full: await run(false), live: await run(true), uncaptured: [...g.uncaptured] }
}

/** Compare every live tile with full diagnostics on a mixed image or a diagonal pan, in the outputs at these instants.
 * The texture moves with the camera for continuous motion and stays put for a reversal.
 * A requested width fixes the live cost history and reports the sizes of the measured pieces. */
export const mixedTiles = async (power: Power, kind: 'mixed' | 'continuous' | 'reversed' = 'mixed', instants: readonly number[] = kind === 'mixed' ? [0, 0.4, 0.8, 1.2, 1.6, 2] : [0, 0.4, 0.8], width?: 28 | 42) => {
  const { g, table } = await onCard(power)
  const track = madeUpTrack(W, H)
  const dy = kind === 'mixed' ? 0 : -4
  for (let n = 0; n < track.frames; n++) {
    track.matrices![9 * n + 5] = dy * n
    if (kind === 'mixed') track.matrices![9 * n + 2] = 5 * n
  }
  const tracks = [track]
  const shot = { tracks, count: MADE_UP.count }
  const moved = { ...shot, lead: 0, tau: MADE_UP.tau, curves: tracks.map(curveOf) }
  const run = async (readingsOnly: boolean) => {
    const e = await engine(g, 'reference', table, 4)
    const spread = spreadOf(instants), ns = instants.map((t) => nearest(t, shot.count))
    const widths: number[] = []
    let costs: Costs | undefined
    if (readingsOnly && width) {
      // Keep submissions separate and price a 14-tile row against the 12 ms queue limit.
      const fixed: Costs = { masks: { rows: H, ms: 2, packs: false } }
      for (let i = 0; i < RECENT; i++) learn(fixed, 'drag', GROUP, width === 28 ? 5 : 2)
      costs = new Proxy(fixed, {
        set(target, key, next: NonNullable<Costs[string]>) {
          if (key === 'drag') widths.push(next.told!.at(-1)![0])
          return key === 'drag' || key === 'masks' || Reflect.set(target, key, next)
        },
      })
    }
    const card = await gateOn(g, e, { readingsOnly, spread, costs,
      primaryCalls: spread === 2 ? new Set(callsOf(ns, spread)) : undefined,
      standardCalls: spread === 2 ? standardCalls(ns, 0) : undefined,
      band: readingsOnly && kind === 'mixed' ? 53 : undefined })
    try {
      const data = new Uint16Array(W * H * 4)
      for (let k = 0; k < shot.count; k++) {
        let seed = 23
        const step = kind === 'continuous' ? k : 0
        // A two-pixel shift at t = 0.4. Each isolated dot is the only
        // point over 2 tau in its 9 by 9 neighbourhood.
        if (kind === 'mixed') {
          for (const [x, count] of [[0, 655], [384, 656]] as const) {
            for (let j = 0; j < count; j++) {
              const i = 4 * ((12 + 9 * Math.floor(j / 26)) * W + x + 12 + 9 * (j % 26))
              data.fill(65535, i, i + 3)
            }
          }
        }
        const start = kind === 'mixed' ? 1088 : 0
        if (kind === 'mixed') {
          for (let y = 0; y < H; y++) data.fill(y % 2 * 65535, (y * W + 704) * 4, (y * W + start) * 4)
        }
        for (let y = 0; y < H; y++) for (let x = start; x < W; x++) {
          seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
          const i = 4 * (((y + dy * step + H) % H) * W + (x + MADE_UP.speed * step) % W)
          data.fill(seed >>> 16, i, i + 3)
        }
        e.put(k, data)
      }
      const rows = []
      const source = { ...moved, readingsOnly }
      const grids = []
      let words: Uint32Array | undefined
      for (const [k, t] of instants.entries()) {
        const next = instants[k + 1]
        const plan = planOf(source, t, false, next === undefined ? shot.count : nearest(next, shot.count))
        rows.push(...await card.batch([{ shot, k, plan, tau: moved.tau }]))
        if (kind === 'mixed' && (k === 2 || k === 5)) {
          const data = await read(g.device, card.sums, (2 * spreadOf(instants) + 1) * W * DETAIL_ROWS * 4, W * H * 4)
          grids.push(hex(await crypto.subtle.digest('SHA-256', data)))
        }
        if (!words && rows.at(-1)?.drag) {
          words = await wordsOf(g.device, card.records!, RECORD * TILES)
        }
      }
      return { rows, words: words!, grids, widths }
    } finally {
      card.destroy()
      e.destroy()
    }
  }
  const full = await run(false), live = await run(true)
  const values = new Float32Array(full.words.buffer)
  const liveValues = new Float32Array(live.words.buffer)
  let omitted = 0, errors = 0, noPeak = 0, discarded = 0
  for (let at = 0; at < full.words.length; at += RECORD) {
    const possible = [0, 1, 2].some((p) => full.words[at + 21 + p] !== 0 && values[at + p]! >= Math.fround(PEAK))
    const skipped = live.words[at + 20] === 0xffffffff
    if (skipped) omitted++
    const textured = values[at + 20]! >= TEXTURED_PIXELS
    if (skipped === (textured && possible)) errors++
    if (!textured) continue
    if (skipped) noPeak++
    // Only a sub-threshold rank may become the sparse sentinel. The origin
    // and every decision bit still have to agree, even on the threshold.
    for (let rank = 0; rank < 3; rank++) {
      const unused = values[at + rank]! < Math.fround(PEAK) && liveValues[at + rank] === -1 &&
        live.words[at + R.index + rank] === 0
      if (unused) discarded++
      for (const field of [R.tops, R.there, R.x, R.y, R.judged, R.dragged, R.index]) {
        if (skipped && field !== R.tops && field !== R.index) continue
        if (unused && (field < R.judged || field === R.index)) continue
        const i = at + field + rank
        if (full.words[i] !== live.words[i]) errors++
      }
    }
    if (!skipped) for (let i = at + R.textured; i < at + R.index; i++) {
      if (full.words[i] !== live.words[i]) errors++
    }
  }
  const edge = [0, 3].map((tile) => {
    const at = tile * RECORD
    return { count: values[at + 20], peak: values[at], skipped: live.words[at + 20] === 0xffffffff }
  })
  return { full: full.rows, live: live.rows, widths: live.widths, errors, omitted, noPeak, discarded, edge, grids: [full.grids, live.grids], uncaptured: g.uncaptured }
}

/** A solid black frame pans past the edge. A white neighbour is refused, a black one accepted.
 * The third frame, where present, is black and reaches only within half a pixel of a missing column. */
export const bareStrips = async (power: Power) => {
  const { g } = await onCard(power)
  const { e, card } = await madeOn(power)
  const black = new Uint16Array(W * H * 4), white = new Uint16Array(W * H * 4).fill(65535)
  const live = await gateOn(g, e, { readingsOnly: true, drags: false })
  const patches: (readonly number[])[] = []
  const test = async (dx: number, dy: number, same = false, extra?: number) => {
    e.forget()
    card.forget()
    live.forget()
    const moves = [[0, 0], [dx, dy], ...(extra === undefined ? [] : [[extra, 0]])]
    const count = moves.length
    const track: Track = {
      model: 'translation', support: 1, size: [H, W], frames: count,
      matrices: Float64Array.from(moves.flatMap(([x, y]) => [1, 0, x!, 0, 1, y!, 0, 0, 1])),
    }
    for (let k = 0; k < count; k++) e.put(k, k === 1 && !same ? white : black)
    const tau = 0.01, shot = { tracks: [track], count }
    const plan = planOf({ ...shot, lead: 0, curves: [curveOf(track)], tau, fill: 'own', measureEdge: true }, 0.25)
    const [read] = await card.batch([{ plan, tau, shot, k: 0 }])
    const [selected] = await live.batch([{ plan, tau, shot }])
    patches.push(selected!.bare)
    return read!.bare
  }
  try {
    const results = [
      await test(30, 0), await test(30 + 1e-8, 0), await test(-30 - 1e-8, 0),
      await test(0, 30), await test(0, -30 - 1e-8), await test(30, 0, true),
      await test(5, 0), await test(6, 0), await test(17.5, 0, false, 0.25),
    ]
    return { results, patches, passes: live.stats.encoded.patches, uncaptured: [...g.uncaptured] }
  } finally {
    live.destroy()
    e.forget()
    card.forget()
  }
}

/** Known shifts on the left side, with and without a change in tone. Compare the second piece,
 * wholly inside the made-up crop, through both the reference and the tab's colour path. */
export const seamPatterns = async (power: Power, source: 'reference' | 'tab') => {
  const { g, table } = await onCard(power)
  const { device } = g
  const e = await engine(g, source, table, 1)
  const params = e.buffer(512, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), results = e.buffer(BAND_WORDS * 4)
  try {
    const draw = await seamOn(device, e, params, results, 256, true)
    const live = await seamOn(device, e, params, results, 256, true, true)
    if (source === 'tab') e.setColour(repairOf({ format: 'I420', matrix: 'bt709' }))
    const frame = source === 'tab' ? new Uint8Array(W * H * 4) : new Uint16Array(W * H * 4)
    const pair = { n: 0, m: 1, side: 0 as const }
    const fits = []
    let packed: number[] = []
    for (const scene of scenes) {
      for (const [m, pic] of pictures(scene).entries()) {
        for (let y = 0; y < HEIGHT; y++) for (let x = 0; x < WIDTH; x++) {
          const v = pic[y * WIDTH + x]!
          const p = 4 * (y * W + x)
          frame.fill(source === 'tab' ? Math.round(v / 257) : v, p, p + 3)
        }
        e.put(m, frame)
      }
      const track: Track = {
        model: 'translation', size: [H, W], frames: 2, support: 1,
        matrices: Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, scene.offset, 0, 1, 0, 0, 0, 1]),
      }
      const run = async (encode: typeof draw, shorten = false) => {
        const enc = device.createCommandEncoder()
        enc.clearBuffer(results)
        if (!packed.length) {
          enc.clearBuffer(e.sides.n)
          enc.clearBuffer(e.sides.moved)
        }
        const pass = enc.beginComputePass()
        if (shorten) {
          const dispatch = pass.dispatchWorkgroups.bind(pass)
          pass.dispatchWorkgroups = (x, y, z) => dispatch(x, y === 169 ? 168 : y, z)
        }
        const words = new Uint32Array(128)
        let entry = 0
        encode(pass, pair, 0, track, scene.tau / 255, 0, words, () => entry++)
        pass.end()
        device.queue.writeBuffer(params, 0, words)
        device.queue.submit([enc.finish()])
        if (!packed.length) {
          // The middle of the first frame row is outside both left strips.
          // At compact stride it holds a sample of each bright crop.
          const sample = async (b: GPUBuffer) => new Float32Array(await read(device, b, 16, W / 2 * 16))[0]!
          packed = [await sample(e.sides.n), await sample(e.sides.moved)]
        }
        return new Float32Array((await wordsOf(device, results, BAND_WORDS)).buffer)
      }
      const values = await run(draw), compact = await run(live)
      const piece = readBands([pair], values, true)[0]!.pieces[1]!
      readBands([pair], compact, true, scene.tau)
      // Repeating the same pair leaves the preceding search's stamps in scratch.
      const short = scene === scenes[0] ? Array.from(await run(live, true)) : undefined
      fits.push({ ...piece, cover: values[6]!, full: Array.from(values), live: Array.from(compact), short })
    }
    return { fits, packed, uncaptured: [...g.uncaptured] }
  } finally {
    params.destroy()
    results.destroy()
    e.destroy()
  }
}

/** Two batches on frame zero, both supplied by the same neighbour. The second should reuse the band
 * without damaging either the prepared frame or the masks. */
export const seamStrips = async (power: Power, readingsOnly = false) => {
  const { g, costs } = await onCard(power)
  const { e, card } = await madeOn(power)
  const reading = await gateOn(g, e, { drags: false, costs, seam: 'full', readingsOnly })
  try {
    e.forget()
    const black = new Uint16Array(W * H * 4)
    const count = 2, tau = 0.01
    e.put(0, black)
    e.put(1, black)
    const track: Track = {
      model: 'translation', support: 1, size: [H, W], frames: count,
      matrices: Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 32, 0, 1, 0, 0, 0, 1]),
    }
    const shot = { tracks: [track], count }
    const run = async (t: number) => {
      const plan = planOf({ ...shot, lead: 0, curves: [curveOf(track)], tau, fill: 'own', measureEdge: true, readingsOnly }, t)
      const [read] = await reading.batch([{ plan, shot, tau }])
      return { read: read!, pairs: reading.stats.seams }
    }
    const results = [await run(0), await run(0.25), await run(0.375)]
    return { results, uncaptured: [...g.uncaptured] }
  } finally {
    reading.destroy()
    e.forget()
    card.forget()
  }
}

declare global {
  interface Window { gate: { gateCase: typeof gateCase, attemptCase: typeof attemptCase, edgeCase: typeof edgeCase, madeUp: typeof madeUp, selectedMotion: typeof selectedMotion, isolatedTracks: typeof isolatedTracks, diagonalChecks: typeof diagonalChecks, followReads: typeof followReads, heldPatches: typeof heldPatches, carriedLines: typeof carriedLines, restingTriples: typeof restingTriples, mixedTiles: typeof mixedTiles, bareStrips: typeof bareStrips, seamStrips: typeof seamStrips, seamPatterns: typeof seamPatterns } }
}
window.gate = { gateCase, attemptCase, edgeCase, madeUp, selectedMotion, isolatedTracks, diagonalChecks, followReads, heldPatches, carriedLines, restingTriples, mixedTiles, bareStrips, seamStrips, seamPatterns }
