import type { Gpu, Power } from '../src/device.ts'
import type { Costs, GateCard, Job, Read } from '../src/gate/card.ts'
import type { Shot } from '../src/gate/follows.ts'
import type { Engine } from '../src/render/index.ts'
import type { Plan } from '../src/render/host.ts'
import type { Track } from '../src/record/track.ts'

import { open } from '../src/device.ts'
import { gateOn, MASK, windowMost } from '../src/gate/card.ts'
import { HOLDS, movingOf } from '../src/gate/follows.ts'
import { H, W } from '../src/host.ts'
import { planOf } from '../src/render/host.ts'
import { engine, LAYERS } from '../src/render/index.ts'
import { curveOf } from '../src/record/track.ts'
import { MADE_UP, madeUpAt, madeUpTrack, TWO, twoAt, twoTracks } from '../tests/gate/made-up.ts'
import { RECORD, TILES } from '../src/gate/drag.ts'
import { compareCall, GOLDEN_TILE } from '../tests/gate/drag-compare.ts'

// The gate's page of the harness (slice 6, steps 4 and 5): the rows of a moved attempt made on the card
// (src/gate/card.ts) beside the engine's outputs, fed a golden case of the reference's gate (web/tools/analysis.py gate,
// served from $CADENCE_GOLDEN/gate/<run>-<shot>/): its uint16 frames, tracks, tau and instants. Every output's counts and
// window maxima come back; for the outputs whose masks the case stores, the masks bad, ghost, apart, stuck and torn are
// compared bit for bit with the reference's and the window maxima made again from the card's own masks; every source
// frame's follows word is read and each moving track's strict, may and lone masks hashed as the case hashes them
// (`gateCase`). And the made-up cases of tests/gate/made-up.ts (`madeUp`). (Step 7) Every output carries its place `k`;
// comparing, every `dragged` call's tiles are read back after its batch and held against the case's drag.f32 here in
// the page (tests/gate/drag-compare.ts): the differing peaks come back, with their margins.

const FRAME16 = W * H * 3 * 2
const KEPT = ['bad', 'ghost', 'apart', 'stuck', 'torn', 'carried'] as const
const BITS = ['strict', 'may', 'lone'] as const

type GateCase = {
  count: number, size: [number, number], instants: number[], tau: number, lead: number | null,
  tracks: { model: string, support: number }[], masks: { outputs: number[], order: string[], bytes: number } | null,
  drags: { output: number, dragged: number, judged: number, tiles: number, offset: number }[],
}

const json = async <T>(url: string) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r.json() as Promise<T>
}
const bytes = async (url: string, start?: number, length?: number) => {
  const r = await fetch(url, start === undefined ? {} : { headers: { Range: `bytes=${start}-${start + length! - 1}` } })
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return new Uint8Array(await r.arrayBuffer())
}
const gunzip = async (b: Uint8Array) =>
  new Uint8Array(await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())

// per adapter: its device, the reference's engine (32 plan slots, the player's) and the gate's card, whose measured
// costs carry from case to case as an analyst's would; and, made when a case asks, a card on the same engine and costs
// that cuts every pass in bands of a few rows (`band`)
const kept = new Map<Power, Promise<{ g: Gpu, e: Engine, card: GateCard, costs: Costs, banded: Map<number, Promise<GateCard>>, bare?: Promise<GateCard> }>>()
const onCard = (power: Power) => {
  if (!kept.has(power)) {
    kept.set(power, (async () => {
      const g = await open(power)
      const table = new Float32Array((await bytes('/golden/to_float.f32')).buffer)
      const e = await engine(g, 'reference', table)
      const costs: Costs = {}
      return { g, e, card: await gateOn(g, e, { costs }), costs, banded: new Map<number, Promise<GateCard>>() }
    })())
  }
  return kept.get(power)!
}

/** The frames an output's plan reads: n, the fill's candidates, the readings' frames, and frame n's neighbours in the
 * shot, which its follows read. */
const framesOf = (plan: Plan, count: number) => [...new Set([plan.n, ...plan.candidates.map((c) => c.m), ...plan.readings.map((r) => r.frame), ...[plan.n - 1, plan.n + 1].filter((m) => m >= 0 && m < count)])]

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
/** A buffer of W x H words (or `words`) read back. */
const wordsOf = async (device: GPUDevice, buffer: GPUBuffer, size = W * H) => {
  const staging = device.createBuffer({ size: size * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const enc = device.createCommandEncoder()
  enc.copyBufferToBuffer(buffer, 0, staging, 0, size * 4)
  device.queue.submit([enc.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const words = new Uint32Array(staging.getMappedRange().slice(0))
  staging.unmap()
  staging.destroy()
  return words
}
/** Bit b of each word, as the case's masks are kept: one byte a pixel, row major. */
const bitOf = (words: Uint32Array, b: number) => Uint8Array.from(words, (w) => (w >>> b) & 1)
/** The holds plane (one bit a pixel, pixel i at bit i % 32 of word i / 32) of the follow buffer: count and SHA-256 of its
 * bool bytes, as the case hashes `_holds`' mask. */
const planeOf = async (device: GPUDevice, follow: GPUBuffer) => {
  const words = W * H / 32
  const staging = device.createBuffer({ size: words * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const enc = device.createCommandEncoder()
  enc.copyBufferToBuffer(follow, HOLDS * 4, staging, 0, words * 4)
  device.queue.submit([enc.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const w = new Uint32Array(staging.getMappedRange().slice(0))
  staging.unmap()
  staging.destroy()
  const m = Uint8Array.from({ length: W * H }, (_, i) => (w[i >>> 5]! >>> (i & 31)) & 1)
  return [m.reduce((x, v) => x + v, 0), hex(await crypto.subtle.digest('SHA-256', m))] as [number, string]
}
/** Each moving track's strict, may and lone of the follows word, by the track's index: count and SHA-256. */
const followsOf = async (words: Uint32Array, moving: number[]) => Object.fromEntries(await Promise.all(moving.map(async (i, s) => [String(i), Object.fromEntries(await Promise.all(BITS.map(async (name, b) => {
  const m = bitOf(words, 4 * s + b)
  return [name, [m.reduce((x, v) => x + v, 0), hex(await crypto.subtle.digest('SHA-256', m))]] as const
})))] as const))) as Record<string, Record<typeof BITS[number], [number, string]>>

type Stored = {
  k: number, t: number,
  // pixels whose bit differs from the reference's, and the first of them (x, y, ours)
  differ: Record<typeof KEPT[number], number>, where: Record<typeof KEPT[number], [number, number, number][]>,
  // the window maxima made again on the host from the card's own masks, beside the card's
  windows: Record<'bad' | 'ghost' | 'stuck' | 'torn' | 'carried', [number, number]>,
}

/** One golden case of the gate through the card on `power`: every output's counts (`only`: the outputs up to the
 * largest named, the others' counts not returned), the stored outputs' masks bit for bit, and what the card cost.
 * `compare` false: no batch ends at a stored output and no mask is read, the batches as an attempt would run them.
 * `band`: every pass cut in bands of at most that many rows, so that the band edges are compared too. `bare`: a card on
 * the same engine and costs that makes no proof (what the proofs cost, measured against it). */
export const gateCase = async (power: Power, name: string, only?: number, compare = true, band?: number, bare = false) => {
  const on = await onCard(power)
  const { g, e, costs, banded } = on
  if (band !== undefined && !banded.has(band)) banded.set(band, gateOn(g, e, { costs, band }))
  if (bare) on.bare ??= gateOn(g, e, { costs, proofs: false })
  const card = bare ? await on.bare! : band === undefined ? on.card : await banded.get(band)!
  const { device } = g
  e.forget()
  card.forget()
  const base = `/golden/gate/${name}`
  const c = await json<GateCase>(`${base}/case.json`)
  if (c.lead === null) throw new Error(`${name}: no lead`)
  const f64 = new Float64Array((await bytes(`${base}/tracks.f64`)).buffer)
  const tracks: Track[] = c.tracks.map((t, i) => ({
    model: t.model as Track['model'], support: t.support, size: c.size, frames: c.count, matrices: f64.subarray(9 * c.count * i, 9 * c.count * (i + 1)),
  }))
  const moved = { tracks, lead: c.lead, tau: c.tau, curves: tracks.map((t) => curveOf(t)), count: c.count }
  const shot: Shot = { tracks, count: c.count }
  const moving = movingOf(tracks)
  const last = only ?? c.instants.length - 1
  const plans = c.instants.slice(0, last + 1).map((t) => planOf(moved, t))
  const stored = new Set(compare ? c.masks?.outputs ?? [] : [])
  const masks = c.masks ? await gunzip(await bytes(`${base}/masks.bits.gz`)) : undefined
  // (step 7) every call's tiles as the reference made them
  const goldenTiles = compare && c.drags.length ? new Float32Array((await bytes(`${base}/drag.f32`)).buffer) : undefined
  const goldenOf = new Map(c.drags.map((d) => [d.output, d]))

  const put = async (m: number) => {
    if (e.inStore[m % LAYERS] === m) return
    const raw = new Uint16Array((await bytes(`${base}/frames.u16`, m * FRAME16, FRAME16)).buffer)
    const rgba = new Uint16Array(W * H * 4)
    for (let i = 0, j = 0; i < W * H; i++, j += 3) {
      rgba[4 * i] = raw[j]!
      rgba[4 * i + 1] = raw[j + 1]!
      rgba[4 * i + 2] = raw[j + 2]!
    }
    e.put(m, rgba)
  }

  card.stats.longestGpu = 0
  card.stats.longestWall = 0
  card.stats.longestOf = {}
  const s0 = { ...card.stats, ms: { ...card.stats.ms }, pieces: { ...card.stats.pieces }, encoded: { ...card.stats.encoded } }
  const reads: (Read & { k: number, t: number, kind: string })[] = []
  const compared: Stored[] = []
  const follows: { n: number, tracks: Awaited<ReturnType<typeof followsOf>> }[] = []
  // every proof the card made, read once its batch came back (comparing: one source frame a batch, so one proof)
  const holds: { n: number, mask: [number, string] }[] = []
  // (step 7) comparing: each call the card made, against the reference's at the same output
  const drags: { k: number, card: readonly [number, number], golden: [number, number] | null, compared?: ReturnType<typeof compareCall> }[] = []
  let tag = card.plane?.tag
  const t0 = performance.now()
  for (let k = 0; k < plans.length;) {
    // the outputs a batch may take: their frames together in the store's layers, a stored output last and, comparing,
    // one source frame's (so that each frame's follows word is read after its batch)
    let j = k, lo = Infinity, hi = -Infinity
    while (j < plans.length) {
      const f = framesOf(plans[j]!, c.count)
      const a = Math.min(lo, ...f), b = Math.max(hi, ...f)
      if (j > k && (b - a >= LAYERS || (compare && plans[j]!.n !== plans[k]!.n))) break
      lo = a
      hi = b
      j++
      if (stored.has(j - 1)) break
    }
    for (let m = lo; m <= hi; m++) if (plans.slice(k, j).some((p) => framesOf(p, c.count).includes(m))) await put(m)
    const jobs: Job[] = plans.slice(k, j).map((plan, i) => ({ plan, tau: c.tau, shot, k: k + i }))
    const got = await card.batch(jobs)
    if (compare && card.calls.length) {
      const calls = card.calls
      const rec = new Float32Array((await wordsOf(device, card.records!, calls.length * TILES * RECORD)).buffer)
      for (const { output, call } of calls) {
        const at = k + output, g = goldenOf.get(at)
        const mine = rec.subarray(call * TILES * RECORD, (call + 1) * TILES * RECORD)
        drags.push({
          k: at, card: got[output]!.drag!, golden: g ? [g.dragged, g.judged] : null,
          ...(g && goldenTiles && g.tiles === TILES && { compared: compareCall(mine, goldenTiles.subarray(g.offset, g.offset + g.tiles * GOLDEN_TILE), TILES) }),
        })
      }
    }
    // the follows word holds the batch's source frame: read once a frame
    if (compare && follows.at(-1)?.n !== plans[k]!.n) follows.push({ n: plans[k]!.n, tracks: await followsOf(await wordsOf(device, card.follow!), moving) })
    const plane = card.plane
    if (compare && plane && plane.tag !== tag) holds.push({ n: plane.n, mask: await planeOf(device, card.follow!) })
    tag = plane?.tag
    got.forEach((r, i) => reads.push({ ...r, k: k + i, t: c.instants[k + i]!, kind: plans[k + i]!.lead.translation ? 'translation' : 'other' }))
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
      compared.push({ k: end, t: c.instants[end]!, differ, where, windows: { bad: most(MASK.bad, r.badMost), ghost: most(MASK.ghost, r.ghostMost), stuck: most(MASK.stuck, r.stuckMost), torn: most(MASK.torn, r.tornMost), carried: most(MASK.carried, r.carriedMost) } })
    }
    k += got.length
  }
  const ms = performance.now() - t0
  const delta = (a: Record<string, number | undefined>, b: Record<string, number | undefined>) =>
    Object.fromEntries(Object.keys(a).map((x) => [x, (a[x] ?? 0) - (b[x] ?? 0)]))
  const st = card.stats
  return {
    info: g.info, name, outputs: reads.length, reads, compared, follows, holds, drags, ms,
    cost: {
      submits: st.submits - s0.submits, batches: st.batches - s0.batches, longestGpu: st.longestGpu, longestWall: st.longestWall,
      ms: delta(st.ms, s0.ms), pieces: delta(st.pieces, s0.pieces), encoded: delta(st.encoded, s0.encoded), bytes: card.bytes, engineBytes: e.bytes,
      longestOf: { ...st.longestOf }, proofBytes: card.proofBytes, dragBytes: card.dragBytes,
      proofs: st.proofs - s0.proofs, calls: st.calls - s0.calls,
    },
    costs: { ...card.costs },
    uncaptured: [...g.uncaptured],
  }
}

/** A made-up case of tests/gate/made-up.ts on `power` (every pass in bands of `band` rows when given): the first (one
 * track), or with `two` the second (two tracks at the frame's edge). Each output in a batch of its own, then its counts,
 * its bad, stuck and torn pixels, and its frame's strict, may and lone pixels of each moving track (by the track's
 * index), as lists of pixel indices. */
export const madeUp = async (power: Power, band?: number, two = false) => {
  const on = await onCard(power)
  const { g, e, costs, banded } = on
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

declare global {
  interface Window { gate: { gateCase: typeof gateCase, madeUp: typeof madeUp } }
}
window.gate = { gateCase, madeUp }
