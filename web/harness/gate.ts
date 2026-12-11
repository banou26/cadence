import type { Gpu, Power } from '../src/device.ts'
import type { Costs, GateCard, Job, Read } from '../src/gate/card.ts'
import type { Engine } from '../src/render/index.ts'
import type { Plan } from '../src/render/host.ts'
import type { Track } from '../src/record/track.ts'

import { open } from '../src/device.ts'
import { gateOn, MASK, windowMost } from '../src/gate/card.ts'
import { H, W } from '../src/host.ts'
import { planOf } from '../src/render/host.ts'
import { engine, LAYERS } from '../src/render/index.ts'
import { curveOf } from '../src/record/track.ts'

// The gate's page of the harness (slice 6, step 4): the border and whole-frame rows of a moved attempt made on the card
// (src/gate/card.ts) beside the engine's outputs, fed a golden case of the reference's gate (web/tools/analysis.py gate,
// served from $CADENCE_GOLDEN/gate/<run>-<shot>/): its uint16 frames, tracks, tau and instants. Every output's counts and
// window maxima come back; for the outputs whose masks the case stores, the masks bad, ghost and apart are compared bit
// for bit with the reference's and the window maxima made again from the card's own masks (`gateCase`).

const FRAME16 = W * H * 3 * 2
const KEPT = ['bad', 'ghost', 'apart'] as const

type GateCase = {
  count: number, size: [number, number], instants: number[], tau: number, lead: number | null,
  tracks: { model: string, support: number }[], masks: { outputs: number[], order: string[], bytes: number } | null,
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
const kept = new Map<Power, Promise<{ g: Gpu, e: Engine, card: GateCard, costs: Costs, banded: Map<number, Promise<GateCard>> }>>()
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

/** The frames an output's plan reads: n, the fill's candidates, the readings' frames. */
const framesOf = (plan: Plan) => [...new Set([plan.n, ...plan.candidates.map((c) => c.m), ...plan.readings.map((r) => r.frame)])]

type Stored = {
  k: number, t: number,
  // pixels whose bit differs from the reference's, and the first of them (x, y, ours)
  differ: Record<typeof KEPT[number], number>, where: Record<typeof KEPT[number], [number, number, number][]>,
  // the window maxima made again on the host from the card's own masks, beside the card's
  windows: { bad: [number, number], ghost: [number, number] },
}

/** One golden case of the gate through the card on `power`: every output's counts (`only`: the outputs up to the
 * largest named, the others' counts not returned), the stored outputs' masks bit for bit, and what the card cost.
 * `compare` false: no batch ends at a stored output and no mask is read, the batches as an attempt would run them.
 * `band`: every pass cut in bands of at most that many rows, so that the band edges are compared too. */
export const gateCase = async (power: Power, name: string, only?: number, compare = true, band?: number) => {
  const on = await onCard(power)
  const { g, e, costs, banded } = on
  if (band !== undefined && !banded.has(band)) banded.set(band, gateOn(g, e, { costs, band }))
  const card = band === undefined ? on.card : await banded.get(band)!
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
  const last = only ?? c.instants.length - 1
  const plans = c.instants.slice(0, last + 1).map((t) => planOf(moved, t))
  const stored = new Set(compare ? c.masks?.outputs ?? [] : [])
  const masks = c.masks ? await gunzip(await bytes(`${base}/masks.bits.gz`)) : undefined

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
  const maskBack = async () => {
    const staging = device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const enc = device.createCommandEncoder()
    enc.copyBufferToBuffer(card.mask, 0, staging, 0, W * H * 4)
    device.queue.submit([enc.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const words = new Uint32Array(staging.getMappedRange().slice(0))
    staging.unmap()
    staging.destroy()
    return words
  }

  card.stats.longestGpu = 0
  card.stats.longestWall = 0
  const s0 = { ...card.stats, ms: { ...card.stats.ms }, pieces: { ...card.stats.pieces }, encoded: { ...card.stats.encoded } }
  const reads: (Read & { k: number, t: number, kind: string })[] = []
  const compared: Stored[] = []
  const t0 = performance.now()
  for (let k = 0; k < plans.length;) {
    // the outputs a batch may take: their frames together in the store's layers, and a stored output last
    let j = k, lo = Infinity, hi = -Infinity
    while (j < plans.length) {
      const f = framesOf(plans[j]!)
      const a = Math.min(lo, ...f), b = Math.max(hi, ...f)
      if (j > k && b - a >= LAYERS) break
      lo = a
      hi = b
      j++
      if (stored.has(j - 1)) break
    }
    for (let m = lo; m <= hi; m++) if (plans.slice(k, j).some((p) => framesOf(p).includes(m))) await put(m)
    const jobs: Job[] = plans.slice(k, j).map((plan) => ({ plan, tau: c.tau }))
    const got = await card.batch(jobs)
    got.forEach((r, i) => reads.push({ ...r, k: k + i, t: c.instants[k + i]!, kind: plans[k + i]!.lead.translation ? 'translation' : 'other' }))
    const end = k + got.length - 1
    if (stored.has(end) && masks) {
      const words = await maskBack()
      const at = c.masks!.outputs.indexOf(end) * c.masks!.order.length
      const differ = { bad: 0, ghost: 0, apart: 0 }, where: Stored['where'] = { bad: [], ghost: [], apart: [] }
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
      const bit = (b: number) => Uint8Array.from(words, (w) => (w >>> b) & 1)
      const r = got.at(-1)!
      compared.push({ k: end, t: c.instants[end]!, differ, where, windows: { bad: [windowMost(bit(MASK.bad), W, H), r.badMost], ghost: [windowMost(bit(MASK.ghost), W, H), r.ghostMost] } })
    }
    k += got.length
  }
  const ms = performance.now() - t0
  const delta = (a: Record<string, number | undefined>, b: Record<string, number | undefined>) =>
    Object.fromEntries(Object.keys(a).map((x) => [x, (a[x] ?? 0) - (b[x] ?? 0)]))
  const st = card.stats
  return {
    info: g.info, name, outputs: reads.length, reads, compared, ms,
    cost: {
      submits: st.submits - s0.submits, batches: st.batches - s0.batches, longestGpu: st.longestGpu, longestWall: st.longestWall,
      ms: delta(st.ms, s0.ms), pieces: delta(st.pieces, s0.pieces), encoded: delta(st.encoded, s0.encoded), bytes: card.bytes, engineBytes: e.bytes,
    },
    costs: { ...card.costs },
    uncaptured: [...g.uncaptured],
  }
}

declare global {
  interface Window { gate: { gateCase: typeof gateCase } }
}
window.gate = { gateCase }
