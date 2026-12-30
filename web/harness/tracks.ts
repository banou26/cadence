import type { Gpu, Power } from '../src/device.ts'
import type { Chain, State } from '../src/link/chains.ts'
import type { TrackPair } from '../src/link/solve.ts'
import type { Matrix } from '../src/seeds/host.ts'

import { open, pipeline, storage } from '../src/device.ts'
import { f16bits, f32 } from '../src/host.ts'
import { cardOn } from '../src/link/card.ts'
import { chains, rigidOf } from '../src/link/chains.ts'
import { estimateOf, searchOf } from '../src/link/solve.ts'
import { alignmentTimes, alignOn } from '../src/link/measure.ts'
import { partsOf, tracksOn } from '../src/link/tracks.ts'
import { IDENTITY_MATRIX, shift } from '../src/seeds/host.ts'
import { golden, goldenBytes, goldenJson } from './golden.ts'

// The tracks' page of the harness (link2, slice 4): the tab's tracks held to the reference's golden shots (web/tools/
// analysis.py tracks, served from $CADENCE_GOLDEN/link/): every card measurement fed the reference's inputs
// (`tracksParts`), and estimate after the chains fed the reference's chains, candidates and luma (`tracksWhole`) or its
// candidates and luma alone (`tracksOwn`).

const CELLS = 32400
const FRAME16 = 1920 * 1080 * 2, FRAME32 = 1920 * 1080 * 4
const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}
const post = async (name: string, body: string) => {
  const r = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

type Ev = Record<string, unknown> & { fn: string }
type Doc = { frames: [number, number], n: number, tau: number, stride: number, mode: string, tracks: { model: string, support: number, matrices: number[][] }[], events: Ev[] }
type LinkCase = { n: number, stride: number, tau: number, run: string, shot: number, strict: boolean, linked: number, pairs: { matrices: number[][], models: string[], supports: number[], decisive: number }[], merged: { states: Record<string, string>, picks: Record<string, number> }[], rigid: { support: number, rigid: boolean }[] }

const apart = (a: Matrix, b: Matrix) => { const x = shift(a), y = shift(b); return Math.max(...x.map((v, i) => Math.abs(v - y[i]!))) }
/** A track's matrices against the reference's: the largest corner distance a frame (`frames`) and a step's (`stepsEach`,
 * the difference of two frames' corner shifts), and the largest of each (wire2, T5: each frame and step held to its
 * own bound). */
const differences = (ms: number[][], want: number[][]) => {
  const frames = ms.map((m, n) => apart(m, want[n]!))
  const stepsEach = ms.slice(1).map((m, k) => {
    const a = shift(m).map((v, j) => v - shift(ms[k]!)[j]!), b = shift(want[k + 1]!).map((v, j) => v - shift(want[k]!)[j]!)
    return Math.max(...a.map((v, j) => Math.abs(v - b[j]!)))
  })
  return { matrices: Math.max(0, ...frames), steps: Math.max(0, ...stepsEach), frames, stepsEach }
}

/** A golden shot loaded: the reference's tracks and case, every frame's f16 luma on the card, the f32 luma a frame at a
 * time when asked (kept), the blobs. */
const load = async (g: Gpu, name: string) => {
  const base = `link/${name}`
  const doc = await goldenJson<Doc>(`${base}/tracks.json`)
  const c = await goldenJson<LinkCase>(`${base}/case.json`)
  const blobs = new Float32Array(await golden(`${base}/tracks.f32`))
  const frames: GPUBuffer[] = []
  for (let k = 0; k < doc.n; k++) frames.push(storage(g.device, await goldenBytes(`${base}/luma.f16`, k * FRAME16, FRAME16)))
  const f32s = new Map<number, GPUBuffer>()
  const fetched = new Map<number, Promise<void>>()
  const want = async (q: number) => {
    if (!fetched.has(q)) fetched.set(q, goldenBytes(`${base}/luma.f32`, q * FRAME32, FRAME32).then((b) => { f32s.set(q, storage(g.device, b)) }))
    await fetched.get(q)
  }
  const pairs: TrackPair[] = c.pairs.map((p) => ({ matrices: p.matrices, models: p.models, supports: p.supports }))
  const destroy = () => { for (const b of [...frames, ...f32s.values()]) b.destroy() }
  return { doc, c, blobs, frames, f32s, want, pairs, destroy }
}

/** Every card measurement of a golden shot fed the reference's own inputs: each _measure, _refined, _holds, _vote,
 * _search, held map and _carry of the tracks, against the reference's answer. */
const tracksParts = async (power: Power, name: string) => {
  const g = await gpu(power)
  const L = await load(g, name)
  const card = await cardOn(g, L.frames, L.doc.tau, () => new Float32Array(CELLS))
  const tr = await tracksOn(g, card, L.frames, (q) => L.f32s.get(q)!, L.doc.tau)
  const region = (at: number) => card.put(L.blobs.slice(at, at + CELLS))
  const out = {
    name, power, info: g.info, measures: 0, measureLargest: 0, measureOver: [] as unknown[], refined: 0, refinedLargest: 0, holds: 0, holdsLargest: 0, holdsRel: 0,
    votes: 0, voteLargest: 0, searches: 0, searchesSame: 0, searchLargest: 0, searchOff: [] as unknown[], freeOff: 0, leastOff: 0, held: 0, heldOff: 0, carries: 0, carryOff: 0, carryLargest: 0, ms: 0, uncaptured: g.uncaptured,
  }
  const t0 = performance.now()
  for (const e of L.doc.events) {
    if (e.fn === '_measure') {
      const qs = e.qs as number[], span = (e.span as number[] | null) ?? qs.map(() => 1)
      for (const [i, q] of qs.entries()) { await L.want(q); await L.want(q + span[i]!) }
      const got = await tr.ops.measure(qs.map((q, i) => ({ q, span: span[i]!, init: (e.init as number[][])[i]!, region: region((e.regions as number[])[i]!) })), e.model as string)
      got.forEach((m, i) => {
        out.measures++
        const d = apart(m, (e.out as number[][])[i]!)
        out.measureLargest = Math.max(out.measureLargest, d)
        if (d > 0.02 && out.measureOver.length < 20) out.measureOver.push({ q: qs[i], span: span[i], d })
      })
    } else if (e.fn === '_refined') {
      out.refined++
      out.refinedLargest = Math.max(out.refinedLargest, apart((await tr.ops.refined([{ q: e.q as number, region: region(e.region as number), m: e.m as number[] }], e.model as string))[0]!, e.out as number[]))
    } else if (e.fn === '_vote') {
      out.votes++
      const v = await tr.ops.vote(e.q as number, region(e.region as number), e.m as number[], (e.base as number[] | null) ?? null)
      out.voteLargest = Math.max(out.voteLargest, ...v.map((x, i) => Math.abs(x - (e.out as number[])[i]!)))
    } else if (e.fn === '_search') {
      out.searches++
      const others = (e.others as number[][][]).map((o) => o.map((m) => m))
      const least = tr.stats.least
      const got = await searchOf(tr.ops, e.a as number, e.start as number[], region(e.region as number), others, e.model as string)
      const want = e.out as { shift: number[] } | null
      const sameKind = (got === null) === (want === null)
      // (order1) its free points the reference's, and stopped by `least` (2000) exactly where the reference was: a
      // search the later rules also end hides the rule otherwise (four golden searches have 1,099 to 1,722 points)
      const loc = L.doc.events.slice(L.doc.events.indexOf(e) + 1).find((x) => x.fn === '_search locals')?.locals as { free?: number } | undefined
      if (loc?.free !== tr.stats.free.at(-1)) out.freeOff++
      if ((tr.stats.least > least) !== ((loc?.free ?? Infinity) < 2000)) out.leastOff++
      const d = got && want ? Math.max(...got.shift.map((v, i) => Math.abs(v - want.shift[i]!))) : 0
      if (sameKind) out.searchesSame++
      out.searchLargest = Math.max(out.searchLargest, d)
      if ((!sameKind || d > 0.02) && out.searchOff.length < 20) out.searchOff.push({ q: e.a, got: got?.shift ?? null, want: want?.shift ?? null })
    } else if (e.fn === '_decisive' && (e.ms as number[][] | null)?.length === 2) {
      out.held++
      const r = await tr.ops.heldOf(e.q as number, (e.ms as number[][])[1]!)
      const got = await card.region(r)
      const share = L.blobs.subarray(e.first as number, (e.first as number) + CELLS)
      if (got.some((v, i) => v !== Math.fround(1 - share[i]!))) out.heldOff++
    } else if (e.fn === '_carry') {
      out.carries++
      const r = card.carry(region(e.in as number), e.m as number[], e.enter as number)
      const got = await card.region(r)
      const want = L.blobs.subarray(e.out as number, (e.out as number) + CELLS)
      let n = 0
      got.forEach((v, i) => { if (v !== want[i] && Math.abs(v - want[i]!) >= 1e-27) { n++; out.carryLargest = Math.max(out.carryLargest, Math.abs(v - want[i]!)) } })
      if (n) out.carryOff++
    }
    await card.settle([])
  }
  // (wire2, T1) every _holds the tool recorded (holds.json, its regions in holds.f32), on the card against its answer;
  // (wire3, the review of 5c6c457, 10) a case the tool spread (spread.json) and no holds.json is an error, not a pass
  const recorded = await fetch(`/golden/link/${name}/holds.json`)
  if (!recorded.ok && (await fetch(`/golden/link/${name}/spread.json`)).ok) throw new Error(`${name}: spread.json without holds.json: web/tools/analysis.py spread writes both`)
  if (recorded.ok) {
    const hs = (await recorded.json() as { holds: { q: number, region: number, m: number[], out: number }[] }).holds
    const hb = new Float32Array(await golden(`link/${name}/holds.f32`))
    for (const h of hs) {
      out.holds++
      const v = await tr.ops.holds(h.q, card.put(hb.slice(h.region, h.region + CELLS)), h.m)
      out.holdsLargest = Math.max(out.holdsLargest, Math.abs(v - h.out))
      out.holdsRel = Math.max(out.holdsRel, Math.abs(v - h.out) / Math.max(1, Math.abs(h.out)))
      await card.settle([])
    }
  }
  out.ms = performance.now() - t0
  tr.destroy()
  card.destroy()
  L.destroy()
  await post(`tracks-parts-${name}-${power}.json`, JSON.stringify(out))
  return out
}

/** estimate after the chains on the card, fed the reference's merged chains (their regions the reference's), its
 * candidates and luma, against the reference's tracks: count, order, models, supports, held frames, matrices, the
 * tests' numbers and verdicts, the join's decisions; and its cost. */
const tracksWhole = async (power: Power, name: string) => {
  const g = await gpu(power)
  const L = await load(g, name)
  for (let q = 0; q < L.doc.n; q++) await L.want(q)
  const card = await cardOn(g, L.frames, L.doc.tau, () => new Float32Array(CELLS))
  const tr = await tracksOn(g, card, L.frames, (q) => L.f32s.get(q)!, L.doc.tau)
  const kept = L.doc.events.filter((e) => e.fn === '_kept')
  let next = 0
  const merged: Chain<number>[] = L.c.merged.map((m, i) => {
    const base = { states: new Map(Object.entries(m.states).map(([q, s]) => [Number(q), s as State])), picks: new Map(Object.entries(m.picks).map(([q, k]) => [Number(q), k])), regions: new Map<number, number>() }
    if (!(L.c.rigid[i]!.support >= 0.001 && L.c.rigid[i]!.rigid)) return base
    const k = kept[next++]!.chain as { regions: Record<string, number> }
    for (const [q, at] of Object.entries(k.regions)) base.regions.set(Number(q), card.put(L.blobs.slice(at, at + CELLS)))
    return base
  })
  const log = { kept: [] as { chain: number | [number, number], ok: boolean, tests: { misses: number, redrawn?: number, zoomed?: number } }[], alike: [] as { i: number, j: number, alike: boolean }[] }
  const t0 = performance.now()
  const got = await estimateOf(tr.ops, L.pairs, merged, L.c.rigid, L.doc.stride, L.doc.n, { log })
  const wall = performance.now() - t0
  const want = L.doc.tracks
  const heldOf = (ms: number[][]) => ms.slice(1).map((m, n) => m.every((v, j) => v === ms[n]![j]))
  const tracks = got.tracks.map((t, i) => {
    const w = want[i]
    if (!t.matrices || !w) return { model: [t.model, w?.model], support: [t.support, w?.support] }
    const ms = Array.from({ length: t.frames }, (_, n) => Array.from(t.matrices!.subarray(9 * n, 9 * n + 9)))
    return { model: [t.model, w.model], support: [t.support, w.support], ...differences(ms, w.matrices), heldSame: JSON.stringify(heldOf(ms)) === JSON.stringify(heldOf(w.matrices)) }
  })
  const misses = L.doc.events.filter((e) => e.fn === '_misses').map((e) => e.out as number)
  const redrawn = L.doc.events.filter((e) => e.fn === '_redrawn').map((e) => e.out as number)
  const zoomed = L.doc.events.filter((e) => e.fn === '_zoomed').map((e) => e.out as number)
  const result = {
    name, power, info: g.info, count: [got.tracks.length, want.length], tracks, kept: [log.kept.map((k) => k.ok), kept.map((e) => e.out)],
    alike: [log.alike.map((a) => a.alike), L.doc.events.filter((e) => e.fn === '_alike').map((e) => e.out)],
    tests: { misses: [log.kept.map((k) => k.tests.misses), misses], redrawn: [log.kept.flatMap((k) => (k.tests.redrawn === undefined ? [] : [k.tests.redrawn])), redrawn], zoomed: [log.kept.flatMap((k) => (k.tests.zoomed === undefined ? [] : [k.tests.zoomed])), zoomed] },
    // (diagnosis) each kept solve's states, motions' shifts, its measures and its corners, against the reference's
    solves: got.kept.map((k) => ({ states: [...k.solved.states], motions: k.solved.motions.map((m) => shift(m)), measures: k.solved.measures.map((m) => [m.n, m.e, m.w, shift(m.m)]), todo: k.solved.todo, x: k.solved.x, run: k.solved.run })),
    identity: [got.identity, (L.doc.events.find((e) => e.fn === 'estimate locals')!.locals as { identity: number }).identity],
    cost: { wall, frames: L.doc.n, stats: { ...tr.stats }, align: { ...tr.align.stats }, card: { ...card.stats } },
    uncaptured: g.uncaptured,
  }
  tr.destroy()
  card.destroy()
  L.destroy()
  await post(`tracks-whole-${name}-${power}.json`, JSON.stringify(result))
  return result
}

/** (link3, slice 4 (b)) estimate after the TAB'S OWN chains (link1's src/link/chains.ts on the card, fed the
 * reference's candidates and luma, its regions the card's), against the reference's tracks: the same tracks found
 * (count, models, held frames), every step within 0.25 px (the largest corner difference of a frame's step), and the
 * matrices' distance reported. */
const tracksOwn = async (power: Power, name: string) => {
  const g = await gpu(power)
  const L = await load(g, name)
  for (let q = 0; q < L.doc.n; q++) await L.want(q)
  const arrays = new Float32Array(await golden(`link/${name}/arrays.f32`))
  const decisive = (q: number, k: number) => arrays.subarray(L.c.pairs[q]!.decisive + k * CELLS, L.c.pairs[q]!.decisive + (k + 1) * CELLS)
  // the chains on the linked frames (every stride-th), as link1's card reads them
  const linked = Array.from({ length: L.c.linked }, (_, q) => L.frames[q * L.c.stride]!)
  const chainCard = await cardOn(g, linked, L.doc.tau, decisive)
  const t0 = performance.now()
  const got = await chains(chainCard, L.c.pairs.map((p) => ({ matrices: p.matrices, supports: p.supports })), L.c.strict)
  const rigid = await rigidOf(chainCard, L.c.pairs.map((p) => ({ matrices: p.matrices, supports: p.supports })), got.merged)
  const chainsWall = performance.now() - t0
  const statesOf = (st: Map<number, string> | Record<string, string>) => JSON.stringify(st instanceof Map ? [...st] : Object.entries(st).map(([q, v]) => [Number(q), v]))
  const chainsSame = got.merged.length === L.c.merged.length && got.merged.every((ch, i) => statesOf(ch.states) === statesOf(L.c.merged[i]!.states))
  const card = await cardOn(g, L.frames, L.doc.tau, () => new Float32Array(CELLS))
  const merged: Chain<number>[] = []
  for (const ch of got.merged) {
    const regions = new Map<number, number>()
    for (const [q, r] of ch.regions) regions.set(q, card.put(await chainCard.region(r)))
    merged.push({ states: ch.states, picks: ch.picks, regions })
  }
  const chainStats = { ...chainCard.stats }
  chainCard.destroy()
  const tr = await tracksOn(g, card, L.frames, (q) => L.f32s.get(q)!, L.doc.tau)
  const log = { kept: [] as { chain: number | [number, number], ok: boolean, tests: { misses: number, redrawn?: number, zoomed?: number } }[], alike: [] as { i: number, j: number, alike: boolean }[] }
  const t1 = performance.now()
  const est = await estimateOf(tr.ops, L.pairs, merged, rigid, L.doc.stride, L.doc.n, { log })
  const tracksWall = performance.now() - t1
  const want = L.doc.tracks
  const heldOf = (ms: number[][]) => ms.slice(1).map((m, n) => m.every((v, j) => v === ms[n]![j]))
  const tracks = est.tracks.map((t, i) => {
    const w = want[i]
    if (!t.matrices || !w) return { model: [t.model, w?.model], support: [t.support, w?.support] }
    const ms = Array.from({ length: t.frames }, (_, n) => Array.from(t.matrices!.subarray(9 * n, 9 * n + 9)))
    return { model: [t.model, w.model], support: [t.support, w.support], ...differences(ms, w.matrices), heldSame: JSON.stringify(heldOf(ms)) === JSON.stringify(heldOf(w.matrices)) }
  })
  const result = {
    name, power, info: g.info, chainsSame, count: [est.tracks.length, want.length], tracks,
    kept: [log.kept.map((k) => k.ok), L.doc.events.filter((e) => e.fn === '_kept').map((e) => e.out)],
    alike: [log.alike.map((a) => a.alike), L.doc.events.filter((e) => e.fn === '_alike').map((e) => e.out)],
    cost: { chainsWall, tracksWall, frames: L.doc.n, stats: { ...tr.stats }, align: { ...tr.align.stats }, card: { ...card.stats }, chains: chainStats },
    uncaptured: g.uncaptured,
  }
  tr.destroy()
  card.destroy()
  L.destroy()
  await post(`tracks-own-${name}-${power}.json`, JSON.stringify(result))
  return result
}

/** (order1) the chosen points at their edge: a weight of exactly f32(0.05) is not chosen (measure.wgsl `unite`: over
 * 0.05, as the reference's `weight > 0.05` compares in float32), one ulp over it is. No golden weight is ever exactly
 * f32(0.05) (0 of 120.9 M), so the golden shots cannot see the rule: a made up alignment whose right half moves the
 * other way, its right half weighed 0.05, 0 and one ulp over 0.05. */
const measureEdge = async (power: Power) => {
  const g = await gpu(power)
  const al = await alignOn(g)
  const w = 256, h = 256
  const tex = (x: number, y: number) => f32(0.5 + 0.2 * Math.sin(x * 0.21 + y * 0.07) + 0.15 * Math.sin(x * 0.05 - y * 0.17) + 0.1 * Math.cos(x * 0.13 + y * 0.29))
  const a = new Float32Array(w * h), b = new Float32Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { a[y * w + x] = tex(x, y); b[y * w + x] = x < w / 2 ? tex(x - 0.7, y - 0.3) : tex(x + 0.7, y) }
  const la = storage(g.device, a), lb = storage(g.device, b)
  const up = (v: number) => { const u = new Uint32Array(Float32Array.of(v).buffer); u[0]!++; return new Float32Array(u.buffer)[0]! }
  const run = async (right: number) => {
    const map = new Float32Array(w * h)
    for (let i = 0; i < w * h; i++) map[i] = i % w < w / 2 ? 1 : right
    const mb = storage(g.device, map)
    const [m] = await al.align({ w, h, a: la, b: lb }, [{ m: [1, 0, 0, 0, 1, 0, 0, 0, 1], map: mb, width: w, factor: 1, cells: w * h }], 'translation', 0.02, 6)
    mb.destroy()
    return m!
  }
  const out = { at005: await run(f32(0.05)), at0: await run(0), above: await run(up(f32(0.05))), uncaptured: g.uncaptured }
  la.destroy()
  lb.destroy()
  al.destroy()
  return out
}

/** (wire2, H1) _search's cost table over a window wider than a dispatch of one dimension holds: the golden search of
 * shot `name` at pair `a`, run as recorded, then with its start moved 600 px to the right (a window of 303 shifts a row: 91,809
 * workgroups in one dimension): the same table, its least cost 150 quarter pixels to the left. */
const searchWide = async (power: Power, name: string, a: number) => {
  const g = await gpu(power)
  const L = await load(g, name)
  const card = await cardOn(g, L.frames, L.doc.tau, () => new Float32Array(CELLS))
  const tr = await tracksOn(g, card, L.frames, (q) => L.f32s.get(q)!, L.doc.tau)
  const e = L.doc.events.find((x) => x.fn === '_search' && x.a === a)!
  const region = (at: number) => card.put(L.blobs.slice(at, at + CELLS))
  const others = (e.others as number[][][]).map((o) => o.map((m) => m))
  const start = e.start as number[]
  const moved = [start[0]! + 600 * start[6]!, start[1]! + 600 * start[7]!, start[2]! + 600 * start[8]!, ...start.slice(3)]
  const plain = await tr.ops.search(a, start, region(e.region as number), others, e.model as string)
  const wide = await tr.ops.search(a, moved, region(e.region as number), others, e.model as string)
  const out = { plain: plain && { reach: plain.reach, best: plain.best }, wide: wide && { reach: wide.reach, best: wide.best }, costLongest: tr.stats.costLongest, card: { ...card.stats }, uncaptured: [...g.uncaptured] }
  tr.destroy()
  card.destroy()
  L.destroy()
  return out
}

/** (wire2, H3) the alignments' submits measured and corrected: one alignment on a small region (its estimates made
 * cheap), then 16 chunks of 4 jobs on the whole frame at the same level, packed by those estimates: every submit
 * awaited and timed, and the estimates raised where a packed submit ran over them. */
const alignStale = async (power: Power) => {
  const g = await gpu(power)
  const times = alignmentTimes()
  const al = await alignOn(g, undefined, times)
  const w = 960, h = 540
  const tex = (x: number, y: number) => f32(0.5 + 0.2 * Math.sin(x * 0.21 + y * 0.07) + 0.15 * Math.sin(x * 0.05 - y * 0.17) + 0.1 * Math.cos(x * 0.13 + y * 0.29))
  const a = new Float32Array(w * h), b = new Float32Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { a[y * w + x] = tex(x, y); b[y * w + x] = tex(x - 0.6, y - 0.2) }
  const la = storage(g.device, a), lb = storage(g.device, b)
  const small = new Float32Array(w * h), whole = new Float32Array(w * h).fill(1)
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) small[y * w + x] = 1
  const sb = storage(g.device, small), wb = storage(g.device, whole)
  const I = [1, 0, 0, 0, 1, 0, 0, 0, 1]
  await al.align({ w, h, a: la, b: lb }, [{ m: I, map: sb, width: w, factor: 1, cells: w * h }], 'translation', 0.02, 6)
  const before = { ...al.stats, quarter: times.levels.get(w)?.quarter }
  const got = await al.alignMany({ w, h, a: la, b: lb }, Array.from({ length: 16 }, () => Array.from({ length: 4 }, () => ({ m: I, map: wb, width: w, factor: 1, cells: w * h }))), 'translation', 0.02, 6)
  // (wire2, H5) one pipeline a device for the same code, entry point and constants: the cards made again every shot
  // compile nothing again
  const code = '@compute @workgroup_size(1) fn main() {}'
  const samePipeline = (await pipeline(g.device, 'one', code)) === (await pipeline(g.device, 'two', code))
  const out = { before, after: { ...al.stats, quarter: times.levels.get(w)?.quarter }, shift: got[0]![0]!, samePipeline, uncaptured: [...g.uncaptured] }
  for (const x of [la, lb, sb, wb]) x.destroy()
  al.destroy()
  return out
}

/** Read every packed word from real search passes. A repeated previous picture lets another
 * track explain all textured points, including those selected in the preceding call. */
const searchMask = async (power: Power, full: boolean) => {
  const g = await gpu(power)
  const frame = full ? new Float32Array(1920 * 1080) : new Uint16Array(1920 * 1080)
  const high = full ? 0.75 : f16bits(0.75)
  const weights = new Float32Array(CELLS)
  const expected = new Uint32Array(30 * 540)
  for (const y of [0, 1, 45, 107, 134]) for (const x of [0, 7, 8, 15, 16, 231, 232, 239]) {
    weights[y * 240 + x] = 0.5 + 2 ** -24
  }
  weights[1] = 0.5
  weights[238] = 0.5 - 2 ** -25
  let points = 0
  for (let y = 0; y < 540; y++) for (let x = 0; x < 960; x++) {
    if ((x + y) % 2) continue
    frame[2 * y * 1920 + 2 * x] = high
    if (weights[Math.floor(y / 4) * 240 + Math.floor(x / 4)]! > 0.5) {
      const i = y * 30 + Math.floor(x / 32)
      expected[i] = expected[i]! | (1 << (x % 32))
      points++
    }
  }
  const a = storage(g.device, frame), b = storage(g.device, frame.byteLength)
  const frames = [a, a, b]
  const card = await cardOn(g, frames, 0.02, () => weights, undefined, undefined, full)
  const tr = await tracksOn(g, card, frames, () => a, 0.02)
  try {
    const region = card.put(weights)
    const flush = card.flush
    let off = 0, cleared = false
    card.flush = async (asked) => {
      const data = await flush(asked)
      const got = new Uint32Array(data)
      if (got.length !== expected.length) throw new Error('Unexpected search read size.')
      for (let i = 0; i < got.length; i++) if (got[i] !== (cleared ? 0 : expected[i])) off++
      return data
    }
    for (cleared of [false, true, false]) {
      const other = cleared ? [[IDENTITY_MATRIX, IDENTITY_MATRIX, IDENTITY_MATRIX]] : []
      if (await tr.ops.search(1, IDENTITY_MATRIX, region, other, 'translation')) throw new Error('Too many free points.')
    }
    return { points, free: tr.stats.free, off, reads: card.stats.reads, uncaptured: [...g.uncaptured] }
  } finally {
    tr.destroy()
    card.destroy()
    a.destroy()
    b.destroy()
  }
}

// Compare every output word after both alignment levels. Reuse the same buffers for
// a wide strip, a tall strip and a square with equal spreads and three different remainders.
const searchPartitions = async (power: Power) => {
  const g = await gpu(power)
  const size = 960 * 540
  const frame = new Uint16Array(1920 * 1080)
  const high = f16bits(0.75)
  for (let y = 0; y < 540; y++) for (let x = y % 2; x < 960; x += 2) frame[2 * y * 1920 + 2 * x] = high
  const a = storage(g.device, frame), b = storage(g.device, frame.byteLength)
  const card = await cardOn(g, [a, b], 0.02, () => new Float32Array(CELLS))
  const tr = await tracksOn(g, card, [a, b], () => a, 0.02)
  let off = 0
  try {
    for (const [cols, count] of [[240, 251], [2, 252], [16, 256]] as const) {
      const weights = new Float32Array(CELLS)
      for (let i = 0; i < count; i++) weights[CELLS - 1 - i % cols - Math.floor(i / cols) * 240] = 1
      const found = await tr.ops.search(0, IDENTITY_MATRIX, card.put(weights), [], 'translation')
      if (!found) throw new Error('Missing search result.')
      const actual = new Float32Array(await card.flush([[tr.align.weights, 0, 4 * size * 4], [card.bufferOf(found.cells), 0, CELLS * 4]]))
      const expected = new Float32Array(4 * size + CELLS)
      const ys: number[] = [], xs: number[] = []
      for (let y = 0; y < 540; y++) for (let x = y % 2; x < 960; x += 2) {
        const cell = Math.floor(y / 4) * 240 + Math.floor(x / 4)
        if (!weights[cell]) continue
        ys.push(y)
        xs.push(x)
        expected[y * 960 + x] = 1
        expected[4 * size + cell]! += 1 / 16
      }
      partsOf(ys, xs).forEach((part, p) => {
        for (const i of part) expected[(p + 1) * size + ys[i]! * 960 + xs[i]!] = 1
      })
      for (let i = 0; i < expected.length; i++) if (expected[i] !== actual[i]) off++
      await card.settle([])
    }
    return { free: tr.stats.free, off, uncaptured: [...g.uncaptured] }
  } finally {
    tr.destroy()
    card.destroy()
    a.destroy()
    b.destroy()
  }
}

// Compare against per-pixel weights with two disjoint supports, f32(0.05)
// excluded from both. The union takes every third point across ragged segments.
const alignCells = async (power: Power) => {
  const g = await gpu(power)
  const al = await alignOn(g)
  const w = 568, h = 392
  const data = (dx: number) => Float32Array.from({ length: w * h }, (_, i) => {
    const x = i % w - dx, y = Math.floor(i / w)
    return 0.5 + 0.2 * Math.sin(x * 0.13 + y * 0.21) + 0.2 * Math.cos(x * 0.2 - y * 0.09)
  })
  const a = storage(g.device, data(0)), b = storage(g.device, data(0.7))
  const run = async (left: number, right: number) => {
    const jobs = [left, right].map((factor, side) => {
      const width = w / factor, cells = w * h / (factor * factor)
      const values = Float32Array.from({ length: cells }, (_, i) => {
        const x = (i % width) * factor, y = Math.floor(i / width) * factor
        const k = Math.floor(y / 8) * (w / 8) + Math.floor(x / 8)
        return k % 17 === 0 ? 0.05 : k % 2 === side ? 1 : 0
      })
      return { m: IDENTITY_MATRIX, map: storage(g.device, values), width, factor, cells }
    })
    try {
      return (await al.align({ w, h, a, b }, jobs, 'translation', 0.02, 2)).flat()
    } finally {
      jobs.forEach((j) => j.map.destroy())
    }
  }
  try {
    const full = await run(1, 1)
    const results = []
    for (const f of [8, 4, 2]) results.push(await run(f, f))
    results.push(await run(1, 8))
    return { full, results, uncaptured: [...g.uncaptured] }
  } finally {
    al.destroy()
    a.destroy()
    b.destroy()
  }
}

// A common region gives all four jobs the same point set alone as in a chunk.
const alignPairs = async (power: Power) => {
  const g = await gpu(power)
  const pixels = new Float32Array(1920 * 1080)
  const frames = [0, 0.5, 1.25, 0.125, 1.5].map((dx) => {
    for (let y = 0; y < 1080; y++) for (let x = 0; x < 1920; x++) {
      pixels[1920 * y + x] = 0.5 + 0.2 * Math.sin((x - dx) * 0.07 + y * 0.12) + 0.2 * Math.cos((x - dx) * 0.16 - y * 0.09)
    }
    return storage(g.device, pixels)
  })
  const card = await cardOn(g, frames, 0.02, () => new Float32Array(CELLS), undefined, undefined, true)
  const tr = await tracksOn(g, card, frames, (q) => frames[q]!, 0.02)
  try {
    const region = card.put(Float32Array.from({ length: CELLS }, (_, i) => i % 17 === 0 ? 0.7 : 0))
    const jobs = [1, 2, 1, 1].map((span, q) => ({ q, region, m: IDENTITY_MATRIX, init: IDENTITY_MATRIX, span }))
    const read = async (group: typeof jobs) => [
      ...await tr.ops.refined(group, 'translation'), ...await tr.ops.measure(group, 'translation'),
    ]
    const together = await read(jobs)
    const alone: Matrix[] = []
    for (const job of jobs) alone.push(...await read([job]))
    return { together, separate: [0, 2, 4, 6, 1, 3, 5, 7].map((i) => alone[i]!), uncaptured: [...g.uncaptured] }
  } finally {
    tr.destroy()
    card.destroy()
    for (const b of frames) b.destroy()
  }
}

// The two readings land on uniform patches 64 pixels apart. A single
// different centre affects exactly one of the 16 points spaced by two.
const heldCells = async (power: Power, full: boolean) => {
  const g = await gpu(power)
  const code = (v: number) => full ? v : f16bits(v)
  const a = (full ? new Float32Array(1920 * 1080) : new Uint16Array(1920 * 1080)).fill(code(0.5))
  const b = a.slice()
  const row = (i: number) => 64 + 24 * i
  const samples = [0.5, 0.75, 0.75, 0.53125, 0.53125, 0.53125, 0.5078125, 0.53125, 0.53125]
  samples.forEach((value, i) => {
    const start = row(i) * 1920
    for (let y = -3; y <= 9; y++) b.fill(code(value), start + y * 1920 + 125, start + y * 1920 + 138)
    const different = i === 2 ? 8 : i === 4 ? 5 : i === 5 ? 4 : i === 7 ? 1 : 0
    for (let p = 0; p < different; p++) a[start + 64 + Math.floor(p / 4) * 3840 + (p % 4) * 2] = code(0.75)
    if (i >= 7) b[start + 128] = code(0.75)
  })
  const frames = [storage(g.device, a), storage(g.device, b)]
  const card = await cardOn(g, frames, 0.02, () => new Float32Array(CELLS), undefined, undefined, full)
  const tr = await tracksOn(g, card, frames, () => frames[0]!, 0.02)
  try {
    const held = await card.region(await tr.ops.heldOf(0, [1, 0, 64, 0, 1, 0, 0, 0, 1]))
    return { values: samples.map((_, i) => held[row(i) / 8 * 240 + 8]), uncaptured: [...g.uncaptured] }
  } finally {
    tr.destroy()
    card.destroy()
    for (const f of frames) f.destroy()
  }
}

// The left field agrees with the first frame. The right one reverses its
// stripes, so its range passes but every quarter-pixel reading lies outside.
const strictFields = async (power: Power, full: boolean) => {
  const g = await gpu(power)
  const frame = (which: number) => {
    const line = full ? new Float32Array(1920) : new Uint16Array(1920)
    for (let x = 0; x < line.length; x++) {
      const value = ((x >> 1) & 1) ? 0.75 : 0.25
      const pixel = which === 2 ? 0 : which === 1 && x >= 960 ? 1 - value : value
      line[x] = full ? pixel : f16bits(pixel)
    }
    const data = full ? new Float32Array(1920 * 1080) : new Uint16Array(1920 * 1080)
    for (let y = 0; y < 1080; y++) data.set(line, 1920 * y)
    return storage(g.device, data)
  }
  const frames = [frame(0), frame(1), frame(2)]
  const card = await cardOn(g, frames, 1 / 64, () => new Float32Array(CELLS), undefined, undefined, full)
  const tr = await tracksOn(g, card, frames, () => frames[0]!, 1 / 64)
  const values = new Float32Array(CELLS)
  const job = (q: number) => ({ q, region: card.put(values), m: IDENTITY_MATRIX })
  try {
    const empty = job(0)
    values.fill(1)
    const all = job(0)
    values.fill(0)
    values[240 * 34 + 12] = 1
    values[240 * 54 + 180] = 0.25
    const mixed = job(0), failed = job(1)
    const jobs = [all, mixed, failed, empty, mixed]
    const held = await tr.ops.strict!(jobs, jobs.length, 'held')
    const share = await tr.ops.strict!(jobs, jobs.length, 'share')
    return { held: held.slice(1), share: share.slice(1), uncaptured: [...g.uncaptured] }
  } finally {
    tr.destroy()
    card.destroy()
    for (const b of frames) b.destroy()
  }
}

const entries = { strictFields, heldCells, alignCells, alignPairs, tracksParts, tracksWhole, tracksOwn, measureEdge, searchWide, searchMask, searchPartitions, alignStale }

declare global {
  interface Window {
    tracks: typeof entries
  }
}
window.tracks = entries

