import type { Gpu, Power } from '../src/device.ts'
import type { Chain, LinkPair, Ops } from '../src/link/chains.ts'
import type { Card } from '../src/link/card.ts'

import { bind, dispatch, open, pipeline, read, storage, uniform } from '../src/device.ts'
import { f16bits, H, positions, W } from '../src/host.ts'
import { cardOn, identityGrid, matrixWords, voteBody, voteBytes } from '../src/link/card.ts'
import { chains, finer, follow, inverse, INVALID_MATRIX, rigidOf, shareOf } from '../src/link/chains.ts'
import { exactOf } from '../src/link/exact.ts'
import { feedOfMkv, urlBytes } from '../src/play/mkv.ts'
import { frameSource } from '../src/source/index.ts'
import { scout } from '../src/scout/index.ts'
import { IDENTITY_MATRIX } from '../src/seeds/host.ts'
import { arithmetic } from '../src/wgsl/arithmetic.ts'

// The chains' page of the harness (link1, slice 3): the tab's chains held to the reference's golden shots
// (web/tools/analysis.py link, served from $CADENCE_GOLDEN/link/): every measurement fed the reference's inputs
// (`linkParts`), the whole chains fed the reference's candidates and luma (`linkChains`), fed the tab's own scout of the
// reference's luma (`linkOwn`) or of the tab's own frames of a file (`linkTab`), the cost (`linkCost`), and the drawing
// of each shot's chains beside the reference's (?show=all or ?show=<case>).

const CELLS = 32400
const FRAME = 1920 * 1080 * 2
const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}
const json = async <T>(url: string) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r.json() as Promise<T>
}
const ranged = async (url: string, start: number, length: number) => {
  const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + length - 1}` } })
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r.arrayBuffer()
}
const post = async (name: string, body: string) => {
  const r = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

type Vote = { region: number, m: number[], base: number[] | null, vote: number[], sums?: number[], counts?: number[] }
type GStep = { q: number, seen: number, v: Vote, speeds: { v?: Vote }[], explains?: { region: number, ms: number[][], values: number[], counts?: number[][] }, state: string, region?: number }
type GChain = { states: Record<string, string>, picks: Record<string, number>, regions: Record<string, number> }
type Case = {
  shot: number, run: string, frames: [number, number], n: number, tau: number, stride: number, strict: boolean, linked: number,
  pairs: { matrices: number[][], supports: number[], counts: number[], decisive: number }[],
  follows: { p0: number, k0: number, steps?: GStep[], kept?: boolean, chain?: GChain, ends?: Record<string, { why: string }> }[],
  kept: GChain[], merged: GChain[], agrees: { i: number, j: number, agree: boolean }[],
  rigid: { support: number, rigid: boolean, owned: { q: number, state: string, own: number[], others: number[][], value: number, counts: [number, number] }[] }[],
  carries: { in: number, m: number[], out: number }[],
}

/** A golden shot loaded: its case, its arrays, every frame's luma on the card. */
const load = async (g: Gpu, name: string, frames: 'linked' | 'all' = 'linked') => {
  const base = `/golden/link/${name}`
  const c = await json<Case>(`${base}/case.json`)
  const arrays = new Float32Array(await (await fetch(`${base}/arrays.f32`)).arrayBuffer())
  const which = frames === 'all' ? Array.from({ length: c.n }, (_, k) => k) : Array.from({ length: c.linked }, (_, q) => q * c.stride)
  const lum: GPUBuffer[] = []
  for (const k of which) lum.push(storage(g.device, new Uint8Array(await ranged(`${base}/luma.f16`, k * FRAME, FRAME))))
  const decisive = (q: number, k: number) => arrays.subarray(c.pairs[q]!.decisive + k * CELLS, c.pairs[q]!.decisive + (k + 1) * CELLS)
  const pairs: LinkPair[] = c.pairs.map((p) => ({ matrices: p.matrices, supports: p.supports }))
  return { c, arrays, lum, decisive, pairs }
}

const bits = new DataView(new ArrayBuffer(4))
/** The next f32 above (below) an f32 value. */
const nextUp = (f: number) => { bits.setFloat32(0, f); const u = bits.getUint32(0); bits.setUint32(0, f >= 0 ? u + 1 : u - 1); return f === 0 ? 2 ** -149 : bits.getFloat32(0) }
const nextDown = (f: number) => -nextUp(-f)

const sameCells = (a: Float32Array, b: Float32Array) => {
  let n = 0, largest = 0
  // (two values under 1e-27 apart are the card's flush to zero of subnormals on the way: not counted)
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i] && !(Math.abs(a[i]! - b[i]!) < 1e-27)) { n++; largest = Math.max(largest, Math.abs(a[i]! - b[i]!)) }
  return { n, largest }
}

/** Every measurement of a golden shot fed the reference's own inputs: each vote, _speeds and _explains (the region it
 * read, its motions) against the reference's numbers and counts, each _carry against its region, each _owned against its
 * counts. `every`: one step in so many (all by default). */
const linkParts = async (power: Power, name: string, every = 1) => {
  const g = await gpu(power)
  const { c, arrays, lum, decisive } = await load(g, name)
  const card = await cardOn(g, lum, c.tau, decisive)
  const region = (at: number) => arrays.subarray(at, at + CELLS)
  const out = {
    name, power, info: g.info, votes: 0, voteLargest: 0, votesOver: [] as unknown[], countsEqual: 0, countsSubnormal: 0, countsOff: [] as unknown[],
    sumsLargest: 0, explains: 0, explainsLargest: 0, explainsFlushed: 0, carries: 0, carriesOff: 0, carryCellsOff: 0, carryLargest: 0, carryCellsSubnormal: 0, carryNearTies: 0, carryOther: 0, carryOff: [] as unknown[], owned: 0, ownedOff: [] as unknown[],
    ms: 0, uncaptured: g.uncaptured,
  }
  const t0 = performance.now()
  // the points of a region's cells whose weight is a subnormal f32: the card flushes them to 0, the reference's CPU
  // and CUDA keep them, so a count of points with a term over 0 may differ by these and no other (their terms add under
  // 1e-37 to any sum)
  const TINY = 1.1754943508222875e-38, FLUSHED = 1e-27
  const subnormal = (at: number) => { let n = 0; for (const w of region(at)) if (w > 0 && w < TINY) n += 16; return n }
  // (link2) a vote whose counts differ is asked again on a region whose subnormal cells are 1 and every other 0: the
  // points the card flushed, counted; its counts plus these must be the reference's to the unit, all seven
  const flushed = async (q: number, want: Vote, got: number[]) => {
    if (!subnormal(want.region)) return false
    const f = card.put(Float32Array.from(region(want.region), (w) => (w > 0 && w < TINY ? 1 : 0)))
    await card.ask(q, f, [{ seen: f, base: want.base, ms: [want.m] }])
    const extra = card.last.parts[0]![0]!.counts
    return got.every((x, i) => x + extra[i]! === want.counts![i])
  }
  const check = async (q: number, got: number[], parts: { sums: number[], counts: number[] }, want: Vote, where: string) => {
    out.votes++
    const d = Math.max(...got.map((x, i) => Math.abs(x - want.vote[i]!)))
    out.voteLargest = Math.max(out.voteLargest, d)
    if (d > 1e-4) out.votesOver.push({ where, got, want: want.vote, counts: parts.counts, wantCounts: want.counts })
    if (want.counts && parts.counts.every((x, i) => x === want.counts![i])) out.countsEqual++
    else if (want.counts && await flushed(q, want, parts.counts)) out.countsSubnormal++
    else if (out.countsOff.length < 20) out.countsOff.push({ where, got: parts.counts, want: want.counts, subnormal: subnormal(want.region) })
    if (want.sums) parts.sums.forEach((x, i) => { out.sumsLargest = Math.max(out.sumsLargest, Math.abs(x - want.sums![i]!) / Math.max(1, Math.abs(want.sums![i]!))) })
  }
  // (link2) a carried cell may differ only where its grid position in doubles lies within a double-float's rounding
  // (2^-44 relative, the card's 48 bits) of the middle of two f32 values: the reference rounds the double, the card
  // the double-float, and they may land on either side
  const nearTie = (m: number[], cell: number) => {
    const p = finer(inverse(m), 0.5 / 4), x = cell % 240, y = Math.floor(cell / 240)
    const d = ((p[6]! * x) + (p[7]! * y)) + p[8]!
    const sx = (((p[0]! * x) + (p[1]! * y)) + p[2]!) / d, sy = (((p[3]! * x) + (p[4]! * y)) + p[5]!) / d
    const tie = (g: number) => {
      const f = Math.fround(g), other = g > f ? nextUp(f) : nextDown(f)
      return Math.abs(g - (f + other) / 2) <= 2 ** -44 * Math.abs(g)
    }
    return tie(((sx * 2) / 239) - 1) || tie(((sy * 2) / 134) - 1)
  }
  let k = 0
  for (const [fi, f] of c.follows.entries()) {
    for (const [si, s] of (f.steps ?? []).entries()) {
      if (k++ % every) continue
      const where = `follow ${fi} step ${si} pair ${s.q}`
      const seen = card.put(region(s.seen))
      const asks = [{ seen, base: s.v.base, ms: [s.v.m] }]
      const sp = s.speeds[0]?.v
      if (sp) asks.push({ seen: card.put(region(sp.region)), base: sp.base, ms: [sp.m] })
      if (s.explains) asks.push({ seen: card.put(region(s.explains.region)), base: null, ms: s.explains.ms })
      const { answers } = await card.ask(s.q, seen, asks)
      const parts = card.last.parts
      await check(s.q, answers[0]![0]!, parts[0]![0]!, s.v, where)
      if (sp) await check(s.q, answers[1]![0]!, parts[1]![0]!, sp, `${where} speeds`)
      if (s.explains) {
        const ex = s.explains
        const list = answers[answers.length - 1]!
        const want = ex.counts
        // the explains' counts (told, told e_k) the reference's, or so once the flushed points are added (as the votes')
        let extra: number[][] | undefined
        for (const [i, v] of list.entries()) {
          out.explains++
          out.explainsLargest = Math.max(out.explainsLargest, Math.abs(v[1]! - ex.values[i]!))
          const got = parts[answers.length - 1]![i]!.counts
          if (!want || (got[0] === want[0]![i] && got[2] === want[1]![i])) continue
          if (!extra && subnormal(ex.region)) {
            const f = card.put(Float32Array.from(region(ex.region), (w) => (w > 0 && w < TINY ? 1 : 0)))
            await card.ask(s.q, f, [{ seen: f, base: null, ms: ex.ms }])
            extra = card.last.parts[0]!.map((x) => x.counts)
          }
          if (extra && got[0]! + extra[i]![0]! === want[0]![i] && got[2]! + extra[i]![2]! === want[1]![i]) out.explainsFlushed++
          else if (out.countsOff.length < 20) out.countsOff.push({ where: `${where} explains ${i}`, got: [got[0], got[2]], want: [want[0]![i], want[1]![i]], subnormal: subnormal(ex.region) })
        }
      }
      await card.settle([])
    }
  }
  for (const [i, x] of c.carries.entries()) {
    if (i % every) continue
    const r = card.carry(card.put(region(x.in)), x.m)
    const got = await card.region(r)
    // a cell whose two values lie under FLUSHED apart is the card's flush to zero of a subnormal on the way (the
    // CPU keeps them: measured, the largest such value 4e-28 over the 24 shots' carries)
    const want = region(x.out)
    let n = 0, tiny = 0
    got.forEach((v, c) => {
      if (v === want[c]) return
      if (Math.abs(v - want[c]!) < FLUSHED) { tiny++; return }
      n++
      out.carryLargest = Math.max(out.carryLargest, Math.abs(v - want[c]!))
      if (nearTie(x.m, c)) out.carryNearTies++
      else out.carryOther++
    })
    out.carries++
    out.carryCellsSubnormal += tiny
    if (n) {
      out.carriesOff++
      out.carryCellsOff += n
      if (out.carryOff.length < 8) got.forEach((v, c) => { if (v !== want[c] && Math.abs(v - want[c]!) >= FLUSHED) out.carryOff.push({ carry: i, cell: c, m: x.m, got: v, want: want[c] }) })
    }
    if (i % 32 === 31) await card.settle([])
  }
  await card.settle([])
  for (const r of c.rigid) {
    const counts = await card.owned(r.owned.map((o) => ({ q: o.q, own: o.own, others: o.others, hold: o.state === 'hold' })))
    r.owned.forEach((o, i) => {
      out.owned++
      if (counts[i]![0] !== o.counts[0] || counts[i]![1] !== o.counts[1]) out.ownedOff.push({ q: o.q, got: counts[i], want: o.counts })
    })
  }
  out.ms = performance.now() - t0
  card.destroy()
  for (const b of lum) b.destroy()
  await post(`link-parts-${name}-${power}.json`, JSON.stringify(out))
  return out
}

const asG = (ch: Chain<number>): GChain => ({
  states: Object.fromEntries([...ch.states].map(([q, s]) => [String(q), s])),
  picks: Object.fromEntries([...ch.picks].map(([q, k]) => [String(q), k])),
  regions: {},
})
const statesOf = (ch: GChain) => JSON.stringify([ch.states, ch.picks])

/** The chains on the card fed the reference's candidates and luma, against the reference's: every follow, its states
 * and picks, the chains kept and merged with their regions, every _agree, the support and _rigid; and the cost: the
 * wall and the GPU's clock, read-backs, a pair. */
const linkChains = async (power: Power, name: string) => {
  const g = await gpu(power)
  const { c, arrays, lum, decisive, pairs } = await load(g, name)
  const card = await cardOn(g, lum, c.tau, decisive)
  const t0 = performance.now()
  const got = await chains(card as Ops<number>, pairs, c.strict)
  const wall = performance.now() - t0
  const stats = { ...card.stats }
  const rigid = await rigidOf(card as Ops<number>, pairs, got.merged)
  const want = c.follows.filter((f) => f.steps)
  const steps = got.follows.reduce((s, f) => s + f.steps.length, 0)
  const followsOff = got.follows.flatMap((f, i): Record<string, unknown>[] => {
    const w = want[i]
    if (!w) return [{ i, p0: f.p0, k0: f.k0, missing: true }]
    const mine = statesOf(asG(f.chain)), theirs = statesOf(w.chain!)
    if (f.p0 === w.p0 && f.k0 === w.k0 && f.kept === w.kept && mine === theirs) return []
    const firstStep = f.steps.findIndex((s, k) => !w.steps![k] || s.q !== w.steps![k]!.q || s.state !== w.steps![k]!.state)
    return [{ i, p0: f.p0, k0: f.k0, kept: [f.kept, w.kept], firstStep, mine: f.steps[firstStep], theirs: w.steps![firstStep] && { q: w.steps![firstStep]!.q, state: w.steps![firstStep]!.state, vote: w.steps![firstStep]!.v.vote } }]
  })
  const regionsOff = { compared: 0, cellsOff: 0, largest: 0 }
  for (const [ci, ch] of got.merged.entries()) {
    const w = c.merged[ci]
    if (!w) continue
    for (const [q, r] of ch.regions) {
      const at = w.regions[String(q)]
      if (at === undefined) continue
      const d = sameCells(await card.region(r), arrays.subarray(at, at + CELLS))
      regionsOff.compared++
      regionsOff.cellsOff += d.n
      regionsOff.largest = Math.max(regionsOff.largest, d.largest)
    }
  }
  const result = {
    name, power, info: g.info, pairs: c.pairs.length, follows: [got.follows.length, want.length], followsOff,
    kept: got.kept.map(asG).map(statesOf).join() === c.kept.map(statesOf).join(), merged: got.merged.map(asG).map(statesOf).join() === c.merged.map(statesOf).join(),
    mergedCount: [got.merged.length, c.merged.length], agrees: JSON.stringify(got.agrees) === JSON.stringify(c.agrees), regionsOff,
    rigid: rigid.map((r, i) => ({ rigid: [r.rigid, c.rigid[i]?.rigid], support: [r.support, c.rigid[i]?.support], ownedOff: r.owned.filter((o, k) => o.counts[0] !== c.rigid[i]?.owned[k]?.counts[0] || o.counts[1] !== c.rigid[i]?.owned[k]?.counts[1]).length })),
    cost: { wall, steps, asks: stats.asks, reads: stats.reads, submits: stats.submits, awaited: stats.awaited, gpuMs: stats.gpuMs, longestGpu: stats.longestGpu, msPair: wall / Math.max(steps, 1), gpuPair: stats.gpuMs / Math.max(steps, 1), readsPair: stats.reads / Math.max(steps, 1) },
    uncaptured: g.uncaptured,
  }
  await post(`link-chains-${name}-${power}.json`, JSON.stringify({ ...result, chains: got.merged.map(asG), follows: got.follows.map((f) => ({ p0: f.p0, k0: f.k0, kept: f.kept, chain: asG(f.chain) })) }))
  card.destroy()
  for (const b of lum) b.destroy()
  return result
}

/** The chains of a scout's record (src/scout: its stride, its pairs' candidates and decisive cells) on the card. */
const chainsOfScout = async (g: Gpu, frames: GPUBuffer[]) => {
  const sc = await scout(g)
  const s = await sc.run(frames, undefined, { seeds: true, keep: true })
  if (s.verdict !== 'goes on' || !s.pairs || !s.noise || !s.stride) return { scouted: { verdict: s.verdict, allows: s.allows } }
  const cells: Float32Array[][] = []
  for (const [q, p] of s.pairs.entries()) {
    const b = s.cells?.[q]
    if (!b || p.candidates.length < 2) { cells.push([]); continue }
    const words = new Uint32Array(await (async () => {
      const staging = g.device.createBuffer({ size: p.candidates.length * CELLS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const e = g.device.createCommandEncoder()
      e.copyBufferToBuffer(b, 0, staging, 0, p.candidates.length * CELLS * 4)
      g.device.queue.submit([e.finish()])
      await staging.mapAsync(GPUMapMode.READ)
      const copy = staging.getMappedRange().slice(0)
      staging.destroy()
      return copy
    })())
    cells.push(p.candidates.map((_, k) => Float32Array.from(words.subarray(k * CELLS, (k + 1) * CELLS), (v) => v / 16)))
  }
  for (const b of s.cells ?? []) b?.destroy()
  const pairs: LinkPair[] = s.pairs.map((p) => ({ matrices: p.candidates.map((x) => x.matrix), supports: p.candidates.map((x, k) => (k ? shareOf(x.support) : NaN)) }))
  const lum = Array.from({ length: s.pairs.length + 1 }, (_, q) => frames[q * s.stride!]!)
  const zero = new Float32Array(CELLS)
  const card = await cardOn(g, lum, s.noise.tau, (q, k) => cells[q]?.[k] ?? zero)
  const t0 = performance.now()
  const got = await chains(card as Ops<number>, pairs, s.stride === 1 && !s.noise.stepped)
  const wall = performance.now() - t0
  const stats = { ...card.stats }
  card.destroy()
  return { scouted: { verdict: s.verdict, allows: s.allows, tau: s.noise.tau, stride: s.stride, stepped: s.noise.stepped }, got, wall, stats }
}

/** Where the tab's chains first part from the reference's: the first follow whose seed, verdict or states differ. */
const parting = (got: Awaited<ReturnType<typeof chains<number>>>, c: Case) => {
  const want = c.follows.filter((f) => f.steps)
  const i = got.follows.findIndex((f, k) => !want[k] || f.p0 !== want[k]!.p0 || f.k0 !== want[k]!.k0 || f.kept !== want[k]!.kept || statesOf(asG(f.chain)) !== statesOf(want[k]!.chain!))
  const f = i < 0 ? undefined : got.follows[i], w = i < 0 ? undefined : want[i]
  return {
    same: i < 0 && got.follows.length === want.length, follows: [got.follows.length, want.length], merged: [got.merged.length, c.merged.length],
    mergedSame: got.merged.map(asG).map(statesOf).join() === c.merged.map(statesOf).join(),
    first: f && { follow: i, mine: { p0: f.p0, k0: f.k0, kept: f.kept, states: Object.keys(asG(f.chain).states).length }, theirs: w && { p0: w.p0, k0: w.k0, kept: w.kept, states: Object.keys(w.chain!.states).length } },
    mergedSpans: got.merged.map((ch) => [Math.min(...ch.states.keys()), Math.max(...ch.states.keys()), ch.picks.size]),
    theirSpans: c.merged.map((ch) => { const qs = Object.keys(ch.states).map(Number); return [Math.min(...qs), Math.max(...qs), Object.keys(ch.picks).length] }),
  }
}

/** The tab's own scout of the reference's luma of a golden shot, then the chains: against the reference's chains. */
const linkOwn = async (power: Power, name: string) => {
  const g = await gpu(power)
  const { c, lum } = await load(g, name, 'all')
  const r = await chainsOfScout(g, lum)
  for (const b of lum) b.destroy()
  const out = { name, power, info: g.info, ref: { tau: c.tau, stride: c.stride, strict: c.strict }, ...r.scouted, ...(r.got && { parting: parting(r.got, c), wall: r.wall, stats: r.stats }), uncaptured: g.uncaptured }
  await post(`link-own-${name}-${power}.json`, JSON.stringify(out))
  return out
}

/** The tab's own frames of a file's frames [a, b] (the frame source, as the analyst reads them), its scout, its chains;
 * against the reference's golden shot `name` when given. */
const linkTab = async (power: Power, file: string, a: number, b: number, name?: string) => {
  const g = await gpu(power)
  const feed = await feedOfMkv(await urlBytes(`/golden/${file}`), [24000, 1001], 'prefer-hardware')
  const src = await frameSource(g, feed)
  const got = await src.range(a, b)
  src.close()
  if (got.verdict === 'refused') return { file, a, b, refused: true }
  const r = await chainsOfScout(g, got.luma)
  for (const x of got.luma) x.destroy()
  const c = name ? await json<Case>(`/golden/link/${name}/case.json`) : undefined
  const out = { file, a, b, name, power, info: g.info, ...r.scouted, ...(r.got && c && { parting: parting(r.got, c) }), ...(r.got && { chains: r.got.merged.map((ch) => [Math.min(...ch.states.keys()), Math.max(...ch.states.keys()), ch.picks.size]), wall: r.wall, stats: r.stats }), uncaptured: g.uncaptured }
  await post(`link-tab-${file}-${a}-${power}.json`, JSON.stringify(out))
  return out
}

/** The cost of the chains of the golden shots on both adapters in one run, the arms alternated (A B B A ...): ms a pair
 * by the wall and on the GPU's clock, read-backs a pair. */
const linkCost = async (names: string[], reps = 2) => {
  const rows: Record<string, unknown>[] = []
  for (let r = 0; r < reps; r++) {
    for (const power of (r % 2 ? ['low-power', 'default'] : ['default', 'low-power']) as Power[]) {
      for (const name of names) {
        const g = await gpu(power)
        const { c, lum, decisive, pairs } = await load(g, name)
        const card = await cardOn(g, lum, c.tau, decisive)
        const t0 = performance.now()
        const got = await chains(card as Ops<number>, pairs, c.strict)
        const wall = performance.now() - t0
        const steps = got.follows.reduce((s, f) => s + f.steps.length, 0)
        rows.push({ rep: r, power, name, pairs: c.pairs.length, steps, wall, gpuMs: card.stats.gpuMs, longestGpu: card.stats.longestGpu, reads: card.stats.reads, msPair: wall / steps, gpuPair: card.stats.gpuMs / steps, readsPair: card.stats.reads / steps, same: got.merged.map(asG).map(statesOf).join() === c.merged.map(statesOf).join() })
        card.destroy()
        for (const b of lum) b.destroy()
      }
    }
  }
  const out = { rows, info: { default: (await gpu('default')).info, low: (await gpu('low-power')).info } }
  await post('link-cost.json', JSON.stringify(out))
  return out
}

// ?show=all or ?show=<case>: each golden shot's chains after the merge, the reference's above the tab's (on the default
// adapter, computed when the page opens), a row a chain, a column a pair: hold grey, move green, redraw orange
const COLOURS: Record<string, string> = { hold: '#888', move: '#3c3', redraw: '#e90' }
const draw = (title: string, rows: { label: string, chain: GChain }[], n: number) => {
  const box = document.createElement('div')
  box.style.margin = '12px'
  const h = document.createElement('div')
  h.textContent = title
  box.append(h)
  const cell = Math.max(2, Math.min(8, Math.floor(1200 / Math.max(n, 1))))
  const canvas = document.createElement('canvas')
  canvas.width = 140 + n * cell
  canvas.height = rows.length * 14 + 4
  const x = canvas.getContext('2d')!
  x.font = '11px system-ui'
  rows.forEach((r, i) => {
    x.fillStyle = '#ddd'
    x.fillText(r.label, 2, 12 + i * 14)
    for (const [q, s] of Object.entries(r.chain.states)) {
      x.fillStyle = COLOURS[s] ?? '#f0f'
      x.fillRect(140 + Number(q) * cell, 2 + i * 14, cell - (cell > 3 ? 1 : 0), 11)
    }
    for (const q of Object.keys(r.chain.picks)) {
      x.fillStyle = '#000'
      x.fillRect(140 + Number(q) * cell + Math.floor(cell / 2) - 1, 6 + i * 14, 2, 3)
    }
  })
  box.append(canvas)
  document.body.append(box)
}
const show = async (which: string) => {
  const names = which === 'all' ? await json<string[]>('/golden/link/index.json') : [which]
  const g = await gpu('default')
  for (const name of names) {
    const { c, lum, decisive, pairs } = await load(g, name)
    const card = await cardOn(g, lum, c.tau, decisive)
    const got = await chains(card as Ops<number>, pairs, c.strict)
    card.destroy()
    for (const b of lum) b.destroy()
    const mine = got.merged.map(asG)
    const same = mine.map(statesOf).join() === c.merged.map(statesOf).join()
    draw(`${name}: run ${c.run.slice(0, 4)} shot ${c.shot}, frames ${c.frames[0]} to ${c.frames[1]}, ${c.pairs.length} pairs, stride ${c.stride}: ${same ? 'the same chains' : 'the chains DIFFER'}`,
      [...c.merged.map((ch, i) => ({ label: `reference ${i}`, chain: ch })), ...mine.map((ch, i) => ({ label: `tab ${i}`, chain: ch }))], c.pairs.length)
  }
}

/** The places of every point under each matrix on the card against the host's exact doubles (tracks._sample: f64
 * products and sums each rounded, the grid rounded to f32, grid_sample's unnormalizing in f32): the points whose
 * f32 position or inside differs. `cells`: the 135 x 240 grid of _carry, else the readings' 540 x 960. */
const linkPlaces = async (power: Power, ms: number[][], cells: boolean) => {
  const g = await gpu(power)
  const card = await cardOn(g, [], 0.01, () => new Float32Array(CELLS))
  const [w, h, step, cols, rows] = cells ? [240, 135, 1, 240, 135] : [1920, 1080, 2, 960, 540]
  const f = Math.fround
  const out = []
  for (const m of ms) {
    const got = await card.places(m, cells)
    let ix = 0, iy = 0, inside = 0
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = c * step, y = r * step, p = 3 * (r * cols + c)
        const d = ((m[6]! * x) + (m[7]! * y)) + m[8]!
        const sx = (((m[0]! * x) + (m[1]! * y)) + m[2]!) / d, sy = (((m[3]! * x) + (m[4]! * y)) + m[5]!) / d
        const gx = f(((sx * 2) / (w - 1)) - 1), gy = f(((sy * 2) / (h - 1)) - 1)
        const ux = Math.min(Math.max(f(f(f(gx + 1) / 2) * (w - 1)), 0), w - 1), uy = Math.min(Math.max(f(f(f(gy + 1) / 2) * (h - 1)), 0), h - 1)
        const ins = sx >= 0 && sx <= w - 1 && sy >= 0 && sy <= h - 1 ? 1 : 0
        if (got[p] !== ux) ix++
        if (got[p + 1] !== uy) iy++
        if (got[p + 2] !== ins) inside++
      }
    }
    out.push({ ix, iy, inside, points: rows * cols })
  }
  card.destroy()
  return { power, info: g.info, out, uncaptured: g.uncaptured }
}

/** (tests) the double-float arithmetic on the card against exact doubles: two-sum and the product must be exact
 * (hi + lo the double result), the quotient within 2^-44 of it. */
const linkArith = async (power: Power, n = 4096) => {
  const g = await gpu(power)
  const card = await cardOn(g, [], 0.01, () => new Float32Array(CELLS))
  const pairs = new Float32Array(3 * n)
  let seed = 1
  const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 }
  for (let i = 0; i < n; i++) { pairs[3 * i] = Math.fround((rnd() - 0.5) * 4000); pairs[3 * i + 1] = Math.fround(i % 2 ? rnd() * 1e-4 : (rnd() + 0.5) * 2000); pairs[3 * i + 2] = Math.fround(pairs[3 * i]! * pairs[3 * i + 1]!) }
  const out = await card.arith(pairs)
  const off = { sum: 0, prod: 0, div: 0, divLargest: 0, sumLoZero: 0, fmaNotFused: 0, twoProdOff: 0, examples: [] as unknown[] }
  for (let i = 0; i < n; i++) {
    const a = pairs[3 * i]!, b = pairs[3 * i + 1]!
    const [sh, sl, ph, pl, qh, ql, rem, plus] = Array.from(out.subarray(8 * i, 8 * i + 8))
    if (rem !== Math.fround(a * b - pairs[3 * i + 2]!)) off.fmaNotFused++
    if (plus !== a * b - pairs[3 * i + 2]!) off.twoProdOff++
    if (sh! + sl! !== a + b) { off.sum++; if (off.examples.length < 6) off.examples.push({ a, b, sh, sl }) }
    if (sl === 0 && Math.fround(a + b) !== a + b) off.sumLoZero++
    if (ph! + pl! !== a * b) off.prod++
    const e = Math.abs((qh! + ql!) - a / b) / Math.abs(a / b)
    off.divLargest = Math.max(off.divLargest, e)
    if (e > 2 ** -44) off.div++
  }
  card.destroy()
  return { power, info: g.info, n, off, uncaptured: g.uncaptured }
}

/** (link2, Part A) The card's arithmetic check of the analyst's start (src/link/exact.ts), as made or with its XOR
 * barrier taken out. */
const linkExact = async (power: Power, plain: boolean | 'fault' = false) => {
  // (wire2, H7) the forced error on a device of its own: the others' uncaptured errors stay empty
  const g = plain === 'fault' ? await open(power) : await gpu(power)
  const r = await exactOf(g, plain)
  if (plain === 'fault') g.device.destroy()
  return { power, info: g.info, plain, ...r, uncaptured: g.uncaptured }
}

/** (link2, Part A 1) Every vote count of a golden shot that differs from the reference's, explained exactly: the same
 * vote on a region whose subnormal cells are 1 and every other cell 0 counts the points the card flushed; the card's
 * counts plus these must be the reference's, all seven, to the unit. */
const linkFlush = async (power: Power, name: string) => {
  const g = await gpu(power)
  const { c, arrays, lum, decisive } = await load(g, name)
  const card = await cardOn(g, lum, c.tau, decisive)
  const TINY = 1.1754943508222875e-38
  const region = (at: number) => arrays.subarray(at, at + CELLS)
  const out = { name, power, info: g.info, votes: 0, equal: 0, differing: 0, explained: 0, unexplained: [] as unknown[], subnormalCells: 0, uncaptured: g.uncaptured }
  const one = async (q: number, v: Vote, where: string) => {
    out.votes++
    const seen = card.put(region(v.region))
    await card.ask(q, seen, [{ seen, base: v.base, ms: [v.m] }])
    const got = card.last.parts[0]![0]!.counts
    if (got.every((x, i) => x === v.counts![i])) { out.equal++; await card.settle([]); return }
    out.differing++
    const flushed = Float32Array.from(region(v.region), (w) => (w > 0 && w < TINY ? 1 : 0))
    out.subnormalCells += flushed.reduce((a, b) => a + b, 0)
    const f = card.put(flushed)
    await card.ask(q, f, [{ seen: f, base: v.base, ms: [v.m] }])
    const extra = card.last.parts[0]![0]!.counts
    if (got.every((x, i) => x + extra[i]! === v.counts![i])) out.explained++
    else if (out.unexplained.length < 20) out.unexplained.push({ where, got, extra, want: v.counts })
    await card.settle([])
  }
  for (const [fi, f] of c.follows.entries()) {
    for (const [si, s] of (f.steps ?? []).entries()) {
      await one(s.q, s.v, `follow ${fi} step ${si}`)
      const sp = s.speeds[0]?.v
      if (sp) await one(s.q, sp, `follow ${fi} step ${si} speeds`)
    }
  }
  card.destroy()
  for (const b of lum) b.destroy()
  return out
}

/** (link2, Part A 4) _owned of every merged chain of the golden shots fed the reference's asks, its states `batch` a
 * submit: the longest submit on the GPU's clock, a shot, and every count the reference's. */
const linkOwnedBatch = async (power: Power, names: string[], batch: number) => {
  const g = await gpu(power)
  const rows = []
  for (const name of names) {
    const { c, lum, decisive } = await load(g, name)
    const card = await cardOn(g, lum, c.tau, decisive, batch)
    const asks = c.rigid.flatMap((r) => r.owned.map((o) => ({ q: o.q, own: o.own, others: o.others, hold: o.state === 'hold' })))
    const want = c.rigid.flatMap((r) => r.owned.map((o) => o.counts))
    const t0 = performance.now()
    const got = asks.length ? await card.owned(asks) : []
    rows.push({ name, asks: asks.length, submits: card.stats.submits, longestGpu: card.stats.longestGpu, ownedLongest: card.stats.ownedLongest, gpuMs: card.stats.gpuMs, wall: performance.now() - t0, off: got.filter((x, i) => x[0] !== want[i]![0] || x[1] !== want[i]![1]).length })
    card.destroy()
    for (const b of lum) b.destroy()
  }
  return { power, info: g.info, batch, rows, longest: Math.max(0, ...rows.map((r) => r.longestGpu)), uncaptured: g.uncaptured }
}

/** (link2, Part A 5) The texture test of _vote (`shown[1, 1] - shown[1, 0] > 2 tau`) on made-up frames where a point's
 * 3 x 3 range is EXACTLY f32(2 tau) (tau = 1/128: a bump of 1/64 in an f16 frame of 0.5, read by the identity at a
 * whole pixel) and, in another cell, one f16 ulp over it: the reference's strict rule shows the second only. */
const linkTie = async (power: Power, full = false) => {
  const g = await gpu(power)
  const frame = (bumps: [number, number, number][]) => {
    if (full) {
      const px = new Float32Array(1920 * 1080).fill(0.5)
      for (const [x, y, v] of bumps) px[y * 1920 + x] = v + 2 ** -12
      return storage(g.device, px)
    }
    const px = new Uint16Array(1920 * 1080).fill(f16bits(0.5))
    for (const [x, y, v] of bumps) px[y * 1920 + x] = f16bits(v)
    return storage(g.device, px)
  }
  const a = frame([]), b = frame([[100, 100, 0.5 + 1 / 64], [322, 98, 0.5 + 1 / 64 + 2 ** -11]])
  const card = await cardOn(g, [a, b], 1 / 128, () => new Float32Array(CELLS), undefined, undefined, full)
  const cells = new Float32Array(CELLS)
  cells[12 * 240 + 12] = 1
  cells[12 * 240 + 40] = 1
  const r = card.put(cells)
  const { answers } = await card.ask(0, r, [{ seen: r, base: null, ms: [[1, 0, 0, 0, 1, 0, 0, 0, 1]] }])
  const parts = card.last.parts[0]![0]!
  card.destroy()
  for (const x of [a, b]) x.destroy()
  return { power, info: g.info, vote: answers[0]![0]!, shows: parts.sums[5], showsCount: parts.counts[5], area: parts.sums[6], uncaptured: g.uncaptured }
}

/** A narrow region centred on the first cell sees the same stripe three times.
 * Replacing the first stripe with grey makes the singular move win instead. */
const linkPrediction = async (power: Power, full: boolean) => {
  const g = await gpu(power)
  const pixels = full ? new Float32Array(W * H) : new Uint16Array(W * H)
  const grey = storage(g.device, pixels.fill(full ? 0.5 : f16bits(0.5)))
  pixels.fill(0)
  for (let y = 0; y < H; y++) {
    pixels[y * W + 3] = pixels[y * W + 4] = full ? 1 : f16bits(1)
  }
  const stripe = storage(g.device, pixels)
  const region = Float32Array.from({ length: CELLS }, (_, i) => Number(i % 240 === 0))
  const pairs = [1 / 16384, 0, 0, 0].map((x) => ({
    matrices: [IDENTITY_MATRIX, [x, 0, 3.5 * (1 - x), 0, 1, 0, 0, 0, 1]], supports: [0, 1 / 240],
  }))
  const run = async (first: GPUBuffer, ahead: boolean) => {
    const card = await cardOn(g, [stripe, first, stripe, stripe, stripe], 0.02, () => region, undefined, undefined, full)
    if (ahead) card.ahead!.room = () => 32
    else delete card.ahead
    try {
      const result = await follow(card, pairs, 0, 1, new Set(), true)
      return { steps: result.steps.map((s) => [s.state, ...s.vote]), reads: card.stats.reads }
    } catch (error) {
      if (error !== INVALID_MATRIX) throw error
      return null
    } finally {
      card.destroy()
    }
  }
  try {
    const single = await run(stripe, false), grouped = await run(stripe, true)
    const selected = await run(grey, true)
    return { single, grouped, selected, uncaptured: [...g.uncaptured] }
  } finally {
    grey.destroy()
    stripe.destroy()
  }
}

/** Compare the shared coordinates and both bounds with full projection. Include
 * an AMD rounding boundary, nonseparable entries and matrices beyond bit 31. */
const linkAxes = async (power: Power) => {
  const g = await gpu(power), { device } = g
  const code = `
    @compute @workgroup_size(64)
    fn compare(@builtin(global_invocation_id) id: vec3u) {
      let j = id.x;
      let i = (7u * j + 23u * id.y) % PH;
      let m = pr.mats + id.y;
      let p = place(m, f32(2u * j), f32(2u * i), f32(W - 1u), f32(H - 1u));
      let q = samplePlace(m, i, j);
      atomicAdd(&counts[0], 1u);
      if (p.ix != q.ix || p.iy != q.iy) { atomicAdd(&counts[1], 1u); }
      if (p.inside != q.inside) { atomicAdd(&counts[2], 1u); }
      if (id.x == 0u && id.y == 0u) { atomicStore(&counts[3], pr.axes); }
    }`
  const check = await pipeline(device, 'compare projected axes', [arithmetic(), voteBody, code].join('\n'), {}, 'compare')
  const card = await cardOn(g, [], 0.02, () => new Float32Array(CELLS))
  const counts = storage(device, 16)
  try {
    const steps = Array.from({ length: 34 }, (_, k) => [
      1 + k / 1024, 0, k / 3 - 2, 0, 1 - k / 2048, 8 - k / 5, 0, 0, 1,
    ])
    steps[0] = [1, 0, 60.04347559064627, 0, 1, -86.57888495363295, 0, 0, 1]
    steps[1]![1] = 0.002
    steps[2]![3] = -0.001
    steps[3]![6] = 0.00002
    steps[4]![7] = -0.00003
    steps[5]![8] = 1 + 2 ** -45
    steps[6] = [-1, 0, W - 1, 0, -1, H - 1, 0, 0, 1]
    steps[7] = [1, 0, -(2 ** -35), 0, 1, 1 + 2 ** -35, 0, 0, 1]
    card.matrix(IDENTITY_MATRIX)
    const inputs = card.project(steps, {})
    inputs[6] = counts
    const pass = card.passOf()
    pass.setPipeline(check)
    pass.setBindGroup(0, bind(device, check, inputs))
    pass.dispatchWorkgroups(15, steps.length)
    const data = await card.flush([[counts, 0, 16]])
    return { counts: [...new Uint32Array(data)], uncaptured: [...g.uncaptured] }
  } finally {
    card.destroy()
    counts.destroy()
  }
}

/** Compare the four shared neighbourhoods with independent samples and the identity shortcut
 * with a full projection. Include cropped patches and sums of very different magnitudes. */
const linkSamples = async (power: Power, full: boolean) => {
  const g = await gpu(power), { device } = g
  const code = `
    @compute @workgroup_size(16, 16)
    fn compare(@builtin(global_invocation_id) g: vec3u) {
      let x = 2u * g.x;
      let y = 2u * ((g.y * 37u + g.x) % PH);
      let p = place(0u, f32(x), f32(y), f32(W - 1u), f32(H - 1u));
      if (p.ix != identityAt(x, W - 1u) || p.iy != identityAt(y, H - 1u)) { atomicAdd(&counts[1], 1u); }
      let ix = f32(x) + f32(g.y % 5u) * 0.25;
      let iy = f32(y) + f32(g.x % 5u) * 0.25;
      let r = readingAt(Place(ix, iy, true), x, y);
      let b = bi(ix, iy);
      let a = around(b.x0, b.y0);
      let c = around(b.x1, b.y0);
      let d = around(b.x0, b.y1);
      let e = around(b.x1, b.y1);
      let low = mix4(b, a.x, c.x, d.x, e.x, pr.zero);
      let high = mix4(b, a.y, c.y, d.y, e.y, pr.zero);
      let value = mix4(b, a.z, c.z, d.z, e.z, pr.zero);
      let mean = mix4(b, a.w, c.w, d.w, e.w, pr.zero);
      let sample = lumaA(x, y);
      let residual = max(low - sample, 0.0) + max(sample - high, 0.0);
      if (any(vec4f(r.value, r.mean, r.range, r.r) != vec4f(value, mean, high - low, residual))) {
        atomicAdd(&counts[2], 1u);
      }
      atomicAdd(&counts[0], 1u);
    }`
  const pipe = await pipeline(device, 'compare vote samples', [arithmetic(), voteBody, code].join('\n'),
    full ? { FULL_LUMA: 1 } : {}, 'compare')
  let seed = 371
  const random = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed
  }
  const pixels = full ? new Float32Array(1920 * 1080) : new Uint16Array(1920 * 1080)
  for (let i = 0; i < pixels.length; i++) {
    const v = random() >>> 31 ? (random() % 1024) / 16777216 : random() / 4294967296
    pixels[i] = full ? v : f16bits(v)
  }
  const frame = storage(device, pixels)
  const matrix = storage(device, matrixWords([1, 0, 0, 0, 1, 0, 0, 0, 1]))
  const u = uniform(device, voteBytes(0, {}))
  const identity = uniform(device, identityGrid)
  const counts = storage(device, 16)
  try {
    const resources = [u, frame, frame, matrix, undefined, undefined, counts]
    resources[19] = identity
    dispatch(device, pipe, bind(device, pipe, resources), [60, 2])
    return { counts: [...new Uint32Array(await read(device, counts, 16))], uncaptured: [...g.uncaptured] }
  } finally {
    for (const b of [frame, matrix, u, counts, identity]) b.destroy()
  }
}

/** Count the stationary votes beside a one-pixel stripe, where a small change
 * in the sampling position can put the residual just beyond the threshold. */
const linkStripe = async (power: Power, full: boolean) => {
  const g = await gpu(power)
  const blank = () => full ? new Float32Array(W * H) : new Uint16Array(W * H)
  const code = (v: number) => full ? v : f16bits(v)
  const allowance = 2 ** -20
  const counts = []
  for (const vertical of [false, true]) {
    const a = blank().fill(code(0.5 + 1 / 64)), b = blank().fill(code(0.125))
    const width = vertical ? H : W, length = vertical ? W : H
    const xy = positions(width)
    let included = 0
    for (let k = 0; k < width; k += 8) {
      for (let i = 0; i < length; i++) b[vertical ? (k + 1) * W + i : i * W + k + 1] = code(0.5)
      // Of the even positions, only k and k+2 see this stripe in their
      // 3 by 3 window. Moving away loses 0.375 times the distance in luma.
      if ((k - xy[k]!) * 0.375 <= allowance) included++
      if ((xy[k + 2]! - (k + 2)) * 0.375 <= allowance) included++
    }
    const lum = [storage(g.device, a), storage(g.device, b)]
    const card = await cardOn(g, lum, 1 / 64 + allowance, () => new Float32Array(CELLS), undefined, undefined, full)
    try {
      const seen = card.put(new Float32Array(CELLS).fill(1))
      const m = [1, 0, vertical ? 0 : 4, 0, 1, vertical ? 4 : 0, 0, 0, 1]
      await card.ask(0, seen, [null, IDENTITY_MATRIX].map((base) => ({ seen, base, ms: [m] })))
      const [implicit, explicit] = card.last.parts.map((p) => p[0]!.counts[1])
      counts.push({ expected: included * length / 2, implicit, explicit })
    } finally {
      card.destroy()
      for (const b of lum) b.destroy()
    }
  }
  return { counts, uncaptured: [...g.uncaptured] }
}

/** Reuse the same two vote slots for dense, sparse and empty regions. Each
 * active cell covers 16 points inside one dark or bright 128 px stripe. */
const linkSparse = async (power: Power, full: boolean) => {
  const g = await gpu(power)
  const blank = () => full ? new Float32Array(1920 * 1080) : new Uint16Array(1920 * 1080)
  const stripes = blank()
  for (let y = 0; y < 1080; y++) {
    for (let x = 0; x < 1920; x++) {
      const v = ((x >> 7) & 1) * 0.75 + (y & 1) * 0.125
      stripes[y * 1920 + x] = full ? v : f16bits(v)
    }
  }
  const lum = [storage(g.device, blank()), storage(g.device, stripes)]
  const card = await cardOn(g, lum, 1 / 128, () => new Float32Array(CELLS), undefined, undefined, full)
  const shift = (x: number) => [1, 0, x, 0, 1, 0, 0, 0, 1]
  const ask = async (weights: Float32Array) => {
    const seen = card.put(weights)
    const { sum } = await card.ask(0, seen, [{ seen, base: null, ms: [shift(128), shift(256)] }])
    return { sum, parts: card.last.parts[0]! }
  }
  try {
    const dense = await ask(new Float32Array(CELLS).fill(1))
    const cells = new Float32Array(CELLS)
    // Every offset in a group of four is the only nonzero cell once.
    cells[4] = 1 / 16
    cells[240 + 21] = 2 / 16
    cells[480 + 38] = 4 / 16
    cells[134 * 240 + 55] = 8 / 16
    const sparse = await ask(cells)
    const empty = await ask(cells.fill(-0))
    cells[4] = 2 ** -88
    const tiny = await ask(cells)
    return { dense, sparse, empty, tiny, uncaptured: g.uncaptured }
  } finally {
    card.destroy()
    for (const b of lum) b.destroy()
  }
}

/** Several frame pairs, regions and bases. Compare all seven sums and counts in both orders, including the
 * first read after a rejected follow returns a queued carry's destination to the pool. */
const linkBatch = async (power: Power) => {
  const g = await gpu(power)
  const lum = [0, 1, 2].map((k) => storage(g.device, Uint16Array.from({ length: 1920 * 1080 }, (_, i) => f16bits(((i + 3 * k) % 31) / 32))))
  const card = await cardOn(g, lum, 1 / 128, () => new Float32Array(CELLS))
  const m = (x: number) => [1, 0, x, 0, 1, 0, 0, 0, 1]
  const cells = (i: number) => Float32Array.from({ length: CELLS }, (_, j) => (j % (i + 2)) / 8)
  const seed = card.decisive(0, 1)
  const discarded = card.carry(seed, m(2))
  const buffer = card.bufferOf(discarded)
  await card.settle([])
  const a = card.put(cells(0)), b = card.put(cells(1)), c = card.put(cells(2))
  const reused = buffer === card.bufferOf(a)
  const questions = [
    { q: 0, region: a, asks: [{ seen: a, base: null, ms: [m(-3)] }] },
    { q: 1, region: b, asks: [{ seen: c, base: m(1), ms: [m(2), m(-3)] }, { seen: b, base: null, ms: [m(0)] }] },
    { q: 0, region: c, asks: [{ seen: b, base: m(-1), ms: [m(0.5)] }] },
  ]
  const alone = []
  for (const { q, region, asks } of questions) alone.push({ ...await card.ask(q, region, asks), parts: card.last.parts })
  const before = card.stats.submits
  const together = async (qs: typeof questions) => (await card.askMany(qs)).map((v, i) => ({ ...v, parts: card.last.groups[i] }))
  const forward = await together(questions)
  const backward = (await together([...questions].reverse())).reverse()
  const submits = card.stats.submits - before
  card.destroy()
  for (const b of lum) b.destroy()
  return { alone, forward, backward, reused, submits, stats: card.stats, uncaptured: g.uncaptured }
}

/** Compare every seed and keep, including a carry, with the same inputs uploaded as float32 weights. */
const linkResident = async (power: Power) => {
  const g = await gpu(power)
  const count = 13, bytes = CELLS * 4
  const words = new Uint32Array(count * CELLS)
  for (let i = 0; i < CELLS; i++) {
    const k = i % count, points = Math.floor(i / count) % 17
    words[k * CELLS + i] = points
    words[((k + 1) % count) * CELLS + i] = 16 - points
  }
  const weights = Array.from({ length: count }, (_, k) => Float32Array.from(words.subarray(k * CELLS, (k + 1) * CELLS), (v) => v / 16))
  const support = weights.map((w) => w.reduce((sum, x) => sum + 16 * x, 0))
  const regions = (card: Card) => {
    const ids = weights.flatMap((_, k) => {
      const seed = card.decisive(0, k)
      return [seed, card.keep(seed, 0, (k + 1) % count)]
    })
    return [card.carry(ids[1]!, [1, 0, 5.25, 0, 1, -3.5, 0, 0, 1]), ...ids]
  }
  const target = await cardOn(g, [], 0.02, (_, k) => weights[k]!)
  try {
    const pair = storage(g.device, words)
    const source = await cardOn(g, [], 0.02, (_, k) => ({ buffer: pair, support: support[k]! }), undefined, undefined, false, 25 * bytes)
    const moved: number[] = []
    let sumsOff = 0
    try {
      source.keep(source.decisive(0, 12), 0, 1)
      await source.settle([])
      const ids = regions(source)
      for (let k = 0; k < count; k++) if (source.decisiveSum(0, k) !== target.decisiveSum(0, k)) sumsOff++
      await source.settle(ids)
      for (const id of ids) moved.push(source.transferTo(id, target))
    } finally {
      source.destroy()
      pair.destroy()
    }
    const expected = regions(target)
    const grids = new Uint32Array(await target.flush([...moved, ...expected].map((id) => [target.bufferOf(id), 0, bytes])))
    const compared = expected.length * CELLS
    let off = 0
    for (let i = 0; i < compared; i++) if (grids[i] !== grids[i + compared]) off++
    return { compared, off, sumsOff, reads: source.stats.reads, readBytes: source.stats.readBytes, timed: source.stats.timed, uncaptured: g.uncaptured }
  } finally {
    target.destroy()
  }
}

const entries = { linkTie, linkPrediction, linkAxes, linkSamples, linkStripe, linkSparse, linkBatch, linkResident, linkArith, linkParts, linkChains, linkOwn, linkTab, linkCost, linkPlaces, linkExact, linkFlush, linkOwnedBatch }

declare global {
  interface Window {
    link: typeof entries
  }
}
window.link = entries
const shown = new URLSearchParams(location.search).get('show')
if (shown) void show(shown)

export type { Card }
