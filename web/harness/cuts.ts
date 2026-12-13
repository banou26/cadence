import type { Gpu, Power } from '../src/device.ts'
import type { Pair, Shift } from '../src/analyse/cuts.ts'

import { LH, LW, REF, WEIGHTS } from '../src/analyse/cuts.ts'
import { showBar } from './bar.ts'
import { cutScan, cutsOn } from '../src/analyse/cuts-gpu.ts'
import { open, storage } from '../src/device.ts'
import { feedOfMkv, urlBytes } from '../src/play/mkv.ts'
import { repairOf } from '../src/source/host.ts'
import { frameSource } from '../src/source/index.ts'
import { scout } from '../src/scout/index.ts'

// The cut finder's page of the harness (cuts1): the scan on the card against the reference's golden ranges
// (web/tools/analysis.py cuts and scan, served from $CADENCE_GOLDEN/cuts/), on the tab's own frames of a whole file, and
// its cost. Every entry takes and returns JSON. With ?show=<name> the page draws a file's bar with the reference's cuts
// and the tab's (bar.ts).

const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

const SM = 3 * 270 * 480 * 2, LUMA = 135 * 240 * 4

const ranged = async (url: string, start: number, length: number) => {
  const r = await fetch(url, { headers: { Range: `bytes=${start}-${start + length - 1}` } })
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  const b = await r.arrayBuffer()
  if (b.byteLength !== length) throw new Error(`${url}: ${b.byteLength} bytes for ${length}`)
  return b
}
const text = async (url: string) => {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r.text()
}
const lines = async <T>(url: string) => (await text(url)).split('\n').filter(Boolean).map((l) => JSON.parse(l) as T)
const post = async (name: string, body: BodyInit) => {
  const r = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

type Logged = Pair & { n: number, offered?: Shift[], offset?: number, peaks?: Shift[], tops?: Shift[] }
const NUMBERS = ['tells', 'unexplained', 'led', 'x', 'before', 'layout', 'lost', 'kept', 'cover'] as const
const strip = (p: Logged): Pair => {
  const { n: _n, offered: _o, offset: _a, peaks: _p, tops: _t, ...rest } = p
  return rest
}
const f32bits = (x: number) => new Uint32Array(Float32Array.of(x).buffer)[0]!
const maskOf = (hex: string) => Uint8Array.from({ length: 480 }, (_, i) => (parseInt(hex.slice(2 * (i >> 3), 2 * (i >> 3) + 2), 16) >> (i & 7)) & 1)

/** The scan on the card fed the reference's small frames of a golden range: every class of "equal" of spec 2.1 counted. */
const cutsGolden = async (range: string, power: Power, from = 0, count?: number) => {
  const base = `/golden/cuts/${range}`
  const meta = JSON.parse(await text(`${base}/range.json`)) as { first: number, count: number, cuts: number[] }
  const pairs = await lines<Logged>(`${base}/pairs.jsonl`)
  const frames = await lines<{ n: number, own: string }>(`${base}/frames.jsonl`)
  const total = Math.min(count ?? meta.count, meta.count - from)
  const g = await gpu(power)
  const scan = await cutScan(g, true)
  scan.restart(from)
  const want = new Set(meta.cuts)
  const out = {
    range, power, info: g.info, from, frames: 0, lumaDiffering: 0, lumaLargest: 0, ownDiffering: 0, surfaceLargest: 0,
    peaksOff: [] as { n: number, mine: Shift[], ref: Shift[], tops: [Shift[], Shift[]] }[], scoresLargest: 0, okDiffering: 0, scoresNear: 0,
    pairsExact: 0, pairsOff: [] as { n: number, field: string, mine: unknown, ref: unknown }[], largest: {} as Record<string, number>,
    cutsOff: [] as { n: number, mine: boolean, ref: boolean }[], cuts: 0, stats: scan.stats, uncaptured: g.uncaptured,
    shotsOff: [] as { n: number, finished: unknown }[],
  }
  let shotAt = from
  const CHUNK = 20
  // the reference's state at `from` is not the one a scan started there has: only a run from the range's start is
  // compared pair by pair (from > 0 compares the measurements alone)
  for (let k = from; k < from + total; k += CHUNK) {
    const m = Math.min(CHUNK, from + total - k)
    const smalls = await ranged(`${base}/small.u16`, k * SM, m * SM)
    const lumas = new Float32Array(await ranged(`${base}/luma.f32`, k * LUMA, m * LUMA))
    const lo = Math.max(k - 1, 0)
    const surfaces = new Float32Array(await ranged(`${base}/surface.f32`, lo * LUMA, (k + m - 1 - lo) * LUMA))
    for (let j = 0; j < m; j++) {
      const n = k + j
      const v = await scan.push({ kind: 'small', data: new Uint16Array(smalls, j * SM, SM / 2) })
      out.frames++
      const ref = lumas.subarray(j * 32400, (j + 1) * 32400)
      scan.last.luma.forEach((x, i) => {
        if (f32bits(x) !== f32bits(ref[i]!)) {
          out.lumaDiffering++
          out.lumaLargest = Math.max(out.lumaLargest, Math.abs(x - ref[i]!))
        }
      })
      const own = maskOf(frames[n]!.own)
      out.ownDiffering += scan.last.own.reduce((s, x, i) => s + (x !== own[i] ? 1 : 0), 0)
      if (n === from) continue
      const p = pairs[n - 1]!
      const meas = scan.last.measured!
      const surf = surfaces.subarray((n - 1 - lo) * 32400, (n - lo) * 32400)
      scan.last.surface.forEach((x, i) => { out.surfaceLargest = Math.max(out.surfaceLargest, Math.abs(x - surf[i]!)) })
      // the peaks, their tops (41e39a5) and the shifts offered, each the reference's in its order
      if (JSON.stringify([meas.peaks, meas.tops, meas.offered]) !== JSON.stringify([p.peaks, p.tops, p.offered])) out.peaksOff.push({ n, mine: meas.peaks, ref: p.peaks!, tops: [meas.tops, p.tops!] })
      else {
        const sc = new Float32Array(await ranged(`${base}/scores.f32`, p.offset! * 4, p.offered!.length * 480 * 4))
        for (let i = 0; i < sc.length; i++) {
          const d = Math.abs(scan.last.scores[i]! - sc[i]!)
          out.scoresLargest = Math.max(out.scoresLargest, d)
          if ((scan.last.scores[i]! >= Math.fround(REF.MATCH)) !== (sc[i]! >= Math.fround(REF.MATCH))) out.okDiffering++
          if (Math.abs(sc[i]! - Math.fround(REF.MATCH)) < 1e-6) out.scoresNear++
        }
      }
      if (from === 0) {
        const r = strip(p)
        const mine = v.pair as unknown as Record<string, unknown>
        let exact = true
        for (const [field, value] of Object.entries(r)) {
          if (JSON.stringify(mine[field]) !== JSON.stringify(value)) {
            exact = false
            if (out.pairsOff.length < 40) out.pairsOff.push({ n, field, mine: mine[field], ref: value })
          }
        }
        for (const f of NUMBERS) {
          const a = mine[f] as number | null, b = (r as unknown as Record<string, number | null>)[f]
          if (a !== null && b !== null && a !== undefined && b !== undefined) out.largest[f] = Math.max(out.largest[f] ?? 0, Math.abs(a - b))
          else if ((a === null) !== (b === null)) out.largest[f] = Infinity
        }
        if (exact) out.pairsExact++
        if (v.cut !== want.has(n)) out.cutsOff.push({ n, mine: v.cut, ref: want.has(n) })
      }
      if (v.cut) out.cuts++
      // wire1: the shot each cut found closes, whole but for the one the scan began in
      if (from === 0 && (v.found ? !v.finished || v.finished.frames[0] !== shotAt || v.finished.frames[1] !== n - 1 || v.finished.whole !== (shotAt !== 0) : v.finished !== undefined)) out.shotsOff.push({ n, finished: v.finished ?? null })
      if (v.found) shotAt = n
    }
  }
  const end = scan.end(from + total - 1)
  if (from === 0 && (end?.frames[0] !== shotAt || end.frames[1] !== total - 1 || end.whole !== (shotAt !== 0))) out.shotsOff.push({ n: -1, finished: end ?? null })
  scan.destroy()
  return out
}

/** `_small` of whole frames, `_two` and the four `_zoomed` maps of the golden range's chosen frames, against the
 * reference's, value by value. */
const cutsUnits = async (range: string, power: Power) => {
  const base = `/golden/cuts/${range}`
  const meta = JSON.parse(await text(`${base}/range.json`)) as { fulls: number[], units: number[] }
  const g = await gpu(power)
  const on = await cutsOn(g, true)
  const differing = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let d = 0, largest = 0
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) { d++; largest = Math.max(largest, Math.abs(a[i]! - b[i]!)) }
    return { d, largest, of: a.length }
  }
  const smalls = []
  for (const n of meta.fulls) {
    const pixels = 1080 * 1920
    const data = new Uint16Array(await ranged(`${base}/full-${n}.u16`, 0, 3 * pixels * 2))
    const want = new Uint16Array(await ranged(`${base}/small.u16`, n * SM, SM))
    on.give({ kind: 'full', data })
    await on.ops.frame(n)
    smalls.push({ n, source: 'full', ...differing(await on.peek.small(n), want) })
    on.ops.keep([])
    const words = new Uint16Array(4 * pixels).fill(65535)
    for (let i = 0; i < pixels; i++) for (let c = 0; c < 3; c++) words[4 * i + c] = data[c * pixels + i]!
    const buffer = storage(g.device, words)
    try {
      on.give({ kind: 'rgba16', buffer })
      await on.ops.frame(n)
      smalls.push({ n, source: 'rgba16', ...differing(await on.peek.small(n), want) })
      on.ops.keep([])
    } finally {
      buffer.destroy()
    }
  }
  const units = []
  for (const n of meta.units) {
    on.give({ kind: 'small', data: new Uint16Array(await ranged(`${base}/small.u16`, n * SM, SM)) })
    await on.ops.frame(n)
    const two = differing(await on.peek.two(n), new Float32Array(await ranged(`${base}/units/two-${n}.f32`, 0, 480 * 4)))
    const zoomed = []
    for (let j = 0; j < 4; j++) zoomed.push(differing(await on.peek.zoomed(n, j), new Float32Array(await ranged(`${base}/units/zoomed-${n}-${j}.f32`, 0, LUMA))))
    units.push({ n, two, zoomed })
    on.ops.keep([])
  }
  on.destroy()
  return { range, power, info: g.info, smalls, units, uncaptured: g.uncaptured }
}

/** The pairs of a whole run that the detector called (scan.npz keeps the luma, in half precision, of the frames around
 * each): each judged again on the card from those lumas, against the reference's own answer on the same lumas
 * (web/tools/analysis.py rejudge) and against the run's numbers (made from the lumas before their rounding). */
const cutsStored = async (run: string, power: Power) => {
  const base = `/golden/cuts/scan-${run}`
  const doc = JSON.parse(await text(`${base}/pairs.json`)) as { columns: string[], rows: (number | null)[][], frames: number[] }
  const again = JSON.parse(await text(`${base}/rejudged.json`)) as { rows: { n: number, back: number, tells: number, unexplained: number, led: number, lead: Shift | null, x: number, motion: unknown }[] }
  const col = Object.fromEntries(doc.columns.map((c, i) => [c, i]))
  const at = new Map(doc.frames.map((f, i) => [f, i]))
  const g = await gpu(power)
  const on = await cutsOn(g)
  const lumaOf = async (f: number) => Float32Array.from(new Float16Array(await ranged(`${base}/lumas.f16`, at.get(f)! * 32400 * 2, 32400 * 2)))
  const off: { n: number, field: string, mine: unknown, ref: unknown }[] = []
  const firstRule = (t: number, u: number) => t >= REF.TELLS && u >= REF.CUT
  let exact = 0, fromRun = 0
  const runOff: { n: number, tells: [number, number], unexplained: [number, number] }[] = []
  for (const want of again.rows) {
    const { n, back } = want
    const a = n - back
    on.forget()
    for (const f of [a, n]) {
      on.give({ kind: 'luma', data: await lumaOf(f) })
      await on.ops.frame(f)
    }
    const j = await on.ops.judge(a, n, back)
    const m = await on.ops.motion(a, n)
    const mine: Record<string, unknown> = { tells: j.pair.tells, unexplained: j.pair.unexplained, led: j.pair.led, lead: j.pair.lead, x: m.x, motion: m.motion }
    let same = true
    for (const field of Object.keys(mine)) {
      if (JSON.stringify(mine[field]) !== JSON.stringify(want[field as keyof typeof want])) {
        same = false
        if (off.length < 40) off.push({ n, field, mine: mine[field], ref: want[field as keyof typeof want] })
      }
    }
    if (same) exact++
    const r = doc.rows[n - 1]!
    if (firstRule(j.pair.tells, j.pair.unexplained) === firstRule(r[col.tells!]!, r[col.unexplained!]!)) fromRun++
    else runOff.push({ n, tells: [j.pair.tells, r[col.tells!]!], unexplained: [j.pair.unexplained, r[col.unexplained!]!] })
  }
  on.destroy()
  return { run, power, info: g.info, judged: again.rows.length, exact, off, firstRuleAsRun: fromRun, runOff, uncaptured: g.uncaptured }
}

type Plan = { file: string, power?: Power, from?: number, to?: number, label?: string, accel?: HardwareAcceleration, chunk?: number, dump?: number[] }

/** The scan on the tab's own frames: a file read through the frame source (both reads of its check), frame by frame
 * into the cut finder; every pair's numbers posted to /out/cuts-tab-<label>.json. */
const cutsTab = async (plan: Plan) => {
  const g = await gpu(plan.power ?? 'default')
  const bytes = await urlBytes(`/golden/${plan.file}`)
  const feed = await feedOfMkv(bytes, [24000, 1001], plan.accel ?? 'prefer-hardware')
  const last = plan.to ?? feed.units.length - 1
  const held: { n: number, rgba: Uint8Array, kind: Parameters<typeof repairOf>[0] }[] = []
  const src = await frameSource(g, feed, { luma: false, into: (n, rgba, _row, kind) => { held.push({ n, rgba: rgba.slice(), kind }) } })
  // link1: `dump` posts the luma of the frames it names (the scan in debug), cuts-tab-<label>-<n>.f32
  const scan = await cutScan(g, (plan.dump?.length ?? 0) > 0)
  const from = plan.from ?? 0
  scan.restart(from)
  const most: { shifts: number, tops: number, at: number[] } = { shifts: 0, tops: 0, at: [] }
  const chunk = plan.chunk ?? 16
  const rows: (number | boolean | null | number[])[][] = []
  const refused: [number, number][] = []
  const t0 = performance.now()
  let read = 0, expect = from
  for (let a = from; a <= last; a += chunk) {
    const b = Math.min(a + chunk - 1, last)
    const r0 = performance.now()
    const got = await src.range(a, b)
    read += performance.now() - r0
    for (const x of got.luma) x.destroy()
    if (got.verdict === 'refused') {
      refused.push([a, b])
      held.length = 0
      scan.restart(b + 1)
      expect = b + 1
      continue
    }
    // a frame the check rejected comes in the reader's next pass, after later ones: the range in its order
    for (const h of held.splice(0).sort((x, y) => x.n - y.n)) {
      if (h.n !== expect) throw new Error(`frame ${h.n} came for ${expect}`)
      const v = await scan.push({ kind: 'rgba', bytes: h.rgba, repair: repairOf(h.kind) })
      const p = v.pair
      rows.push([v.n, v.cut, p ? p.tells : null, p ? p.unexplained : null, p ? p.back : null, p?.alone ?? null, p?.x ?? null, p?.before ?? null,
        p?.layout ?? null, p?.cover ?? null, p?.lost ?? null, p?.kept ?? null, v.rich])
      if (scan.largest.shifts > most.shifts || scan.largest.tops > most.tops) {
        most.shifts = scan.largest.shifts
        most.tops = scan.largest.tops
        most.at.push(v.n)
      }
      if (plan.dump?.includes(v.n)) await post(`cuts-tab-${plan.label ?? plan.file}-${v.n}.f32`, scan.last.luma.slice())
      expect++
    }
  }
  const wall = performance.now() - t0
  const doc = {
    file: plan.file, power: g.info, from, to: last, refused, wall, readMs: read, stats: scan.stats,
    columns: ['n', 'cut', 'tells', 'unexplained', 'back', 'alone', 'x', 'before', 'layout', 'cover', 'lost', 'kept', 'rich'],
    cuts: rows.filter((r) => r[1]).map((r) => r[0]), rows, uncaptured: g.uncaptured, largest: { ...scan.largest, at: most.at },
  }
  await post(`cuts-tab-${plan.label ?? plan.file}.json`, JSON.stringify(doc))
  src.close()
  scan.destroy()
  return { file: plan.file, frames: rows.length, cuts: doc.cuts.length, refused, wall, readMs: read, stats: scan.stats, uncaptured: g.uncaptured }
}

/** The scan's cost by the wall beside the reads (wire1): frames [from, to] of a file read through the frame source as
 * the analyst reads them (CHUNK at a time, their luma made and let go), three ways in turn, `reps` times: the reads
 * alone (`none`); each frame's bytes copied and the scan awaited a frame at a time after its range (`serial`, cuts1's
 * way); each frame pushed as the source hands it on, up to AHEAD frames before their answers (`ahead`, the analyst's
 * way). Per way: ms a frame by the wall, the scan's GPU time a frame, and whether every verdict is the serial way's. */
const cutsBeside = async (plan: Plan & { reps?: number, ways?: ('none' | 'serial' | 'ahead')[] }) => {
  const g = await gpu(plan.power ?? 'default')
  const bytes = await urlBytes(`/golden/${plan.file}`)
  const feed = await feedOfMkv(bytes, [24000, 1001], plan.accel ?? 'prefer-hardware')
  const from = plan.from ?? 0, to = plan.to ?? from + 999
  const chunk = plan.chunk ?? 24
  const { AHEAD } = await import('../src/analyse/cuts-gpu.ts')
  const runs: { way: string, frames: number, wallMs: number, scanGpuMs: number, readerMs: number, rows: string }[] = []
  const ways = plan.ways ?? ['none', 'serial', 'ahead']
  for (let rep = 0; rep < (plan.reps ?? 2); rep++) {
    for (const way of ways) {
      const scan = await cutScan(g)
      scan.restart(from)
      const held: { n: number, rgba: Uint8Array, kind: Parameters<typeof repairOf>[0] }[] = []
      const rows: (number | boolean | null)[][] = []
      let next = from, reader = 0
      let room: (() => void) | undefined
      const note = (v: Awaited<ReturnType<typeof scan.push>>) => {
        rows.push([v.n, v.cut, v.pair?.tells ?? null, v.pair?.unexplained ?? null, v.pair?.x ?? null, v.pair?.kept ?? null])
        const r = room
        room = undefined
        r?.()
      }
      let direct: number | undefined
      const give = (input: Parameters<typeof scan.push>[0]) => {
        const t0 = performance.now()
        void scan.push(input).then(note)
        next++
        reader += performance.now() - t0
      }
      const src = await frameSource(g, feed, {
        gate: way === 'ahead' ? () => (scan.waiting() >= AHEAD ? new Promise<void>((r) => { room = r }) : undefined) : undefined,
        into: (n, rgba, _row, kind) => {
          if (way === 'serial') held.push({ n, rgba: rgba.slice(), kind })
          else if (way === 'ahead') {
            if (n === next && scan.waiting() < AHEAD) direct = n
            else held.push({ n, rgba: rgba.slice(), kind })
          }
        },
        // the analyst's way: the frame due next given from the source's buffer on the card
        onCard: (n, buffer, kind) => {
          if (n !== direct) return
          direct = undefined
          give({ kind: 'card', buffer, repair: repairOf(kind) })
        },
      })
      const t0 = performance.now()
      for (let a = from; a <= to; a += chunk) {
        const b = Math.min(a + chunk - 1, to)
        const got = await src.range(a, b)
        for (const x of got.luma) x.destroy()
        if (got.verdict === 'refused') throw new Error(`frames ${a} to ${b} refused`)
        held.sort((x, y) => x.n - y.n)
        if (way === 'serial') {
          const r0 = performance.now()
          for (const h of held.splice(0)) note(await scan.push({ kind: 'rgba', bytes: h.rgba, repair: repairOf(h.kind) }))
          reader += performance.now() - r0
        } else if (way === 'ahead') {
          while (held.length && held[0]!.n === next) {
            if (scan.waiting() >= AHEAD) await new Promise<void>((r) => { room = r })
            const h = held.shift()!
            give({ kind: 'rgba', bytes: h.rgba, repair: repairOf(h.kind) })
          }
        }
      }
      const r0 = performance.now()
      await scan.idle()
      reader += performance.now() - r0
      const wall = performance.now() - t0
      const n = to - from + 1
      const gpuMs = Object.values(scan.stats.gpu).reduce((x, y) => x + y, 0)
      runs.push({ way, frames: n, wallMs: wall / n, scanGpuMs: gpuMs / n, readerMs: reader / n, rows: JSON.stringify(rows) })
      src.close()
      scan.destroy()
    }
  }
  const serial = runs.find((r) => r.way === 'serial')?.rows
  return {
    file: plan.file, from, to, chunk, info: g.info, uncaptured: g.uncaptured,
    runs: runs.map(({ rows, ...r }) => ({ ...r, sameAsSerial: serial === undefined ? null : rows === serial, cuts: (JSON.parse(rows) as unknown[][]).filter((x) => x[1]).length })),
  }
}

/** a look at the first frames' measurements (for the builder) */
const cutsProbe = async (range: string, power: Power, count = 3) => {
  const base = `/golden/cuts/${range}`
  const g = await gpu(power)
  const on = await cutsOn(g, true)
  const out = []
  for (let n = 0; n < count; n++) {
    on.give({ kind: 'small', data: new Uint16Array(await ranged(`${base}/small.u16`, n * SM, SM)) })
    const own = await on.ops.frame(n)
    const s = on.last.surface, l = on.last.luma
    out.push({ n, own: own.reduce((a, b) => a + b, 0), luma: [Math.min(...l), Math.max(...l), l[1000]], surface: s.length ? [Math.min(...s), Math.max(...s), s.indexOf(Math.max(...s))] : [], measured: on.last.measured && { peaks: on.last.measured.peaks, offered: on.last.measured.offered.length } })
  }
  return { out, uncaptured: g.uncaptured }
}

/** The cut scan's cost beside the scout's, in one run on the same frames: shots of the reference's cut list read through
 * the frame source (its luma made), each frame into the cut scan, then the shot to the scout with its seeds; both
 * timed on the GPU's clock (timestamps) and by the wall. */
const cutsCost = async (plan: Plan & { run?: string, shots?: number }) => {
  const g = await gpu(plan.power ?? 'default')
  const bytes = await urlBytes(`/golden/${plan.file}`)
  const feed = await feedOfMkv(bytes, [24000, 1001], plan.accel ?? 'prefer-hardware')
  const doc = JSON.parse(await text(`/golden/cuts/scan-${plan.run ?? '1877'}/pairs.json`)) as { cuts: number[] }
  const starts = [0, ...doc.cuts]
  const held: { n: number, rgba: Uint8Array, kind: Parameters<typeof repairOf>[0] }[] = []
  const src = await frameSource(g, feed, { into: (n, rgba, _row, kind) => { held.push({ n, rgba: rgba.slice(), kind }) } })
  const scan = await cutScan(g)
  const sc = await scout(g)
  const from = plan.from ?? 0, to = plan.to ?? 2000
  const shots = starts.map((a, i) => [a, (starts[i + 1] ?? feed.units.length) - 1] as [number, number]).filter(([a, b]) => a >= from && b <= to).slice(0, plan.shots ?? 1e9)
  const sum = (r: Record<string, number>) => Object.values(r).reduce((x, y) => x + y, 0)
  let frames = 0, scanWall = 0, scoutWall = 0, scoutGpu = 0, scouted = 0, longestScout = 0
  const scanGpu0 = () => sum(scan.stats.gpu)
  let expect = -1
  for (const [a, b] of shots) {
    const got = await src.range(a, b)
    if (got.verdict === 'refused') { held.length = 0; continue }
    if (a !== expect) scan.restart(a)
    const g0 = performance.now()
    for (const h of held.splice(0).sort((x, y) => x.n - y.n)) await scan.push({ kind: 'rgba', bytes: h.rgba, repair: repairOf(h.kind) })
    scanWall += performance.now() - g0
    expect = b + 1
    frames += b - a + 1
    const s0 = performance.now()
    const r = await sc.run(got.luma, undefined, { seeds: true })
    scoutWall += performance.now() - s0
    scoutGpu += sum(r.ms.gpu)
    longestScout = Math.max(longestScout, r.longestSubmit)
    if (r.verdict !== 'short' && r.verdict !== 'one frame' && r.verdict !== 'passed') scouted += b - a + 1
    for (const x of got.luma) x.destroy()
  }
  const out = {
    file: plan.file, power: plan.power ?? 'default', info: g.info, timestamps: g.timestamps, shots: shots.length, frames, scouted,
    scan: { gpuMs: scanGpu0() / frames, wallMs: scanWall / frames, byKind: scan.stats.gpu, longestSubmit: scan.stats.longestSubmit, submits: scan.stats.submits },
    scout: { gpuMs: scoutGpu / frames, wallMs: scoutWall / frames, longestSubmit: longestScout },
    ratioGpu: scanGpu0() / scoutGpu, ratioWall: scanWall / scoutWall, uncaptured: g.uncaptured,
  }
  src.close()
  scan.destroy()
  return out
}

/** a frame's layout cells and thumbnail codes (for the builder) */
const cutsCells = async (range: string, power: Power, list: number[]) => {
  const base = `/golden/cuts/${range}`
  const g = await gpu(power)
  const on = await cutsOn(g, true)
  const out = []
  for (const n of list) {
    on.give({ kind: 'small', data: new Uint16Array(await ranged(`${base}/small.u16`, n * SM, SM)) })
    await on.ops.frame(n)
    out.push({ n, cells: [...on.peek.cells(n)], thumb: [...await on.peek.thumb()] })
  }
  on.destroy()
  return { out, uncaptured: g.uncaptured }
}

/** the card's sqrtRn and div against the host's correctly rounded ones, on random float32 values */
const cutsArith = async (power: Power, count = 20000) => {
  const g = await gpu(power)
  const on = await cutsOn(g)
  let seed = 7
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648
  const pairs = new Float32Array(2 * count)
  for (let i = 0; i < count; i++) {
    pairs[2 * i] = Math.fround(rnd() * 10 ** (rnd() * 12 - 8))
    pairs[2 * i + 1] = Math.fround(1 + rnd() * 2700)
  }
  const got = await on.peek.arith(pairs)
  const f = Math.fround
  const off = { sqrt: 0, div: 0, div9: 0, examples: [] as unknown[] }
  for (let i = 0; i < count; i++) {
    const a = pairs[2 * i]!, b = pairs[2 * i + 1]!
    const want = [f(Math.sqrt(a)), f(a / b), f(a / 9)]
    ;(['sqrt', 'div', 'div9'] as const).forEach((k, j) => {
      if (got[3 * i + j] !== want[j]) {
        off[k]++
        if (off.examples.length < 12) off.examples.push({ k, a, b, got: got[3 * i + j], want: want[j] })
      }
    })
  }
  on.destroy()
  return { power, info: g.info, count, off, uncaptured: g.uncaptured }
}

// Exercise the whole luma pass without needing any video or stored measurements.
const cutsLuma = async (power: Power) => {
  const g = await gpu(power)
  const on = await cutsOn(g, true)
  try {
    const round = Math.fround
    const plane = 4 * LH * LW
    const rgb = Uint16Array.from({ length: 3 * plane }, (_, i) => (i * 173 + (i >> 9) * 1253) & 65535)
    on.give({ kind: 'small', data: rgb })
    await on.ops.frame(0)
    const y = new Float32Array(LH * LW)
    for (let i = 0; i < y.length; i++) {
      const origin = Math.floor(i / LW) * 4 * LW + 2 * (i % LW)
      let sum = 0
      for (const j of [origin, origin + 1, origin + 2 * LW, origin + 2 * LW + 1]) {
        const red = round(rgb[j]! * WEIGHTS[0]!)
        const green = round(rgb[plane + j]! * WEIGHTS[1]!)
        const blue = round(rgb[2 * plane + j]! * WEIGHTS[2]!)
        sum = round(sum + round(round(red + green) + blue))
      }
      y[i] = sum / 4
    }
    let different = 0
    for (let i = 0; i < y.length; i++) {
      const row = Math.floor(i / LW), col = i % LW
      let sum = 0, count = 0
      for (let r = Math.max(0, row - 4); r <= Math.min(row + 4, LH - 1); r++) {
        for (let x = Math.max(0, col - 4); x <= Math.min(col + 4, LW - 1); x++) {
          sum = round(sum + y[r * LW + x]!)
          count++
        }
      }
      if (on.last.luma[i] !== round(y[i]! - round(sum / count))) different++
    }
    return { different, values: y.length, uncaptured: g.uncaptured }
  } finally {
    on.destroy()
  }
}

// follow2: the peaks kernel alone on made-up surfaces, each a fill and its points [row, column, value]
const cutsOffer = async (power: Power, surfaces: { fill: number, points: [number, number, number][] }[]) => {
  const g = await gpu(power)
  const on = await cutsOn(g)
  const out = []
  for (const s of surfaces) {
    const r = new Float32Array(135 * 240).fill(s.fill)
    for (const [y, x, v] of s.points) r[y * 240 + x] = v
    out.push(await on.peek.offer(r))
  }
  on.destroy()
  return { power, info: g.info, out, uncaptured: g.uncaptured }
}

const entries = { cutsArith, cutsLuma, cutsOffer, cutsBeside, cutsCells, cutsCost, cutsProbe, cutsGolden, cutsUnits, cutsStored, cutsTab, showBar }

declare global {
  interface Window {
    cuts: typeof entries
  }
}
window.cuts = entries

// ?show=<name>&run=<run>: the bar of a file's cuts, the reference's and the tab's
const shown = new URLSearchParams(location.search)
if (shown.get('show')) void showBar(shown.get('show')!, shown.get('run') ?? '1877')
