import type { Gpu, Power } from '../src/device.ts'
import type { Pair, Shift } from '../src/analyse/cuts.ts'

import { LH, LW, REF, WEIGHTS } from '../src/analyse/cuts.ts'
import { cutScan, cutsOn, type Verdict } from '../src/analyse/cuts-gpu.ts'
import { bind, dispatch, open, pipeline, read, storage, uniform } from '../src/device.ts'
import { feedOfMkv, urlBytes } from './mkv.ts'
import { repairOf } from '../src/source/host.ts'
import { frameSource } from '../src/source/index.ts'
import { golden, goldenJson, goldenText } from './golden.ts'
import arithmetic from '../src/wgsl/arithmetic.wgsl?raw'
import smallWgsl from '../src/wgsl/small.wgsl?raw'

// The cut finder's page of the harness (cuts1): the scan on the card against the reference's golden ranges
// (web/tools/analysis.py cuts and scan, served from $CADENCE_GOLDEN/cuts/), on the tab's own frames of a whole file, and
// its cost. Every entry takes and returns JSON.

const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

const SM = 3 * 270 * 480 * 2, LUMA = 135 * 240 * 4

const lines = async <T>(path: string) => (await goldenText(path)).split('\n').filter(Boolean).map((l) => JSON.parse(l) as T)

type Logged = Pair & { n: number, offered?: Shift[], offset?: number, peaks?: Shift[], tops?: Shift[] }
const NUMBERS = ['tells', 'unexplained', 'led', 'x', 'before', 'layout', 'lost', 'kept', 'cover'] as const
const strip = (p: Logged): Pair => {
  const { n: _n, offered: _o, offset: _a, peaks: _p, tops: _t, ...rest } = p
  return rest
}
const bitsOf = (a: Float32Array) => new Uint32Array(a.buffer, a.byteOffset, a.length)
const maskOf = (hex: string) => Uint8Array.from({ length: 480 }, (_, i) => (parseInt(hex.slice(2 * (i >> 3), 2 * (i >> 3) + 2), 16) >> (i & 7)) & 1)

/** The scan on the card fed the reference's small frames of a golden range: every class of "equal" of spec 2.1 counted. */
const cutsGolden = async (range: string, power: Power, from = 0, count?: number) => {
  const base = `cuts/${range}`
  const meta = await goldenJson<{ first: number, count: number, cuts: number[] }>(`${base}/range.json`)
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
    const smalls = await golden(`${base}/small.u16`, k * SM, m * SM)
    const lumas = new Float32Array(await golden(`${base}/luma.f32`, k * LUMA, m * LUMA))
    const lo = Math.max(k - 1, 0)
    const surfaces = new Float32Array(await golden(`${base}/surface.f32`, lo * LUMA, (k + m - 1 - lo) * LUMA))
    for (let j = 0; j < m; j++) {
      const n = k + j
      const v = await scan.push({ kind: 'small', data: new Uint16Array(smalls, j * SM, SM / 2) })
      out.frames++
      const { luma } = scan.last, ref = lumas.subarray(j * 32400, (j + 1) * 32400)
      const mineBits = bitsOf(luma), refBits = bitsOf(ref)
      for (let i = 0; i < 32400; i++) {
        if (mineBits[i] !== refBits[i]) {
          out.lumaDiffering++
          out.lumaLargest = Math.max(out.lumaLargest, Math.abs(luma[i]! - ref[i]!))
        }
      }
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
        const sc = new Float32Array(await golden(`${base}/scores.f32`, p.offset! * 4, p.offered!.length * 480 * 4))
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
  const base = `cuts/${range}`
  const meta = await goldenJson<{ fulls: number[], units: number[] }>(`${base}/range.json`)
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
    const data = new Uint16Array(await golden(`${base}/full-${n}.u16`, 0, 3 * pixels * 2))
    const want = new Uint16Array(await golden(`${base}/small.u16`, n * SM, SM))
    const words = new Uint16Array(4 * pixels).fill(65535)
    for (let i = 0; i < pixels; i++) for (let c = 0; c < 3; c++) words[4 * i + c] = data[c * pixels + i]!
    const buffer = storage(g.device, words)
    try {
      on.give({ kind: 'rgba16', buffer })
      await on.ops.frame(n)
      smalls.push({ n, ...differing(await on.peek.small(n), want) })
      on.ops.keep([])
    } finally {
      buffer.destroy()
    }
  }
  const units = []
  for (const n of meta.units) {
    on.give({ kind: 'small', data: new Uint16Array(await golden(`${base}/small.u16`, n * SM, SM)) })
    await on.ops.frame(n)
    const two = differing(await on.peek.two(n), new Float32Array(await golden(`${base}/units/two-${n}.f32`, 0, 480 * 4)))
    const zoomed = []
    for (let j = 0; j < 4; j++) zoomed.push(differing(await on.peek.zoomed(n, j), new Float32Array(await golden(`${base}/units/zoomed-${n}-${j}.f32`, 0, LUMA))))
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
  const base = `cuts/scan-${run}`
  const doc = await goldenJson<{ columns: string[], rows: (number | null)[][], frames: number[] }>(`${base}/pairs.json`)
  const again = await goldenJson<{ rows: { n: number, back: number, tells: number, unexplained: number, led: number, lead: Shift | null, x: number, motion: unknown }[] }>(`${base}/rejudged.json`)
  const col = Object.fromEntries(doc.columns.map((c, i) => [c, i]))
  const at = new Map(doc.frames.map((f, i) => [f, i]))
  const g = await gpu(power)
  const on = await cutsOn(g)
  const lumaOf = async (f: number) => Float32Array.from(new Float16Array(await golden(`${base}/lumas.f16`, at.get(f)! * 32400 * 2, 32400 * 2)))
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
  const runs: { way: string, frames: number, wallMs: number, scanGpuMs: number, readerMs: number, cuts: number, verdicts: number, rows: string }[] = []
  const ways = plan.ways ?? ['none', 'serial', 'ahead']
  for (let rep = 0; rep < (plan.reps ?? 2); rep++) {
    for (const way of ways) {
      const scan = await cutScan(g)
      scan.restart(from)
      const held: { n: number, rgba: Uint8Array, kind: Parameters<typeof repairOf>[0] }[] = []
      const rows: Verdict[] = []
      let next = from, reader = 0
      let room: (() => void) | undefined
      const note = (v: Verdict) => {
        rows.push(v)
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
      runs.push({ way, frames: n, wallMs: wall / n, scanGpuMs: gpuMs / n, readerMs: reader / n,
        cuts: rows.filter((x) => x.cut).length, verdicts: rows.length, rows: JSON.stringify(rows) })
      src.close()
      scan.destroy()
    }
  }
  const serial = runs.find((r) => r.way === 'serial')?.rows
  return {
    file: plan.file, from, to, chunk, info: g.info, uncaptured: g.uncaptured,
    runs: runs.map(({ rows, ...r }) => ({ ...r, sameAsSerial: serial === undefined ? null : rows === serial })),
  }
}

// per pair (a, b) of `input` (float32 bits), pinSqrt(a), div(a, b), and div(a, 9) as the pools divide (the literal made a
// value the compiler cannot fold), into `scores`
const ARITH = `
@compute @workgroup_size(64)
fn arith(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (2u * i >= arrayLength(&input)) { return; }
  let a = bitcast<f32>(input[2u * i]);
  let b = bitcast<f32>(input[2u * i + 1u]);
  scores[3u * i] = pinSqrt(a, pr.zero);
  scores[3u * i + 1u] = div(a, b);
  scores[3u * i + 2u] = div(a, 9.0 + pr.zero);
}`

/** the card's pinSqrt and div against the host's correctly rounded ones, on random float32 values */
const cutsArith = async (power: Power, count = 20000) => {
  const g = await gpu(power), { device } = g
  const pipe = await pipeline(device, 'cuts arith', [arithmetic, smallWgsl, ARITH].join('\n'), {}, 'arith')
  let seed = 7
  const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648
  const pairs = new Float32Array(2 * count)
  for (let i = 0; i < count; i++) {
    pairs[2 * i] = Math.fround(rnd() * 10 ** (rnd() * 12 - 8))
    pairs[2 * i + 1] = Math.fround(1 + rnd() * 2700)
  }
  const params = uniform(device, new Uint32Array(32)), input = storage(device, pairs), scores = storage(device, 3 * count * 4)
  const none = undefined
  dispatch(device, pipe, bind(device, pipe, [params, none, none, none, input, none, none, none, none, none, scores]), [Math.ceil(count / 64)])
  const got = new Float32Array(await read(device, scores, 3 * count * 4))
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
  for (const b of [params, input, scores]) b.destroy()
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

/** A made-up converted picture's small frame against the mean of every 4 x 4 codes of a channel, a tie to the even code. */
const cutsSmall = async (power: Power) => {
  const g = await gpu(power)
  const on = await cutsOn(g)
  const picture = Uint16Array.from({ length: 4 * 1080 * 1920 }, (_, i) => Math.imul(i ^ (i >>> 11), 2654435761) >>> 16)
  const buffer = storage(g.device, picture)
  try {
    on.give({ kind: 'rgba16', buffer })
    await on.ops.frame(0)
    const small = await on.peek.small(0)
    let different = 0, ties = 0
    for (let i = 0; i < small.length; i++) {
      const channel = Math.floor(i / (270 * 480)), y = Math.floor(i / 480) % 270, x = i % 480
      let sum = 0
      for (let k = 0; k < 16; k++) sum += picture[4 * ((4 * y + (k >> 2)) * 1920 + 4 * x + (k & 3)) + channel]!
      const low = sum >> 4, over = sum & 15
      if (over === 8) ties++
      if (small[i] !== low + Number(over > 8 || (over === 8 && low % 2 === 1))) different++
    }
    return { different, values: small.length, ties, uncaptured: g.uncaptured }
  } finally {
    buffer.destroy()
    on.destroy()
  }
}

/** Every possible sum of 25 channel codes, alternating even and odd starting columns. */
const cutsThumb = async (power: Power) => {
  const g = await gpu(power)
  const on = await cutsOn(g)
  const small = new Uint16Array(SM / 2)
  const count = 3 * 54 * 96, last = 25 * 65535
  let different = 0, values = 0
  try {
    for (let first = 0; first <= last; first += count) {
      for (let i = 0; i < count; i++) {
        const total = Math.min(last, first + i)
        const at = 5 * (Math.floor(i / 96) * 480 + i % 96)
        for (let j = 0; j < 25; j++) {
          small[at + Math.floor(j / 5) * 480 + j % 5] = Math.min(65535, Math.max(0, total - 65535 * j))
        }
      }
      on.give({ kind: 'small', data: small })
      await on.ops.frame(0)
      const thumb = await on.peek.thumb()
      on.forget()
      for (let i = 0; i < count && first + i <= last; i++) {
        const f = Math.fround
        const code = f(f(f((first + i) / 5) / 5) / 257)
        if (thumb[i] !== Math.round(code) || code % 1 === 0.5) different++
        values++
      }
    }
    return { different, values, uncaptured: g.uncaptured }
  } finally {
    on.destroy()
  }
}

// The previous layout pass can return a subnormal for zero on some adapters.
const emptyLayout = async (device: GPUDevice) => {
  const probe = `
@compute @workgroup_size(1)
fn emptyLayout() {
  var sum = 0.0;
  for (var i = 0u; i < 108u; i++) { sum += thumb[i]; }
  scores[0] = div(div(sum, 9.0 + pr.zero), 12.0 + pr.zero);
}`
  const pipe = await pipeline(device, 'empty layout', [arithmetic, smallWgsl, probe].join('\n'), {}, 'emptyLayout')
  const inputs: GPUBuffer[] = []
  inputs[0] = uniform(device, new Uint32Array(32))
  inputs[6] = storage(device, 108 * 4)
  inputs[10] = storage(device, 4)
  try {
    dispatch(device, pipe, bind(device, pipe, inputs), [1])
    return new Uint32Array(await read(device, inputs[10], 4))[0]!
  } finally {
    inputs.forEach((b) => b.destroy())
  }
}

/** Every attainable layout sum, including both sides of the 12-code comparison. */
const cutsLayout = async (power: Power) => {
  const g = await gpu(power)
  const on = await cutsOn(g)
  const small = new Uint16Array(SM / 2)
  const limit = 108 * 255
  const cells = new Float32Array(limit + 1)
  const f = Math.fround
  const want = (sum: number) => f(f(sum / 9) / 12)
  let different = 0, decisions = 0
  try {
    for (let first = 0; first <= limit; first += 144) {
      for (let i = 0; i < 144; i++) {
        const sum = Math.min(limit, first + i)
        const low = Math.floor(sum / 108) * 257
        const at = Math.floor(i / 8) * 45 * 480 + i % 8 * 60
        for (let r = 0; r < 45; r++) {
          const start = at + r * 480
          const high = Math.min(12, Math.max(0, sum % 108 - Math.floor(r / 5) * 12)) * 5
          small.fill(low + 257, start, start + high)
          small.fill(low, start + high, start + 60)
        }
      }
      on.give({ kind: 'small', data: small })
      await on.ops.frame(0)
      cells.set(on.peek.cells(0).subarray(0, cells.length - first), first)
      on.forget()
    }
    const zero = await emptyLayout(g.device)
    if (bitsOf(cells)[0] !== zero || !(Math.abs(cells[0]!) < 2 ** -126)) different++
    for (let i = 0; i <= limit; i++) {
      if (i > 0 && cells[i] !== want(i)) different++
      const j = i + 108 * REF.CODES
      if (j <= limit && (f(cells[j]! - cells[i]!) <= REF.CODES) !== (f(want(j) - want(i)) <= REF.CODES)) decisions++
    }
    return { values: cells.length, different, decisions, uncaptured: g.uncaptured }
  } finally {
    on.destroy()
  }
}

/** The peaks kernel on drawn surfaces of few heights, so that many points of a window are equal, against the rule made
 * here: the points no point of their 5 x 5 inside the map exceeds, the three highest, of equal heights the first; then
 * the higher first, of equal heights the last, those within FAR, and the points of each one's wrapped 5 x 5 at TOP of it. */
const cutsDrawn = async (power: Power, seeds: number[]) => {
  const g = await gpu(power)
  const on = await cutsOn(g)
  const fold = (v: number, n: number) => (v + (n >> 1)) % n - (n >> 1)
  const around = [-2, -1, 0, 1, 2].flatMap((dy) => [-2, -1, 0, 1, 2].map((dx) => [dy, dx] as const))
  const out = { different: [] as unknown[], found: 0, edges: 0, equal: 0, uncaptured: g.uncaptured }
  for (const seed of seeds) {
    let state = seed
    const next = () => (state = (state * 1103515245 + 12345) % 2147483648) / 2147483648
    const r = Float32Array.from({ length: LH * LW }, (_, i) => {
      const near = Math.max(Math.abs(fold(Math.floor(i / LW), LH)), Math.abs(fold(i % LW, LW))) <= REF.FAR
      return Math.floor(next() ** 6 * 24) / (near ? 32 : 32 + seed % 3)
    })
    const at = (y: number, x: number) => r[y * LW + x]!
    const tops = [...r.keys()].filter((i) => around.every(([dy, dx]) => {
      const y = Math.floor(i / LW) + dy, x = i % LW + dx
      return y < 0 || y >= LH || x < 0 || x >= LW || at(y, x) <= r[i]!
    }))
    const best = tops.sort((a, b) => r[b]! - r[a]! || a - b).slice(0, 3).sort((a, b) => r[b]! - r[a]! || b - a)
    if (r[best[0]!] === r[best[1]!]) out.equal++
    const want = { peaks: [] as Shift[], tops: [] as Shift[] }
    for (const i of best) {
      const row = Math.floor(i / LW), col = i % LW, y = fold(row, LH), x = fold(col, LW)
      if (Math.max(Math.abs(y), Math.abs(x)) > REF.FAR) continue
      want.peaks.push([y, x])
      if (row === 0 || row === LH - 1 || col === 0 || col === LW - 1) out.edges++
      const least = Math.fround(Math.fround(REF.TOP) * r[i]!)
      for (const [dy, dx] of around) if (at((row + dy + LH) % LH, (col + dx + LW) % LW) >= least) want.tops.push([y + dy, x + dx])
    }
    out.found += want.peaks.length
    const { peaks, tops: windows } = await on.peek.offer(r)
    if (JSON.stringify({ peaks, tops: windows }) !== JSON.stringify(want)) out.different.push({ seed, peaks, want: want.peaks })
  }
  on.destroy()
  return out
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

const cutsClose = async (when: 'complete' | 'early idle' | 'late idle') => {
  const g = await open('default')
  const scan = await cutScan({ ...g, timestamps: false })
  try {
    scan.restart(12)
    const data = new Uint16Array(3 * 270 * 480)
    const pushed = Array.from({ length: 5 }, () => scan.push({ kind: 'small', data }))
    const pending = Promise.allSettled(pushed)
    const idle = when === 'early idle' ? scan.idle() : undefined
    if (when !== 'complete') g.device.destroy()
    const results = await pending
    // Let the browser report rejections before the late idle observer attaches.
    await new Promise(resolve => setTimeout(resolve, 50))
    await (idle ?? scan.idle())
    return {
      waiting: scan.waiting(), submits: scan.stats.submits,
      frames: results.map(r => r.status === 'fulfilled' ? r.value.n : null),
      errors: g.uncaptured.filter(s => !s.startsWith('device lost: destroyed')),
    }
  } finally {
    scan.destroy()
    g.device.destroy()
  }
}

const entries = { cutsArith, cutsLuma, cutsSmall, cutsThumb, cutsLayout, cutsDrawn, cutsOffer, cutsBeside, cutsGolden, cutsUnits, cutsStored, cutsClose }

declare global {
  interface Window {
    cuts: typeof entries
  }
}
window.cuts = entries
