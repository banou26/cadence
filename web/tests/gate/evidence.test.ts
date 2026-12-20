import type { Matrix } from '../../src/record/track.ts'

import { readFileSync } from 'node:fs'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

import { NO_GRID, NO_NOISE, orderOn } from '../../src/gate/evidence.ts'
import { gateOn } from '../../src/gate/card.ts'
import { GRID, rankOf } from '../../src/gate/order.ts'
import { engine } from '../../src/render/index.ts'
import { units16 } from '../../src/source/host.ts'
import type { Packer } from '../../src/gate/submits.ts'

import { AIM, packerFor } from '../../src/gate/submits.ts'
import { recorder } from '../render/recorder.ts'

// (speed-ev) The order's evidence on a made-up card that records every call (tests/render/recorder.ts). The records in
// ./calls/evidence-*.txt follow 4daadee with updated shader hashes (149b4cb, and pin1 steps 2, 3, 5, 5b and 5c for arithmetic.wgsl; evidence-fast-step.txt with its src/gate/evidence.ts on
// the clock of steps, after the review of 44821cc), before the evidence's bands were packed into submits: a card
// that may not pack (slow, or without timestamps) makes them again call for call; a fast card makes the same passes
// with the same parameters in the same order, the same reads after them, in fewer submits. What the card computes from
// them is held by tests/gate/order.gpu.test.ts and tests/analyse/shadow.gpu.test.ts.

// ns a workgroup: the fast card's units take 0.1 to 0.3 ms (the 5090's), the slow card's 150 times that (the
// integrated GPU's 10 to 40 ms: a unit over the aim of 30 ms is cut in bands)
const FAST: Record<string, number> = { warpRows: 25, warpColumns: 20, noiseDiff: 15, rowCounts: 5, rowScan: 5, scanRows: 5, listRows: 5, lightDiff: 30, cellMedians: 40, pairBits: 30, frontCounts: 15 }
const rateOf = (scale: number) => (label: string) => scale * FAST[label.replace('evidence ', '')]!
const table = new Float32Array(65536)
const t = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const zoom = (s: number): Matrix => [s, 0, 3, 0, s, -2, 0, 0, 1]
// the stats the records hold, in their order
const STATS = ['reads', 'submits', 'paced', 'waitMs', 'readBytes', 'timed', 'longestGpu', 'gpuMs', 'longestOf'] as const

afterEach(() => { vi.restoreAllMocks() })

it('specializes both motion and hold checks only for an exactly scalable colour table', async () => {
  const { g, calls } = recorder()
  const values = units16().slice()
  const inspect = async (expected: number) => {
    const start = calls.length
    const order = await orderOn(g, values)
    const render = await engine(g, 'reference', values)
    const gate = await gateOn(g, render, { drags: false })
    const pipes = calls.slice(start).filter((s) => s.startsWith('createComputePipelineAsync '))
    for (const name of ['evidence warpRows', 'evidence pairBits', 'holds warpRows', 'holds holdsLight']) {
      const line = pipes.find((s) => s.includes(` ${name} `))
      expect(line, name).toBeDefined()
      expect(JSON.parse(line!.slice(line!.indexOf('{'))).UNIT16 ?? 0).toBe(expected)
    }
    gate.destroy()
    render.destroy()
    order.destroy()
  }
  await inspect(Math.fround(1 / 65535))
  values[65535] = 0.99
  await inspect(0)
})

describe('the exact RGB noise selection', () => {
  it('the integer shader rank agrees at every possible sample count', () => {
    for (let n = 1; n <= Math.ceil(1920 * 1080 / 7); n++) {
      if (Math.floor(3 * n / 10) + 1 !== rankOf(n)) throw new Error(`rank differs at ${n}`)
    }
  })

  const pixels = [1, 7, 8, 63, 64, 70, 71, 1920 * 1080]
  const complete = 4 << 24
  const runNoise = async (change?: (words: Uint32Array) => void, timestamps = false) => {
    const r = recorder({ timestamps, rate: () => 1 })
    const create = r.device.createBuffer
    r.device.createBuffer = (d) => {
      const b = create(d)
      if (d.size === pixels.length * 16 && (d.usage & GPUBufferUsage.STORAGE)) {
        const words = new Uint32Array((b as unknown as GPUBuffer).getMappedRange())
        pixels.forEach((inside, i) => words.set([0x3bc00000, 0, 1, complete + inside], i * 4))
        change?.(words)
      }
      return b
    }
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table, { pace: () => undefined })
    try {
      const result = await card.noise(() => frame, pixels.map((_, i) => i), pixels.map(() => t(0, 0)))
      return { ...result, stats: card.stats, calls: r.calls }
    } finally {
      card.destroy()
      frame.destroy()
    }
  }

  it.for([false, true])('reads one checked 16-byte result per pair with timestamps %s', async (timestamps) => {
    const { lows, tau, stats, calls } = await runNoise(undefined, timestamps)
    expect(lows).toEqual(pixels.map((inside) => {
      const count = Math.ceil(inside / 7)
      return { inside, count, k: rankOf(count), low: 0.005859375 }
    }))
    expect(tau).toBe(3.6 * 0.005859375)
    expect(stats.reads).toBe(1)
    expect(stats.paced).toBe(stats.submits)
    expect(stats.readBytes).toBe(128 + (timestamps ? 16 * stats.bands : 0))
    expect(calls.filter((line) => line.trim() === 'dispatchWorkgroups 64 8')).toHaveLength(4)
    expect(calls.filter((line) => line.trim() === 'dispatchWorkgroups 8')).toHaveLength(5)
  })

  it.for([
    ['empty', 3, complete], ['oversized', 3, complete + 1920 * 1080 + 1], ['unfinished', 3, (3 << 24) + 70],
    ['missing bin', 2, 0], ['too many values', 2, 11], ['rank outside bin', 1, 1],
    ['infinite', 0, 0x7f800000], ['NaN', 0, 0x7fc00000], ['negative', 0, 0xbf800000], ['sign bit', 0, 0x80000000],
  ] as const)('rejects a single %s result', async ([, j, value]) => {
    await expect(runNoise((w) => { w[5 * 4 + j] = value })).rejects.toBe(NO_NOISE)
  })

  it('allows an entire list of ties only when the residual rank is exact', async () => {
    const ties = (rank: number) => runNoise((w) => w.set([0, rank, 10], 5 * 4))
    expect((await ties(3)).lows[5]).toEqual({ inside: 70, count: 10, k: 4, low: 0 })
    await expect(ties(2)).rejects.toBe(NO_NOISE)
    await expect(ties(4)).rejects.toBe(NO_NOISE)
  })

  it('rejects inconsistent pair counts and releases all scratch buffers when interrupted', async () => {
    const r = recorder()
    const stop = new Error('stopped')
    const card = await orderOn(r.g, table, { pace: () => { throw stop } })
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    try {
      await expect(card.noise(() => frame, [], [])).rejects.toBe(NO_NOISE)
      await expect(card.noise(() => frame, [0], [])).rejects.toBe(NO_NOISE)
      const steps = Array.from({ length: 17 }, () => t(0, 0))
      await expect(card.noise(() => frame, steps.map(() => 0), steps)).rejects.toBe(NO_NOISE)
      await expect(card.noise(() => frame, [0], [t(0, 0)])).rejects.toBe(stop)
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

describe('lighting on the device', () => {
  const runGrid = async (readGrids = false, change?: (words: Uint32Array) => void, back = t(1, 0), front = t(0, 0), centres = [1, 3]) => {
    const r = recorder()
    const create = r.device.createBuffer
    r.device.createBuffer = (d) => {
      const b = create(d)
      if (d.size === 224 && (d.usage & GPUBufferUsage.STORAGE)) {
        // WebKit reports a size of zero after the readback releases its inputs.
        const destroy = b.destroy
        b.destroy = () => { destroy(); Object.assign(b, { size: 0 }) }
        const words = new Uint32Array((b as unknown as GPUBuffer).getMappedRange())
        for (let s = 0; s < 4; s++) words.set([s, s, s, 3], 8 + s * 4)
        change?.(words)
      }
      return b
    }
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table, { readGrids })
    try {
      const samples = centres.map((n) => ({ n, step: () => front, moving: false }))
      const result = await card.fronts(() => frame, samples, () => back, 0.02)
      return { result, stats: card.stats, calls: r.calls }
    } finally {
      card.destroy()
      frame.destroy()
      expect(r.made.filter((b) => !b.destroyed)).toEqual([])
    }
  }

  it('shares both lead warps at a repeated centre and keeps each front independent', async () => {
    const callCounts = async (centres: number[]) => {
      const { calls } = await runGrid(false, undefined, t(0.25, 0), t(0, 0.5), centres)
      return ['warpRows', 'warpColumns', 'lightDiff', 'pairBits'].map((name) => {
        const id = calls.find((s) => s.startsWith('createComputePipelineAsync ') && s.includes(` evidence ${name} `))!.split(' ')[1]
        return calls.filter((s) => s.trim() === `setPipeline ${id}`).length
      })
    }
    const separate = await callCounts([1, 3])
    const shared = await callCounts([1, 1])
    // The second track still needs both front warps, lighting and comparisons.
    expect(separate.map((n, i) => n - shared[i]!)).toEqual([2, 2, 0, 0])
  })

  it.for([
    { back: t(3, -2), front: t(0, 0), rows: false, columns: false },
    { back: t(0, 0), front: t(-2, 1 + 1e-8), rows: false, columns: false },
    { back: t(0.25, 0), front: t(0, 0), rows: true, columns: true },
    { back: t(0, 0), front: t(0, -0.5), rows: true, columns: true },
    { back: zoom(1.01), front: t(2, 0), rows: true, columns: false },
  ])('only interpolates the lighting samples that need a warp (%j)', async ({ back, front, rows, columns }) => {
    const { stats } = await runGrid(false, undefined, back, front)
    expect(stats.longestOf.warpRows !== undefined).toBe(rows)
    expect(stats.longestOf.warpColumns !== undefined).toBe(columns)
    expect(stats.longestOf.lightDiff).toBeDefined()
    expect(stats.longestOf.pairBits).toBeDefined()
  })

  it.for([false, true])('one readback and no grid upload, diagnostic grids %s', async (diagnostics) => {
    const { result, stats, calls } = await runGrid(diagnostics)
    expect(stats.reads).toBe(1)
    expect(stats.readBytes).toBe(224 + (diagnostics ? 4 * GRID * 4 : 0))
    expect(result.map((r) => r.grids?.length ?? 0)).toEqual(diagnostics ? [2 * GRID, 2 * GRID] : [0, 0])
    expect(calls.filter((s) => s.trim() === 'dispatchWorkgroups 3 4')).toHaveLength(1)
    expect(calls.some((s) => s.startsWith('writeBuffer ') && s.includes(` 0 ${4 * GRID * 4} `))).toBe(false)
  })

  it.for([[3, 2], [3, 0], [2, 1], [1, 0]])('refuses an incomplete grid report %j', async ([k, n]) => {
    await expect(runGrid(false, (w) => { w[20 + k!] = n! })).rejects.toBe(NO_GRID)
  })
  it('refuses equal invalid channel counts', async () => {
    await expect(runGrid(false, (w) => { w.fill(1920 * 1080 + 1, 20, 23) })).rejects.toBe(NO_GRID)
  })

  it.for([true, false])('releases the plan and cells if the first submission is interrupted, host grid %s', async (hostGrid) => {
    const r = recorder()
    const stop = new Error('seek')
    const card = await orderOn(r.g, table, { hostGrid, pace: () => { throw stop } })
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    try {
      const samples = [{ n: 1, step: () => t(0, 0), moving: false }]
      await expect(card.fronts(() => frame, samples, () => t(1, 0), 0.02)).rejects.toBe(stop)
    } finally {
      frame.destroy()
      card.destroy()
    }
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

/** Shots as the shadow runs them on one card (its `perRow` kept across them, and `packer`, a new one by default; false:
 * each shot its own, as the harness's golden cases run): tau's
 * eight pairs (one step a zoom), then the fronts of `tracks` other tracks of three sampled frames each (the second a
 * zoom). A line `# shot k` before each. */
const run = async (card: { scale: number, timestamps: boolean, gap?: number, step?: number }, shots: number[], packer: Packer | false = packerFor()) => {
  const r = recorder({ rate: rateOf(card.scale), timestamps: card.timestamps, gap: card.gap, step: card.step })
  const create = r.device.createBuffer
  r.device.createBuffer = (d) => {
    const b = create(d)
    if (d.size === (2 * 1080 * 17 + 16) * 4 && (d.usage & GPUBufferUsage.STORAGE)) {
      const rows = new Uint32Array((b as unknown as GPUBuffer).getMappedRange())
      rows.fill(1, rows.length - 16)
      expect(r.calls.pop()).toMatch(/^getMappedRange #/)
    }
    return b
  }
  vi.spyOn(performance, 'now').mockImplementation(r.now)
  const frames = Array.from({ length: 40 }, () => r.device.createBuffer({ size: 16, usage: 128 }) as unknown as GPUBuffer)
  const frame = (q: number) => frames[q]!
  const pace = () => { r.calls.push('pace'); return undefined }
  const perRow: Record<string, number> = {}
  const stats: Awaited<ReturnType<typeof orderOn>>['stats'][] = []
  for (const [k, others] of shots.entries()) {
    r.calls.push(`# shot ${k}`)
    const o = await orderOn(r.g, table, { tab: true, pace, perRow, hostNoise: true, hostGrid: true, ...(packer && { packer }) })
    const pairs = [1, 4, 7, 10, 13, 16, 19, 22]
    await o.noise(frame, pairs, pairs.map((n) => (n === 13 ? zoom(1.01) : t(0.25 + n / 100, -0.5))))
    for (let i = 0; i < others; i++) {
      const picks = [3, 11, 19].map((n) => n + i)
      const step = (n: number, m: number) => i === 1 ? zoom(1 + (m - n) / 100) : t(0, (m - n) * 0.25)
      await o.fronts(frame, picks.map((n) => ({ n, step, moving: i > 0 })), (n, m) => t((m - n) * 0.5, 0), 0.02)
    }
    r.calls.push(`# stats ${JSON.stringify(Object.fromEntries(STATS.map((k) => [k, o.stats[k]])))}`)
    stats.push(structuredClone(o.stats))
    o.destroy()
  }
  return { calls: r.calls, stats }
}

const CARDS = {
  fast: { scale: 1, timestamps: true },
  slow: { scale: 150, timestamps: true },
  'no-stamps': { scale: 1, timestamps: false },
  // the fast card's stamps in steps of 65,536 ns, as Chrome gives them without --enable-webgpu-developer-features: a
  // first band of 64 rows (0.012 ms) reads 0 or one step
  'fast-step': { scale: 1, timestamps: true, step: 65536 },
} as const
// a cold first shot with one other track, then warm shots with none, one and three
const SHOTS = [1, 0, 1, 3]
// The recordings predate shared modules. Fold only repeated compilations with the same source hash
// in the recorded trace. Keep every pipeline and compare the new device's calls unchanged.
const before = (name: keyof typeof CARDS) => {
  const lines = readFileSync(new URL(`./calls/evidence-${name}.txt`, import.meta.url), 'utf8').trimEnd().split('\n')
  const modules = new Map<string, string>(), ids = new Map<string, string>()
  const calls: string[] = []
  let next = 1
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!
    const m = /^createShaderModule (#\d+) .+ ([0-9a-f]{8})$/.exec(line)
    if (m) {
      const id = m[1]!, hash = m[2]!
      const first = modules.get(hash)
      if (first) {
        expect(lines[++i]).toBe(`getCompilationInfo ${id}`)
        ids.set(id, first)
        continue
      }
      modules.set(hash, `#${next}`)
    }
    calls.push(line.replace(/#\d+/g, (id) => ids.get(id) ?? ids.set(id, `#${next++}`).get(id)!))
  }
  return calls
}

/** The calls that make the card's work and the reads, with nothing of how they are submitted, waited on or timed:
 * every object renamed by its first appearance here. Out: encoders and submits, the pace, waits and maps, the query
 * sets, and every buffer made to map or resolve (stagings and stamps) with their copies and destroys. In: the pipelines,
 * every buffer the passes or the reads use (its size, usage and bytes written), every bind group, every pass's
 * pipeline, bind group and dispatch in order, and each read's copy (its buffer and bytes, wherever it lands). */
const work = (calls: string[]) => {
  const out: string[] = []
  const hidden = new Set<string>()
  const names = new Map<string, string>()
  const name = (line: string) => line.replace(/#\d+/g, (id) => names.get(id) ?? names.set(id, `#${names.size + 1}`).get(id)!)
  for (const line of calls) {
    const head = line.trim().split(' ')[0]!
    const id = /#\d+/.exec(line)?.[0]
    if (['pace', 'submit', 'onSubmittedWorkDone', 'mapAsync', 'getMappedRange', 'unmap', 'resolveQuerySet', 'createCommandEncoder', 'finish'].includes(head) || line.startsWith('# stats')) continue
    if (head === 'createQuerySet' || (head === 'createBuffer' && Number(line.split(' ').at(-1)) & (1 | 512))) { hidden.add(id!); continue }
    if (head === 'destroy' && hidden.has(id!)) continue
    if (head === 'copyBufferToBuffer') {
      const [, src, , , , , size] = line.split(' ')
      if (!hidden.has(src!)) out.push(name(`copy ${src} ${size}`))
      continue
    }
    out.push(head === 'beginComputePass' ? 'pass' : name(line))
  }
  return out
}
const shotsOf = (calls: string[]) => {
  const out: string[][] = []
  for (const line of calls) { if (line.startsWith('# shot')) out.push([]); else out.at(-1)?.push(line) }
  return out
}
const count = (lines: string[], head: string) => lines.filter((l) => l.startsWith(head)).length

describe('the evidence\'s calls', () => {
  it.for(['slow', 'no-stamps'] as const)('a %s card: 4daadee\'s, call for call', async (name) => {
    const { calls } = await run(CARDS[name], SHOTS)
    expect(calls).toEqual(before(name))
    // and with a packer of its own each shot (as the harness's golden cases run)
    expect((await run(CARDS[name], SHOTS, false)).calls).toEqual(before(name))
    // without timestamps, even a packer a fast card's shots grew packs nothing: a wall from submit to work done would
    // time the pack, not its bands
    if (name === 'no-stamps') {
      const grown = packerFor()
      await run(CARDS.fast, SHOTS, grown)
      expect(grown.room()).toBeGreaterThan(1)
      expect((await run(CARDS[name], SHOTS, grown)).calls).toEqual(before(name))
    }
  })

  it.for([['fast', true], ['fast', false], ['fast-step', true], ['fast-step', false]] as const)('a %s card (its packer carried: %s): 4daadee\'s passes, parameters and reads, in that order', async ([name, carried]) => {
    const { calls } = await run(CARDS[name], SHOTS, carried && packerFor())
    expect(calls).not.toEqual(before(name))
    const want = work(before(name))
    expect(want.length).toBeGreaterThan(3000)
    expect(work(calls)).toEqual(want)
  })

  it('every submit paced and awaited by one map on a fast card once it packs: a shot with shares 1 + 2 T', async () => {
    const { calls } = await run(CARDS.fast, SHOTS)
    const after = shotsOf(calls), was = shotsOf(before('fast'))
    // 4daadee: every band its own submit and every call's reads one more (31 + 1 for tau, 47 + 1 + 9 + 1 or 41 + 1 + 9 +
    // 1 a track); now the cold shot's first bands go alone, then each call is one submit
    expect(was.map((s) => count(s, 'submit'))).toEqual([86, 32, 79, 167])
    // (the review of 44821cc) a kind packs once a unit of it has run whole: the cold shot's first unit of each kind alone
    expect(after.map((s) => count(s, 'submit'))).toEqual([27, 1, 3, 7])
    for (const s of after.slice(1)) {
      expect(count(s, 'onSubmittedWorkDone')).toBe(0)
      expect(count(s, 'mapAsync')).toBe(count(s, 'submit'))
    }
    // a pace before every submit, on every card
    for (const c of [calls, before('slow'), before('no-stamps')]) {
      const heads = c.filter((l) => l === 'pace' || l.startsWith('submit')).map((l) => l.split(' ')[0])
      expect(heads.join(' ')).toBe('pace submit '.repeat(heads.length / 2).trim())
    }
  })

  it('on Chrome\'s clock of steps too: 1 + 2 T once warm, where a first band read as one step had stopped the packing', async () => {
    const p = packerFor()
    const { calls } = await run(CARDS['fast-step'], SHOTS, p)
    // 4daadee: 103, 32, 79, 167; the packing reading a band of 64 rows read as one step as its unit's 1.1 ms: 100, 31, 76,
    // 160
    expect(shotsOf(before('fast-step')).map((s) => count(s, 'submit'))).toEqual([103, 32, 79, 167])
    expect(shotsOf(calls).map((s) => count(s, 'submit')).slice(1)).toEqual([1, 3, 7])
    expect(p.room()).toBeGreaterThan(10)
    // each 1080-row kind's unit as at most 0.4 ms (the 5090's 0.1 to 0.3, a step a band more)
    for (const k of ['warpRows', 'warpColumns', 'noiseDiff', 'lightDiff', 'pairBits', 'frontCounts']) expect(1080 * p.units[k]!.per).toBeLessThan(0.4)
  })

  it('the stats of a packed shot', async () => {
    const { stats } = await run(CARDS.fast, SHOTS)
    const s = stats[2]!
    // one track: tau's call, the fronts' two; 31 + 36 + 9 bands, each its own pass and two stamps
    expect({ submits: s.submits, paced: s.paced, reads: s.reads, timed: s.timed, bands: s.bands, over: s.over }).toEqual({ submits: 3, paced: 3, reads: 3, timed: 3, bands: 76, over: 0 })
    const reads = (2 * 1080 * 16 + 2 * 1080 + 16) * 4 + 8 * Math.ceil((1920 * 1080) / 7) * 4 + 6 * 3 * 48 * 27 * 2 * 4 + 3 * 16 * 4
    expect(s.readBytes).toBe(16 * 76 + reads)
    // the made-up card's clock runs only in passes: a submit's card time is its bands', and its wall too
    expect(s.gpuMs).toBeCloseTo(stats[2]!.waitMs, 9)
    expect(s.longestGpu).toBeLessThanOrEqual(AIM)
    expect(s.longestGpu).toBeGreaterThan(Math.max(...Object.values(s.longestOf)))
    expect(Object.keys(s.longestOf).sort()).toEqual(['cellMedians', 'frontCounts', 'lightDiff', 'noiseDiff', 'pairBits', 'scan', 'warpColumns', 'warpRows'])
    expect(s.longestOf.warpRows).toBeCloseTo(0.204, 9)
    // its ms a row: the kind's slowest band's, as before (the cold shot's band of rows 64 to 1,079)
    expect(s.perRow.warpRows).toBeCloseTo(0.192 / 1016, 12)
  })

  it('a pack\'s card time runs from its first pass to its last: the time between them counted, and a pack over its estimate', async () => {
    // 1 ms between two passes: about five bands (a pack is estimated a step over its bands' readings, and kept to within
    // 1.5 times and 1 ms)
    const { stats } = await run({ ...CARDS.fast, gap: 1_000_000 }, SHOTS)
    const s = stats[2]!
    const bands = Object.values(s.longestOf)
    expect(s.over).toBeGreaterThan(0)
    // a pack of n bands holds n - 1 gaps
    expect(s.gpuMs).toBeGreaterThan((s.bands - s.timed) * 1)
    expect(s.longestGpu).toBeGreaterThan(2 * Math.max(...bands))
    expect(s.submits).toBeGreaterThan(3)
    expect(stats.map((x) => x.long)).toEqual([0, 0, 0, 0])
  })

  it('a pack over twice the aim is counted, and the card packs no more: 4daadee\'s submits', async () => {
    // 70 ms between two passes (the player's frames drawn inside a pack)
    const { calls, stats } = await run({ ...CARDS.fast, gap: 70_000_000 }, SHOTS)
    expect(stats[0]!.long).toBe(1)
    expect(stats.slice(1).map((x) => x.long)).toEqual([0, 0, 0])
    expect(shotsOf(calls).slice(1).map((s) => count(s, 'submit'))).toEqual([32, 79, 167])
    expect(shotsOf(calls).slice(1).map((s) => count(s, 'onSubmittedWorkDone'))).toEqual([31, 76, 160])
  })
})
