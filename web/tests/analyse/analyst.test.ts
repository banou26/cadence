import type { Shot } from '../../src/record/index.ts'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'

import { analyst, BUDGET, releasePastLimit } from '../../src/analyse/analyst.ts'
import { nativeRecord } from '../../src/analyse/measured.ts'
import { outputsIn, parse, stringify } from '../../src/record/index.ts'
import { playOf, START } from '../../src/play/setting.ts'
import { instantsOf, stepOf } from '../../src/record/timeline.ts'

// The analyst's memory rules with the shadow on (wire3's repairs of cut 2), under Node: the analyst itself, its GPU work
// made up. The frame source hands on each frame (its RGBA "on the card", then its half luma), the cut scan finds the
// cuts it is told, the scout sends every shot on, and the shadow makes a float32 luma per frame and links a shot from
// the kept luma when every frame of it has one, else reads it again (its own half and float32 luma, held while it links).
// Every buffer is counted alive until let go: a kept frame the shadow uses after the analyst let it go is an error; the
// float32 frames alive (kept and a second read's own) and the half ones are counted together too (`float32`, `half`).
// The numbers the rules hold are written out (240, not F32_KEPT): a test that read the constant would follow it.

type Buf = { tag: string, frame: number, live: boolean, destroy: () => void }
type Ask = { span: Pick<Shot, 'first' | 'outputs' | 'frames'>, instants: readonly number[], inTime: (k: { count: number, moving: number, proofs: number }) => boolean, due: () => boolean, room: (frames: number) => () => void }
type Judged = {
  a: number, b: number, wanted: () => boolean, live: number, kept: number, read2: number, made: number
  /** (step 8b) the gate's ask, and at its room: the shot's own half luma alive, the float32 frames alive and the
   * highest of them */
  ask?: Ask, atRoom?: { f16: number, f32: number, highest: number }
}
/** (step 8b) A made-up gate: the room it asks, how it ends, what it does while it runs */
type Gate = {
  entry?: Shot
  native?: boolean
  frames: number, end?: string, during?: (j: Judged) => Promise<void>, throws?: boolean, only?: number
  /** (the review of 8b) its cost (`wallMs` 'measured': the ms its `during` took; by default 1 ms), the outputs it held */
  cost?: { wallMs: number | 'measured', frames?: number }, held?: number
}

const w = vi.hoisted(() => {
  const world = {
    cuts: new Set<number>(),
    count: 0,
    all: [] as Buf[],
    live: {} as Record<string, number>,
    peak: {} as Record<string, number>,
    made: {} as Record<string, number>,
    errors: [] as string[],
    // the last frame the first read handed on, and the frame whose RGBA is on the card
    readTo: -1,
    onCard: -1,
    judged: [] as Judged[],
    // a range of the first read held before its first frame (a test's hold on the reads, kept out of the gate's)
    reading: undefined as ((first: number) => Promise<void>) | undefined,
    beforeScout: undefined as ((a: number) => Promise<void>) | undefined,
    // the scan's answer on a frame held (its verdicts come late: the frames read meanwhile are in no shot yet)
    answer: undefined as ((n: number) => Promise<void>) | undefined,
    // a frame of the first read held before it is read
    frame: undefined as ((n: number) => Promise<void>) | undefined,
    during: undefined as ((j: Judged) => Promise<void>) | undefined,
    stopping: false,
    shadowFails: false,
    gate: undefined as Gate | undefined,
    // the room of the gate running now (0: none): a float32 frame made past 240 less it is an error
    inGate: 0,
    // the second read of an attempt (the analyst's `againSrc`): its ranges
    again: [] as [number, number][],
    card: {},
    scanned: undefined as [number, string, number | undefined][] | undefined,
    buffer: (tag: string, frame: number): Buf => {
      const keys = [tag, ...(tag.endsWith('f32') ? ['float32'] : tag.endsWith('f16') ? ['half'] : [])]
      for (const k of keys) {
        world.live[k] = (world.live[k] ?? 0) + 1
        world.peak[k] = Math.max(world.peak[k] ?? 0, world.live[k]!)
      }
      world.made[tag] = (world.made[tag] ?? 0) + 1
      if (world.inGate && keys.includes('float32') && world.live.float32! + world.inGate > 240) world.errors.push(`${tag} of frame ${frame} made with ${world.live.float32} alive beside a gate's room of ${world.inGate}`)
      const b: Buf = {
        tag, frame, live: true,
        destroy: () => {
          if (!b.live) return void world.errors.push(`${tag} of frame ${frame} let go twice`)
          b.live = false
          for (const k of keys) world.live[k]!--
        },
      }
      world.all.push(b)
      return b
    },
  }
  return world
})

vi.mock('../../src/device.ts', () => ({
  open: async () => ({ device: { destroy: () => undefined }, info: {}, power: 'default', timestamps: false, uncaptured: [] }),
  storage: () => w.buffer('retry', -1),
}))
vi.mock('../../src/analyse/probe.ts', () => ({ PROBE: 12, probeShot: () => Array.from({ length: 12 }, (_, k) => w.buffer('probe', k)) }))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: async (_g: unknown, plain?: boolean) => ({ exact: !plain, ran: true, off: [], ms: 1 }) }))
vi.mock('../../src/play/mkv.ts', async (original) => ({
  ...await original<typeof import('../../src/play/mkv.ts')>(),
  feedOfMkv: async () => ({ units: Array.from({ length: w.count }), config: { codec: 'avc1.640028' }, index: {} }),
}))
vi.mock('../../src/scout/index.ts', () => ({
  scout: async () => ({
    run: async (luma: Buf[]) => {
      if (luma[0]?.tag === 'f16') await w.beforeScout?.(luma[0].frame)
      return { verdict: 'goes on', pairs: [{ candidates: [] }], noise: { tau: 0.01, stepped: false }, stride: 1, cells: [], ms: { gpu: {}, wall: 1 }, longestSubmit: 0, longestGpu: 0 }
    },
  }),
}))
// as src/analyse/cuts-gpu.ts: frames in order from the last restart, answered in order, AHEAD at most unanswered
vi.mock('../../src/analyse/cuts-gpu.ts', () => ({
  AHEAD: 6,
  cutScan: async (_g: unknown, _debug: boolean, hold?: () => Promise<void> | undefined) => {
    let first = 0, given = 0, waiting = 0
    let chain: Promise<unknown> = Promise.resolve()
    return {
      restart: (at: number) => {
        if (waiting) throw new Error('restarted with frames not answered')
        first = at
        given = 0
      },
      push: (input: { kind: string, buffer?: Buf }) => {
        if (waiting >= 6) throw new Error('more than AHEAD frames given')
        const k = given++, n = first + k
        w.scanned?.push([n, input.kind, input.buffer?.frame])
        waiting++
        const judged = chain.then(async () => {
          if (w.answer) await w.answer(n)
          const h = hold?.()
          if (h) await h
          const cut = k === 0 || w.cuts.has(n)
          return { n, cut, found: cut && k > 0, pair: null, rich: 0 }
        })
        chain = judged.finally(() => { waiting-- })
        return judged
      },
      idle: async () => { await chain.catch(() => undefined) },
      waiting: () => waiting,
      stats: { frames: 0, submits: 0, reads: 0, gpu: {}, wall: { frame: 0 }, longestSubmit: 0, longestGpu: 0 },
      destroy: () => undefined,
    }
  },
}))
// as src/source/index.ts: each frame through the gate, its bytes, its RGBA on the card, then its half luma
vi.mock('../../src/source/index.ts', () => ({
  frameSource: async (_g: unknown, _feed: unknown, options: {
    gate?: () => Promise<void> | undefined
    native?: boolean
    into?: (n: number, b: Uint8Array, row: unknown, kind: unknown) => void
    onCard?: (n: number, rgba: unknown, kind: unknown) => void
  }) => ({
    planes: options.native && { convert: (bytes: Uint8Array, target: Buf) => { target.frame = bytes[0]!; return target } },
    range: async (first: number, last: number) => {
      if (!options.into) w.again.push([first, last])
      // (awaited only when set: the other tests' reads keep their timing)
      if (w.reading) await w.reading(first)
      const luma: Buf[] = []
      for (let i = first; i <= last; i++) {
        // In the native test frame 0 needs another read, so frames 1 and 2 arrive before it.
        const n = options.native && i < 3 ? (i + 1) % 3 : i
        if (w.frame) await w.frame(n)
        const held = options.gate?.()
        if (held) await held
        const kind = options.native ? { format: 'I420', matrix: 'bt709', native: true } : { format: 'NV12', matrix: 'bt709' }
        options.into?.(n, Uint8Array.of(n, 0, 0, 0), [0.299, 0.587, 0.114], kind)
        w.onCard = n
        options.onCard?.(n, options.native ? { frame: n } : w.card, kind)
        luma[n - first] = w.buffer('f16', n)
        w.readTo = Math.max(w.readTo, n)
      }
      return { first, last, verdict: 'frames', luma, rgba: new Map(), rejected: [], failed: [], passes: 1, flushed: [], ms: { decode: 0, copy: 0, check: 0, luma: 0, lumaGpu: 0, wall: 0, frames: last - first + 1, reads: 1 } }
    },
    close: () => undefined,
    keyBefore: (n: number) => n - (n % 48),
  }),
}))
// as src/analyse/shadow.ts: a shot over 240 frames is `long` (nothing read); one whose every frame has its float32 luma
// kept is linked from it; any other is read again, its own two lumas held while it links; given up once not wanted.
// (step 8b) With a made-up gate (`w.gate`) and the analyst's ask, after the linking as shadow.ts `gateShot`: the
// deadline, the time guard, the room asked, then the gate's end, the room given back whatever happens
vi.mock('../../src/analyse/shadow.ts', () => ({
  shadowOn: async () => {
    if (w.shadowFails) throw new Error('the shadow could not start')
    return {
    luma32: () => w.buffer('f32', w.onCard),
    judge: async (a: number, b: number, _base: number, _s: unknown, wanted: () => boolean, input?: { f16: Buf[], f32: (Buf | undefined)[] } | 'float32', ask?: Ask) => {
      const single = input === 'float32'
      const kept = single ? undefined : input
      const count = b - a + 1
      const j: Judged = { a, b, wanted, live: w.live.f32 ?? 0, kept: kept?.f32.filter(Boolean).length ?? 0, read2: 0, made: 0, ...(ask && { ask }) }
      w.judged.push(j)
      const out = (stage: string) => ({ a, b, stage, reason: stage, tracks: [], ms: { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: { read2: j.read2, read3: 0, kept: stage === 'long' ? 0 : count }, longestGpu: 0, paced: { submits: 0, paced: 0 } })
      if (count > (single ? 360 : 240)) return out('long')
      const made0 = w.made.f32 ?? 0
      const own = !(kept && kept.f16.length === count && kept.f32.length === count && kept.f32.every((x) => x))
      const read: Buf[] = []
      const used = () => { for (const x of own ? [] : [...kept!.f16, ...kept!.f32 as Buf[]]) if (!x.live) w.errors.push(`${x.tag} of frame ${x.frame} used after it was let go`) }
      if (own) for (let k = 0; k < count; k++) {
        if (!single) read.push(w.buffer('read2 f16', a + k))
        read.push(w.buffer('read2 f32', a + k))
      }
      j.read2 = own ? count : 0
      used()
      try {
        await w.during?.(j)
      } finally {
        used()
        for (const x of read) x.destroy()
        j.made = (w.made.f32 ?? 0) - made0
      }
      const gt = w.gate
      if (!gt || !ask || !wanted() || (gt.only !== undefined && gt.only !== a)) return out(wanted() ? 'none' : 'left')
      let wallMs = 1
      // (as gateShot: an end before the attempt ran has no cost)
      const gated = (end: string, ran = true) => ({
        ...out('moved'),
        gate: {
          ...(end === 'judged' && gt.entry && { entry: { ...gt.entry, ...ask.span } }),
          end, verdict: end === 'judged' ? gt.entry?.verdict ?? 'moved' : 'repeat', why: end, fell: false, outputs: ask.span.outputs, rows: 0, between: 0,
          kind: { format: 'I420', matrix: 'bt709', ...(gt.native && { native: true }) }, moving: 1, proofs: 0, room: gt.frames, bytes: { estimate: 1, reported: 1 },
          held: Array.from({ length: end === 'judged' ? gt.held ?? 0 : 0 }, (_, k) => ({ k, t: k + 0.4, check: 'dragged', why: 'made up' })),
          ...(ran && { cost: { frames: count, ...gt.cost, wallMs: gt.cost?.wallMs === 'measured' ? wallMs : gt.cost?.wallMs ?? 1 } }),
        },
      })
      if (!ask.due()) return gated('deadline', false)
      if (!ask.inTime({ count, moving: 1, proofs: 0 })) return gated('behind', false)
      const give = ask.room(gt.frames)
      w.inGate = gt.frames
      const f32 = w.all.filter((x) => x.live && x.tag === 'f32')
      if (f32.length + gt.frames > 240) w.errors.push(`a gate's room of ${gt.frames} allocated beside ${f32.length} float32 frames`)
      j.atRoom = { f16: w.all.filter((x) => x.live && x.tag === 'f16' && x.frame >= a && x.frame <= b).length, f32: f32.length, highest: Math.max(-1, ...f32.map((x) => x.frame)) }
      const g0 = performance.now()
      try {
        await gt.during?.(j)
        if (gt.throws) throw new Error('the gate failed')
      } finally {
        wallMs = performance.now() - g0
        w.inGate = 0
        give()
      }
      return gated(gt.end ?? 'judged')
    },
    destroy: () => undefined,
  }
  },
}))

const FPS: [number, number] = [24000, 1001]
/** The reference's record of a file cut in these shots, each sent on to the linking and none attempted (but those whose
 * first frame `refused` names: the reference attempted them, refused; and those `moved` names, moved by a pan of a pixel
 * a frame, holding the outputs it lists) */
const oracleOf = (shots: [number, number][], refused: number[] = [], moved: Map<number, number[]> = new Map()) => {
  const frames = shots.at(-1)![1] + 1
  const step = stepOf(FPS, [60000, 1001])
  const movedOf = (a: number, b: number) => {
    const span = outputsIn(a, b, frames, step), ts = instantsOf(a, span.first, span.outputs, step)
    return {
      frames: [a, b], ...span, verdict: 'moved', why: 'moved',
      moved: { tau: 0, lead: 0, tracks: [{ model: 'translation', support: 1, matrices: Array.from({ length: b - a + 1 }, (_, n) => [1, 0, n, 0, 1, 0, 0, 0, 1]).flat() }], held: moved.get(a)!.map((k) => ({ k, t: ts[k], why: 'made up' })) },
    }
  }
  return JSON.stringify({
    kind: 'cadence-record', version: 2, made: { by: 'reference', commit: 'fake', run: 'fake' },
    media: { name: 'fake', first: 0, frames, size: [1080, 1920] }, fpsIn: FPS, fpsOut: [60000, 1001],
    shots: shots.map(([a, b]) => (moved.has(a) ? movedOf(a, b) : { frames: [a, b], ...outputsIn(a, b, frames, step), verdict: 'repeat', why: refused.includes(a) ? 'refused: it changes 0.03% of the picture, under 0.5%: nothing to gain' : 'none' })),
  })
}
/** Shots of `size` frames from `a`, `n` of them. */
const run = (a: number, size: number, n: number) => Array.from({ length: n }, (_, k): [number, number] => [a + size * k, a + size * (k + 1) - 1])

const until = async (ok: () => boolean, ms = 3000) => {
  const t0 = Date.now()
  while (!ok()) {
    if (w.stopping || Date.now() - t0 > ms) return false
    await new Promise((r) => setTimeout(r, 1))
  }
  return true
}
/** `until`, failing with what was waited for: a stalled analysis fails here, by its name, not by the runner's timeout */
const reach = async (what: string, ok: () => boolean, ms = 3000) => {
  if (!(await until(ok, ms))) throw new Error(`stalled: no ${what} within ${ms} ms`)
}
const pause = (ms: number) => new Promise<void>((r) => setTimeout(r, ms))
/** half luma frames alive at most in the test of the chain (the analyst's and a second read's own) */
const HALF = 320

type Analyst = Awaited<ReturnType<typeof analyst>>
const started: Analyst[] = []
const start = async (shots: [number, number][], o: Partial<Parameters<typeof analyst>[0]> = {}, refused: number[] = [], moved?: Map<number, number[]>) => {
  w.cuts = new Set(shots.map(([a]) => a))
  w.count = shots.at(-1)![1] + 1
  const entries: Shot[] = [], ended: string[] = []
  const an = await analyst({
    bytes: { size: 0, read: async () => new Uint8Array(0) }, oracle: oracleOf(shots, refused, moved), shadow: true, waits: { link: 0, attempt: 0 },
    entry: (s) => { entries.push(s) }, ended: (why) => { ended.push(why) }, ...o,
  })
  started.push(an)
  return { an, entries, ended }
}
const judgedAt = (a: number) => w.judged.find((j) => j.a === a)
const held = (an: Analyst) => an.stats().luma.held

beforeEach(() => {
  w.scanned = undefined
  Object.assign(w, { all: [], live: {}, peak: {}, made: {}, errors: [], readTo: -1, onCard: -1, judged: [], reading: undefined, beforeScout: undefined, answer: undefined, frame: undefined, during: undefined, stopping: false, shadowFails: false, gate: undefined, inGate: 0, again: [] })
})
afterEach(async () => {
  w.stopping = true
  for (const an of started.splice(0)) await an.stop()
  expect(w.errors).toEqual([])
})

// THE ONE CAP (the review of df5e0de, b): the float32 frames kept and those a second read holds of its own are 240 at
// most together. A frame gets none only when the first read went past the cap with no shot waiting (here: the scan's
// verdict on a cut comes late, as it may by AHEAD frames), and its shot is then read again; the next shots are not
describe('the analyst\'s float32 luma under one cap, kept and read again together', () => {
  /** A (0 to 235) still open when the first read passes the 240 kept: the scan's verdict on 236 comes once frames 240
   * and 241 are read, so B (from 236) has frames with no float32 (a true hole) and is read again */
  const holeAt236 = () => { w.answer = async (n) => { if (n === 236) await until(() => w.readTo >= 241) } }

  it('(10c9ebb) the shadow off: the first read goes on to the half luma\'s budget while a shot is judged, never past it', async () => {
    let go = false
    w.beforeScout = async (a) => { if (a === 0) await until(() => go) }
    const { an } = await start([[0, 199], ...run(200, 100, 6)], { shadow: false })
    await reach('read to the budget', () => held(an) + 24 > BUDGET)
    await pause(20)
    expect(w.readTo).toBeGreaterThan(375)
    expect(an.stats().luma.most).toBeLessThanOrEqual(BUDGET)
    go = true
    await reach('every shot judged', () => an.log().length === 7)
  })

  it('(10c9ebb, the cap) the shadow on: while a shot is linked the first read goes on to 240 frames in hand, its lead', async () => {
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const { an } = await start([[0, 199], ...run(200, 100, 6)])
    await reach('the first shot linked', () => judgedAt(0) !== undefined)
    await pause(20)
    // (the shot's 200 and 40 of the next: every frame read has its float32, no shot is read again)
    expect(w.readTo).toBe(239)
    expect(held(an)).toBe(240)
    go = true
    await reach('every shot judged', () => an.log().length === 7)
    expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([])
    expect(w.peak.float32).toBe(240)
  })

  it('(10c9ebb, the cap) the hold is to the frame: 217 in hand leave no room for a chunk more, 241 would be in hand', async () => {
    // A (0 to 22) linked and let go while B (23 to 222) is linked: 23 to 239 in hand, not a multiple of the chunk (at 240
    // every other test's hold is the same one frame further; here one frame more let C's 241st go without float32)
    let go = false
    w.during = async (j) => { if (j.a === 23) await until(() => go) }
    const { an } = await start([[0, 22], [23, 222], ...run(223, 100, 3)])
    await reach('the second shot linked', () => judgedAt(23) !== undefined)
    await pause(20)
    expect(w.readTo).toBe(239)
    expect(held(an)).toBe(217)
    go = true
    await reach('every shot judged', () => an.log().length === 5)
    expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([])
    expect(w.peak.float32).toBeLessThanOrEqual(240)
  })

  it('(the cap) a shot of exactly 240 counts in hand while it is linked: the read holds, one shot read again, not two', async () => {
    // A (0 to 239) has all 240 kept; its end is found only once 240 is read, so B's first chunk has none (the second read
    // left); while A is linked the read holds there (were A not counted, it went on to the budget and C had holes too)
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const { an } = await start([[0, 239], ...run(240, 100, 5)])
    await reach('the first shot linked', () => judgedAt(0) !== undefined)
    await pause(20)
    expect(w.readTo).toBe(263)
    go = true
    await reach('every shot judged', () => an.log().length === 6)
    expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([240])
    expect(w.peak.float32).toBe(240)
  })

  it('(8161520, the cap) a frame read past the 240 kept keeps its half luma only, its shot is read again', async () => {
    holeAt236()
    const { an } = await start([[0, 235], ...run(236, 100, 4)])
    await reach('every shot judged', () => an.log().length === 5)
    expect(judgedAt(0)).toMatchObject({ kept: 236, read2: 0 })
    expect(judgedAt(236)).toMatchObject({ read2: 100 })
    expect(w.peak.float32).toBe(240)
  })

  it('(0e1dbb6, the cap) before a second read, the shot\'s own float32 is let go and of the others what the cap needs', async () => {
    // B (236 to 465, 230 frames) has its hole; C's first frames, read before B's end was known, have theirs
    holeAt236()
    const { an } = await start([[0, 235], [236, 465], ...run(466, 100, 3)])
    await reach('every shot judged', () => an.log().length === 5)
    const again = judgedAt(236)!
    expect(again.read2).toBe(230)
    // (the 10 its read leaves under the cap, not all of them let go, nor one more kept)
    expect(again.live).toBe(10)
    expect(w.peak.float32).toBe(240)
  })

  it('(df5e0de, the cap) while a shot is read again, a frame read keeps its float32 only within the cap', async () => {
    // B (236 to 455, 220 frames) read again: the verdict on its end comes once 456 to 461 are read, and the first read
    // is held at 462 until B's second read has begun, so that 462 on come during it
    w.answer = async (n) => {
      if (n === 236) await until(() => w.readTo >= 241)
      if (n === 456) await until(() => w.readTo >= 461)
    }
    w.frame = async (n) => { if (n === 462) await until(() => judgedAt(236) !== undefined) }
    w.during = async (j) => { if (j.a === 236) await until(() => w.readTo >= 479) }
    const { an } = await start([[0, 235], [236, 455], ...run(456, 100, 3)])
    await reach('every shot judged', () => an.log().length === 5)
    const again = judgedAt(236)!
    expect(again.read2).toBe(220)
    // (C's frames kept before it and made during it: the 20 its read leaves under the cap)
    expect(again.live + again.made).toBe(20)
    expect(again.made).toBeGreaterThan(0)
    expect(w.peak.float32).toBe(240)
  })

  it('(df5e0de, the cap) the room comes back once the shot is read again: a shot after it is linked from its kept luma', async () => {
    // C (336 to 535, 200 frames) is read in part while B is read again (the cap leaves it 140), the rest after
    holeAt236()
    const { an } = await start([[0, 235], [236, 335], [336, 535], ...run(536, 100, 2)])
    await reach('every shot judged', () => an.log().length === 5)
    expect(judgedAt(236)).toMatchObject({ read2: 100 })
    expect(judgedAt(336)).toMatchObject({ kept: 200, read2: 0 })
  })

  it('(b) after one shot with a true hole, no later shot is read again; float32 and half luma alive at their worst', async () => {
    // each shot linked while the first read goes as far as it may (60afd9c: all 15 shots after B were read again, the
    // float32 alive at most 240 and the half luma 500)
    holeAt236()
    w.during = () => pause(10)
    const { an } = await start([[0, 235], ...run(236, 100, 16)])
    await reach('every shot judged', () => an.log().length === 17, 10_000)
    expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([236])
    expect(w.peak.float32).toBe(240)
    expect(w.peak.half).toBe(HALF)
  })
})

it('scans native frames in order across a retry and releases the spare colour buffer', async () => {
  w.scanned = []
  const { an } = await start(run(0, 24, 3), { native: true, shadow: 'every' })
  await reach('native shots', () => an.stats().complete)
  expect(w.scanned).toEqual(Array.from({ length: 72 }, (_, n) => [n, 'rgba16', n]))
  expect(w.made.retry).toBe(1)
  await started.pop()!.stop()
  expect(w.live.retry).toBe(0)
})

describe('an analysis with no reference decisions', () => {
  const shots = run(0, 20, 3)
  const local = nativeRecord({
    width: 1920, height: 1080, codec: 'V_MPEG4/ISO/AVC', priv: Uint8Array.of(1, 100, 0, 40), scale: 1_000_000, audio: [],
    blocks: Array.from({ length: 60 }, (_, i) => ({ time: Math.round(i * 1001 / 24), key: !i, offset: i, size: 1 })),
  }, 'new.mkv')!
  const options = { local, oracle: undefined, shadow: undefined }
  it('can answer the player waiting for the local store before it starts reading ahead', async () => {
    let resume = () => {}
    let answered = false
    const opening = start(shots, {
      ...options,
      listen: (hold) => { hold(true, 0); resume = () => hold(false, 0) },
      known: async () => { answered = true; return [] },
    })
    const ready = await until(() => answered, 500)
    const readTo = w.readTo
    resume()
    const { an } = await opening
    expect(ready).toBe(true)
    expect(readTo).toBe(-1)
    await reach('the reader resumed', () => an.stats().complete)
  })
  const shot = () => {
    const s = parse(oracleOf(shots, [], new Map([[20, []]]))).shots[1]!
    const ts = instantsOf(20, s.first, s.outputs, [2, 5])
    s.moved!.readings = { tau: 0, changes: [], outputs: ts.map((t) => [Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0]]) }
    return s
  }
  it('publishes a complete measurement with its original matrices, mix of source and converted shots, and no estimated waits', async () => {
    const entry = shot()
    w.gate = { entry, frames: 60, only: 20, native: true }
    const { an, entries } = await start(shots, { ...options, waits: { link: 300, attempt: 300 } })
    await reach('a new file judged', () => an.stats().complete)
    expect(entries.map((s) => s.verdict)).toEqual(['repeat', 'moved', 'repeat'])
    expect(entries[1]).toEqual(entry)
    expect(entries[1]!.moved!.tracks).toBe(entry.moved!.tracks)
    expect(an.stats().frames).toMatchObject({ link: 0, attempt: 0, again: 0 })
    expect(w.again).toEqual([])
  })
  it.for(['failed', 'unreadable', 'deadline', 'left', 'kind', 'behind', 'another decode'])('does not publish a measurement after %s', async (why) => {
    w.gate = { entry: shot(), frames: 60, only: 20, native: why !== 'another decode', end: why === 'another decode' ? 'judged' : why }
    const { an, entries } = await start(shots, options)
    await reach('the rest analysed', () => an.stats().complete)
    expect(entries.some((s) => s.frames[0] === 20)).toBe(false)
    expect(entries.map((s) => s.verdict)).toEqual(['repeat', 'repeat'])
  })
  it('checks the card and decode before reading any stored entries', async () => {
    const known = vi.fn(async () => [shot()])
    await expect(start(shots, { ...options, plain: true, known })).rejects.toThrow(/arithmetic/)
    await expect(start(shots, { ...options, local: { ...local, decode: undefined }, known })).rejects.toThrow(/decode/)
    w.shadowFails = true
    await expect(start(shots, { ...options, known })).rejects.toThrow(/start/)
    expect(known).not.toHaveBeenCalled()
  })
})

describe('full measurement of long shots', () => {
  it('visits each frame once to release the stored luma, even with no cuts for an episode', () => {
    const first = 115, frames = 34092
    let next = first
    const drop = (f: number) => {
      if (f !== next) throw new Error(`visited ${f} when the next frame was ${next}`)
      next++
    }
    for (let n = 0; n < frames; n++) {
      releasePastLimit(first, first + n, drop)
      if (n === 239) expect(next).toBe(first)
      if (n === 240) expect(next).toBe(first + 241)
    }
    expect(next).toBe(first + frames)
  })

  it.for([241, 300, 360])('%i frames, one float32 copy and no second half copy', async (count) => {
    let observed
    w.beforeScout = async (a) => { if (a === 0) await until(() => w.readTo >= 383) }
    w.during = async ({ a }) => {
      if (a !== 0) return
      await pause(20)
      observed = {
        one: w.live.float32, half: w.live.half, readTo: w.readTo,
        old: w.all.filter((x) => x.live && x.frame < count && x.tag !== 'read2 f32').length,
      }
    }
    w.gate = { only: 0, frames: 80, during: async () => { await pause(20) } }
    const { an } = await start([[0, count - 1], ...run(count, 100, 6)], { shadow: 'every' })
    await reach('long shot and its successors judged', () => an.log().length === 7)
    expect(observed).toEqual({ one: count, half: 384 - count, readTo: 383, old: 0 })
    expect(judgedAt(0)).toMatchObject({ live: 0, read2: count })
    expect(an.rooms()[0]!.most + 80).toBeLessThanOrEqual(240)
    expect(an.stats().complete).toBe(true)
    expect(w.peak.float32).toBe(count)
  })

  it('gives the room back on a cancelled long read and resumes the first reader', async () => {
    w.during = async ({ a }) => { if (a === 0) started[0]!.tell({ ms: 10_000, playing: false }) }
    const { an } = await start([[0, 359], ...run(360, 60, 7)], { shadow: 'every' })
    await reach('every shot after the seek', () => an.log().length === 8)
    expect(an.shadowed()[0]).toMatchObject({ stage: 'left' })
    expect(an.shadowed().at(-1)).toMatchObject({ stage: 'none' })
    expect(w.live['read2 f32']).toBe(0)
  })
})

// A shot of 300 frames, over the shadow's 240, between two of 100 (and more after); then one of 241, one over, and two
// of 240, the other side: the rules hold at 240 exactly, not anywhere inside a longer shot
describe('the analyst\'s float32 luma, a shot too long for the shadow', () => {
  /** The long shot (100 to `last`) held at its scout while the first read goes on to the budget: `whileHeld` then, and
   * every shot judged after. */
  const longShot = async (last: number, whileHeld = () => {}) => {
    let go = false
    w.beforeScout = async (a) => { if (a === 100) await until(() => go) }
    const s = await start([[0, 99], [100, last], ...run(last + 1, 100, 6)])
    expect(await until(() => held(s.an) + 24 > BUDGET)).toBe(true)
    expect(w.readTo).toBeGreaterThan(last + 50)
    whileHeld()
    go = true
    expect(await until(() => s.an.log().length === 8)).toBe(true)
    return s
  }
  const f32Live = (a: number, b: number) => w.all.filter((x) => x.live && x.tag === 'f32' && x.frame >= a && x.frame <= b).length

  it('(7af19b1) lets its float32 luma go once it passes 240 frames: none of it kept when it is judged', async () => {
    // (not only by its judge: gone while the shot waits for its scout)
    await longShot(399, () => expect(f32Live(100, 399)).toBe(0))
    expect(judgedAt(100)).toMatchObject({ kept: 0, read2: 0 })
  })

  it('(22b5490) sets no second read: the frames read ahead keep their float32 luma, the next shot is linked from it', async () => {
    await longShot(399)
    expect(judgedAt(100)!.live).toBeGreaterThan(0)
    expect(judgedAt(400)).toMatchObject({ kept: 100, read2: 0 })
  })

  it('(7af19b1) a shot of 241 lets its float32 luma go at its 241st frame, before it is judged', async () => {
    await longShot(340, () => expect(f32Live(100, 340)).toBe(0))
    expect(judgedAt(100)).toMatchObject({ kept: 0, read2: 0 })
  })

  it('(22b5490) a shot of 241 sets no second read: the float32 luma read ahead is not let go', async () => {
    // (the next shot is not asserted: its first frames come before the scan's verdict on the 241st lets the long shot's
    // float32 go, with the 240 still kept, so it is read again)
    await longShot(340)
    expect(judgedAt(100)!.live).toBeGreaterThan(0)
  })

  it('(7af19b1) a shot of 240 keeps its float32 luma to its last frame: linked from it, not read again', async () => {
    const { an } = await start([[0, 239], ...run(240, 100, 3)])
    expect(await until(() => an.log().length === 4)).toBe(true)
    expect(judgedAt(0)).toMatchObject({ kept: 240, read2: 0 })
  })

  it('(22b5490) a shot of 240 with a hole is read again whole: its own float32 let go, the cap all its read\'s', async () => {
    // A (0 to 235) still open when the first read passes the 240 kept: B (236 to 475) has frames 240 and 241 with none
    w.answer = async (n) => { if (n === 236) await until(() => w.readTo >= 241) }
    const { an } = await start([[0, 235], [236, 475], ...run(476, 100, 3)])
    await reach('every shot judged', () => an.log().length === 5)
    expect(judgedAt(236)).toMatchObject({ read2: 240, live: 0, made: 0 })
    expect(w.peak.float32).toBe(240)
  })
})

// A playing head at 0 that the test moves: the first shot is due at once (lost); the next three, due within 2 to 11 s,
// cannot be linked in time at the shadow's prior 100 ms a frame (behind); the last two can
describe('the analyst beside a playing head, the shadow on', () => {
  const SHOTS: [number, number][] = [[0, 47], ...run(48, 100, 5)]

  it('(eaaa58e) a shot judged behind lets its half and float32 luma go at once, not after the linking\'s wait', async () => {
    // the linking's wait 405 ms a shot of 100 frames
    const { an, entries } = await start(SHOTS, { head: { ms: 0, playing: true }, waits: { link: 0.3, attempt: 0 } })
    expect(await until(() => an.shadowed().some((x) => x.a === 48 && 'stage' in x && x.stage === 'behind'))).toBe(true)
    // (its wait under way: not yet logged)
    expect(an.log().some((x) => x.a === 48)).toBe(false)
    expect(w.all.filter((x) => x.live && x.frame >= 48 && x.frame <= 147 && (x.tag === 'f16' || x.tag === 'f32'))).toEqual([])
    expect(await until(() => an.log().some((x) => x.a === 48))).toBe(true)
    expect(entries.some((e) => e.frames[0] === 48)).toBe(true)
  })

  it('(6bd7a79) a shot behind is not linked, its entry comes, and its linking\'s time makes no later shot lost', async () => {
    // the play head moves on while a shot is linked, at the 100 ms a frame the analyst takes it to cost
    let ms = 0
    w.during = async (j) => {
      for (let left = (j.b - j.a + 1) * 100; left > 0; left -= 4000) {
        ms += Math.min(4000, left)
        started[0]!.tell({ ms, playing: true })
      }
    }
    const s = await start(SHOTS, { head: { ms: 0, playing: true } })
    expect(await until(() => SHOTS.every(([a]) => s.an.log().some((x) => x.a === a)))).toBe(true)
    const log = s.an.log()
    expect(log.filter((x) => x.verdict === 'lost').map((x) => x.a)).toEqual([0])
    // (the first shot, read again once the rest is analysed, is behind a head 20 s on)
    expect(s.an.shadowed().filter((x) => 'stage' in x && x.stage === 'behind' && x.a > 0).map((x) => x.a)).toEqual([48, 148, 248])
    expect(w.judged.map((j) => j.a)).toEqual([348, 448])
    for (const [a] of SHOTS.slice(1)) expect(s.entries.some((e) => e.frames[0] === a)).toBe(true)
    expect(s.an.stats().ended).toBeUndefined()
    expect(s.ended).toEqual([])
  })
})

describe('the analyst\'s shadow and the viewer', () => {
  it('(32d400b) a seek while a shot is linked gives it up: the shadow is told it is no longer wanted', async () => {
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const { an } = await start(run(0, 100, 3))
    expect(await until(() => judgedAt(0) !== undefined)).toBe(true)
    const j = judgedAt(0)!
    expect(j.wanted()).toBe(true)
    // play moves the head on: not a seek
    an.tell({ ms: 1000, playing: true })
    expect(j.wanted()).toBe(true)
    // on by 59 s: a seek
    an.tell({ ms: 60_000, playing: false })
    expect(j.wanted()).toBe(false)
    go = true
    expect(await until(() => an.log().length === 3)).toBe(true)
    expect(an.shadowed()[0]).toMatchObject({ a: 0, stage: 'left' })
  })

  it('(76b85b8) the linking\'s mean counts only the shots linked to their end, not one given up', async () => {
    // a seek while the first shot is linked: given up (`left`)
    w.during = async (j) => { if (j.a === 0) started[0]!.tell({ ms: 60_000, playing: false }) }
    const { an } = await start(run(0, 100, 2))
    expect(await until(() => an.log().length === 2)).toBe(true)
    expect(an.shadowed().map((x) => 'stage' in x && x.stage)).toEqual(['left', 'none'])
    expect(an.stats().frames.shadow).toBe(100)
  })

  it('(8d8ddf0) an analysis ended by the speed rule with the shadow on (?shadow=1) says the shadow\'s time ended it', async () => {
    // the first shot due at once is lost; the next held at its scout while two windows of play pass: speeds 0 and 0
    let scouting = false
    w.beforeScout = async () => {
      scouting = true
      await until(() => !!started[0]?.stats().ended)
    }
    const { an, ended } = await start(run(0, 100, 30), { head: { ms: 0, playing: true } })
    expect(await until(() => scouting)).toBe(true)
    for (let ms = 4000; ms <= 64_000; ms += 4000) an.tell({ ms, playing: true })
    expect(an.stats().ended).toMatch(/^its speed was 0\.00 and 0\.00 of play/)
    expect(await until(() => ended.length > 0)).toBe(true)
    expect(ended).toEqual([`${an.stats().ended}, the tab's own analysis on`])
  })
})

// (the review of df5e0de, a) a shot that lets its luma go without being linked wakes a read waiting for room in the
// budget: it does not wait through the linking's wait (13.5 ms a frame) with the room there
describe('the analyst\'s budget, room made by a shot not linked', () => {
  it('(a) a shot judged behind makes room in the budget at once: a read waiting for it goes on', async () => {
    let go = false
    w.beforeScout = async (a) => { if (a === 48) await until(() => go) }
    const { an } = await start([[0, 47], ...run(48, 100, 9)], { head: { ms: 0, playing: true }, waits: { link: 1, attempt: 0 } })
    // (held by the float32 cap, 240 frames in hand, the shadow on)
    expect(await until(() => held(an) + 24 > 240)).toBe(true)
    await pause(20)
    const scanned = an.stats().frames.scanned
    go = true
    expect(await until(() => an.shadowed().some((x) => x.a === 48))).toBe(true)
    expect(await until(() => an.stats().frames.scanned > scanned, 500)).toBe(true)
    // (within the linking's wait of 1,350 ms)
    expect(an.log().some((x) => x.a === 48)).toBe(false)
  })

  it('(a) the shadow off: a shot\'s luma let go after its scout makes room at once, the budget still held', async () => {
    let go = false
    w.beforeScout = async (a) => { if (a === 0) await until(() => go) }
    const { an } = await start(run(0, 100, 10), { shadow: false, waits: { link: 1, attempt: 0 } })
    expect(await until(() => held(an) + 24 > BUDGET)).toBe(true)
    const scanned = an.stats().frames.scanned
    go = true
    expect(await until(() => an.stats().frames.scanned > scanned, 500)).toBe(true)
    // (within the linking's wait of 1,350 ms; no float32 luma made with the shadow off)
    expect(an.log().some((x) => x.a === 0)).toBe(false)
    expect(an.stats().luma.most).toBeLessThanOrEqual(BUDGET)
    expect(w.made.f32).toBeUndefined()
  })
})

// Neither the cap nor the wakes can stall the analysis: each case runs to its end, every shot judged (a stall fails by
// `reach`, naming what never came)
describe('the analyst goes on to the end, the cap and the budget held', () => {
  const judgedAll = (an: Analyst, shots: [number, number][], ms?: number) =>
    reach('every shot judged', () => shots.every(([a]) => an.log().some((x) => x.a === a)), ms)
  const noHole = () => expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([])

  it('a shot longer than the cap, and one longer than the analyst holds', async () => {
    const shots: [number, number][] = [[0, 99], [100, 399], [400, 499], [500, 899], ...run(900, 100, 3)]
    const { an } = await start(shots)
    await judgedAll(an, shots)
    expect(judgedAt(100)).toMatchObject({ kept: 0, read2: 0 })
    expect(w.peak.float32).toBeLessThanOrEqual(240)
  })

  it('shots of exactly 240 and 241 frames, one after another', async () => {
    const shots: [number, number][] = [[0, 239], [240, 480], [481, 720], [721, 961], ...run(962, 100, 2)]
    const { an } = await start(shots)
    await judgedAll(an, shots)
    expect(w.peak.float32).toBeLessThanOrEqual(240)
  })

  it('a run of very short shots between linked ones', async () => {
    const shots: [number, number][] = [[0, 99], ...run(100, 3, 100), ...run(400, 5, 40), [600, 799]]
    const { an } = await start(shots)
    await judgedAll(an, shots)
    noHole()
  })

  it('the last shot of the file, read while the first shot is linked', async () => {
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const shots: [number, number][] = [[0, 199], [200, 299]]
    const { an } = await start(shots)
    await reach('the first shot linked', () => judgedAt(0) !== undefined)
    go = true
    await judgedAll(an, shots)
    expect(an.stats().share).toBe(1)
    noHole()
  })

  it('a seek forward and one back while the read is held by the cap', async () => {
    // shots of 96 frames, a key frame every 48: the seek lands on a cut (see the fault below for one inside a shot)
    let back = false
    // (each linking held until the viewer seeks away from it)
    w.during = async (j) => { if (j.a === 0 || (j.a === 1056 && !back)) await until(() => !j.wanted()) }
    const { an } = await start(run(0, 96, 20))
    await reach('the read held at the cap', () => judgedAt(0) !== undefined && w.readTo === 239)
    await pause(20)
    expect(w.readTo).toBe(239)
    // (on to frame 960)
    an.tell({ ms: 40_040, playing: false })
    await reach('the shot after the seek linked', () => judgedAt(1056) !== undefined)
    await pause(20)
    expect(w.readTo).toBeLessThan(1056 + 240)
    back = true
    an.tell({ ms: 0, playing: false })
    await reach('every frame analysed', () => an.stats().share === 1)
    expect(w.peak.float32).toBeLessThanOrEqual(240)
  })

  // FOUND 8 Dec 2026, there at 60afd9c too: the seek lands inside 900 to 999 (the scan starts at the key frame 960: 960
  // to 999 judged a `restart` piece, then counted analysed and 960 a known cut); back at the start, the read holds 900 on
  // past 960 as one shot (960 inside a chunk), the first frame free is past the frames analysed after it, the seek there
  // lets that shot go and 900 is free again: 34,873 seeks in 3 s. More orders of the same below
  it('a seek forward into a shot and back: the analysis reaches the end', async () => {
    const { an } = await start(run(0, 100, 20))
    await reach('the first shots judged', () => an.log().length >= 2)
    an.tell({ ms: 40_000, playing: false })
    await reach('the shot after the seek judged', () => an.log().some((x) => x.a === 1000))
    an.tell({ ms: 0, playing: false })
    await reach('every frame analysed', () => an.stats().share === 1)
  })

  it('the judge never waits for frames a held read has not read: the release of the shot linked wakes the read', async () => {
    // B (200 to 299) open when the read holds at 239: its frames come once A lets its luma go, and B is judged at once
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const { an } = await start([[0, 199], ...run(200, 100, 3)])
    await reach('the read held at the cap', () => judgedAt(0) !== undefined && w.readTo === 239)
    await pause(20)
    expect(w.readTo).toBe(239)
    go = true
    await reach('B judged soon after A', () => an.log().some((x) => x.a === 200), 300)
  })

  it('the read held by the cap with only the open shot in hand goes on once the judge is idle', async () => {
    // A (0 to 19) linked while the read holds at 240 frames in hand; once A lets its 20 go, B's 220 open ones still
    // leave no room for a chunk: the judge going idle is what lets the read go on (B is linked only once it is read whole)
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const shots: [number, number][] = [[0, 19], [20, 249], ...run(250, 100, 2)]
    const { an } = await start(shots)
    await reach('the read held at the cap', () => judgedAt(0) !== undefined && w.readTo === 239)
    go = true
    await judgedAll(an, shots)
    // (what is left of the second reads: with nothing waiting, an open shot of 217 to 240 frames lets the read pass the
    // cap in its last chunk, so the next shot's first frames have none and it is read again; one shot, not a chain)
    expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([250])
  })

  it('the shadow off: no cap, the budget alone, every shot judged', async () => {
    const shots: [number, number][] = [[0, 239], [240, 480], ...run(481, 3, 20), ...run(541, 100, 3)]
    const { an } = await start(shots, { shadow: false })
    await judgedAll(an, shots)
    expect(w.made.f32).toBeUndefined()
    expect(an.stats().luma.most).toBeLessThanOrEqual(BUDGET)
  })

  it('the shadow \'every\', beside a playing head: every shot linked, none lost to the cap', async () => {
    let ms = 0
    w.during = async () => { ms += 400; started[0]!.tell({ ms, playing: true }) }
    const shots = run(48, 100, 8)
    const { an } = await start([[0, 47], ...shots], { shadow: 'every', head: { ms: 0, playing: true } })
    await judgedAll(an, shots)
    expect(an.shadowed().filter((x) => x.a >= 48).every((x) => 'stage' in x && x.stage === 'none')).toBe(true)
  })

  it('a shadow that fails while a shot is read again: the cap\'s room comes back, the next shot linked from its kept luma', async () => {
    w.answer = async (n) => { if (n === 236) await until(() => w.readTo >= 241) }
    w.during = async (j) => { if (j.a === 236) throw new Error('the card failed') }
    const shots: [number, number][] = [[0, 235], [236, 335], [336, 535], ...run(536, 100, 2)]
    const { an } = await start(shots)
    await judgedAll(an, shots)
    expect(an.shadowed().find((x) => x.a === 236)).toMatchObject({ failed: 'the card failed' })
    expect(judgedAt(336)).toMatchObject({ kept: 200, read2: 0 })
  })

  it('a shadow that cannot start: off, its words kept, every shot judged', async () => {
    w.shadowFails = true
    let go = false
    w.beforeScout = async (a) => { if (a === 0) await until(() => go) }
    const shots = run(0, 100, 6)
    const { an } = await start(shots)
    // (no cap with no shadow: the read goes on to the half luma's budget)
    await reach('read to the budget', () => held(an) + 24 > BUDGET)
    go = true
    await judgedAll(an, shots)
    expect(an.stats().shadow.why).toBe('it could not start (the shadow could not start)')
    expect(w.made.f32).toBeUndefined()
  })
})

// (rule1, 8 Dec 2026) Rule 2 with the analysis's lead. A made-up film whose shots from DENSE on are dense: each held at
// its scout until let go, so that a window of play there finishes no frame (speed 0). Paused at the start, the analyst
// first analyses every shot before them: 200.2 s of film in hand. Windows of play end at every 32 s (tells of 4 s); the
// first holds the frames analysed while paused (fast), the next ones none.
describe('the analyst far ahead of a dense section: rule 2 with its lead', () => {
  const ms = (f: number) => (f * 1001) / 24
  const DENSE = 4800
  const SHOTS = run(0, 100, 60)
  let go = false, holding = -1
  const dense = (from: number, to = Infinity) => {
    go = false
    holding = -1
    w.beforeScout = async (a) => {
      if (a < from || a >= to) return
      holding = a
      await until(() => go || !!started[0]?.stats().ended, 20_000)
    }
  }
  /** the film played from `from` to `to` ms in tells of 4 s */
  const play = (an: Analyst, from: number, to: number) => {
    for (let t = from; t <= to; t += 4000) an.tell({ ms: t, playing: true })
  }
  const inHand = async (o: Partial<Parameters<typeof analyst>[0]> = {}) => {
    dense(DENSE)
    const s = await start(SHOTS, o)
    await reach('every shot before the dense section analysed', () => holding === DENSE && s.an.analysed()[0]?.[1] === DENSE - 1, 10_000)
    return s
  }

  it('far ahead and slow: not ended; still slow, its lead under two windows: ended then, in today\'s words', async () => {
    const { an, ended } = await inHand({ shadow: false })
    play(an, 0, 96_000)
    // windows ended 168, 136 and 104 s ahead: speeds fast, 0, 0 (today's rule ended it here)
    expect(an.stats().speeds.slice(1)).toEqual([0, 0])
    expect(an.stats().ended).toBeUndefined()
    // 72 s ahead, then 40 s: the first slow window under the bound (the one far ahead before it makes no pair)
    play(an, 100_000, 160_000)
    expect(an.stats().speeds.slice(1)).toEqual([0, 0, 0, 0])
    expect(an.stats().ended).toBeUndefined()
    // 8 s ahead: the second in a row
    play(an, 164_000, 192_000)
    expect(an.stats().ended).toBe('its speed was 0.00 and 0.00 of play over two windows')
    expect(await until(() => ended.length > 0)).toBe(true)
    expect(ended).toEqual([an.stats().ended])
  })

  it('no lead and slow from the start (a weak device): ended after two windows, as before', async () => {
    dense(0)
    const { an, ended } = await start(SHOTS, { shadow: false, head: { ms: 0, playing: true } })
    // the first shot due at once is lost; the next held at its scout
    await reach('a shot held at its scout', () => holding === 100)
    play(an, 4000, 64_000)
    expect(an.stats().speeds).toEqual([0, 0])
    expect(an.stats().ended).toBe('its speed was 0.00 and 0.00 of play over two windows')
    expect(await until(() => ended.length > 0)).toBe(true)
    expect(ended).toEqual(['its speed was 0.00 and 0.00 of play over two windows'])
  })

  it('every frame ahead to the file\'s end analysed, slow behind the head: never ended (nothing left ahead)', async () => {
    // landed at 100.1 s, paused: the analyst reads on to the end, then goes back to the start, held there (its first
    // shot, 2400 to 2499, is a restart's piece, judged whole later: the head plays through it in the first window)
    dense(0, 2400)
    const { an } = await start(SHOTS, { shadow: false, head: { ms: ms(2400), playing: false } })
    await reach('every frame from the head\'s next shot to the end analysed, then a shot behind held', () => holding === 0 && an.analysed().at(-1)?.[1] === 5999, 10_000)
    play(an, ms(2400), ms(2400) + 128_000)
    expect(an.stats().speeds.slice(1)).toEqual([0, 0, 0])
    expect(an.stats().ended).toBeUndefined()
  })

  it('the tab\'s own linking far ahead under 0.75: the dense shot is linked, not given up', async () => {
    const { an } = await inHand()
    play(an, 0, 64_000)
    expect(an.stats().speeds.at(-1)).toBe(0)
    // 136 s ahead
    go = true
    await reach('the dense shot judged', () => an.log().some((x) => x.a === DENSE))
    expect(judgedAt(DENSE)).toBeDefined()
    expect(an.shadowed().find((x) => x.a === DENSE)).toMatchObject({ stage: 'none' })
  })

  it('the tab\'s own linking under 0.75 and under two windows ahead: the dense shot is given up, as before', async () => {
    const { an } = await inHand()
    play(an, 0, 160_000)
    expect(an.stats().speeds.at(-1)).toBe(0)
    expect(an.stats().ended).toBeUndefined()
    // 40 s ahead
    go = true
    await reach('the dense shot judged', () => an.log().some((x) => x.a === DENSE))
    expect(judgedAt(DENSE)).toBeUndefined()
    expect(an.shadowed().find((x) => x.a === DENSE)).toMatchObject({ stage: 'behind' })
  })
})

// A seek that lands inside a shot (8 Dec 2026): the scan starts at the key frame before the frame wanted (every 48th
// here), so the stretch from it to the next cut is a restart's piece, with no entry. Whatever comes next, every frame
// ends analysed, and the shots judged are the reference's, each whole and once (a stall fails by `reach`)
describe.for(['on', 'off'] as const)('the analyst landed inside a shot, the tab\'s own linking %s', (linking) => {
  const ms = (f: number) => (f * 1001) / 24
  let limit = 0
  /** the first read held at frame `limit` until the viewer has landed: the place landed in is not read before */
  const go = async (shots: [number, number][]) => {
    limit = 600
    w.reading = async (first) => { await until(() => first < limit, 10_000) }
    const s = await start(shots, { shadow: linking === 'on' })
    await reach('the first shots judged', () => s.an.log().length >= 2)
    return s
  }
  /** the head to frame `f` (the first read let go to frame `to`), and the piece from `key` judged */
  const land = async (an: Analyst, f: number, key: number, playing = false, to = Infinity) => {
    an.tell({ ms: ms(f), playing })
    limit = to
    await reach(`the piece from ${key} judged`, () => an.log().some((x) => x.a === key && x.verdict === 'restart'))
  }
  const ends = async ({ an, entries }: Awaited<ReturnType<typeof start>>, shots: [number, number][], playing = false) => {
    an.tell({ ms: 0, playing })
    await reach('every frame analysed', () => an.stats().share === 1)
    expect(an.analysed()).toEqual([[0, shots.at(-1)![1]]])
    expect(entries.map((e) => e.frames).sort((x, y) => x[0] - y[0])).toEqual(shots)
    expect(an.stats().counts.differ).toBe(0)
  }
  const shots = run(0, 100, 20)

  it('into a shot, then back, paused', async () => {
    const s = await go(shots)
    await land(s.an, 970, 960)
    await ends(s, shots)
  })

  it('into a shot, then back, the film playing', async () => {
    const s = await go(shots)
    // (the frame wanted is 1.5 s ahead of a playing head: 960, its piece due just over the bound, so not lost)
    await land(s.an, 924, 960, true)
    await ends(s, shots, true)
  })

  it('into the same shot twice, the second time before the first, then back', async () => {
    const s = await go(shots)
    await land(s.an, 970, 960)
    await land(s.an, 930, 912)
    await ends(s, shots)
  })

  it('into one shot, then into another, then back', async () => {
    const s = await go(shots)
    await land(s.an, 970, 960, false, 1500)
    await land(s.an, 1750, 1728)
    await ends(s, shots)
  })

  it('into a shot, on past it, then back into its piece', async () => {
    const s = await go(shots)
    await land(s.an, 970, 960)
    s.an.tell({ ms: ms(1500), playing: false })
    await reach('a shot after 1500 judged', () => s.an.log().some((x) => x.a >= 1500))
    s.an.tell({ ms: ms(980), playing: false })
    await ends(s, shots)
  })

  it('on a shot\'s first frame, a key frame and no cut known there: judged a piece, then whole', async () => {
    const s = await go(shots)
    await land(s.an, 1200, 1200)
    await ends(s, shots)
  })

  it('on a shot\'s last frame, a key frame: a piece of one frame', async () => {
    const odd: [number, number][] = [...run(0, 100, 9), [900, 1008], [1009, 1099], ...run(1100, 100, 9)]
    const s = await go(odd)
    await land(s.an, 1008, 1008)
    await ends(s, odd)
  })
})

describe('the analyst and a kept entry', () => {
  it('a rounded share of one still leaves a frame to analyse', async () => {
    let go = false
    w.reading = async () => { await until(() => go) }
    const { an } = await start([[0, 0], [1, 9999]], { known: async () => [{ frames: [1, 9999] } as Shot] })
    const before = an.stats()
    go = true
    expect(before.share).toBe(1)
    expect(before.complete).toBe(false)
    await reach('last uncovered frame', () => an.stats().complete)
    expect(an.stats().frames.analysed).toBe(1)
  })

  it('a kept entry whose first frame the scan does not find: the open shot ends there, no seek loop', async () => {
    const shots = run(0, 100, 20)
    w.answer = async (n) => { if (n === 500) w.cuts.delete(500) }
    const { an, entries } = await start(shots, { known: async () => [{ frames: [500, 599] } as Shot] })
    await reach('every frame analysed', () => an.stats().share === 1)
    expect(an.stats().cuts).not.toContain(500)
    expect(entries.map((e) => e.frames[0])).not.toContain(500)
    expect(an.stats().counts.seeks).toBeLessThan(5)
  })

  // (the review of e7d2836) the read from 408 goes in chunks 408..431 .. 480..503: the entry's first frame is the
  // chunk's last, the one bound a read's stop before a known cut can miss by one (`f < b`), and the seeks come back
  it('a kept entry whose first frame the scan does not find, on a chunk\'s last frame: no seek loop', async () => {
    const shots: [number, number][] = [...run(0, 100, 3), [300, 407], [408, 502], [503, 599], ...run(600, 100, 4)]
    w.answer = async (n) => { if (n === 503) w.cuts.delete(503) }
    const { an, entries } = await start(shots, { known: async () => [{ frames: [503, 599] } as Shot] })
    await reach('every frame analysed', () => an.stats().share === 1)
    expect(an.stats().cuts).not.toContain(503)
    expect(entries.map((e) => e.frames[0])).not.toContain(503)
    expect(an.stats().counts.seeks).toBeLessThan(5)
  })
})

// (slice 6, step 8b) The tab's gate in the shadow, made up (the mock above, as shadow.ts gateShot): before it allocates,
// the analyst lets the shot's luma go, then drops float32 frames ahead, the farthest first, to 240 less its room, and
// holds the cap there while it runs (a float32 frame made past it is an error, counted in afterEach); the room comes
// back on every end; the attempt's stand-in wait and second read are not made for a shot the gate judged
describe('(step 8b) the analyst\'s room for the tab\'s gate', () => {
  it('keeps measured entries separate from what it sends to play, with the original output numbers and any fault', async () => {
    const shots: [number, number][] = [[0, 19], [20, 39], [40, 59]]
    const source = parse(oracleOf(shots, [], new Map([[20, []]])))
    const entry = source.shots[1]!
    const ts = instantsOf(20, entry.first, entry.outputs, [2, 5])
    const why = 'missing the pair for output 4'
    entry.moved!.readings = { tau: 0, changes: [], faults: [[4, why]],
      outputs: ts.map((t) => [Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0]]) }
    entry.moved!.held = [{ k: 4, t: ts[4]!, why }]
    w.gate = { frames: 70, only: 20, entry: { ...entry, frames: [0, 0], first: 0, outputs: 0 } }
    const { an, entries } = await start(shots)
    await reach('the three shots known', () => entries.length === 3)
    expect(entries.map((s) => s.verdict)).toEqual(['repeat', 'repeat', 'repeat'])
    const saved = parse(stringify(an.shadowRecord()))
    expect([saved.version, saved.attempts, saved.policy?.fill]).toEqual([2, 1, 'own'])
    expect(saved.shots).toEqual([entry])
    expect(playOf(saved, START).numbers?.skipped).toBe(1)
    for (const value of ['keep', 'whole', 'none'] as const) {
      expect(playOf(saved, { ...START, value }).shots[0]!.verdict).toBe('repeat')
    }
    expect(playOf(saved, START).shots[0]!.verdict).toBe('moved')
    expect(an.log().length).toBe(3)
  })

  it('the shot\'s luma let go first; a 6-frame shot with 240 float32 frames alive: 240 less its room when it allocates, the farthest dropped', async () => {
    w.gate = { frames: 70 }
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const { an } = await start([[0, 5], ...run(6, 100, 4)])
    await reach('the first shot linked, the read at the cap', () => judgedAt(0) !== undefined && w.readTo === 239)
    await pause(20)
    expect(w.live.float32).toBe(240)
    go = true
    await reach('every shot judged', () => an.log().length === 5)
    // its own 6 let go with its luma, then 64 more, the farthest: 6 to 175 kept
    expect(judgedAt(0)!.atRoom).toEqual({ f16: 0, f32: 170, highest: 175 })
    expect(an.rooms()[0]).toEqual({ a: 0, frames: 70, before: 240, dropped: 70, alive: 170, most: 170 })
    // the next shot kept every float32 frame of its own: linked from them
    expect(judgedAt(6)).toMatchObject({ kept: 100, read2: 0 })
    expect(an.stats().shadow.gate).toMatchObject({ ends: { judged: 5 }, verdicts: { moved: 5 }, beside: { 'none / moved': 5 }, room: { most: 70 } })
  })

  for (const end of ['judged', 'refused', 'failed', 'left', 'unreadable', 'kind', 'deadline', 'a throw'] as const) {
    it(`the cap held while it runs and given back: ${end}`, async () => {
      const seen: { f32: number, readTo: number }[] = []
      w.gate = {
        frames: 90, ...(end === 'a throw' ? { throws: true } : { end: end === 'refused' ? 'judged' : end }),
        during: async (j) => { if (j.a === 0) { await pause(30); seen.push({ f32: w.live.float32 ?? 0, readTo: w.readTo }) } },
      }
      w.gate.only = 0
      let go = false, full = false
      w.during = async (j) => {
        if (j.a === 0) await until(() => go)
        // a later shot linked while the read goes as far as it may: the cap whole again (238 here, the read's chunks
        // of 24), not 240 less the room
        if (j.a === 506) full = await until(() => w.live.float32! >= 238, 1000)
      }
      const { an } = await start([[0, 5], ...run(6, 100, 9)])
      await reach('the first shot linked, the read at the cap', () => judgedAt(0) !== undefined && w.readTo === 239)
      go = true
      await reach('every shot judged', () => an.log().length === 10)
      expect(full).toBe(true)
      // while it ran: 150 float32 frames, and the read held there
      expect(seen).toEqual([{ f32: 150, readTo: 239 }])
      // given back: the read went on, the frames after it made their float32 again up to the cap
      expect(w.made.f32).toBeGreaterThan(240 + 24)
      expect(an.shadowed()[0]).toMatchObject(end === 'a throw' ? { failed: 'the gate failed' } : { gate: { end: end === 'refused' ? 'judged' : end } })
    })
  }

  it('while it runs the read holds at the cap with its room: no frame is read without its float32, no shot read twice', async () => {
    // A (0 to 199) let go at its gate: 40 frames in hand and alive, the room 90; the read goes on to 240 less both
    w.gate = { frames: 90, only: 0, during: async () => { await pause(30) } }
    let go = false
    w.during = async (j) => { if (j.a === 0) await until(() => go) }
    const { an } = await start([[0, 199], ...run(200, 100, 4)])
    await reach('the first shot linked, the read at the cap', () => judgedAt(0) !== undefined && w.readTo === 239)
    go = true
    await reach('every shot judged', () => an.log().length === 5)
    // (the read in chunks of 24: 40 + 4 x 24, one more would pass 240 less the room)
    expect(an.rooms()[0]).toMatchObject({ before: 240, dropped: 200, alive: 40, most: 136 })
    expect(w.judged.filter((j) => j.read2 > 0).map((j) => j.a)).toEqual([])
  })

  it('a shot read again, then gated: its second read\'s part of the cap is given back to the gate\'s room', async () => {
    w.answer = async (n) => { if (n === 236) await until(() => w.readTo >= 241) }
    w.gate = { frames: 60, only: 236, during: async () => { await pause(40) } }
    const { an } = await start([[0, 235], [236, 335], ...run(336, 100, 4)])
    await reach('every shot judged', () => an.log().length === 6)
    expect(judgedAt(236)).toMatchObject({ read2: 100 })
    const r = an.rooms()[0]!
    expect(r.most + r.frames).toBeLessThanOrEqual(240)
    expect(r.most).toBeGreaterThan(240 - 60 - 24)
  })

  it('no stand-in wait or second read for a shot the gate judged; one for a shot it did not judge', async () => {
    w.gate = { frames: 30 }
    const judged = await start(run(0, 100, 3), {}, [100])
    await reach('every shot judged', () => judged.an.log().length === 3)
    expect(w.again).toEqual([])
    for (const an of started.splice(0)) await an.stop()
    Object.assign(w, { gate: { frames: 30, end: 'failed' }, again: [], judged: [] })
    const failed = await start(run(0, 100, 3), {}, [100])
    await reach('every shot judged', () => failed.an.log().length === 3)
    expect(w.again).toEqual([[100, 123], [124, 147], [148, 171], [172, 195], [196, 199]])
  })

  it('the deadline and the time guard follow the play head', async () => {
    const asked: { due: boolean, inTime: boolean }[] = []
    const ms = (f: number) => (f * 1001) / 24
    w.gate = {
      frames: 30,
      during: async (j) => {
        if (j.a !== 1000) return
        const ask = j.ask!
        // (a kind no gate measured here: the prior, 60 ms a frame; the made-up gates before took 1 ms each)
        const k = { count: 100, moving: 2, proofs: 1 }
        asked.push({ due: ask.due(), inTime: ask.inTime(k) })
        // playing, the shot 3 s ahead: its gate of 100 frames at 60 ms a frame (6 s) cannot end in time
        started[0]!.tell({ ms: ms(1000) - 3000, playing: true })
        asked.push({ due: ask.due(), inTime: ask.inTime(k) })
        // 1 s ahead: due
        started[0]!.tell({ ms: ms(1000) - 1000, playing: true })
        asked.push({ due: ask.due(), inTime: ask.inTime(k) })
        // paused: the gate waits for nothing
        started[0]!.tell({ ms: ms(1000) - 1000, playing: false })
        asked.push({ due: ask.due(), inTime: ask.inTime(k) })
      },
    }
    const { an } = await start(run(0, 100, 12))
    await reach('the shot from 1000 judged', () => an.log().some((x) => x.a === 1000))
    expect(asked).toEqual([{ due: true, inTime: true }, { due: true, inTime: false }, { due: false, inTime: false }, { due: true, inTime: true }])
  })

  // the layouts of the cases that go on to the end (9a029d5), each shot gated: every shot judged, the cap held
  const layouts: [string, [number, number][]][] = [
    ['a shot longer than the cap, and one longer than the analyst holds', [[0, 99], [100, 399], [400, 499], [500, 899], ...run(900, 100, 3)]],
    ['shots of exactly 240 and 241 frames, one after another', [[0, 239], [240, 480], [481, 720], [721, 961], ...run(962, 100, 2)]],
    ['a run of very short shots between linked ones', [[0, 99], ...run(100, 3, 100), ...run(400, 5, 40), [600, 799]]],
    ['the shots read past the cap, a hole read again', [[0, 235], [236, 335], [336, 535], ...run(536, 100, 2)]],
  ]
  for (const [name, shots] of layouts) {
    for (const frames of [1, 70, 97]) {
      it(`goes on to the end, a gate of ${frames} frames on every shot linked: ${name}`, async () => {
        w.gate = { frames, during: () => pause(2) }
        if (name.includes('hole')) w.answer = async (n) => { if (n === 236) await until(() => w.readTo >= 241) }
        const { an } = await start(shots)
        await reach('every shot judged', () => shots.every(([a]) => an.log().some((x) => x.a === a)), 10_000)
        expect(an.rooms().length).toBeGreaterThan(0)
        for (const r of an.rooms()) expect(r.most + r.frames).toBeLessThanOrEqual(240)
        expect(w.peak.float32).toBeLessThanOrEqual(240)
      })
    }
  }

  it('a seek forward and one back while a gate runs: the analysis reaches the end', async () => {
    let back = false
    w.gate = { frames: 70, during: async (j) => { if (j.a === 0 || (j.a === 1056 && !back)) await until(() => !j.wanted()) } }
    const { an } = await start(run(0, 96, 20))
    await reach('the first gate running', () => judgedAt(0)?.atRoom !== undefined)
    an.tell({ ms: 40_040, playing: false })
    await reach('the shot after the seek gated', () => judgedAt(1056)?.atRoom !== undefined)
    back = true
    an.tell({ ms: 0, playing: false })
    await reach('every frame analysed', () => an.stats().share === 1)
    expect(w.peak.float32).toBeLessThanOrEqual(240)
  })
})

// (the review of 8b) The time guard and what the gates teach it, and the gates' stats
describe('(the review of 8b) the time guard of the whole shot, what each end teaches it, the stats', () => {
  const ms = (f: number) => (f * 1001) / 24
  // 3: the WHOLE shot: 100 frames at the prior (60 ms) is 6 s, 50 frames 3 s
  it('6 s before the shot is due (4.5 s past the bound): a gate of 100 frames at 60 ms does not end in time; one of 50 does', async () => {
    const asked: boolean[] = []
    w.gate = {
      frames: 30,
      during: async (j) => {
        if (j.a !== 1000) return
        started[0]!.tell({ ms: ms(1000) - 6000, playing: true })
        asked.push(j.ask!.inTime({ count: 100, moving: 2, proofs: 1 }), j.ask!.inTime({ count: 50, moving: 2, proofs: 1 }))
        started[0]!.tell({ ms: ms(1000) - 6000, playing: false })
      },
    }
    const { an } = await start(run(0, 100, 12))
    await reach('the shot from 1000 judged', () => an.log().some((x) => x.a === 1000))
    expect(asked).toEqual([false, true])
  })

  // 5: a gate cut at the deadline after 300 ms a frame (30 s over its 100 frames read): the guard takes its kind at that
  // from then on, so the next shot of the kind, 10 s ahead (8.5 s past the bound), is not gated (100 frames at the prior
  // would be 6 s); a gate that ended otherwise (left, failed) teaches nothing
  for (const [end, inTime] of [['deadline', false], ['left', true], ['failed', true]] as const) {
    it(`a gate of 300 ms a frame that ended '${end}': the next shot of its kind ${inTime ? 'still in time at the prior' : 'not in time'}`, async () => {
      const asked: boolean[] = []
      w.gate = { frames: 30, only: 0, end, cost: { wallMs: 30_000, frames: 100 } }
      w.during = async (j) => {
        if (j.a !== 1000) return
        started[0]!.tell({ ms: ms(1000) - 10_000, playing: true })
        asked.push(j.ask!.inTime({ count: 100, moving: 1, proofs: 0 }))
        started[0]!.tell({ ms: ms(1000) - 10_000, playing: false })
      }
      const { an } = await start(run(0, 100, 12))
      await reach('the shot from 1000 judged', () => an.log().some((x) => x.a === 1000))
      expect(an.stats().shadow.gate.ends).toEqual({ [end]: 1 })
      expect(asked).toEqual([inTime])
    })
  }

  // the stats: the gate's ms and frames apart from the linking's (whose mean decides `behind`), the outputs held, the
  // ms a frame by kind of the gates judged
  // (held1) the shot whose record holds its outputs 0, 2, 5, 9 and 11, its gate holding 0, 1 and 2: 2 held by both, 3
  // by the record only, 1 by the tab only; the shots whose record holds nothing are not counted
  it('the outputs held by the record and by the tab\'s gate, beside each other', async () => {
    w.gate = { frames: 30, held: 3 }
    const { an } = await start(run(0, 100, 3), {}, [], new Map([[100, [0, 2, 5, 9, 11]]]))
    await reach('every shot judged', () => an.log().length === 3)
    const s = an.stats()
    expect(s.shadow.gate).toMatchObject({ ends: { judged: 3 }, held: 9, heldBeside: { shots: 1, both: 2, record: 3, tab: 1 } })
  })

  it('the gate\'s ms a frame counted apart from the linking\'s; the outputs held summed; ms a frame by kind', async () => {
    w.gate = { frames: 30, held: 2, cost: { wallMs: 'measured' }, during: () => pause(100) }
    const { an } = await start(run(0, 100, 3))
    await reach('every shot judged', () => an.log().length === 3)
    const s = an.stats()
    expect(s.shadow.gate).toMatchObject({ ends: { judged: 3 }, held: 6 })
    // 100 ms a gate of 100 frames: about 1 ms a frame (a timer of 100 ms read 99.8 once), the linking's own (made up:
    // no work) far under it
    expect(s.perFrame.gate).toBeGreaterThanOrEqual(0.9)
    expect(s.perFrame.gate).toBeLessThan(20)
    expect(s.perFrame.shadow).toBeLessThan(0.5)
    expect(Object.keys(s.shadow.gate.perFrame)).toEqual(['1 moving'])
    expect(s.shadow.gate.perFrame['1 moving']).toBe(s.perFrame.gate)
  })
})

// (verify8b) the deadline's floor is over the frames the gate READ, not the shot's: 15 s over 25 frames read is 600 ms a
// frame (60 s for the next 100); over the shot's 100 it would be 150 (15 s); 40 s before the next shot is due
describe('(verify8b) the analyst hands gateLearn the frames read', () => {
  const ms = (f: number) => (f * 1001) / 24
  it('a deadline after 25 of 100 frames read at 15 s: the next shot of 100 frames not in time 40 s ahead', async () => {
    const asked: boolean[] = []
    w.gate = { frames: 30, only: 0, end: 'deadline', cost: { wallMs: 15_000, frames: 25 } }
    w.during = async (j) => {
      if (j.a !== 1000) return
      started[0]!.tell({ ms: ms(1000) - 40_000, playing: true })
      asked.push(j.ask!.inTime({ count: 100, moving: 1, proofs: 0 }))
      started[0]!.tell({ ms: ms(1000) - 40_000, playing: false })
    }
    const { an } = await start(run(0, 100, 12))
    await reach('the shot from 1000 judged', () => an.log().some((x) => x.a === 1000))
    expect(an.stats().shadow.gate.ends).toEqual({ deadline: 1 })
    expect(an.stats().shadow.gate.perFrame).toEqual({ '1 moving': 600 })
    expect(asked).toEqual([false])
  })
})
