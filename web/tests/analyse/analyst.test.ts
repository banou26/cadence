import type { Shot } from '../../src/record/index.ts'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test'

import { analyst, BUDGET } from '../../src/analyse/analyst.ts'
import { outputsIn } from '../../src/record/index.ts'
import { stepOf } from '../../src/record/timeline.ts'

// The analyst's memory rules with the shadow on (wire3's repairs of cut 2), under Node: the analyst itself, its GPU work
// made up. The frame source hands on each frame (its RGBA "on the card", then its half luma), the cut scan finds the
// cuts it is told, the scout sends every shot on, and the shadow makes a float32 luma per frame and links a shot from
// the kept luma when every frame of it has one, else reads it again (its own half and float32 luma, held while it links).
// Every buffer is counted alive until let go: a kept frame the shadow uses after the analyst let it go is an error; the
// float32 frames alive (kept and a second read's own) and the half ones are counted together too (`float32`, `half`).
// The numbers the rules hold are written out (240, not F32_KEPT): a test that read the constant would follow it.

type Buf = { tag: string, frame: number, live: boolean, destroy: () => void }
type Judged = { a: number, b: number, wanted: () => boolean, live: number, kept: number, read2: number, made: number }

const w = vi.hoisted(() => {
  const world = {
    cuts: new Set<number>(),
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
    card: {},
    buffer: (tag: string, frame: number): Buf => {
      const keys = [tag, ...(tag.endsWith('f32') ? ['float32'] : tag.endsWith('f16') ? ['half'] : [])]
      for (const k of keys) {
        world.live[k] = (world.live[k] ?? 0) + 1
        world.peak[k] = Math.max(world.peak[k] ?? 0, world.live[k]!)
      }
      world.made[tag] = (world.made[tag] ?? 0) + 1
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
}))
vi.mock('../../src/analyse/probe.ts', () => ({ PROBE: 12, probeShot: () => Array.from({ length: 12 }, (_, k) => w.buffer('probe', k)) }))
vi.mock('../../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: true, ran: true, off: [], ms: 1 }) }))
vi.mock('../../src/play/mkv.ts', () => ({ feedOfMkv: async () => ({ units: [], config: { codec: 'fake' }, index: {} }) }))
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
      push: () => {
        if (waiting >= 6) throw new Error('more than AHEAD frames given')
        const k = given++, n = first + k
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
    into?: (n: number, b: Uint8Array, row: unknown, kind: unknown) => void
    onCard?: (n: number, rgba: unknown, kind: unknown) => void
  }) => ({
    range: async (first: number, last: number) => {
      // (awaited only when set: the other tests' reads keep their timing)
      if (w.reading) await w.reading(first)
      const luma: Buf[] = []
      for (let n = first; n <= last; n++) {
        if (w.frame) await w.frame(n)
        const held = options.gate?.()
        if (held) await held
        const kind = { format: 'NV12', matrix: 'bt709' }
        options.into?.(n, new Uint8Array(4), [0.299, 0.587, 0.114], kind)
        w.onCard = n
        options.onCard?.(n, w.card, kind)
        luma.push(w.buffer('f16', n))
        w.readTo = Math.max(w.readTo, n)
      }
      return { first, last, verdict: 'frames', luma, rgba: new Map(), rejected: [], failed: [], passes: 1, flushed: [], ms: { decode: 0, copy: 0, check: 0, luma: 0, lumaGpu: 0, wall: 0, frames: last - first + 1, reads: 1 } }
    },
    close: () => undefined,
    keyBefore: (n: number) => n - (n % 48),
  }),
}))
// as src/analyse/shadow.ts: a shot over 240 frames is `long` (nothing read); one whose every frame has its float32 luma
// kept is linked from it; any other is read again, its own two lumas held while it links; given up once not wanted
vi.mock('../../src/analyse/shadow.ts', () => ({
  shadowOn: async () => ({
    luma32: () => w.buffer('f32', w.onCard),
    judge: async (a: number, b: number, _base: number, _s: unknown, wanted: () => boolean, kept?: { f16: Buf[], f32: (Buf | undefined)[] }) => {
      const count = b - a + 1
      const j: Judged = { a, b, wanted, live: w.live.f32 ?? 0, kept: kept?.f32.filter(Boolean).length ?? 0, read2: 0, made: 0 }
      w.judged.push(j)
      const out = (stage: string) => ({ a, b, stage, reason: stage, tracks: [], ms: { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: { read2: j.read2, read3: 0, kept: stage === 'long' ? 0 : count }, longestGpu: 0, paced: { submits: 0, paced: 0 } })
      if (count > 240) return out('long')
      const made0 = w.made.f32 ?? 0
      const own = !(kept && kept.f16.length === count && kept.f32.length === count && kept.f32.every((x) => x))
      const read: Buf[] = []
      const used = () => { for (const x of own ? [] : [...kept!.f16, ...kept!.f32 as Buf[]]) if (!x.live) w.errors.push(`${x.tag} of frame ${x.frame} used after it was let go`) }
      if (own) for (let k = 0; k < count; k++) read.push(w.buffer('read2 f16', a + k), w.buffer('read2 f32', a + k))
      j.read2 = own ? count : 0
      used()
      try {
        await w.during?.(j)
      } finally {
        used()
        for (const x of read) x.destroy()
        j.made = (w.made.f32 ?? 0) - made0
      }
      return out(wanted() ? 'none' : 'left')
    },
    destroy: () => undefined,
  }),
}))

const FPS: [number, number] = [24000, 1001]
/** The reference's record of a file cut in these shots, each sent on to the linking and none attempted. */
const oracleOf = (shots: [number, number][]) => {
  const frames = shots.at(-1)![1] + 1
  const step = stepOf(FPS, [60000, 1001])
  return JSON.stringify({
    kind: 'cadence-record', version: 2, made: { by: 'reference', commit: 'fake', run: 'fake' },
    media: { name: 'fake', first: 0, frames, size: [1080, 1920] }, fpsIn: FPS, fpsOut: [60000, 1001],
    shots: shots.map(([a, b]) => ({ frames: [a, b], ...outputsIn(a, b, frames, step), verdict: 'repeat', why: 'none' })),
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
const start = async (shots: [number, number][], o: Partial<Parameters<typeof analyst>[0]> = {}) => {
  w.cuts = new Set(shots.map(([a]) => a))
  const entries: Shot[] = [], ended: string[] = []
  const an = await analyst({
    bytes: { size: 0, read: async () => new Uint8Array(0) }, oracle: oracleOf(shots), shadow: true, waits: { link: 0, attempt: 0 },
    entry: (s) => { entries.push(s) }, ended: (why) => { ended.push(why) }, ...o,
  })
  started.push(an)
  return { an, entries, ended }
}
const judgedAt = (a: number) => w.judged.find((j) => j.a === a)
const held = (an: Analyst) => an.stats().luma.held

beforeEach(() => {
  Object.assign(w, { all: [], live: {}, peak: {}, made: {}, errors: [], readTo: -1, onCard: -1, judged: [], reading: undefined, beforeScout: undefined, answer: undefined, frame: undefined, during: undefined, stopping: false })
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
