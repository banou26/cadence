/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { GateAsk } from '../../src/analyse/shadow.ts'
import type { Make } from '../../src/gate/attempt.ts'
import type { GateCard, Job, Read } from '../../src/gate/card.ts'
import type { Track } from '../../src/record/track.ts'
import type { Kind } from '../../src/source/index.ts'
import type { Scouted } from '../../src/scout/index.ts'

import { ANOTHER_KIND, cellWeights, F32_FRAME, gateShot, linkable, LONGEST, mayJoin, piecesOf, release, scoutCells, secondaryOf, shadowOn, stageOf, stationaryConflict } from '../../src/analyse/shadow.ts'
import { sharesPlan } from '../../src/gate/order.ts'
import { storage } from '../../src/device.ts'
import { attemptBytes, RANGE } from '../../src/gate/attempt.ts'
import { callsOf } from '../../src/gate/drag.ts'
import { H, W } from '../../src/host.ts'
import { instantsOf, nearest } from '../../src/record/timeline.ts'
import { attemptOf, inputsOf, parse, stringify, withShot } from '../../src/record/index.ts'
import { measuredOf } from '../../src/analyse/measured.ts'
import { playOf, START } from '../../src/play/setting.ts'
import { AUTO_CARRY } from '../../src/gate/holds.ts'
import { decide, DEFAULT } from '../../src/gate/policy.ts'
import { engine } from '../../src/render/index.ts'
import { recorder } from '../render/recorder.ts'

const pan = (count: number, px = 2): Track => ({
  model: 'translation', support: 0.5, size: [H, W], frames: count,
  matrices: Float64Array.from({ length: 9 * count }, (_, i) => (i % 9 === 2 ? px * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)),
})

it('requires three directly aligned moves to confirm a burst contradicted by stationary drawings', () => {
  const track = pan(80, 0.25)
  for (let n = 0; n < track.frames; n++) track.matrices![9 * n + 2] = 0.25 * n + 18 * Math.min(32, n)
  const still: Track = { model: 'identity', support: 0.1, size: [H, W], frames: 80 }
  const tracks = [still, track]
  const plan = sharesPlan(tracks, 80)
  const slow = new Set(Array.from({ length: 47 }, (_, i) => 32 + i))
  const held = { proven: 600_000, follows: 16_000 }, moved = { proven: 0, follows: 60_000 }
  const got = plan.others[0]!.picks.map(() => ({ sides: [moved, held] }))
  const check = () => stationaryConflict(tracks, plan, slow, [{ track: 0, got }])
  expect(check()).toBe(true)
  // Confirmations need not fall on the eight colour samples. The slow tail
  // has many matches but none distinguishes the proposed burst from a hold.
  for (const n of [2, 5, 8]) expect(plan.others[0]!.picks).not.toContain(n)
  slow.add(2)
  expect(check()).toBe(true)
  slow.add(5)
  expect(check()).toBe(true)
  slow.add(8)
  expect(check()).toBe(false)
  slow.delete(8)
  expect(stationaryConflict(tracks, plan, slow, [{ track: 1, got }])).toBe(false)
  got[3]!.sides[1] = moved
  expect(check()).toBe(false)
  got[3]!.sides[1] = { proven: 60_000, follows: 60_000 }
  expect(check()).toBe(false)
  got[3]!.sides[1] = { proven: 15, follows: 0 }
  expect(check()).toBe(false)
})

it('requires stationary evidence on at least three distinct steps', () => {
  const tracks: Track[] = [pan(4), { model: 'identity', support: 1, size: [H, W], frames: 4 }]
  const plan = sharesPlan(tracks, 4)
  const got = plan.others[0]!.picks.map(() => ({ sides: Array(2).fill({ proven: 400_000, follows: 0 }) }))
  expect(got).toHaveLength(2)
  expect(stationaryConflict(tracks, plan, new Set(), [{ track: 1, got }])).toBe(false)
})

it('rejects a collapsed motion without losing the next shot or retaining its grids', async () => {
  const r = recorder({ timestamps: true })
  Object.assign(r.device, { limits: { maxBufferSize: 1 << 26 } })
  let fault = false
  const shadow = await shadowOn(r.g, {
    config: { codec: '' }, units: [], data: async () => new Uint8Array(),
    planes: () => ({ close() {}, keyBefore: () => 0, untilClosed: (p) => p, range: async () => { throw new Error('unexpected read') } }),
  }, () => {
    if (fault) r.g.uncaptured.push('device error')
    fault = false
    return undefined
  }, { native: true, local: true })
  const frames = Array.from({ length: 4 }, () => storage(r.g.device, 16))
  const read = (a: number, scale: number, x = 4) => {
    const shot: Scouted = {
      n: 4, stride: 1, verdict: 'goes on', waits: 0, submits: 0, awaited: 0, longestSubmit: 0,
      ms: { wall: 0, gpu: {} }, noise: { tau: 0.02, stepped: false, picks: [], moves: [], gains: [], rounds: [] },
      pairs: [0, 1, 2].map((q) => ({
        a: q, b: q + 1, skipped: false, B: 50000,
        candidates: [
          { model: 'identity', support: 20000, matrix: [1, 0, 0, 0, 1, 0, 0, 0, 1] },
          { model: 'similarity', support: 40000, matrix: [scale, 0, x, 0, scale, 0, 0, 0, 1] },
        ],
      })),
      cells: [0, 1, 2].map(() => storage(r.g.device, 2 * 32400 * 4)),
    }
    return shadow.judge(a, a + 3, 0, shot, undefined, { f16: frames, f32: frames })
  }
  try {
    for (const bad of [await read(0, 0), await read(4, 1, NaN), await read(8, 1, Number.MAX_VALUE)]) {
      expect(bad).toMatchObject({ stage: 'unreadable', tracks: [] })
      expect(bad.reason).toMatch(/invalid matrix/)
      expect(bad.gate).toBeUndefined()
      expect(bad.deferred).toBeUndefined()
    }
    expect(await read(12, 1)).toMatchObject({ a: 12, b: 15, stage: 'none' })
    expect(r.g.uncaptured).toEqual([])
    fault = true
    expect(await read(16, 0)).toMatchObject({ stage: 'failed', reason: 'could not run: device error' })
  } finally {
    shadow.destroy()
    frames.forEach((f) => f.destroy())
  }
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})

it('a weak motion can challenge an established pan but cannot start a conversion', async () => {
  const lead = pan(40)
  const candidates = [
    { support: 0.001, rigid: true }, { support: 0.0008, rigid: false }, { support: 0.000499, rigid: true },
    { support: 0.0005, rigid: true }, { support: 0.00099, rigid: true }, { support: 0.0007, rigid: true },
  ]
  const tried: number[] = []
  const rival = { ...pan(40, -10), support: 0.0005 }
  const solve = async (i: number) => {
    tried.push(i)
    if (i === 4) return undefined
    return i === 3 ? rival : lead
  }
  expect(await secondaryOf([], candidates, solve)).toEqual([])
  expect(await secondaryOf([{ ...lead, support: 0.004 }], candidates, solve)).toEqual([])
  expect(tried).toEqual([])
  expect(await secondaryOf([lead], candidates, solve)).toEqual([rival])
  expect(tried).toEqual([3, 4, 5])
})

it('keeps two near pans for evidence when three steps diverge at a corner', () => {
  const pan = (steps: number[]): Track => {
    const path = new Float64Array(9 * (steps.length + 1))
    let x = 0
    for (let n = 0; n <= steps.length; n++) {
      path.set([1, 0, x, 0, 1, 0, 0, 0, 1], n * 9)
      x += steps[n] ?? 0
    }
    return { model: 'translation', size: [H, W], frames: steps.length + 1, matrices: path, support: 0.025 }
  }
  const lead = pan(Array(16).fill(10))
  const other = (third: number) => pan([10, 11, 9, 10, third, 10, ...Array(10).fill(10)])
  expect(mayJoin(lead, other(10.99))).toBe(true)
  expect(mayJoin(lead, other(11))).toBe(false)
  expect(mayJoin(lead, lead)).toBe(true)
})

// (wire2) With the shadow off a viewer loads no module of it: the modules the owner's page and the analyst's worker
// load by their static imports (a dynamic import is fetched only when it runs) hold none of the shadow's, which the
// analyst reaches by one dynamic import, made only when its option `shadow` is on.

const WEB = resolve(import.meta.dirname, '..', '..')
const staticOf = (file: string) => {
  const text = readFileSync(file, 'utf8')
  return [...text.matchAll(/^import\s+(?!type\b)[^'"]*?from\s+'([^']+)'|^import\s+'([^']+)'/gm)].map((m) => m[1] ?? m[2]!)
}
const graph = (entry: string) => {
  const seen = new Set<string>()
  const walk = (file: string) => {
    if (seen.has(file)) return
    seen.add(file)
    if (!file.endsWith('.ts')) return
    for (const spec of staticOf(file)) if (spec.startsWith('.')) walk(join(dirname(file), spec.replace(/\?raw$/, '')))
  }
  walk(join(WEB, entry))
  return new Set([...seen].map((f) => f.slice(WEB.length + 1)))
}

describe('the shadow, off', () => {
  it('the page and the analyst\'s worker import none of its modules; the analyst imports it only dynamically', () => {
    const shadow = graph('src/analyse/shadow.ts')
    const own = ['src/analyse/shadow.ts', 'src/wgsl/luma32.wgsl', 'src/gate/evidence.ts', 'src/gate/order.ts', 'src/wgsl/evidence.wgsl', 'src/link/tracks.ts', 'src/link/solve.ts']
    for (const f of own) expect(shadow.has(f)).toBe(true)
    for (const entry of ['play/main.ts', 'src/analyse/worker-entry.ts', 'src/play/worker-entry.ts']) {
      const loaded = graph(entry)
      expect(loaded.size).toBeGreaterThan(10)
      expect(own.filter((f) => loaded.has(f))).toEqual([])
    }
    expect(readFileSync(join(WEB, 'src/analyse/analyst.ts'), 'utf8')).toContain('await import(\'./shadow.ts\')')
  })
})

// (layers switched off, cli.AUTO_LAYERS at e5e9bb3) a shot over one moving track is `layers` by its reason, as the
// oracle's `layers first` is: its order is `repeat` with the switch off
describe('the stage of the order', () => {
  it('layers by the reason, with the switch on or off; the other stages as before', () => {
    expect(stageOf(['layers', 'repeat'], '12.00% of the frame holds still over one moving track')).toBe('layers')
    expect(stageOf(['repeat'], 'layers are switched off: 12.00% of the frame holds still over one moving track')).toBe('layers')
    expect(stageOf(['repeat'], 'layers are switched off: 0.50% of the frame moves on a track of its own over one moving track')).toBe('layers')
    expect(stageOf(['moved', 'repeat'], '0.49% of the frame holds still, under 0.5%: one moving image')).toBe('moved')
    expect(stageOf(['repeat'], 'no moving track was found')).toBe('none')
    expect(stageOf(['repeat'], 'nothing moves faster than 0.49 px a frame, under 0.5: nothing to gain (under a quarter of a pixel between two outputs)')).toBe('slow')
    expect(stageOf(['repeat'], 'no moving track carries 0.5% of the frame (at most 0.49%)')).toBe('under')
  })
})

describe('the shadow\'s longest shot', () => {
  it('links a shot of 240 frames, not one of 241 (its two lumas within the GPU process\'s 8 GiB)', () => {
    expect(LONGEST).toBe(240)
    expect(linkable(240)).toBe(true)
    expect(linkable(241)).toBe(false)
    expect(linkable(241, true)).toBe(true)
    expect(linkable(360, true)).toBe(true)
    expect(linkable(361, true)).toBe(false)
  })
})

// (wire3, the review of 5c6c457, 5) the second read's frames let go when a read is refused at a frame and the frames
// after it came: a hole in the list
describe('the shadow\'s frames let go', () => {
  it('every buffer of lists with holes, the lists emptied, nothing thrown', () => {
    let freed = 0
    const b = () => ({ destroy: () => { freed++ } })
    const f16 = [b(), b()]
    const f32s: ({ destroy: () => void } | undefined)[] = []
    f32s[0] = b()
    f32s[2] = b()
    f32s[3] = b()
    expect(() => release(f16, f32s)).not.toThrow()
    expect(freed).toBe(5)
    expect(f16.length + f32s.length).toBe(0)
  })
})

it('copies the right cell counts before releasing the mapped pair data', () => {
  const counts = Uint32Array.from({ length: 3 * 32400 }, (_, i) => (i * 11) % 17)
  const weights = cellWeights(counts, 32400)
  const expected = Float32Array.from(counts.subarray(32400, 64800), (v) => v / 16)
  counts.fill(0)
  expect(weights).toEqual(expected)
})

// (wire3, the review of 5c6c457, 6) the scout's cells read back in pieces under a cap (the device's maxBufferSize, 256
// MiB, was passed by one read-back from about 2,072 candidates on)
describe('the cells read back in pieces', () => {
  const bytes = 32400 * 4
  const pairs = [2, 1, 3, 2].map((n) => ({ candidates: Array.from({ length: n }, (_, k) => ({ support: k * 8100 })) }))

  it('keeps complete pairs until linking and shares the remaining space with settled regions', async () => {
    const { g: { device }, made, calls } = recorder()
    Object.assign(device, { limits: { maxBufferSize: 3 * bytes } })
    const cells = [storage(device, 3 * bytes), undefined, storage(device, 3 * bytes), storage(device, 2 * bytes)]
    const got = await scoutCells(device, pairs, cells, async () => { throw new Error('unexpected read') }, 10 * bytes)
    expect(got.room).toBe(2 * bytes)
    expect(got.get(0, 1)).toEqual({ buffer: cells[0], support: 8100 })
    expect(got.get(2, 2)).toEqual({ buffer: cells[2], support: 16200 })
    expect(made.every((b) => !b.destroyed)).toBe(true)
    expect(calls.some((s) => s.includes('mapAsync'))).toBe(false)
    got.destroy()
    got.destroy()
    for (const b of made) expect(calls.filter((s) => s === `destroy #${b.id}`)).toHaveLength(1)
  })

  it('counts the whole allocation before pruning and reads only overflow pairs', async () => {
    const { g: { device }, made } = recorder()
    Object.assign(device, { limits: { maxBufferSize: 3 * bytes } })
    const third = storage(device, 3 * bytes)
    new Uint32Array(third.getMappedRange()).fill(4, 2 * 32400)
    const cells = [storage(device, 3 * bytes), undefined, third, storage(device, 2 * bytes)]
    let held = 0
    const got = await scoutCells(device, pairs, cells, async () => { held++ }, 5 * bytes)
    expect(held).toBe(1)
    expect(got.room).toBe(0)
    expect((got.get(2, 2) as Float32Array).every((w) => w === 0.25)).toBe(true)
    expect(got.get(3, 1)).toEqual({ buffer: cells[3], support: 8100 })
    expect(made.map((b) => b.destroyed)).toEqual([true, false, false, true])
    got.destroy()
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  it('releases retained and unread pairs on interruption', async () => {
    const { g: { device }, made } = recorder()
    Object.assign(device, { limits: { maxBufferSize: 3 * bytes } })
    const cells = [storage(device, 2 * bytes), undefined, storage(device, 3 * bytes), storage(device, 2 * bytes)]
    let held = 0
    await expect(scoutCells(device, pairs, cells, async () => { if (++held === 2) throw new Error('seek') }, 2 * bytes)).rejects.toThrow('seek')
    expect(made.every((b) => b.destroyed)).toBe(true)
  })

  it('each piece at most the cap, the pairs in order, those without cells left out', () => {
    const sizes = [5, 0, 4, 3, 0, 6, 1]
    const pieces = piecesOf(sizes, 8)
    expect(pieces).toEqual([[0], [2, 3], [5, 6]])
    for (const p of pieces) expect(p.reduce((x, q) => x + sizes[q]!, 0)).toBeLessThanOrEqual(8)
    expect(piecesOf([0, 0], 8)).toEqual([])
  })
  it('a 240-frame shot of 13 candidates a pair: under 256 MiB a piece', () => {
    const sizes = Array.from({ length: 239 }, () => 13 * 32400 * 4)
    const pieces = piecesOf(sizes, 64 * 1024 * 1024)
    expect(pieces.flat()).toEqual(sizes.map((_, q) => q))
    for (const p of pieces) expect(p.length * 13 * 32400 * 4).toBeLessThanOrEqual(64 * 1024 * 1024)
  })
})

// (wire3) the analyst's own copy of the shadow's longest shot (it does not import the shadow) is the shadow's
describe('the analyst\'s copy of the shadow\'s longest shot', () => {
  it('is LONGEST', async () => {
    const { SHADOW_LONGEST } = await import('../../src/analyse/analyst.ts')
    expect(SHADOW_LONGEST).toBe(LONGEST)
  })
})

// (slice 6, step 8b) The tab's gate of a shot in the shadow (src/analyse/shadow.ts `gateShot`, `fourthRead`) on the
// made-up device (tests/render/recorder.ts) with the engine's own code and a made-up card that takes five outputs a
// batch and reads nothing wrong: the fourth read as the attempt's frames, the room asked and given back on every end,
// every buffer destroyed. What the card computes is held by tests/analyse/shadow.gpu.test.ts.
describe('(step 8b) the gate of a shot in the shadow', () => {
  const COUNT = 20
  const KIND: Kind = { format: 'NV12', matrix: 'bt709' }
  const FIRST = 1000
  const instants = instantsOf(0, 0, Math.round(2.5 * COUNT), [2, 5])
  const ZERO: Read = { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0, carried: 0, badMost: 0, ghostMost: 0, stuckMost: 0, tornMost: 0, carriedMost: 0, bare: [0, 0, 0], pieces: [] }

  type Setup = {
    /** the frame source: each range's frames, their kind; a range from this frame never settles; one refused */
    kind?: Kind, kindAt?: (n: number) => Kind, hangAt?: number, refuseAt?: number, skip?: number
    /** once the range hangs: the viewer seeks away, or the shot comes due */
    onHang?: 'left' | 'due'
    /** the card's submit (from 1) before which `due` turns false, or wanted does; the card throws */
    dueUntil?: number, wantedUntil?: number, cardThrows?: boolean, inTime?: boolean
    /** (the review of 8b) the call output whose dragged pair the card does not give back */
    noPair?: number, edge?: boolean, refuse?: boolean, submitMs?: number
    /** the blocks near a graphic to keep in place */
    zone?: Uint32Array
    /** judged as live Auto's; the carried pixels the card reads at output 6 */
    live?: boolean, carried?: number
  }
  const calls = [...new Set(callsOf(instants.map((t) => nearest(t, COUNT))))]
  const run = async (o: Setup = {}) => {
    const r = recorder({ timestamps: true })
    const rgba = r.g.device.createBuffer({ size: 16, usage: 4 })
    const ranges: [number, number][] = [], puts: number[] = [], rooms: number[] = [], kinds: unknown[] = []
    const zones = new Set<Uint32Array | undefined>(), floors = new Set<number | undefined>()
    let given = 0, submits = 0, abandoned = 0
    let submitMs: number | undefined
    let late: ((n: number, b: GPUBuffer, k: Kind) => void) | undefined
    let hanging = false
    // (the review of 8b) the order of the room, the engine, the card and the room given back; at the room, the
    // buffers made and whether the engine was
    const order: string[] = []
    let atRoom: { made: number, engine: boolean } | undefined
    const make: Make = {
      engine: async (...x) => {
        order.push('engine')
        const e = await engine(...x)
        const put = e.putFromCard
        e.putFromCard = (n, b) => { puts.push(n); put(n, b) }
        return e
      },
      card: async (g, e, opts) => {
        order.push('card')
        submitMs = opts?.submitMs
        if (o.cardThrows) throw new Error('made up: the card failed')
        const own = g.device.createBuffer({ size: 64, usage: 4 })
        const stats = { batches: 0, outputs: 0, submits: 0, waitMs: 0, longestGpu: 0, longestWall: 0, ms: {}, pieces: {}, encoded: {}, longestOf: {}, proofs: 0, calls: 0 }
        const batch = async (jobs: Job[]) => {
          submits++
          await opts?.pace?.()
          const taken = jobs.slice(0, 5)
          for (const j of taken) {
            zones.add(j.plan.kept?.zone)
            floors.add(j.shot.carry)
          }
          for (const j of taken) for (const m of [j.plan.n, ...j.plan.candidates.map((c) => c.m)]) e.layerOf(m)
          stats.batches++
          return taken.map((j) => ({
            ...ZERO, apart: 2e5, ...(calls.includes(j.k!) && j.k !== o.noPair && { drag: [0, 7] as const }),
            ...(o.edge && j.k === 0 && { bare: [16, 24, 8] as const }),
            ...(o.edge && j.k === 4 && { pieces: [{ m: 3, side: 0, start: 64, depth: 12, mismatch: 5, reading: 2, searched: true }] }),
            ...(o.refuse && { badMost: 120 }),
            ...(o.carried && j.k === 6 && { carriedMost: o.carried }),
          }))
        }
        return { batch, destroy: () => own.destroy(), stats, costs: {}, get bytes() { return 64 } } as unknown as GateCard
      },
    }
    const ask: GateAsk = {
      submitMs: o.submitMs,
      instants, span: { frames: [0, COUNT - 1], first: 0, outputs: instants.length },
      inTime: (k) => { kinds.push(k); return o.inTime ?? true },
      due: () => !(hanging && o.onHang === 'due') && (o.dueUntil === undefined || submits < o.dueUntil),
      room: (n) => {
        rooms.push(n)
        order.push('room')
        atRoom = { made: r.made.length, engine: order.includes('engine') }
        return () => { given++; order.push('given') }
      },
    }
    const g = await gateShot({
      g: r.g, count: COUNT, first: FIRST, m: { tracks: [pan(COUNT)], lead: 0, tau: 0.01, kind: o.kind ?? KIND, zone: o.zone, live: o.live }, ask, make, every: 1,
      wanted: () => !(hanging && o.onHang === 'left') && (o.wantedUntil === undefined || submits < o.wantedUntil),
      read: async (first, last, each) => {
        ranges.push([first, last])
        if (first - FIRST === o.refuseAt) return false
        if (first - FIRST === o.hangAt) {
          late = each
          setTimeout(() => { hanging = true }, 20)
          return new Promise<boolean>(() => undefined)
        }
        for (let n = first; n <= last; n++) if (n - FIRST !== o.skip) each(n, rgba, o.kindAt?.(n - FIRST) ?? o.kind ?? KIND)
        return true
      },
      abandon: () => { abandoned++ },
    })
    // a frame of the range given up that comes after the end goes nowhere
    late?.(FIRST + (o.hangAt ?? 0), rgba, KIND)
    rgba.destroy()
    return { g, r, ranges, puts, rooms, given, abandoned, kinds, order, atRoom, submitMs, zones: [...zones], floors: [...floors], alive: r.made.filter((x) => !x.destroyed) }
  }

  it('passes the live player’s shorter submission target without changing the readings', async () => {
    const reference = await run({ edge: true })
    const live = await run({ edge: true, submitMs: 12 })
    expect(reference.submitMs).toBeUndefined()
    expect(live.submitMs).toBe(12)
    expect(live.g.entry).toEqual(reference.g.entry)
  })

  it('looks closer for a held drawing that is carried only in a live shot', async () => {
    const live = await run({ live: true, carried: 17 }), other = await run({ carried: 17 })
    expect([live.floors, other.floors]).toEqual([[AUTO_CARRY], [undefined]])
    // the lead takes 2 px a frame: every second frame has an output 0.4 of a frame away, 0.8 px, and reads a proof
    expect([live.kinds, other.kinds]).toEqual([[{ count: COUNT, moving: 1, proofs: COUNT / 2 }], [{ count: COUNT, moving: 1, proofs: 0 }]])
    expect([live.g.held.map((h) => [h.k, h.check]), other.g.held]).toEqual([[[6, 'carried']], []])
  })

  it('judges every output with the graphic kept in place, and hands its blocks on, converted or refused', async () => {
    const zone = new Uint32Array(256).fill(1)
    const kept = await run({ zone }), refused = await run({ zone, refuse: true })
    expect([kept.zones, refused.zones]).toEqual([[zone], [zone]])
    expect(kept.g.entry!.moved!.zone).toBe(zone)
    expect(refused.g.entry!.tried!.zone).toBe(zone)
    const plain = await run()
    expect(plain.zones).toEqual([undefined])
    expect(plain.g.entry!.moved!.zone).toBeUndefined()
  })

  // (the review of 8b, 1) the room asked BEFORE the attempt allocates anything: at the room, only the test's own RGBA
  // buffer is made, and neither the engine nor the card
  it('the room is asked before the attempt makes anything (no buffer, no engine, no card) and given back after it', async () => {
    const x = await run()
    expect(x.g.end).toBe('judged')
    expect(x.atRoom).toEqual({ made: 1, engine: false })
    expect(x.order).toEqual(['room', 'engine', 'card', 'given'])
  })

  const empty = () => measuredOf({
    media: { name: 'made up', first: FIRST, frames: COUNT, size: [H, W] }, fpsIn: [24, 1], fpsOut: [60, 1],
  })

  it('the tab saves the judged counts, edges and changes, then switches without analysing the shot again', async () => {
    const { g } = await run({ edge: true })
    expect(g.held.map((h) => [h.k, h.check])).toEqual([[0, 'edge'], [4, 'edge']])
    const r = parse(stringify(withShot(empty(), g.entry!)))
    const a = attemptOf(r, r.shots[0]!)!
    const readings = r.shots[0]!.moved!.readings!
    expect(readings.outputs[0]).toEqual([0, [16, 24, 8], []])
    expect(readings.outputs[4]!.slice(1)).toEqual([0, [[0, 12, 2, 5]]])
    expect(readings.changes).toEqual(calls.map((k) => [nearest(instants[k - 1]!, COUNT), 7, 0]))
    expect(a.inputs.map((x) => x.t)).toEqual(instants)
    expect(a.inputs[4]!.counts!.moved).toBe(Math.fround(2e5 / (W * H)))
    const d = decide(a, a.inputs, DEFAULT)
    expect([d.verdict, d.why, d.fell]).toEqual([g.verdict, g.why, g.fell])
    expect(playOf(r, START).numbers).toEqual({ tried: 1, converted: 1, skipped: 2, fellBack: 0 })
    expect(playOf(r, { ...START, value: 'whole' }).shots[0]!.verdict).toBe('repeat')
    expect(playOf(r, { ...START, value: 'keep' }).numbers?.shown).toBe(2)
    expect(playOf(r, { ...START, value: 'each', deep: 10 }).numbers?.skipped).toBe(1)
    expect(playOf(r, { ...START, value: 'none' }).shots[0]!.verdict).toBe('repeat')
  })

  it('a refused shot keeps the attempted tracks and readings, an incomplete run keeps neither', async () => {
    const { g } = await run({ refuse: true })
    expect([g.end, g.verdict, g.fell]).toEqual(['judged', 'repeat', true])
    expect(g.entry!.tried!.readings.outputs.length).toBe(instants.length)
    const r = parse(stringify(withShot(empty(), g.entry!)))
    expect(playOf(r, { ...START, value: 'keep' }).shots[0]!.verdict).toBe('moved')
    for (const o of [{ cardThrows: true }, { inTime: false }, { dueUntil: 2 }, { wantedUntil: 2 }, { refuseAt: 0 }]) {
      expect((await run(o)).g.entry).toBeUndefined()
    }
  })

  // (the review of 8b, 2) the attempt runs under DEFAULT: a dragged pair that did not come back is that output's fault,
  // held, and every output is still scored (with no policy the attempt would fail on it)
  it('under DEFAULT: a call output\'s dragged pair missing is held as its fault, every output scored, the shot judged', async () => {
    const x = await run({ noPair: calls[2] })
    expect([x.g.end, x.g.verdict]).toEqual(['judged', 'moved'])
    expect(x.g.held.map((h) => [h.k, h.check])).toEqual([[calls[2], 'fault']])
    expect(x.g.outputs).toBe(instants.length)
    const reading = x.g.entry!.moved!.readings!
    expect(inputsOf(reading, instants, COUNT)[calls[2]!]!.fault).toBe(x.g.held[0]!.why)
    const film = parse(stringify(withShot(empty(), x.g.entry!)))
    for (const value of ['keep', 'whole', 'none'] as const) {
      expect(playOf(film, { ...START, value }).shots[0]!.verdict).toBe('repeat')
    }
    expect(x.alive).toEqual([])
  })

  it('native planes use the full 16 bit store and reserve its bytes', async () => {
    const x = await run({ kind: { format: 'I420', matrix: 'bt709', native: true } })
    const shot = { tracks: [pan(COUNT)], lead: 0, tau: 0.01, count: COUNT, instants }
    const bytes = attemptBytes({ g: x.r.g, source: 'reference' }, shot, { fill: 'own' }).bytes
    expect(x.g.end).toBe('judged')
    expect(x.g.bytes.estimate).toBe(bytes)
    expect(x.rooms).toEqual([Math.ceil(bytes / F32_FRAME)])
    expect(x.alive).toEqual([])
  })

  it('refuses an RGBA copy in a native plane read even with the same format and matrix', async () => {
    const frame = { format: 'I420', matrix: 'bt709' } as const
    const kind = { ...frame, native: true } as const
    const x = await run({ kind, kindAt: (n) => n === 10 ? frame : kind })
    expect(x.g.end).toBe('kind')
    expect(x.puts).not.toContain(10)
    expect([x.given, x.alive]).toEqual([1, []])
  })

  // (the review of 8b, 4) the kind is the format AND the matrix
  it('a frame of the third read\'s format in another matrix: \'kind\'', async () => {
    const x = await run({ kindAt: (n) => (n === 10 ? { format: 'NV12', matrix: 'smpte170m' } : KIND) })
    expect([x.g.end, x.g.why]).toEqual(['kind', `not judged: ${ANOTHER_KIND}`])
    expect(x.puts).not.toContain(10)
    expect([x.given, x.alive]).toEqual([1, []])
  })

  it('judged: the fourth read in ranges of 8 in order, each frame put from the card once; the room asked for the bytes and given back', async () => {
    const x = await run()
    expect([x.g.end, x.g.verdict, x.g.why]).toEqual(['judged', 'moved', 'moved'])
    expect(x.ranges[0]![0]).toBe(FIRST)
    x.ranges.forEach(([f, l], i) => {
      expect(l - f + 1).toBeLessThanOrEqual(RANGE)
      if (i) expect(f).toBe(x.ranges[i - 1]![1] + 1)
    })
    expect(x.ranges.at(-1)![1]).toBe(FIRST + COUNT - 1)
    expect([...x.puts].sort((a, b) => a - b)).toEqual(Array.from({ length: COUNT }, (_, n) => n))
    const shot = { tracks: [pan(COUNT)], lead: 0, tau: 0.01, count: COUNT, instants }
    const bytes = attemptBytes({ g: x.r.g, source: 'tab' }, shot, { fill: 'own' }).bytes
    expect(x.rooms).toEqual([Math.ceil(bytes / F32_FRAME)])
    expect([x.g.room, x.g.bytes.estimate, x.given]).toEqual([x.rooms[0], bytes, 1])
    expect(x.kinds).toEqual([{ count: COUNT, moving: 1, proofs: 0 }])
    // every output scored (DEFAULT: dragged at skip), as counts
    expect([x.g.outputs, x.g.between, x.g.rows]).toEqual([instants.length, instants.filter((t) => t !== Math.floor(t)).length, instants.filter((t) => t !== Math.floor(t)).length])
    expect(x.g.kind).toEqual(KIND)
    expect(x.alive).toEqual([])
  })

  it('another kind than the third read\'s: \'kind\', with its words; the room given back, every buffer destroyed', async () => {
    const x = await run({ kindAt: (n) => (n === 10 ? { format: 'I420', matrix: 'bt709' } : KIND) })
    expect([x.g.end, x.g.verdict, x.g.why]).toEqual(['kind', 'repeat', `not judged: ${ANOTHER_KIND}`])
    expect(x.puts).not.toContain(10)
    expect([x.rooms.length, x.given, x.alive]).toEqual([1, 1, []])
  })

  it('a range refused: \'unreadable\'; the room given back', async () => {
    const x = await run({ refuseAt: 8 })
    expect([x.g.end, x.g.why]).toEqual(['unreadable', 'not judged: the fourth read was refused'])
    expect([x.given, x.alive]).toEqual([1, []])
  })

  it('a range that never settles: given up once no longer wanted, \'left\'; its source abandoned, everything destroyed, the room given back', async () => {
    const x = await run({ hangAt: 8, onHang: 'left' })
    expect([x.g.end, x.g.why]).toEqual(['left', 'not judged: no longer wanted'])
    expect([x.abandoned, x.given, x.alive]).toEqual([1, 1, []])
    // its frames that come after: none put
    expect(x.puts.filter((n) => n >= 8)).toEqual([])
    const y = await run({ hangAt: 16, onHang: 'due' })
    expect([y.g.end, y.abandoned, y.given, y.alive]).toEqual(['deadline', 1, 1, []])
  })

  it('a range that gave fewer frames than asked: \'unreadable\'', async () => {
    const x = await run({ skip: 12 })
    expect([x.g.end, x.g.why]).toEqual(['unreadable', 'not judged: the fourth read gave 7 of its 8 frames'])
    expect([x.given, x.alive]).toEqual([1, []])
  })

  it('the deadline while it runs: \'deadline\' with its words; the room given back', async () => {
    const x = await run({ dueUntil: 2 })
    expect([x.g.end, x.g.why]).toEqual(['deadline', 'not judged: the shot came due before its gate ended'])
    expect([x.rooms.length, x.given, x.alive]).toEqual([1, 1, []])
  })

  it('no longer wanted while it runs: \'left\'; the room given back', async () => {
    const x = await run({ wantedUntil: 2 })
    expect([x.g.end, x.g.why]).toEqual(['left', 'not judged: no longer wanted'])
    expect([x.given, x.alive]).toEqual([1, []])
  })

  it('the card fails: \'failed\' with its words; the room given back', async () => {
    const x = await run({ cardThrows: true })
    expect([x.g.end, x.g.why]).toEqual(['failed', 'not judged: made up: the card failed'])
    expect([x.given, x.alive]).toEqual([1, []])
  })

  it('its time would not end before the shot is due: \'behind\', no room asked, nothing made; due already: \'deadline\'', async () => {
    const x = await run({ inTime: false })
    expect([x.g.end, x.g.why, x.rooms, x.r.made.length]).toEqual(['behind', 'not judged: its gate would not end before the shot is due', [], 1])
    const y = await run({ dueUntil: 0 })
    expect([y.g.end, y.rooms, y.kinds]).toEqual(['deadline', [], []])
  })
})
