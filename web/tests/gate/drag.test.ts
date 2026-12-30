import { describe, expect, it } from 'vite-plus/test'

import type { Costs } from '../../src/gate/card.ts'
import type { Shot } from '../../src/gate/follows.ts'
import type { Plan } from '../../src/render/host.ts'
import type { Size } from '../../src/source/size.ts'
import type { Image } from './drag-model.ts'

import { batchOf, BLOCK_DONE, callWordsAt, cardBytes, DETAIL, DONE, DRAG_FIRST, estOf, gateOn, gatePipes, learn, MOST_OUTPUTS, nextSubmit, RECENT, RESULT_WORDS, RESULTS, spanOf, unitsOf } from '../../src/gate/card.ts'
import { CALL_PASSES, CALL_RAN, callsOf, closes, DETAIL_ROWS, DRAGGED_AT, GROUP, gridOf, JUDGED_AT, MOST_CALLS, PEAK, R, RECORD, slotOf, sourceBand, spreadOf, SPECTRUM_BYTES, standardCalls, STRIDE, SURFACE_BYTES, TEXTURED_PIXELS, TEXTURE_AT, TILE, TILE_COLS, TILE_ROWS, TILES } from '../../src/gate/drag.ts'
import { AIM, CAP, FIRST } from '../../src/gate/submits.ts'
import { STEP } from '../../src/pace.ts'
import { f32, H, W } from '../../src/host.ts'
import { checkedAt, instantsOf, nearest, stepAt } from '../../src/record/timeline.ts'
import { matrixOf } from '../../src/record/track.ts'
import { engine } from '../../src/render/index.ts'
import { units16 } from '../../src/source/host.ts'
import { still, translation } from '../render/plans.ts'
import { recorder } from '../render/recorder.ts'
import { compareCall, GOLDEN_TILE, NEAR, NEAR_PIXELS } from './drag-compare.ts'
import { decideTile, detailOf, draggedOf, fold, poolAt, texturedOf, topsOf } from './drag-model.ts'
import { caseOf, GATE_CASES } from './gate-golden.ts'

// (slice 6, step 7) `dragged` (evaluate.dragged, ev:290-313, and the lines of made_up that call it, ev:561-563), what the
// Mac can hold: the tiles' places, which outputs a call takes and where it closes, the model of a call on made-up tiles
// and its every bound (tests/gate/drag-model.ts, what src/wgsl/drag.wgsl is read against), the planner's new pieces,
// the card's calls and results on a made-up card, and the comparison of a call's tiles the GPU test makes. What the card
// computes is held by tests/gate/gate.gpu.test.ts.

it('uses only the source frequencies available on each axis, counting the Nyquist bin once', () => {
  for (const size of [undefined, { width: W, height: H }, { width: 3840, height: 2160 }, { width: 1, height: H }]) {
    expect(sourceBand(size)).toBeUndefined()
  }
  for (const [width, height, x, y, bins] of [
    [426, 240, 28, 28, 57 * 57],
    [720, 480, 48, 56, 97 * 113],
    [1080, 1920, 72, 128, 145 * 256],
    [1920, 800, 128, 94, 256 * 189],
  ] as const) {
    const result = sourceBand({ width, height })
    expect(result).toMatchObject({ x, y })
    expect(result!.minimum).toBeCloseTo(PEAK * TILE * Math.sqrt(bins), 3)
  }
})

describe('the tiles (ev:275): 256 px, half overlapping', () => {
  it('98 at 1,920 x 1,080: 7 rows by 14 columns, 128 px apart; the last column ends at the frame\'s edge, the last row at 1,024', () => {
    const g = gridOf(W, H)
    expect([g.rows, g.cols, g.tiles, TILE_ROWS, TILE_COLS, TILES, STRIDE]).toEqual([7, 14, 98, 7, 14, 98, 128])
    expect([g.origin(0), g.origin(1), g.origin(13), g.origin(14), g.origin(97)]).toEqual([[0, 0], [128, 0], [1664, 0], [0, 128], [1664, 768]])
    expect([g.origin(13)[0] + TILE, g.origin(97)[1] + TILE, DETAIL_ROWS]).toEqual([W, 1024, 1024])
    // (H - TILE) / STRIDE = 6.4: an eighth row would end at 1,152, past the frame
    expect(gridOf(W, 1152).rows).toBe(8)
    expect([gridOf(255, 1080).tiles, gridOf(256, 256).tiles, gridOf(384, 384).tiles]).toEqual([0, 1, 4])
  })

  it('a tile is textured from 656 pixels over 2 tau (656 / 65,536 >= float32(0.01)), strictly over', () => {
    expect(TEXTURED_PIXELS).toBe(656)
    const tau = 0.01, thr = f32(2 * tau)
    const tile = (n: number, v = 1) => Float32Array.from({ length: TILE * TILE }, (_, i) => (i < n ? v : 0))
    expect([texturedOf(tile(656), tau).textured, texturedOf(tile(655), tau).textured]).toEqual([true, false])
    // a value at 2 tau itself is not over it; a negative one counts by its size
    expect([texturedOf(tile(700, thr), tau).count, texturedOf(tile(700, -1), tau).textured]).toEqual([0, true])
  })
})

describe('which outputs a call takes (ev:561-562): k - 2 and k - 1 of one source frame, k of another, whole instants too', () => {
  it('the start of a shot, frames of two and three outputs, a whole instant, the outputs past the end', () => {
    // 2.5 outputs a frame from 24000/1001 to 60000/1001, the first half a frame before the shot (count 6)
    const ts = Array.from({ length: 16 }, (_, k) => (k * 2) / 5 - 0.4)
    const ns = ts.map((t) => nearest(t, 6))
    expect(ns).toEqual([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5])
    // frame 0's three outputs (the first at -0.4, then the whole instant 0): the call at 3 takes outputs 1 and 2 of
    // frame 0 and the first of frame 1; frame 1's two give the call at 5; frame 2's whole instant (output 6, t = 2) is
    // the first of the two the call at 8 takes; nothing after frame 5's first output: the outputs past the end stay
    // frame 5
    expect(callsOf(ns)).toEqual([3, 5, 8, 10, 13])
    expect(ts[6]).toBe(2)
    expect([closes((k) => ns[k]!, 0), closes((k) => ns[k]!, 1), closes((k) => ns[k]!, 4)]).toEqual([false, false, false])
    // a frame of one output: no call closes after it (the two before are of two frames)
    expect(callsOf([0, 0, 1, 2, 2, 3])).toEqual([2, 5])
  })

  it('finds each reversal directly on the even movie grid, including incomplete ends', () => {
    for (const first of [0, 1, 222, 223, 1073741825]) {
      const phase = first % 2
      for (let length = 0; length <= 36; length++) {
        const ns = Array.from({ length }, (_, k) => Math.floor((first + k) / 5 + 0.5))
        const half = ns.filter((_, k) => k % 2 === phase)
        const calls = half.flatMap((n, k) => k >= 2 && n !== half[k - 1] && half[k - 1] === half[k - 2] ? [k * 2 + phase] : [])
        expect([...standardCalls(ns, first)]).toEqual(calls)
      }
    }
  })

  it('at 120 pictures a second: the same instants two fifths apart as at 60, for the change after every drawing', () => {
    const count = 9, slow = instantsOf(0, 0, 22, [2, 5]), fast = instantsOf(0, 0, 43, [1, 5])
    expect([spreadOf(slow), spreadOf(fast), spreadOf(slow.slice(0, 1))]).toEqual([1, 2, 1])
    const taken = (ts: number[]) => {
      const s = spreadOf(ts), ns = ts.map((t) => nearest(t, count))
      return callsOf(ns, s).map((k) => [k - 2 * s, k - s, k].map((j) => ts[j]!))
    }
    const at60 = taken(slow), at120 = taken(fast)
    // The first drawing has just the outputs 0, 0.2 and 0.4, which are not far enough apart.
    expect(at120).toHaveLength(count - 2)
    at120.forEach((ts, i) => [i + 0.8, i + 1.2, i + 1.6].forEach((t, j) => expect(ts[j]).toBeCloseTo(t, 9)))
    // A drawing with two outputs at 60 has its change read from the very same three.
    const odd = at60.filter(([t]) => t! % 1 > 0.5)
    expect(odd).toHaveLength(4)
    for (const ts of odd) expect(at120).toContainEqual(ts)
    for (const s of [1, 2]) for (let k = 2 * s; k < 30; k++) expect(new Set([k - 2 * s, k - s, k].map((j) => slotOf(j, s))).size).toBe(3)
  })

  // A film's first drawing has one output at 48, too few to look back over, and two in the checks for 36. A batch at 48 can
  // be all calls that it has room for.
  it.for([[48, 2, 3, MOST_CALLS], [36, 3, 2, 22]] as const)('at %i pictures a second: three outputs next to each other, for the change after every drawing that has two', ([rate, each, first, most]) => {
    const count = 40, ts = instantsOf(0, 0, each * count, checkedAt(stepAt(rate))), ns = ts.map((t) => nearest(t, count))
    expect(spreadOf(ts)).toBe(1)
    const calls = callsOf(ns)
    expect(calls).toEqual(Array.from({ length: Math.ceil((each * (count - 1) + 1 - first) / each) }, (_, i) => first + each * i))
    for (const k of calls) expect([ns[k - 2], ns[k - 1], ns[k]]).toEqual([ns[k - 1], ns[k]! - 1, ns[k]])
    expect(Math.max(...ts.map((_, a) => calls.filter((k) => a <= k && k < a + MOST_OUTPUTS).length))).toBe(most)
  })

  it.skipIf(!GATE_CASES.length)('every golden case: the calls close where the reference\'s did (CADENCE_GOLDEN)', () => {
    let calls = 0
    for (const name of GATE_CASES) {
      const c = caseOf(name)
      const mine = callsOf(c.instants.map((t) => nearest(t, c.count)))
      expect([name, mine]).toEqual([name, c.drags.map((d) => d.output)])
      calls += mine.length
    }
    console.log(`the calls of ${GATE_CASES.length} cases: ${calls}, each where the reference's closed`)
  })
})

// made-up frames of one tile: a texture of gray values, its copies moved circularly by whole pixels
const texture = (seed: number) => {
  let s = seed
  return Float32Array.from({ length: TILE * TILE }, () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) >>> 8) / 2 ** 24)
}
const moved = (v: Float32Array, dx: number, dy: number): Image => {
  const m = Float32Array.from(v, (_, i) => v[(((Math.floor(i / TILE) - dy) % TILE + TILE) % TILE) * TILE + ((i % TILE - dx) % TILE + TILE) % TILE]!)
  return { w: TILE, h: TILE, c: [m, m, m] }
}

describe('the detail (ev:273-274; gate.wgsl gateDetail)', () => {
  it('the channels\' sum times float32(1 / 3), less the 9 x 9 mean of the pixels inside the frame', () => {
    const w = 12, h = 10
    const plane = (v: number) => Float32Array.from({ length: w * h }, (_, i) => (i === 0 ? v : 0))
    const im: Image = { w, h, c: [plane(f32(0.3)), plane(f32(0.6)), plane(f32(0.9))] }
    const y = f32(f32(f32(f32(0.3) + f32(0.6)) + f32(0.9)) * f32(1 / 3))
    const d = detailOf(im)
    // the corner's window holds 5 x 5 pixels of the frame, (4, 4)'s 9 x 9, (8, 8)'s none of the bright one
    expect([d[0], d[1], d[4 * w + 4], d[8 * w + 8]]).toEqual([f32(y - f32(y / 25)), f32(0 - f32(y / 30)), f32(0 - f32(y / 81)), 0])
    expect(y).not.toBe(f32(f32(f32(0.3) + f32(0.6)) + f32(0.9)) / 3)
    // only the rows asked
    expect(detailOf(im, 3).length).toBe(3 * w)
  })
})

describe('the model of a call (tests/gate/drag-model.ts) on made-up tiles', () => {
  const T = texture(7), tau = 0.01
  it('a motion of (3, 2) the next frame continues: judged, not dragged', { timeout: 60_000 }, () => {
    const d = draggedOf(moved(T, 0, 0), moved(T, 3, 2), moved(T, 6, 4), tau)
    const p = d.tiles[0]!.peaks[0]!
    console.log(`continued: tops ${d.tiles[0]!.peaks.map((q) => q.tops.toFixed(4)).join(' ')}, there ${p.there.toFixed(4)} of ${d.tiles[0]!.most.toFixed(4)}`)
    expect([p.x, p.y, p.judged, p.dragged]).toEqual([3, 2, true, false])
    expect([d.dragged, d.judged]).toEqual([0, 1])
  })

  it('a motion of (3, 2) the next frame takes back: judged and dragged', { timeout: 60_000 }, () => {
    const d = draggedOf(moved(T, 0, 0), moved(T, 3, 2), moved(T, 0, 0), tau)
    const p = d.tiles[0]!.peaks[0]!
    console.log(`taken back: there ${p.there.toFixed(4)} of ${d.tiles[0]!.most.toFixed(4)}`)
    expect([p.x, p.y, p.judged, p.dragged]).toEqual([3, 2, true, true])
    expect([d.dragged, d.judged]).toEqual([1, 1])
  })

  it('a motion to the left and up, folded: (-5, -1)', { timeout: 60_000 }, () => {
    const d = draggedOf(moved(T, 0, 0), moved(T, -5, -1), moved(T, 0, 0), tau)
    expect([d.tiles[0]!.peaks[0]!.x, d.tiles[0]!.peaks[0]!.y, d.dragged, d.judged]).toEqual([-5, -1, 1, 1])
  })

  it('no motion: the peak at the origin is not judged; a flat tile, or one under 2 tau, is not textured: nothing judged', { timeout: 60_000 }, () => {
    const still = draggedOf(moved(T, 0, 0), moved(T, 0, 0), moved(T, 4, 0), tau)
    expect([still.tiles[0]!.peaks[0]!.x, still.tiles[0]!.peaks[0]!.y, still.tiles[0]!.peaks[0]!.judged]).toEqual([0, 0, false])
    const plane = (f: (i: number) => number): Image => {
      const v = Float32Array.from({ length: TILE * TILE }, (_, i) => f(i))
      return { w: TILE, h: TILE, c: [v, v, v] }
    }
    const flat = plane(() => 0.5)
    const d = draggedOf(flat, flat, flat, tau)
    expect([d.tiles[0]!.textured, d.dragged, d.judged]).toEqual([false, 0, 0])
    const faint = (dx: number) => plane((i) => 0.5 + 0.004 * T[((i % TILE - dx + TILE) % TILE) + Math.floor(i / TILE) * TILE]!)
    const f = draggedOf(faint(0), faint(3), faint(0), tau)
    expect([f.tiles[0]!.textured, f.tiles[0]!.peaks[0]!.x, f.dragged, f.judged]).toEqual([false, 3, 0, 0])
  })

  it('a frame under a tile: no tile, (0, 0)', () => {
    const z = () => new Float32Array(255 * 300)
    const small: Image = { w: 255, h: 300, c: [z(), z(), z()] }
    expect(draggedOf(small, small, small, tau)).toEqual({ dragged: 0, judged: 0, tiles: [] })
  })
})

describe('a tile\'s decisions at each bound (ev:307-313; drag.wgsl dragTops, dragDecide)', () => {
  const at = (x: number, y: number) => ((y + TILE) % TILE) * TILE + (x + TILE) % TILE
  // across: 0.01 everywhere, its most 1 far from every peak; a value v at (x, y)
  const acrossOf = (set: [number, number, number][] = []) => {
    const a = new Float32Array(TILE * TILE).fill(0.01)
    a[at(100, 100)] = 1
    for (const [x, y, v] of set) a[at(x, y)] = v
    return a
  }
  it('PEAK: a height of float32(0.08) is judged, the float32 under it not', () => {
    const p = f32(PEAK), under = f32(p - 2 ** -27)
    expect(under).toBeLessThan(p)
    const d = decideTile([1, p, under], [at(1, 0), at(2, 0), at(3, 0)], acrossOf(), true)
    expect(d.peaks.map((q) => q.judged)).toEqual([true, true, false])
  })

  it('the shift: from one pixel on either axis; the origin not; the fold puts 128 at -128', () => {
    const d = decideTile([1, 0.5, 0.5], [at(0, 0), at(0, -1), at(1, 0)], acrossOf(), true)
    expect(d.peaks.map((q) => [q.x, q.y, q.judged])).toEqual([[0, 0, false], [0, -1, true], [1, 0, true]])
    expect([fold(128), fold(127), fold(255), fold(0)]).toEqual([-128, 127, -1, 0])
  })

  it('not textured: nothing judged, whatever the peaks', () => {
    expect(decideTile([1, 0.5, 0.2], [at(1, 0), at(2, 0), at(3, 0)], acrossOf(), false).peaks.map((q) => q.judged)).toEqual([false, false, false])
  })

  it('dragged: there / most(across) strictly under 0.5 top / tops[0]; `there` the circular 3 x 3 at the peak\'s place', () => {
    // tops[0] 1 and two tops of 0.5: the bound is 0.25; across's most is 1
    const just = f32(0.25 - 2 ** -26)
    // (9, 3) and (-11, -2) lie 2 px from their peaks: outside the 3 x 3
    const d = decideTile([1, 0.5, 0.5], [at(5, 0), at(7, 3), at(-9, -2)], acrossOf([[5, 0, 0.6], [8, 4, 0.25], [9, 3, 0.9], [-10, -1, just], [-11, -2, 0.9]]), true)
    expect(d.peaks.map((q) => [q.there, q.dragged])).toEqual([[f32(0.6), false], [0.25, false], [just, true]])
    // the 3 x 3 wraps: a peak at (0, 0) reads (-1, -1)
    expect(poolAt(acrossOf([[-1, -1, 0.7]]), at(0, 0), 1)).toBe(f32(0.7))
  })

  it('a top: no point of its circular 5 x 5 higher (equal is a top), wrapped at the edge; ties the lower index first', () => {
    const w = new Float32Array(TILE * TILE).fill(0)
    w[at(0, 0)] = 1
    w[at(-2, 0)] = 0.9
    w[at(-3, 5)] = 0.8
    w[at(40, 40)] = 0.5
    w[at(42, 40)] = 0.5
    const t = topsOf(w)
    // (-2, 0) lies 2 px from (0, 0) across the edge: no top; the equal pair: both tops, the lower index first
    expect(t.index).toEqual([at(0, 0), at(-3, 5), at(40, 40)])
    expect(t.tops).toEqual([1, f32(0.8), 0.5])
  })
})

// a 5090-like card: every pass measured, the detail 0.05 ms an output, a piece of 14 tiles 0.6 ms
const fast = (): Costs => ({
  patches: { rows: H, ms: 0 },
  prepare: { rows: 1, ms: 0.1 }, pan: { rows: 1, ms: 0.9 }, masks: { rows: H, ms: 0 }, 'stuck 1+0': { rows: H, ms: 0 }, rows: { rows: H, ms: 0 }, windows: { rows: H, ms: 0 },
  'follows 1+0': { rows: H, ms: 0 }, heldRows: { rows: H, ms: 0 }, heldColumns: { rows: H, ms: 0 }, detail: { rows: DETAIL_ROWS, ms: 0.05 }, drag: { rows: GROUP, ms: 0.6 },
})
const room = { aim: AIM, slots: 32, cap: CAP }

describe('the planner\'s new pieces', () => {
  it('an output\'s detail after its own passes, then the call that closes at it: 98 tiles, at most a row of 14 a piece, 2 while unmeasured', () => {
    const units = unitsOf([{ kind: 'pan', prepare: true, detail: true }, { kind: 'pan', prepare: false, detail: true, drag: true }])
    expect(units.filter((u) => u.output === 1).map((u) => [u.kind, u.rows])).toEqual([['pan', 1], ['masks', H], ['stuck', H], ['rows', H], ['windows', H], ['detail', DETAIL_ROWS], ['drag', TILES]])
    const drag = units.at(-1)!
    expect([spanOf(drag, 0, {}, AIM), spanOf(drag, 0, fast(), AIM), spanOf(drag, 84, fast(), AIM), DRAG_FIRST]).toEqual([2, GROUP, TILES - 84, 2])
    expect(spanOf(units.find((u) => u.kind === 'detail')!, 0, {}, AIM)).toBe(FIRST)
    // a slow card: 10 ms a tile, two tiles a piece in the aim
    expect(spanOf(drag, 0, { drag: { rows: 1, ms: 10 } }, AIM)).toBe(2)
    // a fast card: both outputs, their details and the call's seven pieces in one submit
    const s = nextSubmit(units, { unit: 0, y0: 0 }, fast(), room)
    expect(s.next.unit).toBe(units.length)
    expect(s.pieces.filter((p) => units[p.unit]!.kind === 'drag').map((p) => [p.y0, p.rows])).toEqual(Array.from({ length: 7 }, (_, i) => [14 * i, 14]))
  })

  // (the review of step 7, 2) r16 on the 5090: a piece of 14 tiles read about 0.5 ms, the slowest of its last 16 readings
  // 2.9 to 4.8 ms; a call priced as seven stalled pieces (34 ms, over the aim) ended a batch before every call
  it('a call cut in pieces is priced at its typical pieces and one stall: the batch goes on past it', () => {
    const costs: Costs = { ...fast(), drag: { rows: GROUP, ms: 4.8, seen: [...Array.from({ length: 15 }, () => 0.5), 4.8] } }
    const drag = unitsOf([{ kind: 'pan', prepare: true, detail: true }, { kind: 'pan', prepare: false, detail: true, drag: true }]).at(-1)!
    const e = estOf(drag, TILES, costs)
    expect(e.typical).toBeCloseTo(TILES * (0.5 + STEP) / GROUP, 9)
    expect(e.most).toBeCloseTo(e.typical + 4.8 - 0.5, 9)
    // a piece alone as before: its slowest reading
    expect(estOf(drag, GROUP, costs).most).toBeCloseTo(4.8 + STEP, 9)
    // frames 0, 0, 1, 1, 1, 2, 2, 3, 3, 3: calls at outputs 2, 5 and 7, all three in the batch (9 outputs in the aim)
    const frames = [0, 0, 1, 1, 1, 2, 2, 3, 3, 3]
    const units = unitsOf(frames.map((n, k) => ({ kind: 'pan' as const, prepare: k === 0 || n !== frames[k - 1], detail: true, drag: callsOf(frames).includes(k) })))
    expect(units.filter((u) => u.kind === 'drag').map((u) => u.output)).toEqual([2, 5, 7])
    expect(batchOf(units, costs, room)).toBe(9)
  })
})

// a made-up card, `dragged` on: one track moving 2 px a frame over 12 frames, its reading the identity (no proof)
const SHOT: Shot = {
  tracks: [{ model: 'translation', support: 0.5, size: [H, W], frames: 12, matrices: Float64Array.from({ length: 108 }, (_, i) => (i % 9 === 2 ? 2 * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)) }],
  count: 12,
}
const job = (n: number, k?: number) => {
  const plan: Plan = translation(n)
  return { plan: { ...plan, samples: [matrixOf(SHOT.tracks[0]!, plan.n), ...plan.samples.slice(1)] }, tau: 0.01, shot: SHOT, ...(k !== undefined && { k }) }
}
const card = async (costs: Costs = fast(), readingsOnly = false, sourceSize?: Size, spread?: number, primaryCalls?: Set<number>, standardCalls?: Set<number>, native = false) => {
  const passes: string[] = []
  const inverse: number[] = [], peaks: number[] = []
  const r = recorder({ timestamps: true, rate: (label, groups) => {
    if (label === 'drag dragInverse' || label === 'drag dragInverseDense') inverse.push(groups)
    if (label === 'drag dragTops') peaks.push(groups)
    if (label.startsWith('drag ')) passes.push(label)
    return 1
  } })
  const buffers: { size: number, getMappedRange: () => ArrayBuffer }[] = []
  const create = r.device.createBuffer
  ;(r.device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
    const b = create(d)
    buffers.push(b as unknown as typeof buffers[number])
    return b
  }
  const e = await engine(r.g, 'reference', native ? units16() : new Float32Array(65536), 32)
  for (let n = 0; n < 12; n++) e.put(n, new Uint16Array(32))
  const before = buffers.length
  const c = await gateOn(r.g, e, { costs, readingsOnly, sourceSize, spread, primaryCalls, standardCalls })
  const words = new Uint32Array(buffers.slice(before).find((b) => b.size === RESULTS * 4)!.getMappedRange())
  return { ...r, e, c, words, passes, inverse, peaks }
}
/** each output's passes covered (its frame's on `fresh`) and its detail; each call's passes whole with `pair` */
const fill = (words: Uint32Array, fresh: boolean[], calls = 0, pair: [number, number] = [0, 0]) => {
  words.fill(0)
  fresh.forEach((f, k) => {
    words.set([H, H, H, H, ...(f ? [H, H, H] : [0, 0, 0])], k * RESULT_WORDS + DONE)
    words[k * RESULT_WORDS + BLOCK_DONE] = H
    words[k * RESULT_WORDS + DETAIL] = DETAIL_ROWS
  })
  for (let c = 0; c < calls; c++) {
    CALL_PASSES.forEach((p, i) => { words[callWordsAt(c) + i] = CALL_RAN[p] })
    words[callWordsAt(c) + DRAGGED_AT] = pair[0]
    words[callWordsAt(c) + JUDGED_AT] = pair[1]
  }
}
const FOUR = () => [job(5, 0), job(5, 1), job(5, 2), job(6, 3)]

describe('live reversal pieces', () => {
  const wide = 3 * GROUP
  const measured = (ms: number, n = RECENT) => {
    const costs = fast()
    delete costs.drag
    for (let i = 0; i < RECENT; i++) learn(costs, 'masks', H, 1.5)
    for (let i = 0; i < n; i++) learn(costs, 'drag', GROUP, ms)
    return costs
  }
  const live = (costs: Costs, aim = 12, band = H) => {
    const tight = { ...room, aim, band }
    const call = unitsOf([{ kind: 'pan', prepare: false, drag: true }], [1, 0], true, { costs, room: tight }).at(-1)!
    const pieces = []
    let at = { unit: 0, y0: 0 }
    for (let i = 0; i < TILES && !at.unit; i++) {
      const next = nextSubmit([call], at, costs, tight)
      pieces.push(...next.pieces)
      at = next.next
    }
    expect(at).toEqual({ unit: 1, y0: 0 })
    expect(pieces.flatMap(p => Array.from({ length: p.rows }, (_, i) => p.y0 + i))).toEqual(Array.from({ length: TILES }, (_, i) => i))
    return pieces
  }
  it('waits for measured rows, retains a full row for the peak choice and respects a tighter target', () => {
    expect(live({})[0]!.rows).toBe(2)
    expect(live(measured(1, RECENT - 1)).map(p => p.rows)).toEqual(Array(7).fill(GROUP))
    expect(live(measured(1)).map(p => p.rows)).toEqual([wide, wide, GROUP])
    expect(live({ ...measured(1), masks: { rows: H, ms: 0 } }).map(p => p.rows)).toEqual(Array(7).fill(GROUP))
    expect(live(measured(1), 12, 9).every(p => p.rows <= 9)).toBe(true)
    expect(live(measured(1), 0.5).every(p => p.rows <= 6 && p.est <= 0.5)).toBe(true)
    const slow = measured(7)
    expect(live(slow, 30).every(p => p.rows <= GROUP)).toBe(true)
    for (let i = 0; i < RECENT; i++) learn(slow, 'drag', 8, 0.1)
    expect(live(slow).every(p => p.rows <= GROUP)).toBe(true)
  })
  it('returns to one row per piece when an earlier mask makes packing possible mid-batch', () => {
    const costs = measured(1)
    const tight = { ...room, aim: 12 }
    const call = unitsOf([{ kind: 'pan', prepare: false, drag: true }], [1, 0], true, { costs, room: tight }).at(-1)!
    const first = nextSubmit([call], { unit: 0, y0: 0 }, costs, tight)
    expect(first.pieces.map(p => p.rows)).toEqual([wide])
    for (let i = 0; i < RECENT; i++) learn(costs, 'masks', H, 0)
    const rest = nextSubmit([call], first.next, costs, tight)
    expect(rest.pieces.map(p => [p.y0, p.rows])).toEqual([[42, 14], [56, 14], [70, 14], [84, 14]])
    expect(rest.next).toEqual({ unit: 1, y0: 0 })
  })
  it('prices single rows from their own measurements after a wide piece', () => {
    const costs = measured(1)
    const tight = { ...room, aim: 12 }
    const call = unitsOf([{ kind: 'pan', prepare: false, drag: true }], [1, 0], true, { costs, room: tight }).at(-1)!
    learn(costs, 'drag', wide, 3)
    for (let i = 1; i < RECENT; i++) learn(costs, 'drag', GROUP, 2)
    for (let i = 0; i < RECENT; i++) learn(costs, 'masks', H, 0)
    const timed = nextSubmit([call], { unit: 0, y0: 0 }, costs, tight)
    expect(timed.pieces.map(p => p.rows)).toEqual(Array(5).fill(GROUP))
    expect(timed.pieces.every(p => p.est >= 2)).toBe(true)
    expect(timed.next).toEqual({ unit: 0, y0: 70 })
  })
  it('keeps the single-row price when the last wide measurement expires among half rows', () => {
    const costs = measured(1, 0)
    const tight = { ...room, aim: 12 }
    learn(costs, 'drag', wide, 3)
    for (let i = 0; i < 10; i++) learn(costs, 'drag', GROUP / 2, 0.5)
    for (let i = 0; i < 5; i++) learn(costs, 'drag', GROUP, 2)
    for (let i = 0; i < RECENT; i++) learn(costs, 'masks', H, 0)
    for (const largest of [wide, GROUP]) {
      const call = unitsOf([{ kind: 'pan', prepare: false, drag: true }], [1, 0], true, { costs, room: tight }).at(-1)!
      expect(costs.drag!.rows).toBe(largest)
      const timed = nextSubmit([call], { unit: 0, y0: 0 }, costs, tight)
      expect(timed.pieces.map(p => p.rows)).toEqual(Array(5).fill(GROUP))
      expect(estOf(call, TILES, costs).typical).toBeCloseTo(7 * (2 + STEP))
      learn(costs, 'drag', GROUP, 2)
    }
  })
  it('reserves a measured single row as the widest affordable piece changes', () => {
    const costs = measured(1, 0)
    for (let i = 0; i < RECENT; i++) learn(costs, 'drag', GROUP, i ? 2 : 4.5)
    const tight = { ...room, aim: 12 }
    const call = unitsOf([{ kind: 'pan', prepare: false, drag: true }], [1, 0], true, { costs, room: tight }).at(-1)!
    const widths = []
    let at = { unit: 0, y0: 0 }
    for (let i = 0; i < TILES && !at.unit; i++) {
      const next = nextSubmit([call], at, costs, tight)
      const width = next.pieces[0]!.rows
      widths.push(width)
      learn(costs, 'drag', width, width / 7)
      at = next.next
    }
    expect(widths).toEqual([28, 42, 14, 14])
  })
  it('stops widening a planned reversal when its full rows leave the recent window', () => {
    const costs = measured(1, 4)
    learn(costs, 'drag', 12, 14.8)
    for (let i = 0; i < 10; i++) learn(costs, 'drag', 9, 1)
    learn(costs, 'drag', 8, 1)
    const tight = { ...room, aim: 12 }
    const call = unitsOf([{ kind: 'pan', prepare: false, drag: true }], [1, 0], true, { costs, room: tight }).at(-1)!
    expect(call.most).toBe(wide)
    let at = { unit: 0, y0: 0 }
    for (let i = 0; i < 5; i++) {
      const next = nextSubmit([call], at, costs, tight)
      expect(next.pieces[0]!.rows).toBe(9)
      learn(costs, 'drag', 9, 1)
      at = next.next
    }
    expect(costs.drag?.rows).toBe(9)
    expect(nextSubmit([call], at, costs, tight).pieces[0]!.rows).toBe(GROUP)
  })
  it.for([[STEP, 0.8, 64], [0.8, STEP, 8]] as const)('votes only on measured single rows between larger pieces, %j', async ([row, other, groups]) => {
    const costs = measured(other)
    for (let i = 0; i < RECENT; i++) learn(costs, 'drag', i % 3 ? wide : GROUP, i % 3 ? other : row)
    const { c, e, words, peaks, inverse, calls, stale, made, device } = await card(costs, true, { width: 720, height: 480 })
    const entries: Uint32Array[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, offset, size) => {
      if (data instanceof Uint32Array && (b as GPUBuffer).size === 1024 * 256) {
        for (let i = 0; i < size!; i += 64) if (data[i + 6] === callWordsAt(0)) entries.push(data.slice(i, i + 16))
      }
      write(b, at, data, offset, size)
    }
    fill(words, [false, false, false, false], 1, [3, 41])
    for (let k = 0; k < 4; k++) words[k * RESULT_WORDS + DONE + 3] = 0
    words[callWordsAt(0) + TEXTURE_AT] = TILES
    expect((await c.batch(FOUR()))[3]!.drag).toEqual([3, 41])
    const widths = [wide, wide, GROUP]
    expect(peaks).toEqual(widths.map(n => n * groups))
    expect(inverse).toEqual(widths.flatMap(n => [n * TILE / 4, n * TILE / 4]))
    expect(entries.map(w => [w[0], w[1], w[10], w[11], w[12]])).toEqual(widths.flatMap((n, j) =>
      [[wide * j, n, groups === 8 ? 1 : 2, 0, 0], [wide * j, n, groups === 8 ? 1 : 2, 48, 56]]))
    expect([c.stats.pieces.drag, c.stats.encoded.drag]).toEqual([3, 3])
    const id = (b: GPUBuffer) => (b as GPUBuffer & { id: number }).id
    const bindings = calls.filter(line => line.startsWith('createBindGroup ') && line.includes(' 18:buffer '))
    for (const [slot, b, bytes] of [[14, e.sides.tmp, 2 * wide * SPECTRUM_BYTES], [15, e.sides.n, wide * SURFACE_BYTES]] as const) {
      expect(b.size).toBeGreaterThanOrEqual(bytes)
      const bound = bindings.filter(line => line.includes(` ${slot}:buffer `))
      expect(bound.length).toBeGreaterThan(0)
      for (const line of bound) expect(line).toContain(` ${slot}:buffer #${id(b)} `)
    }
    expect(c.dragBytes).not.toHaveProperty('spectra')
    expect(c.dragBytes).not.toHaveProperty('surfaces')
    expect(c.dragBytes.blocks).toBe(wide * 256 * 3 * 8)
    expect(c.bytes).toBe(cardBytes({ timestamps: true, moving: 1, readingsOnly: true }))
    c.destroy()
    for (const b of [e.sides.tmp, e.sides.n]) expect(calls).not.toContain(`destroy #${id(b)}`)
    e.destroy()
    for (const b of [e.sides.tmp, e.sides.n]) expect(calls.filter(x => x === `destroy #${id(b)}`)).toHaveLength(1)
    expect(stale).toEqual([])
    expect(made.every(b => b.destroyed)).toBe(true)
  })
  it('warms the same live stride and refuses undersized scratch before any allocation', async () => {
    const { g, calls, made } = recorder({ timestamps: true })
    const e = await engine(g, 'reference', units16())
    await gatePipes(g.device, e.source, e.sides.unit16)
    const pipelines = () => calls.filter(x => x.includes('createComputePipelineAsync ') && x.includes(' drag '))
    const before = pipelines()
    const c = await gateOn(g, e, { readingsOnly: true })
    expect(pipelines()).toEqual(before)
    expect(before.length).toBeGreaterThan(0)
    const diagnostic = await gateOn(g, e)
    expect(pipelines()).toEqual(before)
    diagnostic.destroy()
    c.destroy()
    const n = made.length
    for (const [key, size] of [['tmp', 2 * wide * SPECTRUM_BYTES], ['n', wide * SURFACE_BYTES]] as const) {
      const small = g.device.createBuffer({ size: size - 16, usage: GPUBufferUsage.STORAGE })
      const sides = { ...e.sides, [key]: small }
      await expect(gateOn(g, { ...e, sides }, { readingsOnly: true })).rejects.toThrow('reversal scratch')
      small.destroy()
    }
    const aliased = { ...e.sides, tmp: e.sides.v }
    await expect(gateOn(g, { ...e, sides: aliased }, { readingsOnly: true })).rejects.toThrow('reversal scratch')
    expect(made).toHaveLength(n + 2)
    e.destroy()
  })
})

describe('the card\'s calls on a made-up device', () => {
  it('frames 5, 5, 5, 6: the call closes at the fourth output; its pair comes back there, the others carry none', async () => {
    const { c, words } = await card()
    fill(words, [true, false, false, true], 1, [3, 41])
    const got = await c.batch(FOUR())
    expect(got.map((r) => r.drag)).toEqual([undefined, undefined, undefined, [3, 41]])
    expect([c.calls, c.stats.calls, c.stats.encoded.detail, c.stats.encoded.drag]).toEqual([[{ output: 3, call: 0 }], 1, 4, 7])
  })

  it('runs each pair of column transforms and their inverse without an intermediate dispatch', async () => {
    const { c, words, passes, inverse, peaks } = await card()
    fill(words, [true, false, false, true], 1)
    await c.batch(FOUR())
    const piece = ['dragRowsAB', 'dragWithin', 'dragInverse', 'dragTops', 'dragMerge',
      'dragRowsC', 'dragAcross', 'dragInverse', 'dragSpan', 'dragDecide']
    expect(inverse).toEqual(Array(2 * TILES / GROUP).fill(GROUP * TILE / 4))
    expect(peaks).toEqual(Array(TILES / GROUP).fill(GROUP * 64))
    expect(passes).toEqual(Array.from({ length: TILES / GROUP }, () => piece.map((name) => `drag ${name}`)).flat())
  })

  it.for([undefined, { width: 720, height: 480 }])('reuses a reversal binding only for the same pass and entry, %j', async (size) => {
    const costs = fast()
    const { c, words, calls, e } = await card(costs, true, size)
    const repeat = async (dense = false) => {
      c.forget()
      costs.drag = { rows: GROUP, ms: dense ? STEP : 0.6 }
      fill(words, [false, false, false, false], 1)
      for (let k = 0; k < 4; k++) words[k * RESULT_WORDS + DONE + 3] = 0
      words[callWordsAt(0) + TEXTURE_AT] = TILES
      const at = calls.length
      expect((await c.batch(FOUR()))[3]!.drag).toEqual([0, 0])
      return calls.slice(at).filter((line) => line.startsWith('createBindGroup ') && line.includes(' 18:buffer '))
    }
    const bindings = await repeat()
    // Both inverse passes share a binding only at native resolution.
    expect(bindings).toHaveLength((size ? 11 : 10) * (TILES / GROUP))
    expect(await repeat()).toEqual([])
    // Switching kernels requires just the inverse bindings for this mode.
    expect(await repeat(true)).toHaveLength((size ? 2 : 1) * (TILES / GROUP))
    expect(await repeat(true)).toEqual([])
    expect(await repeat()).toEqual([])
    c.destroy()
    e.destroy()
  })

  it('a call every pass of which ran and that judged nothing is a true (0, 0); a pass short refuses the call', async () => {
    const { c, words } = await card()
    fill(words, [true, false, false, true], 1)
    expect((await c.batch(FOUR()))[3]!.drag).toEqual([0, 0])
    for (const [i, pass] of CALL_PASSES.entries()) {
      const { c: c2, words: w2 } = await card()
      fill(w2, [true, false, false, true], 1)
      w2[callWordsAt(0) + i] = CALL_RAN[pass] - 1
      await expect(c2.batch(FOUR())).rejects.toThrow(`its ${pass} ran ${CALL_RAN[pass] - 1} of ${CALL_RAN[pass]}`)
    }
  })

  it('an output\'s detail that did not cover its rows refuses the batch', async () => {
    const { c, words } = await card()
    fill(words, [true])
    words[DETAIL] = DETAIL_ROWS - 16
    await expect(c.batch([job(5, 0)])).rejects.toThrow('the detail of output 0 of the batch covered 1008 rows of 1024')
  })

  it('the outputs\' places: given, in a row; a call needs the two outputs before it on the card', async () => {
    const { c, words } = await card()
    fill(words, [true])
    await expect(c.batch([job(5)])).rejects.toThrow('their places in a row')
    await expect(c.batch([job(5, 0), job(5, 2)])).rejects.toThrow('their places in a row')
    // output 2 first: the card does not know outputs 0 and 1, so cannot say whether a call closes there
    await expect(c.batch([job(5, 2)])).rejects.toThrow('output 2\'s dragged motions need output 0\'s detail, which is not on the card')
  })

  it.for([[0.6, 0, 8], [STEP, 0.4, 64]] as const)('selects peaks using full tile rows only, %j', async ([whole, rest, groups]) => {
    const costs = fast()
    delete costs.drag
    for (const [n, ms] of [[GROUP, whole], [8, rest], [8, rest]] as const) learn(costs, 'drag', n, ms)
    const { c, words, peaks } = await card(costs, true)
    fill(words, [false, false, false, false], 1)
    words[callWordsAt(0) + TEXTURE_AT] = TILES
    for (let k = 0; k < 4; k++) words[k * RESULT_WORDS + DONE + 3] = 0
    await c.batch(FOUR())
    expect(peaks).toEqual(Array(TILES / GROUP).fill(GROUP * groups))
  })

  it.for([
    [undefined, GROUP, 0.6, 1], [{ width: 720, height: 480 }, GROUP, 0.6, 1],
    [undefined, GROUP, STEP * 2, 2], [{ width: 720, height: 480 }, GROUP, STEP, 2],
    [undefined, GROUP, 2 * STEP + 0.001, 1], [undefined, GROUP - 1, STEP, 1],
  ] as const)('keeps texture and source frequencies in the right pass for both peak searches, %j', async ([size, rows, ms, mode]) => {
    const costs = fast()
    costs.drag = { rows, ms: 0.8, seen: [ms, 0.8, ms] }
    const { c, words, device, passes, inverse, peaks } = await card(costs, true, size)
    const entries: Uint32Array[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = ((b: GPUBuffer, at: number, data: BufferSource, o?: number, size?: number) => {
      if (b.size === 1024 * 256 && data instanceof Uint32Array) entries.push(data.slice(0, size))
      ;(write as (...a: unknown[]) => void).call(device.queue, b, at, data, o, size)
    }) as typeof device.queue.writeBuffer
    const complete = (w: Uint32Array) => {
      fill(w, [false, false, false, false], 1)
      w[callWordsAt(0) + TEXTURE_AT] = TILES
      for (let k = 0; k < 4; k++) w[k * RESULT_WORDS + DONE + 3] = 0
    }
    complete(words)
    expect((await c.batch(FOUR()))[3]!.drag).toEqual([0, 0])
    const phases = entries.flatMap((e) => Array.from({ length: e.length / 64 }, (_, i) => e.subarray(64 * i, 64 * i + 14)))
      .filter((w) => w[6] === callWordsAt(0))
    const steps = size ? 2 : 1
    expect(phases).toHaveLength(steps * TILES / GROUP)
    expect(inverse).toEqual(Array(2 * TILES / GROUP).fill(GROUP * TILE / 4))
    expect(peaks).toEqual(Array(TILES / GROUP).fill(GROUP * (mode === 1 ? 8 : 64)))
    expect(passes.filter(p => p.startsWith('drag dragInverse'))).toEqual(
      Array(2 * TILES / GROUP).fill(mode === 1 ? 'drag dragInverse' : 'drag dragInverseDense'))
    expect(passes.filter((p) => p === 'drag dragTexture' || p === 'drag dragRowsAB')).toEqual(
      Array.from({ length: TILES / GROUP }, () => ['drag dragTexture', 'drag dragRowsAB']).flat())
    for (let k = 0; k < phases.length; k += steps) {
      const first = phases[k]!, second = phases[k + steps - 1]!
      expect([first[0], first[1], first[10], second[10]]).toEqual([k / steps * GROUP, GROUP, mode, mode])
      expect(first.subarray(0, 10)).toEqual(second.subarray(0, 10))
      expect([...first.subarray(11)]).toEqual([0, 0, 0])
      expect([...second.subarray(11, 13)]).toEqual(size ? [48, 56] : [0, 0])
      expect(new Float32Array(second.buffer, second.byteOffset, 14)[13]).toBe(sourceBand(size)?.minimum ?? 0)
    }
    const { c: short, words: missing } = await card(fast(), true, size)
    complete(missing)
    missing[callWordsAt(0) + TEXTURE_AT] = TILES - 1
    await expect(short.batch(FOUR())).rejects.toThrow('its texture ran 97 of 98')
    for (const [i, pass] of CALL_PASSES.entries()) {
      const { c: card2, words: results } = await card(fast(), true, size)
      complete(results)
      results[callWordsAt(0) + i] = CALL_RAN[pass] - 1
      await expect(card2.batch(FOUR())).rejects.toThrow(`its ${pass} ran ${CALL_RAN[pass] - 1} of ${CALL_RAN[pass]}`)
    }
  })

  it('across batches: the details of the batches before stay in the ring; the call reads the slots of outputs 1, 2 and 3', async () => {
    // a detail over the aim: one output a batch
    const { c, words, device } = await card({ ...fast(), detail: { rows: DETAIL_ROWS, ms: 50 } })
    const entries: Uint32Array[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = ((b: GPUBuffer, at: number, data: BufferSource, o?: number, size?: number) => {
      if (b.size === 1024 * 256 && data instanceof Uint32Array) entries.push(data.slice(0, size))
      ;(write as (...a: unknown[]) => void).call(device.queue, b, at, data, o, size)
    }) as typeof device.queue.writeBuffer
    for (let k = 0; k < 3; k++) {
      fill(words, [k === 0])
      expect(await c.batch([job(5, k)])).toHaveLength(1)
    }
    fill(words, [true], 1, [1, 9])
    entries.length = 0
    expect((await c.batch([job(6, 3)]))[0]!.drag).toEqual([1, 9])
    const slots = [1, 2, 3].map((k) => slotOf(k) * W * DETAIL_ROWS)
    const found = entries.flatMap((e) => Array.from({ length: e.length / 64 }, (_, i) => e.subarray(64 * i, 64 * i + 7)))
      .filter((w) => w[2] === slots[0] && w[3] === slots[1] && w[4] === slots[2])
    // seven pieces, each its tiles and the call's records and words
    expect(found.map((w) => [w[0], w[1], w[5], w[6]])).toEqual(Array.from({ length: 7 }, (_, i) => [14 * i, 14, 0, callWordsAt(0)]))
  })

  it('uses the five live mask slots for the shared detail ring at 120 pictures a second', async () => {
    const { c, words, device, e } = await card(fast(), true, undefined, 2)
    const slots: number[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = ((b: GPUBuffer, at: number, data: BufferSource, o?: number, size?: number) => {
      if (b.size === 1024 * 256 && data instanceof Uint32Array) {
        for (let i = 12; i < (size ?? data.length); i += 64) {
          if (data[i]! > 0 && data[i]! < 0xffffffff) slots.push(data[i]! / W / DETAIL_ROWS)
        }
      }
      ;(write as (...a: unknown[]) => void).call(device.queue, b, at, data, o, size)
    }) as typeof device.queue.writeBuffer
    try {
      for (let k = 0; k < 6; k++) {
        fill(words, [false])
        words[DONE + 3] = 0
        await c.batch([job(5, k)])
      }
      expect(c.stats.encoded.detail).toBeUndefined()
      expect(slots).toEqual([1, 2, 3, 4])
    } finally { c.destroy(); e.destroy() }
  })

  it('keeps only details used by either reversal grid across single-output batches', async () => {
    const primary = new Set([8, 13]), standard = new Set([4, 8, 14])
    const { c, words, device, e } = await card(fast(), true, undefined, 2, primary, standard)
    const entries: Uint32Array[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, off, size) => {
      if ((b as GPUBuffer).size === 1024 * 256 && data instanceof Uint32Array) {
        for (let i = 0; i < (size ?? data.length); i += 64) entries.push(data.slice(i, i + 16))
      }
      write(b, at, data, off, size)
    }
    try {
      for (let k = 0; k < 15; k++) {
        const call = primary.has(k) || standard.has(k)
        const used = ![1, 3, 5, 7].includes(k)
        fill(words, [false], call ? 1 : 0, [k, 20])
        words[DONE + 3] = 0
        words[DETAIL] = used ? DETAIL_ROWS : 0
        if (call) words[callWordsAt(0) + TEXTURE_AT] = TILES
        entries.length = 0
        const [read] = await c.batch([job(5 + Math.floor(k / 5 + 0.5), k)])
        expect(read!.drag).toEqual(call ? [k, 20] : undefined)
        const slots = entries.filter((u) => u[1] === H && u[12] !== 0xffffffff).map((u) => u[12]! / W / DETAIL_ROWS)
        expect(slots).toEqual(used ? [k % 5] : [])
        if (call) {
          const offsets = [k - 4, k - 2, k].map((j) => j % 5 * W * DETAIL_ROWS)
          expect(entries.filter((u) => u[6] === callWordsAt(0)).map((u) => Array.from(u.subarray(2, 5)))).toEqual(Array(7).fill(offsets))
        }
      }
      expect(c.stats.calls).toBe(4)
    } finally { c.destroy(); e.destroy() }
  })

  it('retains identical native details until their last reversal across batches', async () => {
    const { c, words, device, e } = await card(fast(), true, undefined, 1, undefined, undefined, true)
    const frames = [5, 5, 5, 6, 6, 7, 7, 7, 8]
    const slots = new Map([[3, [0, 1, 2]], [5, [2, 2, 0]], [8, [0, 0, 1]]])
    const used: number[][] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = (b, at, data, off, size) => {
      if ((b as GPUBuffer).size === 1024 * 256 && data instanceof Uint32Array) {
        for (let i = 0; i < (size ?? data.length); i += 64) {
          if (data[i + 6] === callWordsAt(0)) used.push(Array.from(data.subarray(i + 2, i + 5), v => v / W / DETAIL_ROWS))
        }
      }
      write(b, at, data, off, size)
    }
    try {
      for (const [k, n] of frames.entries()) {
        const expected = slots.get(k)
        const input = job(n, k)
        const plan = k === 2 ? input.plan : { ...still(n), samples: input.plan.samples }
        fill(words, [false], expected ? 1 : 0, [k, 20])
        words[DONE + 3] = 0
        if (k !== 2) {
          words.fill(0, DONE, DONE + 7)
          words[BLOCK_DONE] = 0
        }
        if ([1, 4, 6, 7].includes(k)) words[DETAIL] = 0
        if (expected) words[callWordsAt(0) + TEXTURE_AT] = TILES
        used.length = 0
        const [read] = await c.batch([{ ...input, plan }])
        expect(read!.drag).toEqual(expected ? [k, 20] : undefined)
        expect(used).toEqual(expected ? Array(TILES / GROUP).fill(expected) : [])
      }
      expect(c.stats.calls).toBe(3)
      expect(c.stats.encoded.detail).toBe(4)
    } finally { c.destroy(); e.destroy() }
  })

  it('does not reuse a later drawing after restarting at a recent index', async () => {
    const { c, e, words } = await card(fast(), true, undefined, 1, undefined, undefined, true)
    const at = (n: number, k: number) => {
      const o = job(n, k)
      return { ...o, plan: { ...still(n), samples: o.plan.samples } }
    }
    try {
      words[DETAIL] = DETAIL_ROWS
      expect(await c.batch([at(5, 0)])).toHaveLength(1)
      expect(await c.batch([at(6, 1)])).toHaveLength(1)
      expect(await c.batch([at(6, 1)])).toHaveLength(1)
      expect(await c.batch([at(6, 0)])).toHaveLength(1)
      await expect(c.batch([at(7, 2)])).rejects.toThrow('need output 1')
    } finally { c.destroy(); e.destroy() }
  })

  it('rejects wrong coverage for either member of an identical pair', async () => {
    const { c, e, words } = await card(fast(), true, undefined, 1, undefined, undefined, true)
    const pair = [0, 1].map(k => {
      const o = job(5, k)
      return { ...o, plan: { ...still(5), samples: o.plan.samples } }
    })
    try {
      words[DETAIL] = DETAIL_ROWS - 1
      await expect(c.batch(pair)).rejects.toThrow('detail of output 0')
      words[DETAIL] = DETAIL_ROWS
      words[RESULT_WORDS + DETAIL] = DETAIL_ROWS
      await expect(c.batch(pair)).rejects.toThrow('detail of output 1')
      await expect(c.batch([job(6, 2)])).rejects.toThrow('need output 0')
      words[RESULT_WORDS + DETAIL] = 0
      expect(await c.batch(pair)).toHaveLength(2)
    } finally { c.destroy(); e.destroy() }
  })

  it('rejects an undeclared reversal before its skipped detail could be read', async () => {
    const { c, e } = await card(fast(), true, undefined, 2, new Set())
    try {
      await expect(c.batch([0, 1, 2, 3, 4].map((k) => job(k === 4 ? 6 : 5, k)))).rejects.toThrow('inconsistent reversal plan')
    } finally { c.destroy(); e.destroy() }
  })

  it('two places apart, as at 120 pictures a second: the call reads every second output, over five slots and the batches before', async () => {
    const { c, words, device } = await card({ ...fast(), detail: { rows: DETAIL_ROWS, ms: 50 } }, false, undefined, 2)
    expect(c.dragBytes.ring).toBe(5 * W * DETAIL_ROWS * 4)
    const entries: Uint32Array[] = []
    const write = device.queue.writeBuffer
    device.queue.writeBuffer = ((b: GPUBuffer, at: number, data: BufferSource, o?: number, size?: number) => {
      if (b.size === 1024 * 256 && data instanceof Uint32Array) entries.push(data.slice(0, size))
      ;(write as (...a: unknown[]) => void).call(device.queue, b, at, data, o, size)
    }) as typeof device.queue.writeBuffer
    // Drawing 5 at outputs 0 to 2, 6 at 3 to 7 and the first of 7. After the three outputs of drawing 5 no call closes.
    for (const [k, n] of [5, 5, 5, 6, 6, 6, 6, 6].entries()) {
      fill(words, [n !== [5, 5, 5, 6, 6, 6, 6, 6][k - 1]])
      expect((await c.batch([job(n, k)])).map((r) => r.drag)).toEqual([undefined])
    }
    fill(words, [true], 1, [1, 9])
    entries.length = 0
    expect((await c.batch([job(7, 8)]))[0]!.drag).toEqual([1, 9])
    const slots = [4, 6, 8].map((k) => slotOf(k, 2) * W * DETAIL_ROWS)
    const found = entries.flatMap((e) => Array.from({ length: e.length / 64 }, (_, i) => e.subarray(64 * i, 64 * i + 7)))
      .filter((w) => w[2] === slots[0] && w[3] === slots[1] && w[4] === slots[2])
    expect(found.map((w) => [w[0], w[1], w[5], w[6]])).toEqual(Array.from({ length: 7 }, (_, i) => [14 * i, 14, 0, callWordsAt(0)]))
  })

  it('a batch that throws leaves the ring unknown: the next call that needs it fails, never (0, 0)', async () => {
    const { c, words } = await card()
    fill(words, [true, false])
    await c.batch([job(5, 0), job(5, 1)])
    // output 2's detail short: the batch fails
    fill(words, [false])
    words[DETAIL] = 0
    await expect(c.batch([job(5, 2)])).rejects.toThrow('the detail of output 0')
    fill(words, [true], 1)
    await expect(c.batch([job(6, 3)])).rejects.toThrow('not on the card')
    // and output 2 again: outputs 0 and 1 are no longer known either (the batch that threw may have run in part)
    fill(words, [false])
    await expect(c.batch([job(5, 2)])).rejects.toThrow('not on the card')
  })

  it('another shot\'s details are not this shot\'s: its output 2 after the first shot\'s 0 to 2 fails', async () => {
    const { c, words } = await card()
    fill(words, [true, false, false])
    await c.batch([job(5, 0), job(5, 1), job(5, 2)])
    const other: Shot = { ...SHOT }
    fill(words, [true])
    await expect(c.batch([{ ...job(5, 2), shot: other }])).rejects.toThrow('not on the card')
    // a batch that fails forgets the ring, even one that failed before it ran: the first shot cannot go on either
    fill(words, [true], 1)
    await expect(c.batch([job(6, 3)])).rejects.toThrow('not on the card')
  })

  it('drags off (the tests of steps 4 to 6): no detail, no call, no place needed, no buffer', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    const e = await engine(r.g, 'reference', new Float32Array(65536), 32)
    const c = await gateOn(r.g, e, { costs: fast(), drags: false })
    expect([c.dragBytes, c.records]).toEqual([{}, undefined])
  })

  it('the bytes `dragged` adds, by buffer, and their sum', async () => {
    const { c } = await card()
    expect(c.dragBytes).toEqual({
      ring: 3 * W * DETAIL_ROWS * 4, spectra: 2 * GROUP * TILE * (TILE / 2 + 2) * 8, surfaces: GROUP * TILE * TILE * 4, blocks: GROUP * 256 * 3 * 8,
      records: 32 * TILES * RECORD * 4, tw: TILE * 8, hann: TILE * 4, batch: 32,
    })
    const sum = Object.values(c.dragBytes).reduce((s, b) => s + b, 0)
    console.log(`dragged adds ${sum} bytes: ${JSON.stringify(c.dragBytes)}`)
    expect(sum).toBeLessThan(40e6)
  })
})

describe('a call\'s tiles against the reference\'s (tests/gate/drag-compare.ts)', () => {
  // made-up tiles in both layouts: three peaks, the card's RECORD words and the reference's 20
  const tiles = (n: number, edit?: (card: Float32Array, golden: Float32Array) => void) => {
    const card = new Float32Array(n * RECORD), golden = new Float32Array(n * GOLDEN_TILE)
    for (let t = 0; t < n; t++) {
      for (const [f, s] of [[card, RECORD], [golden, GOLDEN_TILE]] as const) {
        f.set([0.6, 0.1, 0.05, 0.5, 0.02, 0.03, 3, 1, -4, 2, 0, 7, 1, 1, 0, 0, 1, 0, 1, 0.9], t * s)
      }
      card[t * RECORD + R.count] = 9000
    }
    edit?.(card, golden)
    return { card, golden }
  }
  it('the same decisions: nothing turned, the sums each side\'s', () => {
    const { card, golden } = tiles(3)
    const r = compareCall(card, golden, 3)
    expect([r.flips, r.places, r.card, r.golden]).toEqual([[], 0, [3, 6], [3, 6]])
  })

  it('a peak turned by its height at PEAK, and one by its ratio: each listed with the reference\'s margins', () => {
    const { card, golden } = tiles(2, (c, g) => {
      // tile 0 peak 1: the reference's 0.0800001 judged, the card's 0.0799999 not
      g[1] = 0.0800001
      c[1] = 0.0799999
      c[R.judged + 1] = 0
      // tile 1 peak 0: the reference's not dragged (there 0.5 of 0.9 against 0.5), the card's dragged
      g[GOLDEN_TILE + R.dragged] = 0
      c[RECORD + R.there] = 0.26
      c[RECORD + R.dragged] = 1
    })
    const r = compareCall(card, golden, 2)
    expect(r.flips.map((f) => [f.tile, f.peak, f.why])).toEqual([[0, 1, ['peak']], [1, 0, ['ratio']]])
    expect(r.flips[0]!.margins.peak).toBeCloseTo(f32(0.0800001) - f32(PEAK), 9)
    expect(r.flips[1]!.margins.ratio).toBeCloseTo(f32(0.5) / f32(0.9) - 0.5, 6)
    expect([r.card, r.golden]).toEqual([[3, 3], [2, 4]])
    // the first by 2e-7 across PEAK, float32's; the second by a `there` of 0.26 for 0.5, no float's
    expect(r.flips.map((f) => f.near)).toEqual([true, false])
  })

  // (the review of step 7, 1) a turned peak passes only where float32 explains it; no bound of 2 a call
  it('a turned peak float32 explains: both ratios within the ratio\'s NEAR of 0; a periodic Hann\'s is not, though the reference\'s margin is 2e-4', () => {
    // tile 0 peak 0 (top 0.6, most of across 0.9): there / 0.9 - 0.5 at +3e-6 for the reference, -3e-6 for the card
    const float = tiles(1, (c, g) => {
      g[R.there] = 0.9 * (0.5 + 3e-6)
      c[R.there] = 0.9 * (0.5 - 3e-6)
      c[R.dragged] = 1
    })
    const f = compareCall(float.card, float.golden, 1).flips
    expect(f.map((x) => [x.why, x.near])).toEqual([[['ratio'], true]])
    // the mutant M1 (a periodic Hann) on 1901-632, output 15, tile 5: the reference's -1.94e-4, the card's +1.12e-2
    const hann = tiles(1, (c, g) => {
      g[R.there] = 0.9 * (0.5 - 1.94e-4)
      g[R.dragged] = 1
      c[R.there] = 0.9 * (0.5 + 1.12e-2)
    })
    expect(compareCall(hann.card, hann.golden, 1).flips.map((x) => [x.why, x.near])).toEqual([[['ratio'], false]])
  })

  it('a height across PEAK: within NEAR float32\'s, past it not', () => {
    for (const [d, near] of [[0.4 * NEAR, true], [3 * NEAR, false]] as const) {
      const { card, golden } = tiles(1, (c, g) => {
        g[1] = PEAK + d / 2
        c[1] = PEAK - d / 2
        c[R.judged + 1] = 0
        c[R.dragged + 1] = 0
      })
      expect(compareCall(card, golden, 1).flips.map((x) => [x.why, x.near])).toEqual([[['peak'], near]])
    }
  })

  it('a tile\'s textured turned: by a count within NEAR_PIXELS of its bound float32\'s, else not', () => {
    // the card's count at the bound and over it (textured); the reference's not textured: nothing judged
    for (const [count, near] of [[TEXTURED_PIXELS, true], [TEXTURED_PIXELS + NEAR_PIXELS - 1, true], [TEXTURED_PIXELS + NEAR_PIXELS, false], [TEXTURED_PIXELS + 7, false]] as const) {
      const { card, golden } = tiles(1, (c, g) => {
        c[R.count] = count
        g.set([0, 0, 0, 0, 0, 0, 0], R.judged)
      })
      expect(compareCall(card, golden, 1).flips.map((x) => [x.peak, x.why, x.near])).toEqual([[0, ['textured'], near], [1, ['textured'], near]])
    }
    // the card's under the bound, the reference's textured
    const { card, golden } = tiles(1, (c) => {
      c[R.count] = TEXTURED_PIXELS - NEAR_PIXELS
      c.set([0, 0, 0, 0, 0, 0, 0], R.judged)
    })
    expect(compareCall(card, golden, 1).flips.map((x) => x.near)).toEqual([true, true])
  })

  it('a peak at another place whose decisions differ: a tie of heights within NEAR, else not; a turn no bound explains never', () => {
    for (const [h, near] of [[0.1 + 0.3 * NEAR, true], [0.3, false]] as const) {
      const { card, golden } = tiles(1, (c) => {
        c[R.x + 1] = 5
        c[1] = h
        c[R.dragged + 1] = 0
      })
      expect(compareCall(card, golden, 1).flips.map((x) => [x.why, x.near])).toEqual([[['place'], near]])
    }
    const none = tiles(1, (c) => { c[R.dragged] = 1 })
    expect(compareCall(none.card, none.golden, 1).flips.map((x) => [x.why, x.near])).toEqual([[[], false]])
  })

  it('a peak found at another place is counted, its decisions held all the same', () => {
    const { card, golden } = tiles(1, (c) => { c[R.x + 2] = 5 })
    const r = compareCall(card, golden, 1)
    expect([r.places, r.flips]).toEqual([1, []])
  })
})
