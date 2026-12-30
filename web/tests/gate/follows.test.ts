import { describe, expect, it, vi } from 'vite-plus/test'

import type { Matrix, Track } from '../../src/record/track.ts'
import type { Mask, StuckIn } from './follows-model.ts'

import { belowReach, carryAt, farAt, farOf, FRAME_RECORD, frameAt, frameWords, HOLDS, IDENT, movingOf, OUTPUT_RECORD, outputAt, outputWords, REACH, reaches, RECORD, SLOTS, stepOf, TAG, translationMinimum, wordsOf } from '../../src/gate/follows.ts'
import { carryWords } from '../../src/gate/holds.ts'
import { f32, H, unnormalized, W } from '../../src/host.ts'
import { NEAR32, planOf, rectOf } from '../../src/render/host.ts'
import { curveOf, readingOf } from '../../src/record/track.ts'
import { dilate, dilatedWords, followsOf, movedBy, packed, stuckInOf, stuckOf } from './follows-model.ts'
import { MADE_UP, madeUpAnswer, madeUpAt, madeUpTrack, TWO, twoAnswer, twoAt, twoTracks } from './made-up.ts'

// (slice 6, step 5) What the host decides of evaluate._follows and evaluate.stuck from the matrices alone (which tracks
// move, `far`), the records it lays out for the card, and the model of the rules (tests/gate/follows-model.ts) on
// made-up masks and on the made-up card case. What the card computes is held by tests/gate/gate.gpu.test.ts.

const T = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const S = (s: number, dx: number, dy: number): Matrix => [s, 0, dx, 0, s, dy, 0, 0, 1]
const track = (model: Track['model'], ms: Matrix[]): Track => ({ model, support: 0.1, size: [H, W], frames: ms.length, matrices: Float64Array.from(ms.flat()) })

describe('ruling out displacement before the pixel checks', () => {
  it('uses the least rounded displacement, including threshold ties and interior minima', () => {
    const axis = (offset: number, size: number) =>
      Math.min(...Array.from({ length: size }, (_, i) => (i + offset - i) ** 2))
    const offsets = [0, 0.3, -0.4, 0.5 - 2 ** -49, 2, -Math.SQRT2, 3, -1023.975, 2 ** 53]
    for (const x of offsets) for (const y of offsets) {
      expect(translationMinimum(T(x, y))).toBe(axis(x, W) + axis(y, H))
    }
    expect(translationMinimum(T(Math.SQRT2, Math.SQRT2))).toBeLessThan(4)
    expect(translationMinimum(T(0.3, 0.4))).toBeLessThan(0.25)
    expect(translationMinimum(T(2, 0))).toBe(4)
    for (const i of [0, 1, 3, 4, 6, 7, 8]) {
      const m = T(5, 6)
      m[i] = m[i]! + Number.EPSILON
      expect(translationMinimum(m)).toBeLessThan(0)
    }
  })

  it('requires every pixel to stay strictly under two pixels, including invisible pixels and interior roundoff', () => {
    expect(belowReach(T(0, 0))).toBe(true)
    expect(belowReach(T(-2 + 1e-12, 0))).toBe(true)
    for (const a of [T(0, 2), T(-2, 0), T(2 - 1e-13, 0), T(1.99, 0.2), T(Math.SQRT2, Math.SQRT2)]) {
      expect(belowReach(a)).toBe(false)
    }
    const edge = [1 + 1 / 1024, 0, 129 / 1024, 0, 1, 0, 0, 0, 1]
    expect(farAt(edge, W - 2, 0)).toBe(false)
    expect(farAt(edge, W - 1, 0)).toBe(true)
    expect(rectOf(edge, [H, W])[1]).toBeLessThan(W)
    expect(belowReach(edge)).toBe(false)
    const inside = T(Math.sqrt(3), 1)
    expect(farAt(inside, 0, 0)).toBe(false)
    expect(farAt(inside, W - 1, 0)).toBe(false)
    expect(farAt(inside, 256, 0)).toBe(true)
    expect(belowReach(inside)).toBe(false)
  })

  it('can accept the first visible centre and still checks the interior when that centre misses', () => {
    const zoom = S(1.5, -2, -2)
    expect(reaches(zoom, [0, 5, 4, 5], 4)).toBe(true)
    expect(reaches(zoom, [1, 5, 4, 5], 4)).toBe(false)
    expect(reaches(zoom, [0, 0, 4, 5], 4)).toBe(false)
    expect(reaches(T(Math.sqrt(3), 1), [0, W, 0, 1], 4)).toBe(true)
  })

  it('reserves a margin for nonseparable readings, including perspective and invalid inputs', () => {
    const move = (dx: number, q = 0) => [1, 1e-12, dx, 0, 1, 0, q, 0, 1]
    expect(belowReach(move(1.98, 4e-10))).toBe(true)
    expect(belowReach(move(1.999))).toBe(false)
    expect(belowReach(move(0, 1e-9))).toBe(false)
    expect(belowReach(move(NaN))).toBe(false)
    expect(belowReach(T(Infinity, 0))).toBe(false)
    expect(belowReach(move(1.7).map((v) => -v * 17))).toBe(true)
    expect(belowReach([1, 0.001, 0, 0.001, 1, 0, 0, 0, 1])).toBe(false)
  })
})

describe('which tracks move (render.moves, ev:336)', () => {
  it('a track whose matrices change, not one that holds or has none', () => {
    const tracks = [track('identity', [T(0, 0), T(0, 0), T(0, 0)]), track('translation', [T(0, 0), T(3, 0), T(6, 0)]), track('translation', [T(5, 5), T(5, 5), T(5, 5)]), track('similarity', [S(1, 0, 0), S(1.01, -9, -5), S(1.02, -19, -11)])]
    expect(movingOf(tracks)).toEqual([1, 3])
    expect(movingOf([{ model: 'identity', support: 1, size: [H, W], frames: 3 }])).toEqual([])
  })

  it('a step is M(m) M(n)^-1: frame n\'s pixel where frame m shows it', () => {
    const k = track('translation', [T(0, 0), T(6, 0), T(12, -3)])
    expect(stepOf(k, 1, 2)).toEqual(T(6, -3))
    expect(stepOf(k, 1, 0)).toEqual(T(-6, 0))
  })
})

describe('far (ev:381-382): REACH px or more, decided in doubles as the reference does', () => {
  const every = (a: Matrix, f = farOf(a)) => {
    let differ = 0
    for (let y = 0; y < H; y += 1) for (let x = 0; x < W; x++) if ((f.cols[x]! >= f.rows[y]!) !== farAt(a, x, y)) differ++
    return differ
  }
  const all = (a: Matrix) => {
    const f = farOf(a)
    let far = 0
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (f.cols[x]! >= f.rows[y]!) far++
    return far
  }

  it('at the bound and a hair either side', () => {
    expect(REACH).toBe(2)
    expect(all(T(2, 0))).toBe(W * H)
    expect(all(T(-2, 0))).toBe(W * H)
    expect(all(T(0, 2))).toBe(W * H)
    expect(all(T(2 + 1e-12, 0))).toBe(W * H)
    expect(all(T(2 - 1e-12, 0))).toBe(0)
    expect(all(T(0, -2 + 1e-12))).toBe(0)
    // sqrt(2) both ways: x + sqrt(2) - x rounds to either side of it by the column, and y + sqrt(2) - y by the row,
    // so the sum of the squares falls under 4 on 15,204 pixels, by the integers as by the doubles
    expect(all(T(Math.SQRT2, Math.SQRT2))).toBe(W * H - 15204)
    expect(every(T(Math.SQRT2, Math.SQRT2))).toBe(0)
    // both axes: 1.99 and 0.19 sum to 3.9962, 1.99 and 0.2 to 4.0001
    expect(farAt(T(1.99, 0.19), 5, 5)).toBe(false)
    expect(farAt(T(1.99, 0.2), 5, 5)).toBe(true)
  })

  it('a hair under 2 px: rounding makes the columns from 1,023 on far and the others not, each as the reference has it', () => {
    const a = T(2 - 1e-13, 0)
    expect(farAt(a, 0, 0)).toBe(false)
    expect(farAt(a, 1919, 0)).toBe(true)
    const f = farOf(a)
    const far = Array.from({ length: W }, (_, x) => (f.cols[x]! >= f.rows[0]! ? 1 : 0))
    // x + 2 - 1e-13 rounds to a whole number from 1,025 on (a double's step there is 2.3e-13), not under it
    expect(far.slice(0, 1023).every((v) => !v)).toBe(true)
    expect(far.slice(1023).every((v) => v)).toBe(true)
    expect(every(a)).toBe(0)
  })

  it('a zoom about the centre: far outside an ellipse, every pixel as the reference has it', () => {
    const z = S(1.004, -1.004 * 959.5 + 959.5, -1.004 * 539.5 + 539.5)
    const n = all(z)
    expect(n).toBeGreaterThan(0)
    expect(n).toBeLessThan(W * H)
    expect(every(z)).toBe(0)
    expect(every(S(0.9979, 1.2, -0.7))).toBe(0)
  })

  it('ranks tied columns and counts columns under each row threshold for stuck and carried', () => {
    const size: [number, number] = [23, 39]
    const [h, w] = size
    const moves = [T(Math.SQRT2, Math.SQRT2), T(1.8, 2.4), S(1.25, -3, -2), [0.997, 0, 0.28, 0, 1.004, 1.9, 0, 0, 0.999]]
    for (const a of moves) {
      const dx = Array.from({ length: w }, (_, x) => ((a[0]! * x + a[2]!) / a[8]! - x) ** 2)
      const cols = Uint32Array.from(dx, (v) => dx.filter((u) => u < v).length)
      for (const bound of [4, 9]) {
        const rows = Uint32Array.from({ length: h }, (_, y) => dx.filter((_, x) => !farAt(a, x, y, bound)).length)
        expect(farOf(a, size, bound)).toEqual({ cols, rows })
      }
    }
  })

  it('checks translations by spans of equal precision on both axes', () => {
    const m = T(0.125, -0.25)
    let reads = 0
    for (const i of [2, 5]) {
      const offset = m[i]!
      Object.defineProperty(m, i, { get: () => { reads++; return offset } })
    }
    expect(reaches(m, [0, W, 0, H], 4)).toBe(false)
    expect(reads).toBeLessThan(64)
    reads = 0
    const { cols, rows } = farOf(m)
    expect(cols.every(v => v === 0)).toBe(true)
    expect(rows.every(v => v === W)).toBe(true)
    expect(reads).toBeLessThan(64)
  })

  it('keeps exact ranks and threshold ties across powers of two, including a crossing of zero', () => {
    const n = 2049
    for (const offset of [1 - 2 ** -53, 2 - 2 ** -43, -(2 ** -44), -1.1, -1023.975, -2048.75, 2 ** 53, -(2 ** 53)]) {
      const squares = Array.from({ length: n }, (_, x) => (x + offset - x) ** 2)
      const ranks = new Map([...new Set(squares)].map(v => [v, squares.filter(q => q < v).length]))
      const { cols } = farOf(T(offset, 0), [1, n])
      expect(cols.every((v, i) => v === ranks.get(squares[i]!))).toBe(true)
      const move = T(0, offset)
      for (const bound of ranks.keys()) {
        const { rows } = farOf(move, [n, 1], bound)
        expect(rows.every((v, i) => v === Number(squares[i]! < bound))).toBe(true)
        expect(reaches(move, [0, 1, 13, n - 7], bound)).toBe(squares.slice(13, -7).some(v => v >= bound))
      }
    }
  })

  it('weights repeated squares by the full run and keeps exact ranks when every other column rounds differently', () => {
    const w = W
    for (const dx of [Math.SQRT2, 2 - 1e-13, 2 ** 53]) {
      const move = T(dx, 1)
      const squares = Array.from({ length: w }, (_, x) => (x + dx - x) ** 2)
      const bound = dx ** 2 + 1
      const { cols, rows } = farOf(move, [3, w], bound)
      const ranks = new Map<number, number>()
      for (const square of new Set(squares)) ranks.set(square, squares.filter((v) => v < square).length)
      expect(cols).toEqual(Uint32Array.from(squares, (v) => ranks.get(v)!))
      expect([...rows]).toEqual(Array(3).fill(squares.filter((v) => v + 1 < bound).length))
    }
  })

  it('adds the row square before comparing even when subtracting it would give a different count', () => {
    const bound = 2 ** 54 + 4
    const row = 2 ** 54
    expect(1.5 ** 2 + row).toBe(bound)
    expect(1.5 ** 2).toBeLessThan(bound - row)
    expect(farOf(T(1.5, 2 ** 27), [1, 64], bound).rows[0]).toBe(0)
  })

  it('gives equal ranks to both sides of a zoom, including a tied minimum', () => {
    for (const centre of [0, 15, 15.5, 31]) {
      const move = S(1.5, -centre / 2, 0)
      const values = Array.from({ length: 32 }, (_, x) => (x - centre) ** 2 / 4)
      const { cols, rows } = farOf(move, [5, 32], 4)
      expect([...cols]).toEqual(values.map((v) => values.filter((u) => u < v).length))
      expect([...rows]).toEqual(Array.from({ length: 5 }, (_, y) => values.filter((u) => u + y * y / 4 < 4).length))
    }
  })

  it('a move that is not separable has no integers: the card decides it in float32', () => {
    expect(() => farOf([1, 0.001, 0, 0, 1, 0, 0, 0, 1])).toThrow('separable')
    expect(() => farOf([1, 0, 0, 0, 1, 0, Number.EPSILON, 0, 1])).toThrow('separable')
  })
})

describe('the records the card reads (gate.wgsl `follow`)', () => {
  const lead = track('translation', [T(0, 0), T(3.5, 0), T(7, 0), T(10.5, 0)])
  const R = (r: number, dx: number, dy: number): Matrix => [Math.cos(r), -Math.sin(r), dx, Math.sin(r), Math.cos(r), dy, 0, 0, 1]
  const other = track('similarity', [R(0, 0, 0), R(0.001, -2, 1), R(0.002, -4, 2), R(0.003, -6, 3)])
  const shot = { tracks: [lead, track('identity', [T(0, 0), T(0, 0), T(0, 0), T(0, 0)]), other], count: 4 }
  const moving = movingOf(shot.tracks)

  it('builds frame positions and displacement ranks in the returned records', () => {
    const plan = planOf({ ...shot, lead: 0, tau: 0.01, curves: shot.tracks.map(curveOf) }, 1.4)
    using floats = vi.spyOn(Float32Array.prototype, 'set')
    using words = vi.spyOn(Uint32Array.prototype, 'set')
    const frame = frameWords(shot, moving, 1, frameAt(5, 2))
    const output = outputWords(shot, moving, plan, outputAt(5, 2))
    const carry = carryWords(T(2, 3))!
    expect(frame.words).toHaveLength(4 * FRAME_RECORD)
    expect(output).toHaveLength(2 * OUTPUT_RECORD)
    expect(carry).toHaveLength(W + H)
    expect(floats.mock.calls.filter(([src]) => src.length >= H)).toHaveLength(0)
    expect(words.mock.calls.filter(([src]) => src.length >= H)).toHaveLength(0)
  })

  it('fills only the column and row ranges of a borrowed rank table', () => {
    const a = S(1.01, -0.5, 2.5), size: [number, number] = [8, 13]
    const target = new Uint32Array(27).fill(999)
    const owned = farOf(a, size, 2)
    const ranks = farOf(a, size, 2, target.subarray(2))
    expect(ranks).toEqual(owned)
    expect(owned.cols.buffer).not.toBe(owned.rows.buffer)
    expect(ranks.cols.buffer).toBe(target.buffer)
    expect(ranks.rows.buffer).toBe(target.buffer)
    expect([...target.slice(0, 2), ...target.slice(23)]).toEqual(Array(6).fill(999))
    expect(() => farOf(a, size, 2, target.subarray(0, 20))).toThrow('rank storage')
  })

  it('shares translation tiles across tracks, with exact holds but no change of scale', () => {
    const diagonal = track('translation', [T(0, 0), T(3.5, -0.25), T(7, -0.5)])
    const second = track('translation', [T(0, 0), T(-1.5, 1.5), T(-3, 3)])
    const zoom = track('similarity', [T(0, 0), S(1.01, 3.5, -0.25), S(1.02, 7, -0.5)])
    const shared = (...tracks: Track[]) => frameWords({ tracks, count: 3 }, movingOf(tracks), 1, 0).shareColumns
    expect(shared(diagonal)).toBe(true)
    expect(shared(diagonal, second)).toBe(true)
    const stops = track('translation', [T(0, 0), T(3.5, -0.25), T(3.5, -0.25)])
    const partial = track('translation', [T(0, 0), T(3.5, -0.25), T(4.5, -0.25)])
    expect(shared(diagonal, stops)).toBe(true)
    expect(shared(diagonal, partial)).toBe(false)
    expect(shared(diagonal, zoom)).toBe(false)
    expect(shared(zoom)).toBe(false)
    const tilted = T(7, -0.5)
    tilted[1] = 1e-10
    expect(shared(track('similarity', [T(0, 0), T(3.5, -0.25), tilted]))).toBe(false)
  })

  it('the layout: the follows word, the holds plane and its tag, the identity\'s positions, the frames\' records, the outputs\', their CARRY integers', () => {
    expect(moving).toEqual([0, 2])
    expect([HOLDS, TAG - HOLDS, IDENT - TAG]).toEqual([W * H, W * H / 32, 64])
    expect(frameAt(1, 2) - frameAt(0, 2)).toBe(2 * 2 * FRAME_RECORD)
    expect(outputAt(0, 2)).toBe(frameAt(SLOTS, 2))
    expect(carryAt(0, 2)).toBe(outputAt(SLOTS, 2))
    expect(carryAt(1, 2) - carryAt(0, 2)).toBe(W + H)
    expect(wordsOf(2)).toBe(carryAt(SLOTS, 2))
  })

  it('a frame\'s steps: n - 1 then n + 1, each moving track, positions where separable; none past the shot', () => {
    const at = frameAt(3, 2)
    const { words: u, shareColumns } = frameWords(shot, moving, 0, at)
    expect(shareColumns).toBe(false)
    const f = new Float32Array(u.buffer)
    // n - 1 = -1 is past the shot: its records are left empty
    expect(u.subarray(0, 2 * FRAME_RECORD).every((v) => v === 0)).toBe(true)
    // n + 1, the lead: a translation of 3.5 px, separable, its positions after the record
    const o = 2 * FRAME_RECORD
    expect([u[o + 1], u[o + 2]]).toEqual([1, at + o + RECORD])
    expect(f[o + RECORD + 100]).toBe(unnormalized(103.5, W))
    expect(f[o + RECORD + W - 4]).toBe(W - 1)
    expect(f[o + RECORD + W - 3]).toBe(-1)
    expect(f[o + RECORD + W]).toBe(0)
    expect(FRAME_RECORD).toBe(RECORD + W + H)
    expect(u[o + 4]).toBe(0)
    // n + 1, the other: a turn, not separable (its rows depend on x), read per pixel
    expect(u[o + FRAME_RECORD + 1]).toBe(0)
    expect(u[o + FRAME_RECORD + 4]).toBe(1)
  })

  it('an output\'s readings: the lead flagged, far\'s integers and the rectangle where separable', () => {
    const plan = planOf({ tracks: shot.tracks, lead: 0, tau: 0.01, curves: shot.tracks.map((t) => curveOf(t)), count: 4 }, 1.4)
    const at = outputAt(5, 2)
    const u = outputWords(shot, moving, plan, at)
    const a = readingOf(lead, plan.n, plan.samples[0]!)
    expect([u[0], u[1], u[2], u[3]]).toEqual([1, 1, at + RECORD, at + RECORD + W])
    // known: render.shows reads the rectangle
    expect(u[4 + 3]).toBe(1)
    expect(Array.from(new Int32Array(u.buffer, (4 + 6) * 4, 4))).toEqual(rectOf(a, [H, W]))
    const far = farOf(a)
    expect(Array.from(u.subarray(RECORD, RECORD + W))).toEqual(Array.from(far.cols))
    expect(Array.from(u.subarray(RECORD + W, RECORD + W + H))).toEqual(Array.from(far.rows))
    expect([u[OUTPUT_RECORD], u[OUTPUT_RECORD + 1], u[OUTPUT_RECORD + 4 + 3]]).toEqual([0, 0, 0])
  })
})

// made-up masks, w x h
const w = 30, h = 20
const maskOf = (on: (x: number, y: number) => boolean): Mask => Uint8Array.from({ length: w * h }, (_, i) => (on(i % w, Math.floor(i / w)) ? 1 : 0))
const ones = (m: Mask) => m.reduce((s, v) => s + v, 0)
const point = (px: number, py: number) => (x: number, y: number) => x === px && y === py

describe('the model: ALONE\'s dilation', () => {
  it('one pixel grows to a 13 x 13 square, cut by the frame\'s edges', () => {
    expect(ones(dilate(maskOf(point(15, 10)), w, h))).toBe(13 * 13)
    expect(ones(dilate(maskOf(point(0, 0)), w, h))).toBe(7 * 7)
    expect(ones(dilate(maskOf(point(29, 3)), w, h))).toBe(7 * 10)
  })

  it('the card\'s dilation on follows words (rows, then columns of the rows) is the model\'s on each track', () => {
    let seed = 11
    const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32)
    const tracks = [0, 1, 2].map(() => ({ one: maskOf(() => random() < 0.5), held: maskOf(() => random() < 0.01) }))
    const words = Uint32Array.from({ length: w * h }, (_, i) => packed(tracks.map((t) => ({ strict: 1, may: 0, lone: t.one[i]!, held: t.held[i]! }))))
    const out = dilatedWords(words, w, h)
    tracks.forEach((t, s) => {
      const near = dilate(t.held, w, h)
      for (let i = 0; i < w * h; i++) {
        expect((out[i]! >>> (4 * s + 2)) & 1).toBe(t.one[i]! & (near[i]! ^ 1))
        // strict, may and held untouched
        expect((out[i]! >>> (4 * s)) & 0xb).toBe((words[i]! >>> (4 * s)) & 0xb)
      }
    })
  })

  it('the word: track s at bits 4s to 4s + 3, strict, may, lone, held; eight tracks fill it', () => {
    expect(packed([{ strict: 1, may: 0, lone: 0, held: 0 }, { strict: 0, may: 1, lone: 1, held: 1 }])).toBe(0b1110_0001)
    expect(packed(Array.from({ length: 8 }, () => ({ strict: 0, may: 0, lone: 0, held: 1 })))).toBe(0x88888888)
  })
})

describe('the model: `_follows` of a block moving 4 px a frame', () => {
  // frames 0 to 2 of 30 x 20: a bright 3 x 3 block at x = 8 + 4 k, rows 8 to 10; tau 0.1
  const frame = (k: number) => ({ w, h, v: Float64Array.from({ length: w * h }, (_, i) => (i % w >= 8 + 4 * k && i % w < 11 + 4 * k && Math.floor(i / w) >= 8 && Math.floor(i / w) < 11 ? 1 : 0)) })
  const frames = [0, 1, 2].map(frame)
  const steps = (n: number) => ({ [n - 1]: [-4, 0] as [number, number], [n + 1]: [4, 0] as [number, number] })

  it('in frame 1 the block\'s pixels outside both neighbours\' blocks follow the track, strictly', () => {
    const f = followsOf(frames, 1, steps(1), 0.1)
    const at = (m: Mask) => Array.from(m.keys()).filter((i) => m[i]).map((i) => [i % w, Math.floor(i / w)])
    // frame 1's block is x 12 to 14; frame 0's 8 to 10 and frame 2's 16 to 18 hold 0 around x 12 to 14 (3 x 3 ranges
    // reach x 11 and 15, which are 0), so `here` is 1 there; every one of its 9 pixels is sure from both sides
    expect(at(f.strict!)).toEqual([[12, 8], [13, 8], [14, 8], [12, 9], [13, 9], [14, 9], [12, 10], [13, 10], [14, 10]])
    // lone also where one neighbour proves it and the other cannot tell: the 0 pixels at the middle of the block's
    // trailing and leading edges, x 9 and 17 of row 9, whose 3 x 3 in frame 0 (in frame 2) is all block
    expect(at(f.lone)).toEqual([[12, 8], [13, 8], [14, 8], [9, 9], [12, 9], [13, 9], [14, 9], [17, 9], [12, 10], [13, 10], [14, 10]])
    // the 0 pixels where a neighbour's block was: here over tau, there 0 (frame m under the track shows 0 there too),
    // tells: the block moved over them; so they follow it too, may as well
    expect(ones(f.may!)).toBeGreaterThanOrEqual(9)
    expect(ones(f.held)).toBe(0)
  })

  it('at the shot\'s first frame: no strict nor may (ev:347), lone from the one neighbour', () => {
    const f = followsOf(frames, 0, steps(0), 0.1)
    expect(f.strict).toBeUndefined()
    expect(f.may).toBeUndefined()
    expect(ones(f.lone)).toBeGreaterThanOrEqual(9)
  })

  it('a neighbour that tells and does not prove it denies it: frame 2 has the block redrawn at half its value', () => {
    const redrawn = frame(2)
    redrawn.v.forEach((v, i) => { redrawn.v[i] = v / 2 })
    const f = followsOf([frame(0), frame(1), redrawn], 1, steps(1), 0.1)
    // frame 0 proves the block's middle follows the track; in frame 2 neither its place nor the track's holds it (here
    // and there over tau, so nothing held), and the track's step changes frame 2 there: denied
    expect(ones(f.held)).toBe(0)
    expect(f.lone[9 * w + 13]).toBe(0)
    expect(ones(f.strict!)).toBe(0)
  })

  it('a block held still beside it: held where the track reads other paint, and the lone pixels within 6 px taken off', () => {
    const still = (k: number) => {
      const f = frame(k)
      for (let y = 14; y < 17; y++) for (let x = 13; x < 16; x++) f.v[y * w + x] = 1
      return f
    }
    const f = followsOf([0, 1, 2].map(still), 1, steps(1), 0.1)
    expect(ones(f.held)).toBeGreaterThan(0)
    // the moving block's lone pixels are within 6 rows of the held block's: none left; strict does not look
    expect(ones(f.lone)).toBe(0)
    expect(ones(f.strict!)).toBe(9)
  })
})

describe('the model: stuck and torn on made-up masks (ev:372-388)', () => {
  const none = maskOf(() => false), all = maskOf(() => true)
  const at = (px: number, py: number) => maskOf(point(px, py))
  const a = (x: number) => maskOf((px) => px === x)
  // near everywhere; track 0 far, shown, changed everywhere
  const base = (): StuckIn => ({ near: all, tracks: { 0: { far: all, shows: all, over: all, past: all }, 1: { far: all, shows: all, over: all, past: all } } })
  const follows = (strict: Mask, may: Mask, lone: Mask, held = none) => ({ strict, may, lone, held })

  it('stuck: near, claimed by a strict track, and every track that may carry it moves it far and over 2 tau', () => {
    const s = base()
    s.tracks[1]!.far = a(5)
    const r = stuckOf(s, { 0: follows(maskOf((x) => x < 10), maskOf((x) => x < 10), none), 1: follows(none, maskOf((x) => x >= 4 && x < 6), none) })
    // x 4 and 5: may carry under track 1 too; it is far only at x = 5
    expect(Array.from({ length: w }, (_, x) => r.stuck[x])).toEqual(Array.from({ length: w }, (_, x) => (x < 10 && x !== 4 ? 1 : 0)))
    expect(ones(r.torn)).toBe(0)
  })

  it('a slow track can veto the lead through may alone, even before the lead in the list', () => {
    const s = base()
    s.tracks[0]!.far = none
    const slow = follows(a(1), maskOf(x => x < 2), all)
    const lead = follows(all, all, all)
    const out = stuckOf(s, { 0: slow, 1: lead })
    expect(Array.from(out.stuck.slice(0, 3))).toEqual([0, 0, 1])
    expect(ones(out.torn)).toBe(0)
  })

  it('stuck: not near, not claimed, or a may track that changes it little: none', () => {
    const s = base()
    s.near = maskOf((x) => x !== 3)
    s.tracks[0]!.over = maskOf((x) => x !== 7)
    const r = stuckOf(s, { 0: follows(maskOf((x) => x < 10), maskOf((x) => x < 12), none), 1: follows(none, none, none) })
    expect(Array.from({ length: 14 }, (_, x) => r.stuck[x])).toEqual([1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0])
  })

  it('torn: near, claimed by a lone track, and every moving track moves it far, inside frame n and over NEAR', () => {
    const s = base()
    s.tracks[1]!.shows = maskOf((x) => x !== 2)
    s.tracks[1]!.past = maskOf((x) => x !== 4)
    s.tracks[0]!.far = maskOf((x) => x !== 6)
    const r = stuckOf(s, { 0: follows(none, none, maskOf((x) => x < 8)), 1: follows(none, none, none) })
    expect(Array.from({ length: 10 }, (_, x) => r.torn[x])).toEqual([1, 1, 0, 1, 0, 1, 0, 1, 0, 0])
    expect(ones(r.stuck)).toBe(0)
  })

  it('at the shot\'s ends (no strict): nothing stuck, torn as ever', () => {
    const r = stuckOf(base(), { 0: { lone: at(3, 3), held: none } })
    expect(ones(r.stuck)).toBe(0)
    expect(ones(r.torn)).toBe(1)
  })
})

describe('the made-up card case, by the model (tests/gate/made-up.ts)', () => {
  const frames = [0, 1, 2].map((k) => ({ w: W, h: H, v: Float64Array.from({ length: W * H }, (_, i) => madeUpAt(k, i % W, Math.floor(i / W))) }))
  const lead = madeUpTrack(W, H)
  const moved = { tracks: [lead], lead: 0, tau: MADE_UP.tau, curves: [curveOf(lead)], count: MADE_UP.count }
  const list = (m: Mask) => Array.from(m.keys()).filter((i) => m[i])

  it.for(MADE_UP.instants)('t = %s: stuck and torn as stated by hand, every comparison far from its bound', (t) => {
    const plan = planOf(moved, t)
    const n = plan.n
    const a = readingOf(lead, n, plan.samples[0]!)
    expect(plan.lead.translation && plan.lead.y.whole && !plan.lead.x.whole).toBe(true)
    // frame n moved by the lead, along x: geometry._shift_axis's taps over x + base - 3 .. x + base + 4
    const src = frames[n]!.v, mv = new Float64Array(W * H)
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let s = 0
        for (let k = 0; k < 8; k++) s += plan.lead.x.w[k]! * src[y * W + Math.min(W - 1, Math.max(0, x + plan.lead.x.base + k - 3))]!
        mv[y * W + x] = s
      }
    }
    const tau = f32(MADE_UP.tau), far = farOf(a), rect = rectOf(a, [H, W])
    let margin = Infinity
    const near = new Uint8Array(W * H), over = new Uint8Array(W * H), past = new Uint8Array(W * H), farM = new Uint8Array(W * H), shows = new Uint8Array(W * H)
    for (let i = 0; i < W * H; i++) {
      const x = i % W, y = Math.floor(i / W)
      const held = Math.abs(Math.min(1, Math.max(0, mv[i]!)) - src[i]!), change = Math.abs(mv[i]! - src[i]!)
      near[i] = held <= tau ? 1 : 0
      over[i] = change > 2 * tau ? 1 : 0
      past[i] = change > NEAR32 ? 1 : 0
      farM[i] = far.cols[x]! >= far.rows[y]! ? 1 : 0
      shows[i] = x >= rect[0] && x < rect[1] && y >= rect[2] && y < rect[3] ? 1 : 0
      if (y >= 495 && y < 540) margin = Math.min(margin, ...[held - tau, change - 2 * tau, change - NEAR32].map((d) => (Math.abs(d) < 1e-12 ? Infinity : Math.abs(d))))
    }
    // the card's float32 sums can move no comparison
    expect(margin).toBeGreaterThan(1e-3)
    const f = followsOf(frames, n, { [n - 1]: [-MADE_UP.speed, 0], [n + 1]: [MADE_UP.speed, 0] }, tau)
    const r = stuckOf({ near, tracks: { 0: { far: farM, shows, over, past } } }, { 0: f })
    const want = madeUpAnswer(W)[t as 0.4 | 1.4]
    expect(list(r.stuck)).toEqual(want.stuck)
    expect(list(r.torn)).toEqual(want.torn)
  })
})

describe('(the review of step 5, findings 3 and 4) the made-up case of two tracks at the edge, by the model (tests/gate/made-up.ts)', () => {
  const frames = [0, 1, 2].map((k) => ({ w: W, h: H, v: Float64Array.from({ length: W * H }, (_, i) => twoAt(k, i % W, Math.floor(i / W)) / 65535) }))
  const tracks = twoTracks(W, H)
  const moved = { tracks, lead: 0, tau: TWO.tau, curves: tracks.map((k) => curveOf(k)), count: TWO.count }
  const list = (m: Mask) => Array.from(m.keys()).filter((i) => m[i])
  const want = twoAnswer(W)

  // (3.5 s alone, past vitest's 5 s when the whole suite runs beside it)
  it('t = 1.4: the border\'s stuck pixels and torn as stated by hand, every comparison that decides one far from its bound', { timeout: 60_000 }, () => {
    const plan = planOf(moved, 1.4)
    const n = plan.n
    const readings = Object.fromEntries(tracks.map((k, i) => {
      const a = readingOf(k, n, plan.samples[i]!)
      return [i, [a[2]!, a[5]!] as [number, number]]
    }))
    expect(n).toBe(1)
    for (const [i, r] of Object.entries(readings)) r.forEach((d, j) => expect(d).toBeCloseTo(Number(i) === j ? -2.4 : 0, 12))
    const tau = f32(TWO.tau)
    const follows = Object.fromEntries(tracks.map((_, i) => [i, followsOf(frames, n, { [n - 1]: i ? [0, -TWO.speed] : [-TWO.speed, 0], [n + 1]: i ? [0, TWO.speed] : [TWO.speed, 0] }, tau)]))
    const s = stuckInOf(frames[n]!, readings, 0, tau, new Set(want.bad))
    const r = stuckOf(s, follows)
    expect(want.stuck.filter((i) => !r.stuck[i])).toEqual([])
    expect(want.notStuck.filter((i) => r.stuck[i])).toEqual([])
    expect(list(r.torn)).toEqual(want.torn)
    // judged on the moved frame's 0.526 at (1, 900), it would not be stuck
    const s2 = stuckInOf(frames[n]!, readings, 0, tau, new Set(want.bad.filter((i) => i !== want.switched)))
    expect(stuckOf(s2, follows).stuck[want.switched]).toBe(0)
    // and with L alone, the torn rows would be every row of both columns from row 1
    const alone = stuckOf({ near: s.near, tracks: { 0: s.tracks[0]! } }, { 0: follows[0]! })
    expect(list(alone.torn).filter((i) => i % W === 960).length).toBe(H - 1)
    // the card's float32 sums can move no comparison of a claimed pixel
    const src = frames[n]!.v
    const mv = Object.fromEntries(Object.entries(readings).map(([i, [dx, dy]]) => [i, movedBy(frames[n]!, dx, dy)]))
    let margin = Infinity
    for (let i = 0; i < W * H; i++) {
      if (!Object.values(follows).some((f) => f.strict![i] || f.lone[i])) continue
      const ds = Object.values(mv).flatMap((m) => [Math.abs(m[i]! - src[i]!) - 2 * tau, Math.abs(m[i]! - src[i]!) - NEAR32])
      if (i % W >= 3) ds.push(Math.abs(Math.min(1, Math.max(0, mv[0]![i]!)) - src[i]!) - tau)
      margin = Math.min(margin, ...ds.map((d) => (Math.abs(d) < 1e-12 ? Infinity : Math.abs(d))))
    }
    expect(margin).toBeGreaterThan(1e-3)
  })
})
