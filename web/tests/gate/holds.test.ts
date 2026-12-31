import { describe, expect, it, vi } from 'vite-plus/test'

import type { Matrix, Track } from '../../src/record/track.ts'
import type { Plan } from '../../src/render/host.ts'

import { farAt } from '../../src/gate/follows.ts'
import { AUTO_CARRY, CARRY, carriedAt, carries, carryWords, CELLS, holdsBefore, IDENTITY_AT, identityRecord, jobAt, jobRecords, jobWords, othersOf, proofSides, recordAt, sidesOf, weightAt } from '../../src/gate/holds.ts'
import { CARRIED } from '../../src/gate/moved.ts'
import { CH, CW, finished, GRID } from '../../src/gate/order.ts'
import { H, unnormalized, W } from '../../src/host.ts'
import { NEAR32 } from '../../src/render/host.ts'
import { nearest } from '../../src/record/timeline.ts'
import { curveOf, mul, sample } from '../../src/record/track.ts'
import { rectOf } from '../../src/render/host.ts'
import { carriedOf, holdsOf } from './follows-model.ts'
import { caseOf, GATE_CASES, tracksOfCase } from './gate-golden.ts'

// (slice 6, step 6) What the host gives the gate's holds proof and carried (src/gate/holds.ts): the CARRY test that says
// which outputs read a proof (evaluate.carried's `out.any()`, ev:426-427), the lead's CARRY integers, the evidence's
// records of a frame's proof, and which proofs a batch runs before which output.

const T = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const Z = (s: number, dx: number, dy: number): Matrix => [s, 0, dx, 0, s, dy, 0, 0, 1]
const R = (deg: number, dx: number, dy: number): Matrix => {
  const c = Math.cos(deg * Math.PI / 180), s = Math.sin(deg * Math.PI / 180)
  return [c, -s, dx, s, c, dy, 0, 0, 1]
}

/** evaluate.carried's `out` as the reference writes it, every pixel: shown (render.shows, the outer centres widened by
 * 1e-6) and moved CARRY px or more, in doubles; whether any pixel is, and the mask. */
const outOf = (a: Matrix, w = W, h = H) => {
  const e = 1e-6
  const m = new Uint8Array(w * h)
  let any = false
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const d = a[6]! * x + a[7]! * y + a[8]!
      const sx = (a[0]! * x + a[1]! * y + a[2]!) / d, sy = (a[3]! * x + a[4]! * y + a[5]!) / d
      const shown = sx >= -e && sx <= w - 1 + e && sy >= -e && sy <= h - 1 + e
      if (shown && farAt(a, x, y, CARRY * CARRY)) {
        m[y * w + x] = 1
        any = true
      }
    }
  }
  return { any, m }
}
/** The card's `far` from the CARRY integers (gate.wgsl gateMasks): cols[x] >= rows[y]. */
const cardFar = (a: Matrix) => {
  const c = carryWords(a)!
  return (x: number, y: number) => c[x]! >= c[W + y]!
}

describe('the CARRY test (evaluate.carried\'s out.any(), ev:426-427)', () => {
  it('checks separable motion without sorting columns for a pixel mask', () => {
    const sort = vi.spyOn(Float64Array.prototype, 'sort')
    try {
      const answers = [T(3, 0), T(-1.5, 0), Z(1.002, -0.5, 0)].map((a) => carries(a))
      expect(answers).toEqual([true, false, true])
      expect(sort).not.toHaveBeenCalled()
      expect(carryWords(T(3, 0))).toHaveLength(W + H)
      expect(carryWords(Z(1.002, -0.5, 0))).toHaveLength(W + H)
      expect(sort).not.toHaveBeenCalled()
      // A displacement this large rounds adjacent columns in opposite directions.
      expect(carryWords(T(2 ** 53, 0))).toHaveLength(W + H)
      expect(sort).toHaveBeenCalledOnce()
    } finally {
      sort.mockRestore()
    }
  })

  it('matches every visible pixel for separable pans, cropped zooms and reflected axes', () => {
    const w = 47, h = 31
    const cases = [
      T(1e9, -1e8), T(-w, 0), T(w - 1, 0), T(0, 1 - h), T(0, h), T(w - 1 + 2e-6, 0),
      T(0.125, -2.875), T(1.8, -2.4), T(-2.4, 1.8), T(2, Math.sqrt(5)), T(2, Math.sqrt(5) - 1e-12),
      Z(1.1, -2.3, -1.5), Z(0.9, 2.3, 1.5), Z(-1, w - 1, h - 1),
    ]
    let seed = 91
    const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
    for (let i = 0; i < 384; i++) {
      const angle = 2 * Math.PI * random(), offset = 3 + ((i % 7) - 3) * 1e-14
      cases.push(T(offset * Math.cos(angle), offset * Math.sin(angle)))
      const z = i % 2 ? 1 : 2.5
      cases.push([z + random() * 0.1, 0, 5 * random() - 3, 0, z - random() * 0.1, 5 * random() - 2, 0, 0, z])
    }
    for (const a of cases) expect(carries(a, undefined, [h, w]), String(a)).toBe(outOf(a, w, h).any)
  })

  it('a pan of exactly 3 px carries; a hair under (3 - 1e-9) does not; the card\'s integers are the reference\'s on every pixel', () => {
    for (const [a, want] of [[T(3, 0), true], [T(0, -3), true], [T(3 - 1e-9, 0), false], [T(-2.9, 0.5), false], [T(2.9, 0.9), true]] as const) {
      const ref = outOf(a)
      expect([a[2], a[5], carries(a)]).toEqual([a[2], a[5], want])
      expect(ref.any).toBe(want)
      const far = cardFar(a)
      const [x0, x1, y0, y1] = rectOf(a, [H, W])
      let off = 0
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if ((x >= x0 && x < x1 && y >= y0 && y < y1 && far(x, y) ? 1 : 0) !== ref.m[y * W + x]) off++
      expect(off).toBe(0)
    }
  })

  it('a pan whose square lies at 9 within the rounding of x + d - x: carried exactly where the reference rounds to 9', () => {
    // 3 - 1e-13: (x + d) - x rounds to 3 for some columns and not for others
    const a = T(3 - 1e-13, 0)
    const ref = outOf(a)
    let far = 0
    for (let x = 0; x < W; x++) if (ref.m[540 * W + x]) far++
    const [, x1] = rectOf(a, [H, W])
    expect(far).toBeGreaterThan(0)
    expect(far).toBeLessThan(x1)
    expect(carries(a)).toBe(true)
    const card = cardFar(a)
    for (let x = 0; x < W; x++) expect(x < x1 && card(x, 540) ? 1 : 0).toBe(ref.m[540 * W + x])
  })

  it('a zoom whose corners carry and whose centre does not: carries, the card\'s integers the reference\'s pixels', () => {
    // 1 % about the centre: 9.6 px at the left and right edges, 0 at the centre
    const a: Matrix = [1.01, 0, -0.01 * 959.5, 0, 1.01, -0.01 * 539.5, 0, 0, 1]
    const ref = outOf(a)
    expect(ref.m[540 * W + 960]).toBe(0)
    expect(ref.any).toBe(true)
    expect(carries(a)).toBe(true)
    const far = cardFar(a)
    const [x0, x1, y0, y1] = rectOf(a, [H, W])
    let off = 0, on = 0
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const mine = x >= x0 && x < x1 && y >= y0 && y < y1 && far(x, y) ? 1 : 0
        if (mine !== ref.m[y * W + x]) off++
        on += mine
      }
    }
    expect([off, on > 0, on < W * H]).toEqual([0, true, true])
    // a zoom of 0.1 %: 0.96 px at the edges, nothing carried
    expect(carries(Z(1.001, -0.001 * 959.5, -0.001 * 539.5))).toBe(false)
  })

  it('a lead the frame does not show: nothing carried', () => {
    expect(outOf(T(2000, 0)).any).toBe(false)
    expect(carries(T(2000, 0))).toBe(false)
  })

  it('a turn (not separable): no where every corner lies under CARRY, yes where one reaches it; never no where a pixel the reference shows carries', () => {
    for (const [a, want] of [[R(0.05, 0, 0), false], [R(0.2, 0, 0), true], [R(0.05, 2.5, 0), true], [R(0.05, 1, 0), false]] as const) {
      expect(carries(a)).toBe(want)
      if (!want) expect(outOf(a).any).toBe(false)
      else expect(outOf(a).any).toBe(true)
    }
    // a homography: by its affine part where its terms move a position under 1e-6 of itself, the region widened and the
    // bound lowered by what they may move it; else always made
    expect(carries([1, -2.2e-32, 0, 1.2e-32, 1, 3.9e-31, 1.6e-21, 3.6e-20, 1])).toBe(false)
    expect(carries([1, 0, 2.9999, 0, 1, 0, 1e-11, 0, 1])).toBe(true)
    expect(carries([1, 0, 2.99, 0, 1, 0, 1e-11, 0, 1])).toBe(false)
    expect(carries([1, 0, 0, 0, 1, 0, 1e-9, 0, 1])).toBe(true)
  })

  it('a zoom in with a turn whose frame corners carry but are not shown: no, as the reference', () => {
    // 2 % in about the centre and a turn of 0.05 degrees: the corners move 22 px but read outside the frame; what is
    // shown lies within 3 px of where it reads only near the centre, here everywhere under 3
    const c = Math.cos(0.0005), s = Math.sin(0.0005), k = 1 / 1.002
    const a: Matrix = [k * c, -k * s, 959.5 - k * (c * 959.5 - s * 539.5), k * s, k * c, 539.5 - k * (s * 959.5 + c * 539.5), 0, 0, 1]
    expect(outOf(a).any).toBe(false)
    expect(farAt(a, 0, 0, CARRY * CARRY)).toBe(false)
    const b: Matrix = [1.02 * c, -1.02 * s, 959.5 - 1.02 * (c * 959.5 - s * 539.5), 1.02 * s, 1.02 * c, 539.5 - 1.02 * (s * 959.5 + c * 539.5), 0, 0, 1]
    expect(farAt(b, 0, 0, CARRY * CARRY)).toBe(true)
    const ref = outOf(b)
    expect(carries(b)).toBe(ref.any)
  })

  it('a zoom in whose frame corners move CARRY px but read outside the frame: the region it shows decides, no', () => {
    // 0.273 % in about the centre and a turn of 1e-7: the frame's corners move 3.005 px, the corners of what is shown 2.997
    const s = 1.00273, c = Math.cos(1e-7), n = Math.sin(1e-7)
    const a: Matrix = [s * c, -s * n, 959.5 - s * (c * 959.5 - n * 539.5), s * n, s * c, 539.5 - s * (n * 959.5 + c * 539.5), 0, 0, 1]
    expect(farAt(a, 0, 0, CARRY * CARRY)).toBe(true)
    expect(outOf(a).any).toBe(false)
    expect(carries(a)).toBe(false)
  })

  it('random affine leads on a small frame: never no where a pixel the reference shows carries', () => {
    let seed = 7
    const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32)
    let yes = 0, more = 0
    for (let i = 0; i < 400; i++) {
      const angle = (random() - 0.5) * 0.2, scale = 1 + (random() - 0.5) * 0.3
      const c = scale * Math.cos(angle), s = scale * Math.sin(angle)
      const a: Matrix = [c, -s, (random() - 0.5) * 12, s, c, (random() - 0.5) * 12, 0, 0, 1]
      const ref = outOf(a, 64, 36).any, mine = carries(a, undefined, [36, 64])
      if (ref) expect(mine).toBe(true)
      yes += ref ? 1 : 0
      more += mine && !ref ? 1 : 0
    }
    expect(yes).toBeGreaterThan(50)
    expect(more).toBeLessThan(40)
  })

  it('only between source frames and strictly inside the shot (ev:592): not at a whole instant, not at t <= 0 or t >= count - 1', () => {
    // 10 px a frame: 4 px from frame n at n +- 0.4
    const track: Track = { model: 'translation', support: 1, size: [H, W], frames: 5, matrices: Float64Array.from({ length: 45 }, (_, i) => (i % 9 === 2 ? 10 * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)) }
    const shot = { tracks: [track], count: 5 }
    const curve = curveOf(track)
    const plan = (t: number) => ({ t, n: nearest(t, 5), leadTrack: 0, samples: [sample(track, t, curve)] }) as unknown as Plan
    expect([0.4, 1.6, 3.6].map((t) => carriedAt(shot, plan(t)))).toEqual([true, true, true])
    expect([-0.4, 0, 2, 4, 4.4].map((t) => carriedAt(shot, plan(t)))).toEqual([false, false, false, false, false])
    // a whole instant whose reading would carry (a made-up sample 4 px off frame 2): still none, it makes no row
    expect(carriedAt(shot, { t: 2, n: 2, leadTrack: 0, samples: [[1, 0, 16, 0, 1, 0, 0, 0, 1]] } as unknown as Plan)).toBe(false)
    expect(carriedAt(shot, { t: 2.1, n: 2, leadTrack: 0, samples: [[1, 0, 16, 0, 1, 0, 0, 0, 1]] } as unknown as Plan)).toBe(true)
  })
  it('from the floor of the shot on: half a pixel for live Auto', () => {
    const plan = (dx: number) => ({ t: 2.1, n: 2, leadTrack: 0, samples: [T(-dx, 0)] }) as unknown as Plan
    const track: Track = { model: 'translation', support: 1, size: [H, W], frames: 5, matrices: Float64Array.from({ length: 45 }, (_, i) => (i % 9 % 4 ? 0 : 1)) }
    const at = (carry?: number) => [0.499, 0.5, 2.999, 3].map((dx) => carriedAt({ tracks: [track], count: 5, carry }, plan(dx)))
    expect(at(AUTO_CARRY)).toEqual([false, true, true, true])
    expect(at()).toEqual([false, false, false, true])
    const all = (dx: number, carry?: number) => { const c = carryWords(T(dx, 0), carry)!; return c[0]! >= c[W]! }
    expect([all(0.5, AUTO_CARRY), all(0.499, AUTO_CARRY), all(0.5), all(3)]).toEqual([true, false, false, true])
    // under a turn, by the corner that moves farthest
    const turn = (px: number): Matrix => { const a = px / Math.hypot((W - 1) / 2, (H - 1) / 2), x = (W - 1) / 2, y = (H - 1) / 2; return [1, -a, a * y, a, 1, -a * x, 0, 0, 1] }
    expect([carries(turn(0.6), AUTO_CARRY), carries(turn(0.4), AUTO_CARRY), carries(turn(0.6))]).toEqual([true, false, false])
  })
  it('weighs thin lines, of a drawing carried by under 3 px, so that over 16 pixels of them are over the bound of 50', () => {
    const plan = (dx: number) => ({ t: 2.1, n: 2, leadTrack: 0, samples: [T(-dx, 0)] }) as unknown as Plan
    const shot = { tracks: [{ model: 'translation' as const, support: 1, size: [H, W] as [number, number], frames: 5, matrices: Float64Array.from({ length: 45 }, (_, i) => (i % 9 % 4 ? 0 : 1)) }], count: 5, carry: AUTO_CARRY }
    expect([0.5, 2.999, 3, 8].map((dx) => weightAt(shot, plan(dx)))).toEqual([3, 3, 1, 1])
    expect([16, 17].map((n) => n * weightAt(shot, plan(0.5)) > CARRIED)).toEqual([false, true])
  })
})

describe('the records of a frame\'s proof (evidence.wgsl `plan`)', () => {
  const tracks: Track[] = [
    { model: 'translation', support: 0.6, size: [H, W], frames: 6, matrices: Float64Array.from({ length: 54 }, (_, i) => (i % 9 === 2 ? 4 * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)) },
    { model: 'similarity', support: 0.3, size: [H, W], frames: 6, matrices: Float64Array.from({ length: 54 }, (_, i) => [1 + 0.01 * Math.floor(i / 9), 0.002 * Math.floor(i / 9), -3, -0.002 * Math.floor(i / 9), 1 + 0.01 * Math.floor(i / 9), 1, 0, 0, 1][i % 9]!) },
  ]
  const shot = { tracks, count: 6 }
  it('writes each proof directly into the selected host window, clearing absent sides and old tracks', () => {
    const memory = new Float32Array(jobWords(2) + 17).fill(37)
    const spare = memory.subarray(9, 9 + jobWords(2))
    for (const [n, more, job] of [[3, true, 2], [0, false, 0], [5, true, 1]] as const) {
      const others = more ? [1] : []
      const expected = jobRecords(shot, 0, others, n, job)
      const got = jobRecords(shot, 0, others, n, job, spare)
      expect(got.buffer === memory.buffer).toBe(true)
      expect(got.byteOffset).toBe(spare.byteOffset)
      expect(got.length).toBe(expected.length)
      const bits = new Uint32Array(got.buffer, got.byteOffset, got.length)
      const source = new Uint32Array(expected.buffer)
      expect(bits.every((v, i) => v === source[i])).toBe(true)
      if (n > 0) expect(bits[4]).toBe((-4) >>> 0)
      expect(memory.subarray(0, 9).every(v => v === 37)).toBe(true)
      expect(memory.subarray(9 + jobWords(1)).every(v => v === 37)).toBe(true)
    }
    expect(() => jobRecords(shot, 0, [1], 2, 1, spare.subarray(0, jobWords(1) - 1))).toThrow(/storage/)
  })

  it('retains the original matrix product and float rounding for all quarter-pixel offsets', () => {
    const moves = [T(-0.5, 0.5), T(-0.4999999999999999, 1.49999999999999),
      T(0.1162224859, -0.20600079),
      [1, 0, 0.3281831, 0, 1, 0, 0, 0, 0.95],
      [1, 0, 0, 0, 1, 0.04752324, 0, 0, 0.9],
      [1.0008, 0, -0.09119, 0, 0.984, 0.07183, 0, 0, 1.00247],
      [-0.75, 0, 1440, 0, -0.75, 810, 0, 0, 0.75]]
    for (const a of moves) {
      const matrices = Float64Array.from([...T(0, 0), ...a])
      const track = { ...tracks[0]!, frames: 2, matrices }
      const words = jobRecords({ tracks: [track], count: 2 }, 0, [], 0, 1)
      const at = recordAt(1, 0, 1, 0) - jobAt(1, 0)
      const offset = new Uint32Array(words.buffer)[at + 29]! - jobAt(1, 0)
      const expected = new Float32Array(4 * (W + H))
      for (const [k, delta] of [-0.25, 0, 0.25].entries()) {
        const x = mul(T(delta, 0), a), y = mul(T(0, delta), a)
        for (let i = 0; i < W; i++) expected[k * W + i] = unnormalized((x[0]! * i + x[2]!) / x[8]!, W)
        for (let i = 0; i < H; i++) expected[3 * W + k * H + i] = unnormalized((y[4]! * i + y[5]!) / y[8]!, H)
      }
      for (const [size, scale, shift, index] of [[W, a[0]!, a[2]!, 0], [H, a[4]!, a[5]!, W]] as const) {
        for (let i = 0; i < size; i++) {
          const point = (scale * i + shift) / a[8]!
          expected[3 * (W + H) + index + i] = Number(point >= -0.5 && point <= size - 0.5)
        }
      }
      expect(expected.every((v, i) => Object.is(v, words[offset + i]))).toBe(true)
    }
  })

  it('the identity first, then per job and side the lead\'s step and each other\'s, each with its block where separable', () => {
    const id = identityRecord()
    const u = new Uint32Array(id.buffer)
    expect([u[0], u[29], u[30]]).toEqual([0, 32, 0])
    expect(IDENTITY_AT).toBe(0)
    const at = jobAt(2, 1)
    expect(jobAt(3, 1) - at).toBe(jobWords(1))
    const words = jobRecords(shot, 0, othersOf(0, [0, 1]), 3, 2)
    const v = new Uint32Array(words.buffer)
    // side 0 (frame 2), the lead: a translation of -4 px, separable, its block inside the job and named absolutely
    const lead0 = recordAt(2, 1, 0, 0) - at
    expect([v[lead0], v[lead0 + 30]]).toEqual([0, 0])
    const block = v[lead0 + 29]! - at
    expect(block).toBeGreaterThanOrEqual(4 * 32)
    expect(block + 4 * W + 4 * H).toBeLessThanOrEqual(jobWords(1))
    // its centre's positions: column 100 reads 96
    expect(words[block + W + 100]).toBeCloseTo(96, 3)
    // side 0, the other: not separable, read per pixel (no block)
    const other0 = recordAt(2, 1, 0, 1) - at
    expect([v[other0], v[other0 + 30], v[other0 + 29]]).toEqual([1, 1, 0])
    // side 1 (frame 4): records of their own
    expect(recordAt(2, 1, 1, 0) - recordAt(2, 1, 0, 0)).toBe(2 * 32)
  })

  it('a neighbour past the shot is left out (ev:404-405); the lead\'s steps a translation by side', () => {
    expect(sidesOf(0, 6)).toEqual([1])
    expect(sidesOf(5, 6)).toEqual([0])
    expect(sidesOf(3, 6)).toEqual([0, 1])
    const words = jobRecords(shot, 0, [1], 0, 0)
    const side0 = words.subarray(recordAt(0, 1, 0, 0) - jobAt(0, 1), recordAt(0, 1, 1, 0) - jobAt(0, 1))
    expect(side0.every((x) => x === 0)).toBe(true)
    expect(proofSides(shot, 0, 3)).toEqual({ sides: [0, 1], plain: [true, true], paired: true })
    expect(proofSides(shot, 1, 3)).toEqual({ sides: [0, 1], plain: [false, false], paired: false })
    expect(proofSides(shot, 0, 5)).toEqual({ sides: [0], plain: [true, false], paired: false })
    expect(proofSides(shot, 0, 0)).toEqual({ sides: [1], plain: [false, true], paired: false })
  })

  it('keeps near translations without a separable position table on the separate motion pass', () => {
    const t = tracks[0]!
    const matrices = t.matrices!.slice()
    matrices[9 * 4 + 1] = 1e-10
    expect(proofSides({ tracks: [{ ...t, matrices }], count: 6 }, 0, 3))
      .toEqual({ sides: [0, 1], plain: [true, true], paired: false })
  })
})

describe('the models of carried and of the plane (tests/gate/follows-model.ts), on made-up masks, answers by hand', () => {
  // a frame of 12 x 8, 0 everywhere; the judged image 1 in columns 6 to 10 of rows 3 to 5; frame n's proof holds columns
  // 5 to 9 of rows 2 to 4
  const w = 12, h = 8
  const frame = { w, h, v: new Float64Array(w * h) }
  const judged = Float64Array.from({ length: w * h }, (_, i) => (i % w >= 6 && i % w <= 10 && Math.floor(i / w) >= 3 && Math.floor(i / w) <= 5 ? 1 : 0))
  const holds = Uint8Array.from({ length: w * h }, (_, i) => (i % w >= 5 && i % w <= 9 && Math.floor(i / w) >= 2 && Math.floor(i / w) <= 4 ? 1 : 0))
  const list = (m: Uint8Array) => Array.from(m.keys()).filter((i) => m[i]).map((i) => `${i % w},${Math.floor(i / w)}`)
  it('carried: shown, moved CARRY px or more, held, over NEAR', () => {
    // 3.5 px right: shown up to column 7 (7 + 3.5 = 10.5 <= 11); held and changed in columns 6 to 9 of rows 3 and 4
    expect(list(carriedOf(frame, judged, holds, [3.5, 0]))).toEqual(['6,3', '7,3', '6,4', '7,4'])
    // 3 px left, exactly CARRY: shown from column 3
    expect(list(carriedOf(frame, judged, holds, [-3, 0]))).toEqual(['6,3', '7,3', '8,3', '9,3', '6,4', '7,4', '8,4', '9,4'])
    // under CARRY: none
    expect(list(carriedOf(frame, judged, holds, [2.9, 0.5]))).toEqual([])
    // a change of exactly NEAR is not over it
    const near = Float64Array.from(judged, (v) => v * NEAR32)
    expect(list(carriedOf(frame, near, holds, [3.5, 0]))).toEqual([])
  })
  it('the plane: proven by a neighbour, following the lead to none, told by every neighbour; one neighbour at the shot\'s ends', () => {
    const s = (proven: boolean, follows: boolean, told: boolean) => ({ proven, follows, told })
    expect(holdsOf([s(true, false, true), s(false, false, true)])).toBe(true)
    expect(holdsOf([s(true, false, true), s(false, true, true)])).toBe(false)
    expect(holdsOf([s(true, false, true), s(true, false, false)])).toBe(false)
    expect(holdsOf([s(false, false, true), s(false, false, true)])).toBe(false)
    expect(holdsOf([s(true, false, true)])).toBe(true)
    expect(holdsOf([s(true, true, true)])).toBe(false)
  })
})

// Keep the original bitonic network as a reference for holdsGrid. Equal values use cell order.
const LAST = 0x8000
const gridOnCard = (cells: Float32Array, at: number) => {
  const n = CW * CH
  const out = new Float32Array(GRID)
  for (let ch = 0; ch < 3; ch++) {
    const gv = new Float32Array(n), gs = new Uint32Array(2048)
    let m = 0
    for (let k = 0; k < 2048; k++) {
      if (k >= n) {
        gs[k] = k | LAST
        continue
      }
      const ok = cells[at + 2 * (ch * n + k) + 1]! > 320
      gv[k] = cells[at + 2 * (ch * n + k)]!
      gs[k] = ok ? k : k | LAST
      m += ok ? 1 : 0
    }
    const sooner = (a: number, b: number) => {
      const la = (a & LAST) !== 0, lb = (b & LAST) !== 0
      if (la !== lb) return lb
      if (la) return a < b
      return gv[a]! < gv[b]! || (gv[a] === gv[b] && a < b)
    }
    for (let size = 2; size <= 2048; size *= 2) {
      for (let stride = size >> 1; stride > 0; stride >>= 1) {
        for (let t = 0; t < 1024; t++) {
          const i = 2 * t - (t & (stride - 1)), j = i + stride
          const up = (i & size) === 0
          const a = gs[i]!, b = gs[j]!
          if (sooner(b, a) === up) {
            gs[i] = b
            gs[j] = a
          }
        }
      }
    }
    const whole = m > 0 ? gv[gs[(m - 1) >> 1]!]! : 0
    for (let j = m; j < 2048; j++) if ((gs[j]! & ~LAST) < n) gv[gs[j]! & ~LAST] = whole
    for (let k = 0; k < n; k++) {
      const x = k % CW, y = Math.floor(k / CW)
      const nine: number[] = []
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) nine.push(gv[Math.min(CH - 1, Math.max(0, y + dy)) * CW + Math.min(CW - 1, Math.max(0, x + dx))]!)
      let mid = 0
      for (let a = 0; a < 9; a++) {
        let rank = 0
        for (let b = 0; b < 9; b++) if (nine[b]! < nine[a]! || (nine[b] === nine[a] && b < a)) rank++
        if (rank === 4) mid = nine[a]!
      }
      out[ch * n + k] = mid
    }
  }
  return out
}

describe('(the review of step 6, 1) the lighting\'s grids on the card', () => {
  // made-up cells: medians from a few values (ties), 0 and -0 among them, counts about the bound
  let seed = 7
  const rand = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648
  const cellsOf = (values: number[], valid: number) => {
    const c = new Float32Array(2 * CELLS)
    for (let i = 0; i < CELLS; i++) {
      c[2 * i] = values[Math.floor(rand() * values.length)]!
      c[2 * i + 1] = rand() < valid ? 321 + Math.floor(rand() * 1279) : Math.floor(rand() * 321)
    }
    return c
  }
  const bits = (f: Float32Array) => Array.from(new Uint32Array(f.buffer, f.byteOffset, f.length))
  it('holdsGrid\'s selections are `finished`\'s to the bit: ties, 0 and -0, few cells counting, none', () => {
    expect(CELLS).toBe(2 * GRID)
    const sets = [[0, -0, 0.001, -0.001], [-0, 0], [0.5, 0.25, -0.125, 3e-5, -0.75], Array.from({ length: 50 }, () => Math.fround(rand() - 0.5))]
    for (const values of sets) {
      for (const valid of [1, 0.9, 0.5, 0.01, 0]) {
        const c = cellsOf(values, valid)
        for (const at of [0, CELLS]) expect(bits(gridOnCard(c, at))).toEqual(bits(finished(c, at)))
      }
    }
  })
  it('replaces missing cells with the lower zero by eligible cell order', () => {
    const n = CW * CH, c = new Float32Array(CELLS)
    const put = (channel: number, k: number, v: number) => c.set([v, 321], 2 * (channel * n + k))
    for (let i = 0; i < GRID; i++) c.set([0, 320], 2 * i)
    put(0, 255, -0)
    put(0, 256, 0)
    put(1, 255, 0)
    put(1, 256, -0)
    put(2, 0, 1)
    put(2, 1, -1)
    put(2, 2, 2)
    put(2, 256, 0)
    put(2, n - 1, -0)
    const grid = bits(finished(c))
    expect([grid[600], grid[n + 600], grid[2 * n + 600]]).toEqual([0x80000000, 0, 0x80000000])
    expect(bits(gridOnCard(c, 0))).toEqual(grid)
  })
  it('the zero the host picks among 0 and -0 is the one the card picks', () => {
    // channel 0's cells 0 and -0 in turn, every count over the bound
    const c = new Float32Array(CELLS)
    for (let k = 0; k < CW * CH; k++) {
      c[2 * k] = k % 3 ? -0 : 0
      c[2 * k + 1] = 1000
    }
    const host = bits(finished(c, 0)).slice(0, CW * CH)
    expect(host.some((b) => b === 0x80000000) && host.some((b) => b === 0)).toBe(true)
    expect(bits(gridOnCard(c, 0)).slice(0, CW * CH)).toEqual(host)
  })
})

describe('which proofs a batch runs', () => {
  const o = (n: number, carried = true) => ({ n, carried })
  it('a frame\'s proof before its first output that reads it', () => {
    expect(holdsBefore([o(3, false), o(4), o(4), o(5), o(5, false), o(6)], undefined)).toEqual([[], [{ n: 4 }], [], [{ n: 5 }], [], [{ n: 6 }]])
  })
  it('the plane already holding the frame: nothing again; another frame or none: made', () => {
    expect(holdsBefore([o(4), o(4), o(5)], 4)).toEqual([[], [], [{ n: 5 }]])
    expect(holdsBefore([o(4)], 3)).toEqual([[{ n: 4 }]])
    expect(holdsBefore([o(4, false), o(4)], undefined)).toEqual([[], [{ n: 4 }]])
  })
})

// With the goldens: the frames the reference made a proof for are those of an output the CARRY test says yes to, on
// every case: none missing, and on a separable lead (where the test is exact) none more
describe.skipIf(!GATE_CASES.length)('the golden cases: the frames the reference made a proof for', () => {
  it('every case: no frame missing; no frame more where the lead is a translation', { timeout: 120_000 }, () => {
    const off: string[] = []
    let made = 0, more = 0
    for (const name of GATE_CASES) {
      const c = caseOf(name)
      if (c.lead === null) continue
      const tracks = tracksOfCase(name, c)
      const lead = tracks[c.lead]!
      const curve = curveOf(lead)
      const shot = { tracks, count: c.count }
      const mine = new Set<number>()
      for (const t of c.instants) {
        const n = nearest(t, c.count)
        if (carriedAt(shot, { t, n, leadTrack: c.lead, samples: tracks.map((k, i) => (i === c.lead ? sample(k, t, curve) : [1, 0, 0, 0, 1, 0, 0, 0, 1])) } as unknown as Plan)) mine.add(n)
      }
      const theirs = new Set(c.holds.map((h) => h.n))
      made += theirs.size
      for (const n of theirs) if (!mine.has(n)) off.push(`${name}: frame ${n} missing`)
      for (const n of mine) {
        if (theirs.has(n)) continue
        more++
        if (lead.model === 'translation') off.push(`${name}: frame ${n} more`)
      }
    }
    // (11 Dec: 2,851 made by the reference, 410 more on similarity leads, a proof the card makes and nobody reads)
    expect(made).toBe(2851)
    expect(more).toBeLessThan(made / 4)
    expect(off).toEqual([])
  })
})
