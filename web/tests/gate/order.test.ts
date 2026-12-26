import type { FrontSample } from '../../src/gate/order.ts'
import type { Track } from '../../src/record/track.ts'

import { describe, expect, it } from 'vite-plus/test'

import { LONGEST } from '../../src/host.ts'
import { IDENTITY, matrixOf } from '../../src/record/track.ts'
import { apartOf, apartShare, AUTO_LAYERS, CH, colourMotion, CW, extraAttempt, finished, frontOf, GRID, isGraphic, kth, lastingOf, longOf, leadOf, looksOf, meanOf, noiseOf, noisePairs, orderOf, rankOf, shareOf, sharesOf, sharesPlan, speedOf, stepBetween, stepOf } from '../../src/gate/order.ts'
import { caseOf, ORDER_CASES, pairsOf, tauOf, tracksOfCase } from './order-golden.ts'

// The host of the order (src/gate/order.ts, the host's part of src/gate/evidence.ts): each rule at its edge on made up
// tracks, then replayed on every golden shot of web/tools/analysis.py order (its tracks, its sampled frames' means and
// tau's percentiles as the reference made them): the lead, the speeds, the frames apart and sampled, the share, the
// order with the reason's very words, tau to the bit.

const size: [number, number] = [1080, 1920]
/** A track of translations by (dx, dy) a frame from frame `from` on (held before), `n` frames. */
const panning = (n: number, dx: number, dy = 0, support = 0.1, from = 0): Track => {
  const m = new Float64Array(9 * n)
  for (let k = 0; k < n; k++) m.set([1, 0, dx * Math.max(0, k - from), 0, 1, dy * Math.max(0, k - from), 0, 0, 1], 9 * k)
  return { model: 'translation', support, size, frames: n, matrices: m }
}
const still = (n: number, support = 0.2): Track => ({ model: 'identity', support, size, frames: n })

describe('the order on made up tracks', () => {
  it('requires more than a thousandth of a frame to fail the stationary RGB prediction', async () => {
    const card = {
      noise: async (_frame: unknown, pairs: number[], steps: number[][]) => {
        expect(steps).toEqual(pairs.map(() => IDENTITY))
        return { tau: 4 / 255 }
      },
      outside: async (_frame: unknown, pairs: number[], tau: number) => pairs.map((p) => p === 17 && tau <= 4 / 255 ? 2074 : 2073),
    }
    const frame = (q: number) => q
    expect(await colourMotion(card, frame, [0, 17], 5 / 255)).toBe(false)
    expect(await colourMotion(card, frame, [0, 17])).toBe(true)
    expect(await colourMotion(card, frame, [0, 16], 4 / 255)).toBe(false)
    expect(await colourMotion(card, frame, [0, 17], 4 / 255)).toBe(true)
  })

  it('a pair that disagrees even at eight codes needs no second noise measurement', async () => {
    const card = {
      noise: async () => { throw new Error('not needed') },
      outside: async (_frame: unknown, pairs: number[], tau: number) => {
        expect(tau).toBe(8 / 255)
        return pairs.map(() => 2074)
      },
    }
    expect(await colourMotion(card, (q) => q, [0, 1])).toBe(true)
  })

  it('_speed: the fastest travel over SPAN frames, a frame', () => {
    expect(speedOf(panning(20, 2))).toBeCloseTo(2, 12)
    // a shot shorter than SPAN: over the whole shot
    expect(speedOf(panning(5, 3))).toBeCloseTo(3, 12)
    // a shake inside the span does not count as speed: back and forth by 4 px
    const shake = panning(20, 0)
    for (let k = 0; k < 20; k++) shake.matrices![9 * k + 2] = k % 2 ? 4 : 0
    expect(speedOf(shake)).toBeCloseTo(0, 12)
  })
  it('_lead: the moving track of most support, the first of equals', () => {
    expect(leadOf([still(10, 0.9), panning(10, 1, 0, 0.1), panning(10, 2, 0, 0.3)])).toBe(2)
    expect(leadOf([still(10), panning(10, 1, 0, 0.3), panning(10, 2, 0, 0.3)])).toBe(1)
    expect(leadOf([still(10)])).toBeUndefined()
  })
  it('the frames apart: steps a pixel apart or more, every len // 8-th, 8 at most', () => {
    const a = panning(40, 1), b = panning(40, 0)
    // a step exactly 1 px apart counts; 0.999 does not
    expect(apartOf(a, b).apart).toEqual(Array.from({ length: 38 }, (_, i) => i + 1))
    expect(apartOf(panning(40, 0.999), b).apart).toEqual([])
    const { picks } = apartOf(a, b)
    expect(picks).toEqual([1, 5, 9, 13, 17, 21, 25, 29])
    // under 8 frames apart: every one
    expect(apartOf(panning(6, 1), panning(6, 0)).picks).toEqual([1, 2, 3, 4])
  })
  it('the looks for a graphic: each begins where the last one ended, and one ends after the move', () => {
    const chain = (n: number, every: number) => Array.from({ length: n }, (_, k) => [every * k, every * (k + 1)])
    expect(looksOf(panning(24, 1))).toEqual([...chain(5, 4), [19, 23]])
    expect(looksOf(panning(25, 1))).toEqual(chain(6, 4))
    expect(looksOf(panning(120, 1))).toEqual([...chain(29, 4), [115, 119]])
    expect(looksOf(panning(240, 1))).toEqual([...chain(29, 8), [231, 239]])
    expect(looksOf(panning(360, 1))).toEqual([...chain(29, 12), [347, 359]])
    expect(looksOf(panning(121, 1))[0]).toEqual([0, 5])
    for (let n = 1; n <= LONGEST; n++) expect(looksOf(panning(n, 3)).length).toBeLessThanOrEqual(30)
    expect(looksOf(panning(5, 1))).toEqual([[0, 4]])
    expect(looksOf(panning(4, 9))).toEqual([[0, 3]])
    expect(looksOf(panning(1, 9))).toEqual([])
  })
  it('a look for a graphic: the camera carried the corner that moves most by 2.5 px', () => {
    expect(looksOf(panning(60, 0.625)).slice(0, 2)).toEqual([[0, 4], [4, 8]])
    expect(looksOf(panning(60, 0.62)).slice(0, 2)).toEqual([[0, 5], [5, 10]])
    expect(looksOf(panning(60, 0.1))).toEqual([[0, 25], [25, 50], [34, 59]])
    expect(looksOf(panning(60, 0.04))).toEqual([])
    // it rests for 50 frames, then moves by 1 px a frame
    expect(looksOf(panning(62, 1, 0, 0.1, 50))).toEqual([[49, 53], [53, 57], [57, 61]])
    // it stops at a frame: the last look ends in the rest, also where the move is shorter than a look, or the shot ends before
    const stops = (frames: number, dx: number, at: number) => ({ ...panning(frames, dx), matrices: panning(frames, dx).matrices!.map((v, i) => i % 9 === 2 ? Math.min(v, dx * at) : v) })
    expect(looksOf(stops(40, 1, 10))).toEqual([[0, 4], [4, 8], [7, 14]])
    expect(looksOf(stops(40, 9, 2))).toEqual([[0, 4], [1, 6]])
    expect(looksOf(stops(12, 1, 10))).toEqual([[0, 4], [4, 8], [7, 11]])
    expect(looksOf(stops(240, 1, 100)).at(-1)).toEqual([97, 108])
    // drawn on threes, also with fewer than four steps in a look
    const threes = panning(17, 3)
    expect(looksOf({ ...threes, matrices: threes.matrices!.map((v, i) => i % 9 === 2 ? v - v % 9 : v) })).toEqual([[0, 4], [4, 8], [8, 12], [12, 16]])
  })
  it('a look at a zoom takes four steps of the lead, and begins where an earlier one did', () => {
    const zoom = (steps: number[], model: Track['model'] = 'similarity'): Track => ({ ...panning(steps.length, 1), model,
      matrices: Float64Array.from(steps.flatMap((k) => [1 + 0.003 * k, 0, 0, 0, 1 + 0.003 * k, 0, 0, 0, 1])) })
    const on = (frames: number, every: number) => Array.from({ length: frames }, (_, n) => n - n % every)
    expect(looksOf(zoom(on(17, 1)))).toEqual([[0, 4], [4, 8], [8, 12], [12, 16]])
    expect(looksOf(zoom(on(17, 2), 'homography'))).toEqual([[0, 4], [0, 8], [4, 12], [8, 16]])
    expect(looksOf(zoom(on(28, 3)))).toEqual([[0, 4], [0, 8], [0, 12], [4, 16], [8, 20], [12, 24], [16, 27]])
    // it rests for four frames first
    expect(looksOf(zoom([0, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 7, 8]))).toEqual([[0, 4], [0, 8], [8, 12]])
    // also over a rest
    expect(looksOf(zoom([0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5, 6, 7, 8]))).toEqual([[0, 4], [0, 12], [11, 15]])
  })
  it('two looks show a graphic where they cover half a second, or beside a cut or a rest of the camera', () => {
    const pairs = (...looks: [number, number][]) => lastingOf(looks).toString(2)
    expect(pairs([0, 4], [4, 8], [8, 12], [12, 16], [16, 20])).toBe('1001')
    expect(pairs([0, 5], [5, 11], [11, 17], [17, 22], [22, 27])).toBe('1011')
    expect(pairs([0, 4], [4, 8])).toBe('1')
    expect(pairs([0, 4])).toBe('0')
    // it rests from frame 16 on
    expect(pairs([0, 4], [4, 8], [8, 12], [12, 16], [20, 24], [24, 28], [28, 32], [32, 36])).toBe('1011101')
    expect(pairs([0, 4], [4, 8], [8, 12], [12, 16], [19, 23], [23, 27], [27, 31], [31, 35])).toBe('1000001')
    expect(lastingOf(looksOf(panning(360, 1)))).toBe(2 ** (30 - 1) - 1)
  })
  it('two, three and four looks last where they cover 16 frames, or 12 beside a cut or a rest of the camera', () => {
    const runs = (...looks: [number, number][]) => longOf(looks).map((bits) => bits.toString(2))
    expect(runs([0, 4], [4, 8], [8, 12], [12, 16], [16, 20], [19, 23])).toEqual(['0', '1', '111'])
    expect(runs([0, 5], [5, 10], [10, 15], [15, 20], [20, 25])).toEqual(['0', '101', '11'])
    expect(runs([0, 6], [6, 12], [12, 18], [18, 24], [24, 30])).toEqual(['1001', '111', '11'])
    expect(runs([0, 8], [8, 16], [16, 24], [23, 31])).toEqual(['111', '11', '1'])
    // the last look may lie nearly on the one before
    expect(runs([0, 4], [4, 8], [8, 12], [12, 16], [12, 17])).toEqual(['0', '1', '11'])
    // it rests from frame 16 on
    expect(runs([0, 4], [4, 8], [8, 12], [12, 16], [20, 24], [24, 28], [28, 32], [32, 36])).toEqual(['0', '111111', '11111'])
    // too short to tell
    expect(runs([0, 4], [4, 8], [7, 11])).toEqual(['0', '0', '0'])
    expect(longOf([])).toEqual([0, 0, 0])
  })
  it('a graphic has many pixels, or some that stand for longer than a part of a drawing does', () => {
    expect([[2001, 0], [2000, 256], [300, 257], [257, 0]].map(([pixels, lasting]) => isGraphic({ pixels: pixels!, lasting: lasting! }))).toEqual([true, false, true, false])
  })
  it('the share: the median of the sampled means, the mean of the two middle ones', () => {
    expect(shareOf([0.001, 0.003, 0.002])).toBe(0.002)
    expect(shareOf([0.001, 0.003, 0.002, 0.004])).toBe(0.0025)
    expect(shareOf([])).toBe(0)
    expect(meanOf(10368, 1920 * 1080)).toBe(Math.fround(10368 * Math.fround(1 / (1920 * 1080))))
  })
  it('_apart: the largest share but the lead\'s, the first of equals, and what it does', () => {
    const tracks = [still(10), panning(10, 2), panning(10, 1)]
    expect(apartShare([0.004, 1, 0.004], tracks, 1)).toEqual({ share: 0.004, does: 'holds still' })
    expect(apartShare([0.004, 1, 0.006], tracks, 1)).toEqual({ share: 0.006, does: 'moves on a track of its own' })
  })
  it('_order: the reasons, word for word, each at its bound', () => {
    expect(orderOf([still(10)], () => [])).toEqual({ order: ['repeat'], reason: 'no moving track was found' })
    expect(orderOf([still(20), panning(20, 0.49)], () => [0, 1]).reason).toBe('nothing moves faster than 0.49 px a frame, under 0.5: nothing to gain (under a quarter of a pixel between two outputs)')
    expect(orderOf([still(20), panning(20, 0.5, 0, 0.0049)], () => [0, 1])).toEqual({ order: ['repeat'], reason: 'no moving track carries 0.5% of the frame (at most 0.49%)' })
    let asked = false
    expect(orderOf([still(20), panning(20, 0.5, 0, 0.005)], () => { asked = true; return [0.0049, 1] })).toEqual({ order: ['moved', 'repeat'], reason: '0.49% of the frame holds still, under 0.5%: one moving image' })
    expect(asked).toBe(true)
    expect(orderOf([still(20), panning(20, 1), panning(20, 2, 0, 0.05)], () => [0.001, 1, 0.005], true)).toEqual({ order: ['layers', 'repeat'], reason: '0.50% of the frame moves on a track of its own over one moving track' })
    // live Auto's own limit takes the bound's place, and nothing else's
    expect(orderOf([still(20), panning(20, 1)], () => [0.0299, 1], false, 0.03)).toEqual({ order: ['moved', 'repeat'], reason: '2.99% of the frame holds still, under 3.0%: one moving image' })
    expect(orderOf([still(20), panning(20, 1)], () => [0.03, 1], false, 0.03).order).toEqual(['repeat'])
    expect(orderOf([still(20), panning(20, 1, 0, 0.0049)], () => [0, 1], false, 0.03).reason).toBe('no moving track carries 0.5% of the frame (at most 0.49%)')
    // the shares are not asked of a shot the speed or the support ends
    expect(orderOf([still(20), panning(20, 0.2)], () => { throw new Error('asked') }).order).toEqual(['repeat'])
  })
  it('_order with layers switched off (cli.AUTO_LAYERS, the default): repeat, the share kept after the prefix', () => {
    expect(AUTO_LAYERS).toBe(false)
    let asked = false
    expect(orderOf([still(20), panning(20, 1), panning(20, 2, 0, 0.05)], () => { asked = true; return [0.001, 1, 0.005] })).toEqual({ order: ['repeat'], reason: 'layers are switched off: 0.50% of the frame moves on a track of its own over one moving track' })
    expect(asked).toBe(true)
    expect(orderOf([still(20), panning(20, 1)], () => [0.12, 1], false)).toEqual({ order: ['repeat'], reason: 'layers are switched off: 12.00% of the frame holds still over one moving track' })
    // under the bound the switch changes nothing
    expect(orderOf([still(20), panning(20, 0.5, 0, 0.005)], () => [0.0049, 1])).toEqual({ order: ['moved', 'repeat'], reason: '0.49% of the frame holds still, under 0.5%: one moving image' })
  })
  it('tau: the pairs, the rank, the clip', () => {
    expect(noisePairs(50)).toEqual([0, 6, 13, 20, 27, 34, 41, 48])
    expect(rankOf(10)).toBe(4)
    expect(kth(Float32Array.from([5, 1, 4, 2, 3]), 2)).toBe(2)
    // the selection against a sort on many values with ties, every rank of a few
    const many = Float32Array.from({ length: 5001 }, (_, i) => Math.fround(((i * 7919) % 1013) / 1013))
    const sorted = Float32Array.from(many).sort()
    for (const k of [1, 2, 1500, 2501, 4999, 5001]) expect(kth(many, k)).toBe(sorted[k - 1])
    expect(noiseOf([0, 0, 0, 0, 0, 0, 0, 0])).toBe(3 / 255)
    expect(noiseOf([1, 1, 1, 1, 1, 1, 1, 1])).toBe(8 / 255)
    expect(noiseOf([0.004, 0.004, 0.004, 0.005, 0.006, 0.007, 0.007, 0.007])).toBe(3.6 * ((0.005 + 0.006) / 2))
  })
  it('the lighting\'s grid: a cell of 320 pixels or fewer takes its channel\'s median, then the 3 x 3 median', () => {
    const cells = new Float32Array(2 * GRID)
    for (let k = 0; k < GRID; k++) { cells[2 * k] = (k % (CW * CH)) / 1000; cells[2 * k + 1] = 1600 }
    // cell 0 of each channel counts 320 pixels: NaN, so the channel's median over the cells
    for (let c = 0; c < 3; c++) cells[2 * (c * CW * CH) + 1] = 320
    const g = finished(cells)
    // cell (1, 1) of channel 0: the median of its 3 x 3, cell 0 replaced by the lower middle of cells 1 to 1295 (648)
    const nine = [648, 1, 2, 48, 49, 50, 96, 97, 98].map((v) => Math.fround(v / 1000))
    expect(g[49]).toBe(nine.sort((a, b) => a - b)[4])
    expect(g[49]).toBe(Math.fround(50 / 1000))
    // one pixel more and cell 0 is its own value
    for (let c = 0; c < 3; c++) cells[2 * (c * CW * CH) + 1] = 321
    expect(finished(cells)[0]).toBe(Math.fround(1 / 1000))
    // two cells under: 1294 left, the lower of the two middle ones (cell 648, not 649) fills them; cell 0's 3 x 3 is
    // six of them and three others
    for (let c = 0; c < 3; c++) { cells[2 * (c * CW * CH) + 1] = 320; cells[2 * (c * CW * CH + 1) + 1] = 320 }
    expect(finished(cells)[0]).toBe(Math.fround(648 / 1000))
  })
  it('the front: both neighbours prove unless the front moves, then each by what it shows redrawn', () => {
    const c = [10, 20, 30, 40, 0, 100, 0, 100]
    expect(frontOf(c, false).count).toBe(40)
    expect(frontOf(c, true).count).toBe(40)
    // the previous neighbour shows 50% redrawn, the next none: only the next proves
    expect(frontOf([10, 20, 30, 40, 50, 100, 0, 100], true)).toMatchObject({ count: 30, proves: [false, true] })
    // both under DRAWN: both prove
    expect(frontOf([10, 20, 30, 40, 1, 100, 2, 100], true).count).toBe(40)
    // both over DRAWN and equal: each is at most the other's, both prove
    expect(frontOf([10, 20, 30, 40, 50, 100, 50, 100], true)).toMatchObject({ count: 40, proves: [true, true] })
  })
})

// (wire2, T3: the review of eb93f31) each rule the golden replay or the made up pans above left untested, with made up
// numbers: every one red under the mutation the review named
// (wire3, Part B 4) cli.shares as one port (the shadow's, the harness's): on made up tracks and a made up card that
// counts what it is asked
describe('an extra attempt', () => {
  const lead = { fastest: 0.6, support: 0.006, share: 0.0096 }
  it('needs a lead of 0.6 px a frame and 0.6% of the frame, whatever share is allowed', () => {
    expect(extraAttempt(lead, 1)).toBe(true)
    expect(extraAttempt({ ...lead, fastest: 0.59 }, 1)).toBe(false)
    expect(extraAttempt({ ...lead, support: 0.0059 }, 1)).toBe(false)
  })
  it('is made only under a motion limit, for a share up to that limit', () => {
    expect(extraAttempt(lead)).toBe(false)
    expect(extraAttempt({ ...lead, share: 0.03 }, 0.03)).toBe(true)
    expect(extraAttempt({ ...lead, share: 0.030001 }, 0.03)).toBe(false)
  })
})

describe('cli.shares, one port', () => {
  it('reads overlapping centres once per track and restores each sample in its original order', async () => {
    const tracks = [panning(12, 2), still(12), panning(12, -3)]
    const plan = sharesPlan(tracks, 12)
    const groups = [[1, [2, 5, 8]], [2, [2, 5, 8]], [1, [3, 5, 7]], [1, [2, 3, 5]]] as const
    plan.others = groups.map(([track, picks]) => ({ track, apart: [...picks], picks: [...picks] }))
    const requests: number[][] = [], held: number[][] = []
    const card = {
      noise: async () => ({ tau: 0.02 }),
      fronts: async (_f: unknown, picks: FrontSample[]) => {
        requests.push(picks.map((p) => p.n))
        return picks.map(({ n, moving, step }) => {
          expect(step(n, n - 1)[2]).toBe(moving ? 3 : 0)
          expect(step(n, n + 1)[2]).toBe(moving ? -3 : 0)
          return { count: n + (moving ? 10 : 0) }
        })
      },
    }
    const run = () => sharesOf(tracks, plan, card, (q) => q, async (picks) => { held.push([...picks]) })
    const result = await run()
    expect(requests).toEqual([[2, 2, 3, 5, 5, 7, 8, 8]])
    expect(held).toEqual(requests)
    expect(result.fronts.map((r) => r.got.map((p) => p.count))).toEqual([[2, 5, 8], [12, 15, 18], [3, 5, 7], [2, 3, 5]])
    expect(result.shares).toEqual([1, meanOf(5, 1920 * 1080), meanOf(15, 1920 * 1080)])
    expect(await run()).toEqual(result)
    expect(requests).toHaveLength(2)
  })

  it('refuses a partial row of front counts before using it for any median', async () => {
    const tracks = [panning(12, 2), still(12)]
    const card = {
      noise: async () => ({ tau: 0.02 }),
      fronts: async (_frame: unknown, picks: FrontSample[]) => picks.slice(1).map(() => ({ count: 1 })),
    }
    await expect(sharesOf(tracks, sharesPlan(tracks, 12), card, (q) => q)).rejects.toThrow('Incomplete front counts')
  })

  // (samplings1, 19 Dec 2026) The live path reads what cli.shares reads. From 13 to 19 Dec the shadow's call gave a
  // third argument, `local`, and the plan sampled each moving other track twice more: on the frames where the lead
  // rests ("rest") and on those where that track steps ("changes"), its share the largest of its samplings. Measured
  // against the reference they refused its conversions for a redraw on a few frames (web/NOTES.md, 19 Dec 2026).
  // `asLive` makes that old call: whatever comes after the count, the plan is the reference's.
  const asLive = (tracks: Track[], n: number) => (sharesPlan as (tracks: Track[], count: number, local?: boolean) => ReturnType<typeof sharesPlan>)(tracks, n, true)
  /** What cli.shares reads: one entry for each track but the lead, its frames apart and its centres, and the frames
   * tau's pairs and those centres need. */
  const referenceOf = (tracks: Track[], n: number) => {
    const lead = leadOf(tracks)!
    const others = tracks.flatMap((t, i) => (i === lead ? [] : [{ track: i, ...apartOf(tracks[lead]!, t) }]))
    const frames = new Set([...noisePairs(n).flatMap((q) => [q, q + 1]), ...others.flatMap((o) => o.picks.flatMap((q) => [q - 1, q, q + 1]))])
    return { others, frames }
  }
  const expectReference = (plan: ReturnType<typeof sharesPlan>, tracks: Track[], n: number) => {
    const ref = referenceOf(tracks, n)
    expect(new Set(plan.others.map((o) => o.track)).size).toBe(plan.others.length)
    expect(plan.others).toEqual(ref.others)
    expect([...plan.frames].sort((x, y) => x - y)).toEqual([...ref.frames].sort((x, y) => x - y))
  }

  it('a second track moving while the lead rests: the centres alone, as cli.shares, give moved on the live path', async () => {
    const n = 64, a = panning(n, 2), b = panning(n, -2, 0, 0.06, 40)
    for (let k = 32; k < n; k++) a.matrices![9 * k + 2] = 64
    const tracks = [still(n), a, b]
    const check = async (live: boolean, later: boolean) => {
      const plan = live ? asLive(tracks, n) : sharesPlan(tracks, n)
      expectReference(plan, tracks, n)
      const card = {
        noise: async () => ({ tau: 0.02 }),
        fronts: async (_f: unknown, picks: FrontSample[]) => {
          expect(picks.length).toBeLessThanOrEqual(8)
          for (const { n: q } of picks) for (const d of [-1, 0, 1]) expect(plan.frames.has(q + d)).toBe(true)
          return picks.map(({ n, moving }) => ({ count: moving && (n >= 40) === later ? 200_000 : 2000 }))
        },
      }
      const { shares } = await sharesOf(tracks, plan, card, (q) => q)
      return orderOf(tracks, () => shares)
    }
    // the second track's own motion (from frame 40, while the lead rests) on two of its eight centres: under 0.5%
    expect((await check(false, true)).order[0]).toBe('moved')
    expect((await check(true, true)).order[0]).toBe('moved')
    // what its centres themselves see stays theirs, on both paths
    expect((await check(false, false)).reason).toContain('layers are switched off: 9.65%')
    expect((await check(true, false)).reason).toContain('layers are switched off: 9.65%')
  })

  it('a second track that holds for most of the shot, then moves: the centres alone give moved on the live path', async () => {
    const n = 48
    const tracks = [panning(n, 2), panning(n, -12, 0, 0.002, 30)]
    const card = {
      noise: async () => ({ tau: 0.02 }),
      fronts: async (_f: unknown, picks: FrontSample[]) => picks.map(({ n }) => ({ count: n >= 30 ? 150_000 : 0 })),
    }
    const check = async (live: boolean) => {
      const plan = live ? asLive(tracks, n) : sharesPlan(tracks, n)
      expectReference(plan, tracks, n)
      const { shares } = await sharesOf(tracks, plan, card, (q) => q)
      return orderOf(tracks, () => shares)
    }
    expect((await check(false)).order[0]).toBe('moved')
    expect((await check(true)).order[0]).toBe('moved')
  })

  it('never plans a second sampling of a track, on the live path or off it', () => {
    const shots: [string, Track[], number][] = []
    {
      const n = 64, a = panning(n, 2), b = panning(n, -2, 0, 0.06, 40)
      for (let k = 32; k < n; k++) a.matrices![9 * k + 2] = 64
      shots.push(['a second track moves while the lead rests', [still(n), a, b], n])
    }
    shots.push(['a second track holds, then steps', [panning(48, 2), panning(48, -12, 0, 0.002, 30)], 48])
    shots.push(['two pans together', [panning(48, 2), panning(48, -12)], 48])
    {
      const n = 32, a = panning(n, 2), b = panning(n, 3, 0, 0.02, 29)
      shots.push(['a late pan beside a still', [a, b, still(n)], n])
      const rests = panning(n, 2)
      for (let k = 16; k < n; k++) rests.matrices![9 * k + 2] = 32
      shots.push(['the lead rests half the shot', [rests, b, still(n)], n])
    }
    {
      const n = 96, a = panning(n, 3)
      for (let k = 20; k < 60; k++) a.matrices![9 * k + 2] = 60
      for (let k = 60; k < n; k++) a.matrices![9 * k + 2] = 60 + 3 * (k - 60)
      const b = panning(n, -4, 1, 0.03, 30), c = panning(n, 5, 0, 0.02, 70)
      for (let k = 50; k < n; k++) b.matrices![9 * k + 2] = -80
      shots.push(['a lead that rests, two tracks that step on and off', [still(n, 0.4), a, b, c], n])
    }
    for (const [what, tracks, n] of shots) {
      for (const plan of [sharesPlan(tracks, n), asLive(tracks, n)]) {
        const seen = plan.others.map((o) => o.track)
        expect(new Set(seen).size, what).toBe(seen.length)
        expect(seen.length, what).toBe(tracks.length - 1)
        expectReference(plan, tracks, n)
      }
    }
  })

  it('reads tau\'s pairs and each other track\'s sampled frames; tau from the track of most support; the lead 1', async () => {
    const n = 40
    const tracks = [still(n, 0.3), panning(n, 3, 0, 0.1), panning(n, 3, 0, 0.05, 20)]
    const plan = sharesPlan(tracks, n)
    expect(plan.lead).toBe(1)
    expect(plan.most).toBe(0)
    expect(plan.pairs).toEqual(noisePairs(n))
    expect(plan.others.map((o) => o.track)).toEqual([0, 2])
    // the still track lies apart from the pan on every frame; the late pan only before frame 20
    expect(plan.others[0]!.picks).toEqual(apartOf(tracks[1]!, tracks[0]!).picks)
    expect(plan.others[1]!.picks.every((q) => q < 21)).toBe(true)
    for (const o of plan.others) for (const q of o.picks) for (const d of [-1, 0, 1]) expect(plan.frames.has(q + d)).toBe(true)
    for (const q of plan.pairs) expect(plan.frames.has(q) && plan.frames.has(q + 1)).toBe(true)
    const asked: FrontSample[] = []
    let steps: unknown[] = []
    const card = {
      noise: async (_f: unknown, _p: number[], s: unknown[]) => { steps = s; return { tau: 0.02 } },
      fronts: async (_f: unknown, picks: FrontSample[], _b: unknown, thr: number) => {
        expect(thr).toBe(0.02)
        expect(picks.length).toBeLessThanOrEqual(8)
        asked.push(...picks)
        return picks.map(({ n }) => ({ count: (n + 1) * 1000 }))
      },
    }
    let held = 0
    const got = await sharesOf(tracks, plan, card, (q) => q, async () => { held++ })
    expect(steps).toEqual(plan.pairs.map((q) => stepOf(tracks[0]!, q)))
    expect(asked.filter((a) => !a.moving).map((a) => a.n)).toEqual(plan.others[0]!.picks)
    expect(asked.filter((a) => a.moving).map((a) => a.n)).toEqual(plan.others[1]!.picks)
    expect(held).toBe(2)
    expect(got.shares[1]).toBe(1)
    for (const { track, picks } of plan.others) {
      expect(got.shares[track]).toBe(shareOf(picks.map((n) => meanOf((n + 1) * 1000, 1920 * 1080))))
    }
  })
})

describe('the order\'s rules the review found untested without the golden folder', () => {
  const zoom = (n: number, k: number, support = 0.1): Track => {
    const m = new Float64Array(9 * n)
    for (let q = 0; q < n; q++) m.set([k ** q, 0, 0, 0, k ** q, 0, 0, 0, 1], 9 * q)
    return { model: 'similarity', support, size, frames: n, matrices: m }
  }
  it('_speed at the frame\'s corners (w - 1, h - 1) and by the Euclidean distance', () => {
    // a zoom about the origin by 1.01 a frame: the far corner (1919, 1079) travels 0.01 of its distance a frame
    expect(speedOf(zoom(9, 1.01))).toBeCloseTo((1.01 ** 8 - 1) * Math.hypot(1919, 1079) / 8, 9)
    // a diagonal pan of (3, 4) a frame: 5 px a frame
    expect(speedOf(panning(20, 3, 4))).toBeCloseTo(5, 12)
  })
  it('the frames apart by the Euclidean distance at the corners: (0.6, 0.6) is not a pixel, (0, 1) is', () => {
    expect(apartOf(panning(10, 0.6, 0.6), panning(10, 0)).apart).toEqual([])
    expect(apartOf(panning(10, 0, 1), panning(10, 0)).apart).toEqual([1, 2, 3, 4, 5, 6, 7, 8])
  })
  it('_order: the fastest of every moving track, not the lead\'s alone', () => {
    // the lead (most support) moves 0.3 px a frame, another moving track 1 px: not "slow", the shares are asked
    expect(orderOf([still(20, 0.01), panning(20, 0.3, 0, 0.2), panning(20, 1, 0, 0.05)], () => [0, 1, 0]).order).toEqual(['moved', 'repeat'])
  })
  it('_apart with no track but the lead: a share of 0, held still', () => {
    expect(apartShare([1], [panning(10, 2)], 0)).toEqual({ share: 0, does: 'holds still' })
    expect(orderOf([panning(20, 2, 0, 0.3)], () => [1])).toEqual({ order: ['moved', 'repeat'], reason: '0.00% of the frame holds still, under 0.5%: one moving image' })
  })
  it('the lighting: a channel with no cell counted takes 0 everywhere', () => {
    const cells = new Float32Array(2 * GRID)
    for (let k = 0; k < GRID; k++) cells[2 * k] = 0.5
    expect(finished(cells).every((v) => v === 0)).toBe(true)
  })
  it('the front: no pixel proven by the other neighbour reads as 0 redrawn (the count clamped to 1); DRAWN is 0.02', () => {
    // the next neighbour proves nothing (counts 0 and 0): its redrawn share is 0, both prove
    expect(frontOf([10, 20, 30, 40, 0, 0, 0, 100], true)).toMatchObject({ count: 40, proves: [true, true] })
    // the previous shows 1% redrawn, the next none: within DRAWN, both prove
    expect(frontOf([10, 20, 30, 40, 1, 100, 0, 100], true)).toMatchObject({ count: 40, proves: [true, true] })
    // 2.5% against none: over DRAWN (0.02), the previous does not prove
    expect(frontOf([10, 20, 30, 40, 25, 1000, 0, 1000], true)).toMatchObject({ count: 30, proves: [false, true] })
  })
  it('the rank: int(0.3 n) + 1, truncated; the mean: the count times float32(1 / N)', () => {
    expect([2, 3, 5, 6, 9].map(rankOf)).toEqual([1, 1, 2, 2, 3])
    const N = 1920 * 1080
    expect(meanOf(7, N)).toBe(Math.fround(7 * Math.fround(1 / N)))
    expect(meanOf(7, N)).not.toBe(Math.fround(7 / N))
  })
})

describe.skipIf(!ORDER_CASES.length)('the golden order cases', () => {
  it('hold shots the reference sent to layers and shots it sent to moved, so the replay with layers off meets both', () => {
    const firsts = new Set(ORDER_CASES.map((name) => caseOf(name).order[0]))
    expect(firsts.has('layers') && firsts.has('moved')).toBe(true)
  })
})

describe.skipIf(!ORDER_CASES.length).for(ORDER_CASES)('the order of %s replayed', (name) => {
  const c = caseOf(name)
  const tracks = tracksOfCase(name, c)
  it('the run\'s record, met by the tool', () => {
    // a shot the run stopped by its reach (link3's golden shots 0, 20352, 27320, 29123: tracked by the tool only) has
    // no tracks or order in the run's record
    const stopped = (c as unknown as { reach: number }).reach < 0.005
    expect(c.checks).toEqual({ reach: true, tracks: !stopped, reason: !stopped, 'tracer changes nothing': true })
  })
  it('the lead, the speeds, the frames apart and sampled', () => {
    expect(leadOf(tracks) ?? null).toBe(c.lead)
    tracks.forEach((t, i) => { if (c.tracks[i]!.speed !== null) expect(Math.abs(speedOf(t) - c.tracks[i]!.speed!)).toBeLessThanOrEqual(1e-9) })
    for (const o of c.others) {
      const got = apartOf(tracks[c.lead!]!, tracks[o.track]!)
      expect(got.apart).toEqual(o.apart)
      expect(got.picks).toEqual(o.picks)
      // each sampled frame's steps M(m) M(n)^-1, the reference's within 1e-12 a pixel
      for (const p of c.picks.filter((x) => x.front === o.track)) {
        for (const s of p.sides) {
          const back = stepBetween((q) => matrixOf(tracks[c.lead!]!, q), p.n, s.m), front = stepBetween((q) => matrixOf(tracks[o.track]!, q), p.n, s.m)
          back.forEach((v, i) => expect(Math.abs(v - s.back[i]!)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(v))))
          front.forEach((v, i) => expect(Math.abs(v - s.front[i]!)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(v))))
        }
      }
    }
  })
  it('the share from the sampled means, the order and its reason word for word', () => {
    for (const o of c.others) {
      expect(c.picks.filter((p) => p.front === o.track).map((p) => meanOf(p.count, c.size[0] * c.size[1]))).toEqual(o.seen)
      expect(shareOf(o.seen)).toBe(o.share)
    }
    // the cases were recorded from the reference with layers on (before e5e9bb3): the switch on, as they were made
    expect(orderOf(tracks, () => c.shares, true)).toEqual({ order: c.order, reason: c.reason })
  })
  it('with layers switched off: a shot the reference sent to layers is repeat, its reason prefixed; any other the same', () => {
    const off = c.order[0] === 'layers' ? { order: ['repeat'], reason: `layers are switched off: ${c.reason}` } : { order: c.order, reason: c.reason }
    expect(orderOf(tracks, () => c.shares, false)).toEqual(off)
  })
  it('tau to the bit from its eight percentiles', () => {
    const t = tauOf(c)
    if (!t) return
    const pairs = pairsOf(c)
    expect(pairs.map((p) => p.n)).toEqual(noisePairs(c.n))
    pairs.forEach((p) => expect(rankOf(p.count)).toBe(p.k))
    expect(noiseOf(pairs.map((p) => p.low))).toBe(t.tau)
  })
})
