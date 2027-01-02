import { describe, expect, it } from 'vite-plus/test'

import {
  compose2x3,
  cornerDisp,
  decideFastSummary,
  fitSimilarity,
  fitTranslation,
  heldRedraw,
  periodicRefusal,
  opposesPan,
  type Affine2x3,
  type GateRes,
  type PairMeta,
} from '../../src/fast/index.ts'

const mkMeta = (over: Partial<PairMeta> = {}): PairMeta => ({
  dx1080: 4,
  dy1080: 0,
  step1080: 4,
  cornerStep1080: 4,
  inl: 0.95,
  dragRatio: 0,
  dragJudged: 0,
  lowCorners: false,
  isSim: false,
  secRigid: false,
  ...over,
})

const mkGate = (over: Partial<GateRes> = {}): GateRes => ({
  st3Win: 0,
  emWin: 0,
  bothWin: 0,
  emShare: 0,
  bothUnsupShare: 0,
  changedShare: 0.08,
  ...over,
})

describe('isolated redraws', () => {
  const run = () => {
    const rest = { ...mkMeta({ dx1080: 0, step1080: 0, cornerStep1080: 0 }), ok: 100, normalized: false }
    const fits = Array.from({ length: 9 }, () => ({ ...rest }))
    const counts = Array.from({ length: 9 }, () => mkGate({ changedShare: 0 }))
    fits[4] = { ...mkMeta({ dx1080: 14, step1080: 14, cornerStep1080: 14, inl: 2 / 22 }), ok: 22, normalized: false }
    counts[4] = mkGate({ changedShare: 0.14, emShare: 0.06 })
    counts[1] = mkGate({ changedShare: 0.08 })
    return { fits, counts }
  }

  it('requires another redraw on the same three-frame cadence in either direction', () => {
    const { fits, counts } = run()
    expect(heldRedraw(fits, counts, 4)).toBe(true)
    counts[1]!.changedShare = 0
    expect(heldRedraw(fits, counts, 4)).toBe(false)
    counts[7]!.changedShare = 0.02
    expect(heldRedraw(fits, counts, 4)).toBe(true)
    fits[7]!.cornerStep1080 = 0.45
    expect(heldRedraw(fits, counts, 4)).toBe(false)
    expect(heldRedraw(fits.slice(3), counts.slice(3), 1)).toBe(false)
  })

  it.for([2, 3, 5, 6])('needs two well-supported rests on each side, including pair %i', index => {
    const { fits, counts } = run()
    counts[index]!.changedShare = 0.001
    expect(heldRedraw(fits, counts, 4)).toBe(false)
    counts[index]!.changedShare = 0
    fits[index]!.cornerStep1080 = 0.15
    expect(heldRedraw(fits, counts, 4)).toBe(false)
    fits[index]!.cornerStep1080 = 0.1
    fits[index]!.ok = 19
    expect(heldRedraw(fits, counts, 4)).toBe(false)
  })

  it('preserves supported movement, cuts and independent motion evidence', () => {
    for (const patch of [{ inl: 0.15 }, { inl: 0.08, ok: 100 }, { isSim: true }, { lowCorners: true },
      { opposed: true }, { secRigid: true }, { cornerStep1080: 151 }]) {
      const { fits, counts } = run()
      Object.assign(fits[4]!, patch)
      expect(heldRedraw(fits, counts, 4)).toBe(false)
    }
    for (const patch of [{ changedShare: 0.35 }, { changedShare: 0.019 }, { emShare: 0.019 }]) {
      const { fits, counts } = run()
      Object.assign(counts[4]!, patch)
      expect(heldRedraw(fits, counts, 4)).toBe(false)
    }
  })

  it('holds an isolated weak zoom only with a strong stationary reading and steady neighbours', () => {
    const { fits, counts } = run()
    Object.assign(fits[4]!, { isSim: true, ok: 280, inl: 0.21, dragRatio: 0.58, dragJudged: 280 })
    for (const n of [2, 3, 5, 6]) {
      fits[n]!.cornerStep1080 = 1.25
      counts[n]!.changedShare = 0.008
    }
    expect(heldRedraw(fits, counts, 4, [0, 0])).toBe(true)
    expect(heldRedraw(fits, counts, 4)).toBe(false)
    expect(heldRedraw(fits, counts, 4, [0, 6])).toBe(false)
    for (const patch of [{ inl: 0.25 }, { dragRatio: 0.5 }, { opposed: true }, { isSim: false }]) {
      const changed = fits.map((fit, i) => i === 4 ? { ...fit, ...patch } : fit)
      expect(heldRedraw(changed, counts, 4, [0, 0])).toBe(false)
    }
    counts[2]!.changedShare = 0.02
    expect(heldRedraw(fits, counts, 4, [0, 0])).toBe(false)
  })
})

describe('fast math helpers', () => {
  it('measures corner displacement for pure centered zoom where center moves zero', () => {
    const s = 1.001
    const cx = 480
    const cy = 270
    const zoom: Affine2x3 = [s, 0, cx * (1 - s), 0, s, cy * (1 - s)]
    expect(cornerDisp(zoom)).toBeGreaterThan(1.0)
    expect(cornerDisp(zoom)).toBeCloseTo(2 * Math.sqrt((cx * (s - 1)) ** 2 + (cy * (s - 1)) ** 2), 4)
  })

  it('recovers slow centered zoom via similarity fit over translation', () => {
    const s = 1.0015
    const cx = 480
    const cy = 270
    const n = 120
    const p0x = new Float32Array(n)
    const p0y = new Float32Array(n)
    const p1x = new Float32Array(n)
    const p1y = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      const x = 40 + ((i * 73) % 880)
      const y = 30 + ((i * 101) % 480)
      p0x[i] = x
      p0y[i] = y
      p1x[i] = cx + (x - cx) * s
      p1y[i] = cy + (y - cy) * s
    }
    const tr = fitTranslation(p0x, p0y, p1x, p1y, n, 0.75)
    const sim = fitSimilarity(p0x, p0y, p1x, p1y, n, 0.75)
    expect(sim).toBeDefined()
    expect(sim!.scale).toBeCloseTo(s, 4)
    expect(sim!.sumSq).toBeLessThan(0.05 * tr.sumSq)
    expect(sim!.medErr).toBeLessThan(0.01)
  })

  it('keeps pure noisy translation as translation', () => {
    const n = 100
    const p0x = new Float32Array(n)
    const p0y = new Float32Array(n)
    const p1x = new Float32Array(n)
    const p1y = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      const x = 40 + ((i * 61) % 880)
      const y = 30 + ((i * 89) % 480)
      p0x[i] = x
      p0y[i] = y
      p1x[i] = x + 3.5 + (((i * 13) % 5) - 2) * 0.02
      p1y[i] = y - 1.2 + (((i * 17) % 5) - 2) * 0.02
    }
    const tr = fitTranslation(p0x, p0y, p1x, p1y, n, 0.75)
    const sim = fitSimilarity(p0x, p0y, p1x, p1y, n, 0.75)
    expect(tr.inliers).toBe(n)
    expect(Math.abs((sim?.scale ?? 1) - 1)).toBeLessThan(0.00025)
  })

  it('composes 3-frame translation and similarity transforms accurately', () => {
    const m0: Affine2x3 = [1, 0, 2, 0, 1, -1]
    const m1: Affine2x3 = [1.02, 0, -9.6, 0, 1.02, -5.4]
    const m2: Affine2x3 = [1, 0, 1, 0, 1, 3]
    const m3 = compose2x3(m2, compose2x3(m1, m0))
    const px = 200
    const py = 120
    const x1 = m0[0] * px + m0[1] * py + m0[2]
    const y1 = m0[3] * px + m0[4] * py + m0[5]
    const x2 = m1[0] * x1 + m1[1] * y1 + m1[2]
    const y2 = m1[3] * x1 + m1[4] * y1 + m1[5]
    const x3 = m2[0] * x2 + m2[1] * y2 + m2[2]
    const y3 = m2[3] * x2 + m2[4] * y2 + m2[5]
    expect(m3[0] * px + m3[1] * py + m3[2]).toBeCloseTo(x3, 6)
    expect(m3[3] * px + m3[4] * py + m3[5]).toBeCloseTo(y3, 6)
  })
})

describe('opposing foreground motion', () => {
  const pan = (dx = 20, dy = 0) => mkMeta({ dx1080: dx, dy1080: dy, step1080: Math.hypot(dx, dy), cornerStep1080: Math.hypot(dx, dy) })
  const points = (vx: number, vy: number, n = 8) => Array.from({ length: n }, (_, i) => [100 + 40 * (i % 4), 200 + 90 * (i >> 2), vx, vy])
  const opposite = (p: PairMeta, rows: number[][]) => {
    const x = Float32Array.from(rows, r => r[0]!), y = Float32Array.from(rows, r => r[1]!)
    return opposesPan(p, rows.length, x, y, Float32Array.from(rows, r => r[0]! + r[2]!), Float32Array.from(rows, r => r[1]! + r[3]!))
  }
  const piece = (votes: boolean[], start = 0, stop = votes.length, alternating = false) => {
    const pairs = votes.map((opposed, i) => ({ ...pan(alternating && (i & 1) ? -20 : 20), opposed }))
    return decideFastSummary(pairs.length + 1, pairs, votes.map(() => mkGate()), 20, 0, 0.20, 24, [start, stop])
  }

  it('keeps a sustained reversal original, even near a graphic', () => {
    const result = piece(Array<boolean>(12).fill(true))
    expect(result.refuse).toBe('foreground moves against the camera')
    expect(result.isLayersRefusal).toBe(true)
    expect(result.heldPairs.size).toBe(0)
    expect(result.independentShare).toBe(0)
  })

  it('does not inflate an area estimate or turn an existing hold refusal into a selectable plan', () => {
    const meta = Array.from({ length: 12 }, () => ({ ...pan(), opposed: true }))
    const good = meta.map(() => mkGate({ bothUnsupShare: 0.002, emShare: 0.04 }))
    expect(decideFastSummary(13, meta, good, 20, 0, 0.3, 100).independentShare).toBeCloseTo(0.002, 6)
    const held = meta.map(() => mkGate({ st3Win: 117 }))
    const result = decideFastSummary(13, meta, held, 20, 0, 0.3, 100)
    expect(result.isLayersRefusal).toBe(false)
    expect(result.refuse).toBe('over half held')
  })

  it('checks the selected frame pairs, excluding both margins, isolated votes and a reversing camera', () => {
    const all = Array<boolean>(8).fill(true)
    expect(piece(all, 1, 7).refuse).toBeUndefined()
    expect(piece(all, 1, 8).refuse).toBe('foreground moves against the camera')
    const votes = [true, true, true, true, true, true, true, false, false, false, false, false, false, false, false]
    expect(piece(votes, 0, 7).refuse).toBeDefined()
    expect(piece(votes, 6, 15).refuse).toBeUndefined()
    expect(piece(votes, 0, 12).refuse).toBeUndefined()
    expect(piece(votes, 0, 5).refuse).toBeUndefined()
    expect(piece(votes, 0, 7, true).refuse).toBeUndefined()
    expect(piece(votes.map((_, i) => !(i & 1))).refuse).toBeUndefined()
  })

  it('detects signed horizontal, vertical and diagonal reversals, with no allowance for a stationary point', () => {
    expect(opposite(pan(), points(-1.85, 0))).toBe(true)
    expect(opposite(pan(-20), points(1, 0))).toBe(true)
    expect(opposite(pan(0, -10), points(0, 2.5))).toBe(true)
    expect(opposite(pan(9, 8.75), points(-1.94, -0.18))).toBe(true)
    expect(opposite(pan(9, 8.75), points(1, -1))).toBe(false)
    expect(opposite(pan(), points(-0.99, 0))).toBe(false)
    expect(opposite(pan(), points(0, 0))).toBe(false)
    expect(opposite(pan(), points(1, 0))).toBe(false)
    expect(opposite(pan(), points(-5.01, 0))).toBe(false)
    expect(opposite(pan(), points(-1, 3))).toBe(false)
    expect(opposite(pan(9.9), points(-1, 0))).toBe(false)
    expect(opposite({ ...pan(), isSim: true }, points(-2, 0))).toBe(false)
    expect(opposite({ ...pan(), inl: 0.749 }, points(-2, 0))).toBe(false)
    expect(opposite({ ...pan(), lowCorners: true }, points(-2, 0))).toBe(false)
  })

  it('requires a majority of slower observations and distributed support on both axes', () => {
    const yes = points(-2, 0), no = points(2, 0)
    expect(opposite(pan(), [...yes, ...no])).toBe(false)
    expect(opposite(pan(), [...yes, ...no.slice(1)])).toBe(true)
    expect(opposite(pan(), yes.slice(0, 5))).toBe(false)
    expect(opposite(pan(), yes.map(([x,, u, v], i) => [x!, i === 0 ? 24 : 110, u!, v!]))).toBe(false)
    expect(opposite(pan(), yes.map(([, y, u, v], i) => [i === 1 ? 32 : 120, y!, u!, v!]))).toBe(false)
    expect(opposite(pan(), [...yes, ...points(10, 0, 40)])).toBe(true)
  })
})

describe('decideFastSummary', () => {
  it('holds a disputed fast drawing even with a clean repeat on both sides', () => {
    const pairs = Array.from({ length: 14 }, () => mkMeta())
    const gates = pairs.map(() => mkGate())
    for (const i of [3, 5, 7, 9]) {
      pairs[i] = mkMeta({ cornerStep1080: 60, inl: 0.41, secRigid: true, isSim: i !== 9 })
      gates[i] = mkGate({ emShare: 0.09, emWin: 960 })
    }
    const choice = decideFastSummary(15, pairs, gates, 48, 3)
    expect(choice.refuse).toBeUndefined()
    expect(choice.secHits).toBe(0)
    expect([...choice.heldPairs.keys()]).toEqual([3, 5, 7, 9])
    expect(choice.heldPairs.get(3)?.flags).toEqual(['secondary'])
    for (const over of [{ secRigid: false }, { inl: 0.6 }, { cornerStep1080: 9.99 }]) {
      pairs[3] = { ...pairs[5]!, ...over }
      expect(decideFastSummary(15, pairs, gates, 48, 3).heldPairs.has(3)).toBe(false)
    }
  })

  it('protects a slower detail during a pan even when a narrow majority follows the camera', () => {
    const pairs = Array.from({ length: 14 }, () => mkMeta({ dx1080: 11, step1080: 11, cornerStep1080: 11 }))
    const gates = pairs.map(() => mkGate())
    pairs[6] = { ...pairs[6]!, inl: 175 / 308, secRigid: true, dragJudged: 44, dragRatio: 1 / 44 }
    gates[6] = mkGate({ emShare: 0.0374, emWin: 1024, bothWin: 30 })
    const assess = () => decideFastSummary(15, pairs, gates, 11, 0)
    const choice = assess()
    expect(choice.refuse).toBeUndefined()
    expect(choice.secHits).toBe(0)
    expect([...choice.heldPairs.keys()]).toEqual([6])
    expect(choice.heldPairs.get(6)?.flags).toEqual(['secondary'])
    gates[6]!.emShare = 0.0299
    expect(assess().heldPairs.size).toBe(0)
    gates[6]!.emShare = 0.03
    gates[6]!.emWin = 512
    expect(assess().heldPairs.size).toBe(0)
    gates[6]!.emWin = 513
    expect(assess().heldPairs.has(6)).toBe(true)
    pairs[6]!.secRigid = false
    expect(assess().heldPairs.size).toBe(0)
  })

  it('checks the neighbors of a persistent unsupported region only where a second motion is present', () => {
    const pairs = Array.from({ length: 14 }, () => mkMeta({ cornerStep1080: 30, inl: 0.78 }))
    const gates = pairs.map(() => mkGate({ bothWin: 598, emWin: 640, bothUnsupShare: 0.005, emShare: 0.009 }))
    pairs[4]!.secRigid = pairs[5]!.secRigid = true
    const marked = () => [...decideFastSummary(15, pairs, gates, 30, 0).heldPairs.keys()]
    expect(marked()).toEqual([3, 4, 5, 6])
    gates[3]!.bothWin = 512
    expect(marked()).toEqual([4, 5, 6])
    gates[4]!.bothWin = 512
    gates[5]!.bothWin = 512
    expect(marked()).toEqual([])
  })

  it('holds adjacent rapid translations with persistent local mismatches, preserving turns and flashes', () => {
    const pairs = Array.from({ length: 12 }, () => mkMeta())
    const gates = pairs.map(() => mkGate())
    for (const i of [5, 6]) {
      pairs[i] = mkMeta({ dx1080: 33, dy1080: -79, step1080: 85.6, cornerStep1080: 85.6 })
      gates[i] = mkGate({ emShare: 0.008, bothUnsupShare: 0.002, emWin: 400, bothWin: i === 6 ? 161 : 0 })
    }
    const marked = () => [...decideFastSummary(13, pairs, gates, 84, 0).heldPairs.keys()]
    expect(marked()).toEqual([5, 6])
    for (const over of [{ dy1080: 79 }, { isSim: true }, { step1080: 74.99 }, { dx1080: -33 }]) {
      pairs[5] = { ...pairs[6]!, ...over }
      expect(marked()).toEqual([])
    }
    pairs[5] = { ...pairs[6]! }
    gates[6]!.bothWin = 128
    expect(marked()).toEqual([])
    gates[6]!.bothWin = 161
    gates[5]!.emWin = 341
    expect(marked()).toEqual([])
  })

  it('holds a fast fit with very few votes on a widely changed drawing', () => {
    const pairs = Array.from({ length: 12 }, () => mkMeta())
    const gates = pairs.map(() => mkGate())
    pairs[4] = mkMeta({ cornerStep1080: 15, inl: 0.05 })
    gates[4] = mkGate({ emShare: 0.105, emWin: 950 })
    const result = () => decideFastSummary(13, pairs, gates, 6, 0)
    expect(result().heldPairs.get(4)?.flags).toEqual(['blob'])
    gates[4]!.emWin = 512
    expect(result().heldPairs.size).toBe(0)
    gates[4]!.emWin = 950
    gates[4]!.emShare = 0.025
    expect(result().heldPairs.size).toBe(0)
  })

  it('approves clean redraws with high single-pair em75 when bidirectional bothUnsup stays low', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 6 }))
    const gates = Array.from({ length: 12 }, (_, i) =>
      mkGate({ emShare: i % 3 === 0 ? 0.08 : 0.001, bothUnsupShare: 0.002, emWin: 120, bothWin: 15, st3Win: i % 3 === 0 ? 110 : 0 }),
    )
    const d = decideFastSummary(13, meta, gates, 6, 0)
    expect(d.refuse).toBeUndefined()
    expect(d.heldPairs.size).toBe(4)
  })

  it('refuses sustained bidirectional independent motion and flags isLayersRefusal', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 8 }))
    const gates = Array.from({ length: 12 }, (_, i) =>
      mkGate({ emShare: 0.09, bothUnsupShare: i === 0 ? 0 : 0.06, emWin: 240, bothWin: 200 }),
    )
    const d = decideFastSummary(13, meta, gates, 8, 0)
    expect(d.refuse).toBe('layers are switched off: independent motion over 3%')
    expect(d.isLayersRefusal).toBe(true)
    expect(d.independentShare).toBeCloseTo(0.09, 4)
  })

  it('refuses sub-pixel noise below still1080 threshold and approves above', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 0.85 }))
    const gates = Array.from({ length: 12 }, () => mkGate({ changedShare: 0.0014 }))
    const refused = decideFastSummary(13, meta, gates, 0.85, 0, 0.00010)
    expect(refused.refuse).toBe('the sampled colours show too little motion')
    const approved = decideFastSummary(13, meta, gates, 0.85, 0, 0.00033)
    expect(approved.refuse).toBeUndefined()
  })

  it('refuses single-jump false approval when fewer than 2 pairs move in >=10-pair shot', () => {
    const meta = Array.from({ length: 12 }, (_, i) => mkMeta({ cornerStep1080: i === 5 ? 0.86 : 0, inl: i === 5 ? 0.14 : 1 }))
    const gates = Array.from({ length: 12 }, (_, i) => mkGate({ emShare: i === 5 ? 0.079 : 0, bothUnsupShare: 0 }))
    const d = decideFastSummary(13, meta, gates, 0.86, 0, 0.15)
    expect(d.refuse).toBe('still camera')
  })

  it('approves slow centered zoom above SLOW=0.5 when still1080 clears threshold', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ step1080: 0, cornerStep1080: 0.66, isSim: true, inl: 1 }))
    const gates = Array.from({ length: 12 }, () => mkGate({ changedShare: 0.0008, bothUnsupShare: 0.00005 }))
    const d = decideFastSummary(13, meta, gates, 0.66, 12, 0.00033)
    expect(d.refuse).toBeUndefined()
  })

  it('refuses single moving jump with low inlier ratio and high emShare', () => {
    const gates = Array.from({ length: 12 }, () => mkGate({ emShare: 0.05, bothUnsupShare: 0.001 }))
    const metaOneJump = Array.from({ length: 12 }, (_, i) => mkMeta({ cornerStep1080: i === 3 ? 2.5 : 0.6, inl: i === 3 ? 0.35 : 0.99 }))
    const d = decideFastSummary(13, metaOneJump, gates, 0.75, 0, 0.10)
    expect(d.refuse).toBe('no moving track was found')
  })

  it('does not count non-changing dark pairs as cuts', () => {
    const meta = Array.from({ length: 10 }, (_, i) => mkMeta({ lowCorners: i % 3 === 0, cornerStep1080: i % 3 === 0 ? 0 : 5 }))
    const gates = Array.from({ length: 10 }, (_, i) => mkGate({ changedShare: i % 3 === 0 ? 0.02 : 0.12 }))
    const d = decideFastSummary(11, meta, gates, 5, 0)
    expect(d.diag.cuts).toBe(0)
    expect(d.diag.rawLowCorners).toBe(4)
    expect(d.refuse).toBeUndefined()
  })

  it('does not count resting-frame secondary detections as stationary contradictions', () => {
    const meta = Array.from({ length: 12 }, (_, i) => mkMeta({ cornerStep1080: i % 2 === 0 ? 0.2 : 6, secRigid: i % 2 === 0 }))
    const gates = Array.from({ length: 12 }, () => mkGate({ emWin: 200, bothUnsupShare: 0.05, changedShare: 0.12 }))
    const d = decideFastSummary(13, meta, gates, 6, 0)
    expect(d.secHits).toBe(0)
    expect(d.refuse).not.toBe('stationary detail contradicts the camera motion')
  })

  it('refuses still camera without setting isLayersRefusal', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ dx1080: 0.1, step1080: 0.1, cornerStep1080: 0.1 }))
    const gates = Array.from({ length: 12 }, () => mkGate({ changedShare: 0.08 }))
    const d = decideFastSummary(13, meta, gates, 0.1, 0)
    expect(d.refuse).toBe('still camera')
    expect(d.isLayersRefusal).toBe(false)
  })

  it.for([false, true])('also enforces the area limit on intermittent motion (small source %s)', small => {
    const pairs = Array.from({ length: 12 }, () => mkMeta({ inl: 0.99 }))
    const check = (mean: number) => {
      const gates = pairs.map((_, i) => mkGate({ bothUnsupShare: i >= 8 ? mean * 3 : 0 }))
      return decideFastSummary(13, pairs, gates, 4, 0, 0.1, 0, [0, 12], small)
    }
    const limit = small ? 0.005 : 0.03
    expect(check(limit - 1e-5).refuse).toBeUndefined()
    const edge = check(limit)
    expect(edge.refuse).toBe('layers are switched off: motion outside the camera track')
    expect(edge.independentShare).toBeCloseTo(limit, 12)
    const over = check(limit + 0.001)
    expect(over.isLayersRefusal).toBe(true)
    expect(over.refuse).toBe('layers are switched off: independent motion over ' + (small ? '0.5%' : '3%'))
    expect(over.diag.refuse).toBe(over.refuse)
  })

  it('keeps a larger measured area when sustained motion also refuses a pan', () => {
    const pairs = Array.from({ length: 12 }, () => mkMeta({ inl: 0.99 }))
    const gates = pairs.map((_, i) => mkGate({ bothUnsupShare: i === 0 ? 0 : i < 4 ? 0.12 : 0.018 }))
    const d = decideFastSummary(13, pairs, gates, 4, 0, 0.1)
    expect(d.refuse).toBe('layers are switched off: independent motion over 3%')
    expect(d.independentShare).toBeCloseTo((3 * 0.12 + 8 * 0.018) / 12, 9)
  })

  it('uses the true median when only two moving pairs exist', () => {
    const meta = Array.from({ length: 10 }, (_, i) => mkMeta({ cornerStep1080: i >= 8 ? 4 : 0 }))
    const refusedGates = Array.from({ length: 10 }, (_, i) =>
      mkGate({ bothUnsupShare: i === 9 ? 0.22 : 0 }),
    )
    const refused = decideFastSummary(11, meta, refusedGates, 4, 0, 0.10)
    expect(refused.refuse).toBe('layers are switched off: independent motion over 3%')
    expect(refused.isLayersRefusal).toBe(true)
    expect(refused.independentShare).toBeCloseTo(0.11, 4)

    const okGates = Array.from({ length: 10 }, (_, i) =>
      mkGate({ bothUnsupShare: i === 8 ? 0.001 : i === 9 ? 0.020 : 0 }),
    )
    const ok = decideFastSummary(11, meta, okGates, 4, 0, 0.10)
    expect(ok.refuse).toBeUndefined()
  })

  it('reports sustained independent motion below or at 3% without claiming the share exceeds it', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta())
    for (const share of [0.016, 0.022315, 0.029501, 0.03]) {
      const gates = meta.map(() => mkGate({ bothUnsupShare: share, emShare: share }))
      const r = decideFastSummary(13, meta, gates, 4, 0)
      expect(r.refuse).toBe('layers are switched off: motion outside the camera track')
      expect(r.diag.refuse).toBe(r.refuse)
      expect(r.isLayersRefusal).toBe(true)
      expect(r.independentShare).toBe(share)
    }
  })

  it('approves credits once zone masking brings st3Win <= 100 where unmasked refused over half held', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 2 }))
    const unmasked = Array.from({ length: 12 }, () => mkGate({ st3Win: 180, bothUnsupShare: 0.001 }))
    const refused = decideFastSummary(13, meta, unmasked, 2, 0, 0.10)
    expect(refused.refuse).toBe('over half held')

    const masked = Array.from({ length: 12 }, () => mkGate({ st3Win: 100, bothUnsupShare: 0.001 }))
    const approved = decideFastSummary(13, meta, masked, 2, 0, 0.10)
    expect(approved.refuse).toBeUndefined()
    expect(approved.heldPairs.size).toBe(0)
  })

  it('does not bypass medJumpInl < 0.55 when p75MovingEmShare >= 0.02 or restFrac >= 0.30', () => {
    const meta = Array.from({ length: 10 }, (_, i) => mkMeta({ cornerStep1080: i < 5 ? 0 : 6, inl: 0.44 }))
    const gates = Array.from({ length: 10 }, (_, i) =>
      mkGate({ emShare: i >= 8 ? 0.14 : 0.001, bothUnsupShare: 0.001 }),
    )
    const d = decideFastSummary(11, meta, gates, 6, 0, 0.20)
    expect(d.diag.medJumpInl).toBeCloseTo(0.44, 4)
    expect(d.diag.p75MovingEmShare).toBeCloseTo(0.14, 4)
    expect(d.diag.restFrac).toBeCloseTo(0.5, 4)
    expect(d.refuse).toBe('no moving track was found')
  })

  it('keeps decelerating pan tail with restFrac = 0.75, fastest = 1.8, and >=2 moving pairs', () => {
    const meta = Array.from({ length: 12 }, (_, i) => mkMeta({ cornerStep1080: i < 9 ? 0.1 : 1.8 }))
    const gates = Array.from({ length: 12 }, () => mkGate({ bothUnsupShare: 0.0005 }))
    const d = decideFastSummary(13, meta, gates, 1.8, 0, 0.10)
    expect(d.diag.restFrac).toBeCloseTo(0.75, 4)
    expect(d.refuse).toBeUndefined()
  })

  it('keeps high-inlier pan with foreground animation while refusing lower-inlier secondary layers', () => {
    const fgMeta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 4, inl: 0.989 }))
    const fgGates = Array.from({ length: 12 }, () => mkGate({ emShare: 0.0245, bothUnsupShare: 0.011 }))
    const fg = decideFastSummary(13, fgMeta, fgGates, 4, 0, 0.10, 0)
    expect(fg.refuse).toBeUndefined()

    const secMeta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 4, inl: 0.85 }))
    const refused = decideFastSummary(13, secMeta, fgGates, 4, 0, 0.10, 0)
    expect(refused.refuse).toBe('layers are switched off: motion outside the camera track')
    expect(refused.diag.refuse).toBe(refused.refuse)
    expect(refused.isLayersRefusal).toBe(true)
    expect(refused.independentShare).toBeCloseTo(0.0245)

    const credits = decideFastSummary(13, secMeta, fgGates, 4, 0, 0.10, 42)
    expect(credits.refuse).toBeUndefined()
  })

  it('refuses 3-frame periodic patterns on all sizes and stationary detail on small sources only', () => {
    expect(periodicRefusal(0.020, 0, true)).toMatch(/holds still over one moving track/)
    expect(periodicRefusal(0.020, 0, false)).toMatch(/holds still over one moving track/)
    expect(periodicRefusal(0.015, 0, true, true)).toMatch(/holds still over one moving track/)
    expect(periodicRefusal(0, 0.020, true)).toMatch(/holds still over one moving track/)
    expect(periodicRefusal(0.001, 0.020, true, true)).toBeUndefined()
    expect(periodicRefusal(0.002, 0.020, false)).toBeUndefined()
    expect(periodicRefusal(0.001, 0.001, true)).toBeUndefined()
  })
})
