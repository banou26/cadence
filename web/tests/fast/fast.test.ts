import { describe, expect, it } from 'vite-plus/test'

import {
  compose2x3,
  cornerDisp,
  decideFastSummary,
  fitSimilarity,
  fitTranslation,
  periodicRefusal,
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

describe('decideFastSummary', () => {
  it('approves clean redraws with high single-pair em75 when bidirectional bothUnsup stays low', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 6 }))
    const gates = Array.from({ length: 12 }, (_, i) =>
      mkGate({ emShare: i % 3 === 0 ? 0.08 : 0.001, bothUnsupShare: 0.002, emWin: 120, bothWin: 15, st3Win: i % 3 === 0 ? 110 : 0 }),
    )
    const d = decideFastSummary(13, meta, gates, 6, 0)
    expect(d.refuse).toBeUndefined()
    expect(d.heldPairSet.size).toBe(4)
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

  it('uses the true median when only 2 moving pairs exist and refuses >= 3% independent motion', () => {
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

  it('approves credits once zone masking brings st3Win <= 100 where unmasked refused over half held', () => {
    const meta = Array.from({ length: 12 }, () => mkMeta({ cornerStep1080: 2 }))
    const unmasked = Array.from({ length: 12 }, () => mkGate({ st3Win: 180, bothUnsupShare: 0.001 }))
    const refused = decideFastSummary(13, meta, unmasked, 2, 0, 0.10)
    expect(refused.refuse).toBe('over half held')

    const masked = Array.from({ length: 12 }, () => mkGate({ st3Win: 100, bothUnsupShare: 0.001 }))
    const approved = decideFastSummary(13, meta, masked, 2, 0, 0.10)
    expect(approved.refuse).toBeUndefined()
    expect(approved.heldPairSet.size).toBe(0)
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
    expect(refused.refuse).toBe('layers are switched off: independent motion over 3%')
    expect(refused.isLayersRefusal).toBe(true)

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
