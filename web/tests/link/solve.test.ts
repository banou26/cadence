import { describe, expect, it, vi } from 'vite-plus/test'

import type { TrackOps, VoteJob } from '../../src/link/solve.ts'

import { agrees, alike, banded, CORNERS, estimateOf, heldPairs, joinAll, judgeOf, leastSquares, median, misses, motionsOf, npMean, ordered, pairwise, pchipAt, project, redrawnOf, solveOf, TRACKS, zoomedOf } from '../../src/link/solve.ts'
import { fit, inverse, mul, samplerOf } from '../../src/link/chains.ts'
import * as track from '../../src/record/track.ts'
import { shift } from '../../src/seeds/host.ts'

// The host's numbers of the tracks (src/link/solve.ts, link2): the banded least squares against a dense one, numpy's
// pairwise sum against its own numbers, _project, _alike's asymmetry and its runs.

const T = (x: number, y = 0) => [1, 0, x, 0, 1, y, 0, 0, 1]
const S = (a: number, b: number, x: number, y: number) => [a, -b, x, b, a, y, 0, 0, 1]
const unexpected = (): never => { throw new Error('unexpected reading') }
const unused: TrackOps<number> = {
  vote: unexpected, holds: unexpected, refined: unexpected, measure: unexpected, search: unexpected,
  carry: unexpected, heldOf: unexpected, times: unexpected, redrawnShare: unexpected,
}

describe('the prediction at a missing knot', () => {
  it('projects a changed matrix once, comparing with the start of the hold through a small drift', () => {
    const rows = [0, 0.0007, 0.0007, 0.0014, 1, 1, 1, 1, 1, 1, 2, 7].map((x) => T(x))
    const matrices = Float64Array.from(rows.flat())
    const t: track.Track = { model: 'translation', size: [1080, 1920], frames: rows.length, support: 1, matrices }
    const times = [1, 3, 4, 9, 10, 11]
    const points = [0, 3, 4, 4, 10, 11].map((i) => track.toTrack(rows[i]!, CORNERS).flat())
    const expected = median([1, 2, 3, 4].map((i) => track.knotError(times, points, i)))
    const reads = vi.spyOn(matrices, 'subarray')
    expect(misses(t)).toBe(expected)
    expect(reads).toHaveBeenCalledTimes(6)
    expect(track.runs(t)).toEqual([[0, 2], [3, 3], [4, 9], [10, 10], [11, 11]])
    reads.mockClear()
    expect(misses(t)).toBe(expected)
    expect(reads).toHaveBeenCalledTimes(5)
    const { values } = track.knots(t)
    values[2]![2] = 99
    expect(values[3]![2]).toBe(1)
  })

  it('finds holds on the track grid and checks predictions on the analysis grid, even after a resize', () => {
    const rows = [1, 1.000001, 1.01, 1.03, 1.02].map((a) => S(a, 0, 0, 0))
    const t: track.Track = { model: 'similarity', size: [180, 320], frames: rows.length, support: 1, matrices: Float64Array.from(rows.flat()) }
    for (const width of [320, 1920, 320]) {
      t.size[1] = width
      const times = width === 320 ? [0.5, 2, 3, 4] : [0, 1, 2, 3, 4]
      const points = times.map((n) => track.toTrack(rows[Math.floor(n)]!, CORNERS).flat())
      const expected = median(times.slice(1, -1).map((_, i) => track.knotError(times, points, i + 1)))
      expect(misses(t)).toBe(expected)
      expect(misses(t)).toBe(expected)
    }
  })

  it('matches the full curve using at most two neighbours on each side, including next to a rest', () => {
    const counts = [1, 3, 1, 2, 5, 1, 1, 2, 1, 4, 7, 3]
    for (let n = 3; n <= counts.length; n++) {
      const ms = counts.slice(0, n).flatMap((count, i) => Array.from({ length: count }, () => T((i * i * 7) % 31, (i * 13) % 23)))
      const t: track.Track = { model: 'translation', size: [1080, 1920], frames: ms.length, support: 1, matrices: Float64Array.from(ms.flat()) }
      const { times, values } = track.knots(t)
      const points = values.map((m) => track.toTrack(m, CORNERS).flat())
      const full = times.slice(1, -1).map((at, k) => {
        const other = times.filter((_, i) => i !== k + 1), seen = points.filter((_, i) => i !== k + 1)
        return Math.max(...points[k + 1]!.map((v, j) => Math.abs(pchipAt(other, seen.map((p) => p[j]!), at) - v)))
      })
      const fits = vi.spyOn(track, 'pchip')
      try {
        expect(misses(t)).toBe(median(full))
        expect(fits).not.toHaveBeenCalled()
      } finally {
        fits.mockRestore()
      }
    }
  })

  it('evaluates only the gap on uneven knots with endpoint clipping and sign changes', () => {
    const x = [0, 0.5, 3, 4, 5.5, 16.5, 17, 20]
    const y = [0, -0, 1, 1, -3, 7, 7, 11].map((v, i) => [v, 2 ** (-i), i % 3 - 1, i * i / 11])
    for (let n = 3; n <= x.length; n++) for (let k = 1; k < n - 1; k++) {
      const kept = x.slice(0, n).filter((_, i) => i !== k)
      const rows = y.slice(0, n).filter((_, i) => i !== k)
      const full = y[k]!.map((v, j) => Math.abs(v - pchipAt(kept, rows.map((r) => r[j]!), x[k]!)))
      expect(track.knotError(x.slice(0, n), y.slice(0, n), k)).toBe(Math.max(...full))
      for (const [j, d] of full.entries()) {
        expect(track.knotError(x.slice(0, n), y.slice(0, n).map((p) => [p[j]!]), k)).toBe(d)
      }
    }
  })
})

describe('the strict readings of holds and redraws', () => {
  it.for([0.5, 0.49])('tests the move against its neighbour before consulting alternatives at %f', async (held) => {
    const qs = [0, 1, 2, 3, 4]
    const chain = { states: new Map(qs.map((q) => [q, 'move' as const])), picks: new Map(qs.map((q) => [q, 1])), regions: new Map(qs.map((q) => [q, q + 10])) }
    const pairs = qs.map((q) => ({ matrices: q === 2 ? [T(0), T(9), T(1.75), T(2.25)] : [T(0), T(2)], models: ['identity', 'translation'], supports: [0, 0.1] }))
    const value = (q: number, m: number[]) => q === 2 && m[2] === 9 ? held : 1
    const ops = { ...unused, vote: async () => [0, 1, 0, 1], holds: async (q: number, _r: number, m: number[]) => value(q, m) }
    const plain = await motionsOf(ops, pairs, chain, 1, 6, [])
    for (const all of [true, false]) {
      const groups: number[][] = []
      const together: TrackOps<number> = {
        ...ops,
        strict: async (jobs, required, kind) => {
          expect(kind).toBe('held')
          expect(required).toBe(2)
          for (const j of jobs) expect(j.region).toBe(j.q + 10)
          groups.push(jobs.map((j) => j.m[2]!))
          return jobs.slice(0, all ? jobs.length : required).map((j) => value(j.q, j.m))
        },
      }
      const got = await motionsOf(together, pairs, chain, 1, 6, [])
      expect(got).toEqual(plain)
      expect(groups).toContainEqual([9, 2, 1.75, 2.25])
      expect(got.states.get(2)).toBe(held === 0.5 ? 'move' : 'redraw')
      expect(got.motions[2]![2]).toBeCloseTo(held === 0.5 ? 9 : 1.75, 10)
    }
  })
  it('retains all 31 sampled pairs in the order of the moves when the stride rounds down to one', async () => {
    const qs = Array.from({ length: 31 }, (_, k) => 30 - k)
    const got = await redrawnOf({
      ...unused,
      strict: async (jobs, required, kind) => {
        expect(kind).toBe('share')
        expect(required).toBe(qs.length)
        expect(jobs.map((j) => j.q)).toEqual(qs)
        return jobs.map((j) => j.q / 32)
      },
    }, Array.from({ length: 32 }, (_, i) => T(i)), new Map(qs.map((q) => [q, 'move'])), new Map(qs.map((q) => [q, q])))
    expect(got).toBe(15 / 32)
  })
})

describe('live checks of a track', () => {
  const trial = async (shares: number[], scales: number[], options: { more?: number, validate?: boolean, report?: boolean } = {}) => {
    const qs = shares.map((_, q) => q)
    const pairs = qs.map(() => ({ matrices: [T(0), T(2)], models: ['identity', 'translation'], supports: [0, 0.1] }))
    const chain = { states: new Map(qs.map((q) => [q, 'move' as const])), picks: new Map(qs.map((q) => [q, 1])), regions: new Map(qs.map((q) => [q, q + 1])) }
    const seen: number[][] = [], zoom: number[][] = [], skipped: number[][] = []
    const ops: TrackOps<number> = {
      ...unused,
      canSkipSample: (jobs) => {
        skipped.push(jobs.map((j) => j.q))
        return options.validate !== false
      },
      measure: async (jobs) => jobs.map((j) => j.init),
      strict: async (jobs, required) => {
        const take = jobs.slice(0, required + (options.more ?? 0))
        seen.push(take.map((j) => j.q))
        return take.map((j) => shares[j.q]!)
      },
      refined: async (jobs) => {
        zoom.push(jobs.map((j) => j.q))
        return jobs.map((j) => S(scales[j.q]!, 0, 2, 0))
      },
    }
    const log = options.report ? { kept: [], alike: [] } : undefined
    const { kept } = await estimateOf(ops, pairs, [chain], [{ support: 0.1, rigid: true }], 1, qs.length + 1, { log })
    return { tests: kept[0]?.tests, seen, zoom, skipped }
  }

  it('stops after a strict majority and leaves partial medians unreported', async () => {
    const shares = [0.24, 0, 0.24, 0.2, 0.1, 1, 1, 1, 1]
    const scales = [1, 1, 1, 1, 1, 1.1, 1.1, 1.1, 1.1]
    const got = await trial(shares, scales)
    expect(got).toEqual({ tests: { misses: expect.any(Number), zoomed: 0 }, seen: [[0, 1, 2, 3, 4]], zoom: [[0, 1, 2, 3, 4, 5, 6, 7, 8]], skipped: [[5, 6, 7, 8]] })
    const full = await trial(shares, scales, { report: true })
    expect(full.tests).toMatchObject({ redrawn: 0.24, zoomed: 0 })
    expect(full.skipped).toEqual([])
    const invalid = await trial(shares, scales, { validate: false })
    expect(invalid.tests).toEqual(full.tests)
    expect(invalid.seen).toEqual([[0, 1, 2, 3, 4], [5, 6, 7, 8]])
  })

  it.for([0.25, 0.27])('uses both middle values on a split vote with an upper middle of %f', async (high) => {
    const shares = [0, 0, 0.23, 0, high, 1, 1, 1]
    const scales = [1, 1, 1, 1, 1.01, 1.1, 1.1, 1.1]
    const got = await trial(shares, scales, { more: 1 })
    expect(got.seen).toEqual([[0, 1, 2, 3, 4, 5], [6, 7]])
    expect(got.tests).toEqual((await trial(shares, scales, { report: true })).tests)
    if (high === 0.25) {
      expect(got.tests?.redrawn).toBe(0.24)
      expect(got.zoom).toEqual([[0, 1, 2, 3, 4, 5, 6, 7]])
    } else {
      expect(got.tests).toBeUndefined()
      expect(got.zoom).toEqual([])
    }
  })

  it('counts extra returned shares and rejects a strict majority of misses', async () => {
    const got = await trial([1, 1, 0, 1, 1, 1, 0, 0], [], { more: 1 })
    expect(got.seen).toEqual([[0, 1, 2, 3, 4, 5]])
    expect(got.skipped).toEqual([[6, 7]])
    expect(got.zoom).toEqual([])
    expect(got.tests).toBeUndefined()
  })

  it('refuses an incomplete read even when all returned shares agree', async () => {
    await expect(trial(Array(9).fill(0), Array(9).fill(1), { more: -1 })).rejects.toThrow('Unexpected redraw sample count')
  })
})

describe('a shot of many motions', () => {
  const qs = Array.from({ length: 10 }, (_, q) => q)
  // chain i moves by speeds[i] a frame, its content shown over the pairs from spans[i][0] to before spans[i][1] (all of
  // them unless given), and no motion of another chain follows it
  const found = async (speeds: number[], most?: number, spans: [number, number][] = []) => {
    const pairs = qs.map(() => ({ matrices: [T(0), ...speeds.map((s) => T(s))], models: ['identity', ...speeds.map(() => 'translation')], supports: [0.02, ...speeds.map(() => 0.1)] }))
    const shown = speeds.map((_, i) => qs.slice(spans[i]?.[0], spans[i]?.[1]))
    const chains = shown.map((on, i) => ({ states: new Map(on.map((q) => [q, 'move' as const])), picks: new Map(on.map((q) => [q, i + 1])), regions: new Map(on.map((q) => [q, i])) }))
    const solved = new Set<number>()
    const ops: TrackOps<number> = {
      ...unused,
      measure: async (jobs) => jobs.map(({ init, region }) => { solved.add(region); return init }),
      refined: async (jobs) => jobs.map((j) => j.m),
      vote: async (q, region) => [0, shown[region]!.includes(q) ? 1 : 0, 0, 1],
      search: async () => null,
      holds: async () => 1,
      redrawnShare: async () => 0,
      heldOf: async () => 0,
      carry: (region) => region,
      times: (a) => a,
    }
    const { tracks } = await estimateOf(ops, pairs, chains, speeds.map(() => ({ support: 0.1, rigid: true })), 1, 11, { most })
    return { solved: solved.size, tracks: tracks.length }
  }
  const apart = [5, 9, 13, 17, 21, 25, 29, 33]
  it('ends at the ninth track that cannot join another, and at none without a limit', async () => {
    const speeds = [...apart, 37, 41, 45, 49]
    expect(await found(speeds, 8)).toEqual({ solved: 9, tracks: 10 })
    expect(await found(speeds)).toEqual({ solved: 12, tracks: 13 })
  })
  it('goes on while the tracks over the limit can still join', async () => {
    expect(await found([...apart, 5.1, 9.1], 8)).toEqual({ solved: 10, tracks: 9 })
  })
  it('stays over the limit where joins would bring it back, the last chain unsolved', async () => {
    // the first two meet on too few pairs to be alike: the third joins them
    const speeds = [5, 5, 5, ...apart.slice(1), 37]
    const spans: [number, number][] = [[5, 10], [0, 7], [3, 10]]
    expect(await found(speeds, 8, spans)).toEqual({ solved: 10, tracks: 11 })
    expect(await found(speeds.slice(0, -1), undefined, spans)).toEqual({ solved: 10, tracks: 9 })
  })
})

describe('a measured stop where two coarse tracks join', () => {
  const trial = async ({ live = true, turn = false, reverse = false, speed = 8, uncertain = false, ambiguous = false } = {}) => {
    const qs = Array.from({ length: 7 }, (_, i) => i)
    const pair = (i: number) => reverse ? 6 - i : i
    const direction = reverse ? -1 : 1
    const pairs = qs.map((i) => ({
      matrices: [T(0), T(direction * (pair(i) === 4 ? 1.5 : speed * 4))],
      supports: [uncertain && pair(i) === 4 ? 0.125 : 0.001, 0.25], models: ['identity', 'translation'],
    }))
    const chains = [0, 1].map((region) => {
      const seen = qs.filter((q) => pair(q) < 4 + region)
      return {
        states: new Map(seen.map((q) => [q, 'move' as const])),
        picks: new Map(seen.map((q) => [q, 1])),
        regions: new Map(seen.map((q) => [q, region])),
      }
    })
    const step = (q: number, region: number) => {
      const at = reverse ? 27 - q : q
      if (at < 16) return direction * speed
      if (turn && region === 1) return direction * ([3.5, 1, -0.5, -2.5][at - 16] ?? 0)
      return at === 16 ? direction * 1.5 : 0
    }
    const follows = (q: number, region: number) => step(q, region) ? [0.04, 0.99, 0.1, 0.4] : [0.99, 0, 0.9, 0.4]
    const ops: TrackOps<number> = {
      ...unused, carry: (r) => r, heldOf: async () => 1, times: (r) => r,
      measure: async (jobs) => jobs.map(({ q, span, region }) => {
        return T(Array.from({ length: span }, (_, i) => step(q + i, region)).reduce((sum, x) => sum + x, 0))
      }),
      vote: async (q, region) => follows(q, region),
      votes: async (jobs) => jobs.map(({ q, m, region, base }) => {
        if (!base || m[2] !== 0) return follows(q, region)
        return [0.35, 0.94, ambiguous ? 1 / 3 : 0.12, 0.4]
      }),
      refined: async (jobs) => jobs.map((j) => j.m), redrawnShare: async () => 0, search: async () => null,
    }
    const { kept } = await estimateOf(ops, pairs, chains, [{ support: 0.25, rigid: true }, { support: 0.2, rigid: true }],
      4, 29, live ? { timing: 'continuous', mayJoin: () => true } : {})
    const { matrices } = kept[0]!
    return { count: kept.length, at: (q: number) => direction * (matrices[q + 1]![2]! - matrices[q]![2]!) }
  }

  it('preserves a stop supported by both the last step and the four-frame interval', async () => {
    const original = await trial({ live: false })
    expect(original.count).toBe(1)
    expect(original.at(16)).toBeGreaterThan(3)
    expect(original.at(19)).toBeLessThan(-2)
    const checked = await trial()
    expect(checked.count).toBe(2)
    expect(checked.at(16)).toBeCloseTo(1.5)
    expect(checked.at(19)).toBe(0)
  })

  it('checks the same evidence at the beginning of a move', async () => {
    const checked = await trial({ reverse: true })
    expect(checked.count).toBe(2)
    expect(checked.at(11)).toBeCloseTo(1.5)
    expect(Math.abs(checked.at(8))).toBe(0)
  })

  it('keeps the join for a measured turn, close agreement or a disputed coarse step', async () => {
    expect((await trial({ turn: true })).count).toBe(1)
    expect((await trial({ turn: true, speed: 10 })).count).toBe(1)
    expect((await trial({ speed: 5 })).count).toBe(1)
    expect((await trial({ uncertain: true })).count).toBe(1)
  })

  it('asks the drawings about the return even when its initial alignment failed', async () => {
    expect((await trial({ turn: true, speed: 12 })).count).toBe(1)
    expect((await trial({ ambiguous: true })).count).toBe(1)
  })
})

describe('a stepped pan with competing measurements', () => {
  const trial = async ({ stepped = true, stronger = 0.25, vote = 0.12, verified = true, follows = 0.98, prior = 0.7,
    sideways = 0.15, direct = false, scale = 1, other = false, inner = false, drift = false, redrawn = false } = {}) => {
    const qs = Array.from({ length: 15 }, (_, i) => i)
    const moves = (q: number) => inner || q % 2 === 1
    const chain = {
      states: new Map(qs.map((q) => [q, moves(q) ? 'move' as const : 'hold' as const])),
      picks: new Map(qs.filter(moves).map((q) => [q, 1])),
      regions: new Map(qs.map((q) => [q, q + 21])),
    }
    const alternative = S(scale, 0, sideways + 959.5 * (1 - scale), 8 + 539.5 * (1 - scale))
    const pairs = qs.map((q) => ({ matrices: [T(0), T(q === 5 ? 3.5 : 0, 8), alternative],
      models: ['identity', 'translation', scale === 1 ? 'translation' : 'similarity'],
      supports: [0.01, q === 5 ? 0.02 : 0.2, q === 5 ? stronger : 0.01] }))
    const votes: VoteJob<number>[] = []
    const ops: TrackOps<number> = {
      ...unused,
      measure: async (jobs) => jobs.map(({ q, span, init }) => {
        if (drift && votes.length && q <= 5 && q + span > 5) return T(init[2]! + 0.99 + 0.05 * init[5]!, init[5])
        if (span !== 1 || q !== 5 || direct) return init
        return verified || !votes.length ? T(0.15, 8) : T(4, 8)
      }),
      holds: async () => 1, refined: async (jobs) => jobs.map((j) => j.m), redrawnShare: async () => redrawn && votes.length ? 0.25 : 0,
      votes: async (jobs) => {
        votes.push(...jobs)
        return jobs.map(() => [prior, follows, vote, 0.25])
      },
    }
    const options = { most: 8, timing: stepped ? 'stepped' as const : undefined, mayJoin: () => false }
    const chains = other ? [chain, chain] : [chain]
    const { kept } = await estimateOf(ops, pairs, chains, chains.map(() => ({ support: 0.14, rigid: true })), 1, 16, options)
    const { matrices, solved } = kept[0]!
    return { step: matrices[6]![2]! - matrices[5]![2]!, votes, aligned: solved.aligned.has(5), holds: track.runs(kept[0]!.track) }
  }

  it('measures the dominant candidate on the same region and preserves every hold', async () => {
    const original = await trial({ stepped: false })
    expect(original.step).toBeCloseTo(3.5, 6)
    expect(original.votes).toEqual([])
    for (const scale of [1, 0.9995]) {
      const { step, votes, aligned, holds } = await trial({ scale, vote: 0.36, follows: 0.75 })
      expect(step).toBeCloseTo(0.15, 6)
      expect(aligned).toBe(true)
      expect(holds).toEqual(original.holds)
      expect(votes).toHaveLength(1)
      expect(votes[0]).toMatchObject({ q: 5, region: 26 })
      expect(votes[0]!.base![2]).toBeCloseTo(3.5, 6)
      expect(votes[0]!.m[2]).toBeCloseTo(0.15, 6)
    }
  })

  it('keeps a directly measured turn and declines a tie, a different direction or a pan without holds', async () => {
    for (const options of [{ direct: true }, { stronger: 0.04 }, { sideways: -9 }, { scale: 0.98 }, { inner: true }, { other: true }]) {
      const { step, votes } = await trial(options)
      expect(step).toBeCloseTo(3.5, 6)
      expect(votes).toEqual([])
    }
  })

  it('requires the region to favour the change and the new direct alignment to agree', async () => {
    for (const options of [{ vote: 0.5 }, { verified: false }, { follows: 0.749 }, { prior: 0.98 }]) {
      const { step, votes } = await trial(options)
      expect(votes).toHaveLength(1)
      expect(step).toBeCloseTo(3.5, 6)
    }
  })

  it('keeps the original track if the joint fit moves too far or the redraw check fails', async () => {
    for (const options of [{ drift: true }, { redrawn: true }]) {
      const { step, votes, aligned } = await trial(options)
      expect(votes).toHaveLength(1)
      expect(step).toBeCloseTo(3.5, 6)
      expect(aligned).toBe(false)
    }
  })
})

describe('a stepped camera whose turn was inferred as a redraw', () => {
  const trial = async ({ stepped = true, neighbour = false, doubt = '', other = false, support = 0.39 } = {}) => {
    const qs = Array.from({ length: 15 }, (_, i) => i)
    const guess = (q: number) => q === 5 || (neighbour && q === 6)
    const lead = {
      states: new Map(qs.map((q) => [q, guess(q) ? 'redraw' as const : q % 2 ? 'move' as const : 'hold' as const])),
      picks: new Map(qs.filter((q) => q % 2 && !guess(q)).map((q) => [q, 1])),
      regions: new Map(qs.map((q) => [q, 100 + q])),
    }
    const second = {
      states: new Map(qs.map((q) => [q, [5, 9, 11].includes(q) ? 'move' as const : 'hold' as const])),
      picks: new Map([[5, 1], [9, 1], [11, 1]]),
      regions: new Map(qs.map((q) => [q, 200 + q])),
    }
    const pairs = qs.map((q) => ({
      matrices: [T(0), T(0, q === 5 ? 2 : -4)], models: ['identity', 'translation'],
      supports: [0.001, q === 5 ? support : q % 2 ? 0.25 : 0],
    }))
    const asks: VoteJob<number>[] = []
    const ops: TrackOps<number> = {
      ...unused,
      measure: async (jobs) => jobs.map(({ q, span, region, init }) => {
        if (q === 6 && span === 1 && init[5] === 0) return T(0, 0.6)
        if (q === 5 && span === 1 && region === 105 && doubt === 'align') return T(0, -4)
        return init
      }),
      votes: async (jobs) => {
        asks.push(...jobs)
        return jobs.map(({ q, base }) => {
          if (q === 6 && doubt === 'neighbour') return [0.9, 0.6, 0.8, 0.5]
          if (base) return [0.3, 0.96, doubt === 'guess' ? 1 / 3 : 0.12, 0.5]
          const texture = q === 5 ? 0.034 : doubt === 'flat' ? 0.099 : 0.1
          return [doubt === 'tie' ? 0.7 : 0.3, doubt === 'weak' ? 0.49 : 0.7, doubt === 'still' ? 0.5 : 0.12, texture]
        })
      },
      redrawnShare: async () => 0, refined: async (jobs) => jobs.map((j) => j.m),
    }
    const chains = other ? [lead, second] : [lead]
    const { kept } = await estimateOf(ops, pairs, chains, chains.map((_, i) => ({ support: i ? 0.02 : 0.09, rigid: true })), 1, 16,
      { timing: stepped ? 'stepped' : undefined, mayJoin: () => false })
    const m = kept[0]!.matrices
    return { asks, kept, at: (q: number) => m[q + 1]![5]! - m[q]![5]! }
  }

  it('confirms the turn on the lead even when a second track found it first', async () => {
    const { asks, kept, at } = await trial({ other: true })
    expect(at(5)).toBeCloseTo(2, 8)
    expect(at(4)).toBe(0)
    expect(at(6)).toBe(0)
    expect(asks.map(({ q, region, base }) => [q, region, base === null])).toEqual([[5, 105, false], [5, 105, true]])
    expect(kept.map((k) => k.track.support)).toEqual([0.09, 0.02])
    expect(kept.every((k) => k.solved.aligned.has(5))).toBe(true)
  })

  it('requires a clear candidate, both votes and a new direct match', async () => {
    const doubtful = ['guess', 'still', 'tie', 'weak', 'align'].map((doubt) => ({ doubt }))
    for (const opts of [{ stepped: false }, { support: 0.0049 }, ...doubtful]) {
      const { at, asks } = await trial(opts)
      expect(at(5)).toBeCloseTo(-4, 8)
      expect(asks.length).toBe('doubt' in opts ? 2 : 0)
    }
  })

  it('measures an adjoining guess only with evidence for the turn and that guess', async () => {
    const fixed = await trial({ neighbour: true })
    expect(fixed.at(5)).toBeCloseTo(2, 8)
    expect(fixed.at(6)).toBeCloseTo(0.6, 8)
    expect(fixed.asks.map((j) => j.region)).toEqual([105, 105, 106, 106])
    for (const doubt of ['neighbour', 'flat']) {
      const weak = await trial({ neighbour: true, doubt })
      expect(weak.at(5)).toBeCloseTo(2, 8)
      expect(weak.at(6)).toBeCloseTo(-4, 8)
    }
    expect((await trial({ neighbour: true, doubt: 'guess' })).asks.map((j) => j.q)).toEqual([5, 5])
  })
})

describe('a pan on ones with missing measurements', () => {
  const trial = async (missing: number[], { weak = false, lost = -1, measured = true } = {}) => {
    const qs = Array.from({ length: 15 }, (_, i) => i)
    const known = (q: number) => !missing.includes(q)
    const chain = {
      states: new Map(qs.map((q) => [q, known(q) ? 'move' as const : 'redraw' as const])),
      picks: new Map(qs.filter(known).map((q) => [q, 1])),
      regions: new Map(qs.map((q) => [q, q])),
    }
    const pairs = qs.map((q) => ({
      matrices: [T(0), known(q) ? T(0, 13) : T(7, 9)],
      models: ['identity', 'translation'], supports: [0.02, 0.06],
    }))
    const ops: TrackOps<number> = {
      ...unused,
      measure: async (jobs) => jobs.map(({ init }) => !measured && init[2] === 7 ? T(0, 13) : init),
      vote: async () => [0.3, 0.65, 0.4, 0.05],
      votes: async (jobs) => jobs.map(({ q, m }) => {
        if (known(q) || m[2]! < 1) return [0.1, 0.9, 0.1, 1]
        if (lost === q) return [0.55, 0.6, 0.5, 0.05]
        return weak ? [0.49, 0.6, 0.47, 0.05] : [0.4, 0.9, 0.18, 0.4]
      }),
      refined: async (jobs) => jobs.map((j) => j.m), redrawnShare: async () => 0, search: async () => null,
    }
    const { kept } = await estimateOf(ops, pairs, [chain], [{ support: 0.08, rigid: true }], 1, 16, { timing: 'continuous' })
    const { matrices, solved } = kept[0]!
    return missing.map((q) => [Math.round(matrices[q + 1]![2]! - matrices[q]![2]!), solved.aligned.has(q)])
  }

  it('checks a conflicting guess on a camera moving at every drawing', async () => {
    expect(await trial([6])).toEqual([[7, true]])
    expect(await trial([6], { measured: false })).toEqual([[0, false]])
  })

  it('can verify three consecutive steps at a fading end even when the brightness changes', async () => {
    for (const missing of [[0, 1, 2], [12, 13, 14]]) {
      expect(await trial(missing, { weak: true })).toEqual(missing.map(() => [7, true]))
      expect(await trial(missing, { weak: true, lost: missing[1] })).toEqual(missing.map(() => [0, false]))
    }
  })

  it('leaves shorter, interior and unconfirmed changes alone', async () => {
    for (const missing of [[0, 1], [13, 14], [4, 5, 6]]) {
      expect(await trial(missing, { weak: true })).toEqual(missing.map(() => [0, false]))
    }
    expect(await trial([0, 1, 2], { weak: true, measured: false })).toEqual([[0, false], [0, false], [0, false]])
  })
})

describe('a resting drawing at either end of a camera move', () => {
  const trial = async ({ stepped = true, motion = 0.04, support = 0.3, prior = 0.56, still = 0.68, closer = 0.15 } = {}) => {
    const qs = Array.from({ length: 14 }, (_, q) => q)
    const guess = (q: number) => q === 4 || q === 8 || q === 13
    const chain = {
      states: new Map(qs.map((q) => [q, q < 4 ? 'hold' as const : guess(q) ? 'redraw' as const : 'move' as const])),
      picks: new Map(qs.filter((q) => q >= 4 && !guess(q)).map((q) => [q, 1])),
      regions: new Map(qs.map((q) => [q, 40 + q])),
    }
    const pairs = qs.map((q) => ({
      matrices: [T(0), T(4)], models: ['identity', 'translation'], supports: guess(q) ? [support, 0.02] : [0, 0.3],
    }))
    const checked: number[] = []
    const ops: TrackOps<number> = {
      ...unused,
      measure: async (jobs) => jobs.map(({ q, region, init }) => {
        if (init[2] !== 0) return init
        expect(region).toBe(40 + q)
        return T(motion)
      }),
      vote: async () => [0, 1, 0, 0.05],
      votes: async (jobs) => jobs.map(({ q, m, base, region }) => {
        if (!base) return [0, 1, 0, 1]
        checked.push(q)
        expect(region).toBe(40 + q)
        expect(m).toEqual(T(0))
        expect(base[2]).toBeCloseTo(4)
        return [prior, still, closer, 0.12]
      }),
      search: async () => null, redrawnShare: async () => 0, refined: async (jobs) => jobs.map((j) => j.m),
    }
    const { kept } = await estimateOf(ops, pairs, [chain], [{ support: 0.2, rigid: true }], 1, 15, { timing: stepped ? 'stepped' : undefined })
    const { matrices, solved } = kept[0]!
    return { checked, solved, at: (q: number) => matrices[q + 1]![2]! - matrices[q]![2]! }
  }

  it('restores only the first and last guesses, including one beyond a long rest', async () => {
    const { checked, solved, at } = await trial()
    expect(checked).toEqual([4, 13])
    for (const q of [4, 13]) {
      expect(at(q)).toBe(0)
      expect(solved.states.get(q)).toBe('hold')
    }
    for (const q of [5, 8, 12]) expect(at(q)).toBeCloseTo(4)
    expect(solved.states.get(8)).toBe('redraw')
  })

  it('requires a dominant identity, a regional vote and a direct match within a quarter pixel', async () => {
    for (const opts of [{ stepped: false }, { support: 0.04 }, { prior: 0.68 }, { still: 0.49, prior: 0.2 }, { closer: 1 / 3 }, { motion: 0.25 }]) {
      const { at, checked } = await trial(opts)
      expect(checked).toEqual('stepped' in opts || 'support' in opts ? [] : [4, 13])
      for (const q of [4, 8, 13]) expect(at(q)).toBeCloseTo(4)
    }
  })
})

describe('a zoom whose track runs out before the painting stops', () => {
  const step = (dy: number) => S(0.996, 0, 3, dy + 2.16)
  const stride = 4
  const trial = async ({ live = true, steady = false, weak = -1, stop = -1, tied = false, gap = false, disagree = -1 } = {}) => {
    const measuredAt = (q: number) => q >= 12 && q < 28 && !(gap && q >= 16 && q < 20)
    const by = (q: number) => step(steady || measuredAt(q) ? 3.5 : -0.75)
    const pairs = Array.from({ length: 10 }, (_, c) => {
      let m = T(0)
      for (let q = 0; q < stride; q++) m = track.mul(by(c * stride + q), m)
      return { matrices: [T(0), m, T(2)], models: ['identity', 'similarity', 'translation'], supports: [0.01, 0.1, tied ? 0.1 : 0.02] }
    })
    const qs = [3, 4, 5, 6]
    const chain = {
      states: new Map(qs.map((q) => [q, measuredAt(q * stride) ? 'move' as const : 'redraw' as const])),
      picks: new Map(qs.filter((q) => measuredAt(q * stride)).map((q) => [q, 1])),
      regions: new Map(qs.map((q) => [q, 1])),
    }
    const measured: number[] = []
    const vote = async (q: number, region: number) => {
      if (region === 2) return q === weak ? [0.9, 0.9, 0.2, 1] : [0.5, 0.95, 0.2, 1]
      if (q === stop) return [1, 0, 1, 0]
      return [0.5, 0.95, 0.2, measuredAt(q) ? 1 : 0]
    }
    const ops: TrackOps<number> = {
      ...unused, vote, votes: async (jobs) => Promise.all(jobs.map(({ q, region }) => vote(q, region))),
      carry: (r) => r, times: (r) => r, heldOf: async () => 1, search: async () => null,
      redrawnShare: async () => 0, refined: async (jobs) => jobs.map((j) => j.m),
      measure: async (jobs) => jobs.map(({ q, span, init, region }) => {
        if (region !== 2 || span !== 1) return init
        if (q === disagree && measured.includes(q)) return T(0)
        measured.push(q)
        return by(q)
      }),
    }
    const options = { most: 8, fullFrame: live ? () => 2 : undefined }
    const { kept } = await estimateOf(ops, pairs, [chain], [{ support: 0.08, rigid: true }], stride, 41, options)
    const { solved, matrices } = kept[0]!
    const at = (q: number) => track.mul(matrices[q + 1]!, track.inv3(matrices[q]!))
    return { at, measured, solved, by }
  }

  it('recovers the two ends from direct measurements while keeping the measured middle', async () => {
    const { at, solved, by } = await trial({ stop: 36 })
    for (const q of [0, 7, 11, 28, 32, 35, 36, 39]) {
      expect(solved.aligned.has(q)).toBe(true)
      expect(at(q)[5]).toBeCloseTo(by(q)[5]!, 6)
    }
    expect(at(20)[5]).toBeGreaterThan(5)
  })

  it('also measures a guess between two reliable parts of the same zoom', async () => {
    const { at, solved, by } = await trial({ gap: true })
    for (let q = 16; q < 20; q++) {
      expect(solved.aligned.has(q)).toBe(true)
      expect(at(q)[5]).toBeCloseTo(by(q)[5]!, 6)
    }
  })

  it.for([{ weak: 31 }, { disagree: 31 }])('stops that end at the first ambiguous pair %j', async (options) => {
    const { at, solved } = await trial(options)
    expect(solved.aligned.has(30)).toBe(true)
    for (let q = 31; q < 40; q++) {
      expect(solved.aligned.has(q)).toBe(false)
      expect(at(q)[5]).toBeCloseTo(0, 8)
    }
    expect(solved.aligned.has(5)).toBe(true)
  })

  it('requires both an unsupported prediction and an unambiguous competing zoom in live playback', async () => {
    for (const options of [{ live: false }, { steady: true }, { tied: true }]) {
      const { at, measured } = await trial(options)
      expect(measured).toEqual([])
      expect(at(37)[5]).toBeGreaterThan(5)
    }
  })
})

describe('an isolated hold on an enlarged picture', () => {
  const grid = { width: 176, height: 144 }
  const trial = async (input: typeof grid | undefined, { fromMotion = -3.1, fromStill = -3.1, vote = [0.79, 0.98, 0.11, 0.04],
    holds = [4], step = -6.6, dy = 0, scale = 1, matches = 10, realign = true, accept = true } = {}) => {
    const qs = Array.from({ length: 10 }, (_, q) => q)
    const chain = {
      states: new Map(qs.map((q) => [q, holds.includes(q) ? 'hold' as const : 'move' as const])),
      picks: new Map(qs.filter((q) => !holds.includes(q)).map((q) => [q, 1])),
      regions: new Map(qs.map((q) => [q, q + 10])),
    }
    const pairs = qs.map(() => ({ matrices: [T(0), T(step)], models: ['identity', 'translation'], supports: [0.02, 0.1] }))
    let probes = 0
    const ops: TrackOps<number> = {
      ...unused,
      measure: async (jobs) => {
        if (jobs.length === 2 && jobs.every(({ q, span }) => q === 4 && span === 1)) {
          probes++
          expect(jobs.map(({ region }) => region)).toEqual([14, 14])
          return jobs.map(({ init }) => S(scale, 0, init[2] ? fromMotion : fromStill, dy))
        }
        return jobs.map(({ q, span, init }) => span === 1 && (q >= matches || q === 4 && !realign) ? T(0) : init)
      },
      refined: async (jobs) => jobs.map((j) => j.m),
      vote: async () => vote,
      redrawnShare: async () => probes && !accept ? 1 : 0,
    }
    const { kept } = await estimateOf(ops, pairs, [chain], [{ support: 0.1, rigid: true }], 1, 11, { source: input })
    expect(chain.states.get(4)).toBe('hold')
    return { probes, solved: kept[0]!.solved }
  }
  it('restores a subpixel step only after the two adjacent pictures confirm movement', async () => {
    const { probes, solved } = await trial(grid)
    expect(probes).toBe(1)
    expect(solved.aligned.has(4)).toBe(true)
    expect(solved.matrices[5]![2]! - solved.matrices[4]![2]!).toBeCloseTo(-3.1, 6)
  })
  it('keeps a nontranslation found during a hold recheck in the full matrix path', async () => {
    const scale = 1.00001
    const { probes, solved } = await trial(grid, { scale })
    expect(probes).toBe(1)
    expect(solved.model).toBe('translation')
    expect(solved.motions[4]![0]).toBe(scale)
    expect(solved.aligned.has(4)).toBe(true)
    const path = solved.motions.slice(0, 5).reduce((prior, step) => mul(step, prior), T(0))
    expect(solved.guess[solved.run[5]!]).toEqual(track.trackPoints(inverse(path), CORNERS))
  })
  it.for([
    { fromMotion: 0, fromStill: 0 }, { fromStill: 0 }, { fromMotion: 3, fromStill: 3 },
    { fromMotion: -1.4, fromStill: -1.4 }, { fromMotion: -12, fromStill: -12 }, { dy: 2 },
    { vote: [0.92, 0.9, 0.1, 0.04] }, { vote: [0.1, 0.9, 1 / 3, 0.04] }, { vote: [0.1, 0.5, 0.1, 0.04] },
    { realign: false }, { accept: false },
  ])('leaves an unconfirmed hold intact for %j', async (options) => {
    const { solved } = await trial(grid, options)
    expect(solved.matrices[4]).toEqual(solved.matrices[5])
    expect(solved.aligned.has(4)).toBe(false)
  })
  it('leaves repeated holds, rests and native-scale motion alone', async () => {
    expect((await trial(undefined)).probes).toBe(0)
    expect((await trial(grid, { matches: 2 })).probes).toBe(0)
    expect((await trial(grid, { holds: [2, 4] })).probes).toBe(0)
    expect((await trial(grid, { holds: [4, 5] })).probes).toBe(0)
    expect((await trial(grid, { step: 12 })).probes).toBe(0)
  })
})

describe('votes taken together', () => {
  it('flushes carried regions with the sampled moves together, in the reference order', async () => {
    const qs = Array.from({ length: 10 }, (_, q) => q)
    const chain = { states: new Map(qs.map((q) => [q, 'move' as const])), picks: new Map(qs.map((q) => [q, 1])), regions: new Map(qs.map((q) => [q, 2 * q + 100])) }
    const pairs = qs.map(() => ({ matrices: [T(0), T(2)], models: ['identity', 'translation'], supports: [0, 0.1] }))
    const batches: number[][] = []
    const vote = async (q: number) => [0, 1, 0, q / 20]
    const votes = async (jobs: VoteJob<number>[]) => {
      batches.push(jobs.map((j) => j.q))
      for (const j of jobs) expect([j.region, j.base]).toEqual([100 + j.q, null])
      return Promise.all(jobs.map((j) => vote(j.q)))
    }
    const run = (group: boolean) => motionsOf({ ...unused, carry: (r) => r + 1, vote, votes: group ? votes : undefined }, pairs, chain, 2, 21, [])
    expect(await run(true)).toEqual(await run(false))
    expect(batches).toEqual([[0, 2, 4, 6, 8, 10, 12, 14, 16, 18]])
  })
  const extension = (count: number) => {
    const qs = Array.from({ length: 16 }, (_, q) => q)
    const chain = { states: new Map(qs.map((q) => [q, 'move' as const])), picks: new Map(qs.map((q) => [q, 1])), regions: new Map(qs.map((q) => [q, q])) }
    const pairs = Array.from({ length: count }, () => ({ matrices: [T(0), T(2)], models: ['identity', 'translation'], supports: [0, 0.1] }))
    return { chain, pairs }
  }
  it('sends complete motion regions straight to alignment only after validating every omitted input', async () => {
    const { pairs, chain } = extension(16)
    const alignments: number[][] = [], checked: VoteJob<number>[][] = [], votes: VoteJob<number>[] = []
    const run = (valid: boolean | undefined) => solveOf({
      ...unused,
      carry: r => r + 16,
      canSkipSample: valid === undefined ? undefined : jobs => {
        checked.push(jobs.map(j => ({ ...j, base: null })))
        return valid
      },
      vote: async (q, region, m, base) => { votes.push({ q, region, m, base }); return [0, 1, 0, 1] },
      measure: async jobs => {
        alignments.push(jobs.filter(j => j.span === 1).map(j => j.region))
        return jobs.map(j => j.init)
      },
    }, pairs, chain, 2, 33, [])
    const live = await run(true)
    expect(votes).toEqual([])
    const sample = [0, 4, 8, 12, 16, 20, 24, 28]
    expect(checked.map(set => set.map(j => j.q))).toEqual([sample])
    expect(await run(false)).toEqual(live)
    expect(await run(undefined)).toEqual(live)
    expect(votes.map(j => j.q)).toEqual([...sample, ...sample])
    expect(checked.flat()).toEqual(votes)
    const expected = Array.from({ length: 32 }, (_, k) => Math.floor(k / 2) + 16 * (k % 2))
    expect(alignments).toEqual([expected, expected, expected])
  })

  it('keeps the initial texture sample for a carried track that can extend', async () => {
    const { pairs, chain } = extension(18)
    const queries: number[] = []
    await motionsOf({
      ...unused, canSkipSample: unexpected,
      carry: r => r, vote: async q => { queries.push(q); return [0, 0, 0, 1] },
      measure: async jobs => jobs.map(j => j.init), refined: async jobs => jobs.map(j => j.m),
      heldOf: async q => q, times: r => r, search: async () => null,
    }, pairs, chain, 2, 37, [])
    expect(queries).toEqual([0, 4, 8, 12, 16, 20, 24, 28, 32])
  })

  it('fits each interval once when spreading a track sampled eight frames apart', async () => {
    const qs = Array.from({ length: 12 }, (_, q) => q)
    const chain = { states: new Map(qs.map((q) => [q, 'move' as const])), picks: new Map(qs.map((q) => [q, 1])), regions: new Map(qs.map((q) => [q, q])) }
    const pairs = qs.map((q) => ({ matrices: [T(0), T(16 + q / 4)], models: ['identity', 'translation'], supports: [0, 0.1] }))
    const ops = { ...unused, carry: (r: number) => r, vote: async () => [0, 1, 0, 1] }
    using roots = vi.spyOn(Math, 'sqrt')
    const result = await motionsOf(ops, pairs, chain, 8, 97, [])
    const count = roots.mock.calls.length
    expect(result.states.size).toBe(96)
    // Eleven quadratic fits, plus four extrapolated lines at either end.
    expect(count).toBeLessThanOrEqual(11 * 6 + 8 * 3)
  })

  it('shares one polynomial only within an open interval of unchanged moves', () => {
    const moves = new Map([4, 11, 1, 8, 9, 0].map((p) => [p, shift(T(p * p / 3, p * p * p / 17))]))
    const sample = samplerOf(moves)
    const queries = [4.125, 5, 6.75, 7.875]
    const expected = queries.map((q) => fit(moves, q).expected)
    using roots = vi.spyOn(Math, 'sqrt')
    expect(queries.map(sample)).toEqual(expected)
    expect(roots).toHaveBeenCalledTimes(6)
    for (const q of [8, 8.25, 13, 1.5, 4, 0, -0.25, 6.75]) expect(sample(q)).toEqual(fit(moves, q).expected)
  })

  it('predicts both extensions from their nearest four moves', async () => {
    const qs = Array.from({ length: 16 }, (_, i) => i + 12)
    const chain = { states: new Map(qs.map((q) => [q, 'move' as const])), picks: new Map(qs.map((q) => [q, 1])), regions: new Map(qs.map((q) => [q, q])) }
    const pairs = Array.from({ length: 40 }, (_, n) => ({ matrices: [T(0), T(4 + n * n / 8192)], models: ['identity', 'translation'], supports: [0, 0.1] }))
    const moves = new Map(qs.map((q) => [q, shift(pairs[q]!.matrices[1]!)]))
    const visited: number[] = []
    const ops: TrackOps<number> = {
      ...unused, carry: (r) => r, heldOf: async (q) => q, times: (_, b) => b,
      refined: async (jobs) => jobs.map(({ m }) => m), search: async () => null,
      judge: async ({ expected, q }) => {
        expect(expected).toEqual(fit(moves, q, undefined, 4).expected)
        visited.push(q)
      },
      measure: async (jobs) => jobs.map(({ q }) => {
        const result = pairs[q]!.matrices[1]!
        moves.set(q, shift(result))
        return result
      }),
      vote: async (q) => [0, 1, 0, chain.picks.has(q) ? 1 : 0.9],
    }
    const result = await motionsOf(ops, pairs, chain, 1, 41, [])
    expect(result.states.size).toBe(40)
    expect(visited).toEqual([...Array.from({ length: 12 }, (_, i) => 11 - i), ...Array.from({ length: 12 }, (_, i) => i + 28)])
  })

  it('preserves the field order of the stationary track in recorded JSON', async () => {
    const pairs = [{ matrices: [T(0)], models: ['identity'], supports: [0.25] }]
    const { tracks } = await estimateOf(unused, pairs, [], [], 1, 2)
    expect(JSON.stringify(tracks)).toBe('[{"model":"identity","support":0.25,"size":[1080,1920],"frames":2}]')
  })

  it('measures translations between the rounded endpoints and projects each run without a matrix solve', async () => {
    const { pairs, chain } = extension(16)
    for (const [q, pair] of pairs.entries()) pair.matrices[1] = T(1 / 3 + q / 71, -1 / 7 + q / 89)
    const states = new Map<number, 'move' | 'hold'>(chain.states)
    for (const q of [4, 5, 6]) { states.set(q, 'hold'); chain.picks.delete(q) }
    const seen: { q: number, span: number, init: number[] }[] = []
    const ops: TrackOps<number> = {
      ...unused,
      measure: async jobs => { seen.push(...jobs); return jobs.map(job => job.init) },
    }
    using projections = vi.spyOn(track, 'trackPoints')
    const solved = await solveOf(ops, pairs, { ...chain, states }, 1, 17, [])
    expect(projections).not.toHaveBeenCalled()
    const path = [T(0)]
    for (const m of solved.motions) path.push(mul(m, path.at(-1)!))
    expect([...new Set(seen.map(j => j.span))]).toEqual([1, 2, 4])
    expect(seen.some(j => j.span === 1 && j.init[2] !== solved.motions[j.q]![2])).toBe(true)
    for (const { q, span, init } of seen) expect(init).toEqual(mul(path[q + span]!, inverse(path[q]!)))
    expect(solved.guess).toEqual(solved.guess.map((_, i) => track.trackPoints(inverse(path[solved.run.indexOf(i)]!), CORNERS)))
  })

  it('fits solved screen corners directly without rounding them back to offsets', async () => {
    const { pairs, chain } = extension(16)
    for (const [i, pair] of pairs.entries()) pair.matrices[1] = T(1 / 3 + i / 71, -1 / 7 + i / 89)
    const ops = { ...unused, measure: async (jobs: { init: number[] }[]) => jobs.map(({ init }) => init) }
    using generic = vi.spyOn(track, 'fromCorners')
    const solved = await solveOf(ops, pairs, chain, 1, 17, [])
    expect(generic).not.toHaveBeenCalled()
    const expected = solved.x.map(c => project(track.fromCorners(CORNERS, [
      [c[0]!, c[1]!], [c[2]!, c[3]!], [c[4]!, c[5]!], [c[6]!, c[7]!],
    ]), solved.model))
    expect(solved.matrices).toEqual(expected)
  })

  it('expands a held run into independent matrices without converting array-like frame lists', async () => {
    const { pairs, chain } = extension(16)
    const states = new Map<number, 'move' | 'hold'>(chain.states)
    for (const q of [4, 5, 6]) { states.set(q, 'hold'); chain.picks.delete(q) }
    const ops: TrackOps<number> = { ...unused, measure: async (jobs) => jobs.map(job => job.init) }
    using from = vi.spyOn(Array, 'from')
    const got = await solveOf(ops, pairs, { ...chain, states }, 1, 17, [])
    const frames = from.mock.calls.filter(([xs]) => Object.getPrototypeOf(xs) === Object.prototype &&
      'length' in xs && (xs.length === 16 || xs.length === 17))
    expect(frames).toHaveLength(0)
    expect(got.motions).toHaveLength(16)
    expect(got.matrices).toHaveLength(17)
    expect(new Set(got.motions).size).toBe(16)
    expect(new Set(got.matrices).size).toBe(17)
    expect(got.matrices.slice(4, 8)).toEqual(Array(4).fill(got.matrices[4]))
  })

  it('uses no texture votes for an entirely linked track with no pending carries', async () => {
    const { pairs, chain } = extension(16)
    expect((await motionsOf(unused, pairs, chain, 1, 17, [])).states).toEqual(chain.states)
  })
  it('counts only agreeing adjacent alignments, excluding guesses and longer baselines', async () => {
    const { pairs, chain } = extension(16)
    const solved = await solveOf({
      ...unused, measure: async (jobs) => jobs.map(({ q, span, init }) => span === 1 && q < 12 ? T(0) : init),
    }, pairs, chain, 1, 17, [])
    expect(solved.measures.some(({ n, e }) => n === 0 && e === 4)).toBe(true)
    expect([...solved.aligned]).toEqual([12, 13, 14, 15])
  })
  it.for([false, true])('measures nearby texture only when the missing share can change the decision (batched %s)', async (batch) => {
    const { pairs, chain } = extension(20)
    // For pair 18, missing pair 17 leaves the nearby median between 0.475 and 0.925.
    // Reading that pair gives 0.7. Equality with 85% of it must pass.
    for (const [share, state, read] of [[0.05, 'redraw', false], [0.84, 'move', false], [0.59, 'redraw', true], [0.85 * 0.7, 'move', true]] as const) {
      const reads: number[] = []
      const vote = async (q: number) => {
        reads.push(q)
        return [0, Number(q !== 19), 0, [0.85, 0.55, share][q - 16] ?? (q % 2 ? 0.1 : 1)]
      }
      const ops: TrackOps<number> = {
        ...unused, vote, votes: batch ? async (jobs) => Promise.all(jobs.map(({ q }) => vote(q))) : undefined,
        measure: async (jobs) => jobs.map(({ init }) => init), refined: async (jobs) => jobs.map((j) => j.m), search: async () => null,
        heldOf: async (q) => q, carry: (r) => r, times: (_, b) => b,
      }
      const mo = await motionsOf(ops, pairs, chain, 1, 21, [])
      expect([...mo.states].slice(16)).toEqual([[16, 'move'], [17, 'move'], [18, state]])
      expect(reads).toEqual([0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 16, 15, 13, 11, 9, 18, ...(read ? [17] : []), 19])
    }
  })
  it.for([0.25, 1 / 3])('uses a second vote at %f only after the first accepts the move', async (closer) => {
    for (const first of [[0.8, 1, 0.6, 1], [0, 0.4, 0, 1], [0, 1, 0, 0.4], [0, 1, 0, 1]]) {
      const other = [0, 0, closer, 0]
      const calls: number[] = []
      const run = async (both: boolean) => {
        const ops = {
          ...unused,
          vote: async () => { calls.push(1); return other },
          votes: async (jobs: VoteJob<number>[], required: number) => {
            expect(required).toBe(1)
            expect(jobs[0]!.base).toBeNull()
            expect(jobs[1]!.base![2]).toBeCloseTo(2, 10)
            calls.push(both ? 2 : 1)
            return both ? [first, other] : [first]
          },
        }
        return judgeOf(ops, 1, 42, T(5), shift(T(2)), 1)
      }
      const expected = first[0]! || first[1]! < 0.5 ? null : first[3]! < 0.85 || closer >= 1 / 3 ? 'redraw' : 'move'
      expect(await run(true)).toBe(expected)
      expect(calls).toEqual([2])
      calls.length = 0
      expect(await run(false)).toBe(expected)
      expect(calls).toEqual(first[0]! || first[1]! < 0.5 || first[3]! < 0.85 ? [1] : [1, 1])
    }
  })
})

/** The same system dense, by Householder QR: the reference's lstsq where it has full column rank. */
const dense = (measures: { n: number, e: number, m: number[], w: number }[], run: number[], guess: number[][]) => {
  const cols = 8 * guess.length
  const rows: number[][] = [], rhs: number[] = []
  for (const { n, e, m, w } of measures) {
    for (let k = 0; k < 4; k++) for (let c = 0; c < 2; c++) {
      const row = Array.from({ length: cols }, () => 0)
      row[8 * run[e]! + 2 * k + c] = row[8 * run[e]! + 2 * k + c]! + w
      row[8 * run[n]! + 2 * k] = row[8 * run[n]! + 2 * k]! - w * m[3 * c]!
      row[8 * run[n]! + 2 * k + 1] = row[8 * run[n]! + 2 * k + 1]! - w * m[3 * c + 1]!
      let dot = 0
      row.forEach((v, j) => { dot += v * guess[Math.floor(j / 8)]![j % 8]! })
      rows.push(row.slice(8))
      rhs.push(w * m[3 * c + 2]! - dot)
    }
  }
  return leastSquares(rows, rhs)
}

describe('the tracks\' host', () => {
  it('factors once for all corners and preserves signed zeros across the band', () => {
    const guess = [CORNERS.flat(), CORNERS.flat(), CORNERS.flat()]
    const terms = ([[0, 1], [0, 2], [1, 2]] as const).map(([n, e]) => ({ n, e, m: S(1, -0, e === 1 ? -0 : 0, -0), w: 1 }))
    using root = vi.spyOn(Math, 'sqrt')
    using sort = vi.spyOn(Array.prototype, 'sort')
    const result = banded(terms, [0, 1, 2], guess)
    expect(sort).not.toHaveBeenCalled()
    expect(result).toEqual({ rows: 24, rotations: 16, x: [...Array(15).fill(0), -0] })
    expect(root).toHaveBeenCalledTimes(2)
  })

  it('retains signed zero products between the eight coordinates of a translated run', () => {
    const run = [0, 1, 2], guess = run.map(() => Array<number>(8).fill(0))
    const result = banded([{ n: 1, e: 2, m: T(-0, 1), w: 1 }], run, guess)
    expect(result.x).toEqual([-0, -1, -0, -1, -0, -1, -0, -1, ...Array<number>(8).fill(0)])
  })

  it('solves all eight translation equations in run order with the same rotations as the general band', () => {
    const run = Array.from({ length: 44 }, (_, i) => Math.floor(i / 2))
    const guess = run.map((i) => CORNERS.flatMap(([x, y]) => [x + i / 11, y - i / 13])).filter((_, i) => !(i % 2))
    const terms = [1, 2, 4].flatMap((gap) => run.slice(gap).flatMap((_, n) => run[n] === run[n + gap] ? [] :
      [{ n, e: n + gap, m: T((n + gap) / 7, (n - 5) / 3), w: n % 3 ? 0.1 : 1 }]))
    // The zero-weight equation contributes no row but selects the general solve.
    const reference = banded([...terms, { n: 0, e: 2, m: T(0), w: 0 }], run, guess)
    using root = vi.spyOn(Math, 'sqrt')
    const got = banded(terms, run, guess)
    expect(got.x).toEqual(reference.x)
    expect(got.rotations).toBe(reference.rotations)
    expect(root.mock.calls.length * 8).toBe(got.rotations)
  })

  it('consumes every translation row without a second clear and leaves unused runs at positive zero', () => {
    const run = [0, 1, 2, 3, 4, 5, 6, 7]
    const guess = run.map(q => CORNERS.flatMap(([x, y]) => [x + q / 7, y - q / 11]))
    const edges = [[0, 1], [1, 5], [1, 3], [1, 6], [1, 2], [2, 6], [3, 5], [3, 6], [4, 5], [5, 6]] as const
    const terms = edges.map(([n, e], i) => ({ n, e, m: T(i / 3, -i / 17), w: i % 2 ? 0.1 : 1 }))
    const expected = banded([...terms, { n: 0, e: 1, m: T(0), w: 0 }], run, guess)
    using clears = vi.spyOn(Float64Array.prototype, 'fill')
    const got = banded(terms, run, guess)
    expect(clears).not.toHaveBeenCalled()
    expect(got.x).toEqual(expected.x)
    expect(got.rotations).toBe(expected.rotations)
    expect(got.x.slice(-8)).toEqual(Array(8).fill(0))
  })

  it('writes each translation correction directly into the returned array', () => {
    const run = [0, 1, 2, 3]
    const guess = run.map(() => CORNERS.flat())
    const terms = [[0, 1], [0, 2], [1, 2]].map(([n, e]) => ({ n: n!, e: e!, m: T(4, -1), w: 1 }))
    using from = vi.spyOn(Array, 'from')
    const { x } = banded(terms, run, guess)
    const copies = from.mock.calls.filter(([src]) => src instanceof Float64Array && src.length === x.length)
    expect(copies).toHaveLength(0)
    expect(Array.isArray(x)).toBe(true)
    expect(x).toHaveLength(24)
    expect(x.slice(-8)).toEqual(Array(8).fill(0))
  })

  it('rotates just four right sides for exact rectangles and restores all eight coordinates', () => {
    const run = Array.from({ length: 32 }, (_, i) => i)
    const guess = run.map((i) => CORNERS.flatMap(([x, y]) => [x + i / 7, y - i / 13]))
    const steps = [1, 2, 4].flatMap(gap => run.slice(gap).map(e => ({
      n: e - gap, e, m: T(e / 17, -e / 11), w: e % 2 ? 0.1 : 1,
    })))
    const compare = () => banded([...steps, { n: 0, e: 1, m: T(0), w: 0 }], run, guess)
    const expected = compare()
    using arrays = vi.spyOn(Float64Array.prototype, 'set')
    const got = banded(steps, run, guess)
    expect(arrays.mock.calls.map(([rhs]) => rhs.length)).toEqual(Array(31).fill(4))
    expect(got.x).toEqual(expected.x)
    expect(got.rotations).toBe(expected.rotations)
    for (const i of [0, 1, 2, 5]) {
      const before = guess[12]![i]!
      guess[12]![i] = before + 1e-8
      expect(banded(steps, run, guess).x).toEqual(compare().x)
      guess[12]![i] = before
    }
  })

  it('rotates only the active columns when the axes are independent', () => {
    const run = [0, 1, 2], guess = run.map(() => CORNERS.flat())
    const terms = [[0, 1], [0, 2], [1, 2]].map(([n, e]) => ({ n: n!, e: e!, m: S(1.25, 0, 5, 2), w: 1 }))
    const original = globalThis.Float64Array
    const touched = new Set<number>()
    globalThis.Float64Array = new Proxy(original, {
      construct(type, args) {
        const data = Reflect.construct(type, args) as Float64Array
        // The incoming row has 16 columns and a nine-column tail for the last rotation.
        if (data.length !== 25) return data
        return new Proxy(data, {
          get: (row, key) => key === 'fill' ? row.fill.bind(row) : Reflect.get(row, key),
          set: (row, key, value) => { touched.add(Number(key)); return Reflect.set(row, key, value) },
        })
      },
    })
    try {
      const result = banded(terms, run, guess)
      expect(result.rotations).toBe(16)
      expect(touched.has(0) && touched.has(1)).toBe(true)
      expect([...touched].filter(k => k % 8 > 1)).toEqual([])
    } finally { globalThis.Float64Array = original }
  })

  it('returns to the full band before a negative pivot can change a zero sign', () => {
    const run = [0, 1, 2], guess = run.map(() => Array<number>(8).fill(0))
    const terms = [[-1, 0, -0, 0, 1, 0, 0, 0, 1], [-1, 0, -0, 0, -1, -0, 0, 0, 1]]
      .map(m => ({ n: 1, e: 2, m, w: -1 }))
    expect(banded(terms, run, guess)).toEqual({ x: [...Array(8).fill(0), 0, -0, 0, -0, 0, -0, 0, -0], rotations: 8, rows: 16 })
  })

  it('keeps the original pivot count when the rotation norm underflows', () => {
    const run = [0, 1, 2], guess = run.map(() => Array<number>(8).fill(0))
    const terms = run.flatMap(n => [1, 2, 4].map(d => ({ n, e: Math.max(0, n - d), m: T(5, -5), w: 1e-230 })))
    expect(banded(terms, run, guess).rotations).toBe(112)
  })

  it('rejects measurements with an invalid source or destination run', () => {
    const guess = [CORNERS.flat(), CORNERS.flat()]
    for (const run of [[0, 1], [0, 1, -1], [0, 1, 0.5], [0, 1, 2]]) {
      for (const [n, e] of [[1, 2], [2, 1]] as const) {
        expect(() => banded([{ n, e, m: T(1), w: 1 }], run, guess)).toThrow(/unknown run/)
      }
    }
  })

  it('solves a 360-run camera with coupled axes across one, two and four steps', () => {
    const run = Array.from({ length: 360 }, (_, i) => i)
    const step = S(1, 1 / 32, 0.5, -0.125)
    const twice = track.mul(step, step)
    const four = track.mul(twice, twice)
    const terms = [step, twice, four].flatMap((m, i) => {
      const gap = 1 << i
      return run.slice(gap).map(e => ({ n: e - gap, e, m, w: 1 / gap }))
    }).filter(({ n, e }) => e < 180 || n >= 180 || (n === 178 && e === 182))
    // A single four-step measurement connects the two halves of the camera path.
    const guess = run.map(() => CORNERS.flat())
    const result = banded(terms, run, guess)
    expect(result.x).toHaveLength(359 * 8)
    expect(result.rotations).toBeGreaterThan(terms.length)
    let x = CORNERS.flat(), worst = 0
    for (let n = 1; n < run.length; n++) {
      x = CORNERS.flatMap((_, j) => {
        const a = x[j * 2]!, b = x[j * 2 + 1]!
        return [a - b / 32 + 0.5, b + a / 32 - 0.125]
      })
      for (const [j, value] of x.entries()) {
        worst = Math.max(worst, Math.abs(result.x[8 * (n - 1) + j]! - (value - guess[n]![j]!)))
      }
    }
    expect(worst).toBeLessThan(1e-8)
  })

  it('allocates a fixed number of floating point buffers for sparse uncoupled runs', () => {
    const run = Array.from({ length: 97 }, (_, i) => i)
    const terms = run.slice(1).filter((e) => e % 5).map((e) => ({ n: 0, e, m: T(e, -e), w: 1 }))
    const guess = run.map((n) => n ? Array<number>(8).fill(0) : CORNERS.flat())
    const original = globalThis.Float64Array
    let allocations = 0
    globalThis.Float64Array = new Proxy(original, {
      construct(type, args) { allocations++; return Reflect.construct(type, args) },
    })
    try {
      const result = banded(terms, run, guess)
      expect(allocations).toBeLessThanOrEqual(4)
      expect(result.x.slice(32, 40)).toEqual(Array(8).fill(0))
      expect(result.x.slice(-8)).toEqual([96, -96, 2015, -96, 96, 983, 2015, 983])
    } finally {
      globalThis.Float64Array = original
    }
  })

  it('reuses the corner factorization with independent right sides', () => {
    const rows = CORNERS.flatMap(([x, y]) => [[x, -y, 1, 0], [y, x, 0, 1]])
    const matrices = [S(1.005, -0.013, -44.3, 3.7), T(-0, 0), [1, 0, 3, -0.002, 1.01, 14, 0.00021, 0.00003, 1]]
    const expected = matrices.map((m) => {
      const [a, b, dx, dy] = leastSquares(rows, CORNERS.flatMap((p) => track.apply(m, p)))
      return [a, -b!, dx, b, a, dy, 0, 0, 1]
    })
    using root = vi.spyOn(Math, 'sqrt')
    const actual = matrices.map((m) => project(m, 'similarity'))
    expect(root).not.toHaveBeenCalled()
    expect(actual).toEqual(expected)
  })

  it('the banded least squares is the dense one on a made-up chain of runs with baselines up to 4', () => {
    let seed = 3
    const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5 }
    const frames = 40
    const run = Array.from({ length: frames }, (_, n) => Math.floor(n / 2))
    const runs = run.at(-1)! + 1
    const guess = Array.from({ length: runs }, (_, r) => Array.from({ length: 8 }, (_, j) => (j % 2 ? 1079 * (j > 3 ? 1 : 0) : 1919 * (j % 4 === 2 ? 1 : 0)) - 3 * r + rnd()))
    const ms: { n: number, e: number, m: number[], w: number }[] = []
    for (let n = 1; n + 1 < frames; n += 2) ms.push({ n: n, e: n + 1, m: S(1 + 0.001 * rnd(), 0.001 * rnd(), 3 + rnd(), rnd()), w: n % 3 ? 0.1 : 1 })
    for (const b of [2, 4]) for (let n = 0; n + b < frames; n += 2) ms.push({ n, e: n + b, m: S(1 + 0.001 * rnd(), 0.001 * rnd(), 3 * b / 2 + rnd(), rnd()), w: 1 })
    const got = banded(ms, run, guess)
    const want = dense(ms, run, guess)
    expect(got.x.length).toBe(want.length)
    got.x.forEach((v, i) => expect(Math.abs(v - want[i]!)).toBeLessThan(1e-9))
  })
  it('numpy\'s pairwise sum: blocks of eight, halves over 128', () => {
    // np.add.reduce of these doubles (numpy 2: the first value, then the pairwise sum of the rest)
    const a = Array.from({ length: 300 }, (_, i) => 0.1 * ((i * 7919) % 101) + 1e-3 * i)
    let plain = 0
    for (const x of a) plain += x
    expect(Math.abs(a[0]! + pairwise(a, 1) - plain)).toBeLessThan(1e-9)
    expect(pairwise([1, 2, 3], 0)).toBe(6)
    expect(npMean([0.25, 0.5])).toBe(0.375)
  })
  it('_project: the mean of the corners\' shifts; a similarity kept as it is', () => {
    expect(project(T(2.5, -1), 'translation')).toEqual(T(2.5, -1))
    project(S(1.01, 0.002, 3, -4), 'similarity').forEach((v, i) => expect(Math.abs(v - S(1.01, 0.002, 3, -4)[i]!)).toBeLessThan(1e-12))
  })
  it('_alike: a\'s step is the tolerance (not symmetric), and two planes a pixel a frame apart part', () => {
    const path = (step: number, n = 6) => Array.from({ length: n }, (_, k) => T(step * k))
    // a step and a hold in turn: each run of moving steps is one step long
    const stepped = (step: number, n = 9) => Array.from({ length: n }, (_, k) => T(step * Math.ceil(k / 2)))
    expect(alike(stepped(20), stepped(20.9))).toBe(true)
    // a's step 40 allows 1 + 2 = 3, a's step 37.1 allows 2.855: they are 2.9 apart
    expect(alike(stepped(40), stepped(37.1))).toBe(true)
    expect(alike(stepped(37.1), stepped(40))).toBe(false)
    // under CHAIN steps moving in both: not alike
    expect(alike(path(5, 3), path(5, 3))).toBe(false)
    // the whole motion over a run: steps 0.9 px apart pass, 4.5 px over a run of 5 steps of 20 do too (under 6); 1.5
    // px apart over 5 steps of 10 (7.5 against 1 + 2.5) do not, though each step passes (1.5 < 1.5 + ...)
    expect(alike(path(20), path(20.9))).toBe(true)
    expect(alike(path(10), path(11.4))).toBe(false)
    expect(alike(stepped(10), stepped(11.4))).toBe(true)
    expect(median([3, 1, 2, 4])).toBe(2.5)
  })
})

// link3: each rule of the host at its edge, so that a mutation of it turns a test red (the golden replays left eight
// green: no golden shot lands on these edges)
describe('the tracks\' host at its edges', () => {
  const steps = (xs: number[]) => xs.reduce((ms, x) => [...ms, T(shift0(ms.at(-1)!) + x)], [T(0)])
  const shift0 = (m: number[]) => m[2]!
  it('_alike: stops as soon as the best possible share falls below 80%', () => {
    const a = steps(Array(10).fill(20)), b = steps([23, 23, 23, ...Array(7).fill(20)])
    const later = vi.fn(() => T(89))
    Object.defineProperty(b, 4, { get: later })
    expect(alike(a, b)).toBe(false)
    expect(later).not.toHaveBeenCalled()
  })

  it('checks the four distinct translation coordinates with both far-edge roundings', () => {
    using compare = vi.spyOn(track, 'maxDifference')
    expect(agrees(T(2, -4), T(2, -4))).toBe(true)
    for (const motion of [(x: number) => T(x), (y: number) => T(0, y)]) {
      // The far edge can increase either the difference or the tolerance.
      expect(agrees(motion(1.0567567567567344), motion(2 / 37))).toBe(false)
      expect(agrees(motion(1.0283783783783784), motion(1 / 37))).toBe(true)
    }
    expect(compare).not.toHaveBeenCalled()
    for (const m of [S(1.001, 0, 0, 0), S(1, 0.001, 0, 0), [1, 0, 0, 0, 1, 0, 1e-5, 0, 1], [1, 0, 0, 0, 1, 0, 0, 0, 2]]) {
      expect(agrees(m, T(0))).toBe(false)
      expect(agrees(T(0), m)).toBe(false)
    }
    expect(compare).toHaveBeenCalledTimes(8)
  })

  it('keeps the strict corner bound and propagates an undefined projection through the largest difference', () => {
    const a = shift(T(20)), b = shift(T(22))
    expect(track.maxDifference(a, b)).toBe(2)
    expect(agrees(T(22), T(20))).toBe(false)
    expect(agrees(T(20), T(22))).toBe(true)
    b[7] = NaN
    expect(track.maxDifference(a, b)).toBeNaN()
  })

  it('_alike: rejects a completed run at its tolerance before reading later runs', () => {
    const a = steps([8, 6, 6, 0, 5, 5, 5]), b = steps([7, 5.5, 5.5, 0, 5, 5, 5])
    const later = vi.fn(() => T(23))
    Object.defineProperty(b, 5, { get: later })
    expect(alike(a, b)).toBe(false)
    expect(later).not.toHaveBeenCalled()
  })

  it('_alike: exactly 80% of the moving steps near is enough (np.mean < 0.8 refuses)', () => {
    // one run of five steps of 10; b's first 2 off (over 1.5), the rest near; whole motions 50 and 51 (under 3.5)
    expect(alike(steps([10, 10, 10, 10, 10]), steps([12, 9, 10, 10, 10]))).toBe(true)
  })
  it('_alike: exactly CHAIN steps moving in both are enough', () => {
    const n = TRACKS.CHAIN
    expect(alike(steps(Array(n).fill(5)), steps(Array(n).fill(5)))).toBe(true)
    expect(alike(steps(Array(n - 1).fill(5)), steps(Array(n - 1).fill(5)))).toBe(false)
  })
  it('_alike: whole motions exactly 1 px plus 5% apart part (>=)', () => {
    // a's run 8 + 6 + 6 = 20 (tolerance 1 + 0.05 x 20 = 2), b's 7 + 5.5 + 5.5 = 18: each step near, the run 2 apart
    expect(alike(steps([8, 6, 6]), steps([7, 5.5, 5.5]))).toBe(false)
    expect(alike(steps([8, 6, 6]), steps([7, 5.5, 5.75]))).toBe(true)
  })
  // (the review of b9ab7d3; each case's answer is the reference's own tracks._alike, run on it)
  it('_alike: a step exactly 1 px plus 5% of a\'s step off is not near (<)', () => {
    expect(alike(steps([20, 20, 20, 20, 20]), steps([22, 22, 20, 20, 20]))).toBe(false)
    expect(alike(steps([20, 20, 20, 20, 20]), steps([21.9, 21.9, 20, 20, 20]))).toBe(true)
  })
  it('_alike: a step where only one track moves is no moving step, and parts the runs', () => {
    expect(alike(steps([5, 5, 5, 10, 5, 5, 5]), steps([5, 5, 5, 0, 5, 5, 5]))).toBe(true)
  })
  it('_solve: a motion measured between frames is kept strictly within 1 px plus 5% of the chained one', () => {
    expect(agrees(T(22), T(20))).toBe(false)
    expect(agrees(T(21.999), T(20))).toBe(true)
    expect(agrees(T(20, 1.9), T(20))).toBe(true)
    expect(agrees(T(20, 2.1), T(20))).toBe(false)
  })
  it('_redrawn and _zoomed: every floor(n / most)-th measured move, in the states\' order', async () => {
    const moves = (n: number) => new Map(Array.from({ length: n }, (_, q) => [q, 'move' as const]))
    const regions = (n: number) => new Map(Array.from({ length: n }, (_, q) => [q, q]))
    const eye = (n: number) => Array.from({ length: n + 1 }, () => T(0))
    const ops = {
      redrawnShare: async (q: number) => q,
      refined: async (jobs: { q: number }[]) => jobs.map(({ q }) => S(1 + 0.01 * q, 0, 0, 0)),
    } as unknown as TrackOps<number>
    // 20 moves, at most 16: every one (floor 1.25), the median of 0 .. 19
    expect(await redrawnOf(ops, eye(20), moves(20), regions(20))).toBe(9.5)
    // 18 moves, at most 8: every second (floor 2.25): 0, 2, .. 16, the median 8
    expect(await zoomedOf(ops, eye(18), moves(18), regions(18))).toBeCloseTo(0.08, 12)
  })
  it('the join: i from the last down, j from the last down to i + 1; the joined one takes i\'s place', async () => {
    const same = new Set(['B|D', 'B+D|C'])
    const calls: string[] = []
    const got = await joinAll(['A', 'B', 'C', 'D'], (a, b) => same.has(`${a}|${b}`), async (i, j, rest) => {
      calls.push(`${i} ${j} [${rest.join(' ')}]`)
      return i === 1 && j === 3 ? 'B+D' : 'B+D+C'
    })
    expect(got).toEqual(['A', 'B+D+C'])
    expect(calls).toEqual(['1 3 [A C]', '1 2 [A]'])
    // a join that is not kept leaves both
    expect(await joinAll(['A', 'B'], () => true, async () => null)).toEqual(['A', 'B'])
    // a track is never offered to itself, and a join into the first one is tried (the review of b9ab7d3)
    const into: string[] = []
    const first = await joinAll(['A', 'B', 'C'], (a, b) => a === b || (a === 'A' && b === 'C'), async (i, j, rest) => {
      into.push(`${i} ${j} [${rest.join(' ')}]`)
      return 'A+C'
    })
    expect(first).toEqual(['A+C', 'B'])
    expect(into).toEqual(['0 2 [B]'])
  })
  it('the held pairs: frames stride q and stride (q + 1) exactly equal, on the chain\'s own regions', () => {
    const ms = [T(0), T(1), T(1), T(1), T(0), T(2), T(3), T(4), T(5)]
    const k = { chain: { regions: new Map([[0, 0], [1, 0]]) }, matrices: ms }
    expect(heldPairs([k], 3, 4)).toEqual([true, false, false])
    expect(heldPairs([{ ...k, chain: { regions: new Map([[1, 0]]) } }], 2, 4)).toEqual([false, false])
  })
  it('the order: falling support, equal supports in their order (the identity first)', () => {
    const got = ordered([{ support: 0.5, n: 'identity' }, { support: 0.5, n: 'a' }, { support: 0.7, n: 'b' }, { support: 0.5, n: 'c' }])
    expect(got.map((t) => t.n)).toEqual(['b', 'identity', 'a', 'c'])
  })
})

