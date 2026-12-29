/// <reference types="node" />
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import type { Film } from '../harness/record.ts'
import type { Track } from '../src/record/track.ts'

import { parse, parseShot } from '../harness/record.ts'
import { outputsIn } from '../src/record/index.ts'
import { bracketsOf, instantsOf, nearest, stepOf } from '../src/record/timeline.ts'
import { axisOf, curveOf, EQUAL, fromCorners, inv3, isTranslation, LOBES, matrixOf, moves, normalized, readingOf, REST, runs, sample, solve, taps, toTrack, trackPoints } from '../src/record/track.ts'
import { FAR } from '../src/render/host.ts'
import { bitsOf, caseOf, f32Of, f64Of, fromHex, GOLDEN, haveCase, recordOf, SHOTS } from './cases.ts'

// The record (tools/record.py record), the timeline and the track at any instant, against the reference: the record's
// doubles to the bit, every shot's outputs of both records, and on every output of the 14 golden shots (tools/record.py
// case) its time, its frame, every track's matrix, every reading's and the kernel's weights.

type Constants = { FAR: number, REST: number, EQUAL: number, LOBES: number, matrices: { frames: [number, number], model: string, matrix: number[], hex: string }[] }
const constants = JSON.parse(readFileSync(join(import.meta.dirname, 'golden', 'render-constants.json'), 'utf8')) as Constants
const RUNS = { ep: 85230, ys: 85115 }

// (wi: Wistoria's record from run 1874, made by tools/record.py beside its case, in $CADENCE_GOLDEN: not in git)
const wiRecord = join(GOLDEN, 'record-wi.json')
const records: Record<string, Film> = {
  ep: recordOf('ep'), ys: recordOf('ys'),
  ...(GOLDEN && existsSync(wiRecord) && { wi: parse(readFileSync(wiRecord, 'utf8')) }),
}

describe('track coordinates and holds', () => {
  it('goes on at its speed past both ends, for half a frame or as far as it is asked to, and rests there', () => {
    const track: Track = { model: 'translation', size: [1080, 1920], support: 1, frames: 4, matrices: Float64Array.from([0, 3, 6, 9].flatMap((x) => [1, 0, x, 0, 1, 0, 0, 0, 1])) }
    for (const [past, t, x] of [[undefined, -0.4, -1.2], [undefined, -0.8, -1.5], [undefined, 3.4, 10.2], [undefined, 3.8, 10.5], [1, -0.8, -2.4], [1, -1.2, -3], [1, 3.8, 11.4], [1, 4.2, 12]] as const) {
      expect(sample(track, t, undefined, past)[2], `${past} at ${t}`).toBeCloseTo(x, 9)
    }
  })

  it('copies independent matrices and solves the augmented corners in the original order', () => {
    const m = [1, -0, 2.5, 0, 1, -3, 0, 0, 1]
    const t: Track = { model: 'translation', size: [1080, 1920], frames: 2, support: 1, matrices: Float64Array.from([...m, ...m]) }
    matrixOf(t, 1)[1] = 5
    expect(matrixOf(t, 1)).toEqual(m)
    const points: [number, number][] = [[0, 0], [1919, 0], [0, 1079], [1919, 1079]]
    const target: [number, number][] = [[-0, -0], [1910.25, 3], [-4, 1081.125], [1908, 1084]]
    const rows = points.flatMap(([x, y], i) => {
      const [u, v] = target[i]!
      return [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    })
    expect(fromCorners(points, target)).toEqual([...solve(rows, target.flat()), 1])
  })

  it('preserves pivot order, signed zeros and nonunit scales in the point and matrix solves', () => {
    const points: [number, number][] = [[0, -0], [-0, 1], [-2, -0], [1919, 1079]]
    for (const m of [
      [1, 0, 0, -0, 1, -0, 0, 0, 1],
      [-1.1, 0.3, 3.2, 0, 1.7, -0.6, -0, 0, 0.7],
      [1, 0, 3, 1e-13, 1, 4, 0, 0, 1],
      [2, 0, 0, Number.MIN_VALUE, 1, 0, 0, 0, 1],
      [-2, 1, 3.1, 2, 1, -1.4, 0, 0, 1],
      [-2, 1, 3.1, 2.001, 1, -1.4, 0, 0, 1],
      [1.07, 0.17, 3, -0.17, 1.07, 4, 0.002, 0, 1],
    ]) {
      const rows = [m.slice(0, 3), m.slice(3, 6), m.slice(6)]
      const cols = [0, 1, 2].map((j) => solve(rows, [0, 1, 2].map((i) => Number(i === j))))
      expect(inv3(m)).toEqual([0, 1, 2].flatMap((i) => cols.map((c) => c[i])))
      const expected = points.map(([x, y]) => {
        const [u, v, w] = solve(rows, [x, y, 1])
        return [u! / w!, v! / w!]
      })
      expect(toTrack(m, points)).toEqual(expected)
      expect(trackPoints(m, points)).toEqual(expected.flat())
    }
    expect(() => trackPoints([2, 1, 4, 2, 1, 5, 0, 0, 1], points)).toThrow('singular matrix')
  })

  it('locates a sample interval once for the value and slope of every coordinate', () => {
    const frames = 257
    const matrices = Float64Array.from(Array.from({ length: frames }, (_, i) => [1, 0, i, 0, 1, -i, 0, 0, 1]).flat())
    const t: Track = { frames, model: 'translation', support: 1, size: [1080, 1920], matrices }
    const curve = curveOf(t)
    let reads = 0
    const times = new Proxy(curve.times, { get: (target, key, receiver) => {
      if (key !== 'length') reads++
      return Reflect.get(target, key, receiver)
    } })
    for (const at of [-2, 0, 0.25, 128, 255.5, 256, 257]) {
      reads = 0
      const m = sample(t, at, { ...curve, times })
      const x = Math.max(-0.5, Math.min(256.5, at))
      expect(m).toEqual([1, 0, x, 0, 1, x ? -x : 0, 0, 0, 1])
      expect(reads).toBeLessThanOrEqual(12)
    }
  })

  it('solves the frames once until the size or a matrix changes, and never exposes cached holds', () => {
    const matrices = Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 1.000001, 0, 0, 0, 1, 0, 0, 0, 1])
    const t: Track = { model: 'similarity', frames: 2, size: [1080, 1920], support: 1, matrices }
    const reads = vi.spyOn(matrices, 'subarray')
    expect(moves(t)).toBe(true)
    runs(t)[0]![1] = 1
    expect(runs(t)).toEqual([[0, 0], [1, 1]])
    expect(reads).toHaveBeenCalledTimes(2)
    t.size[1] = 500
    expect(moves(t)).toBe(false)
    matrices[11] = 1
    expect(moves(t)).toBe(true)
    matrices[13] = 0
    expect(() => moves(t)).toThrow('singular matrix')
  })
})

it.for(['ep', 'ys'] as const)('%s: a shot\'s outputs from its own frames are the whole cut list\'s, and their sum is the run\'s', (set) => {
  const r = records[set]!
  const step = stepOf(r.fpsIn, r.fpsOut)
  expect(r.shots.map((s) => outputsIn(s.frames[0], s.frames[1], r.media.frames, step))).toEqual(r.shots.map((s) => ({ first: s.first, outputs: s.outputs })))
  const last = r.shots.at(-1)!
  expect(last.first + last.outputs).toBe(RUNS[set])
})

it('the constants the port uses are the reference\'s', () => {
  expect([FAR, REST, EQUAL, LOBES]).toEqual([constants.FAR, constants.REST, constants.EQUAL, constants.LOBES])
})

// the case's own entry: the record's, or for a shot the gate no longer moves the tracks made now (tools/record.py)
const shotOf = (set: string, c: ReturnType<typeof caseOf>) => {
  const shot = parseShot(c.record)
  const there = records[set]!.shots.find((x) => x.frames[0] === shot.frames[0])!
  expect([there.frames, there.first, there.outputs]).toEqual([shot.frames, shot.first, shot.outputs])
  if (there.verdict === 'moved') expect(there).toEqual(shot)
  return shot
}

describe.skipIf(!GOLDEN)('on every output of the golden shots', () => {
  it.for(SHOTS.filter(([set, shot]) => haveCase(set, shot)))('%s %i: t, n, every track\'s matrix and every reading\'s; the weights', { timeout: 600_000 }, ([set, number]) => {
    const c = caseOf(set, number)
    const shot = shotOf(set, c)
    const step = stepOf(records[set]!.fpsIn, records[set]!.fpsOut)
    const { tracks } = shot.moved!
    expect(shot.outputs).toBe(c.outputs.length)
    const ts = instantsOf(c.frames[0], shot.first, shot.outputs, step)
    const mats = f64Of(set, number, 'matrices.f64'), weights = f32Of(set, number, 'taps.f32')
    const curves = tracks.map((t) => curveOf(t))
    let at = 0, exact = 0, near = 0
    const same = (t: Track, got: number[], want: Float64Array) => {
      if (t.model === 'identity' || t.model === 'translation') {
        expect(got.map(bitsOf)).toEqual(Array.from(want, bitsOf))
        exact++
      } else {
        for (let i = 0; i < 9; i++) expect(Math.abs(got[i]! - want[i]!)).toBeLessThanOrEqual(1e-11 * Math.max(1, Math.abs(want[i]!)))
        near++
      }
    }
    c.outputs.forEach((o, k) => {
      const t = ts[k]!
      expect(bitsOf(t)).toBe(bitsOf(fromHex(o.thex)))
      expect(nearest(t, c.count)).toBe(o.n)
      const mt = tracks.map((tr, j) => sample(tr, t, curves[j]))
      tracks.forEach((tr, j) => same(tr, mt[j]!, mats.subarray(9 * (at + j), 9 * (at + j + 1))))
      at += tracks.length
      for (const m of bracketsOf(t, c.count)) {
        tracks.forEach((tr, j) => {
          same(tr, readingOf(tr, m, mt[j]!), mats.subarray(9 * at, 9 * at + 9))
          at++
        })
      }
      const lead = tracks[shot.moved!.lead]!
      const r = normalized(readingOf(lead, o.n, mt[shot.moved!.lead]!))
      expect(isTranslation(r)).toBe(o.translation)
      if (o.translation) {
        for (const [j, axis, d] of [[0, o.y!, r[5]!], [1, o.x!, r[2]!]] as const) {
          const a = axisOf(d)
          expect([a.base, a.whole]).toEqual([axis.base, axis.whole])
          // a zoom read at one of its own frames is a translation within 1e-9: its fraction is LAPACK's 1e-16 or mine
          if (lead.model === 'translation') expect(bitsOf(a.frac)).toBe(bitsOf(axis.frac))
          else expect(Math.abs(a.frac - axis.frac)).toBeLessThanOrEqual(1e-11)
          const want = weights.subarray(16 * k + 8 * j, 16 * k + 8 * j + 8)
          if (!a.whole) expect(Array.from(taps(a.frac))).toEqual(Array.from(want))
        }
      }
    })
    expect(at * 9).toBe(mats.length)
    expect(exact + near).toBeGreaterThan(0)
  })
})
