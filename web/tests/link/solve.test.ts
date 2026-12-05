import { describe, expect, it } from 'vite-plus/test'

import { alike, banded, leastSquares, median, npMean, pairwise, project } from '../../src/link/solve.ts'

// The host's numbers of the tracks (src/link/solve.ts, link2): the banded least squares against a dense one, numpy's
// pairwise sum against its own numbers, _project, _alike's asymmetry and its runs.

const T = (x: number, y = 0) => [1, 0, x, 0, 1, y, 0, 0, 1]
const S = (a: number, b: number, x: number, y: number) => [a, -b, x, b, a, y, 0, 0, 1]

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
