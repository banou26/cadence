/** (pin1, step 1) The host word: a small fixed fixture of the host's decision arithmetic, run by the engine at hand
 * (node's, or a browser's in tests/pinned.gpu.test.ts), its results compared to the bit with the ones stored in
 * harness/host-word-data.ts (made by tools/host-word.ts in node on the Mac). It exercises every operation pin1 step 1 changed or baked: the
 * tracks' banded least squares on a recorded system (its Givens roots), _project (the corners' least squares), the
 * motion fit (its powers by products), the order's speed and apart frames (squares and a root, and the squares
 * themselves), the baked tables (the loss scales, a zoom, a Hann window, twiddles, a blur), the taps' sinc (its
 * doubles at ten arguments, one fraction's taps before and after the float32 rounding) and Python's fixed digits. A
 * browser whose engine gives another bit anywhere here is seen. Functions and plain data. */

import type { Matrix, Track } from '../src/record/track.ts'

import { gridOf } from '../src/analyse/cuts.ts'
import { pyFixed } from '../src/gate/moved.ts'
import { apartOf, farOf, speedOf } from '../src/gate/order.ts'
import { gaussian } from '../src/gate/seam.ts'
import { fromCorners, sinc, tapValues, taps } from '../src/record/track.ts'
import { hann } from '../src/seeds/host.ts'
import { twiddles } from '../src/seeds/transform.ts'
import { fit } from '../src/link/chains.ts'
import { EXPECTED, FIXTURE } from './host-word-data.ts'
import { lossInvs } from '../src/link/measure.ts'
import { banded, CORNERS, project } from '../src/link/solve.ts'

/** The sinc's arguments the word holds: in (-4, 4), as the taps read it (frac - o and (frac - o) / 4). */
export const SINC_AT = [0.125, 0.3, -0.7, 1.3, -1.875, 2.71875, -3.4, 0.075, -0.175, 0.325] as const

/** The fixture's results, each named: the numbers the host makes from the stored inputs. */
export const hostResults = (): [string, number][] => {
  const out: [string, number][] = []
  const put = (name: string, v: ArrayLike<number> | number) => {
    if (typeof v === 'number') out.push([name, v])
    else Array.from(v).forEach((x, i) => out.push([`${name}[${i}]`, x]))
  }
  const { measures, run, guess, model, tau } = FIXTURE
  // the tracks' least squares and the matrices of its runs, as src/link/solve.ts solveOf makes them
  const { x: corr, rotations } = banded(measures.map((m) => ({ ...m, m: [...m.m] })), [...run], guess.map((g) => [...g]))
  put('solve.rotations', rotations)
  put('solve.x', corr)
  const x = guess.map((g, r) => (r ? g.map((v, j) => v + corr[8 * (r - 1) + j]!) : [...g]))
  const byRun = x.map((c) => project(fromCorners(CORNERS, [[c[0]!, c[1]!], [c[2]!, c[3]!], [c[4]!, c[5]!], [c[6]!, c[7]!]]), model))
  byRun.forEach((m, r) => put(`solve.run${r}`, m))
  // a track of the runs' matrices: the order's speed, and the frames it lies a pixel apart from a slower track
  const matrices: Matrix[] = run.map((r) => byRun[r]!)
  const track: Track = { model: model as Track['model'], support: 0.5, size: [1080, 1920], frames: matrices.length, matrices: Float64Array.from(matrices.flat()) }
  const slower: Track = { ...track, matrices: Float64Array.from(matrices.flatMap((m) => m.map((v, i) => (i === 2 || i === 5 ? v * 0.75 : v)))) }
  put('order.speed', speedOf(track))
  put('order.speed.slower', speedOf(slower))
  const apart = apartOf(track, slower)
  put('order.apart', apart.apart)
  // the squares apartOf holds against 1 (a root in their place, as Math.hypot gave, parts them)
  put('order.far', farOf(track, slower))
  put('order.picks', apart.picks)
  // the motion fit between its knots (polyfit's powers, the fit's powers of q)
  const moves = new Map(byRun.map((m, r) => [2 * r, CORNERS.flatMap(([u, v]) => { const d = m[6]! * u + m[7]! * v + m[8]!; return [(m[0]! * u + m[1]! * v + m[2]!) / d - u, (m[3]! * u + m[4]! * v + m[5]!) / d - v] })]))
  put('fit.3', fit(moves, 3).expected)
  put('fit.5', fit(moves, 5, undefined, 4).expected)
  // the baked tables as the library reads them
  put('lossInvs.6', lossInvs(tau, 6))
  put('lossInvs.10', lossInvs(tau / 2, 10))
  put('zoom', gridOf(0.025).cols.subarray(0, 4))
  put('hann.135', hann(135).subarray(1, 5))
  put('twiddles.135', twiddles(135).subarray(2, 10))
  put('blur.0.7', gaussian(0.7))
  // the taps (the fixed sinc) and Python's fixed digits
  for (const f of [0.125, 0.3, 0.71875]) put(`taps.${f}`, taps(f))
  // the kernel's doubles, before the float32 rounding that hides most of a kernel's change
  put('sinc', SINC_AT.map(sinc))
  put('taps.0.3.doubles', tapValues(0.3))
  put('pyFixed', Number(pyFixed(0.012345, 4)) + Number(pyFixed(0.125, 2)))
  return out
}

const bits = (v: number) => {
  const d = new DataView(new ArrayBuffer(8))
  d.setFloat64(0, v)
  return d.getBigUint64(0).toString(16).padStart(16, '0')
}
/** Every result as [name, its 64 bits in hex]. */
export const hostWords = () => hostResults().map(([name, v]) => [name, bits(v)] as [string, string])

export type HostReport = { ran: boolean, cases: number, differ: number, first: string[], ms: number, why?: string }

/** The host word against the stored one: how many results differ, the first six named. */
export const hostReport = (expected: readonly (readonly [string, string])[] = EXPECTED): HostReport => {
  const t0 = performance.now()
  try {
    const got = hostWords()
    const first: string[] = []
    let differ = 0
    if (got.length !== expected.length) first.push(`${got.length} results, ${expected.length} stored`)
    got.forEach(([name, v], i) => {
      const want = expected[i]
      if (want?.[0] === name && want[1] === v) return
      differ++
      if (first.length < 6) first.push(`${name}: ${v}, stored ${want ? `${want[0]} ${want[1]}` : 'none'}`)
    })
    return { ran: true, cases: got.length, differ: differ + (got.length !== expected.length ? 1 : 0), first, ms: performance.now() - t0 }
  } catch (error) {
    return { ran: false, cases: 0, differ: 0, first: [], ms: performance.now() - t0, why: String(error) }
  }
}
