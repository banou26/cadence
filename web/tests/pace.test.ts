import { describe, expect, it } from 'vite-plus/test'

import type { Pace } from '../src/pace.ts'

import { pacer, TARGET } from '../src/pace.ts'

// The pace on simulated devices, driven as the scout drives it: a group's submits are awaited while passes of the group
// remain, and each measures latency + count x cost. The integrated AMD part costs about 8 ms a full frame pass and
// 3.3 ms a wait (out/agents/slice1 check); the 5090 about 0.02 ms and 0.5 ms.

type Device = { cost: number, latency: number }
const AMD: Device = { cost: 8, latency: 3.3 }
const CARD: Device = { cost: 0.02, latency: 0.5 }

// the scout's groups for a shot of n frames that is not free: 16 still percentile passes, 24 picks, n - 1 counts and
// two passes a linked pair of the bound
const shot = (n: number): [string, number][] => [['still percentiles', 16], ['picks', 24], ['still counts', n - 1], ['bound', 2 * (n - 1)]]

const drive = (pace: Pace, device: Device, groups: [string, number][]) => {
  const submits: { name: string, count: number, ms: number, awaited: boolean }[] = []
  for (const [name, jobs] of groups) {
    for (let first = 0; first < jobs;) {
      const count = pace.size(name, jobs - first)
      first += count
      const ms = device.latency + count * device.cost
      submits.push({ name, count, ms, awaited: first < jobs })
      pace.took(name, count, ms, true)
    }
  }
  return submits
}

describe('the pace cuts submits by what they measure, never by what the adapter says', () => {
  it('on the integrated GPU no submit nears 100 ms, from the first shot on', () => {
    const pace = pacer()
    const submits = [231, 360, 4, 140].flatMap((n) => drive(pace, AMD, shot(n)))
    expect(Math.max(...submits.map((s) => s.ms))).toBeLessThanOrEqual(TARGET + AMD.latency)
    expect(submits.reduce((sum, s) => sum + s.count, 0)).toBe([231, 360, 4, 140].reduce((sum, n) => sum + 16 + 24 + 3 * (n - 1), 0))
  })

  it('on a fast card every group goes out whole and unawaited once a long shot was measured', () => {
    const pace = pacer()
    drive(pace, CARD, shot(11))
    drive(pace, CARD, shot(360))
    for (const n of [4, 360, 231, 3, 48, 360]) {
      const submits = drive(pace, CARD, shot(n))
      expect(submits.filter((s) => s.awaited)).toEqual([])
      expect(submits.length).toBe(4)
    }
  })

  it('a kind of pass not measured yet goes out alone', () => {
    const pace = pacer()
    expect(pace.size('new', 300)).toBe(1)
    pace.took('new', 1, 5, true)
    expect(pace.size('new', 300)).toBe(5)
    expect(pace.size('other', 300)).toBe(1)
  })

  it('a pass longer than the target still goes out, one a submit', () => {
    const pace = pacer()
    pace.took('slow', 1, 300, true)
    expect(pace.size('slow', 10)).toBe(1)
  })

  it('a time read behind other submits only raises the cost; one read on an idle queue replaces it', () => {
    const pace = pacer()
    pace.took('k', 10, 50, true)
    expect(pace.size('k', 1000)).toBe(5)
    pace.took('k', 10, 1, false)
    expect(pace.size('k', 1000)).toBe(5)
    pace.took('k', 10, 100, false)
    expect(pace.size('k', 1000)).toBe(2)
    pace.took('k', 10, 1, true)
    expect(pace.size('k', 1000)).toBe(250)
  })

  // The first submit of a group goes out behind the last one of the group before it, which is never awaited. On the
  // AMD part 6 of 11 scouts read 0 ms there for a pass of 1.2 ms, and the next submit held every pass that was left.
  it('a first time read behind other submits founds no cost: it can read as short as nothing', () => {
    const pace = pacer()
    pace.took('k', 1, 0, false)
    expect(pace.size('k', 300)).toBe(1)
    pace.took('k', 1, 5, true)
    expect(pace.size('k', 300)).toBe(5)
  })

  it('a smaller submit than the one the cost came from only lowers it: its wait weighs more on each pass', () => {
    const pace = pacer()
    pace.took('k', 10, 1, true)
    pace.took('k', 2, 10, true)
    expect(pace.size('k', 1000)).toBe(250)
    pace.took('k', 2, 0.1, true)
    expect(pace.size('k', 1000)).toBe(500)
    pace.took('k', 20, 100, true)
    expect(pace.size('k', 1000)).toBe(5)
  })
})
