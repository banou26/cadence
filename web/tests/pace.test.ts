import { describe, expect, it } from 'vite-plus/test'

import type { Pace, Timed } from '../src/pace.ts'

import { fasterOf, pacer, STEP, TARGET, timeOf } from '../src/pace.ts'

// The pace on simulated devices, driven as the scout drives it: a group's submits are awaited while passes of the group
// remain, and each measures latency + count x cost. The integrated AMD part costs about 8 ms a full frame pass and
// 3.3 ms a wait (out/agents/slice1 check); the 5090 about 0.02 ms and 0.5 ms.

type Device = { cost: number, latency: number }
const AMD: Device = { cost: 8, latency: 3.3 }
const CARD: Device = { cost: 0.02, latency: 0.5 }

// the scout's groups for a shot of n frames that is not free: 8 still samples, 4 rounds of their select, 24 picks,
// n - 1 counts and a job a linked pair of the bound
const shot = (n: number): [string, number][] => [['still samples', 8], ['still select', 4], ['picks', 24], ['still counts', n - 1], ['bound', n - 1]]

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
  it('recovers from a costly reading on a small job in steps, only on the selected pass', () => {
    const p = pacer(12, 'refine')
    for (const name of ['refine', 'halves']) p.took(name, 16, 48, true, true)
    const fast = (n: number) => {
      for (let i = 0; i < n; i++) {
        for (const name of ['refine', 'halves']) p.took(name, 16, 0.3, true, true)
      }
    }
    fast(31)
    expect(p.size('refine', 1000)).toBe(4)
    fast(1)
    expect(p.size('refine', 1000)).toBe(8)
    fast(32)
    expect(p.size('refine', 1000)).toBe(16)
    expect(p.size('halves', 1000)).toBe(4)
    fast(1024)
    expect(p.size('refine', 1000)).toBe(128)
  })

  it('recovers the two zoom levels independently when a stall left each step running alone', () => {
    const p = pacer(12, 'refine', 'zoom H', 'zoom Q')
    for (const name of ['zoom H', 'zoom Q', 'refine', 'picks']) p.took(name, 1, 10, true, true)
    for (let i = 0; i < 32; i++) {
      p.took('zoom H', 1, 0.2, true, true)
      p.took('zoom Q', 1, i === 7 ? 4 : 0.2, true, true)
      p.took('picks', 1, 0.2, true, true)
    }
    expect(p.size('zoom H', 10)).toBe(2)
    expect(p.size('zoom Q', 10)).toBe(1)
    expect(p.size('refine', 10)).toBe(1)
    expect(p.size('picks', 10)).toBe(1)
    for (let i = 0; i < 8; i++) p.took('zoom Q', 1, 0.2, true, true)
    expect(p.size('zoom Q', 10)).toBe(2)
    p.took('zoom H', 2, 24, true, true)
    expect(p.size('zoom H', 10)).toBe(1)
    expect(p.size('zoom Q', 10)).toBe(2)
  })

  it('keeps the high cost when the work varies or a slower GPU reading interrupts the run', () => {
    const p = pacer(12, 'refine')
    p.took('refine', 16, 48, true, true)
    for (const ms of [7, 48, 64]) {
      for (let i = 0; i < 31; i++) p.took('refine', 16, 1, true, true)
      p.took('refine', 16, ms, true, true)
      expect(p.size('refine', 1000)).toBe(ms > 48 ? 3 : 4)
    }
    p.took('refine', 16, 1, true, true)
    expect(p.size('refine', 1000)).toBe(3)
    p.took('refine', 128, 24, true, true)
    expect(p.size('refine', 1000)).toBe(64)
  })

  it('does not infer a recovery from wall times behind a busy queue', () => {
    const p = pacer(12, 'refine')
    p.took('refine', 16, 48, true)
    for (let i = 0; i < 64; i++) p.took('refine', 16, 0, false)
    expect(p.size('refine', 1000)).toBe(4)
  })

  it('on the integrated GPU no submit nears 100 ms, from the first shot on', () => {
    const pace = pacer()
    const submits = [231, 360, 4, 140].flatMap((n) => drive(pace, AMD, shot(n)))
    expect(Math.max(...submits.map((s) => s.ms))).toBeLessThanOrEqual(TARGET + AMD.latency)
    expect(submits.reduce((sum, s) => sum + s.count, 0)).toBe([231, 360, 4, 140].reduce((sum, n) => sum + 12 + 24 + 2 * (n - 1), 0))
  })

  it('on a fast card every group goes out whole and unawaited once a long shot was measured', () => {
    const pace = pacer()
    drive(pace, CARD, shot(11))
    drive(pace, CARD, shot(360))
    for (const n of [4, 360, 231, 3, 48, 360]) {
      const submits = drive(pace, CARD, shot(n))
      expect(submits.filter((s) => s.awaited)).toEqual([])
      expect(submits.length).toBe(5)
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

// A page that is late reads every submit long on its own clock: on the AMD part beside a second device, with the main
// thread taken 30 ms of every 40, every pass went out alone (126 ms a source frame, the check of the second pass). A
// pass's own time comes from its timestamps, which Chrome cuts down to a step of 0.065536 ms without the developer flag.
const QUANTUM = 65_536n
const stamped = (startNs: bigint, ms: number): [bigint, bigint] => {
  const end = startNs + BigInt(Math.round(ms * 1e6))
  return [startNs - (startNs % QUANTUM), end - (end % QUANTUM)]
}

type Measure = (name: string, count: number, gpuMs: number, wallMs: number) => Timed | undefined
const driveBy = (pace: Pace, device: Device, groups: [string, number][], measure: Measure) => {
  const submits: { name: string, count: number, last: boolean }[] = []
  for (const [name, jobs] of groups) {
    for (let first = 0; first < jobs;) {
      const count = pace.size(name, jobs - first)
      first += count
      submits.push({ name, count, last: first >= jobs })
      const t = measure(name, count, count * device.cost, device.latency + count * device.cost + LATE)
      if (t) pace.took(name, count, t.ms, t.clean, t.gpu)
    }
  }
  return submits
}
const LATE = 30
let clockNs = 123_456_789n
const byStamps: Measure = (_, __, gpuMs, wallMs) => {
  clockNs += 40_000_017n
  return timeOf(stamped(clockNs, gpuMs), { ms: wallMs, clean: true })
}
const byWall: Measure = (_, __, ___, wallMs) => timeOf(undefined, { ms: wallMs, clean: true })

describe('the pace reads a pass\'s own time on the GPU\'s clock where the device has one', () => {
  it('a late page no longer starves it: after the first shot every group is cut as the cost of a pass says', () => {
    const pace = pacer()
    driveBy(pace, AMD, shot(140), byStamps)
    const fit = Math.floor(TARGET / AMD.cost)
    for (const n of [231, 360, 48]) {
      const submits = driveBy(pace, AMD, shot(n), byStamps)
      expect(submits.filter((s) => !s.last && s.count !== fit)).toEqual([])
      expect(Math.max(...submits.map((s) => s.count * AMD.cost))).toBeLessThanOrEqual(TARGET)
    }
  })

  it('the same drive on the page\'s clock sends every pass alone', () => {
    const pace = pacer()
    driveBy(pace, AMD, shot(140), byWall)
    const submits = driveBy(pace, AMD, shot(231), byWall)
    expect(submits.filter((s) => s.count !== 1)).toEqual([])
  })

  it('a reading of 0 is a time under one step: never 0, never a group of everything left', () => {
    const pace = pacer()
    const zero = timeOf([QUANTUM * 7n, QUANTUM * 7n], { ms: 50, clean: false })!
    expect(zero).toEqual({ ms: STEP, clean: true, gpu: true })
    pace.took('k', 1, zero.ms, zero.clean, zero.gpu)
    const size = pace.size('k', 100_000)
    expect(size).toBe(Math.floor(TARGET / STEP))
    const five = timeOf([0n, 5_000_000n], { ms: 0, clean: false })!
    pace.took('k', size, five.ms, five.clean, five.gpu)
    expect(pace.size('k', 100_000)).toBe(Math.floor(TARGET / ((5 + STEP) / size)))
    expect(pace.size('k', 100_000) / size).toBeGreaterThan(4.9)
  })

  // a cheap group on the GPU's clock must not lower a kind's cost: on the AMD part the refinements' groups ran to 181 ms
  it('on the GPU\'s clock a cost rises to the dearest a unit has been; only a group eight times larger lowers it', () => {
    const pace = pacer()
    pace.took('k', 10, 50, true, true)
    expect(pace.size('k', 1000)).toBe(5)
    pace.took('k', 2, 1, true, true)
    expect(pace.size('k', 1000)).toBe(5)
    pace.took('k', 20, 1, true, true)
    expect(pace.size('k', 1000)).toBe(5)
    pace.took('k', 80, 40, true, true)
    expect(pace.size('k', 1000)).toBe(50)
    pace.took('k', 1, 25, true, true)
    expect(pace.size('k', 1000)).toBe(1)
    expect(timeOf([0n, 1_000_000n], { ms: 9, clean: false })?.gpu).toBe(true)
  })

  it('a reading whose end lies before its begin tells nothing; without timestamps the page\'s clock stays', () => {
    expect(timeOf([10n, 9n], { ms: 3, clean: true })).toBeUndefined()
    expect(timeOf(undefined, { ms: 3, clean: false })).toEqual({ ms: 3, clean: false })
  })
})

it('measures a forgotten kind afresh, and only that kind', () => {
  const pace = pacer(12)
  for (const name of ['refine', 'zoom H']) pace.took(name, 1, 6, true, true)
  expect([pace.size('refine', 100), pace.size('zoom H', 100)]).toEqual([2, 2])
  pace.forget('refine')
  expect([pace.size('refine', 100), pace.size('zoom H', 100)]).toEqual([1, 2])
  pace.took('refine', 1, 1, true, true)
  expect(pace.size('refine', 100)).toBe(12)
})

describe('the same work whole or in pieces, whichever the card finishes sooner', () => {
  const drive = (timed: boolean, cost: (pieces: boolean, n: number) => number, sends: number) => {
    const next = fasterOf(timed)
    return Array.from({ length: sends }, (_, n) => {
      const way = next()
      way.took(cost(way.pieces, n))
      return way.pieces
    })
  }

  it.for([[2, 1, true], [1, 2, false], [1, 1, false]] as const)('whole at %d ms, in pieces at %d: in the end pieces %s', ([whole, small, kept]) => {
    const ways = drive(true, (pieces) => pieces ? small : whole, 60)
    // half of the tries each, then one way for good
    expect(ways.slice(0, 16).filter(Boolean)).toHaveLength(8)
    expect(ways.slice(16)).toEqual(Array(44).fill(kept))
  })

  it('is not misled by work whose cost comes in a pattern of two or four, wherever it begins', () => {
    for (const every of [2, 4]) for (let phase = 0; phase < every; phase++) for (const [small, kept] of [[0.9, true], [1.1, false]] as const) {
      // one kind of work costs five times another
      const ways = drive(true, (pieces, n) => ((n + phase) % every ? 1 : 5) * (pieces ? small : 1), 60)
      expect(ways.at(-1), `every ${every} from ${phase}, in pieces at ${small}`).toBe(kept)
    }
  })

  it('is not misled by any three stalls during the tries of even work', () => {
    for (let a = 0; a < 16; a++) for (let b = a + 1; b < 16; b++) for (let c = b + 1; c < 16; c++) {
      for (const [small, kept] of [[0.9, true], [1.1, false]] as const) {
        const ways = drive(true, (pieces, n) => (pieces ? small : 1) + ([a, b, c].includes(n) ? 40 : 0), 24)
        expect(ways.at(-1), `stalls at ${a}, ${b}, ${c}, in pieces at ${small}`).toBe(kept)
      }
    }
  })

  it('marks a fixed layout only after collecting both sets of readings', () => {
    const next = fasterOf(true, 1)
    const first = next(), second = next(), late = next()
    expect(first.took(2)).toBe(false)
    expect(next().settled).toBeFalsy()
    expect(second.took(1)).toBe(true)
    expect(late.took(0.01)).toBe(false)
    expect(next().settled).toBe(true)
    expect(next().pieces).toBe(true)
    expect(next().took(3)).toBe(false)
    expect(fasterOf(false)().settled).toBe(true)
  })

  it('says once that the question is settled, at the reading that settles it', () => {
    const next = fasterOf(true)
    const settled = Array.from({ length: 40 }, () => { const way = next(); return way.took(way.pieces ? 1 : 2) })
    expect(settled.flatMap((x, n) => x ? [n] : [])).toEqual([15])
    const never = fasterOf(false)
    expect(Array.from({ length: 40 }, () => never().took(1)).some(Boolean)).toBe(false)
  })

  it('waits for its readings, however late they come, and goes whole where the card has no clock', () => {
    const next = fasterOf(true)
    const sent = Array.from({ length: 40 }, () => next())
    expect(sent.filter((x) => x.pieces)).toHaveLength(20)
    for (const x of sent) x.took(x.pieces ? 1 : 2)
    expect(Array.from({ length: 8 }, () => next().pieces)).toEqual(Array(8).fill(true))
    expect(drive(false, (pieces) => pieces ? 1 : 2, 20)).toEqual(Array(20).fill(false))
  })
})
