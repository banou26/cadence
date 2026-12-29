import type { Band, Packer, Unit, Whole } from '../../src/gate/submits.ts'

import { describe, expect, it } from 'vite-plus/test'

import { H } from '../../src/host.ts'
import { packOf, PACK_UNIT } from '../../src/link/measure.ts'
import { STEP } from '../../src/pace.ts'
import { AIM, CAP, learn, nextSubmit, packerFor, tell, wholeOf } from '../../src/gate/submits.ts'

// (speed-ev) The evidence's submits planned with no card (src/gate/submits.ts): each rule at its edge, and the plan of
// a card that may not pack the one 4daadee's loop gave, band for band.

/** a shot's noise as the evidence lays it out: eight pairs of a warp's two units, the difference and the scan */
const noise: Unit[] = Array.from({ length: 8 }, () => [{ kind: 'warpRows', rows: H }, { kind: 'warpColumns', rows: H }, { kind: 'noiseDiff', rows: H }, { kind: 'scan', rows: 1 }]).flat()
/** a track's fronts' first call: six neighbours' two warps, the lighting's difference and its cells */
const fronts: Unit[] = Array.from({ length: 6 }, () => [{ kind: 'warpRows', rows: H }, { kind: 'warpColumns', rows: H }, { kind: 'warpRows', rows: H }, { kind: 'warpColumns', rows: H }, { kind: 'lightDiff', rows: H }, { kind: 'cellMedians', rows: 27 }]).flat()
// ms a row: the 5090's units take 0.1 to 0.3 ms, the integrated GPU's 10 to 40
const FAST: Record<string, number> = { warpRows: 0.2 / H, warpColumns: 0.16 / H, noiseDiff: 0.12 / H, scan: 0.003, lightDiff: 0.25 / H, cellMedians: 0.15 / 27 }
const SLOW = Object.fromEntries(Object.entries(FAST).map(([k, v]) => [k, 150 * v]))
/** each kind's whole unit read in one band at `per` ms a row */
const wholes = (per: Record<string, number>) => Object.fromEntries(Object.entries(per).map(([k, v]) => [k, { per: v, bands: 1 }])) as Record<string, Whole>
// a band's ms on the card, a little more for some rows: the slowest ms a row rises inside a unit
const msOf = (per: Record<string, number>) => (units: Unit[], b: Band) => b.rows * per[units[b.unit]!.kind]! * (1 + (b.y0 % 7) / 10)

/** The submits of one call: `packer` undefined is a card without timestamps; a pack runs `over` times its bands. */
const drive = (units: Unit[], perRow: Record<string, number>, packer: Packer | undefined, ms: (u: Unit[], b: Band) => number, over = 1) => {
  const out: ReturnType<typeof nextSubmit>[] = []
  const rooms: number[] = []
  const whole = packer && wholeOf(packer.units)
  let at = { unit: 0, y0: 0 }
  while (at.unit < units.length) {
    const room = packer ? packer.room() : 0
    const s = nextSubmit(units, perRow, at, room, packer?.units)
    const each = s.bands.map((b) => ms(units, b))
    learn(perRow, units, s.bands, each)
    whole?.(units, s.bands, each)
    if (packer) tell(packer, units, s.bands, each, (s.bands.length > 1 ? over : 1) * each.reduce((a, x) => a + x, 0), s.sum)
    out.push(s)
    rooms.push(room)
    at = s.next
  }
  return { submits: out, rooms }
}

/** 4daadee's `execute` loop: every band its own submit, the slowest ms a row learnt after each. */
const today = (units: Unit[], perRow: Record<string, number>, ms: (u: Unit[], b: Band) => number) => {
  const out: Omit<Band, 'est'>[] = []
  units.forEach((unit, i) => {
    let y0 = 0
    while (y0 < unit.rows) {
      const per = perRow[unit.kind]
      const span = Math.min(unit.rows - y0, unit.kind === 'scan' ? unit.rows : Math.max(1, per ? Math.floor(30 / per) : Math.min(unit.kind === 'cellMedians' ? 4 : 64, unit.rows)))
      const t = ms(units, { unit: i, y0, rows: span, est: 0 })
      perRow[unit.kind] = Math.max(perRow[unit.kind] ?? 0, t / span)
      out.push({ unit: i, y0, rows: span })
      y0 += span
    }
  })
  return out
}
const flat = (s: ReturnType<typeof nextSubmit>[]) => s.flatMap((x) => x.bands.map(({ unit, y0, rows }) => ({ unit, y0, rows })))
const warm = () => {
  const p = packerFor()
  drive([...noise, ...fronts, ...noise, ...fronts], {}, p, msOf(FAST))
  return p
}

describe('the evidence\'s submits', () => {
  it('stops looking at bands as soon as the first must ride alone or a second one fails to fit', () => {
    let visited = 0
    const units = new Proxy(noise, {
      get: (items, key, receiver) => {
        if (typeof key === 'string' && /^\d+$/.test(key)) visited++
        return Reflect.get(items, key, receiver)
      },
    })
    expect(nextSubmit(units, {}, { unit: 0, y0: 0 }, AIM).n).toBe(1)
    expect(visited).toBe(1)
    visited = 0
    expect(nextSubmit(units, FAST, { unit: 0, y0: 0 }, 0, wholes(FAST)).n).toBe(1)
    expect(visited).toBeLessThanOrEqual(2)
  })

  it('matches the common packing rule on a tie, an unpriced band and the last partial unit', () => {
    const rates = [0.1, 0.2, PACK_UNIT, PACK_UNIT + Number.EPSILON, 0.4, 0, 0.75]
    const units = rates.map((_, i) => ({ kind: 'unit' + i, rows: 9 }))
    const per = Object.fromEntries(units.map(({ kind }) => [kind, 10]))
    const costs = wholes(Object.fromEntries(units.map(({ kind }, i) => [kind, rates[i]! / 3])))
    for (const room of [0, 0.1 + 0.2, 0.3, PACK_UNIT, 2, Infinity]) {
      let at = { unit: 0, y0: 1 }
      for (let n = 0; n < 24 && at.unit < units.length; n++) {
        const expected: Band[] = []
        for (let i = at.unit; i < units.length; i++) for (let y = i === at.unit ? at.y0 : 0; y < 9; y += 3) {
          const rows = Math.min(9 - y, 3)
          expected.push({ unit: i, y0: y, rows, est: rates[i] ? rows * (rates[i]! / 3) : Infinity })
        }
        const pack = packOf((i) => expected[i]!.est, 0, expected.length, room)
        const got = nextSubmit(units, per, at, room, costs)
        const { unit, y0 } = expected[pack.n] ?? { unit: units.length, y0: 0 }
        expect(got).toEqual({ ...pack, bands: expected.slice(0, pack.n), next: { unit, y0 }, last: unit === units.length })
        at = got.next
      }
      expect(at.unit).toBe(units.length)
    }
  })

  it('a card that may not pack is given 4daadee\'s plan: no timestamps, a slow card, cold or carried', () => {
    for (const units of [noise, fronts, [...fronts, ...noise]]) {
      for (const per of [FAST, SLOW]) {
        const ms = msOf(per)
        const want = today(units, {}, ms)
        // no timestamps: no room
        const a = drive(units, {}, undefined, ms)
        expect(a.submits.every((s) => s.bands.length === 1)).toBe(true)
        expect(flat(a.submits)).toEqual(want)
        // timed but measured as nothing yet, then carried
        if (per === SLOW) {
          const p = packerFor()
          const b = drive(units, {}, p, ms)
          expect(b.rooms.every((r) => r === 0)).toBe(true)
          expect(flat(b.submits)).toEqual(want)
          const perRow: Record<string, number> = {}
          today(units, perRow, ms)
          const wantWarm = today(units, { ...perRow }, ms)
          const c = drive(units, { ...perRow }, p, ms)
          expect(c.submits.every((s) => s.bands.length === 1)).toBe(true)
          expect(flat(c.submits)).toEqual(wantWarm)
        }
      }
    }
  })

  it('a kind never measured goes alone at its first rows (64, 4 cell rows for the medians), whatever the room', () => {
    const warps = { warpRows: FAST.warpRows!, warpColumns: FAST.warpColumns! }
    const s = nextSubmit(fronts, warps, { unit: 0, y0: 0 }, 30, wholes(warps))
    expect(s.bands.map((b) => b.unit)).toEqual([0, 1, 2, 3])
    const light = nextSubmit(fronts, { warpRows: FAST.warpRows! }, s.next, 30, wholes(warps))
    expect(light.bands).toEqual([{ unit: 4, y0: 0, rows: 64, est: Infinity }])
    const { cellMedians: _, ...noCells } = FAST
    const cells = nextSubmit(fronts, { ...FAST, cellMedians: 0 }, { unit: 5, y0: 0 }, 30, wholes(noCells))
    expect(cells.bands).toEqual([{ unit: 5, y0: 0, rows: 4, est: Infinity }])
    // (the review of 44821cc) and so does a kind with an ms a row but no unit read whole: its band as the rows cut it
    const rest = nextSubmit(fronts, { ...FAST }, { unit: 4, y0: 64 }, 30, wholes(warps))
    expect(rest.bands).toEqual([{ unit: 4, y0: 64, rows: H - 64, est: Infinity }])
  })

  it('on Chrome\'s clock of steps a unit is a step a band more than it reads, of its fewest bands, and a lone band that cannot say on which side of 1 ms its unit lies tells nothing', () => {
    // the 5090's warp of 0.2 ms: its first 64 rows (0.012 ms) read one step of 0.065536 ms, the rest (0.188) 3 steps
    const step = 0.065536
    const p = packerFor()
    const one: Unit[] = [{ kind: 'warpRows', rows: H }]
    const first = { unit: 0, y0: 0, rows: 64, est: Infinity }, rest = { unit: 0, y0: 64, rows: H - 64, est: Infinity }
    const read = wholeOf(p.units)
    read(one, [first], [step])
    expect(p.units).toEqual({})
    // 1080 x one step / 64 rows is 1.1 ms, and the band may have taken 0: as a unit, from 0 to 2.2 ms
    tell(p, one, [first], [step], step, Infinity)
    read(one, [rest], [3 * step])
    tell(p, one, [rest], [3 * step], 3 * step, Infinity)
    // the unit at most 1 + 3 steps and a step each band: 0.39 ms; the rest band as its unit at most 4 steps: 0.28 ms
    expect(p.units.warpRows!.per * H).toBeCloseTo(4 * step + 2 * STEP, 9)
    expect(p.units.warpRows!.bands).toBe(2)
    for (let i = 0; i < 2; i++) tell(p, one, [rest], [3 * step], 3 * step, Infinity)
    // three lone units told, each 0.28 ms: before the review, the first band told 1.1 ms (slow) and with one more such
    // the packing stopped for good
    expect(p.room()).toBeCloseTo(2 * (3 * step + STEP) * H / (H - 64), 9)
    // a unit read in one band of 3 steps: 4 steps, and only units of one band count from then on
    const next = wholeOf(p.units)
    next(one, [{ unit: 0, y0: 0, rows: H, est: 0 }], [3 * step])
    expect(p.units.warpRows).toEqual({ per: (3 * step + STEP) / H, bands: 1 })
    next(one, [first, rest], [0, 3 * step])
    expect(p.units.warpRows).toEqual({ per: (3 * step + STEP) / H, bands: 1 })
    // the integrated GPU's band: 64 rows of a 40 ms unit, its least 39 ms, slow
    const q = packerFor()
    for (let i = 0; i < 3; i++) tell(q, one, [first], [2.37], 2.37, Infinity)
    expect(q.packs()).toBe(false)
  })

  it('retries an isolated lighting pass after 32 fast full readings across calls', () => {
    const p = packerFor()
    const units = [{ kind: 'lightDiff', rows: H }, { kind: 'warpRows', rows: H }]
    const one = { unit: 0, y0: 0, rows: H, est: Infinity }
    const observe = (ms: number) => wholeOf(p.units)(units, [one], [ms])
    const next = () => nextSubmit(units, FAST, { unit: 0, y0: 0 }, 3, p.units).bands.length
    p.units.warpRows = { per: FAST.warpRows!, bands: 1 }
    const slow = 15 * 0.065536
    observe(slow)
    for (let i = 0; i < 31; i++) observe(0.131072)
    expect(next()).toBe(1)
    observe(0.131072)
    expect(next()).toBe(2)
    expect(p.units.lightDiff!.per * H).toBeCloseTo((slow + STEP) / 2)
    observe(slow)
    expect(next()).toBe(1)
  })

  it.for(['slow', 'split', 'packed', 'wall'])('does not recover across a %s reading', (kind) => {
    const p = packerFor()
    const units = [{ kind: 'lightDiff', rows: H }, { kind: 'warpRows', rows: H }]
    const one = { unit: 0, y0: 0, rows: H, est: Infinity }
    const read = wholeOf(p.units)
    read(units, [one], [2])
    for (let i = 0; i < 31; i++) read(units, [one], [0])
    if (kind === 'slow') read(units, [one], [0.25 - STEP + 0.001])
    if (kind === 'split') {
      read(units, [{ ...one, rows: 64 }], [0])
      read(units, [{ ...one, rows: H - 64, y0: 64 }], [0])
    }
    if (kind === 'packed') read(units, [one, { ...one, unit: 1 }], [0, 0])
    if (kind === 'wall') read(units, [one], [0], false)
    for (let i = 0; i < 31; i++) read(units, [one], [0])
    expect(p.units.lightDiff!.per * H).toBeCloseTo(2 + STEP)
    read(units, [one], [0])
    expect(p.units.lightDiff!.per * H).toBeCloseTo(1 + STEP / 2)
  })

  it('a band estimated over 1 ms goes alone, and none joins a pack past it', () => {
    const per = { ...FAST, lightDiff: 1.2 / H }
    const s = nextSubmit(fronts, per, { unit: 0, y0: 0 }, 30, wholes(per))
    expect(s.bands.map((b) => b.unit)).toEqual([0, 1, 2, 3])
    const alone = nextSubmit(fronts, per, s.next, 30, wholes(per))
    expect(alone.bands.map((b) => b.unit)).toEqual([4])
    expect(nextSubmit(fronts, per, alone.next, 30, wholes(per)).bands[0]!.unit).toBe(5)
  })

  it('every submit within the aim, never over CAP bands, the units covered in order', () => {
    const p = warm()
    // scans of 0.003 ms estimated a step over: 0.069 ms, 256 of them 17.7 ms
    const many: Unit[] = Array.from({ length: 600 }, () => ({ kind: 'scan', rows: 1 }))
    const perRow = { ...FAST }
    const { submits } = drive([...noise, ...fronts, ...many], perRow, p, msOf(FAST))
    expect(Math.max(...submits.map((s) => s.bands.length))).toBe(CAP)
    expect(Math.max(...submits.map((s) => s.sum))).toBeLessThanOrEqual(30)
    expect(flat(submits)).toEqual(today([...noise, ...fronts, ...many], { ...FAST }, () => 0))
    // units of 0.9 ms: packs of 30 ms at most
    const heavy: Unit[] = Array.from({ length: 100 }, () => ({ kind: 'heavy', rows: H }))
    const big = drive(heavy, { heavy: 0.9 / H }, p, (u, b) => b.rows * 0.9 / H).submits
    // the first alone (its kind has no unit read whole), then 0.966 ms each a step over
    expect(big.map((x) => x.bands.length)).toEqual([1, 31, 31, 31, 6])
    expect(Math.max(...big.slice(1).map((s) => s.sum))).toBeLessThanOrEqual(30)
    // the 5090's noise: one submit
    expect(drive(noise, perRow, p, msOf(FAST)).submits.length).toBe(1)
  })

  it('a cold fast card: three lone units, then packs from twice their median, growing from packs that kept to it', () => {
    const p = packerFor()
    const { submits, rooms } = drive(noise, {}, p, msOf(FAST))
    // a first band of 64 rows tells nothing (as a unit, 1.3 ms at most and 0 at least); the rest of each of the three
    // kinds' units does, a step over: 0.207 + 0.066, 0.166 + 0.066, 0.124 + 0.066 ms on 1,016 rows
    expect(rooms.slice(0, 6)).toEqual([0, 0, 0, 0, 0, 0])
    // twice the median as 1,080 rows
    expect(rooms[6]).toBeCloseTo(2 * (0.16 * 1.1 * 1016 / 1080 + STEP) * 1080 / 1016, 9)
    submits.forEach((s, k) => { if (s.bands.length > 1) expect(s.sum).toBeLessThanOrEqual(rooms[k]!) })
    expect(rooms.at(-1)).toBeGreaterThan(2)
    expect(submits.length).toBe(14)
    // carried to the next calls: the fronts' kinds never measured go alone, and once grown a call is one submit
    expect(drive(fronts, {}, p, msOf(FAST)).submits.length).toBeGreaterThan(1)
    const q = warm()
    expect(drive(fronts, { ...FAST }, q, msOf(FAST)).submits.length).toBe(1)
  })

  it('a pack that ran over its estimate does not grow the next', () => {
    const p = packerFor()
    const ran = drive(noise, {}, p, msOf(FAST), 10)
    const packs = ran.submits.flatMap((s, k) => (s.bands.length > 1 ? [k] : []))
    expect(packs.length).toBeGreaterThan(5)
    // every pack ran 10 times its bands: the room grows once (a pack of a difference and a scan, 0.12 ms run as 1.2:
    // within 1.5 times its 0.33 estimated and the 1 ms of leeway) and stays there (it reached 3.7 ms when they kept)
    expect(Math.max(...packs.map((k) => ran.rooms[k]!))).toBeLessThanOrEqual(0.7)
    expect(ran.submits.length).toBe(19)
  })

  it.for([true, false])('names the call\'s last submit only, which the reads may ride in, packing %s', (packs) => {
    const s = drive([...fronts, ...noise], { ...FAST }, packs ? warm() : undefined, msOf(FAST)).submits
    expect(s.map((x) => x.last)).toEqual(s.map((_, k) => k === s.length - 1))
  })
})
