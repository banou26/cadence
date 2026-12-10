import type { Band, Packer, Unit } from '../../src/gate/submits.ts'

import { describe, expect, it } from 'vite-plus/test'

import { H } from '../../src/host.ts'
import { CAP, learn, nextSubmit, packerFor, tell } from '../../src/gate/submits.ts'

// (speed-ev) The evidence's submits planned with no card (src/gate/submits.ts): each rule at its edge, and the plan of
// a card that may not pack the one 4daadee's loop gave, band for band.

/** a shot's noise as the evidence lays it out: eight pairs of a warp's two units, the difference and the scan */
const noise: Unit[] = Array.from({ length: 8 }, () => [{ kind: 'warpRows', rows: H }, { kind: 'warpColumns', rows: H }, { kind: 'noiseDiff', rows: H }, { kind: 'scan', rows: 1 }]).flat()
/** a track's fronts' first call: six neighbours' two warps, the lighting's difference and its cells */
const fronts: Unit[] = Array.from({ length: 6 }, () => [{ kind: 'warpRows', rows: H }, { kind: 'warpColumns', rows: H }, { kind: 'warpRows', rows: H }, { kind: 'warpColumns', rows: H }, { kind: 'lightDiff', rows: H }, { kind: 'cellMedians', rows: 27 }]).flat()
// ms a row: the 5090's units take 0.1 to 0.3 ms, the integrated GPU's 10 to 40
const FAST: Record<string, number> = { warpRows: 0.2 / H, warpColumns: 0.16 / H, noiseDiff: 0.12 / H, scan: 0.003, lightDiff: 0.25 / H, cellMedians: 0.15 / 27 }
const SLOW = Object.fromEntries(Object.entries(FAST).map(([k, v]) => [k, 150 * v]))
// a band's ms on the card, a little more for some rows: the slowest ms a row rises inside a unit
const msOf = (per: Record<string, number>) => (units: Unit[], b: Band) => b.rows * per[units[b.unit]!.kind]! * (1 + (b.y0 % 7) / 10)

/** The submits of one call: `packer` undefined is a card without timestamps; a pack runs `over` times its bands. */
const drive = (units: Unit[], perRow: Record<string, number>, packer: Packer | undefined, ms: (u: Unit[], b: Band) => number, over = 1) => {
  const out: ReturnType<typeof nextSubmit>[] = []
  const rooms: number[] = []
  let at = { unit: 0, y0: 0 }
  while (at.unit < units.length) {
    const room = packer ? packer.room() : 0
    const s = nextSubmit(units, perRow, at, room)
    const each = s.bands.map((b) => ms(units, b))
    learn(perRow, units, s.bands, each)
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
  it('a card that may not pack is given 4daadee\'s plan: no timestamps, a slow card, cold or carried', () => {
    for (const units of [noise, fronts, [...fronts, ...noise]]) {
      for (const per of [FAST, SLOW]) {
        const ms = msOf(per)
        const want = today(units, {}, ms)
        // no timestamps: no room
        const a = drive(units, {}, undefined, ms)
        expect(a.submits.every((s) => s.bands.length === 1 && !s.ride)).toBe(true)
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
          expect(c.submits.every((s) => s.bands.length === 1 && !s.ride)).toBe(true)
          expect(flat(c.submits)).toEqual(wantWarm)
        }
      }
    }
  })

  it('a kind never measured goes alone at its first rows (64, 4 cell rows for the medians), whatever the room', () => {
    const s = nextSubmit(fronts, { warpRows: FAST.warpRows!, warpColumns: FAST.warpColumns! }, { unit: 0, y0: 0 }, 30)
    expect(s.bands.map((b) => b.unit)).toEqual([0, 1, 2, 3])
    const light = nextSubmit(fronts, { warpRows: FAST.warpRows! }, s.next, 30)
    expect(light.bands).toEqual([{ unit: 4, y0: 0, rows: 64, est: Infinity }])
    const cells = nextSubmit(fronts, { ...FAST, cellMedians: 0 }, { unit: 5, y0: 0 }, 30)
    expect(cells.bands).toEqual([{ unit: 5, y0: 0, rows: 4, est: Infinity }])
  })

  it('a band estimated over 1 ms goes alone, and none joins a pack past it', () => {
    const per = { ...FAST, lightDiff: 1.2 / H }
    const s = nextSubmit(fronts, per, { unit: 0, y0: 0 }, 30)
    expect(s.bands.map((b) => b.unit)).toEqual([0, 1, 2, 3])
    const alone = nextSubmit(fronts, per, s.next, 30)
    expect(alone.bands.map((b) => b.unit)).toEqual([4])
    expect(nextSubmit(fronts, per, alone.next, 30).bands[0]!.unit).toBe(5)
  })

  it('every submit within the aim, never over CAP bands, the units covered in order', () => {
    const p = warm()
    const many: Unit[] = Array.from({ length: 300 }, () => ({ kind: 'scan', rows: 1 }))
    const perRow = { ...FAST }
    const { submits } = drive([...noise, ...fronts, ...many], perRow, p, msOf(FAST))
    expect(Math.max(...submits.map((s) => s.bands.length))).toBe(CAP)
    expect(Math.max(...submits.map((s) => s.sum))).toBeLessThanOrEqual(30)
    expect(flat(submits)).toEqual(today([...noise, ...fronts, ...many], { ...FAST }, () => 0))
    // units of 0.9 ms: packs of 30 ms at most
    const heavy: Unit[] = Array.from({ length: 100 }, () => ({ kind: 'heavy', rows: H }))
    const big = drive(heavy, { heavy: 0.9 / H }, p, (u, b) => b.rows * 0.9 / H).submits
    expect(big.length).toBe(4)
    expect(Math.max(...big.map((s) => s.sum))).toBeLessThanOrEqual(30)
    // the 5090's noise: one submit
    expect(drive(noise, perRow, p, msOf(FAST)).submits.length).toBe(1)
  })

  it('a cold fast card: three lone units, then packs from twice their median, growing from packs that kept to it', () => {
    const p = packerFor()
    const { submits, rooms } = drive(noise, {}, p, msOf(FAST))
    expect(rooms.slice(0, 3)).toEqual([0, 0, 0])
    // twice the median of 0.2, 0.2 and 0.16 ms (the first bands' units, whole)
    expect(rooms[3]).toBeCloseTo(0.4, 2)
    submits.forEach((s, k) => { if (s.bands.length > 1) expect(s.sum).toBeLessThanOrEqual(rooms[k]!) })
    expect(rooms.at(-1)).toBeGreaterThan(2)
    expect(submits.length).toBe(12)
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
    // every pack ran 10 times its bands: the room stays at twice the lone units' median (it reached 2 ms when they kept)
    expect(Math.max(...packs.map((k) => ran.rooms[k]!))).toBeLessThanOrEqual(0.4)
    expect(ran.submits.length).toBe(19)
  })

  it('the reads ride in the call\'s last submit only, and only where it may pack', () => {
    const p = warm()
    const s = drive([...fronts, ...noise], { ...FAST }, p, msOf(FAST)).submits
    expect(s.map((x) => x.ride)).toEqual(s.map((_, k) => k === s.length - 1))
    expect(drive(noise, { ...FAST }, undefined, msOf(FAST)).submits.some((x) => x.ride)).toBe(false)
  })
})
