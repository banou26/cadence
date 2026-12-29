/** (speed-ev) Which bands of the order's evidence ride in one submit (src/gate/evidence.ts `execute`), with no card: the
 * units of one call and each kind's measured ms a row in, the next submit out. Measured on 11 Dec 2026 (Log Horizon
 * whole, 2 cores): an awaited submit costs 2.5 to 2.7 ms alone and 3.7 to 5.9 in play whatever it holds, and a shot with
 * shares awaited about 30 + 110 T of them (T the other tracks), one a band of 0.1 to 0.3 ms on the 5090. The rules:
 * 1. A band is cut as before: the rows of AIM ms at its kind's slowest ms a row seen; FIRST rows (4 cell rows for the
 *    medians) while its kind has no measure; a scan whole.
 * 2. A band is estimated by its kind's slowest whole unit on the card's clock (`Packer.units`), each band of it read as
 *    under one step more than it reads: Chrome gives the clock in steps of 0.065536 ms (src/pace.ts), and a first band
 *    of 64 rows on the 5090 (about 0.012 ms) reads 0 or one step, which as a unit's ms a row put every 1080-row unit
 *    at 1.1 ms. Only the units read in the fewest bands count (each band adds a step of doubt: the cold unit's 64 rows
 *    and the rest would hold a 0.2 ms unit at 0.4 to 0.7 for good). A band of a kind with no unit read whole goes
 *    alone, and so does a band estimated over 1 ms (PACK_UNIT, as the alignments' units: the integrated GPU's).
 *    A run of 32 isolated, full passes at or below a quarter of that limit can halve a high estimate.
 * 3. Bands ride together, in their order, while their estimates sum within the packer's room, never over AIM: 0 until
 *    three lone units read, then twice their median, growing only from packs that kept to their estimates (packerOf).
 *    A lone band is told to the packer as its unit's ms only when its reading, give or take a step, says on which side
 *    of PACK_UNIT the unit lies.
 * 4. A card without timestamps, or whose lone units read over 1 ms (two, and a quarter of them), has no room: one band
 *    a submit. The first waits for each band's work, its measure, and has the reads in a submit of their own.
 * 5. With timestamps the submits that follow share a wait, packs and lone bands alike, while what the last ones took of
 *    their estimates says that they fit SERIES_MS (src/link/measure.ts `flightOf`). A wait is one map: the stamps, and at
 *    the call's end the reads after them. A submit holds CAP bands at most (the query set's 2 x CAP stamps): the rest
 *    go in the next. */

import { flightOf, PACK_UNIT, packerOf } from '../link/measure.ts'
import { STEP } from '../pace.ts'

/** ms a submit aims at (the integrated GPU's 100 ms rule, with room) */
export const AIM = 30
/** a band's rows while its kind has no measure */
export const FIRST = 64
/** bands a submit holds at most: its passes' stamps in one query set of 2 x CAP (4 KB resolved) */
export const CAP = 256

/** A kind's whole unit on the card's clock (rule 2): the most ms a row it can have taken, and in how many bands it was
 * read. */
export type Whole = { per: number, bands: number, quick?: number }
/** The evidence's packer, under AIM, and `units`: each kind's slowest whole unit read on the card's clock (rule 2), and
 * `flight`, the submits that share a wait (rule 5). The shadow keeps one for its life, as it keeps `perRow`. */
export const packerFor = () => ({ ...packerOf(AIM), units: {} as Record<string, Whole>, flight: flightOf() })
export type Packer = ReturnType<typeof packerFor>
/** A unit of card work: its kind and its rows (cell rows for the medians). */
export type Unit = { kind: string, rows: number }
/** Rows [y0, y0 + rows) of unit `unit`, estimated at `est` ms (Infinity: its kind has no measure). */
export type Band = { unit: number, y0: number, rows: number, est: number }
export type At = { unit: number, y0: number }

/** A band's rows from row y0 of `u`, by its kind's slowest ms a row seen (rule 1). */
export const spanOf = (u: Unit, y0: number, per: number | undefined) =>
  Math.min(u.rows - y0, u.kind === 'scan' ? u.rows : Math.max(1, per ? Math.floor(AIM / per) : Math.min(u.kind === 'cellMedians' ? 4 : FIRST, u.rows)))

/** The next submit from `at`: its bands, their estimated ms (by `whole`, each kind's slowest unit, rule 2), where the
 * next starts, and whether it is the call's last. `room` 0 gives one band, as 4daadee. */
export const nextSubmit = (units: Unit[], perRow: Record<string, number>, at: At, room: number, whole: Record<string, Whole> = {}) => {
  const bands: Band[] = []
  let { unit, y0 } = at
  let sum = 0
  // Apply packOf's first-band and ordered-sum rules as we cut the rows. The first rejected band stays at the cursor.
  do {
    const u = units[unit]!, per = whole[u.kind]?.per
    const rows = spanOf(u, y0, perRow[u.kind])
    const est = per ? rows * per : Infinity
    if (bands.length && !(est <= PACK_UNIT && sum + est <= room)) break
    sum = bands.length ? sum + est : est
    bands.push({ unit, y0, rows, est })
    y0 += rows
    if (y0 >= u.rows) { unit++; y0 = 0 }
    if (est > PACK_UNIT || !Number.isFinite(sum)) break
  } while (unit < units.length && bands.length < CAP)
  return { bands, n: bands.length, sum, next: { unit, y0 }, last: unit >= units.length }
}

/** Each band's ms a row learnt: its kind's slowest seen (a cheap band must not grow the next one past the aim). */
export const learn = (perRow: Record<string, number>, units: Unit[], bands: Band[], ms: number[]) => {
  bands.forEach((b, i) => { const k = units[b.unit]!.kind; perRow[k] = Math.max(perRow[k] ?? 0, ms[i]! / b.rows) })
}

/** A call's units read on the card's clock into `whole` (rule 2): a unit's bands, each its reading and a step (a reading
 * of k steps is a time under k + 1, src/pace.ts `timeOf`), over its rows, once its last band is read; a kind keeps its
 * slowest of those read in the fewest bands. Made for each call, fed in the order its bands run. */
export const wholeOf = (whole: Record<string, Whole>) => {
  let sum = 0, n = 0
  return (units: Unit[], bands: Band[], ms: number[], timed = true) => bands.forEach((b, i) => {
    if (b.y0 === 0) { sum = 0; n = 0 }
    sum += ms[i]! + STEP
    n++
    const u = units[b.unit]!
    const known = whole[u.kind]
    // One expensive reading can force every later pass of this kind to run alone.
    // Only an isolated full unit on the GPU clock can show that it is cheap again.
    if (known && known.per * u.rows > PACK_UNIT && timed && bands.length === 1 &&
      b.rows === u.rows && sum <= PACK_UNIT / 4) {
      known.quick = (known.quick ?? 0) + 1
      if (known.quick === 32) {
        known.per /= 2
        known.quick = 0
      }
    } else if (known?.quick) known.quick = 0
    if (b.y0 + b.rows < u.rows) return
    if (!known || n < known.bands) whole[u.kind] = { per: sum / u.rows, bands: n }
    else if (n === known.bands) known.per = Math.max(known.per, sum / u.rows)
  })
}

/** What a submit measured on the card's clock, told to the packer: a pack as its own ms (its first pass's start to its
 * last's end) against its estimate; a lone band as its whole unit's ms (its ms a row times the unit's rows: a first band
 * of 64 rows of the integrated GPU's 40 ms unit reads 40, not 2.4), and only when that says on which side of PACK_UNIT
 * the unit lies give or take a step: under it, the most it can be; over it, the least. A band of 64 rows on the 5090
 * reads 0 or one step, a unit of 0 to 2.2 ms: it tells nothing, where as 1.1 ms it stopped the packing for good. */
export const tell = (packer: Packer, units: Unit[], bands: Band[], ms: number[], whole: number, sum: number) => {
  if (bands.length > 1) return packer.seen(bands.length, whole, false, sum)
  const scale = units[bands[0]!.unit]!.rows / bands[0]!.rows
  const most = (ms[0]! + STEP) * scale, least = Math.max(0, ms[0]! - STEP) * scale
  if (most <= PACK_UNIT) packer.seen(1, most, true)
  else if (least > PACK_UNIT) packer.seen(1, least, true)
}
