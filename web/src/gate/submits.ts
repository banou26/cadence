/** (speed-ev) Which bands of the order's evidence ride in one submit (src/gate/evidence.ts `execute`), with no card: the
 * units of one call and each kind's measured ms a row in, the next submit out. Measured on 11 Dec 2026 (Log Horizon
 * whole, 2 cores): an awaited submit costs 2.5 to 2.7 ms alone and 3.7 to 5.9 in play whatever it holds, and a shot with
 * shares awaited about 30 + 110 T of them (T the other tracks), one a band of 0.1 to 0.3 ms on the 5090. The rules:
 * 1. A band is cut as before: the rows of AIM ms at its kind's slowest ms a row seen; FIRST rows (4 cell rows for the
 *    medians) while its kind has no measure; a scan whole.
 * 2. A band of a kind never measured goes alone, and so does a band estimated over 1 ms (PACK_UNIT, as the alignments'
 *    units: the integrated GPU's).
 * 3. Bands ride together, in their order, while their estimates sum within the packer's room, never over AIM: 0 until
 *    three lone units read, then twice their median, growing only from packs that kept to their estimates (packerOf).
 * 4. A card without timestamps, or whose lone units read over 1 ms (two, and a quarter of them), has no room: one band
 *    a submit and the reads in a submit of their own, the calls of 4daadee.
 * 5. With room, every submit is read by one map (its stamps, and in the call's last submit the reads after them), and
 *    holds CAP bands at most (the query set's 2 x CAP stamps): the rest go in the next. */

import { packerOf, packOf } from '../link/measure.ts'

/** ms a submit aims at (the integrated GPU's 100 ms rule, with room) */
export const AIM = 30
/** a band's rows while its kind has no measure */
export const FIRST = 64
/** bands a submit holds at most: its passes' stamps in one query set of 2 x CAP (4 KB resolved) */
export const CAP = 256

export type Packer = ReturnType<typeof packerOf>
/** The evidence's packer, under AIM: the shadow keeps one for its life, as it keeps `perRow`. */
export const packerFor = () => packerOf(AIM)
/** A unit of card work: its kind and its rows (cell rows for the medians). */
export type Unit = { kind: string, rows: number }
/** Rows [y0, y0 + rows) of unit `unit`, estimated at `est` ms (Infinity: its kind has no measure). */
export type Band = { unit: number, y0: number, rows: number, est: number }
export type At = { unit: number, y0: number }

/** A band's rows from row y0 of `u`, by its kind's slowest ms a row seen (rule 1). */
export const spanOf = (u: Unit, y0: number, per: number | undefined) =>
  Math.min(u.rows - y0, u.kind === 'scan' ? u.rows : Math.max(1, per ? Math.floor(AIM / per) : Math.min(u.kind === 'cellMedians' ? 4 : FIRST, u.rows)))

/** The next submit from `at`: its bands, their estimated ms, where the next starts, and whether the call's reads ride in
 * it (its last, with room). `room` 0 gives one band, as 4daadee. */
export const nextSubmit = (units: Unit[], perRow: Record<string, number>, at: At, room: number) => {
  const bands: Band[] = []
  let { unit, y0 } = at
  while (unit < units.length && bands.length < CAP) {
    const u = units[unit]!, per = perRow[u.kind]
    const rows = spanOf(u, y0, per)
    bands.push({ unit, y0, rows, est: per ? rows * per : Infinity })
    y0 += rows
    if (y0 >= u.rows) { unit++; y0 = 0 }
  }
  const { n, sum } = packOf((i) => bands[i]!.est, 0, bands.length, room)
  const end = n < bands.length ? bands[n]! : { unit, y0 }
  const last = end.unit >= units.length
  return { bands: bands.slice(0, n), sum, next: { unit: end.unit, y0: end.y0 }, last, ride: last && room > 0 }
}

/** Each band's ms a row learnt: its kind's slowest seen (a cheap band must not grow the next one past the aim). */
export const learn = (perRow: Record<string, number>, units: Unit[], bands: Band[], ms: number[]) => {
  bands.forEach((b, i) => { const k = units[b.unit]!.kind; perRow[k] = Math.max(perRow[k] ?? 0, ms[i]! / b.rows) })
}

/** What a submit measured on the card's clock, told to the packer: a lone band as its whole unit's ms (its ms a row
 * times the unit's rows: a first band of 64 rows of the integrated GPU's 40 ms unit reads 40, not 2.4), a pack as its
 * own ms (its first pass's start to its last's end) against its estimate. */
export const tell = (packer: Packer, units: Unit[], bands: Band[], ms: number[], whole: number, sum: number) => {
  if (bands.length === 1) packer.seen(1, (ms[0]! / bands[0]!.rows) * units[bands[0]!.unit]!.rows, true)
  else packer.seen(bands.length, whole, false, sum)
}
