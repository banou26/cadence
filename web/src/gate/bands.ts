/** The bands of the tab's own frames (tabgate1 design 4.4, 2.2 (2)): the tab's numbers are not the reference's, so
 * near a bound the tab refuses. A band is the largest |tab - reference| of a score measured on the same shots (step 9),
 * so the reference's value lies within it of the tab's, and the tab refuses wherever the reference's value COULD cross:
 * a strict bound `v > B` is refused at `v > B - band`, `v >= B` at `v >= B - band`, `v < B` at `v < B + band`. Every
 * band is 0 by default and on the reference's frames, where the rules are the reference's to the bit. A refusal only a
 * band makes says so (`within <band> of <bound>: <the reference's words of the tab's value>`), so it is never taken for
 * the reference's; where the tab's own value crosses the bound, the words are the reference's alone, unless a stop
 * inside a patch band cut the rows short (then the band's words, `banded`). */

import type { Order } from './order.ts'
import type { PatchKey, Row, Rules, Scores } from './moved.ts'

import { IDENTITY } from '../host.ts'
import { DRAGGED, draggedSays, gainOf, gainSays, changesOf, JUDGED, PATCHES, patchOf, problemOf, pyFixed, pyPercent, WHOLE, wholeSays } from './moved.ts'
import { SLOW } from './order.ts'

/** One band a score of the gate, by the reference's key; `judged` is the count's, the rest their score's. */
export type GateBands = Partial<Record<PatchKey | 'dragged' | 'judged' | 'made up' | 'moved', number>>
/** The order's three: the share held apart (under the caller's limit gives 'moved'), the fastest track's speed (px a frame,
 * against SLOW) and the lead's support (against IDENTITY). */
export type OrderBands = { share?: number, slow?: number, support?: number }
type Motion = { fastest: number, support: number, share: number }

/** Extra live attempts still need a fast, well-supported lead. Keep and a custom percentage replace
 * the independent motion bound, including its margin. The colour and output checks follow. */
export const extraAttempt = (v: Motion, bands: OrderBands, limit?: number) =>
  limit !== undefined && v.fastest >= SLOW + (bands.slow ?? 0) && v.support >= IDENTITY + (bands.support ?? 0) &&
  v.share >= IDENTITY - (bands.share ?? 0) && Math.fround(v.share) <= Math.fround(limit)

/** A share band as a percent (its digits as they are), a count or px band as it is. */
const share = (band: number) => `${+(band * 100).toPrecision(6)}%`
const within = (band: string, bound: string, words: string) => `within ${band} of ${bound}: ${words}`

const patchBand = (made: Row | Scores, bands: GateBands) => {
  for (const p of PATCHES) {
    const band = bands[p.key] ?? 0
    if (made[p.key] > p.bound - band) return within(`${band}`, `${p.bound}`, p.says(made[p.key]))
  }
  return undefined
}

/** The tab's rules with `bands`: the reference's first (its words), then each bound widened by its band in the same
 * order (the tab's words). The stop fires at a row inside a patch band too: such an attempt is refused anyway. A patch
 * inside its band is told before the reference's dragged, WHOLE and nothing to gain: a score's patch is a row's maximum
 * or running value, so it means the stop fired at such a row, and the rows it cut short are not the attempt's (their
 * means and sums can cross where the whole attempt's do not), so only the band refuses. */
export const banded = (bands: GateBands = {}): Rules => ({
  stop: (row) => patchOf(row) ?? patchBand(row, bands),
  end: (s, rows) => {
    const own = patchOf(s) ?? patchBand(s, bands) ?? problemOf(s) ?? gainOf(s, rows)
    if (own !== undefined) return own
    const bj = bands.judged ?? 0, bd = bands.dragged ?? 0
    if (s.judged >= JUDGED - bj && s.dragged > DRAGGED - bd) {
      return within(share(bd), `${pyPercent(DRAGGED, 0)} (judged within ${bj} of ${JUDGED})`, draggedSays(s.dragged))
    }
    const bw = bands['made up'] ?? 0
    if (s['made up'] > WHOLE - bw) return within(share(bw), pyPercent(WHOLE, 1), wholeSays(s['made up']))
    const bm = bands.moved ?? 0
    if (rows && changesOf(s, rows) < IDENTITY + bm) return within(share(bm), pyPercent(IDENTITY, 1), gainSays(changesOf(s, rows)))
    return undefined
  },
})

/** The order's three bounds with their bands, on an order of the tab's own frames (`orderOf`): a 'moved' order becomes
 * 'repeat' where the fastest track lies under SLOW + band, the lead's support under IDENTITY + band, or the share at
 * or over its `limit` - band, in cli._order's order and words (the share's are the order's own reason). Any other order
 * is kept. The shadow (src/analyse/shadow.ts) calls it after `orderOf`, before the gate, with Auto's margins
 * (ORDER_BANDS, 0 since 19 Dec 2026) or a caller's own. */
export const orderBanded = (o: Order, v: Motion, bands: OrderBands = {}, limit = IDENTITY): Order => {
  if (o.order[0] !== 'moved') return o
  const slow = bands.slow ?? 0, support = bands.support ?? 0, apart = bands.share ?? 0
  const refuse = (reason: string): Order => ({ order: ['repeat'], reason })
  if (v.fastest < SLOW + slow) {
    return refuse(within(`${slow} px a frame`, `${SLOW}`, `nothing moves faster than ${pyFixed(v.fastest, 2)} px a frame, under ${SLOW}: nothing to gain (under a quarter of a pixel between two outputs)`))
  }
  if (v.support < IDENTITY + support) {
    return refuse(within(share(support), pyPercent(IDENTITY, 1), `no moving track carries ${pyPercent(IDENTITY, 1)} of the frame (at most ${pyPercent(v.support, 2)})`))
  }
  if (v.share >= limit - apart) return refuse(within(share(apart), pyPercent(limit, 1), o.reason))
  return o
}
