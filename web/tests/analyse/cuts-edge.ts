import type { Shift } from '../../src/analyse/cuts.ts'

/** A pair whose peaks part from the reference's (harness/cuts.ts `peaksOff`): the card's peaks, the reference's, and
 * both lists of tops, the card's first. */
export type PeaksOff = { n: number, mine: Shift[], ref: Shift[], tops: [Shift[], Shift[]] }

// Class 2's one named pair whose peaks may part from the reference's: lh-8600 610. Why it is named, its numbers, and
// what would make the name wrong: web/NOTES.md, "The cut finder's one named pair: lh-8600 610, 20 December 2026". Its
// third peak (-27, 27) stands over the fourth local maximum (-19, -60), which lies past FAR, by 2,823 ulps in the
// reference's surface; the pinned root (fft.wgsl crossCols) puts the fourth over the third by 118 ulps, so the card
// offers two peaks where the reference offers three. Every number and the cut of the pair stay the reference's (held
// by the test). Only this pair, and only this loss (these peaks, and tops that are these peaks), is let through.
export const EDGE: Record<string, { n: number, mine: Shift[], ref: Shift[] }[]> = {
  'lh-8600': [{ n: 610, mine: [[0, 0], [20, 31]], ref: [[0, 0], [20, 31], [-27, 27]] }],
}

/** Whether the pair of `range` is the named pair with exactly its named loss. */
export const onEdge = (range: string, p: PeaksOff) =>
  (EDGE[range] ?? []).some((e) => e.n === p.n && JSON.stringify([p.mine, p.ref, p.tops]) === JSON.stringify([e.mine, e.ref, [e.mine, e.ref]]))
