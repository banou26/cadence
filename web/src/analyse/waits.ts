/** The stages the tab has not built yet, as waits (analysis1 spec 4.1 and slice 1): what each is estimated to cost on
 * the 5090, ms a source frame of the shots it runs on. The analyst spends them on its own thread, and the oracle gives
 * what they would decide. THE ONE TABLE of them: a measure scales any stage by `scaled` (the linking at four times its
 * estimate: `scaled({ link: 4 })`), and nothing else holds a cost of an unbuilt stage. */

export type Stage = 'cuts' | 'link' | 'attempt'

/** cuts: the small frame and the cut scan, every frame read; link: the linking, the order and tau, every shot the
 * scout sends on; attempt: the moved attempt's gate, every shot the reference attempted (its second read of the shot
 * is real, not a wait). */
export const WAITS: Record<Stage, number> = { cuts: 0.3, link: 13.5, attempt: 10 }

export type Waits = Record<Stage, number>

/** The table with each stage named in `by` multiplied by its factor. */
export const scaled = (by: Partial<Record<Stage, number>> = {}): Waits => ({
  cuts: WAITS.cuts * (by.cuts ?? 1),
  link: WAITS.link * (by.link ?? 1),
  attempt: WAITS.attempt * (by.attempt ?? 1),
})
