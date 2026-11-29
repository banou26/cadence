/** The oracle of slice 1 (analysis1 spec 7): in place of the stages the tab has not built, the reference's record of
 * the episode gives the cut list and, after the scout, each shot's verdict and tracks. Its version 2 form
 * (tools/oracle.ts) holds each shot's `why`, the stage that ended it in the reference: whether the reference reached a
 * moved attempt decides whether the analyst spends that attempt's wait and reads the shot a second time. */

import type { Record, Shot } from '../record/index.ts'

/** The stages a shot reaches in the reference, by its `why`: `attempt` when the reference ran a moved attempt on it
 * ('moved' kept it, 'refused: ...' the gate's reason), `link` when its candidates sent it on to the linking. */
export const reached = (why: string | undefined) => ({
  link: why !== undefined && !['short', 'long', 'still', 'stopped'].includes(why),
  attempt: why === 'moved' || (why?.startsWith('refused') ?? false),
})

/** The cut list: each shot's frames, in order. */
export const cutsOf = (r: Record): [number, number][] => r.shots.map((s) => s.frames)

/** The tab's entry for the oracle's shot: the reference's verdict and tracks (a shot it gives to layers is shown at
 * source timing: 'repeat', its why kept), or `unreadable` when the tab's own frame source refused the shot's frames
 * (nothing is ever made from frames that were not had right). */
export const entryOf = (s: Shot, unreadable = false): Shot => {
  const base = { frames: s.frames, first: s.first, outputs: s.outputs }
  if (unreadable) return { ...base, verdict: 'repeat', why: 'unreadable' }
  if (s.verdict === 'moved') return { ...base, verdict: 'moved', ...(s.why !== undefined && { why: s.why }), moved: s.moved! }
  return { ...base, verdict: 'repeat', ...(s.why !== undefined && { why: s.why }) }
}
