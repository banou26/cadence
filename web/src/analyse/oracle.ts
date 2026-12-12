/** The oracle of slice 1 (analysis1 spec 7), cut down by wire1 to what it still stands for: in place of the stages the
 * tab has not built, the reference's record of the episode gives, after the scout, the verdict and tracks of a shot by
 * its two bounds (the tab finds its cuts itself: a shot whose bounds are not both the reference's gets none). Its version 2 form
 * (tools/oracle.ts) holds each shot's `why`, the stage that ended it in the reference: whether the reference reached a
 * moved attempt decides whether the analyst spends that attempt's wait and reads the shot a second time. */

import type { Shot } from '../record/index.ts'

/** The stages a shot reaches in the reference, by its `why`: `attempt` when the reference ran a moved attempt on it
 * ('moved' kept it, 'refused: ...' the gate's reason), `link` when its candidates sent it on to the linking. */
export const reached = (why: string | undefined) => ({
  link: why !== undefined && !['short', 'long', 'still', 'stopped'].includes(why),
  attempt: why === 'moved' || (why?.startsWith('refused') ?? false),
})

/** The tab's entry for the oracle's shot: the reference's verdict and tracks (a shot it gives to layers is shown at
 * source timing: 'repeat', its why kept), or `unreadable` when the tab's own frame source refused the shot's frames
 * (nothing is ever made from frames that were not had right). */
export const entryOf = (s: Shot, unreadable = false): Shot => {
  const base = { frames: s.frames, first: s.first, outputs: s.outputs }
  if (unreadable) return { ...base, verdict: 'repeat', why: 'unreadable' }
  if (s.verdict === 'moved') return { ...base, verdict: 'moved', ...(s.why !== undefined && { why: s.why }), moved: s.moved! }
  return { ...base, verdict: 'repeat', ...(s.why !== undefined && { why: s.why }), ...(s.tried && { tried: s.tried }) }
}

/** The oracle's shots by their two bounds. */
export const boundsOf = (shots: Shot[]) => {
  const m = new Map(shots.map((s, i) => [`${s.frames[0]} ${s.frames[1]}`, i]))
  return (a: number, b: number) => m.get(`${a} ${b}`)
}

/** What the tab posts for a shot it found, frames [a, b] (wire1): the oracle's entry (its index `i`) when both bounds
 * are the reference's; none when they are not (a cut the tab missed or added: the shot plays at its source's timing,
 * whole), when its first frame is a cut only by construction (`whole` false: the scan began there, the shot before it),
 * or when it is longer than `long` frames (the reference passes it through). `unreadable`: the frame source refused
 * some of its frames. */
export const entryFor = (shots: Shot[], find: (a: number, b: number) => number | undefined, a: number, b: number, whole: boolean, long: number, unreadable = false):
  { why: 'restart' | 'long' | 'differs' } | { why: 'reference', i: number, entry: Shot } => {
  if (!whole) return { why: 'restart' }
  if (b - a + 1 > long) return { why: 'long' }
  const i = find(a, b)
  if (i === undefined) return { why: 'differs' }
  return { why: 'reference', i, entry: entryOf(shots[i]!, unreadable) }
}

/** A shot of a run's shots.json as tools/oracle.ts reads it. */
export type RunShot = { frames: [number, number], mode: string, why: string[] }

/** The reference's words for the stage that ended a shot (cli.choose's first reason, episode's for short and long),
 * the `why` tools/oracle.ts writes. A shot over one moving track is `layers first` by its last words, with layers
 * switched off too (cli.AUTO_LAYERS: the reason prefixed, the shot written as repetition); a refused moved attempt is
 * `refused: ` and its refusal, whatever reason follows it. Throws on words it does not know. */
export const whyOf = (s: RunShot) => {
  const w = s.why[0] ?? ''
  if (w.includes('passed through')) return 'long'
  if (w.includes('no track is followed over fewer than')) return 'short'
  if (w.startsWith('nothing moves: every pair matches')) return 'still'
  if (w.startsWith('no moving track can carry')) return 'stopped'
  if (w.startsWith('no moving track was found')) return 'none'
  if (w.startsWith('no moving track carries')) return 'under'
  if (w.startsWith('nothing moves faster than')) return 'slow'
  if (w.endsWith('over one moving track')) return 'layers first'
  if (w.endsWith('one moving image')) {
    if (s.mode === 'moved') return 'moved'
    const out = s.why.find((x) => x.startsWith('moved ruled out: '))
    if (!out) throw new Error(`a moved attempt with no reason: ${JSON.stringify(s)}`)
    return `refused: ${out.slice('moved ruled out: '.length)}`
  }
  throw new Error(`no stage for ${JSON.stringify(s.why)}`)
}
