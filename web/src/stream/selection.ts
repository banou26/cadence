import type { Policy } from '../gate/policy.ts'
import type { Held, Shot } from '../record/index.ts'
import type { CadenceMode } from './messages.ts'

import { limitText, pyPercent } from '../gate/moved.ts'
import { DEFAULT } from '../gate/policy.ts'
import { decideShot } from '../play/setting.ts'
import { inputsOf } from '../record/index.ts'
import { instantsOf, timeOf } from '../record/timeline.ts'

/** Complete frame readings plus the independent motion test that Auto applied before the frame checks. */
export type Checked = Shot & { independentShare?: number, autoRefusal?: string }

const share = (percent?: number) => percent === undefined ? undefined : percent / 100

/** Keep permits the full measured share both during the scan and when selecting a buffered attempt. */
export const independentLimit = (mode: CadenceMode) =>
  mode === 'keep' ? 1 : typeof mode === 'object' ? share(mode.independentPercent) : undefined

const checks = (mode: Exclude<CadenceMode, 'original' | 'auto'>): Policy | 'whole' => {
  if (mode === 'strict') return 'whole'
  if (mode === 'keep') return {
    ...DEFAULT, edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep',
    heldShare: Infinity, shotErrorShare: 1,
  }
  return {
    edge: mode.edge ?? DEFAULT.edge, blob: mode.blob ?? DEFAULT.blob, stuck: mode.stuck ?? DEFAULT.stuck,
    torn: mode.torn ?? DEFAULT.torn, carried: mode.carried ?? DEFAULT.carried, dragged: mode.dragged ?? DEFAULT.dragged,
    edgeDeep: mode.edgeDepth ?? DEFAULT.edgeDeep,
    heldShare: mode.fallback === false ? Infinity : share(mode.heldPercent) ?? DEFAULT.heldShare,
    dragEverywhere: mode.dragEverywhere ?? DEFAULT.dragEverywhere,
    frameErrorShare: share(mode.frameErrorPercent), shotErrorShare: share(mode.shotErrorPercent),
    reversedShare: share(mode.reversedPercent),
  }
}

/** Decide a fully measured whole-image attempt again. Each decision uses the same movie-relative
 * instants, including when the worker began on a seek. Keep the reason for the selected mode. */
export const selectionOf = (entry: Checked, offset: number, mode: CadenceMode): { reason: string, shot?: Shot } => {
  if (mode === 'original') return { reason: 'original mode' }
  if (entry.verdict === 'layers') return { reason: 'layers are switched off' }
  const limit = independentLimit(mode)
  if (limit === undefined && entry.autoRefusal) return { reason: entry.autoRefusal }
  if (limit !== undefined && entry.independentShare !== undefined && Math.fround(entry.independentShare) > Math.fround(limit)) {
    return { reason: `${pyPercent(entry.independentShare, 2)} independent motion, over ${limitText(limit)}` }
  }
  const m = entry.verdict === 'moved' ? entry.moved : entry.tried
  if (m?.tracks.some((t) => t.model === 'homography')) return { reason: 'unsupported transform' }
  const { frames, first, outputs } = entry
  if (!m?.readings || m.readings.outputs.length !== outputs || !outputs) return { reason: 'incomplete motion check' }
  const { readings, tracks, lead, tau } = m
  let held = entry.moved?.held
  if ((mode === 'auto' || mode === 'strict') && entry.verdict !== 'moved') return { reason: entry.why ?? 'shot refused' }
  if (mode === 'strict' && held?.length) return { reason: held[0]!.why }
  if (mode !== 'auto') {
    const count = frames[1] - frames[0] + 1
    const times = instantsOf(frames[0] + offset, first, outputs, [2, 5])
    const decision = decideShot({ count, tau: readings.tau ?? 0, inputs: inputsOf(readings, times, count) }, checks(mode))
    if (decision.verdict !== 'moved') return { reason: decision.why }
    held = decision.held.map(({ k, t, why }) => ({ k, t, why }))
  }
  return { reason: 'moved', shot: { frames, first, outputs, verdict: 'moved', moved: { tracks, lead, tau, held } } }
}

/** The compact rendering plan, without the measurements used to derive it. */
export const selectShot = (entry: Checked, offset: number, mode: CadenceMode) => selectionOf(entry, offset, mode).shot

/** Three or more interruptions less than a quarter second of checked pictures apart would
 * repeatedly flash back to the source. Join just those holds for display, leaving the
 * measured flags intact so a change of settings can recover every checked output. */
export const playbackShot = (shot: Shot, offset: number): Shot | undefined => {
  const moved = shot.moved
  const flags = moved?.held
  if (!moved || !flags || flags.length < 3) return shot
  const held: Held[] = []
  for (let i = 0; i < flags.length;) {
    let end = i, gaps = 0
    while (end + 1 < flags.length) {
      const distance = flags[end + 1]!.k - flags[end]!.k
      if (distance > 15) break
      if (distance > 1) gaps++
      end++
    }
    for (let j = i; j <= end; j++) {
      if (j > i && gaps >= 2) {
        for (let k = flags[j - 1]!.k + 1; k < flags[j]!.k; k++) {
          const t = timeOf(shot.first + k, [2, 5]) - (shot.frames[0] + offset)
          held.push({ k, t, why: 'between repeated frame holds' })
        }
      }
      held.push(flags[j]!)
    }
    i = end + 1
  }
  if (held.length === shot.outputs) return
  return held.length === flags.length ? shot : { ...shot, moved: { ...moved, held } }
}
