import type { Policy } from '../gate/policy.ts'
import type { Shot } from '../record/index.ts'
import type { CadenceMode } from './messages.ts'

import { DEFAULT } from '../gate/policy.ts'
import { decideShot } from '../play/setting.ts'
import { inputsOf } from '../record/index.ts'
import { instantsOf } from '../record/timeline.ts'

const checks = (mode: Exclude<CadenceMode, 'original' | 'auto'>): Policy | 'whole' => {
  if (mode === 'strict') return 'whole'
  const p = mode === 'keep' ? { edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' } as const : mode
  return {
    edge: p.edge ?? DEFAULT.edge, blob: p.blob ?? DEFAULT.blob, stuck: p.stuck ?? DEFAULT.stuck,
    torn: p.torn ?? DEFAULT.torn, carried: p.carried ?? DEFAULT.carried, dragged: p.dragged ?? DEFAULT.dragged,
    edgeDeep: mode === 'keep' ? DEFAULT.edgeDeep : mode.edgeDepth ?? DEFAULT.edgeDeep,
    heldShare: mode === 'keep' || mode.fallback === false ? Infinity : DEFAULT.heldShare,
    dragEverywhere: false,
  }
}

/** Decide a fully measured whole-image attempt again. Only the compact readings and motion survive
 * the scan. Each decision uses the same movie-relative instants, even when the worker began on a seek. */
export const selectShot = (entry: Shot, offset: number, mode: CadenceMode): Shot | undefined => {
  if (mode === 'original' || entry.verdict === 'layers') return
  const m = entry.verdict === 'moved' ? entry.moved : entry.tried
  if (!m || m.tracks.some((t) => t.model === 'homography')) return
  const { readings, tracks, lead, tau } = m
  const { frames, first, outputs } = entry
  if (!readings || readings.outputs.length !== outputs || !outputs) return
  let held = entry.moved?.held
  if (mode === 'auto') {
    if (entry.verdict !== 'moved') return
  } else {
    if (mode === 'strict' && (entry.verdict !== 'moved' || held?.length)) return
    const count = frames[1] - frames[0] + 1
    const times = instantsOf(frames[0] + offset, first, outputs, [2, 5])
    const decision = decideShot({ count, tau: readings.tau ?? 0, inputs: inputsOf(readings, times, count) }, checks(mode))
    if (decision.verdict !== 'moved') return
    held = decision.held.map(({ k, t, why }) => ({ k, t, why }))
  }
  return { frames, first, outputs, verdict: 'moved', moved: { tracks, lead, tau, held } }
}
