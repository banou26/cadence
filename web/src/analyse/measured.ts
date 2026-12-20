import type { Record, Shot } from '../record/index.ts'
import type { Index } from '../play/mkv.ts'
import type { Gated } from './shadow.ts'

import { DEFAULT } from '../gate/policy.ts'
import { avcCodec, plainOf } from '../play/mkv.ts'
import { NATIVE_ANALYSIS, policyBack } from '../record/index.ts'
import { FILM_PERIODS } from '../record/timeline.ts'
import { i420Layout } from '../source/size.ts'

/** The tab's measured record, separate from the entries supplied by the reference. Only shots
 * the tab judged to the end are added. Gaps keep their source timing. */
export const measuredOf = ({ media, fpsIn, fpsOut }: Pick<Record, 'media' | 'fpsIn' | 'fpsOut'>): Record => ({
  kind: 'cadence-record', version: 2, made: { by: 'tab', commit: 'shadow', run: '' },
  media, fpsIn, fpsOut, attempts: 0, policy: policyBack(DEFAULT), shots: [],
})

/** Version of decisions made locally on the native colour path. */
export { NATIVE_ANALYSIS }
const REPAIR = 'I420 limited BT.709 to RGB16'

/** Start without any supplied decisions. Require AVC and a complete 24 fps timeline, including B frames
 * in decode order. The player separately checks that the decoder actually provides the native planes. */
export const nativeRecord = (index: Index, name: string): Record | undefined => {
  const { blocks, codec, priv, scale } = index
  if (codec !== 'V_MPEG4/ISO/AVC' || priv.length < 4 || priv[0] !== 1) return
  try { i420Layout(index) } catch { return }
  if (!blocks.length || !blocks[0]!.key || !Number.isFinite(scale) || scale <= 0) return
  const film = measuredOf(plainOf(index, name))
  const [p, q] = film.fpsIn
  if (!(p === 24 && q === 1 || p === 24000 && q === 1001)) return
  const seen = new Uint8Array(blocks.length)
  const steps = (p === 24 ? [1 / 24] : FILM_PERIODS).map((seconds) => seconds * 1e9 / scale)
  for (const { time } of blocks) {
    const n = Math.round(time * scale * p / (q * 1e9))
    if (!Number.isInteger(n) || n < 0 || n >= seen.length || seen[n]) return
    for (let i = steps.length - 1; i >= 0; i--) if (Math.abs(time - n * steps[i]!) > 1) steps.splice(i, 1)
    if (!steps.length) return
    seen[n] = 1
  }
  return {
    ...film, made: { by: 'tab', commit: NATIVE_ANALYSIS, run: '' },
    decode: { codec: avcCodec(priv), hardware: false, repair: REPAIR },
  }
}

/** These entries must never drive the decoder's ordinary RGBA path, including after device recovery. */
export const requiresNative = (r: Record) =>
  r.made.by === 'tab' && (r.made.commit === NATIVE_ANALYSIS || r.decode?.repair === REPAIR)

/** Whether the player is reading a local analysis with the exact decode path that made it. */
export const acceptsNative = (r: Record, codec: string, native: boolean) =>
  native && r.made.by === 'tab' && r.made.commit === NATIVE_ANALYSIS && r.decode?.codec === codec &&
  !r.decode.hardware && r.decode.repair === REPAIR

/** A complete local attempt may supply a decision, including a refusal with measurements for the other settings. */
export const measuredEntry = (gate: Gated, span: Pick<Shot, 'frames' | 'first' | 'outputs'>, depth: 8 | 10 = 8) => {
  const { kind, entry } = gate
  if (gate.end !== 'judged' || !entry || !kind.native || kind.format !== 'I420' || kind.matrix !== 'bt709') return
  if ((kind.depth ?? 8) !== depth) return
  if (entry.frames[0] !== span.frames[0] || entry.frames[1] !== span.frames[1] || entry.first !== span.first ||
    entry.outputs !== span.outputs || gate.outputs !== span.outputs || gate.verdict !== entry.verdict) return
  const readings = entry.verdict === 'moved' ? entry.moved?.readings : entry.tried?.readings
  return readings?.outputs.length === span.outputs ? entry : undefined
}
