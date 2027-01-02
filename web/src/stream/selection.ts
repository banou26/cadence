import type { Policy } from '../gate/policy.ts'
import type { Fault, Held, Shot, Tried } from '../record/index.ts'
import type { CadenceMode, Picture } from './messages.ts'

import { limitText, pyPercent } from '../gate/moved.ts'
import { allOf, AUTO, decideShot, fallbackSays } from '../gate/policy.ts'
import { inputsOf } from '../record/index.ts'
import { pairsVerified } from '../record/readings.ts'
import { instantsOf, onDrawing, STEP, takesFiner, type Fraction } from '../record/timeline.ts'
import { fastScan } from './engine.ts'

/** Complete frame readings plus the independent motion test that Auto applied before the frame checks. */
export type Checked = Shot & { independentShare?: number, autoRefusal?: string }

const share = (percent?: number) => percent === undefined ? undefined : percent / 100

/** Keep permits the full measured share both during the scan and when selecting a buffered attempt. */
export const independentLimit = (mode: CadenceMode) =>
  mode === 'keep' ? 1 : typeof mode === 'object' ? share(mode.independentPercent) : undefined

const checks = (mode: Exclude<CadenceMode, 'original' | 'auto'>): Policy | 'whole' => {
  if (mode === 'strict') return 'whole'
  if (mode === 'keep') return { ...allOf('keep'), shotErrorShare: 1, noStepBack: true }
  return {
    edge: mode.edge ?? AUTO.edge, blob: mode.blob ?? AUTO.blob, stuck: mode.stuck ?? AUTO.stuck,
    torn: mode.torn ?? AUTO.torn, carried: mode.carried ?? AUTO.carried, dragged: mode.dragged ?? AUTO.dragged,
    edgeDeep: mode.edgeDepth ?? AUTO.edgeDeep,
    heldShare: mode.fallback === false ? Infinity : share(mode.heldPercent) ?? AUTO.heldShare,
    dragEverywhere: mode.dragEverywhere ?? AUTO.dragEverywhere, dragTwice: AUTO.dragTwice, noStepBack: AUTO.noStepBack,
    frameErrorShare: share(mode.frameErrorPercent), shotErrorShare: share(mode.shotErrorPercent),
    reversedShare: share(mode.reversedPercent),
  }
}

/** Every second, third or fourth output of the film's own count, where `step` is that much coarser than the shot's. The
 * checks read the outputs between them too, which cost no drawing. */
export const thinned = (shot: Shot, [p, target]: Fraction): Shot => {
  const { first, outputs, moved, step: [own, q] = STEP } = shot
  // The only supported rates missing a pose on their check grid are
  // 120 and 40 on a 60 check. In that case use 60 and 30 respectively.
  if (q !== target) throw new RangeError('The requested rate uses a different timing grid.')
  const every = Math.ceil(p / own)
  if (every === 1) return shot
  const from = Math.ceil(first / every)
  const held = moved?.held?.filter((h) => (first + h.k) % every === 0).map((h) => ({ ...h, k: (first + h.k) / every - from }))
  return { ...shot, step: [own * every, q], first: from, outputs: Math.ceil((first + outputs) / every) - from, ...(moved && { moved: { ...moved, held } }) }
}

/** Decide on an attempt's readings, at the same movie-relative instants also when the worker began on a seek. */
const judged = ({ frames: [a, b], first, outputs, step }: Shot, offset: number, { readings, tracks, lead }: Pick<Tried, 'readings' | 'tracks' | 'lead'>,
  policy: Policy | 'whole', retained?: ReadonlyMap<number, string>) => {
  const count = b - a + 1
  const inputs = inputsOf(readings, instantsOf(a + offset, first, outputs, step), count)
  const { verdict, why, held } = decideShot({ count, tau: readings.tau ?? 0, tracks, lead, inputs, retained }, policy)
  return { verdict, why, held: held.map<Held>(({ k, t, why }) => ({ k, t, why })) }
}

/** Rejudge the movie's even poses using the source pairs or the reversals measured on that grid. */
const halved = (entry: Checked, offset: number): Checked | undefined => {
  const m = entry.moved ?? entry.tried
  if (!takesFiner(entry.step) || m?.readings?.outputs.length !== entry.outputs || !pairsVerified(m.readings)) return
  const { outputs, directPairs, faults } = m.readings
  const changes = directPairs ? m.readings.changes : m.readings.changes60
  if (!changes) return
  const half = thinned(entry, STEP)
  const even = (k: number) => (entry.first + k) % 2 === 0
  const attempt = { ...m, readings: { ...m.readings, changes, outputs: outputs.filter((_, k) => even(k)),
    faults: faults?.filter(([k]) => even(k)).map(([k, why]) => [(entry.first + k) / 2 - half.first, why] as const) } }
  // Rejudging the output rows cannot reconstruct the direct checks on source pairs.
  const original = new Map(half.moved?.held?.filter(h => directPairs || h.required).map(h => [h.k, h]))
  const retained = new Map([...original].map(([k, h]) => [k, h.why]))
  const { verdict, why, held } = judged(half, offset, attempt, AUTO, retained)
  return { ...half, verdict, why, moved: { ...attempt, held: held.map(h => original.get(h.k) ?? h) }, tried: attempt }
}

const decisionOf = (entry: Checked, offset: number, mode: CadenceMode): { reason: string, shot?: Shot } => {
  if (mode === 'original') return { reason: 'original mode' }
  if (entry.verdict === 'layers') return { reason: 'layers are switched off' }
  const limit = independentLimit(mode)
  if (limit === undefined && entry.autoRefusal) return { reason: entry.autoRefusal }
  if (limit !== undefined && entry.independentShare !== undefined && Math.fround(entry.independentShare) > Math.fround(limit)) {
    return { reason: `${pyPercent(entry.independentShare, 2)} independent motion, over ${limitText(limit)}` }
  }
  const m = entry.verdict === 'moved' ? entry.moved : entry.tried
  if (m?.tracks.some((t) => t.model === 'homography')) return { reason: 'unsupported transform' }
  const { frames, first, outputs, step } = entry
  if (!m?.readings || m.readings.outputs.length !== outputs || !outputs) return { reason: 'incomplete motion check' }
  const { readings, tracks, lead, tau, zone } = m
  let held = entry.moved?.held
  if ((mode === 'auto' || mode === 'strict') && entry.verdict !== 'moved') return { reason: entry.why ?? 'shot refused' }
  if (mode === 'strict' && held?.length) return { reason: held[0]!.why }
  if (mode !== 'auto') {
    const retained = new Map<number, string>()
    for (const h of held ?? []) {
      if (h.required) retained.set(h.k, h.why)
      if (typeof mode !== 'object') continue
      for (const flag of h.flags ?? []) {
        // The output policy applies the explicit error limit instead of the local patch test.
        if (flag === 'blob' && mode.frameErrorPercent !== undefined) continue
        const action = flag === 'jump' || flag === 'secondary' ? 'skip' : mode[flag] ?? 'skip'
        if (action === 'shot') return { reason: h.why }
        if (action === 'skip') retained.set(h.k, h.why)
      }
    }
    const decision = judged(entry, offset, { readings, tracks, lead }, checks(mode), retained)
    if (decision.verdict !== 'moved') return { reason: decision.why }
    held = decision.held
  }
  return { reason: 'moved', shot: { frames, first, outputs, step, verdict: 'moved', moved: { tracks, lead, tau, held, zone } } }
}

/** Recheck the pictures that will actually play, after the full grid has passed. The changes of drawing were
 * measured on the finer grid. Preserve their holds and those of the join, without inventing new reversal readings. */
export const displayChoice = (shot: Shot, checked: Checked | undefined, offset: number, mode: CadenceMode, step: Fraction, joined = false): { shot?: Shot, reason?: string } => {
  const few = thinned(shot, step)
  if (fastScan && few === shot && !joined && checked?.moved?.readings?.directPairs && few.moved?.held?.length) {
    // A core can contain more flagged positions than the window used to
    // fit it. Only fractional positions count towards the fallback.
    const policy = mode === 'auto' || mode === 'original' ? AUTO : checks(mode)
    if (policy !== 'whole') {
      const { first, outputs } = few, q = (few.step ?? STEP)[1]
      const between = outputs - (Math.ceil((first + outputs) / q) - Math.ceil(first / q))
      const skipped = few.moved.held.filter(h => !onDrawing(first + h.k, few.step)).length
      if (between && skipped / between > policy.heldShare) return { reason: fallbackSays(skipped, between, policy.heldShare) }
    }
  }
  if (!checked || (few === shot && !joined)) return { shot: few }
  const m = few.moved, readings = (checked.moved ?? checked.tried)?.readings
  const [p, q] = few.step ?? STEP, [a, b] = checked.step ?? STEP
  const stride = p * b / (q * a), start = few.first * stride - checked.first
  if (!m || !readings || readings.outputs.length !== checked.outputs || !Number.isInteger(stride) || stride < 1 ||
    start < 0 || start + (few.outputs - 1) * stride >= checked.outputs) return { reason: 'incomplete motion check' }
  // A slowdown or a compatible rate change can also select the even poses.
  // Keep all existing holds and add those of the measured 60 fps fallback.
  let standard: Shot | undefined
  if (takesFiner(shot.step) && q === 5 && p % 2 === 0) {
    const half = halved(checked, offset)
    if (!half) return { reason: 'incomplete motion check' }
    const decision = decisionOf(half, offset, mode)
    if (!decision.shot) return { reason: decision.reason }
    standard = decision.shot
  }
  const outputs = Array.from({ length: few.outputs }, (_, k) => readings.outputs[start + k * stride]!)
  const retained = new Map<number, string>()
  for (const h of m.held ?? []) if (!retained.has(h.k)) retained.set(h.k, h.why)
  if (standard) for (const h of standard.moved?.held ?? []) {
    const k = (standard.first + h.k) * 2 / p - few.first
    if (Number.isInteger(k) && k >= 0 && k < few.outputs && !retained.has(k)) retained.set(k, h.why)
  }
  const faults: Fault[] = []
  for (const [i, ...fault] of readings.faults ?? []) {
    const k = (i - start) / stride
    if (Number.isInteger(k) && k >= 0 && k < few.outputs) faults.push([k, ...fault])
  }
  const policy = mode === 'auto' || mode === 'original' ? AUTO : checks(mode)
  const result = judged(few, offset, { tracks: m.tracks, lead: m.lead,
    readings: { ...readings, outputs, changes: [], faults } }, policy, retained)
  if (result.verdict !== 'moved') return { reason: result.why }
  return { shot: { ...few, moved: { ...m, held: result.held } } }
}

/** Decide a fully measured whole-image attempt again. Keep the reason for the selected mode. A shot that 120 pictures a
 * second do not suit can still show 60. */
export const selectionOf = (entry: Checked, offset: number, mode: CadenceMode): { reason: string, shot?: Shot } => {
  const all = decisionOf(entry, offset, mode)
  const half = all.shot ? undefined : halved(entry, offset)
  const fewer = half && decisionOf(half, offset, mode)
  return fewer?.shot ? fewer : all
}

/** The compact rendering plan, without the measurements used to derive it. */
export const selectShot = (entry: Checked, offset: number, mode: CadenceMode) => selectionOf(entry, offset, mode).shot

/** Internal holds use verified source copies. Contiguous sections share the last uninterrupted
 * interval of the preceding section. Keep only the times, so a long pan can leave the buffer. */
export type PlaybackShot = Shot & {
  sourceHolds?: ReadonlySet<number>
  continuation?: Pick<Picture, 'notBefore' | 'holdEnd'>
  /** Until when its last picture can stay, by the clock of the section that goes on from it. */
  continues?: number
  /** Source intervals with a verified in-between pose on the other side of a clean join. */
  previousStep?: number, nextStep?: number
  /** First output whose motion the following section has yet to confirm. */
  pendingTail?: number
}

/** Keep the same surface from the first approved picture to the last. Draw any
 * intervening flagged slots unmoved. No copy can open or extend a pan. */
export const playbackShot = (shot: Shot): PlaybackShot | undefined => {
  const flags = shot.moved?.held
  if (!flags?.length) return shot
  if (flags.length === shot.outputs) return
  const sourceHolds = new Set(flags.map((h) => h.k))
  let first = 0, last = shot.outputs - 1
  while (sourceHolds.has(first)) sourceHolds.delete(first++)
  while (sourceHolds.has(last)) sourceHolds.delete(last--)
  return sourceHolds.size ? { ...shot, sourceHolds } : shot
}
