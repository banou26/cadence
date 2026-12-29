/** What a moved shot does when a check finds an output wrong (the owner, 11 Dec 2026: "turn them on/off as we want as
 * flags, so users can choose to have frame perfect, or skipped frames, or whole scene discarded"), as the reference's
 * patch GE decides it (out/agents/policy-golden: cli-GE.py `Policy`, `_held`, `_taken`, `_patch`, `problem`, `edge`,
 * `_fallback`, `_attempt`; evaluate-GE.py `made_up` with its hold), ported from the author's derivation of any policy
 * from level-free rows (policy.py `derive`). Pure: no card, no DOM. The rules of TODAY are moved.ts's; this file only
 * adds the policy around them, and under `TODAY` gives `gateOf(count, REFERENCE)`'s decision. */

import type { Curve, Matrix, Track } from '../record/track.ts'
import type { Counts, Decision, Output, Row, Running, Scores } from './moved.ts'

import { IDENTITY } from '../host.ts'
import { nearest } from '../record/timeline.ts'
import { apply, corners, curveOf, farthest, matrixOf, readingOf, REST, runs, sample, toTrack } from '../record/track.ts'
import { callsOf } from './drag.ts'
import {
  BLOB, BORDER, CARRIED, DOOR, DRAGGED, draggedSays, gainSays, JUDGED, limitText, PATCHES, PERSIST, pyFixed, pyPercent, pySum, rowOf,
  scoresOf, shownOf, START, TORN, TORN_ONCE, WHOLE, wholeSays, WINDOW,
} from './moved.ts'

/** cli.DRAG_JUDGED: a change of source frame is read alone once this many motions are judged there (live: each weighs
 * by the detail that tells it, drag.ts). */
export const DRAG_JUDGED = 10
/** cli.BARE, BARE_WINDOW, OFF; seam.SEEN */
export const BARE = 15
export const BARE_WINDOW = 15
export const OFF = 1.0
export const SEEN = 1.0
/** How far the picture may step back beside a held output, px (`noStepBack`). */
export const STEP_BACK = 0.5

export const CHECKS = ['edge', 'blob', 'stuck', 'torn', 'carried', 'dragged'] as const
export type Check = typeof CHECKS[number]
/** 'keep': the check is read and reported, the output stays moved. 'skip': the output is HELD (written as its nearest
 * source frame, unmoved), the rest of the shot stays converted. 'shot': the shot plays as the original (the attempt
 * stops at the first row that crosses the check's bound, as before 11 Dec). */
export type Act = 'keep' | 'skip' | 'shot'

/** One act per check (cli.Policy): 'edge' (a strip at the frame's edge no frame shows, or a frame filled in there that
 * sits off at its seam; as 'shot' any flagged output refuses the shot), 'blob' (made up pixels), 'stuck', 'torn' (and a
 * front torn at the frame's edge), 'carried' (as 'skip' each output that carries a held drawing over the bound; as
 * 'shot' one carried over two frame pairs, `carried lasting`), 'dragged' (as 'skip' each change of source frame taken
 * back, in a shot over the share dragged or in every shot with `dragEverywhere`; as 'shot' the share over the shot).
 * `edgeDeep`: the edge counts from this depth, px. `heldShare`: the fallback (the lead's rule; Infinity: never): a shot
 * plays as the original when MORE than this share of its outputs between source frames (at no whole instant) are held.
 * Both numbers count those outputs only: an output held at a whole instant (the edge or a fault holds one) is not counted.
 * The fill at the edge (cli `fill`: the frame's own edge or the neighbours') and the hold of the track at its end knots
 * (cli `ends`) change PIXELS, not this decision: they are the renderer's and the track's (step 10), not read here.
 * The reference's `held_run` (a run of held outputs that falls back) is never on there and is not ported: `run` is
 * reported. `dragTwice` (the live player): a change read alone normally counts where the one before or after it is taken back
 * too. What moves with the wrong track goes back at every change, a new pose of a figure on twos or threes only at its
 * own. A track that took the steps of such a figure for the camera's holds still in between, and there nothing goes back.
 * So a change inside a hold of up to REST frames is passed over unless it goes back itself, and the two around it count
 * where most of the motions at both together go back. A single reversal of most of the motion can also hold the
 * outputs inside a translation step that runs against both its neighbours. At a cut a carried drawing inside
 * the step confirms the reversal, including its extension up to the cut. `noStepBack` (the live player): what lies beside
 * a held output is held with it where the picture would step back by over STEP_BACK px between the two, and so on from there. A camera on
 * twos or threes gets a smooth way through its holds, so a smooth picture can lie ahead of the source frame that the held
 * one after it shows, or behind the one before it. At a short hold by a cut, a reversal of most of the moving detail
 * alone rules out extending that step by over STEP_BACK px beyond the end knot.
 * For a custom display, `frameErrorShare` replaces the local blob count with the unsupported share of one output.
 * `shotErrorShare` and `reversedShare` replace the mean and motion limits independently. */
export type Policy = Readonly<Record<Check, Act> & {
  edgeDeep: number, heldShare: number, dragEverywhere: boolean, dragTwice?: boolean, noStepBack?: boolean,
  frameErrorShare?: number, shotErrorShare?: number, reversedShare?: number,
}>

/** The converter as before 11 Dec 2026, to the bit: the edge not read for a verdict, every other check refuses the
 * shot. Nothing is held, so nothing falls back. */
export const TODAY: Policy = {
  edge: 'keep', blob: 'shot', stuck: 'shot', torn: 'shot', carried: 'shot', dragged: 'shot', edgeDeep: 8,
  heldShare: Infinity, dragEverywhere: false,
}
/** The lead's candidate of 12 Dec 2026: every check holds, the edge from 8 px, and a shot with more than half of its
 * outputs between source frames held plays as the original. */
export const DEFAULT: Policy = {
  edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip', edgeDeep: 8,
  heldShare: 0.5, dragEverywhere: false,
}
/** Live playback checks edge defects from 16 px, every change of drawing for reversals and every hold for a step back. */
export const AUTO: Policy = { ...DEFAULT, edgeDeep: 16, dragEverywhere: true, dragTwice: true, noStepBack: true }

/** Every check with the same act, and no fallback. */
export const allOf = (act: Act): Policy => ({ ...DEFAULT, ...(Object.fromEntries(CHECKS.map((c) => [c, act])) as Record<Check, Act>), heldShare: Infinity })

/** cli.Policy.skips: whether any check holds outputs (then the share made up and nothing to gain read every row). */
export const skips = (p: Policy) => CHECKS.some((c) => p[c] === 'skip')

/** One fill piece of an output's edge (seam.Seam.pieces' [m, side, start, depth, reading, mismatch]): its side (left,
 * right, top, bottom), how deep it reaches (px), how far it sits off the frame it continues at the seam (px, null where
 * it cannot be read) and its mismatch there (codes). Only an explicit `searched: false` means that the
 * displacement was never tested and a mismatch alone must hold the output. */
export type Piece = { side: 0 | 1 | 2 | 3, depth: number, reading: number | null, mismatch: number, searched?: boolean }
/** An output's edge readings (cli `_bare` of the strip no frame shows: the most pixels in one BARE_WINDOW px square,
 * their count, and the BLOCK's depth, how deep the deepest of them reaches within a square holding over BARE of them, 0
 * when none does (since the reference's 44701b4: a lone sliver deeper than every block is not the depth); and the fill
 * pieces). An output without edge readings is never flagged. */
export type Edge = { bare: readonly [number, number, number], pieces: readonly Piece[] }
/** One output in order, as moved: moved.ts's Output with its edge readings, and a fault of its own (the card's
 * dragged pair missing where a call closes, or given where none does, or a whole instant over which a graphic could not be
 * kept in place): a policy that holds outputs holds it for that, with these words. Its pair, if any, is not read. */
export type Input = Output & { edge?: Edge, fault?: string, pairFault?: true }

const SIDES = ['left', 'right', 'top', 'bottom'] as const
/** cli.edge: why the edge of one output is not continued at `deep` px or more, or undefined. `tau`: the shot's noise
 * in codes (the seam's). */
export const edgeOf = (e: Edge | undefined, tau: number, deep: number) => {
  if (!e) return undefined
  const [most, count, depth] = e.bare
  if (most > BARE && depth >= deep) return `${most} pixels in a ${BARE_WINDOW} px square at the frame's edge (${count} in all, ${depth} px deep) that no frame of the shot shows, in one output, over ${BARE}`
  let q: Piece | undefined, unsearched: Piece | undefined
  for (const p of e.pieces) {
    if (p.depth < deep || !(p.mismatch > SEEN * tau)) continue
    if (p.searched === false) {
      if (!unsearched || p.mismatch > unsearched.mismatch) unsearched = p
    } else if (p.reading !== null && p.reading > OFF && (!q || p.reading > q.reading!)) q = p
  }
  if (!q && unsearched) {
    const p = unsearched
    return `a frame filled in at the ${SIDES[p.side]} edge, ${p.depth} px deep, does not match the frame it continues at the seam (${p.mismatch} codes, over ${Number(pyFixed(SEEN * tau, 3))})`
  }
  return q && `a frame filled in at the ${SIDES[q.side]} edge, ${q.depth} px deep, sits ${pyFixed(q.reading!, 1)} px off the frame it continues at the seam, in one output, over ${pyFixed(OFF, 1)} px`
}

type Bound = { check: Check, key: (typeof PATCHES)[number]['key'] | 'carried blob', bound: number, says: (v: number) => string }
const CHECK_OF: Record<(typeof PATCHES)[number]['key'], Check> = {
  'blob': 'blob', 'stuck blob': 'stuck', 'torn twice': 'torn', 'torn blob': 'torn', 'carried lasting': 'carried', 'border blob': 'torn',
}
/** cli._held's bounds of one output, in its order, with its words (`border blob`: the tab's own). */
const HELD: readonly Bound[] = [
  { check: 'blob', key: 'blob', bound: BLOB, says: (v) => `a patch of ${v} made up pixels in a ${WINDOW} px window of this output, over ${BLOB}` },
  { check: 'stuck', key: 'stuck blob', bound: BLOB, says: (v) => `a patch of ${v} pixels held in place though the frames show them moving, in a ${WINDOW} px window of this output, over ${BLOB}` },
  { check: 'torn', key: 'torn blob', bound: TORN_ONCE, says: (v) => `a tear of ${v} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of this output, over ${TORN_ONCE}` },
  { check: 'torn', key: 'torn twice', bound: TORN, says: (v) => `a tear of ${v} pixels held in place though a frame shows them moving, in a ${WINDOW} px window of this output and of one shown within ${PERSIST} frames, over ${TORN}` },
  { check: 'carried', key: 'carried blob', bound: CARRIED, says: (v) => `a drawing of ${v} pixels moved though the frames show it holding still, in a ${WINDOW} px window of this output, over ${CARRIED}` },
  { check: 'torn', key: 'border blob', bound: BORDER, says: (v) => `a moving picture torn at its edge: ${v} pixels that no other frame shows, in a ${WINDOW} px window of this output, over ${BORDER}` },
]
const unsupported = (scope: string, share: number, limit: number) =>
  `${scope} has ${pyPercent(share, 2)} unsupported pixels, over ${limitText(limit)}`

// The GPU reports pixel shares in float32. A frame at exactly 5% reads as 0.050000000745.
const frameError = (row: Row, limit: number) => Math.fround(row['made up']) > Math.fround(limit)
  ? { check: 'blob' as const, why: unsupported('frame', row['made up'], limit) } : undefined

/** cli._patch(row, False, policy): the first patch bound crossed among the checks the policy sets to 'shot'. */
export const patchFor = (made: Row | Scores, p: Policy) => {
  for (const b of PATCHES) {
    const check = CHECK_OF[b.key]
    if (p[check] !== 'shot') continue
    if (check === 'blob' && p.frameErrorShare !== undefined) {
      const error = 't' in made && frameError(made, p.frameErrorShare)
      if (error) return error
    } else if (made[b.key] > b.bound) return { check, why: b.says(made[b.key]) }
  }
  return undefined
}
/** cli._held: the first bound of a check the policy sets to 'skip' that the row, as if shown, crosses. */
const heldFor = (row: Row, p: Policy, bounds: Bound[]) => {
  for (const b of bounds) {
    if (b.check === 'blob' && p.frameErrorShare !== undefined) {
      const error = frameError(row, p.frameErrorShare)
      if (error) return error
    } else if (row[b.key] > b.bound) return { check: b.check, why: b.says(row[b.key]) }
  }
  return undefined
}
/** cli._taken: the words of a change of source frame read alone as taken back, or undefined. */
export const takenSays = (taken: number, judged: number, limit = DRAGGED) =>
  judged >= DRAG_JUDGED && taken / judged > limit ? `${taken} of the ${judged} motions at this change of frame are taken back by the next frame, over ${limitText(limit)}` : undefined
/** The fallback's words (the lead's count): the held outputs between source frames (at no whole instant), of all the
 * outputs between source frames. An output held at a whole instant is in neither number. */
export const fallbackSays = (held: number, between: number, share: number) => `${held} of its ${between} outputs between source frames held, over ${limitText(share)}`

/** A retained hold comes from an earlier check or a join. It is independent of a missing reading. */
export type Held = { k: number, t: number, check: Check | 'fault' | 'back' | 'retained', why: string, row?: Row }
export type Judged = Decision & {
  /** the place of the output the stop fired on */
  at: number | undefined
  /** the check set to 'shot' that refused the shot, if one did */
  refuse: Check | undefined
  /** every output held, in order: its place, instant, check, the reference's words, and its row where it has one */
  held: Held[]
  /** the rows of the held outputs, in the order the reference sets them aside */
  aside: Row[]
  /** the longest run of outputs that show a source frame as it stands (held, and whole instants after a held one) */
  run: number
  /** the changes of source frame were read alone (a 'skip' dragged: choose's second attempt, or dragEverywhere) */
  local: boolean
  /** it would convert, and fell back by `heldShare` */
  fell: boolean
}

/** Whether a stop found on the outputs so far is the whole attempt's, with the same held outputs and rows before it.
 * False with dragged at 'skip': there cli.choose makes its second attempt only when the WHOLE shot is over the share
 * dragged, and that attempt can stop where the first did not (an output held for a tear in the first is shown in the
 * second, its partner now held for the change), so a stop found on a prefix can be taken back by a later clean
 * change (policy-rules.test.ts, the last case). So such an attempt is scored to its end. A stop of the FIRST attempt
 * (`local` false) is final under every policy; attempt.ts does not use that yet (card time only). */
export const causal = (p: Policy) => p.dragged !== 'skip'

const isWhole = (t: number) => t === Math.floor(t)

/** Whether an output's fault refuses the shot: where a policy holds nothing. But a whole instant over which a graphic could not
 * be kept in place spoils that picture alone, and is held also where tears are kept. */
export const refuses = (o: Input, p: Policy) => o.fault !== undefined && !skips(p) && !(p.torn === 'keep' && isWhole(o.t) && !o.drag && !o.pairFault)

type Judging = { count: number, tau?: number, tracks?: readonly Track[], lead?: number, retained?: ReadonlyMap<number, string> }

/** The decision of one moved attempt under a policy, from its outputs in order as moved (every output, whatever is
 * held), as the reference decides it (evaluate-GE.py `made_up` with its hold, cli-GE.py `_attempt` and `choose`), with
 * its words:
 * - a change of source frame is read where its call closes (the first output of frame m + 1 after two of frame m), with
 *   (taken back b, judged j): taken back when j >= DRAG_JUDGED and b > DRAGGED j. Read alone (a 'skip' dragged, in
 *   choose's second attempt or with `dragEverywhere`), a change taken back holds AFTER THE FACT the outputs of frame m
 *   shown so far (made_up's write delay: until then they were shown, and the later outputs of frame m read their
 *   running values with them), the running values are made again on the outputs still shown, and it holds the outputs
 *   of frame m + 1 as they come, until the next change is read;
 * - each row is made with the running values of the outputs SHOWN; a 'shot' check is asked of it before any hold
 *   (cli._patch, then the first flagged edge): the attempt stops there, refused;
 * - else the output is held for its fault, its edge ('skip'), `_held`'s first 'skip' bound, or the change taken back;
 *   a whole instant only for its fault or its edge (it has no row);
 * - at the end, in cli._attempt's order: cli.problem (the 'shot' patches, then the share dragged if 'shot', then the
 *   share made up over the frame, of every row as moved when a check skips), the first flagged edge if 'shot', the
 *   lead's fallback, then nothing to gain (the shown rows' change over every row as moved when a check skips);
 * - choose: with a 'skip' dragged and no `dragEverywhere` the changes are first not read alone; only when that attempt
 *   converts (the fallback asked too) and the shot is over the share dragged is it decided again with them read alone.
 * `count`: the shot's frames; `tau`: its noise in CODES (0 to 255, the seam's; the edge pieces' mismatch is read
 * against it); `tracks` and `lead`: how it moves, for `dragTwice` and `noStepBack`. A shot with outputs but no row (every
 * one at a whole instant) is 'moved' as the reference has it (`moved[1] and ...`: no test): each output there is its
 * source frame, so the shot shows the original either way, and the verdicts stay the reference's. */
export const decide = (shot: Judging, outputs: readonly Input[], p: Policy): Judged => {
  const once = (local: boolean) => attemptOf(shot, outputs, p, local)
  if (p.dragged !== 'skip') return once(false)
  if (p.dragEverywhere) return once(true)
  const first = once(false)
  return first.verdict === 'moved' && first.scores.judged >= JUDGED && first.scores.dragged > (p.reversedShare ?? DRAGGED) ? once(true) : first
}

/** Whether the picture steps back by over STEP_BACK px at a corner of the screen from the output at `from` to the next one,
 * at `to`, against the way the track takes meanwhile. The one of them at `held` shows its source frame as it stands. */
export const stepsBack = (track: Track, curve: Curve, from: number, to: number, held: number) => {
  const c = corners(track.size), stands = matrixOf(track, nearest(held, track.frames)), next = sample(track, to, curve)
  return toTrack(sample(track, from, curve), c).some((q, i) => {
    const [x, y] = c[i]!, [u, v] = apply(next, q), [r, s] = apply(stands, q)
    const [dx, dy] = held === from ? [u - r, v - s] : [r - x, s - y], along = dx * (u - x) + dy * (v - y)
    // where the camera turns, the way between two outputs can be rounding alone, with any sign
    return along < -1e-6 && along * along > STEP_BACK * STEP_BACK * ((u - x) * (u - x) + (v - y) * (v - y))
  })
}

// Project onto each neighbour separately. A translation has the same direction everywhere in the picture.
const againstBoth = (track: Track, n: number) => {
  if (track.model !== 'translation' || n < 1 || n + 2 >= track.frames) return false
  const a = matrixOf(track, n), b = matrixOf(track, n + 1)
  const dx = b[2]! - a[2]!, dy = b[5]! - a[5]!
  const against = (from: Matrix, to: Matrix) => {
    const x = to[2]! - from[2]!, y = to[5]! - from[5]!, length = Math.sqrt(x * x + y * y)
    return length >= OFF && dx * x + dy * y < -OFF * length
  }
  return against(matrixOf(track, n - 1), a) && against(b, matrixOf(track, n + 2))
}

/** cli._attempt of one moved piece, with made_up's hold; `local`: each change taken back is read alone. */
const attemptOf = ({ count, tau = 0, tracks, lead = 0, retained }: Judging, outputs: readonly Input[], p: Policy, local: boolean): Judged => {
  const holds = skips(p) || !!retained?.size, track = tracks?.[lead]
  const bounds = HELD.filter((b) => p[b.check] === 'skip')
  const patches = PATCHES.some(({ key }) => p[CHECK_OF[key]] === 'shot')
  const ns = outputs.map((o) => nearest(o.t, count))
  // the changes read alone, by the output each closes at: the words of one taken back that counts
  const back = new Map<number, string | undefined>()
  if (local) for (const k of callsOf(ns)) {
    const { drag, fault } = outputs[k]!
    back.set(k, drag && !fault ? takenSays(drag[0], drag[1], p.reversedShare) : undefined)
  }
  const short = track && (p.dragTwice || p.noStepBack) ? runs(track).filter(([a, b]) => a < b && b - a < REST) : []
  const majority = (k: number) => {
    if (!back.get(k)) return false
    const [taken, judged] = outputs[k]!.drag!
    return 2 * taken > judged
  }
  // A repeated drawing can reverse all the motion while only one output
  // carries a patch. With any continuation, require evidence on both drawings.
  // At 48 pictures a second only the second one has an output inside the step.
  const repeatedAtCut = (n: number, k: number) => {
    if ((n !== 0 && n !== count - 2) || p.carried !== 'skip' || short.some(([a, b]) => a <= n && n < b)) return false
    const drawings = new Set<number>(), carried = new Set<number>()
    outputs.forEach(({ t, counts, fault }, i) => {
      if (t <= n || n + 1 <= t) return
      drawings.add(ns[i]!)
      if (fault === undefined && counts && counts['carried blob'] > CARRIED) carried.add(ns[i]!)
    })
    const [taken, judged] = outputs[k]!.drag!
    return carried.size >= (taken === judged ? 1 : drawings.size)
  }
  // Beyond a cut's end knot there is no other step to confirm the extrapolation.
  const ends = short.filter(([a, b]) => {
    if (a !== 0 && b !== count - 1) return false
    return majority(ns.indexOf(a === 0 ? b + 1 : a))
  })
  const single = new Map<number, string>()
  if (p.dragTwice) {
    const counts = new Set<number>()
    const told = [...back.keys()].filter((k) => back.get(k) || !short.some(([first, last]) => first < ns[k]! && ns[k]! <= last))
    told.forEach((b, i) => {
      const a = told[i - 1]
      if (a === undefined || !back.get(a) || !back.get(b)) return
      const x = outputs[a]!.drag!, y = outputs[b]!.drag!
      if (ns[b] === ns[a]! + 1 || 2 * (x[0] + y[0]) > x[1] + y[1]) counts.add(a).add(b)
    })
    for (const [k, why] of back) {
      if (!why || counts.has(k)) continue
      const n = ns[k - 1]!
      if (track && majority(k)) {
        // The motion that goes back ends at the drawing's last output. At 48 a second that is the drawing itself, so the step
        // before it can be the wrong one as well.
        for (let m = Math.ceil(outputs[k - 1]!.t) - 1; m <= n; m++) if (againstBoth(track, m)) single.set(m, why)
        if (repeatedAtCut(n, k)) single.set(n, why).set(n === 0 ? -1 : count - 1, why)
      }
      back.set(k, undefined)
    }
  }
  const aside: Row[] = [], held: Held[] = []
  let rows: Row[] = [], state: Running = START, dragged = 0, judged = 0, edge: string | undefined, at: number | undefined
  let patch: ReturnType<typeof patchFor>
  // the outputs shown between source frames (made_up's `shown`) with the running values from before each, and the last
  // change read: its frame m and words
  let shown: { k: number, t: number, n: number, c: Counts, row: Row, from: Running }[] = []
  let taken: { m: number, why: string } | undefined
  const hold = (h: Held) => {
    held.push(h)
    if (h.row) aside.push(h.row)
  }
  // made_up's `gone`, `put` and `unshow`: outputs shown so far are held now, in order
  const unshow = (gone: typeof shown, check: Held['check'], why: string) => {
    for (const x of gone) hold({ k: x.k, t: x.t, check, why, row: x.row })
  }
  for (let k = 0; k < outputs.length; k++) {
    const o = outputs[k]!, t = o.t, n = ns[k]!
    if (o.drag && !o.fault) {
      dragged += o.drag[0]
      judged += o.drag[1]
    }
    if (back.has(k)) {
      const why = back.get(k)
      const m = ns[k - 1]!
      taken = why === undefined ? undefined : { m, why }
      if (why !== undefined) {
        // They are the last ones shown. Making the values again from all others took up to 0.2 s in one piece on a long shot.
        let first = shown.length
        while (first && shown[first - 1]!.n === m) first--
        if (first < shown.length) {
          state = shown[first]!.from
          unshow(shown.splice(first), 'dragged', why)
          rows.length = first
        }
      }
    }
    const e = edgeOf(o.edge, tau, p.edgeDeep)
    if (e && p.edge === 'shot') edge ??= e
    if (refuses(o, p)) throw new Error(`the output at ${t}: ${o.fault}`)
    const why = o.fault ?? retained?.get(k)
    const required = why === undefined ? undefined : { check: o.fault === undefined ? 'retained' as const : 'fault' as const, why }
    if (isWhole(t)) {
      if (required) hold({ k, t, ...required })
      else if (e && p.edge === 'skip') hold({ k, t, check: 'edge', why: e })
      continue
    }
    const c: Counts | undefined = o.counts
    if (!c) throw new Error(`no counts for the output at ${t}`)
    const next = shownOf(state, t, n, c)
    const row = rowOf(t, c, next)
    if (patches) patch = patchFor(row, p)
    if (patch || edge) {
      rows.push(row)
      state = next
      at = k
      break
    }
    const reversed = taken && (n === taken.m || n === taken.m + 1) ? taken.why : single.get(Math.floor(t))
    const h: Omit<Held, 'k' | 't' | 'row'> | undefined = required
      ?? (e && p.edge === 'skip' ? { check: 'edge', why: e } : undefined)
      ?? (bounds.length ? heldFor(row, p, bounds) : undefined)
      ?? (reversed ? { check: 'dragged', why: reversed } : undefined)
    if (h) {
      hold({ k, t, ...h, row })
      continue
    }
    rows.push(row)
    if (local || p.noStepBack) shown.push({ k, t, n, c, row, from: state })
    state = next
  }
  if (p.noStepBack && track && at === undefined && (held.length || ends.length)) {
    const curve = curveOf(track), still = new Set(held.map((h) => h.k))
    const holdNew = (check: 'back' | 'dragged', why: string) => {
      if (still.size === held.length) return
      const extra = [...still].slice(held.length)
      unshow(shown.filter((x) => still.has(x.k)), check, why)
      shown = shown.filter((x) => !still.has(x.k))
      rows = shown.map((x) => x.row)
      state = shown.reduce((s, x) => shownOf(s, x.t, x.n, x.c), START)
      for (const k of extra) if (isWhole(outputs[k]!.t)) hold({ k, t: outputs[k]!.t, check, why })
    }
    // The end slope extends the adjacent step past the middle of a short hold, even across a whole source instant.
    for (const [a, b] of ends) {
      const opening = a === 0, knot = (a + b) / 2
      outputs.forEach(({ t }, k) => {
        if (still.has(k) || (opening ? t >= knot : t <= knot)) return
        const map = readingOf(track, ns[k]!, sample(track, t, curve))
        if (farthest(map, track.size) > STEP_BACK * STEP_BACK) still.add(k)
      })
    }
    holdNew('dragged', 'the picture would extend a step that most of the moving detail reverses')
    // a Set goes on over what is added meanwhile
    for (const k of still) {
      for (const j of [k - 1, k + 1]) {
        const from = outputs[Math.min(j, k)], to = outputs[Math.max(j, k)]
        if (from && to && !still.has(j) && stepsBack(track, curve, from.t, to.t, outputs[k]!.t)) still.add(j)
      }
    }
    holdNew('back', 'the picture would step back between this output and a held one beside it')
  }
  // made_up lists the held instants in order (a whole instant of frame m held before frame m's outputs held for a change)
  held.sort((a, b) => a.t - b.t)

  const scores = scoresOf(rows, state, dragged, judged)
  // Only in-between outputs have rows. At the fallback each is either shown or set aside.
  const heldBetween = aside.length, between = rows.length + heldBetween
  const madeUp = holds && heldBetween ? pySum([...rows, ...aside].map((r) => r['made up'])) / between : scores['made up']
  const rowsN = holds ? between : rows.length
  const changes = rowsN ? (0 + scores.moved * rows.length) / rowsN : undefined
  let longest = 0
  if (held.length) {
    const marked = new Set(held.map((h) => h.t))
    let run = 0
    for (const o of outputs) {
      run = marked.has(o.t) || (run && isWhole(o.t)) ? run + 1 : 0
      longest = Math.max(longest, run)
    }
  }
  // cli._attempt, in its order: problem(made, policy), edged(), the fallback, and only then nothing to gain (a shot that
  // is both has the fallback's words). A stop always has words from the first two (its row's patch is the scores', its
  // edge is `edge`), so neither of the last two is asked after one. `refuse`: the check set to 'shot' that refused it.
  const shotError = p.shotErrorShare === undefined
    ? madeUp > WHOLE ? wholeSays(madeUp) : undefined
    : Math.fround(madeUp) > Math.fround(p.shotErrorShare) ? unsupported('shot', madeUp, p.shotErrorShare) : undefined
  const [refuse, wrong]: [Check | undefined, string | undefined] = patch ? [patch.check, patch.why]
    : p.dragged === 'shot' && scores.judged >= JUDGED && scores.dragged > (p.reversedShare ?? DRAGGED) ? ['dragged', draggedSays(scores.dragged, p.reversedShare)]
    : shotError ? [undefined, shotError]
    : edge ? ['edge', edge]
    : [undefined, undefined]
  if (at !== undefined && wrong === undefined) throw new Error('the stop fired and the scores pass')
  const fell = wrong === undefined && between > 0 && heldBetween / between > p.heldShare
  const why = wrong ?? (fell ? fallbackSays(heldBetween, between, p.heldShare) : undefined)
    ?? (changes !== undefined && changes < IDENTITY ? gainSays(changes) : undefined)
  const base = { stop: at === undefined ? undefined : rows.length - 1, at, refuse, rows, scores, held, aside, run: longest, local, fell }
  if (why === undefined) return { verdict: 'moved', why: 'moved', lines: [], ...base }
  const lines = [`moved ruled out: ${why}`, ...(scores['carried lasting'] > CARRIED ? [DOOR] : [])]
  return { verdict: 'repeat', why: `refused: ${why}`, lines, ...base }
}

const SHOT = allOf('shot'), SKIP = allOf('skip')

/** One attempt under a policy or `whole`, never throwing for a fault: where an input's fault refuses the shot (`refuses`)
 * the shot is refused with the fault's words (`decide` would throw); any other fault holds that output alone, as `decide`
 * does. `whole` is two decisions: the shot converts only when shot on every check converts it AND every check at skip,
 * with no fallback, holds nothing; so it shows no output any check at skip would hold (the reference's shot on every
 * check can: its carried check reads two frame pairs). */
export const decideShot = (shot: Judging & { inputs: readonly Input[] }, p: Policy | 'whole'): Pick<Judged, 'verdict' | 'why' | 'held'> => {
  if (p === 'whole') {
    const all = decideShot(shot, SHOT)
    if (all.verdict !== 'moved') return all
    const { held } = decide(shot, shot.inputs, SKIP)
    if (!held.length) return all
    return { verdict: 'repeat', why: `refused: ${held.length === 1 ? 'an output' : `${held.length} outputs`} a check finds wrong, the first: ${held[0]!.why}`, held: [] }
  }
  const fault = shot.inputs.find((o) => refuses(o, p))
  if (fault) return { verdict: 'repeat', why: `refused: the output at ${fault.t}: ${fault.fault}`, held: [] }
  const { verdict, why, held } = decide(shot, shot.inputs, p)
  return { verdict, why, held }
}
