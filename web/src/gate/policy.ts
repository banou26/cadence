/** What a moved shot does when a check finds an output wrong (the owner, 11 Dec 2026: "turn them on/off as we want as
 * flags, so users can choose to have frame perfect, or skipped frames, or whole scene discarded"), as the reference's
 * patch GE decides it (out/agents/policy-golden: cli-GE.py `Policy`, `_held`, `_taken`, `_patch`, `problem`, `edge`,
 * `_fallback`, `_attempt`; evaluate-GE.py `made_up` with its hold), ported from the author's derivation of any policy
 * from level-free rows (policy.py `derive`). Pure: no card, no DOM. The rules of TODAY are moved.ts's; this file only
 * adds the policy around them, and under `TODAY` gives `gateOf(count, REFERENCE)`'s decision. */

import type { Counts, Decision, Output, Row, Running, Scores } from './moved.ts'

import { IDENTITY } from '../host.ts'
import { nearest } from '../record/timeline.ts'
import {
  BLOB, BORDER, CARRIED, DOOR, DRAGGED, draggedSays, gainSays, JUDGED, PATCHES, PERSIST, pyFixed, pyPercent, pySum, rowOf,
  scoresOf, shownOf, START, TORN, TORN_ONCE, WHOLE, wholeSays, WINDOW,
} from './moved.ts'

/** cli.DRAG_JUDGED: a change of source frame is read alone once this many motions are judged there. */
export const DRAG_JUDGED = 10
/** cli.BARE, BARE_WINDOW, OFF; seam.SEEN */
export const BARE = 15
export const BARE_WINDOW = 15
export const OFF = 1.0
export const SEEN = 1.0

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
 * `edgeDeep`: the edge counts from this depth, px. `heldShare`: the fallback, a shot that holds MORE than this share of
 * its outputs between source frames plays as the original (the lead's rule; Infinity: never).
 * The fill at the edge (cli `fill`: the frame's own edge or the neighbours') and the hold of the track at its end knots
 * (cli `ends`) change PIXELS, not this decision: they are the renderer's and the track's (step 10), not read here.
 * The reference's `held_run` (a run of held outputs that falls back) is never on there and is not ported: `run` is
 * reported. */
export type Policy = Readonly<Record<Check, Act> & { edgeDeep: number, heldShare: number, dragEverywhere: boolean }>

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

/** cli.Policy.skips: whether any check holds outputs (then the share made up and nothing to gain read every row). */
export const skips = (p: Policy) => CHECKS.some((c) => p[c] === 'skip')

/** One fill piece of an output's edge (seam.Seam.pieces' [m, side, start, depth, reading, mismatch]): its side (left,
 * right, top, bottom), how deep it reaches (px), how far it sits off the frame it continues at the seam (px, null where
 * it cannot be read) and its mismatch there (codes). */
export type Piece = { side: 0 | 1 | 2 | 3, depth: number, reading: number | null, mismatch: number }
/** An output's edge readings (cli `_bare` of the strip no frame shows: the most pixels in one BARE_WINDOW px square,
 * their count, how deep they reach; and the fill pieces). The tab has none yet: an output without is never flagged. */
export type Edge = { bare: readonly [number, number, number], pieces: readonly Piece[] }
/** One output in order, as moved: moved.ts's Output with its edge readings, and a fault of its own (the card's
 * dragged pair missing where a call closes, or given where none does): a policy that holds outputs holds it for that,
 * with these words. Its pair, if any, is not read. */
export type Input = Output & { edge?: Edge, fault?: string }

const SIDES = ['left', 'right', 'top', 'bottom'] as const
/** cli.edge: why the edge of one output is not continued at `deep` px or more, or undefined. `tau`: the shot's noise
 * in codes (the seam's). */
export const edgeOf = (e: Edge | undefined, tau: number, deep: number) => {
  if (!e) return undefined
  const [most, count, depth] = e.bare
  if (most > BARE && depth >= deep) return `${most} pixels in a ${BARE_WINDOW} px square at the frame's edge (${count} in all, ${depth} px deep) that no frame of the shot shows, in one output, over ${BARE}`
  let q: Piece | undefined
  // max(hit, key=reading): the first of the largest
  for (const p of e.pieces) if (p.depth >= deep && p.reading !== null && p.reading > OFF && p.mismatch > SEEN * tau && (!q || p.reading > q.reading!)) q = p
  return q && `a frame filled in at the ${SIDES[q.side]} edge, ${q.depth} px deep, sits ${pyFixed(q.reading!, 1)} px off the frame it continues at the seam, in one output, over ${pyFixed(OFF, 1)} px`
}

type Bound = { check: Check, key: (typeof PATCHES)[number]['key'] | 'carried blob', bound: number, says: (v: number) => string }
const CHECK_OF: Record<(typeof PATCHES)[number]['key'], Check> = {
  'blob': 'blob', 'stuck blob': 'stuck', 'torn twice': 'torn', 'torn blob': 'torn', 'carried lasting': 'carried', 'border blob': 'torn',
}
/** cli._held's bounds of one output, in its order, with its words. */
const HELD: readonly Bound[] = [
  { check: 'blob', key: 'blob', bound: BLOB, says: (v) => `a patch of ${v} made up pixels in a ${WINDOW} px window of this output, over ${BLOB}` },
  { check: 'stuck', key: 'stuck blob', bound: BLOB, says: (v) => `a patch of ${v} pixels held in place though the frames show them moving, in a ${WINDOW} px window of this output, over ${BLOB}` },
  { check: 'torn', key: 'torn blob', bound: TORN_ONCE, says: (v) => `a tear of ${v} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of this output, over ${TORN_ONCE}` },
  { check: 'torn', key: 'torn twice', bound: TORN, says: (v) => `a tear of ${v} pixels held in place though a frame shows them moving, in a ${WINDOW} px window of this output and of one shown within ${PERSIST} frames, over ${TORN}` },
  { check: 'carried', key: 'carried blob', bound: CARRIED, says: (v) => `a drawing of ${v} pixels moved though the frames show it holding still, in a ${WINDOW} px window of this output, over ${CARRIED}` },
  { check: 'torn', key: 'border blob', bound: BORDER, says: (v) => `a moving drawing torn at the frame's edge: ${v} pixels in the rows its track brings in that the other frame does not show, in a ${WINDOW} px window of this output, over ${BORDER}` },
]
/** cli._patch(row, False, policy): the first patch bound crossed among the checks the policy sets to 'shot'. */
export const patchFor = (made: Row | Scores, p: Policy) => {
  for (const b of PATCHES) if (p[CHECK_OF[b.key]] === 'shot' && made[b.key] > b.bound) return { check: CHECK_OF[b.key], why: b.says(made[b.key]) }
  return undefined
}
/** cli._held: the first bound of a check the policy sets to 'skip' that the row, as if shown, crosses. */
export const heldFor = (row: Row, p: Policy) => {
  for (const b of HELD) if (p[b.check] === 'skip' && row[b.key] > b.bound) return { check: b.check, why: b.says(row[b.key]) }
  return undefined
}
/** cli._taken: the words of a change of source frame read alone as taken back, or undefined. */
export const takenSays = (taken: number, judged: number) =>
  judged >= DRAG_JUDGED && taken > DRAGGED * judged ? `${taken} of the ${judged} motions at this change of frame are taken back by the next frame, over ${pyPercent(DRAGGED, 0)}` : undefined
/** The fallback's words (cli._fallback's, over the outputs between source frames as the lead counts them). */
export const fallbackSays = (held: number, between: number, share: number) => `${held} of its ${between} outputs between source frames held, over ${pyPercent(share, 0)}`

/** Why an output is held. 'fault': the card's dragged pair was wrong there (`Input.fault`). */
export type Held = { k: number, t: number, check: Check | 'fault', why: string, row?: Row }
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
  /** the changes of source frame were read alone (a 'skip' dragged in a shot over the share, or dragEverywhere) */
  local: boolean
  /** it would convert, and fell back by `heldShare` */
  fell: boolean
}

/** Whether a stop found on the outputs so far is the stop of the whole attempt: no hold before it depends on a later
 * output. Only the changes read alone do (their share is the whole shot's, and a change holds the outputs of the frame
 * before it), and only the running values (`torn twice`, `carried lasting`) read what is held. */
export const causal = (p: Policy) => p.dragged !== 'skip' || (p.torn !== 'shot' && p.carried !== 'shot')

const isWhole = (t: number) => t === Math.floor(t)

/** The decision of one moved attempt under a policy, from its outputs in order as moved (every output, whatever is
 * held), as policy.py `derive` decides it with the reference's words:
 * - a change of source frame, with (taken back b, judged j) where its call closes, is taken back when j >= DRAG_JUDGED
 *   and b > DRAGGED j; under a 'skip' dragged, in a shot over the share dragged (or in every shot), it holds every
 *   output between whole instants of both its frames, after the fact (the outputs of the frame before it were made
 *   before it could be read);
 * - each row is made with the running values of the outputs SHOWN; a 'shot' check is asked of it before any hold
 *   (cli._patch, then the first flagged edge): the attempt stops there, refused;
 * - else the output is held for its fault, its edge ('skip'), `_held`'s first 'skip' bound, or a change taken back;
 *   a whole instant only for its fault or its edge (it has no row);
 * - at the end: cli.problem (the 'shot' patches, then the share dragged if 'shot', then the share made up over the
 *   frame, of every row as moved when a check skips), the first flagged edge if 'shot', nothing to gain (the shown
 *   rows' change over every row as moved when a check skips), then the lead's fallback.
 * `count`: the shot's frames; `tau`: its noise in codes (the edge's). A shot with outputs but no row (every one at a
 * whole instant) is 'moved' as the reference has it (`moved[1] and ...`: no test): each output there is its source
 * frame, so the shot shows the original either way, and the verdicts stay the reference's. */
export const decide = (shot: { count: number, tau?: number }, outputs: readonly Input[], p: Policy): Judged => {
  const { count } = shot, tau = shot.tau ?? 0
  const holds = skips(p)
  // every change, read on the outputs as moved: its frame m (that of the two outputs before the one it closes at)
  let all = [0, 0] as [number, number]
  const taken = new Map<number, string>()
  outputs.forEach((o, k) => {
    if (!o.drag || o.fault) return
    all = [all[0] + o.drag[0], all[1] + o.drag[1]]
    const why = k > 0 ? takenSays(o.drag[0], o.drag[1]) : undefined
    if (why) taken.set(nearest(outputs[k - 1]!.t, count), why)
  })
  const over = all[1] >= JUDGED && all[0] / Math.max(all[1], 1) > DRAGGED
  const local = p.dragged === 'skip' && (p.dragEverywhere || over)

  const rows: Row[] = [], aside: Row[] = [], held: Held[] = []
  let state: Running = START, dragged = 0, judged = 0, edge: string | undefined, at: number | undefined
  // the rows held for a change not yet read, set aside once it is (made_up's `gone`, put when the change closes)
  let later: Row[] = []
  const hold = (h: Held, now: boolean) => {
    held.push(h)
    if (h.row) (now ? aside : later).push(h.row)
  }
  for (let k = 0; k < outputs.length; k++) {
    const o = outputs[k]!, t = o.t
    if (o.drag && !o.fault) {
      dragged += o.drag[0]
      judged += o.drag[1]
      aside.push(...later)
      later = []
    }
    const e = edgeOf(o.edge, tau, p.edgeDeep)
    if (e && p.edge === 'shot') edge ??= e
    const fault = o.fault !== undefined && holds ? o.fault : undefined
    if (o.fault !== undefined && !holds) throw new Error(`the output at ${t}: ${o.fault}`)
    if (isWhole(t)) {
      if (fault !== undefined) hold({ k, t, check: 'fault', why: fault }, true)
      else if (e && p.edge === 'skip') hold({ k, t, check: 'edge', why: e }, true)
      continue
    }
    const c: Counts | undefined = o.counts
    if (!c) throw new Error(`no counts for the output at ${t}`)
    const n = nearest(t, count)
    const next = shownOf(state, t, n, c)
    const row = rowOf(t, c, next)
    if (patchFor(row, p) ?? edge) {
      rows.push(row)
      state = next
      at = k
      break
    }
    const before = local ? taken.get(n - 1) : undefined, after = local ? taken.get(n) : undefined
    const h: Omit<Held, 'k' | 't' | 'row'> | undefined = (fault !== undefined ? { check: 'fault', why: fault } : undefined)
      ?? (e && p.edge === 'skip' ? { check: 'edge', why: e } : undefined)
      ?? heldFor(row, p)
      ?? (before ? { check: 'dragged', why: before } : after ? { check: 'dragged', why: after } : undefined)
    if (h) {
      hold({ k, t, ...h, row }, !(h.check === 'dragged' && !before))
      continue
    }
    rows.push(row)
    state = next
  }
  aside.push(...later)

  const scores = scoresOf(rows, state, dragged, judged)
  const every = [...rows, ...aside]
  const madeUp = holds ? pySum(every.map((r) => r['made up'])) / Math.max(every.length, 1) : scores['made up']
  const rowsN = holds ? every.length : rows.length
  const changes = rowsN ? (0 + scores.moved * rows.length) / rowsN : undefined
  const marked = new Set(held.map((h) => h.t))
  let run = 0, longest = 0
  for (const o of outputs) {
    run = marked.has(o.t) || (run && isWhole(o.t)) ? run + 1 : 0
    longest = Math.max(longest, run)
  }
  const between = outputs.filter((o) => !isWhole(o.t)).length
  // cli._attempt: problem(made, policy), then edged(); a stop always has words here (its row's patch is the scores', its
  // edge is `edge`), so nothing to gain is never asked after one. `refuse`: the check set to 'shot' that refused it.
  const patch = patchFor(scores, p)
  const [refuse, wrong]: [Check | undefined, string | undefined] = patch ? [patch.check, patch.why]
    : p.dragged === 'shot' && scores.judged >= JUDGED && scores.dragged > DRAGGED ? ['dragged', draggedSays(scores.dragged)]
    : madeUp > WHOLE ? [undefined, wholeSays(madeUp)]
    : edge ? ['edge', edge]
    : [undefined, changes !== undefined && changes < IDENTITY ? gainSays(changes) : undefined]
  if (at !== undefined && wrong === undefined) throw new Error('the stop fired and the scores pass')
  const fell = wrong === undefined && between > 0 && held.length > p.heldShare * between
  const why = wrong ?? (fell ? fallbackSays(held.length, between, p.heldShare) : undefined)
  const base = { stop: at === undefined ? undefined : rows.length - 1, at, refuse, rows, scores, held, aside, run: longest, local, fell }
  if (why === undefined) return { verdict: 'moved', why: 'moved', lines: [], ...base }
  const lines = [`moved ruled out: ${why}`, ...(scores['carried lasting'] > CARRIED ? [DOOR] : [])]
  return { verdict: 'repeat', why: `refused: ${why}`, lines, ...base }
}
