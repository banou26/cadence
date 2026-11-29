import { describe, expect, it } from 'vite-plus/test'

import type { Job } from '../../src/play/queue.ts'
import type { Record, Shot } from '../../src/record/index.ts'

import { TUNE, dueOf, shotAt, timelineOf } from '../../src/play/queue.ts'
import { outputsIn } from '../../src/record/index.ts'
import { nearest, timeOf } from '../../src/record/timeline.ts'
import { rulesOf, simulate, STEP } from './sim.ts'

// The checker's own tests of the contract with a record that grows (check-ahead1): whatever the moment an entry comes,
// a shot of the whole record is shown in one mode, and at every join of frames not analysed to a converted shot and
// back every source frame is shown once, in order, at its own instant. The shots are told by their frames in the
// whole record, not by the timeline's index (a gap split by an entry moves the indices after it).

const fast = (job: Job) =>
  job.do === 'read' ? 12 * (job.to - job.from + 1) + (job.seek ? 300 : 0)
    : job.do === 'make' ? { source: 4, pan: 5, zoom: 8 }[job.picture.kind] : 0
// a slower producer: reads near their budget, so that an entry finds it reading, on trial or making
const slow = (job: Job) =>
  job.do === 'read' ? 14 * (job.to - job.from + 1) + (job.seek ? 300 : 0)
    : job.do === 'make' ? { source: 5, pan: 6, zoom: 8 }[job.picture.kind] : 0

const FRAMES = 360
// a source shot, a moved pan, two source shots, a moved zoom, a source shot
const CUTS: [number, number, boolean, 'translation' | 'similarity'][] = [
  [0, 39, false, 'translation'], [40, 135, true, 'translation'], [136, 159, false, 'translation'],
  [160, 183, false, 'translation'], [184, 291, true, 'similarity'], [292, 359, false, 'translation'],
]
const shotOf = ([a, b, moved, model]: typeof CUTS[number]): Shot => {
  const { first, outputs } = outputsIn(a, b, FRAMES, STEP)
  const base = { frames: [a, b] as [number, number], first, outputs }
  if (!moved) return { ...base, verdict: 'repeat' }
  const track = { model, support: 0.1, size: [1080, 1920] as [number, number], frames: b - a + 1, matrices: new Float64Array(9 * (b - a + 1)) }
  return { ...base, verdict: 'moved', moved: { tau: 3 / 255, tracks: [track], lead: 0 } }
}
const SHOTS = CUTS.map(shotOf)
const recordOf = (shots: Shot[]): Record => ({
  kind: 'cadence-record', version: 2, made: { by: 'tab', commit: '', run: '' }, media: { name: 'x', first: 0, frames: FRAMES, size: [1080, 1920] },
  fpsIn: [24000, 1001], fpsOut: [60000, 1001], shots,
})
const WHOLE = timelineOf(recordOf(SHOTS))
const OUTPUTS = WHOLE.shots.at(-1)!.first + WHOLE.shots.at(-1)!.outputs
/** the whole record's shot an output belongs to */
const shotOfOutput = (k: number) => shotAt(WHOLE, k)

type Run = ReturnType<typeof simulate>

/** What the contract asks of a run, in one epoch: every output due shows the picture its time names, a converted
 * output or the source frame nearest its time; each shot of the whole record in one mode; every source frame of a
 * shot shown at source timing on the screen once, in order, none missing. Returns the mode each whole shot had. */
const contract = (r: Run, epoch = 1, from = 0) => {
  const out: string[] = [...rulesOf(r)]
  const modes = new Map<number, string>()
  const screen = r.screen.filter((s) => s.epoch === epoch && s.head >= from && s.head < OUTPUTS)
  let lastFrame = -1, lastHead = -1
  const frames: number[] = []
  for (const s of screen) {
    if (!s.on) { out.push(`output ${s.head}: nothing on the screen`); continue }
    const p = s.on
    if (!(p.k0 <= s.head && s.head < p.k1)) { out.push(`output ${s.head}: picture ${p.k0}..${p.k1} on the screen`); continue }
    const shot = shotOfOutput(s.head)
    const mode = p.kind === 'source' ? 'source' : 'convert'
    if (modes.has(shot) && modes.get(shot) !== mode) out.push(`whole shot ${shot} in two modes (output ${s.head})`)
    modes.set(shot, mode)
    if (p.kind === 'source') {
      const want = nearest(timeOf(s.head, STEP), FRAMES)
      if (p.frame !== want) out.push(`output ${s.head}: frame ${p.frame} where its instant names ${want}`)
      if (s.head !== lastHead && p.frame !== lastFrame) {
        if (p.frame! < lastFrame) out.push(`frame ${p.frame} after ${lastFrame}`)
        frames.push(p.frame!)
        lastFrame = p.frame!
      }
    }
    lastHead = s.head
  }
  // every source frame of the outputs shown at source timing: once each
  const wanted = new Set<number>()
  const seenHeads = new Set(screen.map((s) => s.head))
  for (const k of seenHeads) if (modes.get(shotOfOutput(k)) === 'source') wanted.add(nearest(timeOf(k, STEP), FRAMES))
  if (new Set(frames).size !== frames.length) out.push('a source frame shown twice')
  for (const f of wanted) if (!frames.includes(f)) out.push(`frame ${f} never shown`)
  // and no output of the run's range went unseen
  for (let k = Math.max(from, screen[0]?.head ?? from); k < OUTPUTS; k++) if (!seenHeads.has(k)) { out.push(`output ${k} never on the screen`); break }
  return { out, modes }
}

const entryAt = (at: number, shot: Shot) => ({ at, do: 'entry' as const, shot })

describe('a record that grows, the checker\'s contract', () => {
  it('a whole record and an empty one: the contract holds, every frame once at its instant', () => {
    for (const t of [WHOLE, timelineOf(recordOf([]))]) {
      const r = simulate(t, { cost: fast })
      const c = contract(r)
      expect(c.out).toEqual([])
      expect(r.q.totals.late).toBe(0)
    }
  })

  it('an entry for each moved shot swept over the moment the producer reaches it: one mode whole, frames once', () => {
    const start = simulate(timelineOf(recordOf([])), { cost: fast }).firstPicture[0]!.shownAt!
    for (const cost of [fast, slow]) {
      for (const i of [1, 4]) {
        const reach = start + dueOf(WHOLE, SHOTS[i]!.first - TUNE.lead)
        const seen = new Set<string>()
        for (let d = -400; d <= 400; d += 9) {
          const r = simulate(timelineOf(recordOf([])), { cost, events: [entryAt(reach + d, SHOTS[i]!)] })
          const c = contract(r)
          expect(c.out, `shot ${i} entry at ${d} ms`).toEqual([])
          expect([r.q.totals.late, r.q.totals.dropped], `shot ${i} entry at ${d} ms`).toEqual([0, 0])
          const as = r.entered[0]!.as
          seen.add(as)
          // taken: decided as any shot, converted by the fast producer (the slow one may fall back, whole, behind);
          // kept: the whole shot at source timing, never decided in this epoch
          const decided = r.q.decisions.filter((x) => x.a === SHOTS[i]!.frames[0])
          if (as === 'kept') expect([c.modes.get(i), decided.length], `shot ${i} entry at ${d} ms`).toEqual(['source', 0])
          else if (cost === fast) expect(c.modes.get(i), `shot ${i} entry at ${d} ms`).toBe('convert')
          else expect(decided.map((x) => (x.mode === 'convert' ? 'convert' : `source ${x.why}`)), `shot ${i} entry at ${d} ms`).toEqual([c.modes.get(i) === 'convert' ? 'convert' : 'source behind'])
        }
        // the sweep saw both sides of the race
        expect([...seen].sort()).toEqual(['kept', 'taken'])
      }
    }
  })

  it('an entry while its shot is on the screen at source timing changes nothing', () => {
    const start = simulate(timelineOf(recordOf([])), { cost: fast }).firstPicture[0]!.shownAt!
    const mid = start + dueOf(WHOLE, SHOTS[1]!.first + 40)
    const plain = simulate(timelineOf(recordOf([])), { cost: fast })
    const r = simulate(timelineOf(recordOf([])), { cost: fast, events: [entryAt(mid, SHOTS[1]!)] })
    expect(r.entered[0]!.as).toBe('kept')
    expect(contract(r).out).toEqual([])
    // the same pictures as with no entry at all
    expect(r.shown.map((s) => [s.picture.k0, s.picture.frame])).toEqual(plain.shown.map((s) => [s.picture.k0, s.picture.frame]))
  })

  it('entries out of order, two in one gap, and the shot between them: every join holds', () => {
    // the zoom's entry first, then the pan's, then the source shots between: all before the producer
    const events = [entryAt(10, SHOTS[4]!), entryAt(20, SHOTS[1]!), entryAt(30, SHOTS[3]!), entryAt(40, SHOTS[2]!)]
    const r = simulate(timelineOf(recordOf([SHOTS[0]!])), { cost: fast, events })
    expect(r.entered.map((e) => e.as)).toEqual(['taken', 'taken', 'taken', 'taken'])
    const c = contract(r)
    expect(c.out).toEqual([])
    expect([c.modes.get(1), c.modes.get(4)]).toEqual(['convert', 'convert'])
    // the same pictures as the whole record shows
    const all = simulate(WHOLE, { cost: fast })
    expect(r.shown.map((s) => [s.picture.k0, s.picture.k1, s.picture.kind])).toEqual(all.shown.map((s) => [s.picture.k0, s.picture.k1, s.picture.kind]))
  })

  it('an entry that runs over a shot the record holds is never placed: the timeline stays one cover of the frames', () => {
    const over = shotOf([100, 150, true, 'translation'])
    const r = simulate(timelineOf(recordOf([SHOTS[0]!, SHOTS[2]!])), { cost: fast, events: [entryAt(10, over), { at: 4000, do: 'seek', to: 500 }] })
    expect(r.entered[0]!.as).toBe('kept')
    let next = 0
    for (const s of r.q.t.shots) {
      expect(s.a).toBe(next)
      next = s.b + 1
    }
    expect(next).toBe(FRAMES)
    expect(r.q.decisions.some((x) => x.a === 100)).toBe(false)
    expect(contract(r, 2, outputAtMs(500)).out).toEqual([])
  })

  it('a seek into a stored shot whose entry came before the seek converts it from the seek on', () => {
    const due = dueOf(WHOLE, SHOTS[4]!.first)
    // the entry kept (it came after the producer passed), placed at the seek into its middle
    const r = simulate(timelineOf(recordOf([])), { cost: fast, events: [entryAt(due + 2500, SHOTS[4]!), { at: due + 3000, do: 'seek', to: due + 600 }] })
    expect(r.entered[0]!.as).toBe('kept')
    const c = contract(r, 2, outputAtMs(due + 600))
    expect(c.out).toEqual([])
    expect(c.modes.get(4)).toBe('convert')
  })

  it('an entry during the buffering after a seek into its frames: taken, converted from the seek on', () => {
    const due = dueOf(WHOLE, SHOTS[4]!.first)
    const r = simulate(timelineOf(recordOf([])), { cost: fast, events: [{ at: 1000, do: 'seek', to: due + 600 }, entryAt(1001, SHOTS[4]!)] })
    expect(r.entered[0]!.as).toBe('taken')
    const c = contract(r, 2, outputAtMs(due + 600))
    expect(c.out).toEqual([])
    expect(c.modes.get(4)).toBe('convert')
  })
})

const outputAtMs = (ms: number) => {
  let k = 0
  while (dueOf(WHOLE, k + 1) <= ms) k++
  return k
}
