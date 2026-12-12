import { describe, expect, it } from 'vite-plus/test'

import type { Job } from '../../src/play/queue.ts'
import type { Record, Shot } from '../../src/record/index.ts'

import { TUNE, dueOf, enter, queueOf, switchTo, timelineOf } from '../../src/play/queue.ts'
import { playOf, START } from '../../src/play/setting.ts'
import { outputsIn, parse, stringify, withShot } from '../../src/record/index.ts'
import { measuredOf } from '../../src/analyse/measured.ts'
import { emptyOf } from '../../src/analyse/store.ts'
import { entryOf } from '../../src/analyse/oracle.ts'
import { handRecord } from '../readings.ts'
import { rulesOf, simulate, STEP } from './sim.ts'

// A record that grows (analysis1 spec 6.3): the analyst's entries arrive while the player plays. An entry the producer
// has not reached takes its place and is decided as any shot; one for frames it has reached or passed changes nothing
// until the next seek; frames no entry covers are shown at source timing, decided only as far as the lead goes.

const fast = (job: Job) =>
  job.do === 'read' ? 12 * (job.to - job.from + 1) + (job.seek ? 300 : 0)
    : job.do === 'make' ? { source: 4, pan: 5, zoom: 8 }[job.picture.kind] : 0

// shots of 48, 96 (moved), 24, 96 (moved, a zoom), 48 frames
const CUTS: [number, number, boolean, 'translation' | 'similarity'][] = [[0, 47, false, 'translation'], [48, 143, true, 'translation'], [144, 167, false, 'translation'], [168, 263, true, 'similarity'], [264, 311, false, 'translation']]
const FRAMES = 312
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
const whole = () => timelineOf(recordOf(SHOTS))
const empty = () => timelineOf(recordOf([]))
const shownOf = (r: ReturnType<typeof simulate>) => r.shown.map((s) => [s.picture.k0, s.picture.k1, s.picture.kind])
const modesOf = (r: ReturnType<typeof simulate>, a: number) => r.q.decisions.filter((d) => d.a === a).map((d) => d.mode)

describe('a record that grows', () => {
  it('each arriving measured shot takes the current setting, including a shot pending until the next seek', () => {
    const full = parse(JSON.stringify(handRecord()))
    const start = measuredOf(full)
    const q = queueOf(timelineOf(start))
    const moved = full.shots[1]!, tried = full.shots[0]!
    const whole = playOf(start, { ...START, value: 'whole' })
    expect(enter(q, moved, whole.of)).toBe('taken')
    expect(q.t.shots.find((s) => s.a === moved.frames[0])!.wants).toBe('source')
    q.gapAt = 1
    expect(enter(q, tried, whole.of)).toBe('kept')
    expect(whole.numbers).toMatchObject({ tried: 2, converted: 0 })
    for (const value of ['keep', 'none', 'skip', 'whole', 'keep', 'skip'] as const) {
      const current = playOf(start, { ...START, value })
      switchTo(q, current.of, 0)
      const expected = playOf(full, { ...START, value })
      expect(q.t.shots.slice(0, 2).map((s) => s.entry?.verdict)).toEqual(expected.shots.slice(0, 2).map((s) => s.verdict))
      expect(q.t.shots[1]!.held?.size ?? 0).toBe(expected.shots[1]!.moved?.held?.length ?? 0)
      expect(current.numbers).toEqual(expected.numbers)
      current.of(moved)
      current.of(tried)
      expect(current.numbers).toEqual(expected.numbers)
    }
  })

  it('an analyst using a measured reference preserves its policy and refused attempts when reopening', () => {
    const full = parse(JSON.stringify(handRecord()))
    let start = emptyOf(full, undefined)
    expect([start.attempts, start.policy]).toEqual([0, full.policy])
    for (const s of full.shots) start = withShot(start, entryOf(s))
    const saved = parse(stringify(start))
    expect(saved.attempts).toBe(2)
    expect(saved.shots[0]!.tried).toEqual(full.shots[0]!.tried)
    expect(entryOf(full.shots[0]!, true).tried).toBeUndefined()
    for (const value of ['skip', 'keep', 'whole', 'none'] as const) {
      expect(playOf(saved, { ...START, value }).numbers).toEqual(playOf(full, { ...START, value }).numbers)
    }
  })

  it('turning conversion back on restores shots analysed before and during No conversion, including pending shots', () => {
    const record = recordOf([])
    const q = queueOf(timelineOf(record))
    const off = playOf(record, { ...START, value: 'none' }).of
    const on = playOf(record, START).of
    const pan = SHOTS[1]!, zoom = SHOTS[3]!
    expect(enter(q, pan)).toBe('taken')
    switchTo(q, off, 0)
    expect(q.t.shots.find((s) => s.a === pan.frames[0])?.wants).toBe('source')
    q.shot = q.t.shots.length
    expect(enter(q, zoom, off)).toBe('kept')
    switchTo(q, on, 0)
    const kinds = () => q.t.shots.filter((s) => !s.gap).map((s) => s.kind)
    expect(kinds()).toEqual(['pan', 'zoom'])
    switchTo(q, off, 0)
    expect(kinds()).toEqual(['source', 'source'])
    switchTo(q, on, 0)
    expect(kinds()).toEqual(['pan', 'zoom'])
  })

  it('a shot added while conversion is off is played as source until the switch', () => {
    const record = recordOf([])
    const q = queueOf(timelineOf(record))
    const pan = SHOTS[1]!
    expect(enter(q, pan, playOf(record, { ...START, value: 'none' }).of)).toBe('taken')
    expect(q.t.shots[1]!.kind).toBe('source')
    switchTo(q, playOf(record, START).of, 0)
    expect(q.t.shots[1]!.kind).toBe('pan')
  })

  it('nothing in it: one gap, every frame shown at source timing, decided only as far as the lead', () => {
    const r = simulate(empty(), { cost: fast })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.late).toBe(0)
    expect(r.q.decisions).toEqual([])
    expect(new Set(r.shown.map((s) => s.picture.kind))).toEqual(new Set(['source']))
    // no picture is given more than the lead (and one frame's outputs) ahead of the play head
    for (const m of r.makes) if (m.job.do === 'make') expect(m.job.picture.k0 - m.head).toBeLessThan(TUNE.lead + 3)
    // each frame one picture: given a frame at a time, a frame's outputs are never cut in two
    const frames = r.makes.flatMap((m) => (m.job.do === 'make' ? [m.job.picture.frame] : []))
    expect(new Set(frames).size).toBe(frames.length)
  })

  it('in a gap the producer reads ahead as the store allows, and a seek back in it starts at the picture its time names', () => {
    const r = simulate(empty(), { cost: fast, events: [{ at: 4000, do: 'seek', to: 1000 }] })
    expect(rulesOf(r)).toEqual([])
    expect([r.q.totals.late, r.q.totals.dropped]).toEqual([0, 0])
    // while it waits for the play head, the producer reads ahead of the pictures it has given, as far as the store holds
    let highest = -1, ahead = 0
    for (const j of r.jobs) {
      if (j.do === 'read' && j.seek) highest = -1
      if (j.do === 'make') highest = Math.max(highest, j.picture.hi)
      // (the stream's tail is read in one range anyway)
      if (j.do === 'read' && highest >= 96 && j.to < FRAMES - 32) ahead = Math.max(ahead, j.to - highest)
    }
    expect(ahead).toBeGreaterThanOrEqual(16)
    // after the seek back to 1 s, the first picture shown is the one of output 60
    const after = r.shown.filter((s) => s.epoch === 2)
    expect(after[0]!.picture.k0).toBeLessThanOrEqual(60)
    expect(after[0]!.picture.k1).toBeGreaterThan(60)
  })

  it('every entry in before the producer reaches it: the pictures and modes of the whole record', () => {
    const all = simulate(whole(), { cost: fast })
    // the first shot in the record at the start, the others arriving as the producer begins
    const grown = simulate(timelineOf(recordOf(SHOTS.slice(0, 1))), { cost: fast, events: SHOTS.slice(1).map((shot) => ({ at: 0, do: 'entry' as const, shot })) })
    expect(rulesOf(grown)).toEqual([])
    expect(shownOf(grown)).toEqual(shownOf(all))
    expect(grown.q.decisions.map((d) => [d.a, d.mode])).toEqual(all.q.decisions.map((d) => [d.a, d.mode]))
    expect(grown.entered.map((e) => e.as)).toEqual(SHOTS.slice(1).map(() => 'taken'))
  })

  it('an entry before the producer: taken, converted; during: kept, the shot whole at source timing; after: kept', () => {
    // the moved shot 48 .. 143 is first due at output 120 (2 s): its entry as the play head stands 1.5 s before it
    const due = dueOf(whole(), SHOTS[1]!.first)
    const before = simulate(empty(), { cost: fast, events: [{ at: 300, do: 'entry', shot: SHOTS[1]! }] })
    expect(before.entered[0]!.as).toBe('taken')
    expect(modesOf(before, 48)).toEqual(['convert'])
    expect(before.shown.some((s) => s.picture.kind === 'pan')).toBe(true)
    // during: half a second before its first output is due, the producer has shown its first frames already
    const during = simulate(empty(), { cost: fast, events: [{ at: due - 500, do: 'entry', shot: SHOTS[1]! }] })
    expect(during.entered[0]!.as).toBe('kept')
    expect(rulesOf(during)).toEqual([])
    expect(modesOf(during, 48)).toEqual([])
    expect(during.shown.filter((s) => s.picture.k0 >= SHOTS[1]!.first && s.picture.k0 < SHOTS[2]!.first).every((s) => s.picture.kind === 'source')).toBe(true)
    // after: kept, and placed at the next seek, back into the shot: converted from there
    const after = simulate(empty(), { cost: fast, events: [{ at: due + 3000, do: 'entry', shot: SHOTS[1]! }, { at: due + 4000, do: 'seek', to: due + 400 }] })
    expect(after.entered[0]!.as).toBe('kept')
    expect(rulesOf(after)).toEqual([])
    expect(modesOf(after, 48)).toEqual(['convert'])
    expect(after.q.pending).toEqual([])
  })

  it('the bound: an entry is taken until the producer reaches the shot, a lead ahead of the play head', () => {
    // the producer gives a gap's pictures as far as LEAD outputs ahead of the play head: the zoom's entry (its first
    // output at k) is taken while the play head is short of k - LEAD, kept once it is past (a frame's outputs either
    // side: pictures are given a frame at a time)
    const t = whole()
    const k = SHOTS[3]!.first, lead = TUNE.lead
    const start = simulate(empty(), { cost: fast }).firstPicture[0]!.shownAt!
    const at = (head: number) => start + dueOf(t, head)
    const runs = [-14, -8, 10, 16].map((d) => simulate(empty(), { cost: fast, events: [{ at: at(k - lead + d), do: 'entry', shot: SHOTS[3]! }] }))
    for (const r of runs) {
      const e = r.entered[0]!
      expect(rulesOf(r)).toEqual([])
      if (e.head < k - lead - 3) expect([e.as, ...modesOf(r, 168)]).toEqual(['taken', 'convert'])
      else if (e.head > k - lead + 3) expect([e.as, ...modesOf(r, 168)]).toEqual(['kept'])
      else throw new Error(`the entry came at output ${e.head}, too near ${k - lead} to tell`)
    }
    expect(runs.map((r) => r.entered[0]!.as)).toEqual(['taken', 'taken', 'kept', 'kept'])
  })
})
