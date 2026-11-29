/// <reference types="node" />
import { describe, expect, it } from 'vite-plus/test'

import type { Job, Now } from '../../src/play/queue.ts'

import { TUNE, dueOf, made, next, outputAt, outputs, picturesOf, project, queueOf, readDone, refresh, timelineOf as ofRecord } from '../../src/play/queue.ts'
import { parse } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'
import { rulesOf, simulate, timelineOf } from './sim.ts'

// One mode a shot, never a picture out of order, never a late picture shown as on time, a seek on the picture its time
// names (check-play1): held output by output on what the screen holds at each refresh of the simulated display.

const fast = (job: Job) =>
  job.do === 'read' ? 12 * (job.to - job.from + 1) + (job.seek ? 300 : 0)
    : job.do === 'make' ? { source: 4, pan: 5, zoom: 8 }[job.picture.kind] : 0

const SHOTS = [
  { frames: 48 },
  { frames: 96, wants: 'convert' as const, kind: 'pan' as const },
  { frames: 24 },
  { frames: 96, wants: 'convert' as const, kind: 'zoom' as const },
  { frames: 48 },
]
const t = timelineOf(SHOTS)

type Run = ReturnType<typeof simulate>

/** The outputs whose first refresh found another picture than their own on the screen (a picture held over, or none). */
const held = (r: Run) => {
  const first = new Map<string, boolean>()
  const end = outputs(r.q.t)
  for (const s of r.screen) {
    if (s.head >= end) continue
    const key = `${s.epoch}:${s.head}`
    if (!first.has(key)) first.set(key, !!s.on && s.on.k0 <= s.head && s.head < s.on.k1)
  }
  return [...first.values()].filter((own) => !own).length
}

/** Every output the screen did not show with its own picture is counted: late, dropped or unreadable. */
const accounted = (r: Run) => {
  const { late, dropped, unreadable } = r.q.totals
  return { held: held(r), counted: late + dropped + unreadable }
}

/** Each make's slot holds no picture of the same epoch that is still ahead of the play head. */
const slotsShared = (r: Run) => {
  const owner = new Map<number, { epoch: number, k1: number }>()
  const out: string[] = []
  for (const m of r.makes) {
    if (m.job.do !== 'make') continue
    const was = owner.get(m.job.slot)
    if (was && was.epoch === m.job.epoch && was.k1 > m.head) out.push(`slot ${m.job.slot} given to ${m.job.picture.k0} while ${was.k1 - 1} is ahead`)
    owner.set(m.job.slot, { epoch: m.job.epoch, k1: m.job.picture.k1 })
  }
  return out
}

/** A queue on `t` driven by hand: reads done at once, up to its first make. */
const firstMake = (c: Now) => {
  const q = queueOf(t)
  for (;;) {
    const job = next(q, c)
    if (job.do === 'read') { readDone(q, job, []); continue }
    if (job.do !== 'make') throw new Error(`no make: ${job.do}`)
    return { q, job }
  }
}

describe('the contract of the player, output by output', () => {
  it('a shot slowing in its middle stays converted to its end: the screen never holds a source picture of it, each held output counted', () => {
    const turn = dueOf(t, t.shots[1]!.first + 60)
    const slowing = (job: Job, now: number) => (job.do === 'make' && job.picture.kind === 'pan' && now > turn ? 22 : fast(job))
    const r = simulate(t, { cost: slowing })
    expect(rulesOf(r)).toEqual([])
    const s = t.shots[1]!
    const inShot = r.screen.filter((x) => x.head >= s.first && x.head < s.first + s.outputs && x.on?.shot === 1)
    expect(inShot.length).toBeGreaterThan(100)
    expect(inShot.filter((x) => x.on!.kind === 'source')).toEqual([])
    const a = accounted(r)
    expect(a.held).toBeGreaterThan(10)
    expect(a.held).toBeLessThanOrEqual(a.counted)
  })

  it('the same with the GPU behind the producer: issued at once, done late', () => {
    const turn = dueOf(t, t.shots[3]!.first + 30)
    const r = simulate(t, {
      cost: (job) => (job.do === 'make' ? 1 : fast(job)),
      gpu: (job) => (job.do === 'make' && job.picture.kind === 'zoom' && dueOf(t, job.picture.k0) > turn ? 25 : 2),
    })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.filter((x) => x.shot === 3).map((x) => x.mode)).toEqual(['convert'])
    const a = accounted(r)
    expect(a.held).toBeGreaterThan(10)
    expect(a.held).toBeLessThanOrEqual(a.counted)
  })

  it('a picture finished 5 ms after its output is due is counted late, though it is shown within its output', () => {
    const { q, job } = firstMake({ now: 0, playing: false, buffering: true })
    if (job.do !== 'make') throw new Error('no make')
    made(q, job, { now: dueOf(t, job.picture.k0) + 5, playing: true, buffering: false })
    expect(q.totals.late).toBe(1)
    expect(q.totals.latest).toBeCloseTo(5)
  })

  it('every output not shown with its own picture is counted: a stall, a slow shot, refused frames, seeks', () => {
    let stalled = false
    const runs = [
      simulate(t, { cost: fast }),
      simulate(t, { cost: (job, now) => { if (job.do !== 'make' || now < 3000 || stalled) return fast(job); stalled = true; return 900 } }),
      simulate(t, { cost: fast, refuse: new Set([t.shots[0]!.a + 20, t.shots[4]!.a + 5]) }),
      simulate(t, { cost: fast, events: [{ at: 2500, do: 'seek', to: dueOf(t, t.shots[3]!.first + 40) }, { at: 5000, do: 'seek', to: dueOf(t, t.shots[1]!.first) }] }),
    ]
    const got = runs.map((r) => ({ rules: rulesOf(r), ...accounted(r) }))
    expect(got[0]).toEqual({ rules: [], held: 0, counted: 0 })
    for (const g of got) {
      expect(g.rules).toEqual([])
      expect(g.held).toBeLessThanOrEqual(g.counted)
    }
    expect(got[1]!.held).toBeGreaterThan(20)
  })

  it('a refresh while paused shows the picture of the output due, not the one before it', () => {
    const c: Now = { now: 0, playing: false, buffering: true }
    const q = queueOf(t)
    for (let i = 0; i < 6; i++) {
      const job = next(q, c)
      if (job.do === 'read') readDone(q, job, [])
      else if (job.do === 'make') made(q, job, c)
    }
    const second = q.pictures[1]!
    expect(second.state).toBe('made')
    const p = refresh(q, { now: dueOf(t, second.k0), playing: false, buffering: false })
    expect(p).toBe(second)
  })

  it('holds the clock at the start while the preroll is still on the GPU: nothing late', () => {
    const r = simulate(t, { cost: (job) => (job.do === 'make' ? 1 : fast(job)), gpu: (job) => (job.do === 'make' ? (job.picture.k0 < 12 ? 120 : 2) : 0) })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.counts.get(0)?.late ?? 0).toBe(0)
    expect(r.firstPicture[0]!.shownAt!).toBeGreaterThan(300 + 120)
  })

  it('a make of an older epoch that fails after a seek gives no slot twice', () => {
    const at = 2500
    // the makes issued in the last 100 ms before the seek take 200 ms, and fail
    const late = new Set<Job>()
    const r = simulate(t, {
      cost: (job, now) => {
        if (job.do !== 'make' || now >= at || now < at - 100) return fast(job)
        late.add(job)
        return 200
      },
      fail: (job) => late.has(job),
      events: [{ at, do: 'seek', to: dueOf(t, t.shots[4]!.first + 10) }],
    })
    expect(rulesOf(r)).toEqual([])
    expect(late.size).toBeGreaterThan(0)
    expect(new Set(r.q.free).size).toBe(r.q.free.length)
    expect(slotsShared(r)).toEqual([])
  })

  it('lands seeks into a moved shot\'s middle and onto a cut on the picture each names, of its shot and its mode', () => {
    const tos = [
      dueOf(t, t.shots[1]!.first + 37) + 4, dueOf(t, t.shots[3]!.first + 101) + 1, dueOf(t, t.shots[1]!.first + 150),
      dueOf(t, t.shots[1]!.first), dueOf(t, t.shots[2]!.first), dueOf(t, t.shots[3]!.first), dueOf(t, t.shots[4]!.first) + 0.5,
    ]
    const events = tos.map((to, i) => ({ at: 1500 + i * 1800, do: 'seek' as const, to }))
    const r = simulate(t, { cost: fast, events })
    expect(rulesOf(r)).toEqual([])
    tos.forEach((to, i) => {
      const first = r.shown.find((s) => s.epoch === i + 2)!
      const k = outputAt(t, to)
      expect(first.picture.k0).toBeLessThanOrEqual(k)
      expect(first.picture.k1).toBeGreaterThan(k)
      const shot = t.shots.findLastIndex((s) => s.first <= k)
      expect(first.picture.shot).toBe(shot)
      expect(first.picture.kind === 'source').toBe(t.shots[shot]!.wants === 'source')
    })
    expect(r.q.totals.late).toBe(0)
  })

  it('a seek while paused shows the picture the time names and stays paused', () => {
    const to = dueOf(t, t.shots[3]!.first + 20)
    const r = simulate(t, { cost: fast, events: [{ at: 1000, do: 'pause' }, { at: 1500, do: 'seek', to }], until: 4000 })
    const after = r.shown.filter((s) => s.epoch === 2)
    expect(after).toHaveLength(1)
    expect(after[0]!.picture.k0).toBe(outputAt(t, to))
    expect(r.screen.filter((s) => s.epoch === 2)).toEqual([])
  })
})

describe('the projection', () => {
  it('leaves GUARD ms before each due time beyond the margin: what the measured costs leave out (the round trip of a done, the refresh that shows it)', () => {
    const q = queueOf(t, {}, { read: 10, pan: 5 })
    const first = picturesOf(t, 1, 'convert')[0]!
    const need = (first.hi - first.lo + 1) * 10 + 5
    const now = dueOf(t, first.k0) - (need * TUNE.margin + 20)
    const { worst } = project(q, [first], { now, playing: true, buffering: false })
    expect(worst).toBeCloseTo(20 - TUNE.guard)
  })
})

describe('what the record says of a shot', () => {
  it('a moved shot with a homography track is shown at source timing', () => {
    const record = parse(recordText('ep'))
    const i = record.shots.findIndex((s) => s.verdict === 'moved')
    expect(ofRecord(record).shots[i]!.wants).toBe('convert')
    record.shots[i]!.moved!.tracks[0]!.model = 'homography'
    expect(ofRecord(record).shots[i]).toMatchObject({ wants: 'source', why: 'homography', kind: 'source' })
  })
})
