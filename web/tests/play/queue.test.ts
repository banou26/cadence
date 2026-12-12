/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Costs, Job } from '../../src/play/queue.ts'
import type { Value } from '../../src/play/setting.ts'

import { dueOf, enter, learn, outputAt, picturesOf, queueOf, since, switchTo, timelineOf as ofRecord } from '../../src/play/queue.ts'
import { playOf, START } from '../../src/play/setting.ts'
import { parse } from '../../src/record/index.ts'
import { nearest } from '../../src/record/timeline.ts'
import { planOf, shotOf } from '../../src/render/host.ts'
import { recordText } from '../cases.ts'
import { modeShown, restate, rulesOf, shotFor, simulate, timelineOf } from './sim.ts'

// The queue ahead of the play head, on a simulated clock: a producer doing its jobs at the costs each test gives, a
// display refreshing at 60 Hz, the viewer's pause, resume and seeks. Every rule has a test that fails without it.

// ms: a frame read 12 (a seek 300 more), a source picture 4, a pan output 5, a zoom output 8 (24.5 to 32 ms a source
// frame: real time with room)
const fast = (job: Job) =>
  job.do === 'read' ? 12 * (job.to - job.from + 1) + (job.seek ? 300 : 0)
    : job.do === 'make' ? { source: 4, pan: 5, zoom: 8 }[job.picture.kind] : 0
// a zoom output of 20 ms: 62 ms a source frame, never real time
const slowZoom = (job: Job) => (job.do === 'make' && job.picture.kind === 'zoom' ? 20 : fast(job))

const SHOTS = [
  { frames: 48 },
  { frames: 96, wants: 'convert' as const, kind: 'pan' as const },
  { frames: 24 },
  { frames: 96, wants: 'convert' as const, kind: 'zoom' as const },
  { frames: 48 },
]
const t = timelineOf(SHOTS)

describe('the queue ahead of the play head', () => {
  it('plays every moved shot converted when it fits: nothing late, every picture the one due, in order', () => {
    const r = simulate(t, { cost: fast })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.map((d) => d.mode)).toEqual(['source', 'convert', 'source', 'convert', 'source'])
    expect(r.q.totals.late).toBe(0)
    expect(r.q.totals.dropped).toBe(0)
    expect(modeShown(r, 1)).toEqual(['convert'])
    // a refresh at 60 Hz sees nearly every output at 59.94
    expect(r.q.totals.shown).toBeGreaterThan(0.95 * (t.shots.at(-1)!.first + t.shots.at(-1)!.outputs))
  })

  it('shows a shot that cannot be converted in time whole at source timing, decided before its first output is due', () => {
    const r = simulate(t, { cost: slowZoom })
    expect(rulesOf(r)).toEqual([])
    const d = r.q.decisions.find((x) => x.shot === 3)!
    expect(d).toMatchObject({ mode: 'source', why: 'behind' })
    expect(d.at).toBeLessThan(dueOf(t, t.shots[3]!.first))
    expect(modeShown(r, 3)).toEqual(['source'])
    expect(r.q.totals.late).toBe(0)
    expect(r.q.decisions.filter((x) => x.shot === 3)).toHaveLength(1)
  })

  it('converts no shot that fits only on paper: 40 of 41.7 ms a source frame, 15% apart from one output to the next', () => {
    let k = 0
    const edge = (job: Job) => (job.do === 'make' && job.picture.kind === 'zoom' ? 11.2 * (1 + 0.15 * Math.sin(k++)) : fast(job))
    // a long zoom: the lead it starts with (up to a second) cannot carry it
    const long = timelineOf([...SHOTS.slice(0, 3), { frames: 300, wants: 'convert', kind: 'zoom' }, SHOTS[4]!])
    const r = simulate(long, { cost: edge })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.find((x) => x.shot === 3)).toMatchObject({ mode: 'source', why: 'behind' })
    expect(r.q.totals.late).toBe(0)
  })

  it('spends nothing on a moved shot that its measured costs already rule out: no trial output made', () => {
    const two = timelineOf([...SHOTS, { frames: 96, wants: 'convert', kind: 'zoom' }, { frames: 24 }])
    const r = simulate(two, { cost: slowZoom })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.find((x) => x.shot === 5)).toMatchObject({ mode: 'source', why: 'behind' })
    expect(r.makes.filter((m) => m.job.do === 'make' && m.job.picture.shot === 5 && m.job.picture.kind === 'zoom')).toEqual([])
    expect(r.q.totals.late).toBe(0)
  })

  it('never changes the mode inside a shot: a shot that slows after it is committed stays converted, its late outputs counted', () => {
    const slowing = (job: Job, now: number) => (job.do === 'make' && job.picture.kind === 'pan' && now > dueOf(t, t.shots[1]!.first + 60) ? 30 : fast(job))
    const r = simulate(t, { cost: slowing })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.filter((x) => x.shot === 1).map((x) => x.mode)).toEqual(['convert'])
    expect(modeShown(r, 1)).toEqual(['convert'])
    expect(r.q.counts.get(1)!.late).toBeGreaterThan(0)
    expect(r.q.totals.latest).toBeGreaterThan(0)
  })

  it('looks again once its first output is made, and falls back when that output took the room', () => {
    // the moved shot's first output (its trial) takes 300 ms: the rest cannot be in time behind it
    let first = true
    const slowFirst = (job: Job) => {
      if (job.do !== 'make' || job.picture.shot !== 1 || !first) return fast(job)
      first = false
      return 300
    }
    const r = simulate(t, { cost: slowFirst })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.find((x) => x.shot === 1)).toMatchObject({ mode: 'source', why: 'behind' })
    expect(r.q.totals.late).toBe(0)
  })

  it('reads ahead while it waits, as far as the store holds: a moved shot\'s first frames are read before it is reached', () => {
    const r = simulate(t, { cost: fast })
    expect(rulesOf(r)).toEqual([])
    expect(r.violations).toEqual([])
    // one frame a read but the first after the start and the stream's tail: no burst when a moved shot's trial begins
    expect(r.reads.filter((x) => !x.seek && x.to > x.from && x.to !== t.shots.at(-1)!.b)).toEqual([])
    expect(r.q.decisions.filter((x) => x.mode === 'convert').map((x) => x.shot)).toEqual([1, 3])
  })

  it('issues a picture behind one still on the GPU: 1 ms to issue and 6 on the GPU an output keeps real time only so', () => {
    const issue = (job: Job) => (job.do === 'make' ? 1 : fast(job))
    const gpu = (job: Job) => (job.do === 'make' ? (job.picture.kind === 'source' ? 3 : 6) : 0)
    const r = simulate(t, { cost: issue, gpu, refreshHz: 50 })
    expect(rulesOf(r)).toEqual([])
    expect(r.inFlight).toBeGreaterThan(1)
    expect(r.q.decisions.filter((x) => x.mode === 'convert').map((x) => x.shot)).toEqual([1, 3])
    expect(r.q.totals.late).toBe(0)
  })

  it('keeps what is ahead, not the whole episode: the list of pictures stays short over a long timeline', () => {
    const long = timelineOf(Array.from({ length: 40 }, (_, i) => (i % 4 === 1 ? { frames: 96, wants: 'convert' as const, kind: 'pan' as const } : { frames: 72 })))
    let most = 0
    const r = simulate(long, { cost: (job) => { return fast(job) }, tune: { lead: 24 } })
    for (const m of r.makes) most = Math.max(most, m.listed)
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.late).toBe(0)
    expect(most).toBeLessThan(1000)
  })

  it('reads the stream\'s last frames in one range: each read alone there would decode its group again', () => {
    const r = simulate(t, { cost: fast, end: { flushed: 3, tail: 12, again: 1200 } })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.late).toBe(0)
    expect(r.q.totals.dropped).toBe(0)
    // the frames only a flush gives are never shown: their outputs keep the picture before, counted; those alone
    expect(r.q.totals.unreadable).toBeGreaterThan(0)
    expect(r.q.totals.unreadable).toBeLessThanOrEqual(3 * 3)
    expect(r.reads.filter((x) => x.to === t.shots.at(-1)!.b)).toHaveLength(1)
  })

  it('stays at most LEAD outputs ahead of the output due', () => {
    const r = simulate(t, { cost: fast, tune: { lead: 24 } })
    const ahead = r.makes.map((m) => (m.job.do === 'make' ? m.job.picture.k0 - m.head : 0))
    expect(Math.max(...ahead)).toBe(23)
  })

  it('keeps at most its slots of pictures on the card, never one slot for two', () => {
    const r = simulate(t, { cost: fast, tune: { lead: 1000, slots: 6 } })
    expect(rulesOf(r)).toEqual([])
    expect(Math.max(...r.makes.map((m) => m.inUse))).toBe(6)
    for (const m of r.makes) if (m.job.do === 'make') expect(m.job.slot).toBeGreaterThanOrEqual(0)
    const live = new Map<number, number>()
    for (const m of r.makes) {
      if (m.job.do !== 'make') continue
      const p = m.job.picture
      const other = live.get(m.job.slot)
      // the slot's last picture must be past the play head when it is given again
      if (other !== undefined) expect(other).toBeLessThanOrEqual(m.head)
      live.set(m.job.slot, p.k1)
    }
    expect(r.q.free).toHaveLength(6)
  })

  it('reads in order only as far as the next picture reads, so no picture is made from a frame gone from the store', () => {
    const r = simulate(t, { cost: fast, tune: { lead: 1000 }, layers: 32 })
    expect(r.violations).toEqual([])
    // the store of 32 frames is the bound: a converted output reads 27 frames at most
    for (const s of t.shots.keys()) for (const p of picturesOf(t, s, 'convert')) expect(p.hi - p.lo + 1).toBeLessThanOrEqual(27)
  })

  it('drops what is behind: a stall of 1.5 s drops the pictures it passed, shows none of them, and gives their slots back', () => {
    let stalled = false
    const stall = (job: Job, now: number) => {
      if (job.do !== 'make' || now < 3000 || stalled) return fast(job)
      stalled = true
      return 1500
    }
    const r = simulate(t, { cost: stall })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.dropped).toBeGreaterThan(30)
    expect(r.q.totals.late).toBeGreaterThanOrEqual(r.q.totals.dropped)
    const passed = r.q.pictures.filter((p) => p.state === 'dropped')
    for (const p of passed) expect(r.shown.some((s) => s.picture === p)).toBe(false)
    expect(r.q.free).toHaveLength(r.q.tune.slots)
  })

  it('never shows a frame the source refused: its outputs keep the picture before and are counted; a moved shot reading one falls back', () => {
    const refused = t.shots[1]!.a + 3
    const lone = t.shots[0]!.a + 20
    const r = simulate(t, { cost: fast, refuse: new Set([refused, lone]) })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.find((x) => x.shot === 1)).toMatchObject({ mode: 'source', why: 'unreadable' })
    for (const s of r.shown) expect([refused, lone]).not.toContain(s.picture.frame)
    expect(r.q.totals.unreadable).toBeGreaterThanOrEqual(4)
    expect(r.q.totals.late).toBe(0)
  })

  it('lands a seek on the picture of the output due at the time asked, holds the clock until the preroll is made, and is late nowhere', () => {
    const to = dueOf(t, t.shots[3]!.first + 40) + 3
    const back = dueOf(t, t.shots[0]!.first + 17) + 5
    const r = simulate(t, { cost: fast, events: [{ at: 2500, do: 'seek', to }, { at: 6000, do: 'seek', to: back }] })
    expect(rulesOf(r)).toEqual([])
    for (const [i, at] of [[1, to], [2, back]] as const) {
      const first = r.shown.find((s) => s.epoch === i + 1)!
      expect(first.picture.k0).toBeLessThanOrEqual(outputAt(t, at))
      expect(first.picture.k1).toBeGreaterThan(outputAt(t, at))
      expect(r.firstPicture[i]!.shownAt! - r.firstPicture[i]!.seekAt).toBeLessThan(1000)
    }
    // the moved shot under a seek is converted: the held clock gives it its room
    expect(r.q.decisions.filter((x) => x.shot === 3).map((x) => x.mode)).toEqual(['convert', 'convert'])
    expect(r.q.totals.late).toBe(0)
  })

  it('a pause holds everything: nothing late, nothing shown changes, the producer fills its lead and stops', () => {
    const r = simulate(t, { cost: fast, events: [{ at: 2000, do: 'pause' }, { at: 5000, do: 'play' }] })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.late).toBe(0)
    expect(r.shown.filter((s) => s.wall > 2000 && s.wall < 5000)).toEqual([])
    const during = r.makes.filter((m) => m.job.do === 'make' && m.job.picture.k0 > outputAt(t, 2000))
    for (const m of during) if (m.job.do === 'make') expect(m.job.picture.k0 - m.head).toBeLessThan(60)
  })

  it('holds the clock at the start until the preroll is made: a first read of 300 ms makes nothing late', () => {
    const r = simulate(t, { cost: fast })
    expect(r.q.counts.get(0)?.late ?? 0).toBe(0)
    expect(r.firstPicture[0]!.shownAt!).toBeGreaterThan(300)
  })

  it('learns a cost: the first measure as it is, then the mean of the last 16, so that one slow measure moves it a little', () => {
    const c: Costs = {}
    const seen = {}
    learn(c, seen, 'pan', 1)
    expect(c.pan).toBe(1)
    for (let i = 0; i < 15; i++) learn(c, seen, 'pan', 1)
    learn(c, seen, 'pan', 33)
    expect(c.pan).toBe(3)
    for (let i = 0; i < 16; i++) learn(c, seen, 'pan', 5)
    expect(c.pan).toBe(5)
  })

  it('a slow make once does not rule out the moved shot after it', () => {
    let once = true
    const spike = (job: Job) => {
      if (job.do === 'make' && job.picture.shot === 1 && job.picture.k0 > t.shots[1]!.first + 230 && once) { once = false; return 40 }
      return fast(job)
    }
    const r = simulate(timelineOf([...SHOTS.slice(0, 2), { frames: 96, wants: 'convert', kind: 'pan' }, ...SHOTS.slice(2)]), { cost: spike })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.filter((x) => x.mode === 'convert').map((x) => x.shot)).toEqual([1, 2, 4])
    expect(r.q.totals.late).toBe(0)
  })
})

// held1: a converted shot whose record holds outputs shows each as its source frame, unmoved; every other output as
// before
describe('held outputs of a converted shot', () => {
  // shot 1: 240 outputs at 0.4 k - 0.4; the first, the last, two in a row (the second at the whole instant 40.0), one
  // on each side of the whole instant 4.0 (k 11)
  const HELD = [0, 10, 12, 100, 101, 239]
  const withHeld = timelineOf([SHOTS[0]!, { ...SHOTS[1]!, held: HELD }, ...SHOTS.slice(2)])

  it('its pictures: each held output a source picture of that output alone, its frame render.nearest\'s; the others as with none', () => {
    const plain = picturesOf(t, 1, 'convert'), held = picturesOf(withHeld, 1, 'convert')
    const s = withHeld.shots[1]!
    expect(held).toHaveLength(plain.length)
    held.forEach((p, j) => {
      const k = p.k0 - s.first
      if (!HELD.includes(k)) return expect(p).toEqual(plain[j])
      const n = s.a + Math.min(s.b - s.a, Math.floor((p.k0 * 2) / 5 - s.a + 0.5))
      expect(p).toEqual({ shot: 1, k0: p.k0, k1: p.k0 + 1, lo: n, hi: n, kind: 'source', frame: n, state: 'todo', held: true })
    })
    expect(held.filter((p) => p.held).map((p) => p.k0 - s.first)).toEqual(HELD)
    // k 10 and 12 (3.6 and 4.4) sit beside the whole instant 4.0: frame 4 both
    expect(held.filter((p) => p.held).map((p) => p.frame! - s.a)).toEqual([0, 4, 4, 40, 40, 95])
    // a source picture of the same shot is the source's: no held mark
    expect(picturesOf(withHeld, 1, 'source').some((p) => p.held)).toBe(false)
  })

  it('plays them: the shot converted, each held output shown as its source frame and counted, nothing late, no frame read twice', () => {
    const a = simulate(t, { cost: fast }), b = simulate(withHeld, { cost: fast })
    expect(rulesOf(b)).toEqual([])
    expect(b.violations).toEqual([])
    expect(b.q.decisions.map((d) => d.mode)).toEqual(a.q.decisions.map((d) => d.mode))
    expect(modeShown(b, 1)).toEqual(['convert'])
    const s = withHeld.shots[1]!
    const made = b.makes.flatMap((m) => (m.job.do === 'make' && m.job.picture.shot === 1 ? [m.job.picture] : []))
    expect(made.filter((p) => p.held).map((p) => [p.k0 - s.first, p.kind])).toEqual(HELD.map((k) => [k, 'source']))
    expect(made.filter((p) => !p.held).every((p) => p.kind === 'pan')).toBe(true)
    expect(made).toHaveLength(s.outputs)
    expect([b.q.totals.held, b.q.counts.get(1)!.held]).toEqual([6, 6])
    expect([a.q.totals.held, a.q.counts.get(1)!.held]).toEqual([0, 0])
    expect([b.q.totals.late, b.q.totals.dropped]).toEqual([0, 0])
    // the reads are the same with and without: a held picture reads a frame the converted ones read already
    expect(b.reads.map((r) => [r.from, r.to])).toEqual(a.reads.map((r) => [r.from, r.to]))
  })

  it('its trial measures the shot\'s own kind when its first outputs are held: the first converted output, made with them', () => {
    const three = timelineOf([SHOTS[0]!, { ...SHOTS[1]!, held: [0, 1, 2] }, ...SHOTS.slice(2)])
    // a pan of 13 ms: real time only once its cost is the one measured (the default for a kind not measured is 12)
    let pans = 0
    const r = simulate(three, { cost: (job) => (job.do === 'make' && job.picture.kind === 'pan' ? (pans++, 5) : fast(job)) })
    expect(rulesOf(r)).toEqual([])
    const d = r.q.decisions.find((x) => x.shot === 1)!
    expect(d.mode).toBe('convert')
    // the cost the decision rested on is the pan's, measured on the trial
    expect(d.cost).toBe(5)
    expect(pans).toBeGreaterThan(0)
    expect(r.q.totals.held).toBe(3)
    expect(r.q.totals.late).toBe(0)
  })

  it('a trial given up gives back the slots of the held outputs it made', () => {
    let first = true
    const slowFirst = (job: Job) => {
      if (job.do !== 'make' || job.picture.shot !== 1 || job.picture.kind !== 'pan' || !first) return fast(job)
      first = false
      return 300
    }
    const two = timelineOf([SHOTS[0]!, { ...SHOTS[1]!, held: [0, 1] }, ...SHOTS.slice(2)])
    const r = simulate(two, { cost: slowFirst })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.find((x) => x.shot === 1)).toMatchObject({ mode: 'source', why: 'behind' })
    expect(r.q.totals.held).toBe(0)
    // every slot back at the end
    expect(r.q.free.length).toBe(r.q.tune.slots)
    expect(r.q.totals.late).toBe(0)
  })

  // (held1-repair) output 2 (0.4) reads frames 0 and 1; the held 0 and 1 read frame 0 alone
  it('a trial whose first converted output reads an unreadable frame gives back the slots of the held outputs it made', () => {
    const two = timelineOf([SHOTS[0]!, { ...SHOTS[1]!, held: [0, 1] }, ...SHOTS.slice(2)])
    const r = simulate(two, { cost: fast, refuse: new Set([two.shots[1]!.a + 1]) })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.decisions.find((x) => x.shot === 1)).toMatchObject({ mode: 'source', why: 'unreadable' })
    expect(r.q.free.length).toBe(r.q.tune.slots)
  })

  // (held1-repair) the record's held list through the queue's own timeline: run 1905's record, its shot 1 holding 12
  it('a real record\'s held outputs: each the output first + k of its shot, its frame the nearest to its recorded instant', () => {
    const r = parse(recordText('tb'))
    const s = r.shots[1]!
    const held = picturesOf(ofRecord(r), 1, 'convert').filter((p) => p.held)
    expect(s.moved!.held).toHaveLength(12)
    expect(held.map((p) => [p.k0, p.frame])).toEqual(s.moved!.held!.map((h) => [s.first + h.k, s.frames[0] + nearest(h.t, s.frames[1] - s.frames[0] + 1)]))
  })

  it('a seek onto a held output lands on its picture, and the converted outputs after it read every frame they need', () => {
    const s = withHeld.shots[1]!
    for (const k of [100, 10, 0]) {
      const to = dueOf(withHeld, s.first + k) + 3
      const r = simulate(withHeld, { cost: fast, events: [{ at: 1500, do: 'seek', to }] })
      expect(rulesOf(r)).toEqual([])
      expect(r.violations).toEqual([])
      const first = r.shown.find((x) => x.epoch === 2)!
      expect([first.picture.k0, first.picture.held]).toEqual([s.first + k, true])
      expect(r.q.decisions.filter((x) => x.shot === 1).map((x) => x.mode)).toEqual(['convert', 'convert'])
      expect(r.q.totals.late).toBe(0)
    }
  })
})

describe('the pictures of the reference episode', () => {
  const record = parse(recordText('ep'))
  const tl = ofRecord(record)

  it('every frame a converted output of a moved shot reads lies in its picture, which fits the store', () => {
    let checked = 0
    record.shots.forEach((s, i) => {
      if (s.verdict !== 'moved') return
      const m = shotOf(s)
      for (const p of picturesOf(tl, i, 'convert')) {
        const plan = planOf(m, (p.k0 * tl.step[0]) / tl.step[1] - s.frames[0])
        const frames = [plan.n, ...plan.candidates.map((c) => c.m), ...plan.readings.map((r) => r.frame)].map((f) => f + s.frames[0])
        expect(Math.min(...frames)).toBeGreaterThanOrEqual(p.lo)
        expect(Math.max(...frames)).toBeLessThanOrEqual(p.hi)
        expect(p.hi - p.lo + 1).toBeLessThanOrEqual(27)
        checked++
      }
    })
    expect(checked).toBeGreaterThan(400)
  })

  it('a source picture is the frame render.nearest gives each of its outputs, and the pictures run in order over the episode', () => {
    let k = 0
    tl.shots.forEach((s, i) => {
      for (const mode of ['source', 'convert'] as const) {
        if (mode === 'convert' && s.wants !== 'convert') continue
        let lo = s.a
        for (const p of picturesOf(tl, i, mode)) {
          if (mode === 'source') {
            for (let j = p.k0; j < p.k1; j++) expect(p.frame).toBe(s.a + Math.min(s.b - s.a, Math.floor((j * 2) / 5 - s.a + 0.5)))
            expect(p.k0).toBe(k)
            k = p.k1
          }
          // the store keeps what is read last: what a picture reads never goes back
          expect(p.lo).toBeGreaterThanOrEqual(lo)
          lo = p.lo
        }
      }
    })
    expect(k).toBe(85230)
  })
})

describe('the player\'s slack (ahead2: what it tells the analyst)', () => {
  it('the media time made ahead of the clock: to the first output from the one due whose picture is not made', async () => {
    const { made, next, queueOf, readDone, slackOf } = await import('../../src/play/queue.ts')
    const q = queueOf(timelineOf([{ frames: 96 }]))
    const c = { now: 0, playing: false, buffering: true }
    // nothing made: no slack
    expect(slackOf(q, c)).toBe(0)
    const makes: Extract<Job, { do: 'make' }>[] = []
    for (let i = 0; i < 400; i++) {
      const job = next(q, c)
      if (job.do === 'read') readDone(q, job, [])
      else if (job.do === 'make') makes.push(job)
      else break
    }
    // every listed picture issued, none made yet: still none
    expect(makes.length).toBeGreaterThan(10)
    expect(slackOf(q, c)).toBe(0)
    for (const m of makes) made(q, m, c)
    const reach = makes.at(-1)!.picture.k1
    expect(slackOf(q, c)).toBeCloseTo(dueOf(q.t, reach), 6)
    // a picture in the middle not made: the slack stops at its first output
    const mid = makes[5]!.picture
    mid.state = 'making'
    expect(slackOf(q, c)).toBeCloseTo(dueOf(q.t, mid.k0), 6)
    // the clock on: less what has played
    const later = { now: dueOf(q.t, 3) + 1, playing: true, buffering: false }
    expect(slackOf(q, later)).toBeCloseTo(dueOf(q.t, mid.k0) - later.now, 6)
    // past the picture not made: negative, the play late
    const past = { now: dueOf(q.t, mid.k0) + 5, playing: true, buffering: false }
    expect(slackOf(q, past)).toBeCloseTo(-5, 6)
  })
})

describe('what a refresh puts on the screen (ahead2: "shown N of M")', () => {
  it('a display at 60 Hz has every output on the screen at a refresh of its own: none between, none passed', () => {
    const r = simulate(t, { cost: fast, refreshHz: 60 })
    const due = dueIn(r)
    expect(r.q.totals.late).toBe(0)
    expect(r.q.totals.passed).toBe(0)
    expect(r.q.totals.between).toBe(0)
    // a refresh at 60 Hz has one output in a thousand twice on the screen, none missing
    expect(r.q.totals.shown).toBe(due)
  })

  it('a display slower than the outputs: each output due is on the screen at its refresh, between two, or passed', () => {
    const r = simulate(t, { cost: fast, refreshHz: 50 })
    const due = dueIn(r)
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.late).toBe(0)
    // every output due accounted for: shown, its picture on the screen between two refreshes, or passed unseen
    expect(r.q.totals.shown + r.q.totals.between + r.q.totals.passed).toBe(due)
    expect(r.q.totals.shown).toBeGreaterThan(0.8 * due)
    // a source frame lasts two or three outputs, longer than a refresh at 50 Hz: none passes; a converted output
    // lasts one, and about one in six passes
    const converted = r.q.decisions.filter((d) => d.mode === 'convert').reduce((a, d) => a + d.outputs, 0)
    expect(r.q.totals.passed).toBeGreaterThan(0.12 * converted)
    expect(r.q.totals.passed).toBeLessThan(0.21 * converted)
    expect(r.q.totals.between).toBeGreaterThan(0)
  })

  it('a picture made late is not passed: it is late', () => {
    // a pan output that costs 5 ms when the shot is decided and 60 ms after: its pictures come late, never passed
    const slowAfter = (job: Job, now: number) => (job.do === 'make' && job.picture.kind === 'pan' && now > 2600 ? 60 : fast(job))
    const r = simulate(t, { cost: slowAfter, refreshHz: 50 })
    expect(r.q.totals.late).toBeGreaterThan(0)
    const slow = simulate(t, { cost: fast, refreshHz: 50 })
    expect(r.q.totals.passed).toBeLessThan(slow.q.totals.passed)
    expect(r.q.totals.shown + r.q.totals.between + r.q.totals.passed).toBeLessThan(dueIn(r))
  })
})

describe('the counts of a refresh against what each refresh had on the screen', () => {
  // each output due: its picture drawn at some refresh (on the screen at its own refresh, or between two), else passed
  // when its picture was made by its due time, else late; told from the run's own record of every picture drawn and
  // every make
  const truth = (r: ReturnType<typeof simulate>) => {
    const pictures = r.makes.map((m) => (m.job.do === 'make' ? m.job.picture : undefined)).filter((p) => p !== undefined)
    const onScreen = new Set<number>()
    for (const s of r.shown) if (s.epoch === r.q.epoch) for (let k = s.picture.k0; k < s.picture.k1; k++) onScreen.add(k)
    let passed = 0, seen = 0
    for (let k = r.q.count; k < r.q.count + dueIn(r); k++) {
      if (onScreen.has(k)) { seen++; continue }
      const p = pictures.find((x) => x.k0 <= k && k < x.k1)
      if (p && p.state === 'made' && p.at !== undefined && p.at <= dueOf(r.q.t, k)) passed++
    }
    return { seen, passed }
  }
  for (const hz of [25, 40, 50, 60]) {
    it(`at ${hz} Hz, in time and with pictures made late`, () => {
      const r = simulate(t, { cost: fast, refreshHz: hz })
      const x = truth(r)
      expect(r.q.totals.late).toBe(0)
      expect(r.q.totals.shown + r.q.totals.between).toBe(x.seen)
      expect(r.q.totals.passed).toBe(x.passed)
      expect(x.seen + x.passed).toBe(dueIn(r))
      const slowAfter = (job: Job, now: number) => (job.do === 'make' && job.picture.kind === 'pan' && now > 2600 ? 60 : fast(job))
      const l = simulate(t, { cost: slowAfter, refreshHz: hz })
      expect(l.q.totals.late).toBeGreaterThan(0)
      expect(l.q.totals.passed).toBe(truth(l).passed)
    })
  }
})

/** Outputs due in a simulated run, counted as the player counts them (src/play/player.ts `dueNow`). */
const dueIn = (r: ReturnType<typeof simulate>) => Math.min(r.q.seen, r.q.t.shots.at(-1)!.first + r.q.t.shots.at(-1)!.outputs - 1) - r.q.count + 1

// flags1 F3: a switch of the setting while the film plays. Every shot is decided again and rebuilt in place, then the
// queue seeks to the play head; the play's counts start again there (a viewer's seek does not restart them).
describe('a switch of the setting', () => {
  // shot 1 (frames 48 to 143, outputs 120 to 359) and shot 3 (frames 168 to 263, outputs 420 to 659) are moved
  const mid1 = dueOf(t, t.shots[1]!.first + 100)
  const plans = (edit: Record<number, Partial<(typeof SHOTS)[number] & { held: number[] }>>) => SHOTS.map((s, i) => ({ ...s, ...edit[i] }))
  /** what the producer made of shot `i` from epoch `e` on: [k0 in the shot, kind, held] */
  const madeOf = (r: ReturnType<typeof simulate>, i: number, e: number) => r.jobs.flatMap((j) => (j.do === 'make' && j.epoch >= e && j.picture.shot === i ? [[j.picture.k0 - r.q.t.shots[i]!.first, j.picture.kind, j.picture.held ?? false] as const] : []))
  const switchAt = (at: number, edit: Parameters<typeof plans>[0]) => ({ at, do: 'switch' as const, of: restate(plans(edit)) })

  it('(a) at a shot\'s middle: every picture after it is the new plan\'s, nothing late, every slot free at the end', () => {
    // at about output 100 of shot 1: shot 1 holds 150 to 160 now, shot 3 is not converted
    const r = simulate(t, { cost: fast, events: [switchAt(mid1 - 1000, { 1: { held: Array.from({ length: 11 }, (_, i) => 150 + i) }, 3: { wants: undefined, kind: undefined } })] })
    expect(rulesOf(r)).toEqual([])
    expect(r.violations).toEqual([])
    const e = r.q.switched.epoch
    expect(e).toBe(2)
    // shot 1 from the play head on: a source picture of one output at each of the 11, a pan elsewhere
    const one = madeOf(r, 1, e)
    expect(one.filter(([, , h]) => h).map(([k]) => k)).toEqual(Array.from({ length: 11 }, (_, i) => 150 + i))
    expect(one.filter(([, , h]) => !h).every(([, kind]) => kind === 'pan')).toBe(true)
    expect(one[0]![0]).toBeLessThan(150)
    expect(madeOf(r, 3, e).every(([, kind]) => kind === 'source')).toBe(true)
    // what the screen shows after the switch: only pictures of the switch's epoch, each of the new timeline
    for (const s of r.shown.filter((x) => x.epoch >= e && x.picture.shot === 3)) expect(s.picture.kind).toBe('source')
    expect(r.q.decisions.filter((d) => d.epoch === e).map((d) => [d.shot, d.mode])).toEqual([[1, 'convert'], [2, 'source'], [3, 'source'], [4, 'source']])
    expect(r.q.free).toHaveLength(r.q.tune.slots)
    expect(r.q.totals.late).toBe(0)
  })

  it('(b) a shot not converted made converted: the shot under the play head gets its trial', () => {
    // at wall 600 ms: the play head about output 17 of shot 0's 119
    const r = simulate(t, { cost: fast, events: [switchAt(600, { 0: { wants: 'convert', kind: 'zoom' } })] })
    expect(rulesOf(r)).toEqual([])
    const e = r.q.switched.epoch
    expect(r.q.decisions.filter((d) => d.epoch === e && d.shot === 0).map((d) => [d.mode, d.cost])).toEqual([['convert', 8]])
    expect(madeOf(r, 0, e).length).toBeGreaterThan(60)
    expect(madeOf(r, 0, e).every(([, kind]) => kind === 'zoom')).toBe(true)
    expect(r.q.totals.late).toBe(0)
    // the trial is what decides it: its first output too slow, the shot stays at source timing
    let first = true
    const slowFirst = (job: Job) => {
      if (job.do !== 'make' || job.picture.shot !== 0 || job.picture.kind !== 'zoom' || !first) return fast(job)
      first = false
      return 900
    }
    const slow = simulate(t, { cost: slowFirst, events: [switchAt(600, { 0: { wants: 'convert', kind: 'zoom' } })] })
    expect(rulesOf(slow)).toEqual([])
    expect(slow.q.decisions.filter((d) => d.epoch === slow.q.switched.epoch && d.shot === 0).map((d) => [d.mode, d.why])).toEqual([['source', 'behind']])
    expect(slow.q.free).toHaveLength(slow.q.tune.slots)
  })

  it('(c) a converted shot made original: no converted picture of it made or shown after the switch', () => {
    const r = simulate(t, { cost: fast, events: [switchAt(mid1 - 1000, { 1: { wants: undefined, kind: undefined } })] })
    expect(rulesOf(r)).toEqual([])
    const e = r.q.switched.epoch
    expect(madeOf(r, 1, e).length).toBeGreaterThan(0)
    expect(madeOf(r, 1, e).every(([, kind]) => kind === 'source')).toBe(true)
    // the first picture shown after the switch, and every one after it, is of the switch's epoch, and not a pan of shot 1
    const after = r.screen.slice(r.screen.findIndex((x) => x.epoch === e && x.on !== undefined))
    for (const x of after) {
      expect(x.epoch).toBe(e)
      if (x.on?.shot === 1) expect(x.on.kind).toBe('source')
    }
    expect(r.q.decisions.filter((d) => d.epoch === e && d.shot === 1).map((d) => [d.mode, d.why])).toEqual([['source', 'repeat']])
    expect(r.q.free).toHaveLength(r.q.tune.slots)
    expect(r.q.totals.late).toBe(0)
  })

  it('(d) held lists change in place: the same shots, the new held set, its pictures from the play head on', () => {
    const before = timelineOf(plans({ 1: { held: [10, 20, 200, 201] } }))
    const shots = before.shots
    const r = simulate(before, { cost: fast, events: [switchAt(mid1 - 1000, { 1: { held: [180, 230] } })] })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.t.shots).toBe(shots)
    expect(r.q.t.shots).toHaveLength(SHOTS.length)
    expect([...r.q.t.shots[1]!.held!].map((k) => k - r.q.t.shots[1]!.first)).toEqual([180, 230])
    const e = r.q.switched.epoch
    expect(madeOf(r, 1, e).filter(([, , h]) => h).map(([k]) => k)).toEqual([180, 230])
    // the held outputs made before the switch were the old list's
    expect(madeOf(r, 1, 0).filter(([, , h]) => h).map(([k]) => k).slice(0, 2)).toEqual([10, 20])
    expect(r.q.totals.held).toBe(4)
    expect(r.q.totals.late).toBe(0)
  })

  it('(e) the counts after two switches: the last one\'s decisions, the shot under the head once, the totals less those then; a viewer\'s seek does not restart them', () => {
    // after held 150's picture is made (about wall 5040 ms), the head still in shot 1
    const second = mid1 + 2000
    const r = simulate(t, { cost: fast, events: [switchAt(mid1 - 1000, { 1: { held: [150] } }), switchAt(second, { 1: { held: [] } })], until: dueOf(t, t.shots[3]!.first + 80) })
    expect(rulesOf(r)).toEqual([])
    const s = since(r.q)
    expect(r.q.switched.epoch).toBe(3)
    expect(s.decisions.every((d) => d.epoch >= 3)).toBe(true)
    expect(s.decisions.filter((d) => d.shot === 1)).toHaveLength(1)
    expect(s.decisions.map((d) => d.shot)).toEqual([1, 2, 3])
    for (const key of ['shown', 'made', 'reads', 'held', 'late'] as const) expect(s.totals[key]).toBe(r.q.totals[key] - r.q.switched.totals[key])
    expect(s.totals.shown).toBeGreaterThan(0)
    expect(s.totals.shown).toBeLessThan(r.q.totals.shown)
    // held 150 was made under the first switch only
    expect([r.q.totals.held, s.totals.held]).toEqual([1, 0])
    // a viewer's seek after it: the switch's epoch and copy stay, the decisions of the seek counted too
    const w = simulate(t, { cost: fast, events: [switchAt(mid1 - 1000, { 1: { held: [150] } }), { at: second, do: 'seek', to: dueOf(t, t.shots[1]!.first + 140) }], until: dueOf(t, t.shots[3]!.first + 80) })
    expect(rulesOf(w)).toEqual([])
    expect(w.q.switched.epoch).toBe(2)
    expect(w.q.epoch).toBe(3)
    expect(since(w.q).decisions.filter((d) => d.shot === 1).map((d) => d.epoch)).toEqual([2, 3])
    expect(since(w.q).totals.held).toBe(2)
  })

  it('an entry of a record that grows kept for the next seek is decided again too; the latest late is since the switch', () => {
    const g = timelineOf([{ frames: 48 }, { frames: 96 }])
    const s1 = g.shots[1]!
    g.shots[1] = { a: s1.a, b: s1.b, first: s1.first, outputs: s1.outputs, wants: 'source', why: 'gap', kind: 'source', gap: true }
    const q = queueOf(g)
    // the producer has given every picture of the gap: an entry for its frames is kept for the next seek
    q.shot = 1
    q.gapAt = s1.first + s1.outputs
    expect(enter(q, shotFor({ frames: 96, wants: 'convert', kind: 'pan' }, [s1.a, s1.b], s1.first, s1.outputs))).toBe('kept')
    q.totals.latest = 50
    switchTo(q, (s) => (s.verdict === 'moved' ? { frames: s.frames, first: s.first, outputs: s.outputs, verdict: 'repeat' } : s), 0)
    expect(q.t.shots[1]).toMatchObject({ a: s1.a, wants: 'source', why: 'repeat' })
    expect(q.t.shots[1]!.gap).toBeUndefined()
    expect([q.totals.latest, since(q).totals.latest]).toEqual([50, 0])
  })

  it('outputs late after a switch: counted since it, the latest too', () => {
    const slowing = (job: Job, now: number) => (job.do === 'make' && job.picture.kind === 'pan' && now > dueOf(t, t.shots[1]!.first + 60) ? 30 : fast(job))
    const r = simulate(t, { cost: slowing, events: [switchAt(1500, {})] })
    expect(rulesOf(r)).toEqual([])
    expect(r.q.totals.late).toBeGreaterThan(0)
    expect(since(r.q).totals.late).toBe(r.q.totals.late)
    expect(since(r.q).totals.latest).toBe(r.q.totals.latest)
  })

  it('with no switch the counts are the totals and every decision', () => {
    const r = simulate(t, { cost: fast })
    expect(since(r.q)).toEqual({ totals: r.q.totals, decisions: r.q.decisions })
  })

  it('while paused: nothing shown or late, the new plan made, and it plays on from there', () => {
    const at = mid1 - 1500
    const r = simulate(t, { cost: fast, events: [{ at, do: 'pause' }, switchAt(at + 500, { 1: { wants: undefined, kind: undefined }, 3: { held: [5] } }), { at: at + 2500, do: 'play' }] })
    expect(rulesOf(r)).toEqual([])
    const e = r.q.switched.epoch
    expect(r.shown.filter((x) => x.wall > at && x.wall < at + 2500 && x.epoch < e)).toEqual([])
    expect(madeOf(r, 1, e).every(([, kind]) => kind === 'source')).toBe(true)
    expect(madeOf(r, 3, e).filter(([, , h]) => h).map(([k]) => k)).toEqual([5])
    expect(r.q.totals.late).toBe(0)
    expect(r.q.free).toHaveLength(r.q.tune.slots)
  })

  it('at the film\'s start, at its end, and two in a row', () => {
    const start = simulate(t, { cost: fast, events: [switchAt(0, { 1: { wants: undefined, kind: undefined } })] })
    expect(rulesOf(start)).toEqual([])
    expect(start.q.decisions.filter((d) => d.epoch === start.q.switched.epoch).map((d) => d.mode)).toEqual(['source', 'source', 'source', 'convert', 'source'])
    expect(start.q.totals.late).toBe(0)
    const end = dueOf(t, t.shots.at(-1)!.first + t.shots.at(-1)!.outputs - 3)
    const last = simulate(t, { cost: fast, events: [switchAt(end, { 4: { wants: 'convert', kind: 'pan' } })] })
    expect(rulesOf(last)).toEqual([])
    expect(last.q.switched.epoch).toBe(2)
    expect(last.q.decisions.filter((d) => d.epoch === 2).map((d) => [d.shot, d.mode])).toEqual([[4, 'convert']])
    expect(last.q.totals.late).toBe(0)
    expect(last.q.free).toHaveLength(last.q.tune.slots)
    const two = simulate(t, { cost: fast, events: [switchAt(mid1 - 1000, { 1: { wants: undefined, kind: undefined } }), switchAt(mid1 - 1000 + 1, { 1: { held: [200] } })] })
    expect(rulesOf(two)).toEqual([])
    expect(two.q.switched.epoch).toBe(3)
    expect(madeOf(two, 1, 3).filter(([, , h]) => h).map(([k]) => k)).toEqual([200])
    expect(madeOf(two, 1, 3).filter(([, , h]) => !h).every(([, kind]) => kind === 'pan')).toBe(true)
    expect(two.q.totals.late).toBe(0)
    expect(two.q.free).toHaveLength(two.q.tune.slots)
  })
})

// flags1 F3: the reference episode's record with its readings (run 1908, tests/golden/record-ep-readings.json) through
// parse (its self-check on), setting.ts and the queue's own timeline, from the start and switched in place
describe('the reference episode\'s record with its readings in the queue', () => {
  const r = parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'record-ep-readings.json'), 'utf8'))
  /** each shot of a timeline as the setting must make it: [first frame, wants, kind, held outputs (global), why] */
  const plan = (tl: ReturnType<typeof ofRecord>) => tl.shots.map((s) => [s.a, s.wants, s.kind, [...(s.held ?? [])], s.why])
  const want = (v: Value) => playOf(r, { ...START, value: v }).shots.map((s) => {
    const q = s.verdict === 'moved'
    return [s.frames[0], q ? 'convert' : 'source', q ? (s.moved!.tracks[s.moved!.lead]!.model === 'translation' ? 'pan' : 'zoom') : 'source', (s.moved?.held ?? []).map((h) => s.first + h.k), q ? undefined : s.verdict]
  })

  it('each value from the start: each shot\'s wants, kind and held outputs those setting.ts decides', () => {
    for (const v of ['skip', 'whole', 'keep', 'none'] as const) expect(plan(ofRecord({ ...r, shots: playOf(r, { ...START, value: v }).shots })), v).toEqual(want(v))
    // skip is the record's own decision, held list for held list (58)
    expect(plan(ofRecord({ ...r, shots: playOf(r, START).shots }))).toEqual(plan(ofRecord(r)))
    const held = (v: Value) => want(v).reduce((n, x) => n + (x[3] as number[]).length, 0)
    const converted = (v: Value) => want(v).filter((x) => x[1] === 'convert').length
    expect(['skip', 'whole', 'keep', 'none'].map((v) => [converted(v as Value), held(v as Value)])).toEqual([[9, 58], [7, 0], [9, 0], [0, 0]])
  })

  it('switched in place, skip to keep, whole, none and back: the same shots, each as setting.ts decides', () => {
    const q = queueOf(ofRecord({ ...r, shots: playOf(r, START).shots }))
    const shots = q.t.shots
    for (const [i, v] of (['keep', 'whole', 'none', 'skip'] as const).entries()) {
      switchTo(q, playOf(r, { ...START, value: v }).of, 224_000)
      expect(q.t.shots).toBe(shots)
      expect(plan(q.t), v).toEqual(want(v))
      expect(q.switched.epoch).toBe(q.epoch)
      expect(q.epoch).toBe(i + 2)
    }
  })
})
