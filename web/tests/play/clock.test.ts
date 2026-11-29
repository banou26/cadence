import { describe, expect, it } from 'vite-plus/test'

import type { Clock, Sound } from '../../src/play/clock.ts'
import type { FromOut } from '../../src/play/out.ts'

import { monotonic, soundClock } from '../../src/play/clock.ts'

describe('the clock', () => {
  it('runs with the wall clock while running, stands while held, and is set to a time', () => {
    let wall = 1000
    const c = monotonic(() => wall)
    expect(c.now()).toBe(0)
    wall += 500
    expect(c.now()).toBe(0)
    c.run()
    wall += 250
    expect(c.now()).toBe(250)
    c.run()
    expect(c.now()).toBe(250)
    c.hold()
    wall += 1000
    expect(c.now()).toBe(250)
    expect(c.running()).toBe(false)
    c.set(5000)
    wall += 100
    expect(c.now()).toBe(5000)
    c.run()
    wall += 40
    expect(c.now()).toBe(5040)
    c.set(100)
    wall += 10
    expect(c.now()).toBe(110)
    c.hold()
    c.hold()
    wall += 10
    expect(c.now()).toBe(110)
  })
})

// The sound's clock on a made wall clock and a made sound: what it asks of the sound, and the frames the sound says
// its spans began and ended at, heard through a made mapping of the context's time (48 kHz).
const fake = () => {
  const calls: (string | number)[][] = []
  let listener: ((m: FromOut) => void) | undefined
  let epoch = 0
  const sound: Sound = {
    seek: (at) => { calls.push(['seek', at]); return ++epoch },
    play: () => void calls.push(['play']),
    stop: () => void calls.push(['stop']),
    listen: (l) => { listener = l },
  }
  const say = (m: FromOut) => listener!(m)
  return { sound, calls, say, epoch: () => epoch }
}

describe('the sound\'s clock', () => {
  it('is the page\'s clock without a sound, or while the page hears nothing', () => {
    let wall = 1000
    const c = soundClock({ rate: 48000, wall: () => wall })
    const m = monotonic(() => wall)
    const both = (f: (x: Clock) => void) => { f(c); f(m) }
    const steps: (() => void)[] = [
      () => { wall += 500 }, () => both((x) => x.run()), () => { wall += 250 }, () => both((x) => x.hold()), () => { wall += 100 },
      () => both((x) => x.set(5000)), () => { wall += 40 }, () => both((x) => x.run()), () => { wall += 70 }, () => both((x) => x.set(100)), () => { wall += 9 },
    ]
    for (const step of steps) {
      step()
      expect(c.now()).toBe(m.now())
      expect(c.running()).toBe(m.running())
    }
    // a sound attached while the page hears nothing changes nothing
    const f = fake()
    c.attach(f.sound)
    wall += 20
    expect(c.now()).toBe(m.now())
    expect(f.calls).toEqual([])
  })

  it('stands until the first sample is heard, then runs with the frames heard; never back', () => {
    let wall = 0
    const c = soundClock({ rate: 48000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    c.set(2000)
    // the context heard at time 10 s now: the sound is seeked to where the page's clock stood
    c.heard({ ctx: 10, at: 0 })
    expect(f.calls).toEqual([['seek', 96000]])
    c.run()
    expect(f.calls.at(-1)).toEqual(['play'])
    expect(c.running()).toBe(true)
    // the span begins at frame 10.05 s x 48000, heard 50 ms from now
    f.say({ type: 'start', epoch: f.epoch(), frame: 482_400, sample: 96000 })
    wall += 30
    expect(c.now()).toBe(2000)
    wall += 30
    expect(c.now()).toBeCloseTo(2010, 6)
    wall += 1000
    expect(c.now()).toBeCloseTo(3010, 6)
    // the page's mapping moved back by 2 ms: the clock does not
    c.heard({ ctx: 11.058, at: wall })
    expect(c.now()).toBeCloseTo(3010, 6)
    wall += 10
    expect(c.now()).toBeCloseTo(3018, 6)
  })

  it('runs on to where the sound stops after a hold, and resumes standing at that sample', () => {
    let wall = 0
    const c = soundClock({ rate: 48000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    c.heard({ ctx: 0, at: 0 })
    c.run()
    f.say({ type: 'start', epoch: f.epoch(), frame: 0, sample: 0 })
    wall = 1000
    c.hold()
    expect(f.calls.at(-1)).toEqual(['stop'])
    expect(c.running()).toBe(true)
    // the output stops 40 ms on (its latency and the fade): the clock runs to it, then stands
    f.say({ type: 'stop', epoch: f.epoch(), frame: 49_920, sample: 49_920, underrun: false })
    wall = 1030
    expect(c.now()).toBeCloseTo(1030, 6)
    expect(c.running()).toBe(true)
    wall = 1100
    expect(c.now()).toBeCloseTo(1040, 6)
    expect(c.running()).toBe(false)
    c.run()
    f.say({ type: 'start', epoch: f.epoch(), frame: 1.2 * 48000, sample: 49_920 })
    wall = 1150
    expect(c.now()).toBeCloseTo(1040, 6)
    wall = 1300
    expect(c.now()).toBeCloseTo(1140, 6)
  })

  it('stands at a seek\'s time, asks the sound for its sample and hears only that epoch', () => {
    let wall = 0
    const c = soundClock({ rate: 48000, baseMs: 1000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    c.heard({ ctx: 0, at: 0 })
    c.run()
    const old = f.epoch()
    c.hold()
    c.set(60_000)
    expect(f.calls.at(-1)).toEqual(['seek', 61 * 48000])
    expect(c.now()).toBe(60_000)
    f.say({ type: 'start', epoch: old, frame: 0, sample: 0 })
    wall = 500
    expect(c.now()).toBe(60_000)
    expect(c.running()).toBe(false)
    c.run()
    f.say({ type: 'start', epoch: f.epoch(), frame: 0.6 * 48000, sample: 61 * 48000 })
    wall = 700
    expect(c.now()).toBeCloseTo(60_100, 6)
  })

  it('stands through an underrun and runs again from the same sample', () => {
    let wall = 0
    const c = soundClock({ rate: 48000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    c.heard({ ctx: 0, at: 0 })
    c.run()
    f.say({ type: 'start', epoch: f.epoch(), frame: 0, sample: 0 })
    f.say({ type: 'stop', epoch: f.epoch(), frame: 24_000, sample: 24_000, underrun: true })
    wall = 800
    expect(c.now()).toBeCloseTo(500, 6)
    expect(c.running()).toBe(true)
    f.say({ type: 'start', epoch: f.epoch(), frame: 0.9 * 48000, sample: 24_000 })
    wall = 1000
    expect(c.now()).toBeCloseTo(600, 6)
    expect(c.stats().underruns).toBe(1)
  })

  it('follows the sound heard through a long output (250 ms), and a latency that changes in play (check-sound1)', () => {
    // the worklet renders context frame F at wall F / 48 ms; the page hears it `lat` ms later (getOutputTimestamp)
    let wall = 0, lat = 250
    const tell = (c: ReturnType<typeof soundClock>) => c.heard({ ctx: Math.max(0, (wall - lat) / 1000), at: wall })
    const c = soundClock({ rate: 48000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    tell(c)
    c.run()
    // the span is rendered from frame 4800 (100 ms) on: heard from 350 ms
    f.say({ type: 'start', epoch: f.epoch(), frame: 4800, sample: 0 })
    const rendered = () => wall - 100
    const seen: number[] = []
    for (wall = 0; wall <= 3000; wall += 10) {
      if (wall === 1000) lat = 350
      if (wall === 2000) lat = 150
      if (wall % 100 === 0) tell(c)
      seen.push(c.now())
      // the clock is the sample heard: rendered less the latency, at most a step of the page's 100 ms tell late
      if (wall >= 360 && wall < 1000) expect(c.now()).toBeCloseTo(rendered() - 250, 6)
      if (wall >= 1450 && wall < 2000) expect(c.now()).toBeCloseTo(rendered() - 350, 6)
      if (wall >= 2000) expect(c.now()).toBeCloseTo(rendered() - 150, 6)
    }
    // never back: a latency grown by 100 ms holds the clock 100 ms, one shrunk by 200 ms moves it on at once
    for (let i = 1; i < seen.length; i++) expect(seen[i]!).toBeGreaterThanOrEqual(seen[i - 1]!)
    expect(seen[(1100 - 0) / 10]! - seen[1000 / 10]!).toBeCloseTo(0, 6)
  })

  it('runs on past the sound\'s end as the page\'s clock, stands at a hold, and hears the sound again after a seek (check-sound1)', () => {
    // a track's sound ends a second or so before its last picture (the reference episode: 1421.925 s, 1422.9 s)
    let wall = 0
    const c = soundClock({ rate: 48000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    c.heard({ ctx: 0, at: 0 })
    c.run()
    f.say({ type: 'start', epoch: f.epoch(), frame: 0, sample: 0 })
    // the last sample is rendered at frame 48000 (1 s): heard then, here at once (no latency in this mapping)
    wall = 900
    f.say({ type: 'stop', epoch: f.epoch(), frame: 48_000, sample: 48_000, underrun: false })
    f.say({ type: 'ended', epoch: f.epoch(), frame: 48_000, sample: 48_000 })
    expect(c.now()).toBeCloseTo(900, 6)
    wall = 1000
    expect(c.now()).toBeCloseTo(1000, 6)
    wall = 1600
    expect(c.now()).toBeCloseTo(1600, 6)
    expect(c.running()).toBe(true)
    c.hold()
    wall = 2000
    expect(c.now()).toBeCloseTo(1600, 6)
    expect(c.running()).toBe(false)
    c.run()
    wall = 2100
    expect(c.now()).toBeCloseTo(1700, 6)
    // no heard of the page while past the end moves it back to the sound
    c.heard({ ctx: 2.1, at: wall })
    expect(c.now()).toBeCloseTo(1700, 6)
    // a seek back into the sound: the sound is asked for, and the clock is its again
    c.hold()
    c.set(500)
    expect(f.calls.at(-1)).toEqual(['seek', 24_000])
    c.run()
    expect(f.calls.at(-1)).toEqual(['play'])
    expect(c.now()).toBe(500)
    f.say({ type: 'start', epoch: f.epoch(), frame: 2.2 * 48000, sample: 24_000 })
    wall = 2300
    expect(c.now()).toBeCloseTo(600, 6)
  })

  it('becomes the page\'s clock from where it stood when the page stops hearing, and the sound\'s again after', () => {
    let wall = 0
    const c = soundClock({ rate: 48000, wall: () => wall })
    const f = fake()
    c.attach(f.sound)
    c.heard({ ctx: 0, at: 0 })
    c.run()
    // the sound's clock half a second ahead of the page's
    f.say({ type: 'start', epoch: f.epoch(), frame: 0, sample: 24_000 })
    wall = 1000
    c.heard(undefined)
    expect(c.now()).toBeCloseTo(1500, 6)
    wall = 1500
    expect(c.now()).toBeCloseTo(2000, 6)
    expect(c.running()).toBe(true)
    c.heard({ ctx: 100, at: wall })
    expect(f.calls.at(-2)).toEqual(['seek', 96000])
    expect(f.calls.at(-1)).toEqual(['play'])
    wall = 1600
    expect(c.now()).toBeCloseTo(2000, 6)
  })
})
