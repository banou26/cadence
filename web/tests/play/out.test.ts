import { describe, expect, it } from 'vite-plus/test'

import type { FromOut, Out } from '../../src/play/out.ts'

import { outOf, render } from '../../src/play/out.ts'

// The output's rules at each render quantum (src/play/out.ts), on a made signal: sample s of channel c is
// value(s, c), so a sample missing, doubled or out of place shows as a wrong value.
const value = (s: number, c: number) => Math.sin(s * 0.01 + c) * 0.5 + 0.1 + (s % 7) * 1e-3
const chunk = (at: number, n: number, epoch = 0, wrong = 0) => ({ type: 'data' as const, epoch, at, planes: [0, 1].map((c) => Float32Array.from({ length: n }, (_, i) => value(at + i, c) + wrong)) })

const run = (o: Out, quanta: number, frame0 = 0) => {
  const posts: FromOut[] = []
  const left: number[] = [], right: number[] = []
  for (let q = 0; q < quanta; q++) {
    const out = [new Float32Array(128), new Float32Array(128)]
    render(o, out, frame0 + q * 128, (m) => posts.push(m))
    left.push(...out[0]!)
    right.push(...out[1]!)
  }
  return { posts, left, right }
}

// a made output: fades of 8 samples, a start at 64 samples ahead, a status every 8 quanta
const made = () => ({ ...outOf(48000), fade: 8, start: 64 })

describe('the sound\'s output', () => {
  it('plays the chunks in order across their joins, faded in at its start: no sample missing, none doubled', () => {
    const o = made()
    for (let at = 0; at < 960 * 12; at += 960) o.queue.push(chunk(at, 960))
    o.queue.push({ type: 'play' })
    const { posts, left, right } = run(o, 90)
    expect(posts[0]).toEqual({ type: 'start', epoch: 0, frame: 0, sample: 0 })
    for (let s = 8; s < 960 * 12 - 300; s++) {
      expect(left[s]).toBeCloseTo(value(s, 0), 6)
      expect(right[s]).toBeCloseTo(value(s, 1), 6)
    }
    // the fade in rises from 0, never above the signal
    expect(Math.abs(left[0]!)).toBeLessThan(1e-9)
    for (let s = 1; s < 8; s++) expect(Math.abs(left[s]!)).toBeLessThanOrEqual(Math.abs(value(s, 0)) + 1e-7)
  })

  it('fades out at a stop and resumes at the very sample after the fade, faded in', () => {
    const o = made()
    for (let at = 0; at < 960 * 8; at += 960) o.queue.push(chunk(at, 960))
    o.queue.push({ type: 'play' })
    run(o, 4)
    o.queue.push({ type: 'stop' })
    const stopped = run(o, 3, 4 * 128)
    expect(stopped.posts.filter((m) => m.type === 'stop')).toEqual([{ type: 'stop', epoch: 0, frame: 4 * 128 + 8, sample: 4 * 128 + 8, underrun: false }])
    expect(stopped.left.slice(8).every((x) => x === 0)).toBe(true)
    o.queue.push({ type: 'play' })
    const again = run(o, 2, 7 * 128)
    expect(again.posts[0]).toEqual({ type: 'start', epoch: 0, frame: 7 * 128, sample: 520 })
    for (let i = 8; i < 256; i++) expect(again.left[i]).toBeCloseTo(value(520 + i, 0), 6)
  })

  it('fades out where the samples run short, counts the underrun, and starts again at the same sample', () => {
    const o = made()
    o.queue.push(chunk(0, 300), { type: 'play' })
    const { posts, left } = run(o, 3)
    const stop = posts.find((m) => m.type === 'stop')!
    expect(stop).toMatchObject({ underrun: true })
    // faded out before the samples ran out: the last sample played is near silence, never cut off at the signal
    const f = (stop as { frame: number }).frame
    expect(Math.abs(left[f - 1]!)).toBeLessThan(0.05 * Math.abs(value(f - 1, 0)))
    expect(left.slice(f).every((x) => x === 0)).toBe(true)
    expect(o.underruns).toBe(1)
    const at = (stop as { sample: number }).sample
    expect(at).toBeLessThanOrEqual(300)
    o.queue.push(chunk(300, 960))
    const again = run(o, 2, 3 * 128)
    expect(again.posts[0]).toMatchObject({ type: 'start', sample: at })
    for (let i = 8; i < 200; i++) expect(again.left[i]).toBeCloseTo(value(at + i, 0), 6)
  })

  it('takes a flush after the fade out it asks for, drops what was before it and plays from its sample', () => {
    const o = made()
    o.queue.push(chunk(0, 2000), { type: 'play' })
    run(o, 2)
    // after the flush: a chunk of the old epoch over the same samples (wrong values), then the new epoch's
    o.queue.push({ type: 'flush', epoch: 1, at: 50_000 }, chunk(50_000, 960, 0, 0.25), chunk(50_000, 2000, 1))
    const { posts, left } = run(o, 4, 256)
    expect(posts.find((m) => m.type === 'stop')).toMatchObject({ epoch: 0, sample: 256 + 8, underrun: false })
    const start = posts.find((m) => m.type === 'start')!
    expect(start).toMatchObject({ epoch: 1, sample: 50_000 })
    const f = (start as { frame: number }).frame - 256
    for (let i = 8; i < 100; i++) expect(left[f + i]).toBeCloseTo(value(50_000 + i, 0), 6)
    expect(o.chunks.every((c) => c.at >= 50_000)).toBe(true)
  })

  it('ends at the track\'s end without an underrun; a stop during a fade in fades out from the gain it reached', () => {
    const o = made()
    // fewer samples left than a start asks for: it starts all the same
    o.start = 1000
    o.queue.push(chunk(0, 500), { type: 'end', epoch: 0, at: 500 }, { type: 'play' })
    const { posts } = run(o, 6)
    expect(posts.find((m) => m.type === 'stop')).toMatchObject({ sample: 500, underrun: false })
    expect(o.underruns).toBe(0)
    const p = made()
    p.fade = 64
    p.queue.push(chunk(0, 4000), { type: 'play' })
    const first = [new Float32Array(32), new Float32Array(32)]
    render(p, first, 0, () => undefined)
    p.queue.push({ type: 'stop' })
    const second = [new Float32Array(32), new Float32Array(32)]
    render(p, second, 32, () => undefined)
    const gain = (x: number, s: number) => x / value(s, 1)
    expect(Math.abs(gain(second[1]![0]!, 32) - gain(first[1]![31]!, 31))).toBeLessThan(0.05)
  })

  it('fades out whole before every underrun, whatever is left when the samples run short (check-sound1)', () => {
    // a fade begun under a fade's length from the end would be cut off at the signal: a click
    for (let length = 200; length < 700; length++) {
      const o = made()
      o.queue.push(chunk(0, length), { type: 'play' })
      const { posts, left } = run(o, 8)
      const stop = posts.find((m) => m.type === 'stop') as { frame: number, underrun: boolean }
      expect(stop.underrun).toBe(true)
      expect(Math.abs(left[stop.frame - 1]!)).toBeLessThan(0.05 * Math.abs(value(stop.frame - 1, 0)))
    }
  })

  it('takes nothing of an older epoch after a flush: neither its samples nor its end (check-sound1)', () => {
    const o = made()
    o.queue.push({ type: 'flush', epoch: 1, at: 0 }, chunk(0, 300, 0, 0.25), { type: 'end', epoch: 0, at: 300 }, chunk(0, 2000, 1), { type: 'play' })
    const { posts, left } = run(o, 6)
    expect(o.end).toBe(Infinity)
    expect(posts.filter((m) => m.type === 'stop')).toEqual([])
    for (let i = 8; i < 700; i++) expect(left[i]).toBeCloseTo(value(i, 0), 6)
  })

  it('says the track ended once its last sample is played, and at once when a seek lands past it (check-sound1)', () => {
    const o = made()
    o.queue.push(chunk(0, 500), { type: 'end', epoch: 0, at: 500 }, { type: 'play' })
    const { posts } = run(o, 8)
    const stop = posts.find((m) => m.type === 'stop') as { frame: number }
    expect(posts.filter((m) => m.type === 'ended')).toEqual([{ type: 'ended', epoch: 0, frame: stop.frame, sample: 500 }])
    // a seek past the track's end, while playing: nothing to play, the end said at once
    o.queue.push({ type: 'flush', epoch: 1, at: 1000 }, { type: 'end', epoch: 1, at: 600 })
    const after = run(o, 3, 8 * 128)
    expect(after.posts.filter((m) => m.type === 'ended')).toEqual([{ type: 'ended', epoch: 1, frame: 8 * 128, sample: 1000 }])
    expect(after.posts.filter((m) => m.type === 'start')).toEqual([])
  })

  it('passes over a gap in the samples: fades out before it, starts again at the chunk after it', () => {
    // a start longer than a quantum and a fade, as the real one (0.2 s)
    const o = { ...made(), start: 200 }
    o.queue.push(chunk(0, 300), chunk(1300, 1000), { type: 'play' })
    const { posts, left } = run(o, 6)
    const stop = posts.find((m) => m.type === 'stop') as { frame: number, sample: number }
    expect(stop.sample).toBeLessThanOrEqual(300)
    expect(Math.abs(left[stop.frame - 1]!)).toBeLessThan(0.05 * Math.abs(value(stop.frame - 1, 0)))
    expect(posts.filter((m) => m.type === 'start')[1]).toMatchObject({ sample: 1300 })
  })

  it('starts only once `start` samples lie ahead (or the rest of the track)', () => {
    const o = made()
    o.queue.push(chunk(0, 40), { type: 'play' })
    expect(run(o, 2).posts.filter((m) => m.type === 'start')).toEqual([])
    o.queue.push(chunk(40, 40))
    expect(run(o, 1, 256).posts[0]).toMatchObject({ type: 'start', frame: 256, sample: 0 })
  })

  it('says where it reads every 8 quanta', () => {
    const o = made()
    o.queue.push(chunk(0, 4000), { type: 'play' })
    const { posts } = run(o, 16)
    const status = posts.filter((m) => m.type === 'status')
    expect(status).toHaveLength(2)
    expect(status[0]).toMatchObject({ frame: 7 * 128, read: 8 * 128, ahead: 4000 - 8 * 128, playing: true, underruns: 0 })
  })
})
