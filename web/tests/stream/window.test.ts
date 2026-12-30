import type { VideoTrack } from '../../src/stream/mp4.ts'

import { describe, expect, it } from 'vite-plus/test'

import { outputsIn } from '../../src/record/index.ts'
import { checkedAt, stepAt } from '../../src/record/timeline.ts'
import { playbackShot, type PlaybackShot } from '../../src/stream/selection.ts'
import { append, appendEnd, bufferedEnd, connectDisplay, displayInterval, feedOf, frameOffset, intervalOf, MAX_BYTES, prefixReady, ready, scanEnd, timeAt, windowOf } from '../../src/stream/window.ts'

const track: VideoTrack = { id: 1, timescale: 90_000, config: { codec: 'avc1.640028' }, defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4 }
const sample = (i: number, key = false) => ({ time: Math.round(i * 1001 / 24) / 1000, key, data: Uint8Array.of(i) })
const group = (start: number, count: number) => Array.from({ length: count }, (_, i) => sample(start + i, !i))
const RATES = [30, 36, 40, 48, 60, 120] as const

it.for(RATES)('counts each checked slot at %i including midpoint ties and the true final drawing', (rate) => {
  const step = stepAt(rate)
  for (let count = 1; count <= 24; count++) {
    const frames = []
    for (let k = 0; 24 * k < rate * count; k++) frames.push(Math.min(count - 1, Math.floor(24 * k / rate + 0.5)))
    for (let i = 0; i < count; i++) {
      const first = frames.indexOf(i)
      expect(outputsIn(i, i, count, step)).toEqual({ first, outputs: frames.lastIndexOf(i) - first + 1 })
    }
  }
})

describe.for(RATES)('presentation across adjacent sections of one checked shot at %i pictures a second', (rate) => {
  const section = (from: number, holds: number[] = []): PlaybackShot => playbackShot({
    frames: [from, from + 119], ...outputsIn(from, from + 119, Infinity, stepAt(rate)), step: stepAt(rate), verdict: 'moved',
    moved: { tracks: [], lead: 0, tau: 0.01, held: holds.map((k) => ({ k, t: 0, why: 'edge' })) },
  })!
  it.for([0, 1].flatMap((from) => [[], [0], [0, 1, 2], [0, 3]].map((opening) => ({ from, opening }))))(
    'matches one uninterrupted display queue after a source copy, starting at $from, with a section that begins with the holds $opening', ({ from, opening }) => {
    const s = windowOf(track, 0, undefined, rate)
    append(s, group(0, 400), true)
    const a = section(from, [17]), b = section(from + 120, opening), c = section(from + 240, [7])
    connectDisplay(s, a, b)
    connectDisplay(s, b, c)
    const all = new Set([17, ...opening.map((k) => a.outputs + k), a.outputs + b.outputs + 7])
    for (const part of [a, b, c]) {
      const flags = new Set(part.moved!.held!.map((h) => h.k))
      for (let k = part.first; k < part.first + part.outputs; k++) {
        const expected = displayInterval(s, k, a.first, a.outputs + b.outputs + c.outputs, all, all, { step: stepAt(rate) })
        expect(displayInterval(s, k, part.first, part.outputs, flags, part.sourceHolds, part)).toEqual(expected)
      }
    }
  })

  it('keeps the preceding verified step when the next section opens on a copy', () => {
    const s = windowOf(track, 0, undefined, rate)
    append(s, group(0, 300), true)
    const a = section(0), b = section(120, [0])
    connectDisplay(s, a, b)
    expect(b.sourceHolds?.has(0)).toBe(true)
    const before = (a.first + a.outputs - 1) * 24 / rate
    expect(b.previousStep).toBe(Number.isInteger(before) ? undefined : Math.floor(before))
    expect(a.nextStep).toBeUndefined()
    expect(a.continues).toBeUndefined()
  })

  it.for(['gap', 'trailing hold'])('does not predict past a %s', (kind) => {
    const s = windowOf(track, 0, undefined, rate)
    append(s, group(0, 300), true)
    const last = section(0).outputs - 1
    expect(last).toBe(Math.ceil(119.5 * rate / 24) - 1)
    const a = section(0, kind === 'trailing hold' ? [last] : [])
    // no copy can open the overlay
    const b = section(kind === 'gap' ? 121 : 120, [0])
    connectDisplay(s, a, b)
    expect(a.continues).toBeUndefined()
    expect(b.continuation).toBeUndefined()
    expect(b.sourceHolds).toBeUndefined()
  })
})

it.for([[120, 60], [60, 120], [40, 30], [30, 40]] as const)('goes from a section at %i pictures a second to one at %i without a gap, wherever they meet', (rates) => {
  const s = windowOf(track, 0)
  append(s, group(0, 300), true)
  // The outputs of 30 and 40 stand the same way in the drawings again after twelve of them.
  for (let joint = 120; joint < 132; joint++) {
    const [a, b] = rates.map((rate, i) => {
      const frames: [number, number] = i ? [joint, 299] : [0, joint - 1]
      return playbackShot({ frames, ...outputsIn(...frames, Infinity, stepAt(rate)), step: stepAt(rate), verdict: 'moved', moved: { tracks: [], lead: 0, tau: 0.01 } })!
    }) as [PlaybackShot, PlaybackShot]
    connectDisplay(s, a, b)
    const [last, next] = ([[a, a.first + a.outputs - 1], [b, b.first]] as const).map(([x, k]) => displayInterval(s, k, x.first, x.outputs, new Set(), undefined, x)!)
    expect(next!.from).toBe(last!.to)
    expect(next!.notBefore).toBe(last!.notBefore)
    // Half a picture and a tenth of a drawing after the next one is due, as inside a section. The times are in whole ms.
    expect(Math.abs(last!.until - next!.at - 0.5 / rates[1] - 0.1 / 24), `drawing ${joint}`).toBeLessThan(0.0015)
  }
})

describe('a final buffered range retained by the same source', () => {
  const range = { from: sample(48).time, to: sample(96).time }
  const tail = () => {
    const s = windowOf(track, range.from)
    append(s, [...group(48, 24), ...group(72, 24)], true)
    return s
  }
  it.for([0, 1, 7, 24, 31])('joins in decode order with %i packets of matching overlap', (overlap) => {
    const end = tail()
    const saved = bufferedEnd(end, range)
    expect(saved).toHaveLength(48)
    expect(saved[0]!.data).toBe(end.groups[0]!.samples[0]!.data)
    const s = windowOf(track, 0)
    append(s, [...group(0, 24), ...group(24, 24), ...saved.slice(0, overlap)])
    expect(appendEnd(s, saved)).toBe(true)
    expect([s.next, s.bytes, s.complete]).toEqual([96, 96, true])
    expect(s.groups.flatMap((g) => g.samples.map((x) => x.n))).toEqual(Array.from({ length: 96 }, (_, n) => n))
    expect(appendEnd(s, saved)).toBe(false)
  })
  it('keeps only the charged bytes when an overlap ends inside a shared packet buffer', () => {
    const end = tail()
    for (const g of end.groups) {
      const bytes = Uint8Array.from(g.samples, (p) => p.data[0]!)
      g.samples.forEach((p, i) => { p.data = bytes.subarray(i, i + 1) })
    }
    const saved = bufferedEnd(end, range)
    const s = windowOf(track, 0)
    append(s, [...group(0, 24), ...group(24, 24), ...group(48, 24), ...group(72, 7)])
    expect(appendEnd(s, saved)).toBe(true)
    const packets = s.groups.flatMap((g) => g.samples)
    const buffers = new Set(packets.map((p) => p.data.buffer))
    expect([...buffers].reduce((n, b) => n + b.byteLength, 0)).toBe(s.bytes)
    expect(packets.map((p) => p.data[0])).toEqual(Array.from({ length: 96 }, (_, i) => i))
  })

  it('checks every byte of an unaligned overlapping packet, including a partial final word', () => {
    for (let length = 1; length <= 11; length++) {
      const s = windowOf(track, 0)
      const live = new Uint8Array(length + 2).fill(1).subarray(1, length + 1).fill(255)
      const saved = new Uint8Array(length + 3).fill(2).subarray(3).fill(255)
      append(s, [{ ...sample(0, true), data: live }])
      const end = [{ ...sample(0, true), data: saved }]
      for (let i = 0; i < length; i++) {
        saved[i] = 254
        expect(appendEnd(s, end)).toBe(false)
        expect(s.pending[0]!.data).toBe(live)
        saved[i] = 255
      }
      expect(appendEnd(s, end)).toBe(true)
    }
  })

  it('checks the entire overlapping sequence, including reordered pictures', () => {
    const saved = bufferedEnd(tail(), range)
    const prefix = [...group(0, 24), ...group(24, 24)]
    const ordered = [saved[0]!, saved[3]!, saved[1]!, saved[2]!, ...saved.slice(4)]
    const s = windowOf(track, 0)
    append(s, [...prefix, ...ordered.slice(0, 2)])
    expect(appendEnd(s, ordered)).toBe(true)
    expect(s.groups[2]!.samples.slice(0, 4).map((x) => x.n)).toEqual([48, 51, 49, 50])
  })
  it.for(['gap', 'mismatch', 'duplicate', 'missing end', 'open group', 'over budget'])(
    'leaves the current run usable after an invalid handoff (%s)', (fault) => {
      const end = tail()
      if (fault === 'missing end') end.complete = false
      if (fault === 'open group') end.groups[0]!.samples[0]!.open = true
      if (fault === 'over budget') end.groups[0]!.bytes = MAX_BYTES
      const saved = bufferedEnd(end, range)
      const s = windowOf(track, 0)
      append(s, [...group(0, 24), ...group(24, fault === 'gap' ? 23 : 24)])
      if (fault === 'mismatch') append(s, [sample(48, true), { ...sample(49), data: Uint8Array.of(191) }])
      if (fault === 'duplicate') saved[26] = saved[25]!
      const before = structuredClone(s)
      expect(appendEnd(s, saved)).toBe(false)
      expect(s).toEqual(before)
      append(s, [sample(fault === 'gap' ? 47 : fault === 'mismatch' ? 50 : 48)])
    })
  it('requires both endpoints and a complete closed key frame at the start of the range', () => {
    expect(bufferedEnd(tail(), { ...range, to: range.to + 1 })).toEqual([])
    expect(bufferedEnd(tail(), { ...range, from: range.from + 0.25 })).toEqual([])
    expect(bufferedEnd(tail(), { ...range, from: range.from + 0.018 })).toHaveLength(48)
    expect(bufferedEnd(tail(), { ...range, from: sample(72).time })).toHaveLength(24)
  })
  it.for([720, 996, 1440, 1441])('restores a buffered ending of %i pictures only within the player lead', (count) => {
    // The player reads one group at 16.016 s and joins the retained range at 17.017 s.
    const s = windowOf(track, 0)
    const last = 408 + count
    const samples = Array.from({ length: last }, (_, n) => sample(n, n % 24 === 0))
    append(s, samples, true)
    const end = bufferedEnd(s, { from: 17.017, to: sample(last).time })
    const next = windowOf(track, 16.35, 0)
    append(next, samples.slice(384, 408))
    if (count > 1440) {
      expect(end).toHaveLength(0)
      expect(appendEnd(next, samples.slice(408))).toBe(false)
      expect(next.pending).toHaveLength(24)
      return
    }
    expect(end).toHaveLength(count)
    expect(appendEnd(next, end)).toBe(true)
    expect([next.complete, next.next, frameOffset(next)]).toEqual([true, 24 + count, 384])
    expect(timeAt(next, 24)).toBe(17.017)
    expect(timeAt(next, next.next - 1)).toBe(sample(last - 1).time)
  })
  it.for([0, 1])('checks the whole transfer against 16 MiB plus %i bytes in both directions', (extra) => {
    const packets = [...group(48, 24), ...group(72, 24)]
    packets[47]!.data = new Uint8Array(16 * 1024 * 1024 - 47 + extra)
    const earlier = windowOf(track, range.from)
    append(earlier, packets, true)
    expect(bufferedEnd(earlier, range)).toHaveLength(extra ? 0 : 48)
    const next = windowOf(track, 0)
    append(next, [...group(0, 24), ...group(24, 24), ...packets.slice(0, 3)])
    expect(appendEnd(next, packets)).toBe(!extra)
    expect(next.complete).toBe(!extra)
    expect(next.bytes).toBe(extra ? 51 : 16 * 1024 * 1024 + 48)
  })
})

describe('the rolling stream', () => {
  it('keeps B frames split across appends and starts the next decode from its own key frame', async () => {
    const s = windowOf(track, 0)
    append(s, [sample(0, true), sample(3)])
    expect(feedOf(s, 0, 1)).toBeUndefined()
    append(s, [sample(1), sample(2), ...group(4, 4)])
    expect(s.next).toBe(4)
    append(s, group(8, 6), true)
    const { feed, base } = feedOf(s, 0, 2)!
    expect(base).toBe(0)
    expect(feed.units.slice(0, 8).map((x) => x.n)).toEqual([0, 3, 1, 2, 4, 5, 6, 7])
    expect(await feed.data(1)).toEqual(Uint8Array.of(3))
    expect(feedOf(s, 6, 10)?.base).toBe(4)
    expect(timeAt(s, 1)).toBe(0.042)
    expect(s.complete).toBe(true)
    expect(() => append(s, [])).toThrow(/after end/)
  })

  it('reads each incoming timestamp once to index reordered pictures without mutating the packets', () => {
    const s = windowOf(track, 0)
    const order = [4, 7, 5, 6, 10, 8, 9, 11]
    let reads = 0
    const packets = order.map((n) => {
      const p = sample(n, n === 4)
      return Object.freeze({ ...p, get time() { reads++; return p.time } })
    })
    append(s, [...group(0, 4), ...packets], true)
    expect(reads).toBe(packets.length)
    expect(s.groups[1]!.times).toEqual(group(4, 8).map((x) => x.time))
    expect(s.groups[1]!.samples.map((x) => x.n)).toEqual(order)
    packets.forEach((p, i) => expect(s.groups[1]!.samples[i]!.data).toBe(p.data))
  })

  it('bounds packet group lookups for recent, missing and evicted pictures', () => {
    const s = windowOf(track, 0)
    append(s, Array.from({ length: 2200 }, (_, n) => sample(n, true)), true)
    const first = s.groups[0]!.first
    expect(first).toBeGreaterThan(0)
    let probes = 0
    for (const g of s.groups) {
      const { last } = g
      Object.defineProperty(g, 'last', { get: () => { probes++; return last } })
    }
    const limit = Math.ceil(Math.log2(s.groups.length + 1)) + 4
    for (const n of [first - 1, first, 1111, s.next - 1, s.next]) {
      probes = 0
      const valid = n >= first && n < s.next
      expect(timeAt(s, n)).toBe(valid ? sample(n).time : undefined)
      expect(probes).toBeLessThanOrEqual(limit)
      probes = 0
      expect(feedOf(s, n, n)?.base).toBe(valid ? n : undefined)
      expect(probes).toBeLessThanOrEqual(limit + 48)
    }
    expect(feedOf(s, first - 1, first)).toBeUndefined()
    expect(feedOf(s, first, s.next)).toBeUndefined()
    expect(feedOf(s, s.next - 1, first)).toBeUndefined()
  })

  it('keeps decode-order packet references private across lookahead and eviction', async () => {
    const s = windowOf(track, 0)
    append(s, [...group(0, 480), ...group(480, 480), ...group(960, 480)])
    const wanted = s.groups.flatMap(g => g.samples)
    const fixed = feedOf(s, 479, 959, true)!
    expect(fixed.samples).toHaveLength(1008)
    expect(fixed.samples.slice(0, 960).every((x, i) => x === wanted[i])).toBe(true)
    expect(fixed.feed.stamps?.at(-1)).toBe(Math.round(sample(1007).time * 1e6))
    expect(s.groups.map(g => g.samples.length)).toEqual([480, 480])
    append(s, [...group(1440, 480), ...group(1920, 480)], true)
    expect(feedOf(s, 479, 959, true)).toBeUndefined()
    expect(await fixed.feed.data(479)).toBe(wanted[479]!.data)
    expect(await fixed.feed.data(480)).toBe(wanted[480]!.data)
    const tail = feedOf(s, 2399, 2399, true)!
    expect(tail.samples).toHaveLength(528)
    expect(s.groups.at(-1)!.samples).toHaveLength(480)
    expect(tail.feed.stamps?.at(-1)).toBe(Math.round(sample(2399).time * 1e6) + 48)
  })

  it('keeps decoder lookahead across several very short groups', () => {
    const s = windowOf(track, 0)
    append(s, [...group(0, 42), ...group(42, 3), ...group(45, 44)])
    expect(ready(s, s.groups[0]!)).toBe(false)
    append(s, [sample(89)])
    expect(ready(s, s.groups[0]!)).toBe(true)
    expect(feedOf(s, 0, 41)!.feed.units).toHaveLength(90)
    expect(s.next).toBe(45)
    append(s, group(90, 3))
    expect(ready(s, s.groups[0]!)).toBe(true)
    expect(ready(s, s.groups[1]!)).toBe(true)
    expect(ready(s, s.groups[2]!)).toBe(false)
    append(s, [], true)
    expect(ready(s, s.groups[1]!)).toBe(true)
    expect(feedOf(s, 0, 41)!.feed.units).toHaveLength(90)
    expect(feedOf(s, 42, 44)!.feed.units).toHaveLength(51)
  })

  it('ends a non-rolling portable read at the last required group and still includes the open group predecessor', () => {
    const s = windowOf({ ...track, config: { codec: 'hvc1.2.4.L120.B0' } }, 0)
    append(s, [...group(0, 24), { ...sample(26, true), open: true }, sample(24), sample(25),
      ...group(27, 45).map((x) => ({ ...x, key: false })), ...group(72, 240)], true)
    expect(feedOf(s, 24, 71)!.samples).toHaveLength(312)
    s.planes = () => { throw new Error('portable reader') }
    expect(feedOf(s, 0, 23)!.samples).toHaveLength(24)
    const { base, feed, samples } = feedOf(s, 24, 71)!
    expect(base).toBe(0)
    expect(samples).toHaveLength(72)
    expect(feed.units.map((u) => u.n)).toEqual(samples.map((p) => p.n))
    expect(feedOf(s, 26, 71)!.samples).toHaveLength(48)
    expect(feedOf(s, 24, 71, true)!.samples).toHaveLength(312)
  })

  it('uses real packets after an AVC IDR only for reordering until their own group closes', async () => {
    const s = windowOf(track, 0)
    const future = [sample(72, true), sample(75), sample(73), sample(74), ...group(76, 52).map((x) => ({ ...x, key: false }))]
    append(s, [...group(0, 24), ...group(24, 48), ...future])
    expect(ready(s, s.groups[1]!)).toBe(true)
    const { feed, base } = feedOf(s, 24, 71)!
    expect(base).toBe(24)
    expect(feed.units).toHaveLength(96)
    expect(feed.units.slice(48).map((u) => u.n)).toEqual(Array.from({ length: 48 }, (_, i) => i + 48))
    expect(await feed.data(49)).toBe(future[1]!.data)
    expect(await feed.data(95)).toBe(future[47]!.data)
    expect(s.next).toBe(72)
    expect(s.bytes).toBe(128)
    expect(s.pending).toHaveLength(56)
    expect(timeAt(s, 72)).toBeUndefined()
    expect(feedOf(s, 71, 72)).toBeUndefined()
    expect(scanEnd(s, s.groups[0]!)).toBe(71)
    append(s, [sample(128, true)])
    expect(s.groups[2]!.samples.slice(0, 4).map((u) => u.n)).toEqual([72, 75, 73, 74])
    expect(feed.units[49]!.n).toBe(49)
    expect(await feed.data(49)).toBe(future[1]!.data)
  })

  it('drains closed portable groups but never borrows packets from an open group for WebCodecs', () => {
    const s = windowOf({ ...track, config: { codec: 'hvc1.2.4.L120.B0' } }, 0)
    append(s, [...group(0, 24), { ...sample(26, true), open: true }, sample(24), sample(25),
      ...group(27, 51).map((x) => ({ ...x, key: false }))])
    expect(ready(s, s.groups[0]!)).toBe(false)
    expect(feedOf(s, 0, 23)!.feed.units).toHaveLength(24)
    s.planes = () => { throw new Error('portable reader') }
    expect(ready(s, s.groups[0]!)).toBe(true)
    expect(feedOf(s, 0, 23)!.feed.units).toHaveLength(24)
    expect(feedOf(s, 24, 25)).toBeUndefined()
    append(s, [sample(78, true)])
    expect(ready(s, s.groups[1]!)).toBe(true)
    expect(feedOf(s, 24, 77)!.base).toBe(0)
  })

  it('loans a partial AVC lead only to a prefix probe and keeps reordered packet times', async () => {
    const s = windowOf(track, 0)
    const next = [sample(24, true), sample(27), sample(25), sample(26)]
    append(s, [...group(0, 24), ...next, sample(28), sample(29), sample(30)])
    const first = s.groups[0]!
    expect(prefixReady(s, first)).toBe(false)
    append(s, [sample(31)])
    expect(prefixReady(s, first)).toBe(true)
    expect(ready(s, first)).toBe(false)
    expect(feedOf(s, 0, 23, true)!.feed.units).toHaveLength(24)
    const short = feedOf(s, 0, 23, 'prefix')!.feed
    expect(short.units).toHaveLength(32)
    expect(timeAt(s, 24)).toBeUndefined()
    expect(s.next).toBe(24)
    append(s, [...group(32, 16).map(p => ({ ...p, key: false })), ...group(48, 24)])
    const full = feedOf(s, 0, 23, true)!.feed
    expect(ready(s, first)).toBe(true)
    expect(short.units[25]!.n).toBe(25)
    expect(full.units[25]!.n).toBe(27)
    expect(await short.data(25)).toBe(next[1]!.data)
    expect(short.stamps).toEqual(full.stamps!.slice(0, 32))
  })

  it('waits for a single clock after a seek before a prefix probe', () => {
    const s = windowOf(track, 100, 0)
    const data = [...group(0, 24), ...group(24, 12), sample(36, true)].map((p, i) => ({ ...p, time: 100 + i / 24 }))
    append(s, data.slice(0, 32))
    const first = s.groups[0]!
    expect(s.steps.length).toBeGreaterThan(1)
    expect(prefixReady(s, first)).toBe(false)
    append(s, data.slice(32))
    expect(s.steps).toEqual([1 / 24])
    expect(prefixReady(s, first)).toBe(true)
    expect(s.offset).toBeUndefined()
  })

  it('keeps lookahead out of the choice of drawing cadence after a seek', () => {
    const s = windowOf(track, 100, 0)
    const at = (i: number, key: boolean) => ({ ...sample(i, key), time: 100 + i / 24 })
    append(s, Array.from({ length: 72 }, (_, i) => at(i, i === 0 || i === 12)))
    expect(s.steps.length).toBeGreaterThan(1)
    expect(ready(s, s.groups[0]!)).toBe(false)
    s.planes = () => { throw new Error('portable reader') }
    expect(ready(s, s.groups[0]!)).toBe(false)
    append(s, [at(72, true)])
    expect(ready(s, s.groups[1]!)).toBe(true)
    expect(frameOffset(s)).toBe(2400)
  })

  it('repeats a key for WebCodecs only at the actual end of an AVC stream', async () => {
    const s = windowOf(track, 0)
    append(s, [...group(0, 48), ...group(48, 12)])
    expect(feedOf(s, 0, 47)!.feed.units).toHaveLength(48)
    append(s, [], true)
    const { feed, base } = feedOf(s, 48, 59)!
    expect(base).toBe(48)
    expect(feed.units.length).toBeGreaterThan(12)
    expect(s.next).toBe(60)
    expect(s.bytes).toBe(60)
    expect(timeAt(s, 60)).toBeUndefined()
    const lastKey = await feed.data(0)
    for (const [i, unit] of feed.units.entries()) {
      if (i < 12) continue
      expect(unit).toEqual({ n: i, key: true })
      expect(await feed.data(i)).toBe(lastKey)
    }
    expect(feedOf(s, 0, 2)!.feed.units).toHaveLength(60)
    s.planes = () => { throw new Error('portable reader') }
    expect(feedOf(s, 48, 59)!.feed.units).toHaveLength(12)
    const hevc = windowOf({ ...track, config: { codec: 'hev1.2.4.L120.B0' } }, 0)
    append(hevc, group(0, 12), true)
    expect(feedOf(hevc, 0, 11)!.feed.units).toHaveLength(12)
  })

  it.for(RATES.flatMap((rate) => [1, 2, 15, 16, 61, 62].map((n) => [n, rate] as const)))(
    'fits every measured output of a %i frame movie inside its own drawing at %i pictures a second', ([n, rate]) => {
    const s = windowOf(track, 0, undefined, rate)
    append(s, group(0, n), true)
    const step = stepAt(rate), { outputs } = outputsIn(0, n - 1, n, step)
    let edge = 0
    for (let k = 0; k < outputs; k++) {
      const slot = intervalOf(s, k, step)!
      expect(slot.frame).toBe(Math.min(n - 1, Math.floor(k * 24 / rate + 0.5)))
      expect(slot.from).toBe(edge)
      expect(slot.to).toBeGreaterThan(slot.from)
      expect(slot.from).toBeGreaterThanOrEqual(timeAt(s, slot.frame)!)
      const start = timeAt(s, slot.frame)!, end = timeAt(s, slot.frame + 1) ?? sample(n - 1).time + s.steps[0]!
      expect(slot.to).toBeLessThanOrEqual(end)
      // The first and the last drawing have a rule of their own, but the same time to come late.
      if (slot.frame % (n - 1 || 1) === 0) expect(slot.until - slot.to).toBeCloseTo((12 / rate + 0.1) * (end - start), 9)
      edge = slot.to
    }
    expect(edge).toBe(sample(n - 1).time + s.steps[0]!)
    expect(intervalOf(s, outputs, step)).toBeUndefined()
    const held = new Set([outputs - 1])
    const stop = intervalOf(s, outputs - 1, step)!
    expect(displayInterval(s, outputs - 1, 0, outputs, held, undefined, { step })).toBeUndefined()
    if (outputs > 1) expect(displayInterval(s, outputs - 2, 0, outputs, held, undefined, { step })!.to).toBe(stop.from)
  })

  it.for([[30, 0.02, 0.043], [36, 0.02, 0.043], [40, 0.016, 0.043], [48, 0.01, 0.032], [60, 0.012, 0.022], [120, 0.008, 0.009]] as const)(
    'places each interpolated frame over the source picture whose timing it keeps at %i pictures a second', ([rate, least, most]) => {
    const s = windowOf(track, 0), step = stepAt(rate)
    append(s, [...group(0, 49), ...group(49, 48)], true)
    expect(s.steps[0]).toBe(1001 / 24000)
    for (let k = 0; k < 238 * rate / 60; k++) {
      const { frame, from, to } = intervalOf(s, k, step)!
      expect(frame).toBe(Math.round(k * 24 / rate))
      expect(from).toBeGreaterThanOrEqual(timeAt(s, frame)!)
      expect(from).toBeLessThan(timeAt(s, frame + 1)!)
      expect(to).toBeLessThanOrEqual(timeAt(s, frame + 1)!)
      expect(to).toBe(intervalOf(s, k + 1, step)!.from)
      // The movie's first drawing has no half before it, so three outputs share it at 120.
      if (frame) expect(to - from).toBeLessThan(most)
      expect(to - from).toBeGreaterThan(least)
    }
  })

  it('gives every drawing five equal intervals at 120 pictures a second, the drawing itself in the middle one', () => {
    const s = windowOf(track, 0)
    append(s, group(0, 48), true)
    // The pictures of the film's last drawing are shorter.
    for (let n = 1; n < 46; n++) {
      const t = timeAt(s, n)!, end = timeAt(s, n + 1)!, part = (x: number) => t + x * (end - t)
      for (let i = 0; i < 5; i++) {
        const slot = intervalOf(s, 5 * n - 2 + i, stepAt(120))!
        expect(slot.frame).toBe(n)
        expect(slot.from).toBeCloseTo(part(i / 5), 12)
        expect(slot.to).toBeCloseTo(part((i + 1) / 5), 12)
      }
    }
  })

  it('leaves a picture half way between two drawings to the second one, at 48 and 36 pictures a second', () => {
    const s = windowOf(track, 0)
    append(s, group(0, 48), true)
    for (let n = 1; n < 46; n++) {
      const t = timeAt(s, n)!, end = timeAt(s, n + 1)!
      // Where the pictures of drawing n begin and end. Every second one has a single picture at 36.
      const parts = (first: number, edges: number[], rate: 36 | 48) => edges.slice(1).forEach((edge, i) => {
        const slot = intervalOf(s, first + i, stepAt(rate))!
        expect([slot.frame, slot.from, slot.to]).toEqual([n, expect.closeTo(t + edges[i]! * (end - t), 12), expect.closeTo(t + edge * (end - t), 12)])
      })
      parts(2 * n - 1, [0, 0.25, 1], 48)
      parts(n % 2 ? (3 * n - 1) / 2 : 3 * n / 2, n % 2 ? [0, 0.5, 1] : [0, 1], 36)
    }
  })

  it('shows each output of 36 pictures a second over the same drawing as every second one of its checks', () => {
    const s = windowOf(track, 0), step = stepAt(36), checks = checkedAt(step)
    append(s, group(0, 48), true)
    expect(checks).toEqual([1, 3])
    for (let k = 0; k < 71; k++) expect(intervalOf(s, k, step)!.frame).toBe(intervalOf(s, 2 * k, checks)!.frame)
  })

  it.for([[30, 4], [40, 3], [60, 2]] as const)('shows each output of %i pictures a second over the same drawing as output %i times as far at 120', ([rate, stride]) => {
    const s = windowOf(track, 0)
    append(s, group(0, 48), true)
    for (let k = 0; k * stride < 235; k++) {
      expect(intervalOf(s, k, stepAt(rate))!.frame).toBe(intervalOf(s, k * stride, stepAt(120))!.frame)
    }
  })

  it.for(RATES.flatMap((rate) => [24, 23.976, 24000 / 1001].map((fps) => [fps, rate] as const)))(
    'keeps the same output times after seeking to an odd source frame at %s, %i pictures a second', ([fps, rate]) => {
    const zero = 0.059
    const block = (first: number, length: number) => group(first, length).map((f, i) =>
      ({ ...f, time: zero + Math.round(1000 * (first + i) / fps) / 1000 }))
    const full = windowOf(track, 0), step = stepAt(rate)
    append(full, block(0, 240), true)
    const sought = windowOf(track, 3, zero)
    append(sought, block(65, 175), true)
    for (let k = Math.ceil(164 * rate / 60); k < 598 * rate / 60; k++) {
      const original = intervalOf(full, k, step)!
      expect(intervalOf(sought, k, step)).toEqual({ ...original, frame: original.frame - 65 })
    }
  })

  // Drop a pan's first picture while it plays and the original returns until the next cut.
  it.for([[8, 48], [24, 240], [40, 24], [40, 48]])('keeps the longest pan while it plays at %i Mb/s in groups of %i', ([rate, length]) => {
    const s = windowOf(track, 0)
    const second = rate! * 1e6 / 8
    const data = new Uint8Array(Math.round(second * 1001 / 24000))
    let n = 0
    for (let at = 0; at < 150; at++) {
      // The player loads 30 seconds ahead.
      for (; n * 1001 / 24000 < at + 30; n++) append(s, [{ ...sample(n, n % length! === 0), data }])
      expect(timeAt(s, Math.max(0, Math.floor(at * 24000 / 1001) - 359)), `${at} s`).toBeDefined()
    }
  })

  it('uses one WebCodecs reader across small ready groups with full lookahead', () => {
    const s = windowOf(track, 0)
    for (let n = 0; n < 240; n += 12) append(s, group(n, 12))
    expect(scanEnd(s, s.groups[0]!)).toBe(119)
    expect(scanEnd(s, s.groups[12]!)).toBe(191)
    append(s, [], true)
    expect(scanEnd(s, s.groups[12]!)).toBe(239)
    s.planes = () => { throw new Error('portable reader') }
    expect(scanEnd(s, s.groups[0]!)).toBe(11)
    const large = windowOf(track, 0)
    append(large, [...group(0, 240), ...group(240, 96)], true)
    expect(scanEnd(large, large.groups[0]!)).toBe(239)
  })

  it('accepts 24 fps and preserves a nonzero seek origin without claiming a cut there', () => {
    const s = windowOf(track, 900)
    append(s, group(0, 120).map((x, i) => ({ ...x, time: 900 + i / 24 })), true)
    expect(s.steps).toEqual([1 / 24])
    expect(s.fromStart).toBe(false)
    expect(frameOffset(s)).toBe(900 * 24)
    expect(intervalOf(s, 5)).toBeUndefined()
    expect(intervalOf(s, 900 * 60 + 5)?.from).toBeCloseTo(900 + 2.3 / 24)
  })

  it('does not anchor the movie to a keyframe received when joining an existing run', () => {
    const s = windowOf(track, 0)
    append(s, group(241, 96), true)
    expect(s.fromStart).toBe(false)
    expect(frameOffset(s)).toBe(241)
    expect(intervalOf(s, 0)).toBeUndefined()
    expect(intervalOf(s, 602)?.frame).toBe(0)
  })

  it.for(RATES)('spaces %i pictures a second evenly across drawings, and keeps them to their own interval beside a skipped one', (rate) => {
    const s = windowOf(track, 0), step = stepAt(rate), apart = 24 / rate
    append(s, group(0, 48), true)
    const held = new Set([5, 12])
    const read = (k: number) => displayInterval(s, k, 0, 2 * rate, held, undefined, { step })
    expect(read(5)).toBeUndefined()
    expect(read(4)!.to).toBe(intervalOf(s, 5, step)!.from)
    expect(read(6)!.from).toBe(intervalOf(s, 5, step)!.to)
    // The first drawing has only its second half, and the pictures of the last one are shorter.
    for (let k = Math.ceil(1 / apart); (k + 1) * apart < 46.5; k++) {
      const d = read(k)
      if (!d) continue
      const { from, to, frame } = intervalOf(s, k, step)!
      expect(d).toMatchObject({ from, to, frame })
      const before = !held.has(k - 1), after = !held.has(k + 1)
      // The timestamps are whole milliseconds, and a picture may stay almost as long as its drawing after it.
      if (before) expect(Math.abs(d.at - (apart * (k - 0.5) + 0.5) * 1001 / 24000)).toBeLessThan(0.0008)
      else expect(d.at).toBe(d.from)
      if (after) expect(Math.abs(d.until - (apart * (k + 1) + 0.6) * 1001 / 24000)).toBeLessThan(0.0015)
      else expect(d.until).toBe(d.to)
      for (const n of held) {
        const stop = intervalOf(s, n, step)!
        expect(d.until <= stop.from || stop.to <= d.at).toBe(true)
      }
    }
  })

  it.for(RATES.flatMap((rate) => [46, 47, 48, 49, 50].map((n) => [n, rate] as const)))(
    'lets no picture outlast the next one, also in the last drawings of a film of %i at %i pictures a second', ([n, rate]) => {
    const s = windowOf(track, 0), step = stepAt(rate)
    append(s, group(0, n), true)
    const { first, outputs } = outputsIn(0, n - 1, n, step)
    for (let k = first; k < first + outputs; k++) {
      const { to, until } = displayInterval(s, k, first, outputs, new Set(), undefined, { step })!, next = intervalOf(s, k + 1, step)
      if (k === first + outputs - 1) expect(until).toBe(to)
      else {
        expect(until).toBeGreaterThan(to)
        expect(until).toBeLessThanOrEqual(next!.to)
      }
    }
  })

  it('reserves a held drawing for its exact source interval, even between consecutive holds', () => {
    const s = windowOf(track, 0)
    append(s, group(0, 48), true)
    const held = new Set([5, 6, 8, 13, 45])
    const copies = new Set([5, 6, 8, 13])
    const read = (k: number) => displayInterval(s, k, 0, 120, held, copies)
    expect(read(45)).toBeUndefined()
    expect(read(4)!.to).toBe(intervalOf(s, 5)!.from)
    for (const k of copies) {
      const picture = read(k)!
      const { from, to, frame } = intervalOf(s, k)!
      expect(picture).toMatchObject({ from, to, frame, sourceOnly: true })
      expect(picture).toMatchObject({ at: picture.from, until: picture.to })
      expect(read(k - 1)!.to).toBe(picture.from)
      expect(read(k + 1)!.from).toBe(picture.to)
      expect(read(k + 1)!.notBefore).toBe(read(0)!.from)
      expect(read(k + 1)!.holdEnd).toBe(picture.to)
    }
    expect(read(7)!.sourceOnly).toBeFalsy()
    expect(read(10)!.sourceOnly).toBeFalsy()
    expect(read(46)!.notBefore).toBe(intervalOf(s, 45)!.to)
    expect(read(46)!.holdEnd).toBeUndefined()
    expect(displayInterval(s, 8, 0, 120, held)).toBeUndefined()
    expect(displayInterval(s, 8, 0, 120, new Set(), copies)!.sourceOnly).toBeFalsy()
  })

  it('does not move the first or last boundary of a converted shot', () => {
    const s = windowOf(track, 0)
    append(s, group(0, 48), true)
    const h = new Set<number>()
    expect(displayInterval(s, 5, 5, 6, h)!.at).toBe(intervalOf(s, 5)!.from)
    expect(displayInterval(s, 10, 5, 6, h)!.until).toBe(intervalOf(s, 10)!.to)
    expect(displayInterval(s, 4, 5, 6, h)).toBeUndefined()
    expect(displayInterval(s, 11, 5, 6, h)).toBeUndefined()
  })

  it('begins a new run of pictures only after a skipped one', () => {
    const s = windowOf(track, 0)
    append(s, group(0, 8), true)
    const read = (k: number, held: number[] = []) => displayInterval(s, k, 2, 7, new Set(held))
    expect(read(4)?.notBefore).toBe(intervalOf(s, 2)!.from)
    expect(read(7, [1, 3])?.notBefore).toBe(intervalOf(s, 6)!.from)
  })

  it('skips a partial first group and rejects repeated, missing or irregular timestamps', () => {
    const s = windowOf(track, 0)
    append(s, [sample(0), ...group(2, 10)], true)
    expect(s.fromStart).toBe(false)
    expect(s.groups[0]?.times[0]).toBe(sample(2).time)
    for (const last of [sample(3), sample(5), sample(-1), { ...sample(4), time: 0.2 }]) {
      expect(() => append(windowOf(track, 0), [...group(0, 4), last], true)).toThrow()
    }
  })

  it.for([23.976, 24000 / 1001])('tracks %s through a full episode without switching rates or hiding a missing frame', (fps) => {
    const s = windowOf(track, 0)
    const block = (a: number) => group(a, 48).map((f, i) => ({ ...f, time: Math.round((a + i) * 1000 / fps) / 1000 }))
    for (let n = 0; n < 34_560; n += 48) append(s, block(n))
    expect(s.steps).toEqual([1 / fps])
    expect(timeAt(s, 34_500)).toBe(Math.round(34_500 * 1000 / fps) / 1000)
    const changed = structuredClone(s)
    const other = fps === 23.976 ? 24000 / 1001 : 23.976
    expect(() => append(changed, block(34_560).map((f, i) => ({ ...f, time: (34_560 + i) / other })), true)).toThrow(/continuous/)
    expect(() => append(s, block(34_561), true)).toThrow(/continuous/)
  })

  it('keeps the previous group for pictures presented before an HEVC random access point', () => {
    const s = windowOf(track, 0)
    const open = [{ ...sample(6, true), open: true }, sample(5), sample(4), sample(7)]
    append(s, [...group(0, 4), ...open], true)
    expect(s.groups[1]!.samples.map((x) => x.n)).toEqual([6, 5, 4, 7])
    expect(feedOf(s, 4, 7)?.base).toBe(0)
    expect(feedOf(s, 6, 7)?.base).toBe(4)
    const sought = windowOf(track, 0.25)
    append(sought, open, true)
    expect(sought.groups[0]!.times).toEqual([sample(6).time, sample(7).time])
    expect(sought.bytes).toBe(2)
    expect(sought.fromStart).toBe(false)
  })

  // Log Horizon 01 after a seek to 446.4 s, as the player handed it over: the open group at 441.066 s (frame 10575)
  // came without its three leading pictures and without the reference picture at 441.149 s (frame 10577).
  const sought = () => {
    const hevc = { ...track, config: { codec: 'hev1.2.4.L150.90' } }
    const open = (i: number) => ({ ...sample(i, true), open: true })
    const lost = [open(10575), ...[10576, 10583, 10580, 10578, 10579, 10581, 10582].map((i) => sample(i))]
    for (let i = 10584; i < 10823; i++) lost.push(sample(i))
    const next = [open(10825), sample(10824), sample(10823)]
    for (let i = 10826; i < 10850; i++) next.push(sample(i))
    return { s: windowOf(hevc, sample(10575).time, 0), lost, next }
  }

  it('leaves a sought open group with a lost picture on the original video and starts at the next key', () => {
    const { s, lost, next } = sought()
    append(s, [...lost, ...next], true)
    expect(s.origin).toBe(sample(10825).time)
    expect(s.groups.map((g) => [g.first, g.last])).toEqual([[0, 24]])
    expect(s.groups[0]!.times).toEqual(Array.from({ length: 25 }, (_, i) => sample(10825 + i).time))
    expect(s.groups[0]!.samples.map((x) => x.n)).toEqual(Array.from({ length: 25 }, (_, n) => n))
    expect([s.bytes, s.fromStart, s.complete]).toEqual([25, false, true])
  })

  it('still ends the run for a sought open group off the grid or a lost picture after the run has started', () => {
    const { s, lost, next } = sought()
    lost[5] = { ...lost[5]!, time: lost[5]!.time + 0.02 }
    expect(() => append(s, [...lost, ...next], true)).toThrow(/continuous/)
    const started = sought()
    append(started.s, [...started.lost, ...started.next])
    const after = [{ ...sample(10850, true), open: true }, ...Array.from({ length: 20 }, (_, i) => sample(10852 + i))]
    expect(() => append(started.s, after, true)).toThrow(/continuous/)
  })

  // The packets the window keeps, in decode order: the next key and its trailing pictures, never its leading ones.
  const keptOf = (next: { data: Uint8Array }[]) => [next[0]!, ...next.slice(3)].map((x) => x.data)

  it('leaves no trace of the dropped group in the bytes, the decoder feeds or the start of the run', async () => {
    const { s, lost, next } = sought()
    s.fromStart = true
    append(s, [...lost, next[0]!])
    expect([s.groups, s.pending, s.bytes, s.origin, s.next, s.fromStart]).toEqual([[], [next[0]], 1, undefined, 0, false])
    append(s, next.slice(1), true)
    expect([s.origin, s.next, s.bytes, s.fromStart]).toEqual([sample(10825).time, 25, 25, false])
    const kept = keptOf(next)
    expect(s.groups.flatMap((g) => g.samples.map((x) => x.data))).toEqual(kept)
    for (const rolling of [false, true]) {
      const { feed, base } = feedOf(s, 0, 24, rolling)!
      expect(base).toBe(0)
      expect(feed.units.map((u) => u.n)).toEqual(Array.from({ length: 25 }, (_, n) => n))
      const fed = await Promise.all(feed.units.map((_, i) => feed.data(i)))
      fed.forEach((data, i) => expect(data).toBe(kept[i]))
      if (rolling) expect(feed.stamps![0]).toBe(0)
    }
    expect(timeAt(s, 0)).toBe(sample(10825).time)
    expect(bufferedEnd(s, { from: sample(10825).time, to: sample(10850).time })).toEqual([])
    // A run from the very start whose first group lost a picture: the kept group does not start the movie.
    const open = (i: number) => ({ ...sample(i, true), open: true })
    const first = windowOf({ ...track, config: { codec: 'hev1.2.4.L150.90' } }, 0)
    append(first, [open(0), sample(1), ...group(3, 19).map((x) => ({ ...x, key: false })), open(24), sample(22), sample(23)])
    // The drop itself says the run does not start the movie, before the next group is closed.
    expect([first.pending.length, first.fromStart]).toEqual([3, false])
    append(first, group(25, 24).map((x) => ({ ...x, key: false })), true)
    expect([first.origin, first.next, first.bytes, first.fromStart, frameOffset(first)]).toEqual([sample(24).time, 25, 25, false, 24])
    expect(intervalOf(first, 0)).toBeUndefined()
    expect(intervalOf(first, 59)?.frame).toBe(0)
    expect(intervalOf(first, 59)!.from).toBeGreaterThanOrEqual(sample(24).time)
    expect(intervalOf(first, 58)).toBeUndefined()
  })

  it('drops a second damaged open group in turn and starts at the key after it', () => {
    const { s, lost, next } = sought()
    // The next group lost frame 10827. The key after it, 10850, leads with 10848 and 10849.
    const second = next.filter((x) => x.time < sample(10848).time && x.time !== sample(10827).time)
    const third = [{ ...sample(10850, true), open: true }, sample(10849), sample(10848)]
    for (let i = 10851; i < 10875; i++) third.push(sample(i))
    append(s, [...lost, ...second, ...third], true)
    expect([s.origin, s.next, s.bytes, s.fromStart]).toEqual([sample(10850).time, 25, 25, false])
    expect(s.groups.map((g) => [g.first, g.last])).toEqual([[0, 24]])
    expect(s.groups[0]!.times).toEqual(Array.from({ length: 25 }, (_, i) => sample(10850 + i).time))
    expect(s.groups[0]!.samples.map((x) => x.data)).toEqual(keptOf(third))
  })

  it.for([false, true])('converts nothing and throws nothing when the stream ends with the dropped group (separate end: %s)', (separate) => {
    const { s, lost } = sought()
    if (separate) append(s, lost)
    append(s, separate ? [] : lost, true)
    expect([s.groups, s.pending, s.bytes, s.origin, s.next, s.complete, s.fromStart]).toEqual([[], [], 0, undefined, 0, true, false])
    expect([feedOf(s, 0, 0), timeAt(s, 0), intervalOf(s, 0), frameOffset(s)]).toEqual([undefined, undefined, undefined, 0])
    expect(bufferedEnd(s, { from: lost[0]!.time, to: sample(10823).time })).toEqual([])
  })

  it.for([[10577], [10577, 10700], [10577, 10600, 10601, 10602], [10577, 10821]].map((missing) => ({ missing })))(
    'gives the first kept group no frame or time that rests on a dropped group missing $missing', ({ missing }) => {
      const { s, lost, next } = sought()
      const damaged = lost.filter((x, i) => i < 2 || !missing.includes(Math.round(x.time * 24000 / 1001)))
      append(s, [...damaged, ...next], true)
      const direct = sought()
      append(direct.s, direct.next, true)
      expect(s).toEqual(direct.s)
      expect(frameOffset(s)).toBe(frameOffset(direct.s))
      const k = Math.ceil(frameOffset(s) * 2.5)
      for (let i = 0; i < 60; i++) {
        expect(intervalOf(s, k + i)).toBeDefined()
        expect(intervalOf(s, k + i)).toEqual(intervalOf(direct.s, k + i))
      }
    })

  it.for(['closed HEVC key', 'H.264 key', 'repeated time', 'two pictures on one slot', 'time at infinity'])(
    'still ends the run at its start for a sought group with a lost picture and a %s', (fault) => {
      const { s, lost, next } = sought()
      if (fault === 'closed HEVC key') lost[0] = sample(10575, true)
      if (fault === 'H.264 key') Object.assign(s, windowOf(track, sample(10575).time, 0))
      if (fault === 'H.264 key') lost[0] = sample(10575, true)
      if (fault === 'repeated time') lost[4] = { ...lost[4]!, time: sample(10576).time }
      if (fault === 'two pictures on one slot') lost[4] = { ...lost[4]!, time: sample(10576).time + 0.0005 }
      if (fault === 'time at infinity') lost[4] = { ...lost[4]!, time: Number.POSITIVE_INFINITY }
      expect(() => append(s, [...lost, ...next], true)).toThrow(/continuous/)
    })

  it('still ends a started run whose groups the byte budget released when a group with a lost picture follows', () => {
    const packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
    const big = <T extends { data: Uint8Array }>(x: T) => ({ ...x, data: packet })
    const { s, next } = sought()
    append(s, next.map(big))
    // The open key 10850 comes without 10851. Its 80 pictures push the run's only group out of the budget.
    const holed = [{ ...sample(10850, true), open: true }, ...Array.from({ length: 79 }, (_, i) => sample(10852 + i))]
    append(s, holed.map(big))
    expect([s.groups, s.origin, s.next, s.pending.length, s.bytes]).toEqual([[], sample(10825).time, 25, 80, 80 * packet.byteLength])
    expect(() => append(s, [], true)).toThrow(/continuous/)
  })

  // Older than the drop above: a sought open group that lost its last picture in presentation order shows no empty
  // slot. It is kept and numbered from its own pictures, and only the close of the next group finds the gap.
  it('keeps a sought open group that lost its last picture until the close of the next group ends the run', () => {
    const open = (i: number) => ({ ...sample(i, true), open: true })
    const s = windowOf({ ...track, config: { codec: 'hev1.2.4.L150.90' } }, sample(10575).time, 0)
    // A group of 40 pictures, 10575 to 10614, that came without 10614. The next key, 10615, is open too.
    const lost = [open(10575), ...[10577, 10576, 10583, 10580, 10578, 10579, 10581, 10582].map((i) => sample(i))]
    for (let i = 10584; i < 10614; i++) lost.push(sample(i))
    const next = [open(10615), ...Array.from({ length: 24 }, (_, i) => sample(10616 + i))]
    append(s, [...lost, ...next])
    const own = Array.from({ length: 39 }, (_, i) => sample(10575 + i).time)
    expect(s.groups.map((g) => [g.first, g.last])).toEqual([[0, 38]])
    expect([s.groups[0]!.times, s.origin, s.next, s.pending.length, s.fromStart]).toEqual([own, own[0], 39, 25, false])
    expect(s.steps).toEqual([1001 / 24000, 1 / 23.976])
    for (let n = 0; n < 39; n++) expect(timeAt(s, n)).toBe(own[n])
    expect(timeAt(s, 39)).toBeUndefined()
    // The last kept picture ends one frame later, where the lost picture would have started.
    const k = Math.ceil(frameOffset(s) * 2.5)
    const last = Array.from({ length: 120 }, (_, i) => intervalOf(s, k + i)).filter((x) => x?.frame === 38)
    expect(last.length).toBeGreaterThan(0)
    expect(Math.max(...last.map((x) => x!.to))).toBeCloseTo(sample(10614).time, 2)
    expect(intervalOf(s, Math.ceil((frameOffset(s) + 39) * 2.5))).toBeUndefined()
    // Before the next group closes: the WebCodecs path waits for its decoder lead, the portable reader may scan it.
    expect(ready(s, s.groups[0]!)).toBe(false)
    s.planes = () => { throw new Error('portable reader') }
    expect(ready(s, s.groups[0]!)).toBe(true)
    expect(() => append(s, [], true)).toThrow(/continuous/)
    expect([s.groups.length, s.next]).toEqual([1, 39])
  })

  it('releases old groups without changing a decode in progress and bounds an unfinished group', async () => {
    const s = windowOf(track, 0)
    append(s, [...group(0, 48), ...group(48, 48)])
    const old = feedOf(s, 1, 46)!
    for (let i = 96; i < 4800; i += 48) append(s, group(i, 48))
    expect(feedOf(s, 1, 46)).toBeUndefined()
    expect(timeAt(s, 1)).toBeUndefined()
    expect(await old.feed.data(1)).toEqual(Uint8Array.of(1))
    expect(s.bytes).toBeLessThanOrEqual(90 * 24)
    const packet = new Uint8Array(Math.floor(MAX_BYTES / 96))
    const big = windowOf(track, 0)
    append(big, group(0, 120).map((x, i) => ({ ...x, key: i % 20 === 0, data: packet })))
    expect(big.bytes).toBeLessThanOrEqual(MAX_BYTES)
    expect(big.groups[0]!.first).toBe(40)
    expect(() => append(windowOf(track, 0), group(0, 481))).toThrow(/access point/)
  })
})

it('preserves the trailing pictures and numbering of an open HEVC group when its predecessor leaves', async () => {
  const s = windowOf({ ...track, config: { codec: 'hev1.1.6.L90.90' } }, 0)
  const packet = new Uint8Array(Math.floor(MAX_BYTES / 13))
  const data = [0, 1, 2, 3, 6, 4, 5, 9, 7, 8, 10, 11, 12].map(n => ({
    ...sample(n, n === 0 || n === 6 || n === 12), open: n === 6, data: packet,
  }))
  append(s, data)
  const previous = feedOf(s, 4, 11)!
  expect(previous.base).toBe(0)
  expect(previous.feed.units.map(x => x.n)).toEqual([0, 1, 2, 3, 6, 4, 5, 9, 7, 8, 10, 11])
  append(s, [{ ...sample(13), data: packet }])
  expect(s.groups[0]!.first).toBe(6)
  expect(s.groups[0]!.last).toBe(11)
  expect(s.groups[0]!.times).toEqual(group(6, 6).map(x => x.time))
  expect(feedOf(s, 4, 11)).toBeUndefined()
  const retained = feedOf(s, 6, 11)!
  expect(retained.base).toBe(6)
  expect(retained.feed.units.map(x => x.n)).toEqual([0, 3, 1, 2, 4, 5])
  expect(previous.feed.units.map(x => x.n)).toEqual([0, 1, 2, 3, 6, 4, 5, 9, 7, 8, 10, 11])
  expect(await previous.feed.data(4)).toBe(packet)
  expect(s.next).toBe(12)
})

it('waits for an open HEVC group to close if the preceding key has already left', () => {
  const s = windowOf({ ...track, config: { codec: 'hev1.1.6.L90.90' } }, 0)
  const packet = new Uint8Array(Math.floor(MAX_BYTES / 8))
  append(s, [0, 1, 2, 3, 6, 4, 5, 9, 7, 8].map(n => ({
    ...sample(n, n === 0 || n === 6), open: n === 6, data: packet,
  })))
  expect(s.groups).toEqual([])
  expect(feedOf(s, 6, 9)).toBeUndefined()
  expect(s.next).toBe(4)
  append(s, [], true)
  expect(feedOf(s, 6, 9)!.feed.units.map(u => u.n)).toEqual([0, 3, 1, 2])
  expect(s.next).toBe(10)
  expect(s.bytes).toBe(6 * packet.length)
})

it.for([0, 2160, 2161, 2164, 2165])('retains the same HEVC key across the time limit when split at %i', split => {
  const s = windowOf({ ...track, config: { codec: 'hev1.1.6.L90.90' } }, 0)
  const packets = Array.from({ length: 2165 }, (_, i) => {
    const n = [6, 4, 5, 9, 7, 8][i - 4] ?? i
    return { ...sample(n, n === 0 || n === 6 || n >= 12 && (n - 12) % 96 === 0), open: n === 6 }
  })
  append(s, packets.slice(0, split))
  append(s, packets.slice(split), true)
  expect(s.groups[0]!.first).toBe(6)
  expect(timeAt(s, 6)).toBe(sample(6).time)
})
