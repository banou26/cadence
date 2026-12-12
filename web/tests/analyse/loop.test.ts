import { describe, expect, it } from 'vite-plus/test'

import type { Where } from '../../src/analyse/loop.ts'

import { firstFree, frameAt, GATE_PRIOR, gateIn, gateKey, gateLearn, gateMs, linkedWhole, linkIn, lostAt, NEAR_SLOWEST, nextRead, TUNE, withSpan } from '../../src/analyse/loop.ts'
import { FAR_AHEAD, busy, finished, heldFor, lateNow, may, played, seedsCost, weakOf, WINDOW } from '../../src/analyse/weak.ts'

// The analyst's order of work (src/analyse/loop.ts) and the rules of a weak device (src/analyse/weak.ts).

const FRAME = 1001 / 24
// a file of 30 key frames' groups of 48 frames; frames analysed or in hand none; the decoder nowhere; the head at 0
const where = (w: Partial<Where> = {}): Where => ({
  taken: [], at: -1, last: 30 * 48 - 1, frameMs: FRAME, head: { ms: 0, playing: false },
  keyBefore: (f) => f - (f % 48), known: () => false, ...w,
})
const ms = (f: number) => f * FRAME

describe('frames analysed, as spans', () => {
  it('joined where they meet or overlap, apart where they do not', () => {
    let s = withSpan([], [10, 19])
    s = withSpan(s, [30, 39])
    expect(s).toEqual([[10, 19], [30, 39]])
    expect(withSpan(s, [20, 29])).toEqual([[10, 39]])
    expect(withSpan(s, [21, 28])).toEqual([[10, 19], [21, 28], [30, 39]])
    expect(withSpan(s, [0, 50])).toEqual([[0, 50]])
    expect(withSpan(s, [5, 12])).toEqual([[5, 19], [30, 39]])
  })
  it('the first frame free at or after one, within the file', () => {
    const s: [number, number][] = [[10, 19], [20, 29], [40, 49]]
    expect(firstFree(s, 0, 99)).toBe(0)
    expect(firstFree(s, 10, 99)).toBe(30)
    expect(firstFree(s, 45, 99)).toBe(50)
    expect(firstFree(s, 45, 49)).toBeUndefined()
  })
  it('a frame is due at its own time: the first at or after a time', () => {
    expect(frameAt(0, FRAME)).toBe(0)
    expect(frameAt(ms(7), FRAME)).toBe(7)
    expect(frameAt(ms(7) + 1, FRAME)).toBe(8)
  })
})

describe('what the analyst reads next', () => {
  it('opened and paused: the scan starts at the first frame; then reads on in order', () => {
    expect(nextRead(where())).toEqual({ from: 0, seek: true })
    expect(nextRead(where({ taken: [[0, 23]], at: 24 }))).toEqual({ from: 24, seek: false })
  })

  it('playing: frames due within the bound are passed, read through when near, seeked over when far', () => {
    // the head at frame 200: the first frame that can still be taken is due 1.5 s later
    const head = { ms: ms(200), playing: true }
    const first = frameAt(ms(200) + TUNE.bound, FRAME)
    expect(first).toBe(236)
    // reading at 200: read on (within the key frame's group and NEAR)
    expect(nextRead(where({ head, at: 200, taken: [[0, 199]] }))).toEqual({ from: 200, seek: false })
    // from far behind, a seek to the key frame before it
    expect(nextRead(where({ head, at: 48, taken: [[0, 47]] }))).toEqual({ from: 192, seek: true })
    // NEAR frames behind it, read on; one more, and not in its group: a seek
    expect(nextRead(where({ head, at: first - TUNE.near, taken: [] }))).toEqual({ from: first - TUNE.near, seek: false })
    expect(nextRead(where({ head, at: first - TUNE.near - 1, taken: [], keyBefore: () => first }))).toEqual({ from: first, seek: true })
    // more than NEAR frames behind it but inside the key frame's group it reads already: read on (a seek would decode
    // from the same key frame)
    expect(nextRead(where({ head, at: 100, taken: [[0, 99]], keyBefore: () => 96 }))).toEqual({ from: 100, seek: false })
    expect(nextRead(where({ head, at: 100, taken: [[0, 99]], keyBefore: () => 101 }))).toEqual({ from: 101, seek: true })
    // (band1) the decoder stands at the key frame itself, more than NEAR frames before the frame wanted: read on (a
    // seek would decode from that very key frame)
    expect(nextRead(where({ head, at: 96, taken: [[0, 95]], keyBefore: () => 96 }))).toEqual({ from: 96, seek: false })
    // paused at the same place, the head's own frame is not lost
    expect(nextRead(where({ head: { ...head, playing: false }, at: 48, taken: [[0, 47]] }))).toEqual({ from: 192, seek: true })
    expect(nextRead(where({ head: { ...head, playing: false }, at: 200, taken: [[0, 199]] }))).toEqual({ from: 200, seek: false })
  })

  it('a seek starts the scan at the last cut known between the key frame and the frame wanted, else at the key frame', () => {
    const head = { ms: ms(500), playing: false }
    expect(nextRead(where({ head, at: 48 }))).toEqual({ from: 480, seek: true })
    expect(nextRead(where({ head, at: 48, known: (f) => f === 490 || f === 497 }))).toEqual({ from: 497, seek: true })
    expect(nextRead(where({ head, at: 48, known: (f) => f === 500 }))).toEqual({ from: 500, seek: true })
    // a cut past the frame wanted is no start for it
    expect(nextRead(where({ head, at: 48, known: (f) => f === 501 }))).toEqual({ from: 480, seek: true })
  })

  it('frames analysed or in hand are never read again: the first free one is wanted', () => {
    expect(nextRead(where({ taken: [[0, 335]], at: 240 }))).toEqual({ from: 336, seek: true })
    expect(nextRead(where({ taken: [[0, 335]], at: 336 - TUNE.near }))).toEqual({ from: 336 - TUNE.near, seek: false })
  })

  it('slower than play: the jump rule, to the first frame due 20 s after the play head', () => {
    const head = { ms: ms(192), playing: true }
    const jumped = frameAt(ms(192) + TUNE.jump, FRAME)
    // the frame wanted is due within 3 s
    expect(nextRead(where({ head, at: 228 }), TUNE)).toEqual({ from: 228, seek: false })
    expect(nextRead(where({ head, at: 228, speed: 0.9 }))).toEqual({ from: jumped - (jumped % 48), seek: true, jump: true })
    // as fast as play, no window ended yet, or paused: no jump
    expect(nextRead(where({ head, at: 228, speed: 1 }))?.jump).toBeUndefined()
    expect(nextRead(where({ head, at: 228 }))?.jump).toBeUndefined()
    expect(nextRead(where({ head: { ...head, playing: false }, at: 228, speed: 0.9 }))?.jump).toBeUndefined()
    // the frame wanted due in 3 s or more: no jump
    expect(nextRead(where({ head, at: 300, taken: [[0, 299]], speed: 0.9 }))).toEqual({ from: 300, seek: false })
  })

  it('a seek back into what was analysed: the analyst carries on where it was; forward past it: a seek', () => {
    const taken: [number, number][] = [[0, 479]]
    expect(nextRead(where({ taken, at: 480, head: { ms: ms(100), playing: true } }))).toEqual({ from: 480, seek: false })
    expect(nextRead(where({ taken, at: 480, head: { ms: ms(1000), playing: true } }))).toEqual({ from: 1008, seek: true })
  })

  it('a shot passed as lost is not read again while the film plays (wire1): the frame wanted lies past it; at the end, it is', () => {
    // the head at 200 plays: the frame wanted (236) lies in a shot 220..260 just passed as lost
    const head = { ms: ms(200), playing: true }
    expect(nextRead(where({ head, at: 261, taken: [[0, 199]], keyBefore: () => 192 }))).toEqual({ from: 192, seek: true })
    expect(nextRead(where({ head, at: 261, taken: [[0, 199]], passed: [[220, 260]], keyBefore: () => 240 }))).toEqual({ from: 261, seek: false })
    // nothing left ahead: the first frame not analysed in the file, the passed shot's too
    expect(nextRead(where({ head, at: 30 * 48, taken: [[0, 219], [261, 30 * 48 - 1]], passed: [[220, 260]], keyBefore: () => 192 }))).toEqual({ from: 192, seek: true })
  })

  it('a shot is lost while the film plays and its first frame is due within the bound, unless it is wholly played (wire1)', () => {
    const head = { ms: ms(1000), playing: true }
    // due within the bound (1.5 s, 36 frames), or begun already with the head inside it: lost
    expect(lostAt(1010, 1100, head, FRAME)).toBe(true)
    expect(lostAt(990, 1100, head, FRAME)).toBe(true)
    // due later, or paused: not
    expect(lostAt(1040, 1100, head, FRAME)).toBe(false)
    expect(lostAt(1010, 1100, { ...head, playing: false }, FRAME)).toBe(false)
    // wholly played (what going back to the first frame not analysed reads): not lost; its last frame on the screen: lost
    expect(lostAt(0, 238, head, FRAME)).toBe(false)
    expect(lostAt(0, 999, head, FRAME)).toBe(false)
    expect(lostAt(0, 1000, head, FRAME)).toBe(true)
  })

  it('the file\'s end: back to the first frame not analysed; then nothing', () => {
    const taken: [number, number][] = [[0, 99], [200, 30 * 48 - 1]]
    expect(nextRead(where({ taken, at: 30 * 48, head: { ms: ms(1400), playing: true } }))).toEqual({ from: 96, seek: true })
    expect(nextRead(where({ taken, at: 30 * 48, head: { ms: ms(1400), playing: true }, known: (f) => f === 100 }))).toEqual({ from: 100, seek: true })
    expect(nextRead(where({ taken: [[0, 30 * 48 - 1]], at: 30 * 48 }))).toBeUndefined()
  })
})

describe('a weak device', () => {
  it('rule 1: the seeds over a frame\'s time on the GPU\'s clock end the analyst; at it, not', () => {
    expect(seedsCost(weakOf(), 48 * FRAME, 48, FRAME).ended).toBeUndefined()
    expect(seedsCost(weakOf(), 48 * FRAME + 1, 48, FRAME).ended).toMatch(/seeds cost/)
    expect(may(seedsCost(weakOf(), 158 * 48, 48, FRAME))).toBe(false)
  })

  it('rule 2: under half of play over two windows in a row ends it; one, or two apart, does not', () => {
    const window = (w: ReturnType<typeof weakOf>, speed: number) => played(finished(busy(w, true), Math.round((speed * WINDOW) / FRAME)), WINDOW, 0, FRAME)
    let w = window(weakOf(), 0.4)
    expect(w.ended).toBeUndefined()
    expect(window(window(w, 0.6), 0.4).ended).toBeUndefined()
    w = window(w, 0.45)
    expect(w.ended).toMatch(/over two windows/)
    // half of play itself is not under half (frames of 1 ms: the speed is exactly 0.5)
    const half = (w: ReturnType<typeof weakOf>) => played(finished(busy(w, true), WINDOW / 2), WINDOW, 0, 1)
    expect(half(half(weakOf())).speeds).toEqual([0.5, 0.5])
    expect(half(half(weakOf())).ended).toBeUndefined()
    // a window is counted only once its play is in
    expect(played(finished(busy(weakOf(), true), 10), WINDOW - 1, 0, FRAME).speeds).toEqual([])
    // windows with nothing left to analyse tell nothing (a record the store kept whole): no end
    const idle = (w: ReturnType<typeof weakOf>) => played(busy(w, false), WINDOW, 0, FRAME)
    expect(idle(idle(weakOf())).ended).toBeUndefined()
    // a shot in hand over a whole window, none finished: its speed is 0
    const stuck = (w: ReturnType<typeof weakOf>) => played(w, WINDOW, 0, FRAME)
    expect(stuck(stuck(busy(weakOf(), true))).ended).toMatch(/over two windows/)
  })

  // (rule1) windows of [speed, lead in media ms at the window's end]; frames of 1 ms, so the speed is exact. The bound
  // is written out (60 s, two windows of play; the review of rule1, 2): a row that read FAR_AHEAD would follow it
  it.each([
    ['no lead, two slow: ended as before', [[0.4, 0], [0.45, 0]], 'its speed was 0.40 and 0.45 of play over two windows'],
    ['lead just under the bound at both ends: ended', [[0.4, 59_999], [0.45, 59_999]], 'its speed was 0.40 and 0.45 of play over two windows'],
    ['at the bound: not ended', [[0.4, 60_000], [0.45, 60_000]], undefined],
    ['as measured on the episode, 319 s ahead at 0.50 and 0.42: not ended', [[0.5, 319_000], [0.42, 319_000]], undefined],
    ['slow and far ahead for long: not ended', [[0.4, 300_000], [0.4, 280_000], [0.4, 260_000], [0.4, 240_000]], undefined],
    ['a slow window far ahead and one under the bound make no pair', [[0.4, 60_000], [0.4, 59_999]], undefined],
    ['the lead fallen under the bound and still slow: ended then', [[0.4, 60_000], [0.4, 59_999], [0.38, 30_000]], 'its speed was 0.40 and 0.38 of play over two windows'],
    ['one under the bound, one far ahead, one under: no pair', [[0.4, 0], [0.4, 60_000], [0.4, 0]], undefined],
    ['and the next under: ended', [[0.4, 0], [0.4, 60_000], [0.4, 0], [0.3, 0]], 'its speed was 0.40 and 0.30 of play over two windows'],
    ['a window at half between: no pair', [[0.4, 0], [0.5, 0], [0.4, 0]], undefined],
    ['nothing left to analyse ahead (Infinity): never ended', [[0.1, Infinity], [0.1, Infinity], [0.1, Infinity]], undefined],
  ] as [string, [number, number][], string | undefined][])('rule 2 with the lead: %s', (_, windows, ended) => {
    let w = weakOf()
    for (const [speed, lead] of windows) w = played(finished(busy(w, true), speed * WINDOW), WINDOW, 0, 1, lead)
    expect(w.ended).toBe(ended)
    // every window's speed is kept, ended or not (the jump rule and the linking's guard read the last)
    expect(w.speeds).toEqual(windows.map(([s]) => s))
  })

  it('(rule1) a window that counts no speed (held by the player) between two slow ones under the bound breaks no row', () => {
    const slow = (w: ReturnType<typeof weakOf>) => played(finished(busy(w, true), 0.4 * WINDOW), WINDOW, 0, 1, 0)
    // held far ahead: counted neither way, whatever the lead
    const held = (w: ReturnType<typeof weakOf>) => played(heldFor(w, WINDOW / 2), WINDOW, 0, 1, FAR_AHEAD)
    const w = held(slow(weakOf()))
    expect(w.speeds).toEqual([0.4])
    expect(slow(w).ended).toBe('its speed was 0.40 and 0.40 of play over two windows')
  })

  it('rule 3\'s pause holds the analyst only while the film plays: a paused film cannot be late (band1)', () => {
    let w = busy(weakOf(), true)
    w = lateNow(w, 5)
    expect(w.pause).toBe(2)
    expect(may(w)).toBe(false)
    expect(may(w, true)).toBe(false)
    expect(may(w, false)).toBe(true)
    expect(may({ ...w, ended: 'slow' }, false)).toBe(false)
  })

  it('rule 3: the player late in a window the analyst worked in pauses it for the rest and the next window', () => {
    let w = played(finished(busy(weakOf(), true), 48), 1000, 1, FRAME)
    expect(may(w)).toBe(false)
    w = played(w, WINDOW, 1, FRAME)
    expect(may(w)).toBe(false)
    w = played(w, WINDOW, 1, FRAME)
    expect(may(w)).toBe(true)
    // a window sat out counts no speed (it would end a paused analyst by rule 2)
    expect(w.speeds).toEqual([])
    // late while the analyst did nothing in the window: no pause
    expect(may(played(weakOf(), 1000, 3, FRAME))).toBe(true)
  })

  it('a window the player held the analyst for half its play counts no speed: a load of a minute ends nothing (ahead2)', () => {
    const held = (w: ReturnType<typeof weakOf>) => played(heldFor(busy(w, true), WINDOW / 2), WINDOW, 0, FRAME)
    const twice = held(held(weakOf()))
    expect(twice.ended).toBeUndefined()
    expect(twice.speeds).toEqual([])
    // held a little under half: counted, and two such windows of nothing end it
    const some = (w: ReturnType<typeof weakOf>) => played(heldFor(busy(w, true), WINDOW / 2 - 1), WINDOW, 0, FRAME)
    expect(some(some(weakOf())).ended).toMatch(/over two windows/)
  })

  it('rule 3 as worded (ahead2): a window the analyst worked in, a shot in hand and none finished, pauses it at once', () => {
    // a shot in hand, no frame finished yet: the player's late count grows
    const w = lateNow(busy(weakOf(), true), 2)
    expect(may(w)).toBe(false)
    // had a shot earlier in the window and has none now: worked
    expect(may(lateNow(busy(busy(weakOf(), true), false), 1))).toBe(false)
    // never had one: no pause; nothing new late: no pause
    expect(may(lateNow(weakOf(), 5))).toBe(true)
    expect(may(lateNow(busy(weakOf(3), true), 3))).toBe(true)
    // the same rule at a window's end by the page's play head
    expect(may(played(busy(weakOf(), true), 1000, 1, FRAME))).toBe(false)
  })
})

// (wire3, the review of 5c6c457, 8) the shadow gives a shot up when its linking would not end before the shot is due
describe('the tab\'s own linking, in time or given up', () => {
  const frameMs = 1001 / 24
  it('links a shot whose linking ends before it is due, within the bound', () => {
    // 100 frames at 100 ms: 10 s; the shot at frame 1000 is due in 41.7 s
    expect(linkIn(1000, 100, { ms: 0, playing: true }, frameMs, 100)).toBe(true)
    // due in 11.2 s, less the bound of 1.5 s: not
    expect(linkIn(1000, 100, { ms: 30_500, playing: true }, frameMs, 100)).toBe(false)
    // 41.7 - 1.5 - 30 = 10.2 s left at 100 frames of 102 ms
    expect(linkIn(1000, 100, { ms: 30_000, playing: true }, frameMs, 102)).toBe(true)
    expect(linkIn(1000, 100, { ms: 30_000, playing: true }, frameMs, 103)).toBe(false)
  })
  it('a paused film waits for it', () => {
    expect(linkIn(10, 240, { ms: 0, playing: false }, frameMs, 1000)).toBe(true)
  })
})

// (wire3, the review of 7af19b1, B1) the mean `linkIn` takes counts shots linked to their end only
describe('a shadow stage that ran to its end', () => {
  it('the five ends of the order; not left, failed, unreadable, long, behind', () => {
    for (const s of ['none', 'slow', 'under', 'layers', 'moved', 'still']) expect(linkedWhole(s)).toBe(true)
    for (const s of ['left', 'failed', 'unreadable', 'long', 'behind']) expect(linkedWhole(s)).toBe(false)
  })
})

// (wire3, the review of 7af19b1, B4) with the last window's speed near the speed rule's 0.5, the shadow links nothing
describe('the shadow gives way when the analysis is near its speed rule', () => {
  const frameMs = 1001 / 24
  it('links with time to spare at a speed of 0.75 or more, not under it, whatever the time', () => {
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, NEAR_SLOWEST)).toBe(true)
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, 0.74)).toBe(false)
    expect(linkIn(1000, 10, { ms: 0, playing: false }, frameMs, 10, TUNE, 0.6)).toBe(false)
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE)).toBe(true)
  })
  // (rule1, the review, 1) the lead must stay two windows of play (60 s, written out) or more after the linking: 10
  // frames at 10 ms a frame take 100 ms of play
  it('(rule1) links under 0.75 when the analysis stays two windows of play ahead or more after the linking', () => {
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, 0.4, 60_100)).toBe(true)
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, 0.4, 319_000)).toBe(true)
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, 0.4, Infinity)).toBe(true)
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, 0.4, 60_099)).toBe(false)
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, 0.4, 0)).toBe(false)
    // at 0.75 or more the lead is not looked at, as before
    expect(linkIn(1000, 10, { ms: 0, playing: true }, frameMs, 10, TUNE, NEAR_SLOWEST, 0)).toBe(true)
    // far ahead, its other condition stands: a linking that would not end before the shot is due is given up
    expect(linkIn(1000, 100, { ms: 30_500, playing: true }, frameMs, 100, TUNE, 0.4, 319_000)).toBe(false)
  })
  it('(rule1, the review, 1) one long linking far ahead under 0.75 cannot make both windows of a pair slow', () => {
    // a shot of 240 frames (SHADOW_LONGEST) at 225 ms a frame: 54 s of linking, no frame finished while it runs; the
    // last window at 0.6
    const a = 4000, count = 240, perFrame = 225, head = { ms: 0, playing: true }
    // judged 61 s ahead: given up. Let through (the guard before this repair), the two windows over it ended 31 s and
    // 14.6 s ahead at 0.00 and 0.45, and rule 2 ended an analysis that at 0.6 alone it never ends
    expect(linkIn(a, count, head, frameMs, perFrame, TUNE, 0.6, 61_000)).toBe(false)
    let w = played(finished(busy(weakOf(), true), Math.round(0.6 * WINDOW / frameMs)), WINDOW, 0, frameMs, 62_000)
    w = played(w, WINDOW, 0, frameMs, 31_000)
    w = played(finished(finished(w, count), 86), WINDOW, 0, frameMs, 14_600)
    expect(w.ended).toBe('its speed was 0.00 and 0.45 of play over two windows')
    // judged 114 s ahead (60 s and the linking's 54 s): let through, and the lead is 60 s or more at any window's end
    // while it runs, so no window it makes slow counts; after it, 54 s of play and its 240 frames (10 s) in hand
    expect(linkIn(a, count, head, frameMs, perFrame, TUNE, 0.6, 114_000)).toBe(true)
    expect(linkIn(a, count, head, frameMs, perFrame, TUNE, 0.6, 113_999)).toBe(false)
    w = played(finished(busy(weakOf(), true), Math.round(0.6 * WINDOW / frameMs)), WINDOW, 0, frameMs, 114_000)
    w = played(w, WINDOW, 0, frameMs, 114_000 - 30_000)
    w = played(finished(finished(w, count), 86), WINDOW, 0, frameMs, 114_000 - 60_000 + count * frameMs + 6000 * 0.6)
    expect(w.speeds.slice(1).map((s) => s.toFixed(2))).toEqual(['0.00', '0.45'])
    expect(w.slow).toEqual([])
    expect(w.ended).toBeUndefined()
  })
})

// (slice 6, step 8b) the gate's time guard: its whole shot's estimated ms by kind, against the time before it is due
describe('(step 8b) gateIn and gateMs', () => {
  const F = 1001 / 24
  it('the estimate: the kind\'s own ms a frame once measured, else the slowest of the prior and every kind measured', () => {
    const seen = new Map([[gateKey({ moving: 1, proofs: 0 }), { ms: 2000, frames: 100 }], [gateKey({ moving: 1, proofs: 3 }), { ms: 9000, frames: 100 }]])
    expect(gateMs(50, { moving: 1, proofs: 0 }, seen)).toBe(1000)
    expect(gateMs(50, { moving: 1, proofs: 7 }, seen)).toBe(4500)
    expect(gateMs(50, { moving: 2, proofs: 0 }, seen)).toBe(50 * 90)
    expect(gateMs(50, { moving: 2, proofs: 0 }, new Map())).toBe(50 * GATE_PRIOR)
    expect(gateKey({ moving: 2, proofs: 4 })).toBe('2 moving, proofs')
  })
  // (the review of 8b, 5) a gate cut at the deadline is a floor of its kind's ms a frame: a card slower than the prior
  // would otherwise run every gate of the kind to its deadline
  it('what each end teaches: judged adds; deadline raises the kind to its own ms a frame read, never lowers it; others nothing', () => {
    const k = { moving: 1, proofs: 0 }
    const seen = new Map<string, { ms: number, frames: number }>()
    gateLearn(seen, 'left', k, 30_000, 100, 100)
    gateLearn(seen, 'failed', k, 30_000, 100, 100)
    expect(seen.size).toBe(0)
    // 24 s over the 72 frames read: 333 ms a frame, over the prior
    gateLearn(seen, 'deadline', k, 24_000, 100, 72)
    expect(gateMs(10, k, seen)).toBeCloseTo(10 * 24_000 / 72)
    // a deadline faster than that: nothing lowered; none read: nothing
    gateLearn(seen, 'deadline', k, 1000, 100, 72)
    gateLearn(seen, 'deadline', k, 1e6, 100, 0)
    expect(gateMs(10, k, seen)).toBeCloseTo(10 * 24_000 / 72)
    // judged: added to what the kind has
    gateLearn(seen, 'judged', k, 6000, 28, 28)
    expect(seen.get(gateKey(k))).toEqual({ ms: 30_000, frames: 100 })
    // under the prior, a deadline at 10 ms a frame read teaches nothing
    const fast = new Map<string, { ms: number, frames: number }>()
    gateLearn(fast, 'deadline', k, 1000, 100, 100)
    expect(fast.size).toBe(0)
  })
  // (verify8b) the deadline "floor" replaces the kind's history, and gateMs's max carries it to every kind unseen
  it('(verify8b) one cut after 8 frames read replaces 1,000 judged frames at 30 ms; every unseen kind rises with it', () => {
    const k = { moving: 1, proofs: 0 }, other = { moving: 2, proofs: 1 }
    const seen = new Map<string, { ms: number, frames: number }>()
    gateLearn(seen, 'judged', k, 30_000, 1000, 1000)
    expect(gateMs(100, k, seen)).toBeCloseTo(3000)
    expect(gateMs(100, other, seen)).toBeCloseTo(100 * GATE_PRIOR)
    // a cut at 2.4 s with 8 frames read (setup and a held player's word, then 8 frames at 30 ms)
    gateLearn(seen, 'deadline', k, 2400, 100, 8)
    console.log('verify8b floor', gateMs(100, k, seen), gateMs(100, other, seen), JSON.stringify([...seen]))
    expect(seen.get(gateKey(k))).toEqual({ ms: 2400, frames: 8 })
    expect(gateMs(100, k, seen)).toBeCloseTo(30_000)
    expect(gateMs(100, other, seen)).toBeCloseTo(30_000)
    // one judged gate of 100 frames at 30 ms then: (2400 + 3000) / 108 a frame
    gateLearn(seen, 'judged', k, 3000, 100, 100)
    expect(gateMs(100, k, seen)).toBeCloseTo(100 * 5400 / 108)
  })
  it('ends before the shot is due while the film plays; a paused film waits; slow and near: the lead kept at FAR_AHEAD', () => {
    const head = { ms: 0, playing: true }
    // the shot at frame 240 (10.01 s), the bound 1.5 s: 8.51 s of room
    expect(gateIn(240, 8510, head, F)).toBe(true)
    expect(gateIn(240, 8511, head, F)).toBe(false)
    expect(gateIn(240, 1e9, { ms: 0, playing: false }, F)).toBe(true)
    expect(gateIn(240, 1000, { ms: 0, playing: false }, F, TUNE, 0.5, FAR_AHEAD + 999)).toBe(false)
    expect(gateIn(240, 1000, { ms: 0, playing: false }, F, TUNE, 0.5, FAR_AHEAD + 1000)).toBe(true)
    expect(gateIn(240, 1000, { ms: 0, playing: false }, F, TUNE, 0.8, 0)).toBe(true)
  })
  it('a shot judged by the band ran to its end: its time counts in the linking\'s mean', () => {
    expect(linkedWhole('band')).toBe(true)
  })
})
