import { describe, expect, it } from 'vite-plus/test'

import type { Plan } from '../../src/analyse/loop.ts'

import { nextStep, planOf, TUNE } from '../../src/analyse/loop.ts'
import { busy, finished, heldFor, lateNow, may, played, seedsCost, weakOf, WINDOW } from '../../src/analyse/weak.ts'
import { parse } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'

// The analyst's order of work (src/analyse/loop.ts) and the rules of a weak device (src/analyse/weak.ts).

// shots of 48 frames (2 s), each due at 2 s times its index
const plan: Plan = { shots: Array.from({ length: 30 }, (_, i) => ({ a: 48 * i, b: 48 * i + 47, due: 2002 * i })) }
const none = () => Array.from({ length: plan.shots.length }, () => false)
const FRAME = 1001 / 24

describe('what the analyst reads next', () => {
  it('opened and paused: the first shot, read from its first frame; then each in order, carried on', () => {
    const done = none()
    expect(nextStep(plan, done, -1, { ms: 0, playing: false })).toEqual({ shot: 0, from: 0, seek: true })
    done[0] = true
    expect(nextStep(plan, done, 48, { ms: 0, playing: false })).toEqual({ shot: 1, from: 48, seek: false })
  })

  it('playing: a shot due within the bound is passed, read through when near, seeked over when far', () => {
    const done = none()
    // the play head 1 s into shot 3: shot 4 is due in 1 s, under the bound: shot 5 next
    const head = { ms: 2002 * 3 + 1000, playing: true }
    expect(nextStep(plan, done, 4 * 48, head)).toEqual({ shot: 5, from: 4 * 48, seek: false })
    // from far behind, a seek
    expect(nextStep(plan, done, 48, head)).toEqual({ shot: 5, from: 5 * 48, seek: true })
    // paused at the same place, shot 4 is not lost
    expect(nextStep(plan, done, 4 * 48, { ...head, playing: false })).toEqual({ shot: 4, from: 4 * 48, seek: false })
    // the bound itself: a shot due at it is taken, one due a ms before it is not
    expect(nextStep(plan, done, 4 * 48, { ms: 2002 * 4 - TUNE.bound, playing: true })?.shot).toBe(4)
    expect(nextStep(plan, done, 4 * 48, { ms: 2002 * 4 - TUNE.bound + 1, playing: true })?.shot).toBe(5)
  })

  it('a shot already analysed is never read again; a stretch read through is at most NEAR frames', () => {
    const done = none()
    for (let i = 0; i < 7; i++) done[i] = true
    expect(nextStep(plan, done, 5 * 48, { ms: 0, playing: false })).toEqual({ shot: 7, from: 7 * 48, seek: true })
    expect(nextStep(plan, done, 7 * 48 - TUNE.near, { ms: 2002 * 5, playing: false })).toEqual({ shot: 7, from: 7 * 48 - TUNE.near, seek: false })
    expect(nextStep(plan, done, 7 * 48 - TUNE.near - 1, { ms: 2002 * 5, playing: false })?.seek).toBe(true)
  })

  it('slower than play: the jump rule, to the first shot due 20 s after the play head', () => {
    const done = none()
    const head = { ms: 2002 * 3, playing: true }
    // shot 4 is due in 2 s, under 3 s
    expect(nextStep(plan, done, 4 * 48, head, 0.9)).toEqual({ shot: 13, from: 13 * 48, seek: true })
    // as fast as play: no jump
    expect(nextStep(plan, done, 4 * 48, head, 1)).toEqual({ shot: 4, from: 4 * 48, seek: false })
    // no window ended yet: no jump
    expect(nextStep(plan, done, 4 * 48, head)).toEqual({ shot: 4, from: 4 * 48, seek: false })
    // the next shot due in 3 s or more: no jump
    expect(nextStep(plan, done, 5 * 48, { ms: 2002 * 5 - 3000, playing: true }, 0.9)?.shot).toBe(5)
    // paused: no jump
    expect(nextStep(plan, done, 4 * 48, { ...head, playing: false }, 0.9)?.shot).toBe(3)
  })

  it('a seek: the first shot not analysed after the new play head', () => {
    const done = none()
    for (let i = 0; i < 10; i++) done[i] = true
    // back into what was analysed: the analyst carries on where it was
    expect(nextStep(plan, done, 480, { ms: 2002 * 2 + 100, playing: true })).toEqual({ shot: 10, from: 480, seek: false })
    // forward past it
    expect(nextStep(plan, done, 480, { ms: 2002 * 20 + 100, playing: true })).toEqual({ shot: 21, from: 21 * 48, seek: true })
  })

  it('the file\'s end: back to the first shot not analysed; then nothing', () => {
    const done = none().map(() => true)
    done[2] = done[3] = false
    expect(nextStep(plan, done, 30 * 48, { ms: 2002 * 29, playing: true })).toEqual({ shot: 2, from: 96, seek: true })
    expect(nextStep(plan, none().map(() => true), 30 * 48, { ms: 0, playing: false })).toBeUndefined()
  })

  it('the plan of the episode\'s record: its shots, each due at its first output', () => {
    const r = parse(recordText('ep'))
    const p = planOf(r.shots, r.fpsOut)
    expect(p.shots.length).toBe(548)
    expect(p.shots[40]).toEqual({ a: 5107, b: 5178, due: (r.shots[40]!.first * 1001) / 60 })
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
