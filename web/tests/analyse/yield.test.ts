import { describe, expect, it } from 'vite-plus/test'

import { gateOf, holdOf, LOOP, LOW, turnOf } from '../../src/analyse/yield.ts'

// The analyst yields to the player (src/analyse/yield.ts): what the player asks, and the analyst's gate.

const at = (slack: number, o: Partial<{ buffering: boolean, working: boolean, full: boolean, loop: number }> = {}) => ({ slack, buffering: false, working: false, full: false, ...o })

describe('what the player asks of the analyst', () => {
  it('a start or a seek holds it, and a late play', () => {
    expect(holdOf(false, at(2000, { buffering: true, full: true }))).toBe(true)
    expect(holdOf(false, at(-5, { full: true }))).toBe(true)
  })

  it('short: from a slack under LOW until the player has made all it may', () => {
    expect(holdOf(false, at(LOW - 1), 'slack')).toBe(true)
    // over LOW again, its producer still at work: still held
    expect(holdOf(true, at(LOW + 400, { working: true }), 'slack')).toBe(true)
    expect(holdOf(true, at(LOW + 400), 'slack')).toBe(true)
    // its producer waits with all made: free
    expect(holdOf(true, at(LOW + 1, { full: true }), 'slack')).toBe(false)
    // never short: free while it works, in `slack` mode
    expect(holdOf(false, at(LOW, { working: true }), 'slack')).toBe(false)
  })

  it('busy mode: also whenever the producer is at work', () => {
    expect(holdOf(false, at(900, { working: true }), 'busy')).toBe(true)
    expect(holdOf(true, at(900, { full: true }), 'busy')).toBe(false)
    // the default is the slack rule alone: a player at work with room is not short
    expect(holdOf(false, at(900, { working: true }))).toBe(false)
  })

  it('a loop over LOOP a frame: held while the player works, free while it waits; at LOOP or unknown, not', () => {
    expect(holdOf(false, at(900, { working: true, loop: LOOP + 0.1 }))).toBe(true)
    expect(holdOf(true, at(900, { full: true, loop: LOOP + 10 }))).toBe(false)
    expect(holdOf(false, at(900, { working: true, loop: LOOP }))).toBe(false)
    expect(holdOf(false, at(900, { working: true }))).toBe(false)
  })

  it('a converted shot holds at most its slots ahead (26 outputs, 434 ms): made, it is never short', () => {
    expect(LOW).toBeLessThan((26 * 1001) / 60 - (1001 / 60))
    expect(holdOf(false, at((25 * 1001) / 60, { full: true }), 'slack')).toBe(false)
  })
})

describe('the analyst\'s gate', () => {
  it('open: no wait; held: every read waits until the player lets go, the time tallied', async () => {
    let t = 0
    const g = gateOf(() => t)
    expect(g.pass()).toBeUndefined()
    g.set(true)
    const order: string[] = []
    const a = g.pass()!.then(() => order.push('a'))
    const b = g.pass()!.then(() => order.push('b'))
    t = 40
    await Promise.resolve()
    expect(order).toEqual([])
    expect(g.stats().waiting).toBe(2)
    g.set(false)
    await Promise.all([a, b])
    expect(order).toEqual(['a', 'b'])
    expect(g.pass()).toBeUndefined()
    expect(g.stats()).toMatchObject({ holds: 1, ms: 40, longest: 40, during: 80, waiting: 0 })
    // told the same twice: one hold
    g.set(true)
    g.set(true)
    t = 50
    g.set(false)
    expect(g.stats()).toMatchObject({ holds: 2, ms: 50, longest: 40 })
  })

  it('with a turn of the event loop: what the player said before the pass, queued as a task, holds it', async () => {
    // node's ports do not keep one order between two channels: the turn and the word here are both timers, in order
    const g = gateOf(() => 0, () => new Promise((r) => setTimeout(r, 0)))
    setTimeout(() => g.set(true), 0)
    // the word is on its way when the pass is asked: the turn lets it in first
    let through = false
    const p = g.pass()!.then(() => { through = true })
    await new Promise((r) => setTimeout(r, 20))
    expect(through).toBe(false)
    expect(g.stats().waiting).toBe(1)
    g.set(false)
    await p
    expect(through).toBe(true)
    // with no word, the turn and through
    await g.pass()
    expect(g.stats().holds).toBe(1)
  })

  it('closed (the analyst stopped): open for good, whatever is said after; what waited goes on', async () => {
    const g = gateOf(() => 0)
    g.set(true)
    const p = g.pass()!
    g.close()
    await p
    g.set(true)
    expect(g.pass()).toBeUndefined()
    expect(g.held()).toBe(false)
  })

  it('a turn on a port of its own resolves in order', async () => {
    const turn = turnOf()
    const order: number[] = []
    await Promise.all([1, 2, 3].map((k) => turn().then(() => order.push(k))))
    expect(order).toEqual([1, 2, 3])
  })
})
