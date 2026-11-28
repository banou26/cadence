import { describe, expect, it } from 'vite-plus/test'

import { monotonic } from '../../src/play/clock.ts'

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
