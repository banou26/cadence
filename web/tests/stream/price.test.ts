import { describe, expect, it } from 'vite-plus/test'
import { noisePicks, POINTS } from '../../src/host.ts'
import { prices } from '../../src/stream/price.ts'

const start = (cold = true) => {
  let time = 0
  const price = prices(() => time)
  if (!cold) for (const stage of ['linked', 'checked'] as const) price.took(stage, 1, 1)
  return { price, at: (ms: number) => { time = ms } }
}

describe('what a pan takes on this device', () => {
  it('knows nothing before a search was timed', () => {
    const { price } = start()
    expect(price.pan(48)).toBeUndefined()
    price.took('linked', 100, 10)
    price.took('checked', 100, 10)
    expect(price.pan(48)).toBeUndefined()
  })

  it('prices linking and checking by the search until it has seen them', () => {
    const { price } = start()
    price.took('pair', 470, 47)
    // 47 pairs at 10 ms, 48 frames at 13 and at 10.5
    expect(price.pan(48)).toEqual({ linked: 470 + 624, checked: 470 + 624 + 504 })
    // The first linking and the first checks also make their programs, so they do not count.
    price.took('linked', 48_000, 48)
    price.took('checked', 48_000, 48)
    expect(price.pan(48)).toEqual({ linked: 470 + 624, checked: 470 + 624 + 504 })
    price.took('linked', 960, 48)
    expect(price.pan(48)).toEqual({ linked: 470 + 960, checked: 470 + 960 + 504 })
    price.took('checked', 240, 48)
    expect(price.pan(48)).toEqual({ linked: 470 + 960, checked: 470 + 960 + 240 })
  })

  it('still leaves out the first whole linking after one that was cut short', () => {
    const { price } = start()
    price.took('pair', 470, 47)
    price.took('linked', 48_000, 20, false)
    price.took('linked', 48_000, 48)
    expect(price.pan(48)!.linked).toBe(470 + 624)
    price.took('linked', 960, 48)
    expect(price.pan(48)!.linked).toBe(470 + 960)
  })

  it('counts the pairs a pan of any length has searched', () => {
    const { price } = start(false)
    for (const stage of ['pair', 'linked', 'checked'] as const) price.took(stage, 100, 100)
    const pairs = (n: number) => price.pan(n)!.linked - n
    // Up to 48 frames every pair of neighbours. Longer ones skip frames, and 24 neighbours set the threshold.
    expect([4, 48, 49, 96, 97, 168, 360].map(pairs)).toEqual([3, 47, 24 + 24, 47 + 24, 24 + 24, 41 + 24, 44 + 24])
  })

  it('counts the steps of a closer look that were not at rest, the threshold\'s picks, and a pan as long behind it', () => {
    const { price } = start(false)
    for (const stage of ['pair', 'linked', 'checked'] as const) price.took(stage, 100, 100)
    const pairs = Array.from({ length: 37 }, (_, q) => ({ a: 4 * q, b: 4 * q + 4, skipped: false, B: 0, candidates: [
      { model: 'identity' as const, matrix: [], support: q < 10 ? 0.89 * POINTS : 0.91 * POINTS },
    ] }))
    // Ten of the 37 pairs moved, four steps each. The last step lies in no pair, and the picks are searched at rest too.
    const atRest = noisePicks(150).picks.filter((p) => p >= 40 && p < 148).length
    expect(atRest).toBeGreaterThan(0)
    const look = 40 + 1 + atRest + 150 + 150, next = price.pan(150)!
    expect(price.pan(150, pairs)).toEqual({ linked: look + next.linked, checked: look + next.checked })
  })

  it('prices a pan from its first read until it is linked, once it has seen pictures read', () => {
    const { price, at } = start()
    price.took('pair', 470, 47)
    price.took('read', 5000, 11)
    expect(price.lead(48)).toBeUndefined()
    price.took('read', 960, 48)
    // 48 frames read at 20 ms and linked at 13, 47 pairs at 10
    expect(price.lead(48)).toEqual({ read: 20, pan: 960 + 624 + 470 })
    price.took('linked', 48_000, 48)
    price.took('linked', 960, 48)
    expect(price.lead(48)).toEqual({ read: 20, pan: 960 + 960 + 470 })
    at(60_000)
    price.took('read', 480, 48)
    // Without a search to go by, only the reading counts.
    expect(price.lead(48)).toEqual({ read: 10, pan: 480 })
  })

  it('takes the middle one of the last three readings', () => {
    const { price } = start()
    // a frame's linking is priced as 1.3 pairs here
    const pair = () => price.pan(48)!.linked / (47 + 48 * 1.3)
    for (const ms of [10, 100, 20]) price.took('pair', ms * 47, 47)
    expect(pair()).toBeCloseTo(20)
    price.took('pair', 5 * 47, 47)
    expect(pair()).toBeCloseTo(20)
    price.took('pair', 5 * 47, 47)
    expect(pair()).toBeCloseTo(5)
  })

  it('forgets a reading after a minute, so one bad stretch cannot stop the analysis for good', () => {
    const { price, at } = start()
    price.took('pair', 47_000, 47)
    at(59_999)
    expect(price.pan(48)).toBeDefined()
    price.took('checked', 48, 48)
    at(60_000)
    expect(price.pan(48)).toBeUndefined()
  })

  it('ignores a search too short to tell, and an empty one', () => {
    const { price } = start()
    price.took('pair', 500, 11)
    price.took('pair', 500, 0)
    price.took('pair', 0, 47)
    expect(price.pan(48)).toBeUndefined()
    price.took('pair', 120, 12)
    expect(price.pan(48)).toBeDefined()
  })

  it('takes a stage cut short only as a price that is higher than the one it has', () => {
    const { price } = start(false)
    price.took('pair', 470, 47)
    const checks = () => { const p = price.pan(48)!; return (p.checked - p.linked) / 48 }
    price.took('checked', 48, 48, false)
    expect(checks()).toBeCloseTo(10.5)
    price.took('checked', 48 * 40, 48, false)
    expect(checks()).toBeCloseTo(40)
  })
})

describe('combined motion analysis', () => {
  it('uses a complete timing once at the first deadline, including both margins', () => {
    const { price } = start()
    price.took('fast', 240, 48)
    expect(price.pan(48)).toEqual({ linked: 240, checked: 240 })
    expect(price.pan(60)).toEqual({ linked: 300, checked: 300 })
    expect(price.pan(60, undefined, true)).toEqual({ linked: 300, checked: 300 })
    expect(price.pan(60, [])).toEqual({ linked: 600, checked: 600 })
    expect(price.lead(168)).toBeUndefined()
    price.took('read', 144, 48)
    expect(price.lead(168)).toEqual({ read: 3, pan: 168 * 8 })
  })

  it('starts without a guess and only lets an interruption raise an existing price', () => {
    const { price } = start()
    price.took('read', 144, 48)
    price.took('fast', 60_000, 48, false)
    price.took('fast', 60_000, 11)
    price.took('fast', 0, 48)
    price.took('fast', Infinity, 48)
    expect(price.pan(48)).toBeUndefined()
    expect(price.lead(168)).toEqual({ read: 3, pan: 168 * 3 })
    price.took('fast', 60, 12)
    price.took('fast', 20, 48, false)
    expect(price.pan(48)).toEqual({ linked: 240, checked: 240 })
    price.took('fast', 480, 48, false)
    expect(price.pan(48)).toEqual({ linked: 360, checked: 360 })
  })

  it('limits the history to three samples and forgets old work even while reads continue', () => {
    const { price, at } = start()
    for (const ms of [100, 40, 20, 30]) price.took('fast', ms, 20)
    expect(price.pan(20)).toEqual({ linked: 30, checked: 30 })
    at(59_999)
    price.took('read', 40, 20)
    expect(price.lead(20)).toEqual({ read: 2, pan: 70 })
    at(60_000)
    price.took('fast', 100, 20, false)
    expect(price.pan(20)).toBeUndefined()
    expect(price.lead(20)).toEqual({ read: 2, pan: 40 })
    price.took('fast', 25, 20)
    expect(price.pan(20)).toEqual({ linked: 25, checked: 25 })
  })
})
