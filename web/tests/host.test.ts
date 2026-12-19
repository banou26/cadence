/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { ended, f16bits, IDENTITY, linspaceLong, lumaTable, MOVES, noisePicks, PIXELS, POINTS, power, share, strideOf, SUPPORT, unnormalized } from '../src/host.ts'

// The host's numbers decide what the card is asked: which pairs, which threshold, which count is over a bound. Each is
// held here to the reference's own answer on every shot of the episode (tests/golden/verdicts.json, tools/golden.py).

type Row = { shot: number, n: number, kind: string, lumaStill?: boolean, stillPairs?: number[], picks?: number[], m4max?: number, free?: boolean, stride?: number, Bsource?: string, Bmean?: number }
const rows = (JSON.parse(readFileSync(join(import.meta.dirname, 'golden', 'verdicts.json'), 'utf8')) as { shots: Row[] }).shots

describe('thresholds on counts, as the reference compares a float32 mean with a double', () => {
  it('a pick that leaves 5184 of 518400 points over 4 codes cannot move, 5185 can', () => {
    expect(share(5184, POINTS) < MOVES).toBe(true)
    expect(share(5185, POINTS) < MOVES).toBe(false)
  })

  it('a pair with 2073 pixels outside is still, 2074 is not', () => {
    expect(share(2073, PIXELS) <= SUPPORT).toBe(true)
    expect(share(2074, PIXELS) <= SUPPORT).toBe(false)
  })

})

// B bounds from above what the candidates allow: between the two the reference may still attempt the shot, so the tab
// ends a free shot only under the reference's 0.5% less a margin, never over it.
describe('the bound ends a shot on the side that repeats less', () => {
  it('a free shot whose B is 0.5% or more goes on', () => {
    expect(ended([0], share(2593, POINTS))).toBe(false)
    expect(ended([0], share(2598, POINTS))).toBe(false)
    expect(ended([0], IDENTITY)).toBe(false)
  })

  // the margin of the luma the tab gets: 0.45%, the stop of the seeds too (spec 5.7); 0.48% and 0.5% both fail here
  it('so does one inside the margin, under 0.5%', () => {
    expect(ended([0], share(2592, POINTS))).toBe(false)
    expect(ended([0], share(2591, POINTS))).toBe(false)
    expect(ended([0], share(2488, POINTS))).toBe(false)
    expect(ended([0], share(2333, POINTS))).toBe(false)
  })

  it('a free shot under the margin is ended', () => {
    expect(ended([0], share(2332, POINTS))).toBe(true)
    expect(ended([0], 0)).toBe(true)
  })

  // Free on the luma the tab reads is not free in the reference when a pick sits at the edge (refused shot 526: 5205
  // points on the reference's luma, 5100 on the 8 bit luma Chrome gives), and there tau is no longer 8/3 codes.
  it('a shot is ended only when no pick is near moving: under 1% less the same margin', () => {
    expect(ended([62, 5080], 0)).toBe(true)
    expect(ended([62, 5081], 0)).toBe(false)
    expect(ended([5184], 0)).toBe(false)
    expect(ended([5185], 0)).toBe(false)
  })

  it('on the reference\'s luma, it ends no free shot the reference attempts or links, and every shot it ended before', () => {
    const free = rows.filter((r) => r.Bsource === 'free' && r.Bmean !== undefined)
    expect(free.length).toBeGreaterThan(50)
    expect(free.filter((r) => !['stopped', 'still', 'one frame'].includes(r.kind) && ended([r.m4max!], r.Bmean!)).map((r) => r.shot)).toEqual([])
    // the stop at 0.0045 costs no shot the bound is asked on: not still and of 4 frames or more, none lies in 0.0028 .. 0.0062
    expect(free.filter((r) => !r.lumaStill && r.n > 3 && r.Bmean! < 0.0048 && r.m4max! <= 5080 && !ended([r.m4max!], r.Bmean!)).map((r) => r.shot)).toEqual([])
  })
})

describe('the pairs the scout reads are the reference\'s, on every shot of the episode', () => {
  const scouted = rows.filter((r) => r.stillPairs)
  it('covers the shots of 2 to 360 frames', () => expect(scouted.length).toBeGreaterThan(400))

  it('the still test\'s eight pairs (torch.linspace(0, n - 2, 8).long())', () => {
    const off = scouted.filter((r) => JSON.stringify(linspaceLong(r.n - 2, 8)) !== JSON.stringify(r.stillPairs)).map((r) => r.shot)
    expect(off).toEqual([])
  })

  it('the threshold picks of tracks._noise', () => {
    const off = scouted.filter((r) => JSON.stringify(noisePicks(r.n).picks) !== JSON.stringify(r.picks)).map((r) => r.shot)
    expect(off).toEqual([])
  })

  it('the stride of a free shot', () => {
    const free = scouted.filter((r) => r.Bsource === 'free')
    expect(free.length).toBeGreaterThan(50)
    expect(free.filter((r) => strideOf(r.n) !== r.stride).map((r) => r.shot)).toEqual([])
  })
})

describe('positions and luma', () => {
  it('grid_sample puts the identity\'s positions up to 1.2e-4 px off the pixel, never further', () => {
    let off = 0
    for (let x = 0; x < 1920; x++) {
      const d = Math.abs(unnormalized(x, 1920) - x)
      expect(d).toBeLessThanOrEqual(1.25e-4)
      if (d) off++
    }
    expect(off).toBe(544)
  })

  it('black is 0 and white is io.WHITE / 65535 (the reference\'s, 65283), rounded to half precision', () => {
    const white = (JSON.parse(readFileSync(join(import.meta.dirname, 'golden', 'render-constants.json'), 'utf8')) as { WHITE: number }).WHITE
    const t = lumaTable(10)
    expect(t[64]).toBe(0)
    expect(t[940]).toBe(f16bits(Math.f16round(white / 65535)))
    expect(t[40]).toBe(f16bits(Math.f16round(white / 65535 * -24 / 876)))
    // every code: at 65280 81 of the 1024 ten bit codes and 23 of the 256 eight bit ones round to another half
    for (let y = 0; y < 1024; y++) expect(t[y]).toBe(f16bits(Math.f16round(white / 65535 * (y - 64) / 876)))
    const t8 = lumaTable(8)
    for (let y = 0; y < 256; y++) expect(t8[y]).toBe(f16bits(Math.f16round(white / 65535 * (y - 16) / 219)))
  })
})

describe('a whole power by ordered products (pin1 step 1, in place of **)', () => {
  it('is 1, x, the rounded x x, then products left to right; exact for powers of two and of ten to 10^22', () => {
    expect(power(0.1, 0)).toBe(1)
    expect(power(0.1, 1)).toBe(0.1)
    expect(power(0.1, 2)).toBe(0.1 * 0.1)
    expect(power(0.1, 3)).toBe((0.1 * 0.1) * 0.1)
    for (let k = 0; k <= 1023; k++) expect(power(2, k)).toBe(Number(2n ** BigInt(k)))
    for (let k = 0; k <= 22; k++) expect(power(10, k)).toBe(Number(10n ** BigInt(k)))
    for (let q = -300; q <= 300; q++) expect([power(q, 0), power(q, 1), power(q, 2)]).toEqual([1, q, q * q])
  })
  it('refuses a power that is not whole or is negative', () => {
    expect(() => power(2, 0.5)).toThrow(RangeError)
    expect(() => power(2, -1)).toThrow(RangeError)
  })
})
