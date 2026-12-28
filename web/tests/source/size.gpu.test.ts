import type { Page } from 'playwright'
import { afterAll, beforeAll, expect, it } from 'vite-plus/test'
import { TILES } from '../../src/gate/drag.ts'
import { call, onBoth, openHarness } from '../rig.ts'

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) })
afterAll(async () => close?.())

const channel = (luma10: number, colour = 0) =>
  Math.max(0, Math.min(65535, (((luma10 - 512) * 9539 * 128 + colour) >> 14) + 33387))

onBoth('picture dimensions', (power) => {
  it('protects repeating stationary detail only when both neighbours predict a visible reversal', async () => {
    const got = await call(page, 'repeatedDetail', [power])
    expect(got.errors).toEqual([])
    expect(got.counts).toEqual([(1920 - 12) * 1080, 0, 0, 0])
  })

  // A pixel of 240p is 4.5 here. Weighed by strength, soft detail shows a step from about there on.
  const steps = (dx: number, byStrength: boolean) => [{ dx, dy: 0, byStrength }, { dx: -dx, dy: 0, byStrength }, { dx: 0, dy: 7, byStrength }, { dx: 0, dy: -7, byStrength }]
  it.for([...steps(2, false), ...steps(4, true)])('distinguishes 240p motion from a reversal at $dx, $dy, weighed by strength: $byStrength', async ({ dx, dy, byStrength }) => {
    const got = await call(page, 'sampledReversals', [power, { width: 426, height: 240 }, dx, dy, byStrength])
    expect(got.errors).toEqual([])
    for (const [i, share] of [0, 0.5, 1, 1].entries()) {
      const [back, judged] = got.results[i]!
      // The live player counts a motion once for each 656 pixels of its tile that tell it, a little over once here.
      expect(back / judged).toBeCloseTo(share, byStrength ? 1 : 9)
      if (byStrength) expect(judged).toBeGreaterThanOrEqual(TILES)
      else expect(judged).toBe(TILES)
    }
  })

  // The reference lets the blocks win over a thin line in too many tiles, counts a tile with a few specks like one full of lines, and
  // takes lines along the pan for detail that tells it: all three clean pans would stay original.
  it.for(['blocks', 'dust', 'lines'] as const)('takes next to nothing back in a clean pan with a codec\'s blocks, dust or lines along it: %s', async (kind) => {
    const { back: [reference, live], errors } = await call(page, 'cleanPan', [power, kind])
    expect(errors).toEqual([])
    expect(reference![0] / reference![1]).toBeGreaterThan(0.1)
    expect(live![0] / live![1]).toBeLessThan(0.05)
  })

  // Compared with the picture a step of 3 px back, a soft edge has changed too little to count, and nothing would hold this.
  it('takes over a tenth back where soft paint goes against a slow pan', async () => {
    const { back: [, live], errors } = await call(page, 'cleanPan', [power, 'against'])
    expect(errors).toEqual([])
    expect(live![0] / live![1]).toBeGreaterThan(0.1)
  })

  it.for([8, 10] as const)('retains the same %i-bit UHD colour evidence after decoder reuse', async (depth) => {
    const result = await call(page, 'retainedColours', [power, depth])
    expect(result.errors).toEqual([])
    expect(result.first).not.toBe(result.second)
    expect(result.first).toBe(result.saved)
  })

  it.for([8, 10] as const)('rebuilds every %i-bit input sample from compact history without changing the output', async (depth) => {
    const result = await call(page, 'compareHistory', [power, { width: 321, height: 179 }, depth])
    expect(result.errors).toEqual([])
    expect(new Set(result.full.moved).size).toBe(4)
    expect(result.compact).toEqual(result.full)
  })

  it.for([8, 10] as const)('replaces compact history on wrap including the last %i-bit chroma sample', async (depth) => {
    const size = { width: 853, height: 479 }
    const result = await call(page, 'compareHistory', [power, size, depth, size, true])
    expect(result.errors).toEqual([])
    expect(result.compact).toEqual(result.full)
  })

  it.for([8, 10] as const)('halves %i-bit video directly into compact history with identical pixels and motion', async (depth) => {
    const result = await call(page, 'compareHistory', [power, { width: 322, height: 178 }, depth, { width: 644, height: 356 }])
    expect(result.errors).toEqual([])
    expect(result.compact).toEqual(result.full)
  })

  it.for([
    [8, { width: 1920, height: 1080 }, { width: 1920, height: 1080 }],
    [10, { width: 1920, height: 1080 }, { width: 1920, height: 1080 }],
    [8, { width: 720, height: 480 }, { width: 720, height: 540 }],
    [10, { width: 720, height: 480 }, { width: 720, height: 540 }],
  ] as const)('keeps every %i-bit pixel and the motion of %o shown at %o in compact history', async ([depth, source, size]) => {
    const result = await call(page, 'compareHistory', [power, size, depth, source])
    expect(result.errors).toEqual([])
    expect(result.compact).toEqual(result.full)
  })

  it.for([8, 10] as const)('keeps every %i-bit pixel and the last chroma sample at an odd size', async (depth) => {
    const size = { width: 35, height: 19 }
    const scale = depth === 8 ? 1 : 4, y = 35 * 19, uv = 18 * 10
    const input = Array.from({ length: y + 2 * uv }, (_, i) => i < y ? (64 + i % 96) * scale : 128 * scale)
    input[input.length - 1] = 136 * scale
    const { rgb, errors } = await call(page, 'planeGrid', [power, size, size, depth, input])
    expect(errors).toEqual([])
    const expected = input.slice(0, y).flatMap((value, i) => {
      // The last sample contributes to the red and green of the last column
      // through the four-tap vertical chroma filter, with repeated edge rows.
      const weight = i % 35 === 34 ? [0, -115, -346, 870, 3226][Math.floor(i / 35) - 14] ?? 0 : 0
      const luma = value * 4 / scale
      return [channel(luma, 14686 * weight), channel(luma, -4366 * weight), channel(luma)]
    })
    expect(rgb).toEqual(expected)
  })

  it.for([8, 10] as const)('halves all three %i-bit planes before the colour conversion', async (depth) => {
    const source = { width: 68, height: 36 }, target = { width: 34, height: 18 }
    const input: number[] = [], expected: number[] = []
    for (const [w, h] of [[68, 36], [34, 18], [34, 18]] as const) {
      const base = input.length
      const scale = depth === 8 ? 1 : 4
      for (let i = 0; i < w * h; i++) input.push(64 * scale + ((base + i) * 59 + Math.floor(i / 7)) % (128 * scale))
      for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
        const i = base + y * w + x
        expected.push(Math.round((input[i]! + input[i + 1]! + input[i + w]! + input[i + w + 1]!) / scale))
      }
    }
    const reference = await call(page, 'planeGrid', [power, target, target, 10, expected])
    const reduced = await call(page, 'planeGrid', [power, source, target, depth, input])
    expect(reference.errors).toEqual([])
    expect(reference.rgb).toHaveLength(target.width * target.height * 3)
    expect(reduced).toEqual(reference)
  })

  it('averages every sample of a shrinking raster, including all four corners', async () => {
    const source = { width: 136, height: 36 }, target = { width: 34, height: 18 }
    const input = Array.from({ length: 136 * 36 * 1.5 }, (_, i) => i < 136 * 36 ? 16 + (i * 23) % 220 : 128)
    const { rgb, errors } = await call(page, 'planeGrid', [power, source, target, 8, input])
    const expected: number[] = []
    for (let y = 0; y < 18; y++) for (let x = 0; x < 34; x++) {
      let sum = 0
      for (let j = 0; j < 2; j++) for (let i = 0; i < 4; i++) sum += input[(y * 2 + j) * 136 + 4 * x + i]!
      const value = channel(Math.round(sum / 2))
      expected.push(value, value, value)
    }
    expect(errors).toEqual([])
    expect(rgb).toEqual(expected)
  })

  it('maps an enlargement by pixel centres and retains ten-bit precision', async () => {
    const source = { width: 18, height: 10 }, target = { width: 36, height: 20 }
    const input = Array.from({ length: 270 }, (_, i) => i < 180 ? 70 + i * 4 : 512)
    const { rgb, errors } = await call(page, 'planeGrid', [power, source, target, 10, input])
    const expected: number[] = []
    for (let y = 0; y < 20; y++) for (let x = 0; x < 36; x++) {
      const sx = Math.max(0, Math.min(17, x / 2 - 0.25)), sy = Math.max(0, Math.min(9, y / 2 - 0.25))
      const value = channel(70 + 4 * (sy * 18 + sx))
      expected.push(value, value, value)
    }
    expect(errors).toEqual([])
    expect(rgb).toEqual(expected)
  })
})
