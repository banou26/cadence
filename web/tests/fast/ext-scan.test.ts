import { describe, expect, it } from 'vite-plus/test'

import { canZeroCopy, chooseCalMode, defaultCalMode, lumaCodeToUnit } from '../../src/source/ext-scan.ts'

const srgbFromLin = (l: number) => (l <= 0.0031308 ? 12.92 * l : 1.055 * Math.pow(l, 1 / 2.4) - 0.055)
const bt709ToLin = (v: number) => (v < 0.081 ? v / 4.5 : Math.pow((v + 0.099) / 1.099, 1 / 0.45))

const makeGrid = (encode: (y: number) => number) => {
  const n = 64
  const rgba = new Float32Array(n * 4)
  const yRef = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const y = (i + 0.5) / n
    yRef[i] = y
    const v = encode(y)
    rgba[i * 4] = v
    rgba[i * 4 + 1] = v
    rgba[i * 4 + 2] = v
    rgba[i * 4 + 3] = 1
  }
  return { rgba, yRef }
}

describe('ext-scan calibration', () => {
  it('selects mode 0 for raw sRGB/identity frames', () => {
    const { rgba, yRef } = makeGrid((y) => y)
    const picked = chooseCalMode(rgba, yRef)
    expect(picked.mode).toBe(0)
    expect(picked.mae).toBeLessThan(0.01)
  })

  it('selects mode 1 for Apple VideoToolbox gamma 1.961 encoded into sRGB', () => {
    const { rgba, yRef } = makeGrid((y) => srgbFromLin(Math.pow(y, 1.961)))
    const picked = chooseCalMode(rgba, yRef)
    expect(picked.mode).toBe(1)
    expect(picked.mae).toBeLessThan(0.01)
  })

  it('selects mode 2 for BT.709 transfer encoded into sRGB', () => {
    const { rgba, yRef } = makeGrid((y) => srgbFromLin(bt709ToLin(y)))
    const picked = chooseCalMode(rgba, yRef)
    expect(picked.mode).toBe(2)
    expect(picked.mae).toBeLessThan(0.01)
  })

  it('selects mode 3 for gamma 2.2 encoded into sRGB', () => {
    const { rgba, yRef } = makeGrid((y) => srgbFromLin(Math.pow(y, 2.2)))
    const picked = chooseCalMode(rgba, yRef)
    expect(picked.mode).toBe(3)
    expect(picked.mae).toBeLessThan(0.01)
  })

  it('maps defaultCalMode by transfer, range, and platform', () => {
    expect(defaultCalMode('iec61966-2-1', true, 'Mozilla/5.0 AppleWebKit/605.1.15')).toBe(0)
    expect(defaultCalMode('bt709', false, 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)')).toBe(1)
    expect(defaultCalMode('bt709', false, 'Mozilla/5.0 (X11; Linux x86_64)')).toBe(2)
    expect(defaultCalMode(undefined, undefined, 'Mozilla/5.0 (Macintosh)')).toBe(0)
  })

  it('converts limited and full range 8-bit Y samples to unit luma', () => {
    expect(lumaCodeToUnit(16, false)).toBe(0)
    expect(lumaCodeToUnit(235, false)).toBe(1)
    expect(lumaCodeToUnit(126, false)).toBeCloseTo(110 / 219, 6)
    expect(lumaCodeToUnit(0, false)).toBe(0)
    expect(lumaCodeToUnit(255, false)).toBe(1)
    expect(lumaCodeToUnit(0, true)).toBe(0)
    expect(lumaCodeToUnit(255, true)).toBe(1)
    expect(lumaCodeToUnit(128, true)).toBeCloseTo(128 / 255, 6)
  })

  it('selects mode 0 for WebKit full-range NV12 calibration', () => {
    const n = 64
    const rgba = new Float32Array(n * 4)
    const yRef = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      const code = Math.round((i / (n - 1)) * 255)
      const y = lumaCodeToUnit(code, true)
      yRef[i] = y
      rgba[i * 4] = y
      rgba[i * 4 + 1] = y
      rgba[i * 4 + 2] = y
      rgba[i * 4 + 3] = 1
    }
    const picked = chooseCalMode(rgba, yRef)
    expect(picked.mode).toBe(0)
    expect(picked.mae).toBeLessThan(0.01)
  })

  it('guards canZeroCopy to sizes strictly above 540p and at most 1080p', async () => {
    const orig = (globalThis as { VideoDecoder?: unknown }).VideoDecoder
    ;(globalThis as { VideoDecoder?: unknown }).VideoDecoder = {
      isConfigSupported: async () => ({ supported: true }),
    }
    try {
      const avc: VideoDecoderConfig = { codec: 'avc1.640028' }
      const hevc: VideoDecoderConfig = { codec: 'hev1.2.4.L120.90' }
      expect(await canZeroCopy(avc, { width: 960, height: 540 }, 'amd', true)).toBeUndefined()
      expect(await canZeroCopy(avc, { width: 3840, height: 2160 }, 'amd', true)).toBeUndefined()
      expect(await canZeroCopy(hevc, { width: 3840, height: 2160 }, 'apple', false)).toBeUndefined()
      const full = { width: 1920, height: 1080 }
      expect(await canZeroCopy(hevc, full, 'apple', false)).toEqual(hevc)
      for (const vendor of ['nvidia', 'amd', '', undefined]) {
        expect(await canZeroCopy(hevc, full, vendor, false)).toBeUndefined()
        expect(await canZeroCopy({ codec: 'hvc1.2.4.L120.90' }, full, vendor, false)).toBeUndefined()
      }
      expect(await canZeroCopy(avc, full, 'nvidia', true)).toBeUndefined()
      // A decoder can advertise support yet return frames 0, 2 instead of 0, 1.
      // If the ordered probe picked portable decoding, keep using it.
      for (const vendor of ['apple', 'amd', 'nvidia', 'intel', '', undefined]) {
        expect(await canZeroCopy(avc, full, vendor, false)).toBeUndefined()
      }
      for (const vendor of ['amd', 'apple', 'intel', '', undefined]) {
        expect(await canZeroCopy(avc, full, vendor, true)).toEqual(avc)
      }
    } finally {
      if (orig === undefined) delete (globalThis as { VideoDecoder?: unknown }).VideoDecoder
      else (globalThis as { VideoDecoder?: unknown }).VideoDecoder = orig
    }
  })
})
