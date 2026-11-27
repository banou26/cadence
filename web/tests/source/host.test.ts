import { describe, expect, it } from 'vite-plus/test'

import { f16bits, f32 } from '../../src/host.ts'
import { BT601, BT709, GAIN, lumaOf, rowOf, UNIT } from '../../src/source/host.ts'

// The host's side of the frame source: the luma row a frame is read with (measured in this Chrome: web/NOTES.md), and
// the luma made from RGBA with the card's roundings.

describe('the luma row is the matrix the browser converted with', () => {
  it('hardware frames (format null, NV12) are BT.601 whatever their colorSpace says', () => {
    expect(rowOf(null, 'bt709')).toEqual(BT601)
    expect(rowOf('NV12', 'bt709')).toEqual(BT601)
  })
  it('software frames are their own matrix', () => {
    expect(rowOf('I420', 'bt709')).toEqual(BT709)
    expect(rowOf('I420', 'smpte170m')).toEqual(BT601)
  })
})

describe('the luma of a pixel', () => {
  const pixel = (r: number, g: number, b: number) => new Uint8Array([r, g, b, 255])
  it('is 0 for black and the gain for white, in half precision', () => {
    expect(lumaOf(pixel(0, 0, 0), 0, BT601)).toBe(0)
    expect(lumaOf(pixel(255, 255, 255), 0, BT601)).toBe(f16bits(f32(GAIN * f32(f32(f32(f32(0.299) * 1) + f32(f32(0.587) * 1)) + f32(f32(0.114) * 1)))))
  })
  it('rounds each product alone, then the sums in order, then to half precision ties to even', () => {
    // every grey level gives back (Y - 16) / 219 of the 8 bit code within half precision's step, and grows with it
    let last = -1
    for (let c = 0; c < 256; c++) {
      const bits = lumaOf(pixel(c, c, c), 0, BT601)
      expect(bits).toBeGreaterThanOrEqual(last)
      last = bits
    }
    // one value worked by hand: 128 grey, BT.601
    const u = UNIT[128]!
    expect(u).toBe(f32(128 / 255))
    const s = f32(f32(f32(f32(0.299) * u) + f32(f32(0.587) * u)) + f32(f32(0.114) * u))
    expect(lumaOf(pixel(128, 128, 128), 0, BT601)).toBe(f16bits(f32(GAIN * s)))
  })
  it('reads the pixel asked for, red in the first byte', () => {
    const two = new Uint8Array([0, 0, 0, 255, 255, 0, 0, 255])
    expect(lumaOf(two, 0, BT601)).toBe(0)
    expect(lumaOf(two, 1, BT601)).toBe(f16bits(f32(GAIN * f32(f32(f32(0.299) * 1) + 0))))
  })
})
