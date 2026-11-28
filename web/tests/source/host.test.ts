/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { f16bits, f32 } from '../../src/host.ts'
import { BT601, BT709, GAIN, lumaOf, repairMatrix, repairOf, rowOf, UNIT } from '../../src/source/host.ts'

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
  it('carries the reference\'s gain: white at io.WHITE (65283) of 65535, as its 16 bit frames put it', () => {
    const white = (JSON.parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'render-constants.json'), 'utf8')) as { WHITE: number }).WHITE
    expect(white).toBe(65283)
    expect(GAIN).toBe(f32(white / 65535))
  })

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

// spec 5.2: a delivered pixel turned back to Y'CbCr by the matrix the browser used, the planes' offsets added (the 10 bit
// planes cut to 8 bits sit low by them), forward by BT.709. Held here against Y'PbPr decoded by each matrix written out
// apart: what the browser delivers of a picture, repaired, is that picture's BT.709 decode.
describe('the repair of a delivered frame', () => {
  type Three = [number, number, number]
  const decode = ([kr, , kb]: Three, [y, pb, pr]: Three): Three => {
    const r = y + 2 * (1 - kr) * pr, b = y + 2 * (1 - kb) * pb
    return [r, (y - kr * r - kb * b) / (1 - kr - kb), b]
  }
  const apply = (m: number[][], o: number[], rgb: Three) => m.map((row, c) => row[0]! * rgb[0]! + row[1]! * rgb[1]! + row[2]! * rgb[2]! + o[c]!)
  const pictures: Three[] = [[0.5, 0.1, -0.2], [0.2, -0.3, 0.25], [0.8, 0.05, 0.05], [0.35, 0.4, -0.1]]

  it('a software frame converted with BT.709 is left as it is', () => {
    const { m, o } = repairMatrix(repairOf({ format: 'I420', matrix: 'bt709' }))
    m.forEach((row, i) => row.forEach((v, j) => expect(Math.abs(v - (i === j ? 1 : 0))).toBeLessThan(1e-6)))
    expect(o).toEqual([0, 0, 0])
  })

  it('a hardware frame (BT.601, the 10 bit planes cut low by 0.40, 0.51, 0.49 codes) comes back as the BT.709 decode', () => {
    const repair = repairOf({ format: null, matrix: 'bt709' })
    expect(repair).toEqual({ row: BT601, offsets: [0.40, 0.51, 0.49] })
    const { m, o } = repairMatrix(repair)
    for (const [y, pb, pr] of pictures) {
      const delivered = decode(BT601, [y - 0.40 / 219, pb - 0.51 / 224, pr - 0.49 / 224])
      const repaired = apply(m, o, delivered), want = decode(BT709, [y, pb, pr])
      repaired.forEach((v, c) => expect(Math.abs(v - want[c]!)).toBeLessThan(2e-6))
    }
  })

  it('a hardware H.264 frame (NV12, 8 bits, unbiased) is turned from BT.601 to BT.709 alone', () => {
    const { m, o } = repairMatrix(repairOf({ format: 'NV12', matrix: 'bt709' }))
    expect(o).toEqual([0, 0, 0])
    for (const p of pictures) {
      const repaired = apply(m, o, decode(BT601, p)), want = decode(BT709, p)
      repaired.forEach((v, c) => expect(Math.abs(v - want[c]!)).toBeLessThan(2e-6))
    }
  })
})
