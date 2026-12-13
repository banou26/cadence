import { afterEach, expect, it, vi } from 'vite-plus/test'
import { displayColour, matchVideo, sameDrawing } from '../../src/stream/colour.ts'
import { swatchOf } from '../../src/stream/swatches.ts'

afterEach(() => vi.unstubAllGlobals())

const input = (depth: 8 | 10) => {
  const pixels = 1920 * 1080
  const data = depth === 8 ? new Uint8Array(pixels * 3 / 2) : new Uint16Array(pixels * 3 / 2)
  const code = (n: number) => depth === 8 ? n : 4 * n + 3
  data.fill(code(130), 0, pixels)
  data.fill(code(88), pixels, pixels * 5 / 4)
  data.fill(code(168), pixels * 5 / 4)
  return new Uint8Array(data.buffer)
}

const row = (r: number, g: number, b: number) => {
  const data = new Uint8ClampedArray(64 * 36 * 4)
  for (let i = 0; i < data.length; i += 4) data.set([r, g, b, 255], i)
  return data
}

it('copies only a small bounded set of flat coloured samples from the correct planes', () => {
  const bytes = input(8)
  const shot = swatchOf(2, bytes, 8)!
  bytes.fill(128)
  expect(shot.codes.length).toBe(4 * 128)
  expect(Array.from(shot.codes.slice(0, 4))).toEqual([0, 130, 88, 168])
  expect(swatchOf(3, bytes, 8)).toBeUndefined()
  const sharp = input(8)
  for (let i = 0; i < 1920 * 1080; i += 2) sharp[i] = 16
  expect(swatchOf(3, sharp, 8)).toBeUndefined()
})

it('distinguishes the original matrix, another matrix and loss of the low two bits', () => {
  const a = swatchOf(0, input(8), 8)!
  expect(displayColour(a, row(204, 120, 48))).toBe('bt709')
  expect(displayColour(a, row(197, 116, 52))).toBe('bt601')
  expect(displayColour(a, row(245, 220, 54))).toBeUndefined()
  const b = swatchOf(0, input(10), 10)!
  expect(Array.from(b.codes.slice(0, 4))).toEqual([0, 523, 355, 675])
  expect(displayColour(b, row(207, 120, 51))).toBe('bt709')
  expect(displayColour(b, row(199, 116, 54))).toBe('bt601')
  expect(displayColour(b, row(197, 116, 52))).toBe('bt601-truncated')
  const mixed = row(197, 116, 52)
  for (let i = 0; i < a.codes.length; i += 8) mixed.set([204, 120, 48], a.codes[i]! * 4)
  expect(displayColour(a, mixed)).toBeUndefined()
})

it('requires two agreeing video presentations at the requested timestamps and then stops sampling', () => {
  const read = vi.fn(() => ({ data: row(197, 116, 52) }))
  read.mockReturnValueOnce({ data: row(204, 120, 48) })
  const ctx = { imageSmoothingEnabled: true, drawImage: vi.fn(), getImageData: read }
  vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ctx } })
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result)
  const sample = swatchOf(0, input(8), 8)!
  for (const time of [1, 2, 3, 4, 5]) match.add({ ...sample, time })
  match.present(1.3)
  expect(read).not.toHaveBeenCalled()
  match.present(2.0001)
  match.present(3)
  expect(result).not.toHaveBeenCalled()
  match.present(4)
  match.present(5)
  expect(result).toHaveBeenCalledExactlyOnceWith('bt601')
  expect(match.waiting()).toBe(false)
  expect(read).toHaveBeenCalledTimes(3)
  expect(ctx.imageSmoothingEnabled).toBe(false)
})

it('keeps the original matrix when the video surface cannot be read', () => {
  vi.stubGlobal('OffscreenCanvas', function () { throw new Error('unavailable') })
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result)
  match.add(swatchOf(1, input(8), 8)!)
  expect(() => match.present(1)).not.toThrow()
  expect(result).toHaveBeenCalledExactlyOnceWith('bt709')
  expect(match.waiting()).toBe(false)
})

it('confirms opaque drawings with small rounding differences but rejects widespread or local changes', () => {
  const a = {} as VideoFrame, b = {} as ImageBitmap
  const data = new Uint8ClampedArray(320 * 90 * 4)
  const ctx = { imageSmoothingEnabled: true, drawImage: vi.fn(), getImageData: () => ({ data }) }
  vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ctx } })
  const fill = (offset: number) => {
    for (let i = 0; i < data.length; i += 4) {
      const v = (i % 8 ? 100 : 40) + (i % 1280 >= 640 ? offset : 0)
      data.set([v, v, v, 255], i)
    }
  }
  fill(2)
  expect(sameDrawing(a, b)).toBe(true)
  expect(ctx.imageSmoothingEnabled).toBe(false)
  expect(ctx.drawImage.mock.calls).toEqual([[a, 0, 0, 160, 90], [b, 160, 0, 160, 90]])
  fill(3)
  expect(sameDrawing(a, b)).toBe(false)
  fill(0)
  data[3] = 0
  expect(sameDrawing(a, b)).toBe(false)
  fill(0)
  for (let i = 0; i < 14; i++) data[i * 4] = 120
  expect(sameDrawing(a, b)).toBe(true)
  data[14 * 4] = 120
  expect(sameDrawing(a, b)).toBe(false)
})
