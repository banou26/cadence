import { afterEach, expect, it, vi } from 'vite-plus/test'
import { displayColour, matchVideo, sameDrawing } from '../../src/stream/colour.ts'
import { surfaceGrid, swatchOf } from '../../src/stream/swatches.ts'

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

it('finds the same swatch centres on SD, portrait and partial chroma rows', () => {
  for (const [width, height] of [[720, 480], [481, 641], [854, 478]] as const) {
    const stride = Math.ceil(width / 2), pixels = width * height, uv = stride * Math.ceil(height / 2)
    const bytes = new Uint8Array(pixels + 2 * uv)
    for (let y = 0; y < height; y++) bytes.fill(80 + y % 100, y * width, (y + 1) * width)
    bytes.fill(64, pixels, pixels + uv)
    bytes.fill(152, pixels + uv)
    const swatch = swatchOf(1, bytes, 8, { width, height })!
    expect(swatch.codes.length).toBe(128 * 4)
    for (let i = 0; i < swatch.codes.length; i += 4) {
      const row = Math.floor(swatch.codes[i]! / 64)
      expect(Array.from(swatch.codes.slice(i + 1, i + 4))).toEqual([80 + Math.floor((row + 0.5) * height / 36) % 100, 64, 152])
    }
  }
})

it('keeps only the emitted samples through a change of size, depth and buffer ownership', () => {
  for (const [width, height, depth] of [[129, 73, 8], [129, 73, 10], [257, 101, 10], [129, 73, 8]] as const) {
    const stride = Math.ceil(width / 2), pixels = width * height, uv = stride * Math.ceil(height / 2)
    const values = depth === 10 ? new Uint16Array(pixels + 2 * uv) : new Uint8Array(pixels + 2 * uv)
    const scale = depth === 10 ? 4 : 1
    values.fill(128 * scale)
    values.fill(84 * scale, pixels + 6 * stride, pixels + 9 * stride)
    const raw = new Uint8Array(values.buffer)
    const result = swatchOf(1, raw, depth, { width, height })!
    const expected: number[] = []
    for (let n = 0; n < 64 * 36 && expected.length < 512; n++) {
      const index = n * 137 % (64 * 36)
      const x = Math.floor((index % 64 + 0.5) * width / 64) >> 1
      const y = Math.floor((Math.floor(index / 64) + 0.5) * height / 36) >> 1
      if (x > 0 && x + 1 < stride && y === 7) expected.push(index, 128 * scale, 84 * scale, 128 * scale)
    }
    expect(expected.length).toBeGreaterThanOrEqual(48)
    expect(expected.length).toBeLessThan(512)
    expect(result.codes).toEqual(Uint16Array.from(expected))
    expect(result.codes.buffer.byteLength).toBe(result.codes.byteLength)
    structuredClone(result, { transfer: [result.codes.buffer] })
    expect(swatchOf(2, raw, depth, { width, height })?.codes).toEqual(Uint16Array.from(expected))
  }
})

it('can identify a transfer from grey levels without claiming a matrix', () => {
  const bytes = input(8)
  bytes.fill(128)
  expect(swatchOf(0, bytes, 8)).toBeUndefined()
  bytes.fill(70, 0, 1920 * 540)
  bytes.fill(174, 1920 * 540, 1920 * 1080)
  const sample = swatchOf(1, bytes, 8)
  expect(sample?.neutral).toBe(true)
  const exposed = row(0, 0, 0), plain = exposed.slice()
  for (let at = 0; at < 64 * 36; at++) {
    exposed.fill(at < 64 * 18 ? 72 : 192, 4 * at, 4 * at + 3)
    plain.fill(at < 64 * 18 ? 63 : 184, 4 * at, 4 * at + 3)
  }
  expect(displayColour(sample!, exposed)).toBe('bt709-srgb')
  expect(displayColour(sample!, plain)).toBeUndefined()
})

it('keeps a neutral opening from exhausting the checks before the first colour', () => {
  const sample = swatchOf(0, input(8), 8)!
  const read = vi.fn(() => ({ data: row(25, 25, 25) }))
  vi.stubGlobal('OffscreenCanvas', function () {
    return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) }
  })
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result)
  for (let time = 0; time < 20; time++) match.add({ ...sample, time, neutral: time < 18 })
  for (let i = 0; i < 18; i++) match.present(i)
  expect(result).not.toHaveBeenCalled()
  expect(read).toHaveBeenCalledTimes(2)
  read.mockReturnValue({ data: row(197, 116, 52) })
  match.present(18)
  match.present(19)
  expect(result).toHaveBeenCalledExactlyOnceWith('bt601')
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

it('recognizes the brighter video transfer on both bit depths and refuses conflicting evidence', () => {
  const a = swatchOf(0, input(8), 8)!
  const b = swatchOf(0, input(10), 10)!
  expect(displayColour(a, row(210, 131, 55))).toBe('bt709-srgb')
  expect(displayColour(b, row(213, 131, 58))).toBe('bt709-srgb')
  expect(displayColour(b, row(211, 132, 56))).toBe('bt709-srgb-truncated')
  expect(displayColour(a, row(211, 132, 56))).toBe('bt709-srgb')
  expect(displayColour(a, row(220, 141, 65))).toBeUndefined()
  const mixed = row(210, 131, 55)
  for (let i = 0; i < a.codes.length; i += 8) mixed.set([204, 120, 48], a.codes[i]! * 4)
  expect(displayColour(a, mixed)).toBeUndefined()
  const sparse = row(250, 0, 255)
  for (let i = 0; i < 12; i++) sparse.set([210, 131, 55, 255], a.codes[i * 4]! * 4)
  expect(displayColour(a, sparse)).toBeUndefined()
  const transparent = row(210, 131, 55)
  for (let i = 3; i < transparent.length; i += 4) transparent[i] = 0
  expect(displayColour(a, transparent)).toBeUndefined()
})

it('confirms the display transfer twice when the 2D canvas reports plain video codes', () => {
  const sample = swatchOf(1, input(8), 8)!
  const read = vi.fn(() => ({ data: row(204, 120, 48) }))
  vi.stubGlobal('OffscreenCanvas', function () { return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) } })
  const probe = vi.fn(() => true)
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result, probe)
  for (const time of [1, 2, 3, 4]) match.add({ ...sample, time })
  match.present(1)
  match.present(2)
  expect(probe).toHaveBeenCalledExactlyOnceWith(1)
  expect(result).not.toHaveBeenCalled()
  match.surface(1, row(210, 131, 55))
  match.present(3)
  match.surface(1, row(210, 131, 55))
  expect(result).not.toHaveBeenCalled()
  match.surface(3, row(210, 131, 55))
  match.present(4)
  expect(result).toHaveBeenCalledExactlyOnceWith('bt709-srgb')
  expect(probe).toHaveBeenCalledTimes(2)
  expect(match.waiting()).toBe(false)
})

it('can measure the transfer when scaling on a 2D canvas obscures the matrix', () => {
  const sample = swatchOf(1, input(8), 8)!
  const mixed = row(197, 116, 52)
  for (let i = 0; i < sample.codes.length; i += 8) mixed.set([204, 120, 48], sample.codes[i]! * 4)
  vi.stubGlobal('OffscreenCanvas', function () {
    return { getContext: () => ({ drawImage: vi.fn(), getImageData: () => ({ data: mixed }) }) }
  })
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result, () => true)
  for (const time of [1, 2, 3]) {
    match.add({ ...sample, time })
    match.present(time)
    match.surface(time, time === 1 ? undefined : row(210, 131, 55))
  }
  expect(result).toHaveBeenCalledExactlyOnceWith('bt709-srgb')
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

it('keeps the samples for an in-buffer seek while the player is paused', () => {
  const sample = swatchOf(0, input(8), 8)!
  const read = vi.fn(() => ({ data: row(210, 131, 55) }))
  vi.stubGlobal('OffscreenCanvas', function () {
    return { getContext: () => ({ drawImage: vi.fn(), getImageData: read }) }
  })
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result)
  for (let i = 0; i < 300; i++) match.add({ ...sample, time: 0.125 + 0.375 * i })
  match.present(0.125)
  expect(read).not.toHaveBeenCalled()
  match.present(23.375)
  match.present(23.75)
  expect(read).toHaveBeenCalledTimes(2)
  expect(result).toHaveBeenCalledExactlyOnceWith('bt709-srgb')
})

it.for(['bt709', 'bt601'] as const)('keeps the original %s matrix when the video surface cannot be read', (matrix) => {
  vi.stubGlobal('OffscreenCanvas', function () { throw new Error('unavailable') })
  const result = vi.fn()
  const match = matchVideo({} as HTMLVideoElement, result, undefined, matrix)
  match.add(swatchOf(1, input(8), 8)!)
  expect(() => match.present(1)).not.toThrow()
  expect(result).toHaveBeenCalledExactlyOnceWith(matrix)
  expect(match.waiting()).toBe(false)
})

const surface = () => {
  vi.stubGlobal('GPUTextureUsage', { COPY_DST: 2, COPY_SRC: 1, RENDER_ATTACHMENT: 16 })
  vi.stubGlobal('GPUBufferUsage', { COPY_DST: 8, MAP_READ: 1 })
  vi.stubGlobal('GPUMapMode', { READ: 1 })
  const frame = { displayWidth: 1920, displayHeight: 1080, close: vi.fn() }
  const texture = { destroy: vi.fn() }
  const bytes = new Uint8Array(36 * 1920 * 4)
  const buffer = { destroy: vi.fn(), mapAsync: vi.fn(async () => {}), getMappedRange: () => bytes.buffer }
  const encoder = { copyTextureToBuffer: vi.fn(), finish: vi.fn() }
  const device = {
    pushErrorScope: vi.fn(), popErrorScope: vi.fn(async (): Promise<GPUError | null> => null),
    createTexture: () => texture, createBuffer: vi.fn(() => buffer), createCommandEncoder: () => encoder,
    queue: { copyExternalImageToTexture: vi.fn(), submit: vi.fn(), onSubmittedWorkDone: async () => {} },
  }
  const read = () => surfaceGrid(device as unknown as GPUDevice, frame as unknown as VideoFrame)
  return { frame, texture, bytes, buffer, encoder, device, read }
}

it('reads only the 36 grid rows and samples the same pixel centres as the source swatch', async () => {
  const s = surface()
  const expected = new Uint8ClampedArray(36 * 64 * 4)
  for (let y = 0; y < 36; y++) for (let x = 0; x < 64; x++) {
    const colour = [x, y, 32, 255]
    s.bytes.set(colour, 4 * (y * 1920 + 30 * x + 15))
    expected.set(colour, 4 * (y * 64 + x))
  }
  const copies = vi.spyOn(Uint8ClampedArray.prototype, 'set')
  const result = await s.read()
  const copied = copies.mock.calls.length
  copies.mockRestore()
  expect(result).toEqual(expected)
  expect(copied).toBe(0)
  expect(s.device.createBuffer).toHaveBeenCalledWith({ size: 36 * 1920 * 4, usage: 9 })
  expect(s.encoder.copyTextureToBuffer).toHaveBeenCalledTimes(36)
  for (let i = 0; i < 36; i++) {
    expect(s.encoder.copyTextureToBuffer.mock.calls[i]).toEqual([
      { texture: s.texture, origin: [0, 30 * i + 15] }, { buffer: s.buffer, offset: 1920 * 4 * i }, [1920, 1],
    ])
  }
  for (const release of [s.frame.close, s.texture.destroy, s.buffer.destroy]) expect(release).toHaveBeenCalledOnce()
})

it('reads a non-aligned surface at its own dimensions', async () => {
  const s = surface()
  s.frame.displayWidth = 854
  s.frame.displayHeight = 478
  const stride = 854 * 4
  s.bytes.set([1, 2, 3, 255], 35 * stride + Math.floor(63.5 * 854 / 64) * 4)
  expect((await s.read())?.slice(-4)).toEqual(Uint8ClampedArray.of(1, 2, 3, 255))
  expect(s.encoder.copyTextureToBuffer.mock.calls.at(-1)).toEqual([
    { texture: s.texture, origin: [0, Math.floor(35.5 * 478 / 36)] }, { buffer: s.buffer, offset: 35 * stride }, [854, 1],
  ])
})

it('releases video and temporary GPU storage on a refused, failed or stalled read', async () => {
  vi.useFakeTimers()
  try {
    for (const reason of ['copy', 'validation', 'map', 'timeout']) {
      const s = surface()
      if (reason === 'copy') s.device.queue.copyExternalImageToTexture.mockImplementation(() => { throw new Error('unsupported') })
      if (reason === 'validation') s.device.popErrorScope.mockResolvedValue({ message: 'invalid' })
      if (reason === 'map') s.buffer.mapAsync.mockRejectedValue(new Error('retired'))
      // Destroying a buffer ends the wait for it, by the standard.
      if (reason === 'timeout') s.buffer.mapAsync.mockReturnValue(new Promise((_, reject) => { s.buffer.destroy.mockImplementation(() => reject(new Error('destroyed'))) }))
      let settled = false
      const pending = s.read().finally(() => { settled = true })
      await vi.advanceTimersByTimeAsync(600)
      expect(settled).toBe(true)
      expect(await pending).toBeUndefined()
      expect(s.device.popErrorScope).toHaveBeenCalledOnce()
      expect(s.frame.close).toHaveBeenCalledOnce()
      expect(s.texture.destroy).toHaveBeenCalledOnce()
      expect(s.buffer.destroy).toHaveBeenCalledTimes(Number(reason !== 'copy'))
      expect(vi.getTimerCount()).toBe(0)
    }
  } finally {
    vi.useRealTimers()
  }
})

it('samples the same 90 pairs of chroma rows in one read of each surface', () => {
  const video = {} as HTMLVideoElement, image = {} as ImageBitmap
  const data = new Uint8ClampedArray(320 * 540 * 4)
  const drawImage = vi.fn()
  vi.stubGlobal('OffscreenCanvas', function () {
    return { getContext: () => ({ drawImage, getImageData: () => ({ data }) }) }
  })
  // Only the historical sample centres have opaque pixels. Removing any one must fail the check.
  const centres = Array.from({ length: 90 }, (_, y) => y < 45 ? 7 + 12 * y : 545 + 12 * (y - 45))
  for (const centre of centres) {
    const start = 320 * ((centre - 1) / 2) * 4
    for (let i = start; i < start + 320 * 4; i += 4) data.set([i % 8 ? 40 : 150, 80, 75, 255], i)
  }
  expect(sameDrawing(video, image)).toBe(true)
  expect(drawImage.mock.calls).toEqual([[image, 160, 0, 160, 540], [video, 0, 0, 160, 540]])
  for (const centre of centres) {
    const alpha = 320 * ((centre - 1) / 2) * 4 + 3
    data[alpha] = 0
    expect(sameDrawing(video, image)).toBe(false)
    data[alpha] = 255
  }
})

it('confirms opaque drawings with small rounding differences but rejects widespread or local changes', () => {
  const a = {} as HTMLVideoElement, b = {} as ImageBitmap
  const data = new Uint8ClampedArray(320 * 540 * 4)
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
  fill(3)
  expect(sameDrawing(a, b)).toBe(false)
  fill(0)
  const first = 3 * 320 * 4
  data[first + 3] = 0
  expect(sameDrawing(a, b)).toBe(false)
  fill(0)
  for (let i = 0; i < 14; i++) data[first + i * 4] = 120
  expect(sameDrawing(a, b)).toBe(true)
  data[first + 14 * 4] = 120
  expect(sameDrawing(a, b)).toBe(false)
})
