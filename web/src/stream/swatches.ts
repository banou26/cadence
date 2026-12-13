import type { Swatch } from './messages.ts'

import { gpuWait } from '../completion.ts'
import { H, W } from '../host.ts'

const width = 64, height = 36
const minimum = 12
const step = 30

/** Up to 128 flat colour samples or, if there are too few, a range of grey levels.
 * Each entry is the pixel index in a 64 by 36 nearest-sampled image and the original Y, Cb and Cr. */
export const swatchOf = (time: number, bytes: Uint8Array, depth: 8 | 10): Swatch | undefined => {
  const scale = depth === 10 ? 4 : 1
  const data = depth === 10 ? new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2) : bytes
  const out: number[] = [], grey: number[] = []
  let low = Infinity, high = -Infinity
  const flat = (at: number, stride: number, value: number) => {
    for (const d of [-1, 1, -stride, stride]) if (Math.abs(data[at + d]! - value) > 3 * scale) return false
    return true
  }
  // 137 is coprime to the grid size, spreading early choices over the whole picture.
  for (let i = 0; i < width * height && out.length < 128 * 4; i++) {
    const pixel = (i * 137) % (width * height)
    const x = pixel % width * step + 15, y = Math.floor(pixel / width) * step + 15
    const at = y * 1920 + x
    const u = 1920 * 1080 + (y >> 1) * 960 + (x >> 1)
    const v = u + 960 * 540
    const a = data[at]!, b = data[u]!, c = data[v]!
    const chroma = Math.abs(b - 128 * scale) + Math.abs(c - 128 * scale)
    const neutral = chroma <= 2 * scale
    if (neutral ? grey.length >= 128 * 4 || a < 40 * scale || a > 200 * scale : chroma < 18 * scale) continue
    if (!flat(at, 1920, a) || !flat(u, 960, b) || !flat(v, 960, c)) continue
    if (neutral) {
      grey.push(pixel, a, b, c)
      low = Math.min(low, a)
      high = Math.max(high, a)
    } else out.push(pixel, a, b, c)
  }
  if (out.length < 4 * minimum) {
    if (grey.length < 4 * minimum || high - low < 24 * scale) return
    return { type: 'swatch', time, depth, width, height, codes: Uint16Array.from(grey), neutral: true }
  }
  return { type: 'swatch', time, depth, width, height, codes: Uint16Array.from(out) }
}

/** Read the swatch grid from a GPU copy of the presented video. This optional check
 * consumes the frame even if the scan device has retired. */
export const surfaceGrid = async (device: GPUDevice | undefined, frame: VideoFrame) => {
  let texture: GPUTexture | undefined
  let buffer: GPUBuffer | undefined
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    if (!device || frame.displayWidth !== W || frame.displayHeight !== H) return
    const stride = W * 4
    let valid: Promise<boolean>
    device.pushErrorScope('validation')
    try {
      texture = device.createTexture({
        size: [W, H], format: 'rgba8unorm',
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
      })
      device.queue.copyExternalImageToTexture({ source: frame }, { texture }, [W, H])
      buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      const encoder = device.createCommandEncoder()
      for (let y = 0; y < height; y++) {
        encoder.copyTextureToBuffer({ texture, origin: [0, y * step + 15] }, { buffer, offset: y * stride }, [W, 1])
      }
      device.queue.submit([encoder.finish()])
    } finally {
      valid = device.popErrorScope().then((error) => !error, () => false)
    }
    const read = gpuWait(device, buffer.mapAsync(GPUMapMode.READ))
    const limit = new Promise<false>((resolve) => { timer = setTimeout(() => resolve(false), 500) })
    if (!await Promise.race([Promise.all([valid, read]).then(([ok]) => ok), limit])) return
    const rows = new Uint8Array(buffer.getMappedRange())
    const grid = new Uint8ClampedArray(width * height * 4)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const at = y * stride + (x * step + 15) * 4
      grid.set(rows.subarray(at, at + 4), (y * width + x) * 4)
    }
    return grid
  } catch {
    return
  } finally {
    clearTimeout(timer)
    frame.close()
    buffer?.destroy()
    texture?.destroy()
  }
}
