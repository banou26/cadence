import type { Swatch } from './messages.ts'

import { mapAsync } from '@banou/ponyfill/webgpu'
import { i420Layout, REFERENCE, type Size } from '../source/size.ts'

const width = 64, height = 36
const minimum = 12
const centre = (index: number, samples: number, pixels: number) => Math.floor((index + 0.5) * pixels / samples)

/** Up to 128 flat colour samples or, if there are too few, a range of grey levels.
 * Each entry is the pixel index in a 64 by 36 nearest-sampled image and the original Y, Cb and Cr. */
export const swatchOf = (time: number, bytes: Uint8Array, depth: 8 | 10, size: Size = REFERENCE): Swatch | undefined => {
  const { width: w, height: h } = size
  const planes = i420Layout(size, depth)
  if (bytes.length !== planes.bytes) return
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
    const x = centre(pixel % width, width, w), y = centre(Math.floor(pixel / width), height, h)
    const cx = x >> 1, cy = y >> 1
    if (!cx || !cy || cx + 1 >= planes.stride || cy + 1 >= planes.rows) continue
    const at = y * w + x
    const offset = cy * planes.stride + cx
    const u = planes.u + offset, v = planes.v + offset
    const a = data[at]!, b = data[u]!, c = data[v]!
    const chroma = Math.abs(b - 128 * scale) + Math.abs(c - 128 * scale)
    const neutral = chroma <= 2 * scale
    if (neutral ? grey.length >= 128 * 4 || a < 40 * scale || a > 200 * scale : chroma < 18 * scale) continue
    if (!flat(at, w, a) || !flat(u, planes.stride, b) || !flat(v, planes.stride, c)) continue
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
    const { displayWidth: w, displayHeight: h } = frame
    if (!device || !w || !h || w * h > 8192 * 4320) return
    const stride = w * 4
    let valid: Promise<boolean>
    device.pushErrorScope('validation')
    try {
      texture = device.createTexture({
        size: [w, h], format: 'rgba8unorm',
        usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
      })
      device.queue.copyExternalImageToTexture({ source: frame }, { texture }, [w, h])
      buffer = device.createBuffer({ size: stride * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
      const encoder = device.createCommandEncoder()
      for (let y = 0; y < height; y++) {
        encoder.copyTextureToBuffer({ texture, origin: [0, centre(y, height, h)] }, { buffer, offset: y * stride }, [w, 1])
      }
      device.queue.submit([encoder.finish()])
    } finally {
      valid = device.popErrorScope().then((error) => !error, () => false)
    }
    const read = mapAsync(buffer, device.queue, GPUMapMode.READ)
    const limit = new Promise<false>((resolve) => { timer = setTimeout(() => resolve(false), 500) })
    if (!await Promise.race([Promise.all([valid, read]).then(([ok]) => ok), limit])) return
    const rows = new Uint8Array(buffer.getMappedRange())
    const grid = new Uint8ClampedArray(width * height * 4)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const at = y * stride + centre(x, width, w) * 4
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
