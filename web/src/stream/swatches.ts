import type { Swatch } from './messages.ts'

import { mapAsync } from '@banou/ponyfill/webgpu'
import { i420Layout, REFERENCE, type Size } from '../source/size.ts'

const width = 64, height = 36
const minimum = 12, capacity = 128 * 4
const centre = (index: number, samples: number, pixels: number) => Math.floor((index + 0.5) * pixels / samples)

// Only sample addresses are shared. The three planes use the same indices at both bit depths.
const sampleGrid = (w: number, h: number, planes: ReturnType<typeof i420Layout>) => {
  const indices = new Uint32Array(width * height * 4)
  let n = 0
  // 137 is coprime to the grid size, spreading early choices over the whole picture.
  for (let i = 0; i < width * height; i++) {
    const pixel = (i * 137) % (width * height)
    const x = centre(pixel % width, width, w), y = centre(Math.floor(pixel / width), height, h)
    const cx = x >> 1, cy = y >> 1
    if (!cx || !cy || cx + 1 >= planes.stride || cy + 1 >= planes.rows) continue
    const offset = cy * planes.stride + cx
    indices[n++] = pixel
    indices[n++] = y * w + x
    indices[n++] = planes.u + offset
    indices[n++] = planes.v + offset
  }
  return { w, h, indices: indices.subarray(0, n) }
}
let last: ReturnType<typeof sampleGrid> | undefined

/** Up to 128 flat colour samples or, if there are too few, a range of grey levels.
 * Each entry is the pixel index in a 64 by 36 nearest-sampled image and the original Y, Cb and Cr. */
export const swatchOf = (time: number, bytes: Uint8Array, depth: 8 | 10, size: Size = REFERENCE): Swatch | undefined => {
  const { width: w, height: h } = size
  const planes = i420Layout(size, depth)
  if (bytes.length !== planes.bytes) return
  const scale = depth === 10 ? 4 : 1
  const data = depth === 10 ? new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2) : bytes
  const colour = new Uint16Array(capacity), grey = new Uint16Array(capacity)
  let used = 0, shades = 0, low = Infinity, high = -Infinity
  const tolerance = 3 * scale
  const flat = (at: number, stride: number, value: number) =>
    Math.abs(data[at - 1]! - value) <= tolerance && Math.abs(data[at + 1]! - value) <= tolerance &&
    Math.abs(data[at - stride]! - value) <= tolerance && Math.abs(data[at + stride]! - value) <= tolerance
  if (last?.w !== w || last.h !== h) last = sampleGrid(w, h, planes)
  const points = last.indices
  for (let i = 0; i < points.length && used < capacity; i += 4) {
    const pixel = points[i]!, at = points[i + 1]!, u = points[i + 2]!, v = points[i + 3]!
    const a = data[at]!, b = data[u]!, c = data[v]!
    const chroma = Math.abs(b - 128 * scale) + Math.abs(c - 128 * scale)
    const neutral = chroma <= 2 * scale
    if (neutral ? shades >= capacity || a < 40 * scale || a > 200 * scale : chroma < 18 * scale) continue
    if (!flat(at, w, a) || !flat(u, planes.stride, b) || !flat(v, planes.stride, c)) continue
    const dst = neutral ? grey : colour
    const start = neutral ? shades : used
    dst[start] = pixel
    dst[start + 1] = a
    dst[start + 2] = b
    dst[start + 3] = c
    if (neutral) {
      shades += 4
      low = Math.min(low, a)
      high = Math.max(high, a)
    } else used += 4
  }
  if (used < 4 * minimum) {
    if (shades < 4 * minimum || high - low < 24 * scale) return
    return { type: 'swatch', time, depth, width, height, codes: shades === capacity ? grey : grey.slice(0, shades), neutral: true }
  }
  return { type: 'swatch', time, depth, width, height, codes: used === capacity ? colour : colour.slice(0, used) }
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
    const rows = new Uint32Array(buffer.getMappedRange())
    const grid = new Uint32Array(width * height)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      grid[y * width + x] = rows[y * w + centre(x, width, w)]!
    }
    return new Uint8ClampedArray(grid.buffer)
  } catch {
    return
  } finally {
    clearTimeout(timer)
    frame.close()
    buffer?.destroy()
    texture?.destroy()
  }
}
