import type { Swatch } from './messages.ts'

const width = 64, height = 36
const minimum = 12
const step = 30

/** Up to 128 flat, non-neutral samples from the decoded picture. The grid matches nearest sampling of
 * the 1080p video into a 64 by 36 canvas. Each entry is a pixel index and the original Y, Cb and Cr. */
export const swatchOf = (time: number, bytes: Uint8Array, depth: 8 | 10): Swatch | undefined => {
  const scale = depth === 10 ? 4 : 1
  const data = depth === 10 ? new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2) : bytes
  const out: number[] = []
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
    if (Math.abs(b - 128 * scale) + Math.abs(c - 128 * scale) < 18 * scale) continue
    if (!flat(at, 1920, a) || !flat(u, 960, b) || !flat(v, 960, c)) continue
    out.push(pixel, a, b, c)
  }
  if (out.length < 4 * minimum) return
  return { type: 'swatch', time, depth, width, height, codes: Uint16Array.from(out) }
}
