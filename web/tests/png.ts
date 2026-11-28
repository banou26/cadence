/// <reference types="node" />
import { inflateSync } from 'node:zlib'

/** A PNG of 8 bit RGB or RGBA, not interlaced (what a page's screenshot is), as rows of R G B. */
export const png = (data: Buffer) => {
  let at = 8, width = 0, height = 0, type = 0
  const idat: Buffer[] = []
  while (at < data.length) {
    const size = data.readUInt32BE(at), name = data.toString('latin1', at + 4, at + 8)
    const body = data.subarray(at + 8, at + 8 + size)
    if (name === 'IHDR') {
      width = body.readUInt32BE(0)
      height = body.readUInt32BE(4)
      type = body[9]!
    }
    if (name === 'IDAT') idat.push(body)
    at += 12 + size
  }
  const bpp = type === 6 ? 4 : 3
  const raw = inflateSync(Buffer.concat(idat))
  const out = new Uint8Array(width * height * 3)
  let prev = new Uint8Array(width * bpp)
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (width * bpp + 1)]!
    const line = new Uint8Array(raw.subarray(y * (width * bpp + 1) + 1, (y + 1) * (width * bpp + 1)))
    for (let i = 0; i < line.length; i++) {
      const a = i >= bpp ? line[i - bpp]! : 0, b = prev[i]!, c = i >= bpp ? prev[i - bpp]! : 0
      const p = a + b - c
      const paeth = Math.abs(p - a) <= Math.abs(p - b) && Math.abs(p - a) <= Math.abs(p - c) ? a : Math.abs(p - b) <= Math.abs(p - c) ? b : c
      line[i] = (line[i]! + (filter === 1 ? a : filter === 2 ? b : filter === 3 ? (a + b) >> 1 : filter === 4 ? paeth : 0)) & 255
    }
    for (let x = 0; x < width; x++) for (let k = 0; k < 3; k++) out[(y * width + x) * 3 + k] = line[x * bpp + k]!
    prev = line
  }
  return { width, height, rgb: out }
}
