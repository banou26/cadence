// Usage: node --import tsx tests/reference/street-plateview.ts <plate name>
// Pictures of a street-busy plate at half size: its colors, the same with the points it does not know (seen clear under
// CLEAN (2) times, alpha 0 in an extracted backdrop.png) in magenta, and how many frames showed each point clear (red: none).
import { readFileSync } from 'node:fs'
import { initOpenCV } from '@banou/opencv-wasm'
import { writeRgb, pictures, streetDir } from './street-common.ts'
await initOpenCV()
const name = process.argv[2], dir = `${streetDir}/plate/${name}`, info = JSON.parse(readFileSync(`${dir}/plate.json`, 'utf8'))
const raw = readFileSync(`${dir}/plate.f32`), plate = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4), clean = readFileSync(`${dir}/clean.u8`)
const { width: w, height: h } = info.atlas, sw = w >> 1, sh = h >> 1, rgb = new Uint8Array(sw * sh * 3), rgb2 = new Uint8Array(sw * sh * 3), rgb3 = new Uint8Array(sw * sh * 3)
const minimum = Number(process.env.CLEAN ?? 2)
for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
  const q = (2 * y) * w + 2 * x, o = (y * sw + x) * 3
  for (let c = 0; c < 3; c++) rgb[o + c] = Math.max(0, Math.min(255, plate[q * 3 + 2 - c]))
  const k = clean[q]
  for (let c = 0; c < 3; c++) rgb3[o + c] = k >= minimum ? rgb[o + c] : c === 1 ? 0 : 255
  rgb2[o] = k === 0 ? 255 : 0; rgb2[o + 1] = Math.min(255, k * 4); rgb2[o + 2] = k < 2 ? 0 : 60
}
await writeRgb(`${pictures}/plate-${name}.png`, sw, sh, rgb)
await writeRgb(`${pictures}/clean-${name}.png`, sw, sh, rgb2)
await writeRgb(`${pictures}/plate-${name}-known.png`, sw, sh, rgb3)
