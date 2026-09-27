// Usage: node --import tsx tests/reference/street-cache.ts
// Decodes street-busy's 16-bit PNGs once into work/reference/street-busy/cache/: f<t>.bgr16 (raw BGR, 16 bits a
// channel, as decoded) and f<t>.rgba (8 bits, rounded, for the segmenter and pictures). Every street- script reads these.
import { fileURLToPath } from 'node:url'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../../src/io.ts'

const root = fileURLToPath(new URL('../..', import.meta.url)), out = `${root}work/reference/street-busy/cache`
mkdirSync(out, { recursive: true })
await initOpenCV()
const paths = await discoverFrames(`${root}work/shots/street-busy`)
for (let t = 0; t < paths.length; t++) {
  if (existsSync(`${out}/f${t}.rgba`)) continue
  const frame = await readFrame(paths[t])
  if (!(frame.data instanceof Uint16Array) || frame.data.length !== frame.width * frame.height * 3) throw new Error(`f${t} is not 16-bit BGR`)
  const n = frame.width * frame.height, rgba = new Uint8Array(n * 4)
  for (let p = 0; p < n; p++) {
    rgba[p * 4] = Math.round(frame.data[p * 3 + 2] / 257)
    rgba[p * 4 + 1] = Math.round(frame.data[p * 3 + 1] / 257)
    rgba[p * 4 + 2] = Math.round(frame.data[p * 3] / 257)
    rgba[p * 4 + 3] = 255
  }
  writeFileSync(`${out}/f${t}.bgr16`, new Uint8Array(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength))
  writeFileSync(`${out}/f${t}.rgba`, rgba)
  if (t % 10 === 0) console.log(`f${t} ${frame.width}x${frame.height}`)
}
console.log(`${paths.length} frames cached in ${out}`)
