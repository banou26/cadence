// Usage: node --import tsx tests/reference/street-audit.ts <masks dir> [frames: tested | all | t,t,...]
// What the interpolation test cannot see in a street-busy candidate's masks (f<t>.mask.bin), counted per frame:
// - holes: unmasked 4-connected pieces that do not touch the frame's edge and have under 20,000 px, and those of their
//   pixels brighter than luma 90 (mostly pale fur left on the plate; holes also hold true framed background and snow, so
//   this is indicative only). A flat hole is predicted the same held or slid, so the test is blind to it.
// - ends: masked pixels in the sky rows 20 to 250 of the outer 64 px columns where the atlas ends (left on frames 0 to 5,
//   right on frames 94 to 99), which only a few frames see.
// - top: masked pixels in the frame's top 3 rows.
// Default frames: the interpolation test's (t - 1 of every held pair) for holes, 0 to 5 and 94 to 99 for ends.
import { existsSync, readFileSync } from 'node:fs'
import { initOpenCV } from '@banou/opencv-wasm'
import { HELD_PAIRS, H, N, W, lumaOf, readBgr } from './street-common.ts'

await initOpenCV()
const [dir, which = 'tested'] = process.argv.slice(2)
const frames = which === 'tested' ? HELD_PAIRS.map(t => t - 1) : which === 'all' ? Array.from({ length: 100 }, (_, t) => t) : which.split(',').map(Number)
const read = (t: number) => new Uint8Array(readFileSync(`${dir}/f${t}.mask.bin`))
let holes = 0, bright = 0
for (const t of frames) {
  const mask = read(t), l = lumaOf(readBgr(t)), seen = new Uint8Array(N)
  for (let s = 0; s < N; s++) {
    if (mask[s] || seen[s]) continue
    const piece = [s]
    let edge = false
    seen[s] = 1
    for (let i = 0; i < piece.length && piece.length < 20000; i++) {
      const p = piece[i], x = p % W, y = p / W | 0
      if (x === 0 || y === 0 || x === W - 1 || y === H - 1) edge = true
      for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) if (q >= 0 && q < N && !mask[q] && !seen[q]) { seen[q] = 1; piece.push(q) }
    }
    if (edge || piece.length >= 20000) {
      // finish marking the piece so its other pixels are not started again
      for (let i = 0; i < piece.length; i++) {
        const p = piece[i], x = p % W
        for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, p - W, p + W]) if (q >= 0 && q < N && !mask[q] && !seen[q]) { seen[q] = 1; piece.push(q) }
      }
      continue
    }
    holes += piece.length
    for (const p of piece) if (l[p] > 90) bright++
  }
}
let ends = 0, top = 0
const endFrames = which === 'tested' ? [0, 1, 2, 3, 4, 5, 94, 95, 96, 97, 98, 99] : frames
for (const t of endFrames) {
  if (!existsSync(`${dir}/f${t}.mask.bin`)) continue
  const mask = read(t)
  for (let y = 20; y <= 250; y++) for (let x = 0; x < 64; x++) ends += t <= 5 ? mask[y * W + x] : t >= 94 ? mask[y * W + W - 1 - x] : 0
}
for (const t of frames) { const mask = read(t); for (let p = 0; p < 3 * W; p++) top += mask[p] }
console.log(`${dir}: holes ${holes} px (${bright} brighter than luma 90) over ${frames.length} frames; sky at the atlas ends masked ${ends} px over ${endFrames.length} frames; top 3 rows masked ${top} px`)
