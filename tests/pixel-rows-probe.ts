import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'
// Usage: node --import tsx tests/pixel-rows-probe.ts <shot> <frame> <gap>
// Per band of rows, the horizontal shift from one frame to another that best matches it, and how well: a
// rigid plane moves every row alike, a ground seen in perspective moves its rows at different speeds.
await initOpenCV()
const [shot = 'long-pan', frameText = '80', gapText = '4', x0Text = '200', x1Text = ''] = process.argv.slice(2), t = Number(frameText), gap = Number(gapText)
const paths = await discoverFrames(`work/shots/${shot}`)
const a = pixelFrame(await readFrame(paths[t])), b = pixelFrame(await readFrame(paths[t + gap])), la = pixelLuma(a), lb = pixelLuma(b), { width, height } = a
for (let y0 = 0; y0 + 60 <= height; y0 += 60) {
  const scores: [number, number][] = []
  for (let s = -140; s <= 20; s++) if (Number(x0Text) + s >= 0) {
    let sum = 0, n = 0
    for (let y = y0; y < y0 + 60; y += 2) for (let x = Number(x0Text); x < (x1Text ? Number(x1Text) : width - 200); x += 2) { sum += Math.abs(la[y * width + x] - lb[y * width + x + s]); n++ }
    scores.push([s, sum / n])
  }
  scores.sort((p, q) => p[1] - q[1])
  console.log(`rows ${y0}-${y0 + 59}: best ${scores.slice(0, 3).map(([s, e]) => `${(s / gap).toFixed(2)} px/frame (${e.toFixed(1)})`).join(', ')}`)
}
