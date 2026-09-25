import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'
// Usage: node --import tsx tests/pixel-range-probe.ts <shot>...  luma percentiles over every 8th frame.
await initOpenCV()
for (const shot of process.argv.slice(2)) {
  const paths = await discoverFrames(`work/shots/${shot}`), histogram = new Float64Array(256)
  for (let t = 0; t < paths.length; t += 8) for (const v of pixelLuma(pixelFrame(await readFrame(paths[t])))) histogram[Math.max(0, Math.min(255, Math.round(v)))]++
  const total = histogram.reduce((a, b) => a + b, 0), at = (q: number) => { let s = 0; for (let v = 0; v < 256; v++) { s += histogram[v]; if (s >= q * total) return v } return 255 }
  console.log(shot, [.01, .05, .5, .95, .99].map(q => `${q * 100}%: ${at(q)}`).join(', '))
}
