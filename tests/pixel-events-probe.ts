import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-events-probe.ts <shot> <camera-cache.json> <dump directory> <frame> <x,y>...
// Every change event the dumped evidence holds at each pixel (pair:flags:luma before>after) at each pixel of the frame, beside its luma over the six frames up to it.
await initOpenCV()
const [shot, cameraFile, dump, frameText, ...points] = process.argv.slice(2), frame = Number(frameText)
const camera = JSON.parse(await readFile(cameraFile, 'utf8')), evidence = await loadEvidence(dump, camera), { atlas, pairs } = evidence
const paths = await discoverFrames(`work/shots/${shot}`), lumas: Float32Array[] = [], shown = [5, 4, 3, 2, 1, 0].map(k => frame - k).filter(t => t >= 0)
for (const t of shown) lumas[t] = pixelLuma(pixelFrame(await readFrame(paths[t])))
for (const point of points) {
  const [x, y] = point.split(',').map(Number), offset = frameOffset(evidence.camera, atlas, frame), index = (y + offset.y) * atlas.width + x + offset.x
  const events: string[] = []
  for (const [k, pair] of pairs.entries()) {
    const i = pair.indices.indexOf(index)
    if (i >= 0) events.push(`${k}:f${pair.flags[i]}${pair.before ? `:${pair.before[i]}>${pair.after![i]}` : ''}`)
  }
  const w = evidence.camera.width
  console.log(`${x},${y} luma ${shown.map(t => lumas[t][y * w + x].toFixed(0)).join(' ')} events ${events.join(' ') || 'none'}`)
}
