import { initOpenCV } from '@banou/opencv-wasm'
import { readFile } from 'node:fs/promises'
import { discoverFrames, readFrame } from '../src/io.ts'
import { measurePairChange } from '../src/pixel-change.ts'
import { pixelFrame } from '../src/pixel-frame.ts'

// Usage: node --import tsx tests/pixel-change-timing.ts <shot> <camera.json> <pair,...>: time one direction of the change test.
await initOpenCV()
const [shot, cameraFile, list] = process.argv.slice(2), camera = JSON.parse(await readFile(cameraFile, 'utf8')), paths = await discoverFrames(`work/shots/${shot}`)
for (const pair of list.split(',').map(Number)) {
  const a = pixelFrame(await readFrame(paths[pair])), b = pixelFrame(await readFrame(paths[pair + 1])), [primary, ...others] = camera.motions[pair]
  const started = performance.now(), change = measurePairChange(a, b, primary, { otherMotions: others })
  console.log(pair, `${(performance.now() - started).toFixed(0)} ms`, change.changed)
}
