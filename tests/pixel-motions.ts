import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { candidateMotions } from '../src/pixel-camera.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'

// Usage: node --import tsx tests/pixel-motions.ts <shot> <pair,pair,...>
await initOpenCV()
const [shot = 'street-busy', list = '10,40,70'] = process.argv.slice(2)
const paths = await discoverFrames(`work/shots/${shot}`)
for (const pair of list.split(',').map(Number)) {
  const a = pixelFrame(await readFrame(paths[pair])), b = pixelFrame(await readFrame(paths[pair + 1]))
  const started = performance.now(), found = candidateMotions(pixelLuma(a), pixelLuma(b), a.width, a.height)
  console.log(pair, `${(performance.now() - started).toFixed(0)} ms`, found.map(m => `${m.dx.toFixed(3)}, ${m.dy.toFixed(3)} (${m.blocks} blocks, residual ${m.residual.toFixed(2)})`).join(' | '))
}
