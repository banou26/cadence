import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { explainingMotions } from '../src/pixel-change.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import type { MeasuredCamera } from '../src/pixel-layers.ts'
import { rigidPaths } from '../src/pixel-rigid.ts'

// Usage: node --import tsx tests/pixel-explain-probe.ts <shot> <camera.json> <frame> <baseline> <out.png>
// Which motion explains each pixel of the frame against the frame `baseline` later: green only the first
// rigid layer, red only the camera, yellow both, dimmed source neither, blue outside either search.
await initOpenCV()
const [shot, cameraFile, frameText, baselineText, out] = process.argv.slice(2), t = Number(frameText), u = t + Number(baselineText)
const camera = JSON.parse(await readFile(cameraFile, 'utf8')) as MeasuredCamera, [layer] = rigidPaths(camera)
const paths = await discoverFrames(`work/shots/${shot}`), a = pixelFrame(await readFrame(paths[t])), b = pixelFrame(await readFrame(paths[u]))
const c = camera.positions, r = layer.path.positions
const { bits, inside, noise } = explainingMotions(a, b, [{ dx: c[u].dx - c[t].dx, dy: c[u].dy - c[t].dy }, { dx: r[u].dx - r[t].dx, dy: r[u].dy - r[t].dy }])
const image = new Uint8Array(a.width * a.height * 3), counts = [0, 0, 0, 0]
for (let p = 0; p < bits.length; p++) {
  counts[bits[p]]++
  const color = inside[p] !== 3 ? [120, 40, 0] : bits[p] === 3 ? [0, 220, 220] : bits[p] === 2 ? [0, 200, 0] : bits[p] === 1 ? [0, 0, 200] : [0, 1, 2].map(k => a.data[p * 3 + k] * .4)
  for (let k = 0; k < 3; k++) image[p * 3 + k] = color[k]
}
console.log('noise', noise.toFixed(2), 'neither, camera, layer, both', counts.join(' '))
await writePreview(out, a.width, a.height, image)
