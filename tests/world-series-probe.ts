import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, pixelLuma } from '../src/pixel-frame.ts'
// Usage: node --import tsx tests/world-series-probe.ts <shot> <camera.json> <frame> <step> <x,y>...
// For points given in one frame's pixels, the luma at the same world point in every `step`-th frame of the shot
// (nearest pixel under the camera path): scenery that holds still keeps its value except when something covers it.
await initOpenCV()
const [shot, cameraFile, frameText, stepText, ...points] = process.argv.slice(2), at = Number(frameText), step = Number(stepText)
const camera = JSON.parse(await readFile(cameraFile, 'utf8')), paths = await discoverFrames(`work/shots/${shot}`)
const lumas: Float32Array[] = [], shown: number[] = []
for (let t = 0; t < paths.length; t += step) { lumas.push(pixelLuma(pixelFrame(await readFrame(paths[t])))); shown.push(t) }
const { width, height } = camera
for (const point of points) {
  const [x, y] = point.split(',').map(Number), u = x - camera.positions[at].dx, v = y - camera.positions[at].dy
  const series = shown.map((t, k) => {
    const fx = Math.round(u + camera.positions[t].dx), fy = Math.round(v + camera.positions[t].dy)
    return fx < 0 || fy < 0 || fx >= width || fy >= height ? '  .' : lumas[k][fy * width + fx].toFixed(0).padStart(3)
  })
  console.log(`${point.padEnd(9)} ${series.join(' ')}`)
}
console.log(`frames    ${shown.map(t => String(t).padStart(3)).join(' ')}`)
