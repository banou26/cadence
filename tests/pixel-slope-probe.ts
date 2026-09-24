import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { CHANGED, measurePairChange } from '../src/pixel-change.ts'
import { pixelFrame } from '../src/pixel-frame.ts'

// Usage: node --import tsx tests/pixel-slope-probe.ts <shot> <camera.json> <x0,y0,x1,y1> <pair,...> <slope,...> [reach,...]
// Changed pixels inside a box for each pair and gradient slope (and reach): held pairs should empty out first.
await initOpenCV()
const [shot, cameraFile, box, pairList, slopeList, reachList = '0.5'] = process.argv.slice(2)
const [x0, y0, x1, y1] = box.split(',').map(Number), camera = JSON.parse(await readFile(cameraFile, 'utf8')), paths = await discoverFrames(`work/shots/${shot}`)
for (const pair of pairList.split(',').map(Number)) {
  const a = pixelFrame(await readFrame(paths[pair])), b = pixelFrame(await readFrame(paths[pair + 1]))
  const [primary, ...others] = camera.motions[pair], row: string[] = []
  for (const reach of reachList.split(',').map(Number)) for (const slope of slopeList.split(',').map(Number)) {
    const change = measurePairChange(a, b, primary, { otherMotions: others, gradientSlope: slope, reach })
    let inside = 0
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) inside += Number(!!(change.flags[y * a.width + x] & CHANGED))
    row.push(`reach ${reach} slope ${slope}: ${inside} in box / ${change.changed} total`)
  }
  console.log(pair, row.join(' | '))
}
