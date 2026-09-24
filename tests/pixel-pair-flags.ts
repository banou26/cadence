import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { CHANGED, INK_HERE, INK_THERE, OCCLUDED, OTHER_LAYER, measurePairChange } from '../src/pixel-change.ts'
import { pixelFrame } from '../src/pixel-frame.ts'

// Usage: node --import tsx tests/pixel-pair-flags.ts <shot> <pair> <camera.json> <out.png>
// Forward flags of one pair over the dimmed frame: red ink here, green ink there, yellow other change,
// blue another rigid layer, magenta occlusion band.
await initOpenCV()
const [shot, pairText, cameraFile, out] = process.argv.slice(2), pair = Number(pairText)
const camera = JSON.parse(await readFile(cameraFile, 'utf8')), paths = await discoverFrames(`work/shots/${shot}`)
const a = pixelFrame(await readFrame(paths[pair])), b = pixelFrame(await readFrame(paths[pair + 1]))
const [primary, ...others] = camera.motions[pair]
const change = measurePairChange(a, b, primary, { otherMotions: others })
const counts: Record<string, number> = { changed: 0, other: 0, occluded: 0, inkHere: 0, inkThere: 0 }
const image = new Uint8Array(a.width * a.height * 3)
for (let p = 0; p < a.width * a.height; p++) {
  const f = change.flags[p]
  const color = f & CHANGED ? f & INK_HERE ? [60, 60, 255] : f & INK_THERE ? [60, 255, 60] : [40, 220, 240] : f & OCCLUDED ? [255, 60, 255] : f & OTHER_LAYER ? [255, 120, 40] : [a.data[p * 3] * .35, a.data[p * 3 + 1] * .35, a.data[p * 3 + 2] * .35]
  image.set(color, p * 3)
  counts.changed += Number(!!(f & CHANGED)); counts.other += Number(!!(f & OTHER_LAYER)); counts.occluded += Number(!!(f & OCCLUDED))
  counts.inkHere += Number(!!(f & INK_HERE)); counts.inkThere += Number(!!(f & INK_THERE))
}
console.log(JSON.stringify({ pair, primary: [primary.dx, primary.dy], others: others.map((m: { dx: number; dy: number }) => [m.dx, m.dy]), noise: change.noise, ...counts }))
await writePreview(out, a.width, a.height, image)
