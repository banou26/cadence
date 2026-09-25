import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { createPool } from '../src/pixel-pool.ts'
import { heldPlate, indexEvents, stillFrames } from '../src/pixel-still.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-still-view.ts <shot> <dump directory> '<still options json>' <out prefix> <frame>...
// Runs carveStill on a scene driver dump (DUMP=) at the given frames and writes each with the kept silhouette
// green, the carved pixels blue (pale where only the islands took them, dark where only the span flood did),
// the rest dimmed; prints what was carved per frame and by which part.
await initOpenCV()
const [shot, dump, optionsJson = '{}', out, ...frameTexts] = process.argv.slice(2), options = JSON.parse(optionsJson)
const camera: MeasuredCamera = JSON.parse(await readFile(`${dump}/camera.json`, 'utf8')), evidence = await loadEvidence(dump, camera)
const paths = await discoverFrames(`work/shots/${shot}`), { width, height } = camera, size = width * height, packedSize = Math.ceil(size / 8)
const frames = await Promise.all(paths.map(async path => pixelFrame(await readFrame(path))))
const pool = await createPool()
await pool.setFrames(frames)
const source: PixelFrameSource = pool.source
const bytes = await readFile(`${dump}/silhouettes.bin`)
const silhouettes: SceneSilhouettes = { width, height, options: {}, frames: paths.map((_, t) => {
  const packed = new Uint8Array(bytes.buffer, bytes.byteOffset + t * packedSize, packedSize)
  return { packed, area: 0, components: [] }
}) }
let clock = performance.now()
const plate = await heldPlate(source, camera, evidence.atlas, { ...options, pool, silhouettes }), index = indexEvents(evidence)
console.log(`held plate in ${((performance.now() - clock) / 1000).toFixed(1)} s`)
await pool.close()
for (const t of frameTexts.map(Number)) {
  const carve = async (extra: object) => unpackMask((await stillFrames(source, camera, silhouettes, plate, index, { ...options, ...extra }, [t, t + 1])).frames[0].packed, size)
  clock = performance.now()
  const after = await carve({})
  const seconds = (performance.now() - clock) / 1000, noIslands = await carve({ islands: 0 }), noSpan = await carve({ span: 0 })
  const before = unpackMask(silhouettes.frames[t].packed, size), v = frames[t].data, image = new Uint8Array(size * 3)
  let inside = 0, gone = 0, islands = 0, span = 0
  for (let p = 0; p < size; p++) {
    inside += before[p]
    const cut = before[p] && !after[p], island = cut && noIslands[p], spanned = cut && noSpan[p]
    gone += Number(cut); islands += Number(island); span += Number(spanned)
    const g = v[p * 3 + 1]
    image.set(!before[p] ? [v[p * 3] * .45, g * .45, v[p * 3 + 2] * .45] : after[p] ? [v[p * 3] * .45, Math.min(255, g * .45 + 90), v[p * 3 + 2] * .45] : island ? [255, 200, 120] : spanned ? [160, 60, 0] : [255, 90 + g * .3, 0], p * 3)
  }
  await writePreview(`${out}-${t}.png`, width, height, image)
  console.log(`frame ${t}: carved ${gone} of ${inside} silhouette pixels (${(100 * gone / Math.max(1, inside)).toFixed(1)}%), only by islands ${islands}, only by the span flood ${span}, in ${seconds.toFixed(2)} s`)
}
