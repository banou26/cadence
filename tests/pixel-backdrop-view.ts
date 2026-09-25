import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { sceneSilhouettes, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates } from '../src/pixel-refine.ts'
import { renderScene, type RigidLayer } from '../src/pixel-rigid.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-backdrop-view.ts <shot> <camera-cache.json> <dump directory> <out prefix> <frame>...
// Rebuilds the scene's plates from a variants dump (tests/pixel-layers-variants.ts) and, per frame, writes the source, the
// scene with the silhouettes tinted, and the error: outside them red over 20 codes, yellow 6 to 20; inside them blue where
// the scene explains the pixel within 6 codes (what a carve could take). Counts per band of rows. FIRST=1 uses the
// silhouettes straight from the dumped evidence, before any carve, which is what the first carve starts from; with
// OTHERS=0 they skip the rule that gives a pixel other rigid layers explain on both sides to those layers. MEDIAN=0 trims
// the backdrop's plate around each pixel's mean instead of its median.
await initOpenCV()
const [shot, cameraFile, dump, out, ...frameTexts] = process.argv.slice(2)
const paths = await discoverFrames(`work/shots/${shot}`), frames: PixelFrame[] = []
for (const path of paths) frames.push(pixelFrame(await readFrame(path)))
const { width, height } = frames[0], size = width * height, packedSize = Math.ceil(size / 8)
const source: PixelFrameSource = { count: frames.length, width, height, frame: async index => frames[index] }
const camera: MeasuredCamera = JSON.parse(await readFile(cameraFile, 'utf8'))
const bytes = await readFile(`${dump}/silhouettes.bin`)
const dumped: SceneSilhouettes = { width, height, options: {}, frames: frames.map((_, t) => {
  const packed = new Uint8Array(bytes.buffer, bytes.byteOffset + t * packedSize, packedSize)
  return { packed, area: unpackMask(packed, size).reduce((s, v) => s + v, 0), components: [] }
}) }
const described = JSON.parse(await readFile(`${dump}/rigid.json`, 'utf8'))
const layers: RigidLayer[] = []
for (const [k, d] of described.entries()) {
  const raw = await readFile(`${dump}/rigid-${k}.bin`), n = d.atlas.width * d.atlas.height
  layers.push({ ...d, measured: 0, camera: d.camera || undefined, backdrop: d.backdrop || undefined, cover: new Uint8Array(raw.subarray(0, n)), decided: new Uint8Array(raw.subarray(n, 2 * n)) })
}
const evidence = await loadEvidence(dump, camera)
const own = process.env.OTHERS === '0' ? { ...evidence, others: [], othersBackward: [] } : evidence
const silhouettes = process.env.FIRST === '1' ? await sceneSilhouettes(own, { source }) : dumped
const built = await buildScenePlates(source, camera, silhouettes, layers, { evidence, backdropMedian: process.env.MEDIAN !== '0' })
const bands = 6
for (const t of frameTexts.map(Number)) {
  const mask = unpackMask(silhouettes.frames[t].packed, size), rendered = renderScene(built.plate, camera, built.layers, t), v = frames[t].data
  const image = new Uint8Array(width * 3 * height * 3), missed = new Array(bands).fill(0), signed = new Array(bands).fill(0), explained = new Array(bands).fill(0)
  for (let p = 0; p < size; p++) {
    const q = p * 3, y = Math.floor(p / width), x = p % width, row = y * width * 3
    const r = Math.max(Math.abs(v[q] - rendered.data[q]), Math.abs(v[q + 1] - rendered.data[q + 1]), Math.abs(v[q + 2] - rendered.data[q + 2]))
    for (let c = 0; c < 3; c++) {
      image[(row + x) * 3 + c] = v[q + c]
      image[(row + width + x) * 3 + c] = mask[p] ? (c === 1 ? Math.min(255, v[q + c] * .5 + 110) : v[q + c] * .5) : rendered.known[p] ? rendered.data[q + c] : 0
    }
    const e = (row + 2 * width + x) * 3, gray = v[q + 1] * .35
    const tint = mask[p] ? (rendered.known[p] && r < 6 ? [255, 120, 0] : [gray * .4, gray * .4, gray * .4]) : !rendered.known[p] ? [0, 0, 160] : r > 20 ? [0, 0, 255] : r > 6 ? [0, 200, 255] : [gray, gray, gray]
    image.set(tint, e)
    if (mask[p] && rendered.known[p] && r < 6) explained[Math.floor(y * bands / height)]++
    if (!mask[p] && rendered.known[p] && r > 20 && x >= 8 && y >= 8 && x < width - 8 && y < height - 8) {
      const b = Math.floor(y * bands / height)
      missed[b]++
      signed[b] += Math.sign(v[q + 1] - rendered.data[q + 1])
    }
  }
  await writePreview(`${out}-${t}.png`, width * 3, height, image)
  console.log(`frame ${t}: missed per band of rows ${missed.join(' ')}, brighter minus darker ${signed.join(' ')}, explained inside ${explained.join(' ')}`)
}
