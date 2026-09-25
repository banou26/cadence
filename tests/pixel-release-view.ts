import { readFile } from 'node:fs/promises'
import { CC_STAT_AREA, CV_8UC1, Mat, connectedComponentsWithStats, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import { layerFrames } from '../src/pixel-frames.ts'
import { unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { releaseHeldScenery } from '../src/pixel-refine.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-release-view.ts <shot> <dump directory> '<release options json>' <out prefix> <frame>...
// Replays releaseHeldScenery on a scene driver dump (DUMP=, taken just before the release) and prints, over the shot,
// the released pixels and their pieces by size, how often each world pixel is released among the frames that hold
// it, and whether the frames that show it uncovered agree with its value. Per frame it writes the source with the
// kept silhouette green and the released pixels blue where the uncovered frames agree, red where they differ,
// magenta where no frame uncovers them.
await initOpenCV()
const [shot, dump, optionsJson = '{}', out, ...frameTexts] = process.argv.slice(2)
const paths = await discoverFrames(`work/shots/${shot}`), frames: PixelFrame[] = []
for (const path of paths) frames.push(pixelFrame(await readFrame(path)))
const { width, height } = frames[0], size = width * height, packedSize = Math.ceil(size / 8)
const source: PixelFrameSource = { count: frames.length, width, height, frame: async index => frames[index] }
const camera: MeasuredCamera = JSON.parse(await readFile(`${dump}/camera.json`, 'utf8')), evidence = await loadEvidence(dump, camera)
const bytes = await readFile(`${dump}/silhouettes.bin`)
const silhouettes: SceneSilhouettes = { width, height, options: {}, frames: frames.map((_, t) => {
  const packed = new Uint8Array(bytes.buffer, bytes.byteOffset + t * packedSize, packedSize)
  return { packed, area: unpackMask(packed, size).reduce((s, v) => s + v, 0), components: [] }
}) }
const held = await releaseHeldScenery(source, evidence, silhouettes, layerFrames(evidence, silhouettes), JSON.parse(optionsJson))
const bins = [32, 64, 128, 256, 512, 1024, 4096, Infinity], pieces = new Array(bins.length).fill(0), pixels = new Array(bins.length).fill(0)
for (let t = 0; t < frames.length; t++) {
  const before = unpackMask(silhouettes.frames[t].packed, size), after = unpackMask(held.frames[t].packed, size), gone = new Uint8Array(size)
  for (let p = 0; p < size; p++) gone[p] = before[p] && !after[p] ? 255 : 0
  using mask = matFromArray(height, width, CV_8UC1, gone), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const count = connectedComponentsWithStats(mask, labels, stats, centroids, 8)
  for (let label = 1; label < count; label++) {
    const area = stats.data32S[label * stats.cols + CC_STAT_AREA], bin = bins.findIndex(b => area < b)
    pieces[bin]++; pixels[bin] += area
  }
}
// Per world pixel: frames that held it inside a silhouette, and frames that released it.
const { atlas } = evidence, inside = new Uint16Array(atlas.width * atlas.height), freed = new Uint16Array(atlas.width * atlas.height)
const worldIndex = (t: number, p: number) => { const o = frameOffset(camera, atlas, t), y = Math.floor(p / width); return (y + o.y) * atlas.width + p - y * width + o.x }
for (let t = 0; t < frames.length; t++) {
  const before = unpackMask(silhouettes.frames[t].packed, size), after = unpackMask(held.frames[t].packed, size)
  for (let p = 0; p < size; p++) if (before[p]) { const a = worldIndex(t, p); inside[a]++; if (!after[p]) freed[a]++ }
}
// And what it shows outside every silhouette: scenery a drawing uncovers at another time shows its value again.
const seen = new Uint16Array(atlas.width * atlas.height), lumaSum = new Float32Array(seen.length), lumaSquare = new Float32Array(seen.length)
const lumaOf = (t: number, p: number) => .0722 * frames[t].data[p * 3] + .7152 * frames[t].data[p * 3 + 1] + .2126 * frames[t].data[p * 3 + 2]
for (let t = 0; t < frames.length; t++) {
  const before = unpackMask(silhouettes.frames[t].packed, size)
  for (let p = 0; p < size; p++) if (!before[p]) { const a = worldIndex(t, p), v = lumaOf(t, p); seen[a]++; lumaSum[a] += v; lumaSquare[a] += v * v }
}
const verdict = (t: number, p: number) => {
  const a = worldIndex(t, p), n = seen[a]
  if (n < 3) return 'unseen'
  const mean = lumaSum[a] / n, spread = Math.sqrt(Math.max(0, lumaSquare[a] / n - mean * mean))
  return Math.abs(lumaOf(t, p) - mean) <= Math.max(6, 3 * spread) ? 'agrees' : 'differs'
}
const verdicts = { unseen: 0, agrees: 0, differs: 0 }
for (let t = 0; t < frames.length; t++) {
  const before = unpackMask(silhouettes.frames[t].packed, size), after = unpackMask(held.frames[t].packed, size)
  for (let p = 0; p < size; p++) if (before[p] && !after[p]) verdicts[verdict(t, p)]++
}
console.log(`released pixels against what the frames show there uncovered: ${JSON.stringify(verdicts)}`)
const shares = new Array(5).fill(0)
for (let a = 0; a < inside.length; a++) if (freed[a]) shares[Math.min(4, Math.floor(5 * freed[a] / inside[a]))] += freed[a]
const freedTotal = shares.reduce((x, y) => x + y, 0)
console.log(`released pixel frames by the share of their world pixel's frames released: ${shares.map((v, i) => `${i * 20}-${i * 20 + 20}%: ${(100 * v / freedTotal).toFixed(1)}%`).join(', ')}`)
console.log(`released ${held.released.reduce((a, b) => a + b, 0)} pixels over the shot; pieces by size ${bins.map((b, i) => `<${b}: ${pieces[i]} (${pixels[i]} px)`).join(', ')}`)
console.log(`most released: ${held.released.map((n, t) => [t, n]).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([t, n]) => `${t}:${n}`).join(' ')}`)
for (const t of frameTexts.map(Number)) {
  const before = unpackMask(silhouettes.frames[t].packed, size), after = unpackMask(held.frames[t].packed, size), v = frames[t].data, image = new Uint8Array(size * 3)
  for (let p = 0; p < size; p++) for (let c = 0; c < 3; c++) {
    const s = v[p * 3 + c]
    // Released: blue where the uncovered frames agree, red where they differ, magenta where none uncovered it.
    const kind = before[p] && !after[p] ? verdict(t, p) : undefined
    const tint = kind === 'agrees' ? [255, 120, 0] : kind === 'differs' ? [0, 0, 255] : kind === 'unseen' ? [255, 0, 255] : undefined
    image[p * 3 + c] = after[p] ? (c === 1 ? Math.min(255, s * .5 + 90) : s * .5) : tint ? tint[c] : s
  }
  await writePreview(`${out}-${t}.png`, width, height, image)
  console.log(`frame ${t}: released ${held.released[t]}`)
}
