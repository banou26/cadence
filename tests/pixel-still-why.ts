import { readFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { writePreview } from '../src/io.ts'
import { frameOffset } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { heldPlate, indexEvents, stillFrames } from '../src/pixel-still.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-still-why.ts <dump directory> <bgr cache> <frame> <x0,y0,x1,y1 | mask.json> [x,y ...]
// Why the still carve keeps what it keeps in one box of one frame, from a scene driver dump (DUMP=) and an 8-bit
// BGR cache of every frame back to back: per silhouette pixel of the box, whether its world point has a held
// plate, a consistent one, shows it, matches its patch, and how its run without a change reads for the span
// flood, counted, then what the carve took; a mask json ({ pixels: [[x, y], ...] }) in place of the box counts
// those pixels only, with how many the trusted test takes. Each x,y given prints that pixel's world point through the shot:
// luma per frame ('.' out of view), '*' where a silhouette covers it, with its plate, its run and the vote's stretches.
await initOpenCV()
const [dump, cacheFile, frameText, boxText, ...pointTexts] = process.argv.slice(2), t = Number(frameText)
const listed: [number, number][] | undefined = boxText.endsWith('.json') ? JSON.parse(await readFile(boxText, 'utf8')).pixels : undefined
const [bx0, by0, bx1, by1] = listed ? [0, 0, 0, 0] : boxText.split(',').map(Number)
const camera: MeasuredCamera = JSON.parse(await readFile(`${dump}/camera.json`, 'utf8')), evidence = await loadEvidence(dump, camera)
const { width, height } = camera, size = width * height, packedSize = Math.ceil(size / 8), count = camera.positions.length
const bgr = new Uint8Array((await readFile(cacheFile)).buffer), cache = new Map<number, PixelFrame>()
const source: PixelFrameSource = { count, width, height, frame: async s => {
  let f = cache.get(s)
  if (!f) { f = { width, height, data: Float32Array.from(bgr.subarray(s * size * 3, (s + 1) * size * 3)) }; cache.set(s, f); if (cache.size > 4) cache.delete(cache.keys().next().value!) }
  return f
} }
const bytes = await readFile(`${dump}/silhouettes.bin`)
const silhouettes: SceneSilhouettes = { width, height, options: {}, frames: Array.from({ length: count }, (_, s) => ({ packed: new Uint8Array(bytes.buffer, bytes.byteOffset + s * packedSize, packedSize), area: 0, components: [] })) }
const plate = await heldPlate(source, camera, evidence.atlas, { silhouettes }), index = indexEvents(evidence), { atlas } = plate, W = atlas.width
const kept = unpackMask((await stillFrames(source, camera, silhouettes, plate, index, {}, [t, t + 1])).frames[0].packed, size)
const mask = unpackMask(silhouettes.frames[t].packed, size), offset = frameOffset(camera, atlas, t), data = (await source.frame(t)).data
const luma = (q: number) => .0722 * data[q] + .7152 * data[q + 1] + .2126 * data[q + 2]
const run = (a: number) => {
  let before = -1, after = index.pairs
  for (let e = index.start[a]; e < index.start[a + 1]; e++) { const pair = index.pair[e]; if (pair < t) before = pair; else { after = pair; break } }
  const from = Math.max(before + 1, plate.first[a]), to = Math.min(after, plate.last[a])
  return { from, to, closed: after < plate.last[a], bracketed: plate.firstShown[a] >= 0 && plate.firstShown[a] < from && plate.lastShown[a] > to }
}
const tally: Record<string, number> = {}
const add = (key: string) => { tally[key] = (tally[key] ?? 0) + 1 }
const pixels: [number, number][] = listed ?? []
if (!listed) for (let y = by0; y < by1; y++) for (let x = bx0; x < bx1; x++) pixels.push([x, y])
for (const [x, y] of pixels) {
  const p = y * width + x, a = (y + offset.y) * W + x + offset.x
  if (!mask[p]) { add('outside the silhouettes'); continue }
  add(kept[p] ? 'silhouette, kept' : 'silhouette, carved')
  if (!kept[p]) continue
  if (plate.luma[a] < 0) add('kept: no plate')
  else {
    const q = p * 3, shows = Math.abs(luma(q) - plate.luma[a]) <= 12 && Math.abs(data[q] - luma(q) - plate.blue[a]) <= 10 && Math.abs(data[q + 2] - luma(q) - plate.red[a]) <= 10
    add(shows ? (plate.consistency[a] >= .95 ? 'kept: shows a consistent plate' : 'kept: shows an inconsistent plate') : 'kept: shows another value than the plate')
    if (shows) {
      let sum = 0, n = 0
      for (let ky = -1; ky <= 1; ky++) for (let kx = -1; kx <= 1; kx++) { const c = a + ky * W + kx, qq = ((y + ky) * width + x + kx) * 3; if (plate.luma[c] < 0) continue; sum += Math.abs(luma(qq) - plate.luma[c]); n++ }
      add(n >= 5 && sum / n <= 8 ? (plate.consistency[a] >= .95 ? 'kept: trusted, so not reached by a flood' : 'kept: patch matches, plate inconsistent') : 'kept: shows the plate but its patch does not')
    }
  }
  const r = run(a), n = r.to - r.from + 1
  add(!r.closed ? 'kept, run open at the end' : n < 18 ? 'kept, run closed but under 18' : r.bracketed ? 'kept, run closed and bracketed' : 'kept, run eligible for the span flood')
}
console.log(`frame ${t}, box ${boxText}:`)
for (const [key, n] of Object.entries(tally).sort()) console.log(`  ${key}: ${n}`)
// VIEW=<out.png> with a box: its silhouette pixels by the vote's verdict on the stretch holding the frame at their
// point, red a layer's, green scenery, blue no voted stretch holds it, grey the point does not vote; bright where the
// carve took the pixel, dark where it kept it. Outside the silhouettes the frame, dimmed. Twice the size.
if (process.env.VIEW && !listed) {
  const w = bx1 - bx0, h = by1 - by0, image = new Uint8Array(w * 2 * h * 2 * 3)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = (y + by0) * width + x + bx0, a = (y + by0 + offset.y) * W + x + bx0 + offset.x, g = luma(p * 3) * .35
    let color = [g, g, g]
    if (mask[p]) {
      const runs = plate.runs, voting = runs && runs.start[a + 1] > runs.start[a]
      let verdict = voting ? 2 : 3
      if (voting) for (let e = runs.start[a]; e < runs.start[a + 1]; e++) if (runs.from[e] <= t && t <= runs.to[e]) verdict = runs.layer[e]
      const bright = kept[p] ? 110 : 255
      color = verdict === 1 ? [0, 0, bright] : verdict === 0 ? [0, bright, 0] : verdict === 2 ? [bright, 0, 0] : [bright * .6, bright * .6, bright * .6]
    }
    for (let k = 0; k < 4; k++) image.set(color, (((y * 2 + (k >> 1)) * w * 2) + x * 2 + (k & 1)) * 3)
  }
  await writePreview(process.env.VIEW, w * 2, h * 2, image)
}
for (const text of pointTexts) {
  const [x, y] = text.split(',').map(Number), a = (y + offset.y) * W + x + offset.x, u = a % W, v = (a - u) / W, series: string[] = []
  for (let s = 0; s < count; s++) {
    const o = frameOffset(camera, atlas, s), fx = u - o.x, fy = v - o.y
    if (fx < 0 || fy < 0 || fx >= width || fy >= height) { series.push('   .'); continue }
    const q = (fy * width + fx) * 3, l = .0722 * bgr[s * size * 3 + q] + .7152 * bgr[s * size * 3 + q + 1] + .2126 * bgr[s * size * 3 + q + 2]
    const m = unpackMask(silhouettes.frames[s].packed, size)[fy * width + fx]
    series.push(`${l.toFixed(0).padStart(3)}${m ? '*' : ' '}`)
  }
  const r = run(a)
  const voted = plate.runs ? Array.from({ length: plate.runs.start[a + 1] - plate.runs.start[a] }, (_, k) => { const e = plate.runs!.start[a] + k; return `${plate.runs!.from[e]}-${plate.runs!.to[e]}${plate.runs!.layer[e] ? ' layer' : ''}` }).join(', ') : ''
  if (voted) console.log(`point ${x},${y}: voted stretches ${voted}`)
  console.log(`point ${x},${y} (world ${u},${v}): plate ${plate.luma[a].toFixed(0)} consistency ${plate.consistency[a].toFixed(2)} share ${plate.share[a].toFixed(2)} shown ${plate.firstShown[a]}-${plate.lastShown[a]}, view ${plate.first[a]}-${plate.last[a]}, run ${r.from}-${r.to}${r.closed ? ' closed' : ' open'}${r.bracketed ? ' bracketed' : ''}; carved ${!kept[y * width + x] && mask[y * width + x] ? 'yes' : 'no'}`)
  for (let s = 0; s < count; s += 20) console.log(`  ${String(s).padStart(3)}: ${series.slice(s, s + 20).join('')}`)
}
