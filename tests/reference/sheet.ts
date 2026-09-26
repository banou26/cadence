import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { CV_8UC3, FONT_HERSHEY_SIMPLEX, IMREAD_UNCHANGED, LINE_8, decodeImage, initOpenCV, matFromArray, putText } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview, writeRgba } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/sheet.ts <shot> <reference directory> <spec directory> <frame>...
// What the owner validates, per key frame: every entry of tests/reference/<shot>/frames/f<frame>.json whose label
// map exists (<reference>/labels/<entry>.final.bin from tests/reference/consensus.ts, else <entry>.labels.bin), pasted into one world label map for the frame, and from it
// a sheet: a row per entry, its box of the frame at full size: the source, the labels tinted over it, each layer
// in the box cut out of the source over a checkerboard, and the scenery with what the reference plate does not
// know in magenta. Also each layer's cut as a 16-bit BGRA PNG over its box of the world
// (<reference>/cuts/f<frame>-<layer>.png, x and y in cuts.json) and the frame's label map in frame coordinates
// (<reference>/frames/f<frame>.labels.bin, one byte a pixel, 1 scenery), which is what a pipeline run is compared with.
await initOpenCV()
const [shot, reference, specs, ...frameTexts] = process.argv.slice(2)
const camera = JSON.parse(await readFile(`${reference}/camera/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${reference}/camera/atlas.json`, 'utf8'))
const paths = await discoverFrames(`work/shots/${shot}`), { width, height } = camera, size = width * height
using plate = decodeImage(new Uint8Array(await readFile(`${reference}/plate1/plate.png`)), IMREAD_UNCHANGED)
const plateAlpha = plate.data16U.filter((_, k) => k % 4 === 3), W = atlas.width
const names = ['', 'scenery', 'woman', 'girl', 'green', 'red', 'armored', 'hood']
const tints = [[0, 0, 0], [110, 110, 110], [60, 60, 255], [60, 220, 60], [255, 120, 40], [40, 230, 255], [255, 230, 40], [230, 60, 230]]
await mkdir(`${reference}/cuts`, { recursive: true }); await mkdir(`${reference}/frames`, { recursive: true }); await mkdir(`${reference}/sheets`, { recursive: true })
const cutsIndex: Record<string, { x: number; y: number; width: number; height: number; pixels: number }> = {}
try { Object.assign(cutsIndex, JSON.parse(await readFile(`${reference}/cuts/cuts.json`, 'utf8'))) } catch { /* first sheet */ }
for (const t of frameTexts.map(Number)) {
  const spec = JSON.parse(await readFile(`${specs}/f${t}.json`, 'utf8')) as Record<string, { box: number[] }>
  const offset = frameOffset(camera, atlas, t), source = pixelFrame(await readFrame(paths[t])), labels = new Uint8Array(size).fill(1)
  for (const [entry, { box: [u0, v0, w, h] }] of Object.entries(spec)) {
    let stored: Uint8Array
    // The consensus map (tests/reference/consensus.ts) when there is one, else the segmented one.
    try { stored = new Uint8Array((await readFile(`${reference}/labels/${entry}.final.bin`)).buffer) } catch {
      try { stored = new Uint8Array((await readFile(`${reference}/labels/${entry}.labels.bin`)).buffer) } catch { continue }
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const l = stored[y * w + x], fx = u0 + x - offset.x, fy = v0 + y - offset.y
      if (!l || fx < 0 || fy < 0 || fx >= width || fy >= height) continue
      labels[fy * width + fx] = l
    }
  }
  await writeFile(`${reference}/frames/f${t}.labels.bin`, labels)
  const present = [...new Set(labels)].filter(l => l > 1).sort((a, b) => a - b)
  // One row per entry, its box of the frame at full size: source, tinted labels, each layer in it, scenery.
  const pixel = (p: number) => [0, 1, 2].map(c => Math.max(0, Math.min(255, source.data[p * 3 + c])))
  const checker = (x: number, y: number) => ((x >> 3) + (y >> 3)) % 2 ? [90, 90, 90] : [60, 60, 60]
  const rows: { x0: number; y0: number; w: number; h: number; layers: number[] }[] = []
  for (const { box: [u0, v0, w, h] } of Object.values(spec)) {
    const x0 = Math.max(0, u0 - offset.x), y0 = Math.max(0, v0 - offset.y), x1 = Math.min(width, u0 + w - offset.x), y1 = Math.min(height, v0 + h - offset.y)
    if (x1 <= x0 || y1 <= y0) continue
    const layers = new Set<number>()
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (labels[y * width + x] > 1) layers.add(labels[y * width + x])
    rows.push({ x0, y0, w: x1 - x0, h: y1 - y0, layers: [...layers].sort((a, b) => a - b) })
  }
  const gap = 6, SW = Math.max(...rows.map(r => (3 + r.layers.length) * (r.w + gap))), SH = rows.reduce((n, r) => n + r.h + gap + 28, 0)
  const sheet = new Uint8Array(SW * SH * 3), titles: [string, number, number][] = []
  let top = 0
  for (const row of rows) {
    const kinds = ['frame', 'labels', ...row.layers.map(l => `layer ${l}`), 'scenery']
    kinds.forEach((kind, i) => {
      const px = i * (row.w + gap), py = top + 28
      titles.push([i === 0 ? `frame ${t}` : i === 1 ? 'labels' : i === kinds.length - 1 ? 'scenery (magenta: plate unknown)' : names[row.layers[i - 2]], px + 4, top + 20])
      for (let y = 0; y < row.h; y++) for (let x = 0; x < row.w; x++) {
        const fx = row.x0 + x, fy = row.y0 + y, p = fy * width + fx, l = labels[p]
        let color: number[]
        if (kind === 'frame') color = pixel(p)
        else if (kind === 'labels') color = l === 1 ? pixel(p).map(v => v * .5) : pixel(p).map((v, k) => v * .45 + tints[l][k] * .55)
        else if (kind === 'scenery') color = l !== 1 ? checker(x, y) : plateAlpha[(fy + offset.y) * W + fx + offset.x] ? pixel(p) : [200, 0, 200]
        else color = l === row.layers[i - 2] ? pixel(p) : checker(x, y)
        sheet.set(color, ((py + y) * SW + px + x) * 3)
      }
    })
    top += row.h + gap + 28
  }
  using mat = matFromArray(SH, SW, CV_8UC3, sheet)
  for (const [title, x, y] of titles) putText(mat, title, { x, y }, FONT_HERSHEY_SIMPLEX, .6, [255, 255, 255, 0], 1, LINE_8)
  await writePreview(`${reference}/sheets/f${t}.png`, SW, SH, mat.data.slice())
  // Each layer's cut over its world box.
  for (const l of present) {
    let x0 = width, y0 = height, x1 = -1, y1 = -1, n = 0
    for (let p = 0; p < size; p++) if (labels[p] === l) { const x = p % width, y = (p - x) / width; x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); n++ }
    const w = x1 - x0 + 1, h = y1 - y0 + 1, rgba = new Uint16Array(w * h * 4)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const p = (y0 + y) * width + x0 + x
      if (labels[p] !== l) continue
      for (let c = 0; c < 3; c++) rgba[(y * w + x) * 4 + c] = Math.round(Math.max(0, Math.min(255, source.data[p * 3 + c])) * 257)
      rgba[(y * w + x) * 4 + 3] = 65535
    }
    await writeRgba(`${reference}/cuts/f${t}-${names[l]}.png`, w, h, rgba)
    cutsIndex[`f${t}-${names[l]}`] = { x: x0 + offset.x, y: y0 + offset.y, width: w, height: h, pixels: n }
  }
  console.log(`frame ${t}: ${present.map(l => `${names[l]} ${labels.reduce((n, v) => n + Number(v === l), 0)}`).join(', ')}`)
}
await writeFile(`${reference}/cuts/cuts.json`, JSON.stringify(cutsIndex, null, 1))
