import { mkdir, readFile } from 'node:fs/promises'
import { CV_8UC3, FONT_HERSHEY_SIMPLEX, IMREAD_UNCHANGED, LINE_8, decodeImage, initOpenCV, line, matFromArray, putText } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../../src/io.ts'
import { pixelFrame } from '../../src/pixel-frame.ts'
import { frameOffset } from '../../src/pixel-drawings.ts'
// Usage: node --import tsx tests/reference/review.ts <shot> <camera directory> <plate.png> <frame> <u0,v0,width,height> <labels.bin> <out directory> [zoom] [section]
// A label map (tests/reference/segment.ts) checked two ways. By eye: the box cut in sections of `section` world
// pixels (100), each zoomed `zoom` times (4) at full color, every label's border drawn in its tint (scenery grey,
// then red, green, blue, yellow, cyan, magenta) under a grid every 10 world pixels, written as
// <out>/f<frame>-<u>-<v>.png. And against the reference plate, where it is known: scenery that is off the plate by
// more than 12 codes on some channel (a drawing left in the scenery), marked white, and a drawing's pixel within 3
// codes of the plate on every channel whose 5x5 neighborhood matches it too (scenery taken into a drawing), marked
// magenta; both counted per label, with the sections that hold the most.
await initOpenCV()
const [shot, cameraDir, plateFile, frameText, box, labelsFile, out, zoomText = '4', sectionText = '100'] = process.argv.slice(2)
const t = Number(frameText), [u0, v0, w, h] = box.split(',').map(Number), zoom = Number(zoomText), section = Number(sectionText)
const camera = JSON.parse(await readFile(`${cameraDir}/camera.json`, 'utf8')), atlas = JSON.parse(await readFile(`${cameraDir}/atlas.json`, 'utf8'))
const frame = pixelFrame(await readFrame((await discoverFrames(`work/shots/${shot}`))[t])), offset = frameOffset(camera, atlas, t)
const labels = new Uint8Array((await readFile(labelsFile)).buffer)
using plate = decodeImage(new Uint8Array(await readFile(plateFile)), IMREAD_UNCHANGED)
const plateData = plate.data16U.slice(), W = atlas.width
const tints = [[0, 0, 0], [150, 150, 150], [60, 60, 255], [60, 220, 60], [255, 120, 40], [40, 230, 255], [255, 230, 40], [230, 60, 230]]
const pixel = (x: number, y: number) => {
  const fx = u0 + x - offset.x, fy = v0 + y - offset.y
  if (fx < 0 || fy < 0 || fx >= frame.width || fy >= frame.height) return undefined
  const q = (fy * frame.width + fx) * 3
  return [frame.data[q], frame.data[q + 1], frame.data[q + 2]]
}
const off = (x: number, y: number) => {
  const c = pixel(x, y), a = ((v0 + y) * W + u0 + x) * 4
  if (!c || !plateData[a + 3]) return undefined
  return Math.max(...[0, 1, 2].map(k => Math.abs(plateData[a + k] / 257 - c[k])))
}
// 1 scenery off the plate, 2 drawing on it.
const flags = new Uint8Array(w * h), perLabel = new Map<string, number>()
for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
  const l = labels[y * w + x], d = off(x, y)
  if (!l || d === undefined) continue
  if (l === 1 && d > 12) { flags[y * w + x] = 1; perLabel.set('scenery off the plate', (perLabel.get('scenery off the plate') ?? 0) + 1) }
  if (l > 1 && d <= 3) {
    let all = true
    for (let dy = -2; dy <= 2 && all; dy++) for (let dx = -2; dx <= 2; dx++) { const e = off(x + dx, y + dy); if (e === undefined || e > 3) { all = false; break } }
    if (all) { flags[y * w + x] = 2; perLabel.set(`label ${l} on the plate`, (perLabel.get(`label ${l} on the plate`) ?? 0) + 1) }
  }
}
await mkdir(out, { recursive: true })
const sections: { name: string; flagged: number }[] = []
for (let sy = 0; sy < h; sy += section) for (let sx = 0; sx < w; sx += section) {
  const sw = Math.min(section, w - sx), sh = Math.min(section, h - sy), SW = sw * zoom, SH = sh * zoom, image = new Uint8Array(SW * SH * 3)
  let flagged = 0, any = false
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    const k = (sy + y) * w + sx + x, c = pixel(sx + x, sy + y) ?? [0, 0, 0], color = flags[k] === 1 ? [255, 255, 255] : flags[k] === 2 ? [255, 0, 255] : c.map(v => Math.max(0, Math.min(255, v)))
    if (flags[k]) flagged++
    if (labels[k] > 1) any = true
    for (let zy = 0; zy < zoom; zy++) for (let zx = 0; zx < zoom; zx++) image.set(color, ((y * zoom + zy) * SW + x * zoom + zx) * 3)
  }
  if (!any && !flagged) continue
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    const k = (sy + y) * w + sx + x, l = labels[k]
    if (!l) continue
    const differs = (xx: number, yy: number) => xx >= 0 && yy >= 0 && xx < w && yy < h && labels[yy * w + xx] !== l
    const X = sx + x, Y = sy + y, left = differs(X - 1, Y), right = differs(X + 1, Y), up = differs(X, Y - 1), down = differs(X, Y + 1)
    for (let zy = 0; zy < zoom; zy++) for (let zx = 0; zx < zoom; zx++) {
      if ((left && zx === 0) || (right && zx === zoom - 1) || (up && zy === 0) || (down && zy === zoom - 1)) image.set(tints[l], ((y * zoom + zy) * SW + x * zoom + zx) * 3)
    }
  }
  using mat = matFromArray(SH, SW, CV_8UC3, image)
  for (let u = Math.ceil((u0 + sx) / 10) * 10; u < u0 + sx + sw; u += 10) {
    const x = (u - u0 - sx) * zoom
    line(mat, { x, y: 0 }, { x, y: SH - 1 }, u % 50 === 0 ? [0, 255, 255, 0] : [0, 120, 120, 0], 1, LINE_8)
    if (u % 50 === 0) putText(mat, String(u), { x: x + 2, y: 12 }, FONT_HERSHEY_SIMPLEX, .4, [0, 255, 255, 0], 1, LINE_8)
  }
  for (let v = Math.ceil((v0 + sy) / 10) * 10; v < v0 + sy + sh; v += 10) {
    const y = (v - v0 - sy) * zoom
    line(mat, { x: 0, y }, { x: SW - 1, y }, v % 50 === 0 ? [0, 255, 255, 0] : [0, 120, 120, 0], 1, LINE_8)
    if (v % 50 === 0) putText(mat, String(v), { x: 2, y: y - 2 }, FONT_HERSHEY_SIMPLEX, .4, [0, 255, 255, 0], 1, LINE_8)
  }
  const name = `f${t}-${u0 + sx}-${v0 + sy}.png`
  await writePreview(`${out}/${name}`, SW, SH, mat.data.slice())
  sections.push({ name, flagged })
}
console.log(`frame ${t}: ${sections.length} sections written to ${out}`)
for (const [key, n] of perLabel) console.log(`  ${key}: ${n}`)
for (const s of sections.sort((a, b) => b.flagged - a.flagged).slice(0, 6)) if (s.flagged) console.log(`  ${s.name}: ${s.flagged} flagged`)
