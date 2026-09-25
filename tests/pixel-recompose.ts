import { readFile, writeFile } from 'node:fs/promises'
import { BORDER_CONSTANT, CV_32FC4, CV_64FC1, IMREAD_UNCHANGED, INTER_CUBIC, Mat, WARP_INVERSE_MAP, decodeImage, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { discoverFrames, readFrame, writePreview } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { renderPlate, type LayerPlate, type PlateDrift } from '../src/pixel-plate.ts'
import { latestRunFolder } from './run-folder.ts'

// Usage: node --import tsx tests/pixel-recompose.ts <shot> [run folder, the newest holding the shot's exports by default]
// Every frame rebuilt from the exported files alone (the plate PNG and its drift, the sliding plane PNGs,
// the cel PNGs and the two JSON files), then compared with the source frame per class of pixel: inside a
// cel, on a cel's antialiased edge, on a sliding plane's rim, and the rest of the scene. What this reports
// is what anyone reading the exports gets, independent of the pipeline's own renders. VIEW=<frame,frame,...>
// also writes pixel-recompose-<shot>-<frame>.png for those frames: the source, the rebuild, and the error
// (red over 12 codes, orange over 6, cel pixels tinted green, the rest dimmed).
await initOpenCV()
const [shot = 'market-pan', given] = process.argv.slice(2), dir = given ?? await latestRunFolder(`pixel-cels-${shot}.json`)
const views = (process.env.VIEW ?? '').split(',').filter(Boolean).map(Number)
if (!dir) throw new Error(`No run folder holds the exports of ${shot}`)
console.log(`exports from ${dir}`)
const scene = JSON.parse(await readFile(`${dir}/pixel-layers-${shot}.json`, 'utf8')), celsFile = JSON.parse(await readFile(`${dir}/pixel-cels-${shot}.json`, 'utf8'))
const paths = await discoverFrames(`work/shots/${shot}`)
type Image = { width: number; height: number; rgba: Float32Array }
/** A 16-bit straight-alpha PNG as premultiplied color on the 0 to 255 scale, in OpenCV's BGRA order. */
async function premultiplied(file: string): Promise<Image> {
  using decoded = decodeImage(new Uint8Array(await readFile(`${dir}/${file}`)), IMREAD_UNCHANGED)
  const source = decoded.data16U, rgba = new Float32Array(source.length)
  for (let k = 0; k < source.length; k += 4) {
    const a = source[k + 3] / 65535
    for (let c = 0; c < 3; c++) rgba[k + c] = source[k + c] / 257 * a
    rgba[k + 3] = a
  }
  return { width: decoded.cols, height: decoded.rows, rgba }
}
const plateImage = await premultiplied(celsFile.plate), atlas = celsFile.atlas
const plate: LayerPlate = { atlas, data: new Float32Array(atlas.width * atlas.height * 3), count: new Uint16Array(atlas.width * atlas.height) }
for (let a = 0; a < plate.count.length; a++) {
  const alpha = plateImage.rgba[a * 4 + 3]
  if (alpha <= 0) continue
  plate.count[a] = 1
  for (let c = 0; c < 3; c++) plate.data[a * 3 + c] = plateImage.rgba[a * 4 + c] / alpha
}
if (scene.drift) {
  const drift = scene.drift as { cell: number; columns: number; rows: number; frames: number[][] }
  plate.drift = { cell: drift.cell, columns: drift.columns, rows: drift.rows, frames: drift.frames.map(f => Float32Array.from(f)) } satisfies PlateDrift
}
const camera = { width: scene.width as number, height: scene.height as number, positions: celsFile.camera as { dx: number; dy: number }[] }
const planes: { image: Image; atlas: { x: number; y: number }; path: { dx: number; dy: number }[]; backdrop: boolean }[] = []
for (const plane of scene.sliding ?? []) planes.push({ image: await premultiplied(plane.image), atlas: plane.atlas, path: plane.path, backdrop: !!plane.backdrop })
const cels: { image: Image; x: number; y: number; first: number; last: number }[] = []
for (const cel of celsFile.cels) cels.push({ image: await premultiplied(cel.file), x: cel.atlas.x, y: cel.atlas.y, first: cel.first, last: cel.last })
const { width, height } = camera, size = width * height
/** An overlay's premultiplied RGBA on the frame grid, `x0`, `y0` being where its first pixel lands. */
const place = (image: Image, x0: number, y0: number) => {
  using source = matFromArray(image.height, image.width, CV_32FC4, image.rgba), warped = new Mat()
  using transform = matFromArray(2, 3, CV_64FC1, [1, 0, -x0, 0, 1, -y0])
  warpAffine(source, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_CONSTANT, [0, 0, 0, 0])
  return warped.data32F.slice()
}
const classes = ['cel interior', 'cel edge', 'plane rim', 'scene'] as const
type Tally = { pixels: number; within3: number; within6: number; within12: number; error: number }
const tally = () => Object.fromEntries(classes.map(c => [c, { pixels: 0, within3: 0, within6: 0, within12: 0, error: 0 }])) as Record<(typeof classes)[number], Tally>
// Scene pixels over 6 codes off, by their signed mean difference: an effect over the scene (snow, light) is
// one-sided, a smeared or misassigned plate is not.
const signed = new Float64Array(64), totals = tally(), perFrame: { frame: number; unknown: number; classes: ReturnType<typeof tally> }[] = []
let unknownTotal = 0
for (let frame = 0; frame < paths.length; frame++) {
  const pixels = pixelFrame(await readFrame(paths[frame])).data, rendered = renderPlate(plate, camera, frame), out = rendered.data, known = rendered.known
  const celAlpha = new Float32Array(size), planeAlpha = new Float32Array(size)
  const over = (layer: Float32Array, alphaOut?: Float32Array) => {
    for (let p = 0; p < size; p++) {
      const a = Math.min(1, Math.max(0, layer[p * 4 + 3]))
      if (a < 1e-3) continue
      for (let c = 0; c < 3; c++) out[p * 3 + c] = layer[p * 4 + c] + (1 - a) * out[p * 3 + c]
      if (a > .999) known[p] = 1
      if (alphaOut) alphaOut[p] = Math.max(alphaOut[p], a)
    }
  }
  // The backdrop is opaque wherever it was seen, so rims are the other planes' fractional alphas.
  for (const plane of planes) { const position = plane.path[frame]; over(place(plane.image, position.dx + plane.atlas.x, position.dy + plane.atlas.y), plane.backdrop ? undefined : planeAlpha) }
  const position = camera.positions[frame]
  for (const cel of cels) if (cel.first <= frame && frame <= cel.last) over(place(cel.image, position.dx + atlas.x + cel.x, position.dy + atlas.y + cel.y), celAlpha)
  const counts = tally()
  let unknown = 0
  for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
    const p = y * width + x, q = p * 3
    if (!known[p]) { unknown++; continue }
    const kind = celAlpha[p] >= .99 ? 'cel interior' : celAlpha[p] > .01 ? 'cel edge' : planeAlpha[p] > .01 && planeAlpha[p] < .99 ? 'plane rim' : 'scene'
    const e = Math.max(Math.abs(pixels[q] - out[q]), Math.abs(pixels[q + 1] - out[q + 1]), Math.abs(pixels[q + 2] - out[q + 2]))
    if (kind === 'scene' && e > 6) signed[Math.max(0, Math.min(63, Math.round((pixels[q] + pixels[q + 1] + pixels[q + 2] - out[q] - out[q + 1] - out[q + 2]) / 6) + 32))]++
    for (const t of [counts[kind], totals[kind]]) { t.pixels++; t.within3 += Number(e <= 3); t.within6 += Number(e <= 6); t.within12 += Number(e <= 12); t.error += e }
  }
  unknownTotal += unknown
  perFrame.push({ frame, unknown, classes: counts })
  if (views.includes(frame)) {
    const image = new Uint8Array(width * 3 * height * 3)
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const p = y * width + x, q = p * 3, row = y * width * 3
      const e = Math.max(Math.abs(pixels[q] - out[q]), Math.abs(pixels[q + 1] - out[q + 1]), Math.abs(pixels[q + 2] - out[q + 2])), g = pixels[q + 1] * .35
      for (let c = 0; c < 3; c++) { image[(row + x) * 3 + c] = pixels[q + c]; image[(row + width + x) * 3 + c] = Math.max(0, Math.min(255, out[q + c])) }
      image.set(!known[p] ? [160, 0, 160] : e > 12 ? [0, 0, 255] : e > 6 ? [0, 150, 255] : celAlpha[p] > .01 ? [g, g + 60, g] : [g, g, g], (row + 2 * width + x) * 3)
    }
    await writePreview(`${dir}/pixel-recompose-${shot}-${frame}.png`, width * 3, height, image)
  }
}
const describe = (t: Tally) => t.pixels ? `${t.pixels} px, within 3 codes ${(100 * t.within3 / t.pixels).toFixed(1)}%, 6 ${(100 * t.within6 / t.pixels).toFixed(1)}%, 12 ${(100 * t.within12 / t.pixels).toFixed(1)}%, mean ${(t.error / t.pixels).toFixed(2)}` : 'none'
for (const kind of classes) console.log(`${kind}: ${describe(totals[kind])}`)
console.log(`unknown: ${unknownTotal} px over ${paths.length} frames`)
const off = signed.reduce((a, b) => a + b, 0), brighter = signed.slice(33).reduce((a, b) => a + b, 0)
console.log(`scene pixels over 6 codes off: ${off}, of which brighter than the rebuild ${off ? (100 * brighter / off).toFixed(1) : 0}%`)
await writeFile(`${dir}/pixel-recompose-${shot}.json`, JSON.stringify({ shot, note: 'Every frame rebuilt from the exported files alone, per class of pixel; errors are the largest channel difference in codes. signed: scene pixels over 6 codes off by mean difference, 2-code bins from -64.', totals, unknown: unknownTotal, signed: Array.from(signed), perFrame }))
