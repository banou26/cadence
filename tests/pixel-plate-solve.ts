import { readFile } from 'node:fs/promises'
import { BORDER_CONSTANT, CV_32FC4, CV_64FC1, IMREAD_UNCHANGED, INTER_CUBIC, INTER_LINEAR, Mat, WARP_INVERSE_MAP, decodeImage, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame } from '../src/pixel-frame.ts'
import { renderPlate, type LayerPlate, type PlateDrift } from '../src/pixel-plate.ts'

// Usage: node --import tsx tests/pixel-plate-solve.ts <shot> [diagnostics directory] [iterations] [kernel: cubic | linear]
// The exported plate solved against every frame instead of averaged: iterative back-projection, each round
// adding the mean of every frame's residual carried back onto the atlas, so the plate whose resampling
// reproduces all the frames. Scored on background pixels (no cel over them) of every 4th frame.
await initOpenCV()
const [shot = 'market-pan', dir = 'test/out/layers-market-pan/diagnostics', iterationText = '4', kernelName = 'cubic'] = process.argv.slice(2)
const kernel = kernelName === 'linear' ? INTER_LINEAR : INTER_CUBIC
const scene = JSON.parse(await readFile(`${dir}/pixel-layers-${shot}.json`, 'utf8')), celsFile = JSON.parse(await readFile(`${dir}/pixel-cels-${shot}.json`, 'utf8'))
const paths = await discoverFrames(`work/shots/${shot}`), atlas = celsFile.atlas, camera = { width: scene.width as number, height: scene.height as number, positions: celsFile.camera as { dx: number; dy: number }[] }
const { width, height } = camera, size = width * height, atlasSize = atlas.width * atlas.height
const decode = async (file: string) => { using m = decodeImage(new Uint8Array(await readFile(`${dir}/${file}`)), IMREAD_UNCHANGED); return { width: m.cols, height: m.rows, data: m.data16U.slice() } }
const plateImage = await decode(celsFile.plate)
const plate: LayerPlate = { atlas, data: new Float32Array(atlasSize * 3), count: new Uint16Array(atlasSize) }
for (let a = 0; a < atlasSize; a++) if (plateImage.data[a * 4 + 3]) { plate.count[a] = 1; for (let c = 0; c < 3; c++) plate.data[a * 3 + c] = plateImage.data[a * 4 + c] / 257 }
if (scene.drift) plate.drift = { cell: scene.drift.cell, columns: scene.drift.columns, rows: scene.drift.rows, frames: scene.drift.frames.map((f: number[]) => Float32Array.from(f)) } satisfies PlateDrift
// Background pixels per frame: known plate, no cel over them (their alpha from the exported cels).
const cels: { rgba: Uint16Array; width: number; height: number; x: number; y: number; first: number; last: number }[] = []
for (const cel of celsFile.cels) { const image = await decode(cel.file); cels.push({ rgba: image.data, width: image.width, height: image.height, x: cel.atlas.x, y: cel.atlas.y, first: cel.first, last: cel.last }) }
const frames = paths.map((_, t) => t)
const background = (frame: number) => {
  const mask = new Uint8Array(size).fill(1), position = camera.positions[frame]
  for (const cel of cels) {
    if (cel.first > frame || frame > cel.last) continue
    const x0 = Math.round(position.dx + atlas.x + cel.x), y0 = Math.round(position.dy + atlas.y + cel.y)
    for (let j = -3; j < cel.height + 3; j++) for (let i = -3; i < cel.width + 3; i++) {
      const x = x0 + i, y = y0 + j
      if (x < 0 || y < 0 || x >= width || y >= height) continue
      // Any cel pixel with alpha within 3 px keeps the frame pixel out.
      let near = false
      for (let dj = -3; dj <= 3 && !near; dj += 3) for (let di = -3; di <= 3 && !near; di += 3) {
        const ci = i + di, cj = j + dj
        if (ci >= 0 && cj >= 0 && ci < cel.width && cj < cel.height && cel.rgba[(cj * cel.width + ci) * 4 + 3] > 0) near = true
      }
      if (near) mask[y * width + x] = 0
    }
  }
  return mask
}
const masks = new Map<number, Uint8Array>()
for (const t of frames) masks.set(t, background(t))
const pixelsOf = new Map<number, Float32Array>()
for (const t of frames) pixelsOf.set(t, pixelFrame(await readFrame(paths[t])).data)
const score = (label: string) => {
  let n = 0, w3 = 0, w6 = 0, e = 0
  for (const t of frames.filter(t => t % 4 === 0)) {
    const r = renderPlate(plate, camera, t), v = pixelsOf.get(t)!, m = masks.get(t)!
    for (let y = 8; y < height - 8; y++) for (let x = 8; x < width - 8; x++) {
      const p = y * width + x, q = p * 3
      if (!m[p] || !r.known[p]) continue
      const d = Math.max(Math.abs(v[q] - r.data[q]), Math.abs(v[q + 1] - r.data[q + 1]), Math.abs(v[q + 2] - r.data[q + 2]))
      n++; w3 += Number(d <= 3); w6 += Number(d <= 6); e += d
    }
  }
  console.log(`${label}: ${n} px, within 3 codes ${(100 * w3 / n).toFixed(2)}%, 6 ${(100 * w6 / n).toFixed(2)}%, mean ${(e / n).toFixed(3)}`)
}
score('averaged plate')
const iterations = Number(iterationText)
for (let round = 1; round <= iterations; round++) {
  const sum = new Float32Array(atlasSize * 4)
  for (const t of frames) {
    const r = renderPlate(plate, camera, t), v = pixelsOf.get(t)!, m = masks.get(t)!, residual = new Float32Array(size * 4), position = camera.positions[t]
    for (let p = 0; p < size; p++) {
      if (!m[p] || !r.known[p]) continue
      for (let c = 0; c < 3; c++) residual[p * 4 + c] = v[p * 3 + c] - r.data[p * 3 + c]
      residual[p * 4 + 3] = 1
    }
    // Carried back onto the atlas with the same kernel: for a translation that is the adjoint of the render.
    using source = matFromArray(height, width, CV_32FC4, residual), back = new Mat()
    using transform = matFromArray(2, 3, CV_64FC1, [1, 0, position.dx + atlas.x, 0, 1, position.dy + atlas.y])
    warpAffine(source, back, transform, { width: atlas.width, height: atlas.height }, kernel | WARP_INVERSE_MAP, BORDER_CONSTANT, [0, 0, 0, 0])
    const b = back.data32F
    for (let k = 0; k < sum.length; k++) sum[k] += b[k]
  }
  for (let a = 0; a < atlasSize; a++) {
    const weight = sum[a * 4 + 3]
    if (!plate.count[a] || weight < .5) continue
    for (let c = 0; c < 3; c++) plate.data[a * 3 + c] += sum[a * 4 + c] / weight
  }
  score(`solved, round ${round} (${kernelName})`)
}
