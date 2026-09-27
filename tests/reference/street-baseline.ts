// Usage: node --import tsx tests/reference/street-baseline.ts <scene run folder> <street run folder> [VIEW=t,...]
// The owner's interpolation test (street-extract.ts interp) on the scene pipeline's exports (tests/pixel-layers-scene.ts,
// e.g. test/out/runs/036-...-street-busy-scene-threads-planes), so the two are compared on the same pixels: for each
// held pair (t - 1, t) of HELD_PAIRS, frame t is predicted from the exports alone with the cels shown at t - 1 held and
// every plane (the backdrop and the plate) moved to t, and compared with the real frame t. The pixels left out (what a
// redraw touched, and 4 px round them, and the frame's outer 2 px) are chosen from the frames (frame t - 1 moved by the
// street run's backdrop path), so both are scored on the same set.
// "Inside" is what the prediction does not take from the sliding backdrop (a cel, or the still plate where the backdrop
// does not cover); errors there are background dragged along, errors outside are drawings left behind.
import { readFileSync } from 'node:fs'
import { BORDER_CONSTANT, BORDER_REPLICATE, CV_32FC3, CV_32FC4, CV_8UC1, IMREAD_UNCHANGED, INTER_CUBIC, MORPH_ELLIPSE, Mat, WARP_INVERSE_MAP, decodeImage, dilate, getStructuringElement, initOpenCV, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { renderPlate, type LayerPlate, type PlateDrift } from '../../src/pixel-plate.ts'
import { redrawnPixels } from '../../src/pixel-street.ts'
import { HELD_OUT, HELD_PAIRS, H, N, TUNE, W, pictures, readBgr, writeRgb } from './street-common.ts'

await initOpenCV()
const [dir, street] = process.argv.slice(2), shot = 'street-busy', views = new Set((process.env.VIEW ?? '').split(',').filter(Boolean).map(Number))
const scene = JSON.parse(readFileSync(`${dir}/pixel-layers-${shot}.json`, 'utf8')), celsFile = JSON.parse(readFileSync(`${dir}/pixel-cels-${shot}.json`, 'utf8'))
type Image = { width: number; height: number; rgba: Float32Array }
const premultiplied = (file: string): Image => {
  using decoded = decodeImage(new Uint8Array(readFileSync(file)), IMREAD_UNCHANGED)
  const source = decoded.data16U, rgba = new Float32Array(source.length)
  for (let k = 0; k < source.length; k += 4) { const a = source[k + 3] / 65535; for (let c = 0; c < 3; c++) rgba[k + c] = source[k + c] / 257 * a; rgba[k + 3] = a }
  return { width: decoded.cols, height: decoded.rows, rgba }
}
const plateImage = premultiplied(`${dir}/${celsFile.plate}`), atlas = celsFile.atlas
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
const camera = { width: W, height: H, positions: celsFile.camera as { dx: number; dy: number }[] }
const planes = (scene.sliding ?? []).map((plane: { image: string; atlas: { x: number; y: number }; path: { dx: number; dy: number }[]; backdrop: boolean }) => ({ image: premultiplied(`${dir}/${plane.image}`), atlas: plane.atlas, path: plane.path, backdrop: !!plane.backdrop }))
const cels = celsFile.cels.map((cel: { file: string; atlas: { x: number; y: number }; first: number; last: number }) => ({ image: premultiplied(`${dir}/${cel.file}`), x: cel.atlas.x, y: cel.atlas.y, first: cel.first, last: cel.last }))
const place = (image: Image, x0: number, y0: number) => {
  using source = matFromArray(image.height, image.width, CV_32FC4, image.rgba), warped = new Mat(), transform = matFromArray(2, 3, 6, [1, 0, -x0, 0, 1, -y0])
  warpAffine(source, warped, transform, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_CONSTANT, [0, 0, 0, 0])
  return warped.data32F.slice()
}
// The street run's backdrop, only to find the same redrawn pixels to leave out.
const info = JSON.parse(readFileSync(`${street}/backdrop.json`, 'utf8')), mine = premultiplied(`${street}/backdrop.png`)
const mineColor = new Float32Array(mine.width * mine.height * 3)
for (let q = 0; q < mine.width * mine.height; q++) for (let c = 0; c < 3; c++) mineColor[q * 3 + c] = mine.rgba[q * 4 + 3] > 0 ? mine.rgba[q * 4 + c] / mine.rgba[q * 4 + 3] : 0
const myBackdrop = (t: number) => {
  using m = matFromArray(mine.height, mine.width, CV_32FC3, mineColor), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, -(info.atlas.x + info.path[t].dx), 0, 1, -(info.atlas.y + info.path[t].dy)])
  warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
  const b = r.data32F.slice(), { cell, columns, rows } = info.drift, grid = info.drift.frames[t]
  for (let y = 0; y < H; y++) {
    const gy = Math.max(0, Math.min(rows - 1.001, (y + .5) / cell - .5)), iy = Math.floor(gy), fy = gy - iy
    for (let x = 0; x < W; x++) {
      const gx = Math.max(0, Math.min(columns - 1.001, (x + .5) / cell - .5)), ix = Math.floor(gx), fx = gx - ix, k = (iy * columns + ix) * 3, o = (y * W + x) * 3
      for (let c = 0; c < 3; c++) b[o + c] += (1 - fy) * ((1 - fx) * grid[k + c] + fx * grid[k + 3 + c]) + fy * ((1 - fx) * grid[k + columns * 3 + c] + fx * grid[k + columns * 3 + 3 + c])
    }
  }
  return b
}
type Tally = { pixels: number; over12: number }
const totals = { inside: { pixels: 0, over12: 0 }, outside: { pixels: 0, over12: 0 } }, split = { tune: { inside: 0, outside: 0 }, 'held out': { inside: 0, outside: 0 } }
const lines: string[] = []
for (const t of HELD_PAIRS) {
  // What a redraw touched, from the frames alone (frame t - 1 moved by the backdrop's step), as street-extract.ts interp;
  // EXCL=plate takes the street run's plate instead.
  const previous = readBgr(t - 1), frame = readBgr(t)
  const behind = process.env.EXCL === 'plate' ? myBackdrop(t) : (() => { using m = matFromArray(H, W, CV_32FC3, previous), r = new Mat(), tr = matFromArray(2, 3, 6, [1, 0, -(info.path[t].dx - info.path[t - 1].dx), 0, 1, -(info.path[t].dy - info.path[t - 1].dy)]); warpAffine(m, r, tr, { width: W, height: H }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE); return r.data32F.slice() })()
  const { mask: redraw } = redrawnPixels(previous, frame, behind, W, H)
  using rm = matFromArray(H, W, CV_8UC1, redraw), grown = new Mat(), kernel = getStructuringElement(MORPH_ELLIPSE, { width: 9, height: 9 })
  dilate(rm, grown, kernel)
  const skip = grown.data.slice()
  for (let p = 0; p < N; p++) { const x = p % W, y = p / W | 0; if (x < 2 || y < 2 || x >= W - 2 || y >= H - 2) skip[p] = 1 }
  const rendered = renderPlate(plate, camera, t), out = rendered.data, inside = new Uint8Array(N), backdropAlpha = new Float32Array(N)
  const over = (layer: Float32Array, mark: 'cel' | 'backdrop' | 'plane') => {
    for (let p = 0; p < N; p++) {
      const a = Math.min(1, Math.max(0, layer[p * 4 + 3]))
      if (mark === 'backdrop') backdropAlpha[p] = a
      if (a < 1e-3) continue
      for (let c = 0; c < 3; c++) out[p * 3 + c] = layer[p * 4 + c] + (1 - a) * out[p * 3 + c]
      if (mark !== 'backdrop') inside[p] = 1
    }
  }
  for (const plane of planes) { const position = plane.path[t]; over(place(plane.image, position.dx + plane.atlas.x, position.dy + plane.atlas.y), plane.backdrop ? 'backdrop' : 'plane') }
  const position = camera.positions[t]
  for (const cel of cels) if (cel.first <= t - 1 && t - 1 <= cel.last) over(place(cel.image, position.dx + atlas.x + cel.x, position.dy + atlas.y + cel.y), 'cel')
  for (let p = 0; p < N; p++) if (backdropAlpha[p] < .99) inside[p] = 1
  const frameTally = { inside: { pixels: 0, over12: 0 }, outside: { pixels: 0, over12: 0 } }, part = TUNE.includes(t) ? split.tune : split['held out']
  const picture = views.has(t) ? new Uint8Array(N * 3) : null
  for (let p = 0; p < N; p++) {
    if (skip[p]) { if (picture) picture[p * 3] = picture[p * 3 + 1] = picture[p * 3 + 2] = 0; continue }
    const e = Math.max(Math.abs(out[p * 3] - frame[p * 3]), Math.abs(out[p * 3 + 1] - frame[p * 3 + 1]), Math.abs(out[p * 3 + 2] - frame[p * 3 + 2]))
    const where = inside[p] ? 'inside' : 'outside', bad = Number(e > 12)
    for (const tally of [totals[where], frameTally[where]] as Tally[]) { tally.pixels++; tally.over12 += bad }
    part[where] += bad
    if (picture) {
      const g = (frame[p * 3] + frame[p * 3 + 1] + frame[p * 3 + 2]) / 6
      picture[p * 3] = picture[p * 3 + 1] = picture[p * 3 + 2] = g
      if (inside[p]) picture[p * 3 + 1] = Math.min(255, g + 40)
      if (bad) picture.set(inside[p] ? [255, 40, 40] : [40, 120, 255], p * 3)
    }
  }
  if (picture) await writeRgb(`${pictures}/interp-baseline-${dir.split('/').filter(Boolean).at(-1)!.slice(0, 3)}-f${t}.png`, W, H, picture)
  lines.push(`${t - 1}->${t}: inside ${frameTally.inside.over12} over 12 of ${frameTally.inside.pixels}, outside ${frameTally.outside.over12} of ${frameTally.outside.pixels}`)
}
console.log(`${dir}: ${HELD_PAIRS.length} held pairs, pixels left out as in ${street}`)
console.log(`inside (not the sliding backdrop): ${totals.inside.over12} over 12 codes of ${totals.inside.pixels}; outside: ${totals.outside.over12} of ${totals.outside.pixels}; total ${totals.inside.over12 + totals.outside.over12}`)
console.log(`tune: inside ${split.tune.inside} outside ${split.tune.outside}; held out: inside ${split['held out'].inside} outside ${split['held out'].outside}`)
console.log(lines.join('\n'))
