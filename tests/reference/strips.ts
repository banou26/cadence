import { readFile } from 'node:fs/promises'
import { CV_8UC3, FONT_HERSHEY_SIMPLEX, IMREAD_UNCHANGED, LINE_8, decodeImage, initOpenCV, matFromArray, putText } from '@banou/opencv-wasm'
import { writePreview } from '../../src/io.ts'
// Usage: node --import tsx tests/reference/strips.ts <reference directory> <frame,...> [layer,...]
// One strip per layer of the hand made reference: its cut on each key frame (tests/reference/sheet.ts's
// cuts/f<frame>-<layer>.png) side by side over a checkerboard, each placed at its own box's size and titled with
// the frame, so a layer that loses a part or takes one of another shows against its neighbours. Writes
// <reference>/sheets/strip-<layer>.png.
await initOpenCV()
const [reference, frameText, layerText = 'woman,girl,green,red,armored,hood'] = process.argv.slice(2)
const frames = frameText.split(',').map(Number), index = JSON.parse(await readFile(`${reference}/cuts/cuts.json`, 'utf8'))
for (const layer of layerText.split(',')) {
  const cuts: { t: number; width: number; height: number; data: Uint16Array }[] = []
  for (const t of frames) {
    if (!index[`f${t}-${layer}`]) continue
    using image = decodeImage(new Uint8Array(await readFile(`${reference}/cuts/f${t}-${layer}.png`)), IMREAD_UNCHANGED)
    cuts.push({ t, width: image.cols, height: image.rows, data: image.data16U.slice() })
  }
  if (!cuts.length) continue
  const gap = 8, top = 26, W = cuts.reduce((n, c) => n + c.width + gap, gap), H = Math.max(...cuts.map(c => c.height)) + top + gap, image = new Uint8Array(W * H * 3).fill(20)
  let x0 = gap
  for (const cut of cuts) {
    for (let y = 0; y < cut.height; y++) for (let x = 0; x < cut.width; x++) {
      const k = (y * cut.width + x) * 4, a = cut.data[k + 3] / 65535, back = ((x >> 3) + (y >> 3)) % 2 ? 90 : 60
      for (let c = 0; c < 3; c++) image[((top + y) * W + x0 + x) * 3 + c] = Math.round(cut.data[k + c] / 257 * a + back * (1 - a))
    }
    x0 += cut.width + gap
  }
  using mat = matFromArray(H, W, CV_8UC3, image)
  x0 = gap
  for (const cut of cuts) { putText(mat, `f${cut.t}`, { x: x0 + 2, y: 18 }, FONT_HERSHEY_SIMPLEX, .55, [255, 255, 255, 0], 1, LINE_8); x0 += cut.width + gap }
  await writePreview(`${reference}/sheets/strip-${layer}.png`, W, H, mat.data.slice())
  console.log(`${layer}: ${cuts.length} key frames, ${W}x${H}`)
}
