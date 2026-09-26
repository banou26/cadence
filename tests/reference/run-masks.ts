// Usage: node --import tsx tests/reference/run-masks.ts <run folder> <out dir> [first] [last]
// A scene run's animated masks: per frame, the pixels where any cel shown at that frame has alpha over one half
// (nearest atlas pixel through the run's camera), as tests/reference/score.ts reads a run.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { IMREAD_UNCHANGED, decodeImage, initOpenCV } from '@banou/opencv-wasm'
import { frameOffset } from '../../src/pixel-drawings.ts'
await initOpenCV()
const [run, out, a = '12', b = '97'] = process.argv.slice(2)
mkdirSync(out, { recursive: true })
const file = (await import('node:fs')).readdirSync(run).find(f => /^pixel-cels-.+\.json$/.test(f))!
const cels = JSON.parse(readFileSync(`${run}/${file}`, 'utf8')), atlas = cels.atlas, camera = { width: 1920, height: 1080, positions: cels.camera }
const shown = cels.cels.map((cel: any) => { using image = decodeImage(new Uint8Array(readFileSync(`${run}/${cel.file}`)), IMREAD_UNCHANGED); return { first: cel.first, last: cel.last, x: cel.atlas.x, y: cel.atlas.y, width: image.cols, height: image.rows, alpha: image.data16U.filter((_: number, k: number) => k % 4 === 3) } })
for (let t = Number(a); t <= Number(b); t++) {
  const offset = frameOffset(camera, atlas, t), mask = new Uint8Array(1920 * 1080)
  for (const cel of shown) {
    if (cel.first > t || cel.last < t) continue
    for (let v = 0; v < cel.height; v++) for (let u = 0; u < cel.width; u++) {
      if (cel.alpha[v * cel.width + u] <= 32767) continue
      const x = cel.x + u - offset.x, y = cel.y + v - offset.y
      if (x >= 0 && y >= 0 && x < 1920 && y < 1080) mask[y * 1920 + x] = 1
    }
  }
  writeFileSync(`${out}/f${t}.mask.bin`, mask)
}
