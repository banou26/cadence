import { readFile } from 'node:fs/promises'
// Usage: node --import tsx tests/pixel-rows-cover.ts <dump directory> <frame>
// Per band of rows, the share of the frame each dumped plane covers, and leaves undecided, at one frame.
const [dir, frameText = '80'] = process.argv.slice(2), frame = Number(frameText)
const planes = JSON.parse(await readFile(`${dir}/rigid.json`, 'utf8')), scene = JSON.parse(await readFile(`${dir}/scene.json`, 'utf8')), { width, height } = scene
for (const [k, plane] of planes.entries()) {
  const bytes = await readFile(`${dir}/rigid-${k}.bin`), size = plane.atlas.width * plane.atlas.height, position = plane.path.positions[frame]
  const ox = -Math.round(position.dx) - plane.atlas.x, oy = -Math.round(position.dy) - plane.atlas.y, bands: string[] = []
  for (let y0 = 0; y0 < height; y0 += 120) {
    let covered = 0, undecided = 0, n = 0
    for (let y = y0; y < Math.min(height, y0 + 120); y++) for (let x = 0; x < width; x++) {
      const a = (y + oy) * plane.atlas.width + x + ox
      n++; covered += bytes[a]; undecided += 1 - bytes[size + a]
    }
    bands.push(`${y0}:${(100 * covered / n).toFixed(0)}/${(100 * undecided / n).toFixed(0)}`)
  }
  console.log(`plane ${k}${plane.backdrop ? ' backdrop' : plane.camera ? ' camera' : ''} speed ${plane.depth?.toFixed(2)}: covered/undecided % by rows ${bands.join(' ')}`)
}
