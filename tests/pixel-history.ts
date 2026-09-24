import { readFile } from 'node:fs/promises'
import { frameOffset, type CameraPath, type WorldAtlas } from '../src/pixel-drawings.ts'

// Usage: node --import tsx tests/pixel-history.ts <dump directory> <camera.json> <frame> <x,y> [x,y ...]
// Every change event of the world pixel under each frame pixel: pair, flags (1 arrive, 2 leave, 4 change,
// 8 valued), luma before and after.
const [dump, cameraFile, frameText, ...points] = process.argv.slice(2)
const scene = JSON.parse(await readFile(`${dump}/scene.json`, 'utf8')) as { atlas: WorldAtlas; counts: number[] }
const camera = JSON.parse(await readFile(cameraFile, 'utf8')) as CameraPath
const bytes = await readFile(`${dump}/evidence.bin`), pairs: { indices: Uint32Array; flags: Uint8Array; before: Uint8Array; after: Uint8Array }[] = []
let at = 0
for (const n of scene.counts) {
  const indices = new Uint32Array(bytes.buffer.slice(bytes.byteOffset + at, bytes.byteOffset + at + n * 4)); at += n * 4
  const flags = bytes.subarray(at, at + n); at += n
  const before = bytes.subarray(at, at + n); at += n
  const after = bytes.subarray(at, at + n); at += n
  pairs.push({ indices, flags, before, after })
}
const frame = Number(frameText), offset = frameOffset(camera, scene.atlas, frame)
for (const point of points) {
  const [x, y] = point.split(',').map(Number), target = (y + offset.y) * scene.atlas.width + x + offset.x
  const events = pairs.flatMap((pair, i) => {
    let lo = 0, hi = pair.indices.length - 1
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (pair.indices[mid] < target) lo = mid + 1; else if (pair.indices[mid] > target) hi = mid - 1; else return [`${i}:${pair.flags[mid]}(${pair.before[mid]}>${pair.after[mid]})`] }
    return []
  })
  console.log(`${x},${y}`, events.join(' '))
}
