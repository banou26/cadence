import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { closeByDisc } from '../src/pixel-refine.ts'

before(async () => { await initOpenCV() })

/** Closing by a disc the slow way: every offset within the radius and a half, the frame's outside neither mask nor gap. */
function bruteClose(mask: Uint8Array, width: number, height: number, radius: number): Uint8Array {
  const reach = (radius + .5) ** 2, span = Math.ceil(radius + .5), dilated = new Uint8Array(mask.length), out = new Uint8Array(mask.length)
  const around = (x: number, y: number, each: (q: number) => boolean) => {
    for (let dy = -span; dy <= span; dy++) for (let dx = -span; dx <= span; dx++) {
      const qx = x + dx, qy = y + dy
      if (dx * dx + dy * dy > reach || qx < 0 || qy < 0 || qx >= width || qy >= height) continue
      if (each(qy * width + qx)) return true
    }
    return false
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) dilated[y * width + x] = Number(around(x, y, q => !!mask[q]))
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) out[y * width + x] = Number(!around(x, y, q => !dilated[q]))
  return out
}

test('closing by a disc from two distance transforms matches the brute force one', () => {
  let seed = 11
  const next = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32
  const width = 90, height = 70
  for (const radius of [2, 6, 11]) {
    // Blobs with gaps between them, some touching the frame's edges.
    const mask = new Uint8Array(width * height), blobs = Array.from({ length: 7 }, () => ({ x: next() * width, y: next() * height, r: 3 + next() * 9 }))
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) mask[y * width + x] = Number(blobs.some(b => Math.hypot(x - b.x, y - b.y) < b.r))
    const fast = closeByDisc(mask, width, height, radius), slow = bruteClose(mask, width, height, radius)
    let differ = 0
    for (let p = 0; p < mask.length; p++) differ += Number(fast[p] !== slow[p])
    assert.ok(differ === 0, `radius ${radius}: ${differ} pixels differ`)
  }
  assert.ok(closeByDisc(new Uint8Array(40), 8, 5, 3).every(v => v === 0), 'an empty mask stays empty')
  assert.ok(closeByDisc(new Uint8Array(40).fill(1), 8, 5, 3).every(v => v === 1), 'a full mask stays full')
})
