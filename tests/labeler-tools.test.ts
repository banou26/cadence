import { test } from 'node:test'
import assert from 'node:assert/strict'
import { bucketFill, inkMap } from '../labeler/app/bucket.ts'
import { carryUnchanged, copyLayer, exactOffsets, moveLabels, shiftBetween } from '../labeler/app/propagate.ts'

// A drawing held in the world moves left on screen as the camera pans right: a copy into the next frame must land
// where the world point is, not twice as far the wrong way (the first labeller shifted it by the camera step with
// the wrong sign, and a carried layer slid off the frame a few frames on).
test('copyLayer moves a held drawing with the camera', () => {
  const width = 20, height = 6, from = new Uint8Array(width * height), to = new Uint8Array(width * height)
  for (let y = 2; y < 4; y++) for (let x = 10; x < 13; x++) from[y * width + x] = 2
  // Frame s - 1 sees world x = frame x + 30; frame s, after the camera moved 4 to the right, world x = frame x + 34.
  const { indices } = copyLayer(from, { x: 30, y: 0 }, to, { x: 34, y: 0 }, width, height, 2, true)
  const xs = [...indices].map(p => p % width).sort((a, b) => a - b)
  assert.deepEqual([...new Set(xs)], [6, 7, 8])
  assert.equal(indices.length, 6)
})

test('carryUnchanged keeps a held drawing where nothing changed and drops what a redraw changed', () => {
  const width = 20, height = 10, atlasWidth = 40, atlasHeight = 10, from = new Uint8Array(width * height), to = new Uint8Array(width * height)
  for (let y = 2; y < 8; y++) for (let x = 4; x < 12; x++) from[y * width + x] = 3
  const changes = new Uint8Array(Math.ceil(atlasWidth * atlasHeight / 8))
  // A redraw: a solid 3x3 patch changed at world (10..12, 3..5), with frame s - 1 at offset 0 and frame s at offset 2.
  for (let v = 3; v <= 5; v++) for (let u = 10; u <= 12; u++) { const a = v * atlasWidth + u; changes[a >> 3] |= 128 >> (a & 7) }
  // A thin line of changes (the camera's sub-pixel phase along an edge) must not count.
  for (let v = 2; v < 8; v++) { const a = v * atlasWidth + 5; changes[a >> 3] |= 128 >> (a & 7) }
  const moved = carryUnchanged(from, { x: 0, y: 0 }, to, { x: 2, y: 0 }, width, height, 3, true, changes, atlasWidth, atlasHeight)
  assert.equal(moved.source, 48)
  assert.ok(moved.carried < moved.source && moved.carried > 30, `carried ${moved.carried}`)
  const world = [...moved.indices].map(p => ({ u: p % width + 2, v: Math.floor(p / width) }))
  assert.ok(!world.some(({ u, v }) => u === 11 && v === 4), 'the changed patch stays for the hand')
  assert.ok(world.some(({ u, v }) => u === 5 && v === 4), 'the thin line of phase changes is carried')
})

test('bucketFill takes a paint region with its outline and stops at the far side of the ink', () => {
  // A light square (200) inside a dark ink ring (30), inside a mid grey field (120).
  const width = 16, height = 16, rgba = new Uint8ClampedArray(width * height * 4)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const ring = Math.max(Math.abs(x - 8), Math.abs(y - 8)), v = ring <= 3 ? 200 : ring <= 4 ? 30 : 120, p = (y * width + x) * 4
    rgba[p] = rgba[p + 1] = rgba[p + 2] = v; rgba[p + 3] = 255
  }
  const frame = { width, height, rgba }, options = { tolerance: 18, ink: 80, claim: 5 }
  const fill = bucketFill(frame, inkMap(frame, options), 8, 8, options)
  const ring = (p: number) => Math.max(Math.abs(p % width - 8), Math.abs(Math.floor(p / width) - 8))
  assert.ok([...fill].every(p => ring(p) <= 4), 'nothing past the ink ring')
  assert.equal(fill.filter(p => ring(p) === 4).length, 32, 'the whole ink ring is claimed')
  assert.equal(fill.length, 49 + 32)
})

// The scene jumped a pixel between frames when each frame's offset was rounded before use: frames whose exact offsets
// are 12.4 and 16.6 are 4.2 apart, a shift of 4, while rounding each first gives 12 and 17, a shift of 5.
test('shiftBetween rounds the exact shift between two frames, not each frame', () => {
  const [a, b] = exactOffsets([{ dx: -10.4, dy: -.4 }, { dx: -14.6, dy: .4 }], { x: -2, y: -2 })
  assert.deepEqual(a, { x: 12.4, y: 2.4 })
  assert.ok(Math.abs(b.x - 16.6) < 1e-9 && Math.abs(b.y - 1.6) < 1e-9)
  assert.deepEqual(shiftBetween(a, b), { x: 4, y: -1 })
})

test('moveLabels moves a layer, frees where it was, and under protect leaves another layer be', () => {
  const width = 10, height = 4, labels = new Uint8Array(width * height).fill(1)
  for (let x = 2; x < 5; x++) labels[width + x] = 2
  labels[width + 6] = 3
  const moving = Int32Array.from([width + 2, width + 3, width + 4])
  const kept = moveLabels(labels, width, height, moving, 3, 0, 2, true)
  assert.deepEqual([...kept.labels.subarray(width, 2 * width)], [1, 1, 1, 1, 1, 2, 3, 2, 1, 1])
  assert.equal(kept.dropped, 1)
  const over = moveLabels(labels, width, height, moving, 3, 0, 2, false)
  assert.deepEqual([...over.labels.subarray(width, 2 * width)], [1, 1, 1, 1, 1, 2, 2, 2, 1, 1])
  assert.equal(over.dropped, 0)
  assert.equal(labels[width + 2], 2, 'the input is left as it was')
})
