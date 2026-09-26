import { test } from 'node:test'
import assert from 'node:assert/strict'
import { bucketFill, inkMap } from '../labeler/app/bucket.ts'
import { flowDefaults, flowLayer } from '../labeler/app/flow.ts'
import { carryUnchanged, copyLayer, exactOffsets, moveLabels, carryShift, spreadLayer } from '../labeler/app/propagate.ts'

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

// A carry rounds a sub-pixel camera shift to a whole pixel. Rounding each step's shift (25.3 to 25) lost 0.3 of a
// pixel a frame, and along market-pan's pan the carried layer drifted 4 pixels off the drawing; kept on the world's
// grid, the chain of carries lands where one carry from the first frame would.
test('carryShift keeps a chain of carries within a pixel of the world', () => {
  const exact = exactOffsets(Array.from({ length: 21 }, (_, t) => ({ dx: -25.3 * t - .2, dy: .45 * t })), { x: -2, y: -2 })
  let x = 0, y = 0
  for (let t = 1; t <= 20; t++) { const s = carryShift(exact[t - 1], exact[t]); x += s.x; y += s.y }
  assert.ok(Math.abs(x - (exact[20].x - exact[0].x)) < 1, `the chain moved ${x} for ${exact[20].x - exact[0].x}`)
  assert.ok(Math.abs(y - (exact[20].y - exact[0].y)) < 1, `the chain moved ${y} for ${exact[20].y - exact[0].y}`)
  assert.deepEqual(carryShift(exact[0], exact[20]), { x, y })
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

// A drawing redrawn a few pixels over between two frames: the plain copy leaves the old place labelled and the new
// one bare, the patch-matched carry follows the drawing. Where the change map says nothing changed, the plain copy
// stands as it was.
test('flowLayer follows a redrawn drawing and leaves what held as copied', () => {
  const width = 64, height = 48, seed = { v: 7 }, noise = () => (seed.v = (seed.v * 1103515245 + 12345) & 0x7fffffff) % 200 + 28
  const background = Array.from({ length: width * height }, noise)
  const paint = (left: number) => {
    const rgba = new Uint8Array(width * height * 4)
    for (let p = 0; p < width * height; p++) {
      const x = p % width, y = (p - x) / width, inside = x >= left && x < left + 14 && y >= 12 && y < 34
      const edge = inside && (x === left || x === left + 13 || y === 12 || y === 33)
      const v = edge ? 10 : inside ? 230 : background[p]
      rgba[p * 4] = v; rgba[p * 4 + 1] = inside && !edge ? 90 : v; rgba[p * 4 + 2] = v; rgba[p * 4 + 3] = 255
    }
    return { width, height, rgba }
  }
  const from = paint(20), to = paint(24), labels = new Uint8Array(width * height).fill(1)
  for (let y = 12; y < 34; y++) for (let x = 20; x < 34; x++) labels[y * width + x] = 4
  const held = new Uint8Array(width * height)
  for (let p = 0; p < width * height; p++) held[p] = Number(from.rgba[p * 4] === to.rgba[p * 4] && from.rgba[p * 4 + 1] === to.rgba[p * 4 + 1])
  const { mask } = flowLayer(from, labels, to, { x: 0, y: 0 }, 4, held, { ...flowDefaults, margin: 8 })
  let wrong = 0
  for (let p = 0; p < width * height; p++) { const x = p % width, y = (p - x) / width; if (mask[p] !== Number(x >= 24 && x < 38 && y >= 12 && y < 34)) wrong++ }
  assert.ok(wrong <= 4, `${wrong} pixels wrong, the plain copy has ${2 * 4 * 22}`)
  const still = flowLayer(from, labels, from, { x: 0, y: 0 }, 4, new Uint8Array(width * height).fill(1))
  assert.deepEqual([...still.mask], [...labels].map(v => Number(v === 4)))
})

// A shadow labelled on one frame is added to another frame of the pan where it still lies, to the sub-pixel, and not
// where the next drawing walked over it (the owner had left the ground shadows out on some frames).
test('spreadLayer adds a held part to another frame of the pan and leaves what changed there', () => {
  const width = 60, height = 30, world = (u: number, v: number) => 120 + 60 * Math.sin(u * .45) * Math.cos(v * .3)
  const render = (offset: number, cover: boolean) => {
    const rgba = new Uint8Array(width * height * 4)
    for (let p = 0; p < width * height; p++) {
      const x = p % width, y = (p - x) / width, u = x + offset, covered = cover && u >= 30 && u < 36 && y >= 10 && y < 20
      rgba[p * 4] = rgba[p * 4 + 1] = rgba[p * 4 + 2] = covered ? 20 : world(u, y); rgba[p * 4 + 3] = 255
    }
    return { width, height, rgba }
  }
  // Frame a shows world u at x + 10, frame b at x + 13.4.
  const a = render(10, false), b = render(13.4, true), labels = new Uint8Array(width * height).fill(1), picked: number[] = []
  for (let y = 10; y < 20; y++) for (let x = 14; x < 30; x++) { labels[y * width + x] = 2; picked.push(y * width + x) }
  const exact = { x: 3.4, y: 0 }, shift = carryShift({ x: 10, y: 0 }, { x: 13.4, y: 0 })
  const { indices } = spreadLayer(a, labels, Int32Array.from(picked), b, new Uint8Array(width * height).fill(1), shift, exact, 2, 12, true)
  const worlds = [...indices].map(q => q % width + 13)
  assert.ok(worlds.length > 60, `${worlds.length} px spread`)
  assert.ok(worlds.every(u => u < 30 || u >= 36), 'nothing where the drawing covers it')
  assert.ok(worlds.some(u => u >= 36) && worlds.some(u => u < 30), 'both sides of it are taken')
})
