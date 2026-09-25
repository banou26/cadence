import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { measureDrawingEvidence, sceneSilhouettes, unpackMask, type PixelFrameSource } from '../src/pixel-layers.ts'

before(async () => { await initOpenCV() })

// A still camera over textured scenery. An outlined, flat-filled drawing holds for four frames, then the
// next drawing is the same one 60 px to the right, which the camera measurement reports as a three-block
// candidate motion of that pair, as street-busy's archer does at pair 54.
const W = 200, H = 120, FRAMES = 9, MOVE = 60, REDRAW = 3
const x0 = (t: number) => t > REDRAW ? 40 + MOVE : 40
function color(x: number, y: number, t: number): number[] {
  const fx = x - x0(t), fy = y - 30
  if (fx >= 0 && fx < 50 && fy >= 0 && fy < 60) return Math.min(fx, 49 - fx, fy, 59 - fy) < 2 ? [24, 22, 30] : [200, 190, 170]
  // Planks of flat paint, each its own shade, so that the pair's noise is measured on still flat scenery.
  const u = Math.floor(x / 7), v = Math.floor(y / 11), shade = 50 * (((u * 37 + v * 91) % 17) / 17 - .5)
  return [90 + shade, 80 + shade, 70 + shade]
}
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) data.set(color(x, y, t), (y * W + x) * 3)
  return { width: W, height: H, data }
})
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async t => frames[t] }
const still = { dx: 0, dy: 0 }, steps = Array.from({ length: FRAMES - 1 }, () => still)
const candidate = (dx: number, blocks: number) => ({ dx, dy: 0, residual: 1, samples: 1000, iterations: 3, blocks })
const camera = { ...cameraPath(W, H, steps), motions: steps.map((_, pair) => pair === REDRAW ? [candidate(0, 20), candidate(MOVE, 3)] : [candidate(0, 20)]) }

async function covered(options: Parameters<typeof measureDrawingEvidence>[2]) {
  const silhouettes = await sceneSilhouettes(await measureDrawingEvidence(source, camera, options))
  const t = REDRAW + 2, mask = unpackMask(silhouettes.frames[t].packed, W * H)
  let inside = 0, total = 0
  for (let y = 30; y < 90; y++) for (let x = x0(t); x < x0(t) + 50; x++) { total++; inside += mask[y * W + x] }
  return inside / total
}

test('a redraw that moves the drawing is not explained by its own displacement', async () => {
  // Every candidate explains: the move absorbs the redraw and the second drawing has no ink.
  const loose = await covered({})
  // Only the scene's rigid layers explain, and there are none.
  const strict = await covered({ rigid: [] })
  assert.ok(loose < .2, `with every candidate the drawing is ${(loose * 100).toFixed(1)}% inside`)
  assert.ok(strict > .97, `with the rigid layers only the drawing is ${(strict * 100).toFixed(1)}% inside`)
})
