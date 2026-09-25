import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import type { TranslationFit } from '../src/pixel-camera.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { packMask, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates } from '../src/pixel-refine.ts'
import { createPool, type Pool } from '../src/pixel-pool.ts'
import { measureScenePlanes, orderPlanes, promoteBackdrop, renderScene, rigidPaths } from '../src/pixel-rigid.ts'

let pool: Pool
before(async () => { await initOpenCV(); pool = await createPool(3) })
after(async () => { await pool.close() })

// A follow shot: the painting slides 4 px per frame behind a narrow character that holds still on screen,
// so it covers each point of the painting in 6 of the 30 frames. The silhouettes miss the character, as
// street-busy's missed its archer at frame 56.
const W = 240, H = 150, FRAMES = 30, SLIDE = 4
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const grain = (seed: number, cell: number) => {
  const next = random(seed), values = Float32Array.from({ length: 256 * 64 }, () => next() - .5)
  return (u: number, v: number) => {
    const gx = (u + 1000) / cell, gy = (v + 100) / cell, x0 = Math.floor(gx), y0 = Math.floor(gy), fx = gx - x0, fy = gy - y0
    const at = (x: number, y: number) => values[(((y % 64) + 64) % 64) * 256 + (((x % 256) + 256) % 256)]
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  }
}
// Smooth clouds, so that no motion test claims all of the sky, over textured ground.
const clouds = grain(4, 14), ground = grain(9, 3)
const painting = (u: number, v: number) => v < 60 ? [170 + 30 * clouds(u, v), 150 + 30 * clouds(u, v), 120 + 24 * clouds(u, v)] : [90 + 60 * ground(u, v), 110 + 60 * ground(u, v), 80 + 60 * ground(u, v)]
const character = (x: number, y: number) => Math.hypot((x - 120) / 12, (y - 100) / 30) <= 1
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(50 + t)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = character(x + .5, y + .5) ? [200, 150, 90] : painting(x + SLIDE * t, y)
    for (let k = 0; k < 3; k++) data[(y * W + x) * 3 + k] = c[k] + (next() - .5) * 1.2
  }
  return { width: W, height: H, data }
})
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async index => frames[index] }
const still = { dx: 0, dy: 0, residual: 0, samples: 0, iterations: 0 } as TranslationFit
const camera: MeasuredCamera = {
  width: W, height: H, positions: frames.map(() => ({ dx: 0, dy: 0 })), fits: frames.slice(1).map(() => still), coarse: [],
  motions: frames.slice(1).map(() => [{ ...still, blocks: 4 }, { ...still, dx: -SLIDE, blocks: 30 }]),
}
const silhouettes = (held: boolean): SceneSilhouettes => ({ width: W, height: H, options: { minimumArea: 200 }, frames: frames.map(() => {
  const mask = new Uint8Array(W * H)
  if (held) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) mask[y * W + x] = Number(character(x + .5, y + .5))
  return { packed: packMask(mask), area: 0, components: [] }
}) })

/** Of the painting shown in the character's rows, outside it, the fraction the rebuilt scene gets within 6 codes. */
async function backdropScore(held: boolean, median: boolean) {
  const drawn = silhouettes(held), planes = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)))
  const promoted = await promoteBackdrop(source, camera, planes, t => unpackMask(drawn.frames[t].packed, W * H))
  assert.ok(promoted.layers[0]?.backdrop, 'the sliding painting is the backdrop')
  const built = await buildScenePlates(source, camera, drawn, promoted.layers, { backdropMedian: median })
  let good = 0, total = 0
  for (let t = 4; t < FRAMES - 4; t++) {
    const rendered = renderScene(built.plate, camera, built.layers, t)
    for (let y = 72; y < 128; y++) for (let x = 8; x < W - 8; x++) {
      if (character(x + .5, y + .5) || Math.hypot((x - 120) / 15, (y - 100) / 33) <= 1) continue
      const p = y * W + x, truth = painting(x + SLIDE * t, y)
      total++
      good += Number(Math.max(...[0, 1, 2].map(k => Math.abs(rendered.data[p * 3 + k] - truth[k]))) < 6)
    }
  }
  return good / total
}

test('a character the silhouettes miss stays out of the backdrop trimmed around the median', async () => {
  const held = await backdropScore(true, false), mean = await backdropScore(false, false), median = await backdropScore(false, true)
  assert.ok(held > .95, `with the character held the painting rebuilds on ${(held * 100).toFixed(1)}%`)
  assert.ok(mean < .8, `missed, around the mean: ${(mean * 100).toFixed(1)}%`)
  assert.ok(median > .95, `missed, around the median: ${(median * 100).toFixed(1)}%`)
})

test('the backdrop plate made on worker threads matches the one made here to float rounding', async () => {
  const drawn = silhouettes(true), planes = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)))
  const promoted = await promoteBackdrop(source, camera, planes, t => unpackMask(drawn.frames[t].packed, W * H))
  await pool.setFrames(frames)
  const alone = (await buildScenePlates(source, camera, drawn, promoted.layers)).layers[0].plate!, shared = (await buildScenePlates(pool.source, camera, drawn, promoted.layers, { pool })).layers[0].plate!
  let counts = 0, largest = 0, drift = 0
  for (let a = 0; a < alone.count.length; a++) {
    if (alone.count[a] !== shared.count[a]) { counts++; continue }
    for (let c = 0; c < 3; c++) largest = Math.max(largest, Math.abs(alone.data[a * 3 + c] - shared.data[a * 3 + c]))
  }
  for (const [t, grid] of alone.drift!.frames.entries()) for (let i = 0; i < grid.length; i++) drift = Math.max(drift, Math.abs(grid[i] - shared.drift!.frames[t][i]))
  assert.ok(alone.count.some(n => n > 0) && alone.drift!.frames.length === FRAMES, 'a plate with its lighting')
  assert.ok(counts === 0, `${counts} pixels sampled a different number of times`)
  assert.ok(largest < .01 && drift < .01, `colors differ by up to ${largest}, drift by ${drift}`)
})

test('a plane measured on worker threads, a range of tests each, is the one measured here', async () => {
  await pool.setFrames(frames)
  const entries = orderPlanes(camera, rigidPaths(camera)), drawn = silhouettes(true)
  for (const options of [{}, { drawnBy: drawn }]) {
    const [alone] = await measureScenePlanes(source, camera, entries, options), [shared] = await measureScenePlanes(pool.source, camera, entries, { ...options, pool })
    for (const key of ['own', 'back', 'both', 'tested', 'cover', 'decided'] as const) {
      const a = alone[key], b = shared[key]
      assert.ok(a.length === b.length && a.every((v, i) => v === b[i]), `${'drawnBy' in options ? 'with the drawings' : 'alone'}: ${key} differs`)
    }
    assert.ok(alone.cover.some(v => v === 1), 'the plane has a cover')
  }
})
