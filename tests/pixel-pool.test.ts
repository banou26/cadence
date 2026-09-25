import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import { cameraPath } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { annotateScenery, buildLayerPlate, measureDrawingEvidence, sceneSilhouettes, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { createPool, splitRange, type Pool } from '../src/pixel-pool.ts'
import { growSilhouettes, refineSilhouettes } from '../src/pixel-refine.ts'

let pool: Pool
before(async () => { await initOpenCV(); pool = await createPool(3) })
after(async () => { await pool.close() })

// A pan over flat planks with a drawing redrawn on threes, walking 4 px per drawing.
const W = 160, H = 90, FRAMES = 13, PAN = 2.5
const plank = (u: number, v: number) => { const shade = 40 * (((Math.floor(u / 7) * 37 + Math.floor(v / 11) * 91) % 17) / 17 - .5); return [90 + shade, 80 + shade, 70 + shade] }
function color(u: number, v: number, t: number) {
  const cx = 60 + 4 * Math.floor(t / 3), r = Math.hypot(u - cx, v - 45)
  return r < 20 ? (r > 18 ? [24, 22, 30] : [200, 180, 150]) : plank(u, v)
}
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) data.set(color(x + PAN * t, y, t), (y * W + x) * 3)
  return { width: W, height: H, data }
})
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async t => frames[t] }
const camera = cameraPath(W, H, frames.slice(1).map(() => ({ dx: -PAN, dy: 0 })))

test('ranges cover every item once, in order', () => {
  assert.deepEqual(splitRange(0, 10, 3), [[0, 3], [3, 6], [6, 10]])
  assert.deepEqual(splitRange(2, 4, 5), [[2, 3], [3, 4]])
})

test('the evidence measured by workers, a range of pairs each, is the sequential evidence', async () => {
  await pool.setFrames(frames)
  const alone = await measureDrawingEvidence(source, camera, { rigid: [] }), shared = await measureDrawingEvidence(pool.source, camera, { rigid: [], pool })
  assert.ok(alone.pairs.length === FRAMES - 1 && shared.pairs.length === alone.pairs.length, `${shared.pairs.length} pairs`)
  assert.ok(alone.pairs.some(p => p.indices.length > 0), 'the drawing leaves events')
  for (const [k, pair] of alone.pairs.entries()) {
    const other = shared.pairs[k]
    for (const key of ['indices', 'flags', 'before', 'after'] as const) {
      const a = pair[key]!, b = other[key]!
      assert.ok(a.length === b.length && a.every((v, i) => v === b[i]), `pair ${k}: ${key} differs`)
    }
    assert.ok(alone.others[k].every((v, i) => v === shared.others[k][i]) && alone.othersBackward[k].every((v, i) => v === shared.othersBackward[k][i]), `pair ${k}: others differ`)
  }
  assert.deepEqual(shared.summaries, alone.summaries)
})

const sameFrames = (a: SceneSilhouettes, b: SceneSilhouettes, label: string) => {
  assert.ok(a.frames.length === b.frames.length, `${label}: ${b.frames.length} frames against ${a.frames.length}`)
  for (const [t, frame] of a.frames.entries()) assert.ok(frame.area === b.frames[t].area && frame.packed.every((v, i) => v === b.frames[t].packed[i]), `${label}: frame ${t} differs`)
}

test('silhouettes, carve and growth run by workers, a range of frames each, are the sequential ones', async () => {
  await pool.setFrames(frames)
  const evidence = await annotateScenery(source, await measureDrawingEvidence(source, camera, { rigid: [] }))
  const alone = await sceneSilhouettes(evidence, { minimumArea: 200, source }), shared = await sceneSilhouettes(evidence, { minimumArea: 200, source: pool.source, pool })
  assert.ok(alone.frames.some(f => f.area > 0), 'the drawing has silhouettes')
  sameFrames(alone, shared, 'silhouettes')
  const plate = await buildLayerPlate(source, camera, alone)
  const carved = await refineSilhouettes(source, camera, alone, plate), carvedShared = await refineSilhouettes(pool.source, camera, alone, plate, { pool })
  sameFrames(carved, carvedShared, 'carve')
  assert.deepEqual(carvedShared.carved, carved.carved)
  const grown = await growSilhouettes(source, camera, carved, plate), grownShared = await growSilhouettes(pool.source, camera, carved, plate, { pool })
  sameFrames(grown, grownShared, 'growth')
  assert.deepEqual(grownShared.grown, grown.grown)
})

test('the camera plate sampled by workers, a range of frames each, matches the sequential one to float rounding', async () => {
  await pool.setFrames(frames)
  const evidence = await measureDrawingEvidence(source, camera, { rigid: [] }), silhouettes = await sceneSilhouettes(await annotateScenery(source, evidence), { minimumArea: 200, source })
  const alone = await buildLayerPlate(source, camera, silhouettes, { evidence }), shared = await buildLayerPlate(pool.source, camera, silhouettes, { evidence, pool })
  let counts = 0, largest = 0, driftLargest = 0
  for (let a = 0; a < alone.count.length; a++) {
    if (alone.count[a] !== shared.count[a]) { counts++; continue }
    for (let c = 0; c < 3; c++) largest = Math.max(largest, Math.abs(alone.data[a * 3 + c] - shared.data[a * 3 + c]))
  }
  for (const [t, grid] of alone.drift!.frames.entries()) for (let i = 0; i < grid.length; i++) driftLargest = Math.max(driftLargest, Math.abs(grid[i] - shared.drift!.frames[t][i]))
  assert.ok(alone.count.some(n => n > 0), 'the plate saw something')
  assert.ok(counts === 0, `${counts} pixels sampled a different number of times`)
  assert.ok(largest < .01 && driftLargest < .01, `colors differ by up to ${largest}, drift by ${driftLargest}`)
})
