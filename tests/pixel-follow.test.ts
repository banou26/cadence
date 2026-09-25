import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import type { TranslationFit } from '../src/pixel-camera.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { packMask, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates, refineSilhouettes } from '../src/pixel-refine.ts'
import { measureScenePlanes, orderPlanes, promoteBackdrop, rigidPaths } from '../src/pixel-rigid.ts'

before(async () => { await initOpenCV() })

// A follow shot, as street-busy: the camera holds on a still character while the whole background painting
// slides behind it, 4 px per frame, darkening 18 codes over the shot. The painting has cloudy sky above a
// textured ground, so its sky is smooth enough that no motion test claims all of it.
const W = 240, H = 150, FRAMES = 24, SLIDE = 4, DARKEN = 18
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const grain = (seed: number, cell: number) => {
  const next = random(seed), values = Float32Array.from({ length: 256 * 64 }, () => next() - .5)
  return (u: number, v: number) => {
    const gx = (u + 1000) / cell, gy = (v + 100) / cell, x0 = Math.floor(gx), y0 = Math.floor(gy), fx = gx - x0, fy = gy - y0
    const at = (x: number, y: number) => values[(((y % 64) + 64) % 64) * 256 + (((x % 256) + 256) % 256)]
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  }
}
const clouds = grain(4, 14), ground = grain(9, 3)
function painting(u: number, v: number, t: number): number[] {
  const dark = DARKEN * t / (FRAMES - 1), s = v < 70 ? 30 * clouds(u, v) : 60 * ground(u, v)
  return v < 70 ? [170 + s - dark, 150 + s - dark, 120 + s * .8 - dark] : [90 + s - dark, 110 + s - dark, 80 + s - dark]
}
/** The character: an outlined ellipse, redrawn on threes a little wider or narrower, holding still on screen. */
const cel = (t: number) => ({ cx: 120, cy: 105, rx: 26 + (Math.floor(t / 3) % 2), ry: 34 })
function frame(x: number, y: number, t: number): number[] {
  const d = cel(t), r = Math.hypot((x - d.cx) / d.rx, (y - d.cy) / d.ry)
  if (r <= 1) return (1 - r) * Math.min(d.rx, d.ry) < 2 ? [25, 22, 30] : [200, 150, 90]
  return painting(x + SLIDE * t, y, t)
}
const frames: PixelFrame[] = Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(50 + t)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = [0, 0, 0]
    for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) { const s = frame(x + sx, y + sy, t); for (let k = 0; k < 3; k++) c[k] += s[k] / 4 }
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
// The silhouettes hold the character and, as street-busy's flood does, a blob of the sky above it.
const blob = (x: number, y: number) => x >= 96 && x < 144 && y >= 22 && y < 76
const character = (x: number, y: number, t: number) => { const d = cel(t); return Math.hypot((x + .5 - d.cx) / d.rx, (y + .5 - d.cy) / d.ry) <= 1 }
const silhouettes: SceneSilhouettes = { width: W, height: H, options: { minimumArea: 200 }, frames: frames.map((_, t) => {
  const mask = new Uint8Array(W * H)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) mask[y * W + x] = Number(character(x, y, t) || blob(x, y))
  return { packed: packMask(mask), area: 0, components: [] }
}) }
const drawn = (t: number) => unpackMask(silhouettes.frames[t].packed, W * H)

test('in a follow shot the sliding painting is the backdrop, and a flood over its sky carves at any depth', async () => {
  const planes = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)))
  assert.deepEqual(planes.map(p => !!p.backdrop), [false], 'the painting is measured as a plane sliding over a still plate')
  const promoted = await promoteBackdrop(source, camera, planes, drawn)
  assert.ok(promoted.layers[0].backdrop && promoted.won[0] > .3, `painting promoted, share ${promoted.share.map(v => v.toFixed(3)).join(' ')}, won ${promoted.won.map(v => v.toFixed(3)).join(' ')}`)
  const { plate, layers } = await buildScenePlates(source, camera, silhouettes, promoted.layers)
  const carved = await refineSilhouettes(source, camera, silhouettes, plate, { layers, minimumArea: 200 })
  let deep = 0, deepCarved = 0, body = 0, bodyKept = 0
  for (const t of [4, 11, 19]) {
    const kept = unpackMask(carved.frames[t].packed, W * H)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x
      if (blob(x, y) && !character(x, y, t) && x >= 106 && x < 134 && y >= 32 && y < 66) { deep++; deepCarved += 1 - kept[p] }
      if (character(x, y, t)) { body++; bodyKept += kept[p] }
    }
  }
  assert.ok(deepCarved / deep > .9, `the sky blob's inside carved ${(deepCarved / deep).toFixed(4)}`)
  assert.ok(bodyKept / body > .95, `the character kept ${(bodyKept / body).toFixed(4)}`)
})
