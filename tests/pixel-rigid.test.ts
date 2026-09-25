import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import type { TranslationFit } from '../src/pixel-camera.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { buildLayerPlate, measureDrawingEvidence, packMask, sceneSilhouettes, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates, refineRigidScene } from '../src/pixel-refine.ts'
import { buildRigidPlate, matteRigidLayer, measureRigidCover, measureScenePlanes, orderPlanes, promoteBackdrop, refineRigidCover, renderCover, renderScene, rigidPaths, type RigidLayer } from '../src/pixel-rigid.ts'

before(async () => { await initOpenCV() })

// A static camera over a sky that slowly darkens and textured scenery, a forest sliding left at SLIDE px
// per frame in front of it, and a cel held in front of both for the whole shot.
const W = 320, H = 200, FRAMES = 30, SLIDE = 4.3
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
const blobs = (() => {
  const next = random(7)
  return Array.from({ length: 160 }, () => ({ x: next() * 340 - 10, y: 90 + next() * 120, r: 6 + next() * 14, v: [next() * 120 + 60, next() * 120 + 60, next() * 120 + 60] }))
})()
function scenery(x: number, y: number, t: number): number[] {
  // The sky darkens faster than its own gradient carries it along the slide, so no gap pixel holds still in the layer.
  if (y < 90) return [150 + y * .4 + 2 * Math.sin(x / 60) - .25 * t, 130 + y * .3 - .25 * t, 110 - .25 * t]
  const c = [100, 110, 120]
  for (const b of blobs) {
    const d = Math.hypot(x - b.x, y - b.y) / b.r
    if (d < 1) { const w = (1 - d * d) ** 2; for (let k = 0; k < 3; k++) c[k] += (b.v[k] - 100) * w * .7 }
  }
  return c
}
/** Painterly value noise on a 5 px grid of the layer. */
const grain = (() => {
  const next = random(23), columns = 120, rows = 44, values = Float32Array.from({ length: columns * rows }, () => next() * 60 - 30)
  return (u: number, v: number) => {
    const gx = (u + 50) / 5, gy = v / 5, x0 = Math.floor(gx), y0 = Math.floor(gy), fx = gx - x0, fy = gy - y0
    const at = (x: number, y: number) => values[(((y % rows) + rows) % rows) * columns + (((x % columns) + columns) % columns)]
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  }
})()
/** Irregularly spaced trees, as a periodic forest would line up with the test baselines. */
const trees = (() => {
  const next = random(41), out: { center: number; top: number }[] = []
  for (let center = 20; center < 520; center += 50 + next() * 34) out.push({ center, top: 58 + next() * 30 })
  return out
})()
/** A small piece of the layer far from any other paint, much smaller than a tree. */
const bush = (u: number, v: number) => Math.hypot((u - 250) / 12, (v - 30) / 8) <= 1
/** A shrub between two trees, leaving gaps of smooth sky narrower than the baselines' displacement. */
const shrub = (u: number, v: number) => Math.hypot((u - 248) / 12, (v - 76) / 9) <= 1
/** Layer coordinates: textured trees with a flat patch inside each trunk, and the bush. */
const flatPatch = (u: number, v: number) => v > 140 && v < 170 && Math.abs(u - trees.reduce((a, b) => Math.abs(b.center - u) < Math.abs(a.center - u) ? b : a).center) < 8
function forest(u: number, v: number): number[] | undefined {
  const { center, top } = trees.reduce((a, b) => Math.abs(b.center - u) < Math.abs(a.center - u) ? b : a)
  if (bush(u, v) || shrub(u, v)) { const s = grain(u + 90, v); return [60 + s, 90 + s * .7, 50 + s * .5] }
  if (v < top || Math.abs(u - center) > (v - top) * .42) return undefined
  if (v > 140 && v < 170 && Math.abs(u - center) < 8) return [38, 62, 48]
  const s = grain(u, v)
  return [45 + s, 75 + s * .8, 55 + s * .6]
}
const inCel = (x: number, y: number) => Math.hypot((x - 170) / 42, (y - 150) / 36) <= 1
function scene(x: number, y: number, t: number): number[] {
  if (inCel(x, y)) return Math.hypot((x - 170) / 42, (y - 150) / 36) > .94 ? [25, 22, 30] : [200, 150, 90]
  return forest(x + SLIDE * t, y) ?? scenery(x, y, t)
}
function frameAt(t: number): PixelFrame {
  const data = new Float32Array(W * H * 3), next = random(500 + t)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = [0, 0, 0]
    for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
      const s = scene(x + sx, y + sy, t)
      for (let k = 0; k < 3; k++) c[k] += s[k] / 4
    }
    for (let k = 0; k < 3; k++) data[(y * W + x) * 3 + k] = c[k] + (next() - .5) * 1.2
  }
  return { width: W, height: H, data }
}
const frames = Array.from({ length: FRAMES }, (_, t) => frameAt(t))
const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async index => frames[index] }
const still = { dx: 0, dy: 0, residual: 0, samples: 0, iterations: 0 } as TranslationFit
const camera: MeasuredCamera = {
  width: W, height: H, positions: frames.map(() => ({ dx: 0, dy: 0 })), fits: frames.slice(1).map(() => still), coarse: [],
  motions: frames.slice(1).map(() => [{ ...still, blocks: 4 }, { ...still, dx: -SLIDE, blocks: 20 }]),
}

const none = packMask(new Uint8Array(W * H)), cel = new Uint8Array(W * H)
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) cel[y * W + x] = Number(inCel(x + .5, y + .5))
const nothing: SceneSilhouettes = { width: W, height: H, options: {}, frames: frames.map(() => ({ packed: none, area: 0, components: [] })) }
const drawn: SceneSilhouettes = { width: W, height: H, options: {}, frames: frames.map(() => ({ packed: packMask(cel), area: 0, components: [] })) }
/**
 * Asserts two records hold the same values field by field, reporting the first differing entry of an
 * array: a failing deepEqual on arrays this large builds a diff that exhausts memory.
 */
function assertSame(actual: object, expected: object, label = '') {
  const a = actual as Record<string, unknown>, b = expected as Record<string, unknown>
  assert.deepEqual(Object.keys(a).sort(), Object.keys(b).sort(), `${label} fields`)
  for (const key of Object.keys(b)) {
    const x = a[key], y = b[key]
    if (ArrayBuffer.isView(x) && ArrayBuffer.isView(y)) {
      const u = x as unknown as ArrayLike<number>, v = y as unknown as ArrayLike<number>
      let first = u.length === v.length ? -1 : Math.min(u.length, v.length)
      for (let i = 0; first < 0 && i < u.length; i++) if (!Object.is(u[i], v[i])) first = i
      assert.equal(first, -1, `${label}.${key} first differs at ${first}: ${u[first]} against ${v[first]}`)
    } else if (x && y && typeof x === 'object' && typeof y === 'object' && !Array.isArray(y)) assertSame(x, y, `${label}.${key}`)
    else assert.deepEqual(x, y, `${label}.${key}`)
  }
}
/** The cover, then the camera plate outside it, then the cover without what that plate explains. */
async function refined(layer: RigidLayer, silhouettes = nothing, exclude?: () => Uint8Array) {
  const plate = await buildLayerPlate(source, camera, silhouettes, { covers: t => [renderCover(layer, t, true)] })
  return refineRigidCover(source, camera, plate, layer, { exclude })
}

test('a sliding rigid layer gets a cover of its own paint, tolerating a drawing held in front and slowly changing sky', async () => {
  const found = rigidPaths(camera)
  assert.equal(found.length, 1)
  const layer = await measureRigidCover(source, camera, found[0])
  // Truth per atlas pixel, where at least four tests saw it in both of their frames.
  let paint = 0, hit = 0, isolated = 0, isolatedHit = 0, falsePaint = 0, gaps = 0, skyGaps = 0, skyFalse = 0
  const { atlas, cover } = layer, observed = new Uint8Array(cover.length)
  // Tests that see the layer point in both of their frames, outside the cel and inside the layer's search.
  for (const [k, baseline] of layer.baselines.entries()) for (let t = 0; t + baseline < FRAMES; t += [2, 2, 4][k]) {
    const shift = SLIDE * baseline, offset = -Math.round(layer.path.positions[t].dx) - atlas.x
    for (let y = 2; y < H - 3; y++) for (let x = Math.ceil(shift + 1.5); x < W - 3; x++) {
      if (!inCel(x + .5, y + .5) && !inCel(x + .5 - shift, y + .5)) observed[y * atlas.width + x + offset]++
    }
  }
  for (let y = 4; y < H - 4; y++) for (let a = 4; a < atlas.width - 4; a++) {
    const i = y * atlas.width + a
    if (observed[i] < 4) continue
    const u = a + atlas.x + .5, v = y + .5, truth = forest(u, v) !== undefined
    // Antialiased edges belong to either answer.
    if ([-1, 1].some(du => (forest(u + du, v) !== undefined) !== truth) || [-1, 1].some(dv => (forest(u, v + dv) !== undefined) !== truth)) continue
    if (truth && flatPatch(u, v)) continue
    if (truth && bush(u, v)) { isolated++; isolatedHit += cover[i] } else if (truth) { paint++; hit += cover[i] } else { gaps++; falsePaint += cover[i]; if (v < 90) { skyGaps++; skyFalse += cover[i] } }
  }
  // Without the drawings known, paint the held cel hides in one frame of most tests reads as changing
  // scenery, and narrow smooth gaps between paint read as flat paint until the camera plate is known.
  assert.ok(hit / paint > .9, `paint recall ${(hit / paint).toFixed(4)}`)
  assert.ok(falsePaint / gaps < .015, `gaps covered ${(falsePaint / gaps).toFixed(4)}`)
  assert.ok(skyFalse / skyGaps < .015, `sky covered ${(skyFalse / skyGaps).toFixed(4)}`)
  assert.ok(isolated > 200 && isolatedHit / isolated > .9, `bush recall ${(isolatedHit / isolated).toFixed(4)} of ${isolated}`)
})

test('tracing other planes back changes nothing when they hold still', async () => {
  const [found] = rigidPaths(camera), plain = await measureRigidCover(source, camera, found), traced = await measureRigidCover(source, camera, found, { arrival: true })
  for (const key of ['cover', 'decided', 'own', 'back', 'both', 'tested'] as const) assertSame({ [key]: traced[key] }, { [key]: plain[key] })
})

test('with no plane behind the camera\'s, the scene\'s planes are the sliding layers measured as before', async () => {
  const [found] = rigidPaths(camera), [scene] = await measureScenePlanes(source, camera, orderPlanes(camera, [found])), plain = await measureRigidCover(source, camera, found)
  for (const key of ['cover', 'decided', 'own', 'back', 'both', 'tested', 'baselines', 'depth'] as const) assertSame({ [key]: scene[key] }, { [key]: plain[key] })
  assert.ok(!scene.camera && !scene.backdrop)
  assert.deepEqual(await measureScenePlanes(source, camera, []), [])
})

test('a forest sliding over a still sky is a layer over the plate, not the backdrop', async () => {
  const [found] = rigidPaths(camera), planes = await measureScenePlanes(source, camera, orderPlanes(camera, [found]))
  const promoted = await promoteBackdrop(source, camera, planes, () => cel)
  assert.ok(promoted.layers === planes, 'nothing promoted')
  // The still sky ties nearly everywhere: only paint the cover missed decides, and it is too little to count.
  assert.ok(promoted.won[0] < .2, `pixels the forest's motion wins off its cover ${promoted.won[0].toFixed(3)}`)
})

test('a second pass that skips the held drawing finds the paint beside it, the enclosed flat patches, and no narrow gaps', async () => {
  const [found] = rigidPaths(camera), layer = await refined(await measureRigidCover(source, camera, found, { exclude: () => cel }), drawn, () => cel), { atlas, cover } = layer
  let paint = 0, hit = 0, flat = 0, flatHit = 0, gaps = 0, falsePaint = 0
  for (let y = 4; y < H - 4; y++) for (let a = 4; a < atlas.width - 4; a++) {
    const i = y * atlas.width + a, u = a + atlas.x + .5, v = y + .5, truth = forest(u, v) !== undefined
    if (layer.tested[i] - layer.back[i] < 4) continue
    if ([-1, 1].some(du => (forest(u + du, v) !== undefined) !== truth) || [-1, 1].some(dv => (forest(u, v + dv) !== undefined) !== truth)) continue
    if (truth && flatPatch(u, v)) { flat++; flatHit += cover[i] } else if (truth) { paint++; hit += cover[i] } else { gaps++; falsePaint += cover[i] }
  }
  assert.ok(hit / paint > .98, `paint recall ${(hit / paint).toFixed(4)}`)
  assert.ok(flatHit / flat > .95, `flat recall ${(flatHit / flat).toFixed(4)}`)
  assert.ok(falsePaint / gaps < .004, `gaps covered ${(falsePaint / gaps).toFixed(4)}`)
})

test('the scene of camera plate and rigid layer reproduces the frames outside the held drawing', async () => {
  const [found] = rigidPaths(camera), layer: RigidLayer = await refined(await measureRigidCover(source, camera, found, { exclude: () => cel }), drawn, () => cel)
  layer.plate = await buildRigidPlate(source, layer, () => cel)
  const plate = await buildLayerPlate(source, camera, drawn, { covers: t => [renderCover(layer, t, true)] })
  let checked = 0, wrong = 0
  for (const t of [3, 14, 26]) {
    const rendered = renderScene(plate, camera, [layer], t), v = frames[t].data
    for (let y = 6; y < H - 6; y++) for (let x = 6; x < W - 6; x++) {
      const p = y * W + x
      if (!rendered.known[p] || Math.hypot((x + .5 - 170) / 42, (y + .5 - 150) / 36) < 1.15) continue
      checked++
      wrong += Number(Math.max(...[0, 1, 2].map(c => Math.abs(v[p * 3 + c] - rendered.data[p * 3 + c]))) > 8)
    }
  }
  assert.ok(checked > 3 * W * H * .6, `checked ${checked}`)
  assert.ok(wrong / checked < .02, `wrong ${(wrong / checked).toFixed(4)}`)
})

test('with one sliding layer, the scene\'s plates are the camera plate, the layer\'s plate and its matte as before', async () => {
  const [found] = rigidPaths(camera), layer = await measureRigidCover(source, camera, found, { exclude: () => cel })
  const covers = (t: number) => [renderCover(layer, t, true)], exclude = (t: number) => unpackMask(drawn.frames[t].packed, W * H)
  const plate = await buildLayerPlate(source, camera, drawn, { covers }), own = await buildRigidPlate(source, layer, exclude)
  const matte = await matteRigidLayer(source, camera, plate, { ...layer, plate: own }, { exclude })
  const scene = await buildScenePlates(source, camera, drawn, [layer])
  assertSame(scene.plate, plate, 'plate')
  assertSame(scene.layers[0].plate!, own, 'layer plate')
  assertSame(scene.layers[0].matte!, matte, 'matte')
  assert.ok(layer.plate === undefined, 'the layers given are left as they were')
  // The camera plate's own knobs reach it.
  const tuned = await buildScenePlates(source, camera, drawn, [layer], { margin: 5, floor: 2, mattes: false })
  assertSame(tuned.plate, await buildLayerPlate(source, camera, drawn, { covers, margin: 5, floor: 2 }), 'tuned plate')
})

test('with one sliding layer, the second pass drops the same cover as before', async () => {
  const [found] = rigidPaths(camera), first = await measureRigidCover(source, camera, found)
  const expected = await refined(await measureRigidCover(source, camera, found, { exclude: () => cel }), drawn, () => cel)
  const { layers } = await refineRigidScene(source, camera, drawn, [first])
  assertSame({ cover: layers[0].cover }, { cover: expected.cover })
})

test('a redrawn cel in front of the sliding forest is the only drawing: forest edges crossing scenery are not ink', async () => {
  // The cel from the other tests, redrawn every three frames with its fill a little different each time.
  const redrawn = frames.map((frame, t) => {
    const data = frame.data.slice(), shift = Math.floor(t / 3) * 3
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const was = inCel(x + .5, y + .5), now = Math.hypot((x + .5 - 170 - shift) / 42, (y + .5 - 150) / 36)
      if (!was && now > 1) continue
      const p = (y * W + x) * 3, c = now > 1 ? forest(x + .5 + SLIDE * t, y + .5) ?? scenery(x + .5, y + .5, t) : now > .94 ? [25, 22, 30] : [200, 150, 90]
      for (let k = 0; k < 3; k++) data[p + k] = c[k]
    }
    return { ...frame, data }
  })
  const shot: PixelFrameSource = { ...source, frame: async index => redrawn[index] }
  const [found] = rigidPaths(camera), layer = await measureRigidCover(shot, camera, found)
  const evidence = await measureDrawingEvidence(shot, camera, { rigid: [layer] })
  const silhouettes = await sceneSilhouettes(evidence, { minimumArea: 200 })
  let outside = 0, inside = 0, covered = 0
  for (const t of [4, 13, 22]) {
    const mask = unpackMask(silhouettes.frames[t].packed, W * H), shift = Math.floor(t / 3) * 3
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const r = Math.hypot((x + .5 - 170 - shift) / 42, (y + .5 - 150) / 36)
      if (r < .9) { inside++; covered += mask[y * W + x] } else if (r > 1.2) outside += mask[y * W + x]
    }
  }
  assert.ok(covered / inside > .97, `cel covered ${(covered / inside).toFixed(4)}`)
  assert.ok(outside < 3 * W * H * .01, `silhouette outside the cel ${outside}`)
})

test('the rim of the sliding layer is unmixed from the scenery behind it, and the scene is known and right there', async () => {
  const [found] = rigidPaths(camera), layer: RigidLayer = await refined(await measureRigidCover(source, camera, found, { exclude: () => cel }), drawn, () => cel)
  layer.plate = await buildRigidPlate(source, layer, () => cel)
  const plate = await buildLayerPlate(source, camera, drawn, { covers: t => [renderCover(layer, t, true)] })
  const matte = await matteRigidLayer(source, camera, plate, layer, { exclude: () => cel })
  // True coverage of each rim atlas pixel, from 4 x 4 samples of the layer.
  let error = 0, solved = 0
  for (let a = 0; a < matte.slot.length; a++) {
    const k = matte.slot[a]
    if (k < 0 || !matte.identified[k]) continue
    const u = a % layer.atlas.width + layer.atlas.x, v = Math.floor(a / layer.atlas.width) + layer.atlas.y
    let inside = 0
    for (let sy = 0; sy < 4; sy++) for (let sx = 0; sx < 4; sx++) inside += Number(forest(u + (sx + .5) / 4, v + (sy + .5) / 4) !== undefined)
    error += Math.abs(matte.alpha[k] - inside / 16); solved++
  }
  assert.ok(solved > 1000, `solved ${solved}`)
  assert.equal(solved, matte.solved)
  assert.ok(error / solved < .05, `alpha error ${(error / solved).toFixed(4)}`)
  // On the rim, the scene with the matte is known where it was not. A hard edge is resampled onto the atlas
  // and back, which alone costs several codes, hence 12.
  let rim = 0, before = 0, after = 0, right = 0
  for (const t of [3, 14, 26]) {
    const plain = renderScene(plate, camera, [layer], t), matted = renderScene(plate, camera, [{ ...layer, matte }], t), v = frames[t].data
    const offset = -Math.round(layer.path.positions[t].dx) - layer.atlas.x
    for (let y = 6; y < H - 6; y++) for (let x = 6; x < W - 6; x++) {
      const p = y * W + x, k = matte.slot[(y - layer.atlas.y) * layer.atlas.width + x + offset]
      if (k < 0 || Math.hypot((x + .5 - 170) / 42, (y + .5 - 150) / 36) < 1.15) continue
      rim++; before += plain.known[p]; after += matted.known[p]
      if (matted.known[p]) right += Number(Math.max(...[0, 1, 2].map(c => Math.abs(v[p * 3 + c] - matted.data[p * 3 + c]))) <= 12)
    }
  }
  assert.ok(after > before + rim * .3, `rim known ${before} then ${after} of ${rim}`)
  assert.ok(right / after > .9, `rim within 12 codes ${(right / after).toFixed(4)}`)
})

test('a layer the camera stage finds twice on some pairs is still one layer, measured on nearly every pair', () => {
  // Stretches of 12 pairs, one or two candidates a fraction of a pixel apart, then 8 pairs without the layer,
  // longer than linking bridges: every stretch starts new tracks, none on half the pairs.
  const next = random(77), motions = Array.from({ length: 60 }, (_, pair) => {
    const found = pair % 20 >= 12 ? [] : pair % 2 ? [{ ...still, dx: -5.1 + (next() - .5) * .1, blocks: 12 }, { ...still, dx: -5.35, blocks: 8 }] : [{ ...still, dx: -5.2, blocks: 10 }]
    return [{ ...still, blocks: 20 }, ...found]
  })
  const shot = { ...camera, positions: Array.from({ length: 61 }, () => ({ dx: 0, dy: 0 })), fits: motions.map(() => still), motions }
  const found = rigidPaths(shot)
  assert.equal(found.length, 1, `layers ${found.length}`)
  assert.ok(found[0].measured >= 36, `measured on ${found[0].measured} pairs`)
  for (const step of found[0].steps) assert.ok(Math.abs(step.dx + 5.2) < .2, `step ${step.dx}`)
})
