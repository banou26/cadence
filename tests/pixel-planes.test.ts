import assert from 'node:assert/strict'
import { before, test } from 'node:test'
import { initOpenCV } from '@banou/opencv-wasm'
import type { TranslationFit } from '../src/pixel-camera.ts'
import { cameraPath, worldAtlas } from '../src/pixel-drawings.ts'
import type { PixelFrame } from '../src/pixel-frame.ts'
import { packMask, rigidRim, unpackMask, type MeasuredCamera, type PixelFrameSource, type SceneSilhouettes } from '../src/pixel-layers.ts'
import { buildScenePlates, refineRigidScene, refineSilhouettes } from '../src/pixel-refine.ts'
import { measurePlaneCover, measureScenePlanes, orderPlanes, pathSpeed, renderCover, renderPlane, renderScene, rigidPaths, type RigidLayer, type RigidOptions } from '../src/pixel-rigid.ts'

before(async () => { await initOpenCV() })

// A pan over three planes, as in long-pan: the camera's own plane is textured trunks with gaps, moving
// 7 px per frame; behind it bushes with gaps move 4 px per frame; behind those a textured backdrop moves
// 1.8 px per frame and fills everything.
export const W = 320, H = 180, FRAMES = 36, NEAR = 7, MIDDLE = 4, FAR = 1.8
const random = (seed: number) => () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 2 ** 32 }
/** Value noise on a `cell` px grid, for painterly texture. */
const grain = (seed: number, cell: number, amplitude: number) => {
  const next = random(seed), columns = 160, rows = 40, values = Float32Array.from({ length: columns * rows }, () => (next() - .5) * 2 * amplitude)
  return (u: number, v: number) => {
    const gx = (u + 400) / cell, gy = (v + 40) / cell, x0 = Math.floor(gx), y0 = Math.floor(gy), fx = gx - x0, fy = gy - y0
    const at = (x: number, y: number) => values[(((y % rows) + rows) % rows) * columns + (((x % columns) + columns) % columns)]
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy
  }
}
const bark = grain(3, 4, 34), leaves = grain(5, 6, 30), far = grain(9, 9, 26)
/** Trunks of irregular widths and spacing, in the camera plane's own coordinates. */
const trunks = (() => {
  const next = random(12), out: { x: number; half: number }[] = []
  for (let x = 10; x < 700; x += 44 + next() * 40) out.push({ x, half: 9 + next() * 9 })
  return out
})()
const trunkIn = (list: { x: number; half: number }[]) => (u: number) => list.some(t => Math.abs(u - t.x) < t.half)
export const trunk = trunkIn(trunks)
/** Bushes in the middle plane's coordinates: blobs on the lower two thirds. */
const bushes = (() => {
  const next = random(21), out: { x: number; y: number; r: number }[] = []
  for (let x = 0; x < 520; x += 26 + next() * 30) out.push({ x, y: 80 + next() * 80, r: 16 + next() * 18 })
  return out
})()
export const bush = (u: number, v: number) => bushes.some(b => Math.hypot(u - b.x, (v - b.y) * 1.3) < b.r)
/** The backdrop in its own coordinates: a smooth ramp with slow texture. */
export const backdropColor = (u: number, v: number) => { const s = far(u, v); return [150 + s + v * .2, 140 + s * .8, 120 + s * .6] }
/** A defocused trunk: a smooth dark cylinder, no texture for any motion test to hold on to. */
export const flatTrunk = (u: number) => u > 300 && u < 460
const sceneWith = (isTrunk: (u: number) => boolean, flat = (_: number) => false) => (x: number, y: number, t: number): number[] => {
  const near = x + NEAR * t, middle = x + MIDDLE * t, back = x + FAR * t
  if (flat(near)) { const s = 12 * Math.sin(Math.PI * (near - 300) / 160); return [38 + s, 34 + s, 44 + s] }
  if (isTrunk(near)) { const s = bark(near, y); return [70 + s, 60 + s * .9, 50 + s * .8] }
  if (bush(middle, y)) { const s = leaves(middle, y); return [60 + s * .6, 120 + s, 70 + s * .7] }
  return backdropColor(back, y)
}
export const scene = sceneWith(trunk)
export { sceneWith, trunkIn, trunks }
/** A defocused trunk in the camera's plane whose edges fade over 12 px, over a scene with no other trunk near it. */
export const softAlpha = (u: number) => { const ramp = (v: number) => Math.min(1, Math.max(0, v / 12)); const a = ramp(u - 300) * ramp(460 - u); return a * a * (3 - 2 * a) }
const clear = trunkIn(trunks.filter(t => t.x + t.half < 285 || t.x - t.half > 475))
export const clearScene = sceneWith(clear)
export const softScene = (x: number, y: number, t: number): number[] => {
  const near = x + NEAR * t, a = softAlpha(near), behind = clearScene(x, y, t)
  if (a <= 0) return behind
  const s = 12 * Math.sin(Math.PI * (near - 300) / 160), paint = [38 + s, 34 + s, 44 + s]
  return behind.map((v, k) => paint[k] * a + v * (1 - a))
}
export const softTrunk = (u: number) => clear(u) || softAlpha(u) > 0
export const render = (at: (x: number, y: number, t: number) => number[]): PixelFrame[] => Array.from({ length: FRAMES }, (_, t) => {
  const data = new Float32Array(W * H * 3), next = random(600 + t)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const c = [0, 0, 0]
    for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) {
      const s = at(x + sx, y + sy, t)
      for (let k = 0; k < 3; k++) c[k] += s[k] / 4
    }
    for (let k = 0; k < 3; k++) data[(y * W + x) * 3 + k] = c[k] + (next() - .5) * 1.2
  }
  return { width: W, height: H, data }
})
export const frames = render(scene)
export const source: PixelFrameSource = { count: FRAMES, width: W, height: H, frame: async index => frames[index] }
const still = { dx: 0, dy: 0, residual: 0, samples: 0, iterations: 0 } as TranslationFit
/** The camera stage's result for this shot: the camera is the trunks, and both other planes were found on every pair. */
export const camera: MeasuredCamera = {
  width: W, height: H, positions: frames.map((_, t) => ({ dx: -NEAR * t, dy: 0 })), fits: frames.slice(1).map(() => ({ ...still, dx: -NEAR })), coarse: [],
  motions: frames.slice(1).map(() => [{ ...still, dx: -NEAR, blocks: 12 }, { ...still, dx: -MIDDLE, blocks: 10 }, { ...still, dx: -FAR, blocks: 16 }]),
}

test('the multi-plane synthetic shows each plane where the nearer ones leave gaps', () => {
  let trunkPixels = 0, bushPixels = 0, farPixels = 0
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x + .5 + NEAR * 10
    if (trunk(u)) trunkPixels++; else if (bush(x + .5 + MIDDLE * 10, y + .5)) bushPixels++; else farPixels++
  }
  // Every plane has a real share of the frame, so a scene that gets any one of them wrong is visibly wrong.
  for (const [name, n] of [['trunks', trunkPixels], ['bushes', bushPixels], ['backdrop', farPixels]] as const) assert.ok(n > W * H * .12, `${name} ${n}`)
})

const found = rigidPaths(camera)
export const middle = found.find(f => Math.abs(f.steps[0].dx + MIDDLE) < .5)!, backdrop = found.find(f => Math.abs(f.steps[0].dx + FAR) < .5)!
/** The camera's own plane measured against the two planes behind it. */
export const cameraPlane = (options: RigidOptions = {}) => measurePlaneCover(source, { path: camera, measured: FRAMES - 1 }, [middle.path, backdrop.path], options)
/**
 * Cover recall on the trunk pixels a plane decided, cover on its decided gap pixels, and cover on the
 * decided pixels of `narrow` gaps, leaving out the antialiased edge pixels.
 */
export function trunkScore(plane: RigidLayer, isTrunk = trunk, narrowGap = (_: number) => false) {
  const { atlas, cover, decided } = plane
  let trunks = 0, hit = 0, gaps = 0, wrong = 0, narrow = 0, filled = 0
  for (let y = 0; y < atlas.height; y++) for (let a = 0; a < atlas.width; a++) {
    const u = a + atlas.x + .5, truth = isTrunk(u), i = y * atlas.width + a
    if (!decided[i] || isTrunk(u - 1) !== truth || isTrunk(u + 1) !== truth) continue
    if (truth) { trunks++; hit += cover[i] } else if (narrowGap(u)) { narrow++; filled += cover[i] } else { gaps++; wrong += cover[i] }
  }
  return { recall: hit / trunks, gaps: wrong / gaps, narrow: filled / narrow }
}

test('the camera plane\'s paint is found up to its leading edges while the planes behind it move', async () => {
  // Paint lands where other scenery was, and that scenery moved on with its own plane: the destination
  // check has to follow it there, or every trunk pixel whose destination showed a gap reads as scenery.
  const { recall, gaps } = trunkScore(await cameraPlane({ arrival: true }))
  assert.ok(recall > .95, `trunk recall ${recall.toFixed(4)}`)
  assert.ok(gaps < .006, `gaps covered ${gaps.toFixed(4)}`)
})

/** Cover recall on the bush pixels a plane decided and cover on its decided gap pixels, leaving out the antialiased edge pixels. */
export function bushScore(plane: RigidLayer) {
  const { atlas, cover, decided } = plane
  let bushes = 0, hit = 0, gaps = 0, wrong = 0
  for (let y = 1; y < atlas.height - 1; y++) for (let a = 0; a < atlas.width; a++) {
    const u = a + atlas.x + .5, v = y + atlas.y + .5, truth = bush(u, v), i = y * atlas.width + a
    if (!decided[i] || [[-1, 0], [1, 0], [0, -1], [0, 1]].some(([du, dv]) => bush(u + du, v + dv) !== truth)) continue
    if (truth) { bushes++; hit += cover[i] } else { gaps++; wrong += cover[i] }
  }
  return { recall: hit / bushes, gaps: wrong / gaps }
}

test('a plane behind a nearer one is measured where it shows', async () => {
  // The trunks hide a third of the frame. Skipping every test whose destinations any trunk covers leaves the
  // bushes too few tests; skipping only where the bushes themselves are hidden keeps the rest.
  const front = await cameraPlane({ arrival: true })
  const plane = await measurePlaneCover(source, middle, [camera, backdrop.path], { arrival: true, occluders: t => renderCover(front, t, true) })
  const { recall, gaps } = bushScore(plane)
  assert.ok(recall > .8, `bush recall ${recall.toFixed(4)}`)
  assert.ok(gaps < .04, `gaps covered ${gaps.toFixed(4)}`)
})

test('planes slower than the camera and moving its way lie behind its own plane, the slowest as the backdrop', () => {
  const pan = (dx: number, dy = 0) => ({ path: cameraPath(W, H, Array.from({ length: 20 }, () => ({ dx, dy }))), measured: 20 })
  const describe = (entries: ReturnType<typeof orderPlanes>) => entries.map(e => `${e.backdrop ? 'backdrop ' : e.camera ? 'camera ' : ''}${pathSpeed(e.path).toFixed(2)}`)
  // long-pan: the trunks are the camera's plane and two planes slide behind them.
  assert.deepEqual(describe(orderPlanes(pan(-22.6).path, [pan(-8.85), pan(-5.13)])), ['backdrop 5.13', '8.85', 'camera 22.60'])
  // street-busy: a still camera and a forest sliding in front of its plate.
  assert.deepEqual(describe(orderPlanes(pan(0).path, [pan(-4.3)])), ['4.30'])
  // A plane moving against the pan moves on its own, and one as fast as the camera is not farther.
  assert.deepEqual(describe(orderPlanes(pan(-10).path, [pan(3), pan(-4)])), ['backdrop 4.00', 'camera 10.00', '3.00'])
  assert.deepEqual(describe(orderPlanes(pan(-10).path, [pan(3), pan(-10, 0)])), ['3.00', '10.00'])
  const camera = orderPlanes(pan(-10).path, [pan(-4)])[1]
  assert.deepEqual(Object.keys(camera.path).sort(), ['height', 'positions', 'width'])
})

test('the scene\'s planes are measured front to back: the camera\'s plane in full, the bushes where it leaves them visible', async () => {
  const layers = await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera)))
  assert.deepEqual(layers.map(l => l.backdrop ? 'backdrop' : l.camera ? 'camera' : 'plane'), ['backdrop', 'plane', 'camera'])
  assert.ok(layers[0].cover.every(v => v === 1) && layers[0].decided.every(v => v === 1))
  const trunks = trunkScore(layers[2]), bushes = bushScore(layers[1])
  assert.ok(trunks.recall > .95 && trunks.gaps < .006, `trunks ${JSON.stringify(trunks)}`)
  assert.ok(bushes.recall > .8 && bushes.gaps < .04, `bushes ${JSON.stringify(bushes)}`)
})

test('evidence rims come from the sliding planes alone, not the camera\'s own plane or the backdrop', () => {
  const path = cameraPath(40, 30, [{ dx: 0, dy: 0 }]), atlas = worldAtlas(path), size = atlas.width * atlas.height
  const plane = (box: [number, number, number, number], flags: Partial<RigidLayer> = {}): RigidLayer => {
    const cover = new Uint8Array(size), none = new Uint16Array(size)
    for (let y = box[1]; y < box[3]; y++) for (let x = box[0]; x < box[2]; x++) cover[(y - atlas.y) * atlas.width + x - atlas.x] = 1
    return { path, atlas, measured: 1, depth: 0, baselines: [], own: none, back: none, both: none, tested: none, cover, decided: new Uint8Array(size).fill(1), ...flags }
  }
  const backdrop = plane([-2, -2, 42, 32], { backdrop: true }), middle = plane([5, 5, 15, 20]), own = plane([20, 8, 34, 26], { camera: true })
  assert.deepEqual(rigidRim([backdrop, middle, own], 0, 1), rigidRim([middle], 0, 1))
  assert.ok(rigidRim([backdrop, own], 0, 1).every(v => v === 0))
  // Control: the same cover as an ordinary plane does have a rim.
  const { camera: _, ...plain } = own
  assert.notDeepEqual(rigidRim([backdrop, middle, plain], 0, 1), rigidRim([middle], 0, 1))
})

const none = packMask(new Uint8Array(W * H))
export const nothing: SceneSilhouettes = { width: W, height: H, options: {}, frames: frames.map(() => ({ packed: none, area: 0, components: [] })) }
/** Per frame: the share of pixels the scene knows, and the share of those off the frame by more than `tolerance` codes. */
export function sceneScore(plate: Parameters<typeof renderScene>[0], layers: RigidLayer[], frame: number, tolerance = 8, shot = frames) {
  const rendered = renderScene(plate, camera, layers, frame), pixels = shot[frame].data
  let known = 0, wrong = 0
  for (let p = 0; p < W * H; p++) {
    if (!rendered.known[p]) continue
    known++
    if (Math.max(...[0, 1, 2].map(c => Math.abs(rendered.data[p * 3 + c] - pixels[p * 3 + c]))) > tolerance) wrong++
  }
  return { known: known / (W * H), wrong: wrong / known }
}
/** The share of a backdrop plate's pixels seen at least three times that lie within `tolerance` codes of the backdrop. */
export function backdropScore(layer: RigidLayer, tolerance = 8) {
  const { atlas } = layer, plate = layer.plate!
  let seen = 0, close = 0
  for (let y = 0; y < atlas.height; y++) for (let a = 0; a < atlas.width; a++) {
    const i = y * atlas.width + a
    if (plate.count[i] < 3) continue
    const u = a + atlas.x, v = y + atlas.y, truth = [0, 0, 0]
    for (const [sx, sy] of [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]) { const c = backdropColor(u + sx, v + sy); for (let k = 0; k < 3; k++) truth[k] += c[k] / 4 }
    seen++
    if (Math.max(...[0, 1, 2].map(k => Math.abs(plate.data[i * 3 + k] - truth[k]))) <= tolerance) close++
  }
  return close / seen
}
/** Identified alphas of the camera plane's rim against the trunks' coverage of each pixel, from the two samples a row of the frames takes. */
export function trunkMatteScore(layer: RigidLayer) {
  const { atlas } = layer, matte = layer.matte!
  let solved = 0, error = 0
  for (let a = 0; a < matte.slot.length; a++) {
    const k = matte.slot[a]
    if (k < 0 || !matte.identified[k]) continue
    const u = atlas.x + a % atlas.width
    solved++; error += Math.abs(matte.alpha[k] - (Number(trunk(u + .25)) + Number(trunk(u + .75))) / 2)
  }
  return { solved, error: error / solved }
}

test('the scene composites back to front, each plate from where nothing nearer hides it', async () => {
  const { plate, layers } = await buildScenePlates(source, camera, nothing, await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera))))
  assert.ok(plate.count.every(n => n === 0), 'with a backdrop no pixel shows the camera plate')
  for (const frame of [3, 17, 30]) {
    const { known, wrong } = sceneScore(plate, layers, frame)
    assert.ok(known > .68 && wrong < .03, `frame ${frame}: known ${known.toFixed(4)}, wrong ${wrong.toFixed(4)}`)
  }
  const backdrop = backdropScore(layers[0])
  assert.ok(backdrop > .9, `backdrop within 8 codes ${backdrop.toFixed(4)}`)
  // Each plane alone, stacked back to front, is the scene.
  const scene = renderScene(plate, camera, layers, 17), stacked = new Float32Array(W * H * 3)
  for (const layer of layers) {
    const { rgba, unknown } = renderPlane(layer, 17)
    for (let p = 0; p < W * H; p++) { const a = Math.min(1, Math.max(0, rgba[p * 4 + 3])); if (!unknown[p] && a >= 1e-3) for (let c = 0; c < 3; c++) stacked[p * 3 + c] = rgba[p * 4 + c] + (1 - a) * stacked[p * 3 + c] }
  }
  let largest = 0
  for (let p = 0; p < W * H; p++) if (scene.known[p]) for (let c = 0; c < 3; c++) largest = Math.max(largest, Math.abs(stacked[p * 3 + c] - scene.data[p * 3 + c]))
  assert.ok(largest < 1e-3, `planes stacked alone differ from the scene by ${largest}`)
  const matte = trunkMatteScore(layers[2])
  assert.ok(matte.solved > 5000 && matte.error < .03, `camera matte ${JSON.stringify(matte)}`)
})

test('a silhouette over the planes behind carves to any depth, over the camera\'s own scenery only near its edge', async () => {
  // A false silhouette held in every frame: the scenery shows through it, and a real drawing held still in
  // the camera's coordinates would match the camera's plane as well as the trunks do.
  // Narrow enough that every point behind it shows beside it in a third of the frames.
  const box = (x: number, y: number) => x >= 140 && x < 180 && y >= 60 && y < 170, depth = (x: number, y: number) => Math.min(x - 140, 179 - x, y - 60, 169 - y)
  const mask = new Uint8Array(W * H)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) mask[y * W + x] = Number(box(x, y))
  const held: SceneSilhouettes = { ...nothing, frames: frames.map(() => ({ packed: packMask(mask), area: 40 * 110, components: [] })) }
  const { plate, layers } = await buildScenePlates(source, camera, held, await measureScenePlanes(source, camera, orderPlanes(camera, rigidPaths(camera))))
  const carved = await refineSilhouettes(source, camera, held, plate, { layers, minimumArea: 200 })
  // Frames where trunks fill between a third and two thirds of the box's deep columns.
  for (const frame of [5, 12, 20, 31]) {
    // Scenery that stays under the box for the whole shot is never seen, and nothing can carve it.
    const kept = unpackMask(carved.frames[frame].packed, W * H), { known } = renderScene(plate, camera, layers, frame)
    let gaps = 0, gapsCarved = 0, trunks = 0, trunksKept = 0
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (!box(x, y) || depth(x, y) < 8 || !known[y * W + x]) continue
      const u = x + .5 + NEAR * frame, edge = trunk(u - 1) !== trunk(u) || trunk(u + 1) !== trunk(u)
      if (edge) continue
      if (trunk(u)) { trunks++; trunksKept += kept[y * W + x] } else { gaps++; gapsCarved += 1 - kept[y * W + x] }
    }
    assert.ok(gapsCarved / gaps > .8, `frame ${frame}: gaps carved ${(gapsCarved / gaps).toFixed(4)}`)
    assert.ok(trunksKept / trunks > .95, `frame ${frame}: trunks kept ${(trunksKept / trunks).toFixed(4)}`)
  }
})

// The same shot with one more trunk 4 px from each neighbor: narrow gaps the cover's closing pulls in.
const narrowTrunk = trunkIn([...trunks, { x: 283.5, half: 10.5 }]), narrowGap = (u: number) => (u > 269 && u < 273) || (u > 294 && u < 298)
const narrowFrames = render(sceneWith(narrowTrunk)), narrowSource: PixelFrameSource = { ...source, frame: async index => narrowFrames[index] }

test('the second pass drops the narrow gaps the camera cover\'s closing pulled in, against the planes behind', async () => {
  const first = await buildScenePlates(narrowSource, camera, nothing, await measureScenePlanes(narrowSource, camera, orderPlanes(camera, rigidPaths(camera))))
  const before = trunkScore(first.layers[2], narrowTrunk, narrowGap)
  // Control: the first pass does fill them, from paint on both sides.
  assert.ok(before.narrow > .8, `narrow gaps in the first pass ${before.narrow.toFixed(4)}`)
  const second = await refineRigidScene(narrowSource, camera, nothing, first.layers)
  assert.deepEqual(second.layers.map(l => l.backdrop ? 'backdrop' : l.camera ? 'camera' : 'plane'), ['backdrop', 'plane', 'camera'])
  const after = trunkScore(second.layers[2], narrowTrunk, narrowGap)
  assert.ok(after.narrow < .1, `narrow gaps after the second pass ${after.narrow.toFixed(4)}`)
  assert.ok(after.recall > .95 && after.gaps < .006, `trunks after the second pass ${JSON.stringify(after)}`)
  for (const frame of [3, 17, 30]) {
    const was = sceneScore(first.plate, first.layers, frame, 8, narrowFrames), now = sceneScore(second.plate!, second.layers, frame, 8, narrowFrames)
    assert.ok(now.wrong < was.wrong * .7, `frame ${frame}: wrong ${now.wrong.toFixed(4)} after, ${was.wrong.toFixed(4)} before`)
  }
})

// The same shot with a defocused trunk 160 px wide: smooth inside, wider than the camera plane's longest
// test shift, and as tall as the frame, so neither the tests nor hole filling can call its inside paint.
export const wideTrunk = trunkIn([...trunks, { x: 380, half: 80 }])
export const wideFrames = render(sceneWith(wideTrunk, flatTrunk)), wideSource: PixelFrameSource = { ...source, frame: async index => wideFrames[index] }
function flatScore(plane: RigidLayer) {
  const { atlas, cover } = plane
  let flat = 0, hit = 0, gaps = 0, wrong = 0
  for (let y = 0; y < atlas.height; y++) for (let a = 0; a < atlas.width; a++) {
    const u = a + atlas.x + .5, i = y * atlas.width + a
    if (flatTrunk(u - 1) && flatTrunk(u + 1)) { flat++; hit += cover[i] } else if (!wideTrunk(u - 1) && !wideTrunk(u) && !wideTrunk(u + 1) && plane.decided[i]) { gaps++; wrong += cover[i] }
  }
  return { flat: hit / flat, gaps: wrong / gaps }
}

test('the second pass claims the inside of a smooth trunk wider than every test shift', async () => {
  const first = await buildScenePlates(wideSource, camera, nothing, await measureScenePlanes(wideSource, camera, orderPlanes(camera, rigidPaths(camera))))
  const before = flatScore(first.layers[2])
  // Control: the first pass leaves most of it to the planes behind.
  assert.ok(before.flat < .6, `flat trunk in the first pass ${before.flat.toFixed(4)}`)
  const second = await refineRigidScene(wideSource, camera, nothing, first.layers), after = flatScore(second.layers[2])
  assert.ok(after.flat > .9, `flat trunk after the second pass ${after.flat.toFixed(4)}`)
  assert.ok(after.gaps < .01, `gaps covered after the second pass ${after.gaps.toFixed(4)}`)
  assert.ok(second.claimed[2] > 10000 && second.claimed[0] === 0, `claimed ${second.claimed.join(', ')}`)
  for (const frame of [2, 8, 14]) {
    const { wrong } = sceneScore(second.plate!, second.layers, frame, 8, wideFrames)
    assert.ok(wrong < .04, `frame ${frame}: wrong ${wrong.toFixed(4)}`)
  }
})

// The defocused trunk: its edges fade over 12 px, so its rim is a ramp of alphas, not one pixel.
const softFrames = render(softScene), softSource: PixelFrameSource = { ...source, frame: async index => softFrames[index] }
const softTruth = (u: number) => (softAlpha(u + .25) + softAlpha(u + .75)) / 2
/** Mean alpha error over the camera plane's ramp pixels, and the share of ramp pixels the scene rebuilds within 3 codes. */
function rampScore(plate: Parameters<typeof renderScene>[0], layers: RigidLayer[]) {
  const { atlas, cover, matte } = layers[2]
  let n = 0, error = 0
  for (let y = 2; y < atlas.height - 2; y++) for (let a = 0; a < atlas.width; a++) {
    const u = a + atlas.x, t = softTruth(u), i = y * atlas.width + a
    if (t <= 0 || t >= 1) continue
    const k = matte ? matte.slot[i] : -1
    n++; error += Math.abs((k >= 0 && matte!.alpha[k] >= 0 ? matte!.alpha[k] : cover[i]) - t)
  }
  let pixels = 0, within3 = 0
  for (const frame of [4, 12, 20]) {
    const rendered = renderScene(plate, camera, layers, frame), v = softFrames[frame].data
    for (let y = 2; y < H - 2; y++) for (let x = 0; x < W; x++) {
      const t = softTruth(x + NEAR * frame), p = y * W + x
      if (t <= 0 || t >= 1 || !rendered.known[p]) continue
      pixels++; within3 += Number(Math.max(...[0, 1, 2].map(c => Math.abs(v[p * 3 + c] - rendered.data[p * 3 + c]))) <= 3)
    }
  }
  return { alpha: error / n, within3: within3 / pixels }
}

test('a defocused rim is solved across its ramp against plates with the nearer planes peeled off', async () => {
  const first = await buildScenePlates(softSource, camera, nothing, await measureScenePlanes(softSource, camera, orderPlanes(camera, rigidPaths(camera))))
  const { layers } = await refineRigidScene(softSource, camera, nothing, first.layers)
  const narrow = await buildScenePlates(softSource, camera, nothing, layers), wide = await buildScenePlates(softSource, camera, nothing, layers, { band: 10, peel: 2 })
  const before = rampScore(narrow.plate, narrow.layers), after = rampScore(wide.plate, wide.layers)
  assert.ok(after.within3 > .87, `ramp within 3 codes ${after.within3.toFixed(4)}, ${before.within3.toFixed(4)} with the default rim`)
  assert.ok(after.alpha < before.alpha - .05, `ramp alpha error ${after.alpha.toFixed(4)}, ${before.alpha.toFixed(4)} with the default rim`)
})
