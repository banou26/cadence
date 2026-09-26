import { existsSync, readFileSync } from 'node:fs'
import { writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import type { HeldCel } from '../../src/pixel-cels.ts'
import { frameOffset, type CameraPath, type WorldAtlas } from '../../src/pixel-drawings.ts'
import { addPatch, addTally, changedInside, composeDrawing, dilateMask, denseChanges, drawingDifference, drawingView, groupRepeats, longestStretches, maskToAtlas, scoreRebuild, solveDrawing, solvePlate, splitDrawings, type AtlasBox, type AtlasPatch, type DrawingSolveOptions, type RebuildTally } from '../../src/pixel-extract.ts'
import { discoverFrames, readFrame, writeRgba } from '../../src/io.ts'
import { pixelFrame, type PixelFrame } from '../../src/pixel-frame.ts'
import { renderPlate, type LayerPlate } from '../../src/pixel-plate.ts'
import { createPool, shareDeep, splitRange } from '../../src/pixel-pool.ts'
import { nextRunFolder } from '../run-folder.ts'

// Usage: node --import tsx tests/reference/extract-layer.ts [truth frames dir] [label] [first] [last]
// One layer of market-pan taken out from its hand labels (the owner's woman by default, frames 5 to 97): its drawings
// found where the change map says her pixels changed, the plate solved from every frame where it shows, and each
// drawing solved against the frames holding it (src/pixel-extract.ts). Writes the scene driver's export format into
// the next run folder (market-pan-woman-extract), which tests/pixel-recompose.ts rebuilds from the files alone.
// Knobs: THRESHOLD (150) is how many of her points must change densely for a new drawing, EROSION (3 px) how far
// inside her labels they are counted, MARGIN (1 px) how far round her labels the plate takes no sample, GROUP=1
// solves repeated drawings together (REPEAT, 120, the most `drawingDifference` a repeat may show), PLATE_ITERATIONS
// (12), RELAX (the fill's relaxation steps, 0), THREADS (6), HOLDOUT=0 skips the held out rebuilds, SOLVE='<json>'
// passes DrawingSolveOptions, EXCLUDE=0 keeps frame pixels off the plate outside her support in the fit, REFINE=0
// keeps the solved camera instead of registering every frame against the plate.
await initOpenCV()
const shot = 'market-pan', ref = `work/reference/${shot}`, [truthDir = `${ref}/owner-2026-09-27/frames`, labelText = '2', firstText = '5', lastText = '97'] = process.argv.slice(2)
const label = Number(labelText), first = Number(firstText), last = Number(lastText)
const threshold = Number(process.env.THRESHOLD ?? 150), erosion = Number(process.env.EROSION ?? 3), threads = Number(process.env.THREADS ?? 6)
const solveOptions: DrawingSolveOptions = JSON.parse(process.env.SOLVE ?? '{}'), clock = () => performance.now(), started = clock(), timing: Record<string, number> = {}
const out = await nextRunFolder(`${shot}-woman-extract${process.env.RUN_LABEL ? `-${process.env.RUN_LABEL}` : ''}`, { truthDir, label, first, last, threshold, erosion, solveOptions, env: Object.fromEntries(['PLATE_ITERATIONS', 'RELAX', 'EXCLUDE', 'HOLDOUT', 'GROUP', 'REPEAT', 'MARGIN', 'REFINE'].filter(k => process.env[k] !== undefined).map(k => [k, process.env[k]])) })
console.log(`writing to ${out}`)
const saved = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas: WorldAtlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
const camera: CameraPath = { width: saved.width, height: saved.height, positions: saved.positions }
const { width, height } = camera, size = width * height, AW = atlas.width, AH = atlas.height, atlasSize = AW * AH
const paths = await discoverFrames(`work/shots/${shot}`), count = paths.length

// Her labels, on the frame and on the atlas's grid.
const masks = new Map<number, Uint8Array>()
for (let t = first; t <= last; t++) {
  const file = `${truthDir}/f${t}.labels.bin`
  if (existsSync(file)) masks.set(t, Uint8Array.from(readFileSync(file), v => Number(v === label)))
}
const onAtlas = (t: number) => maskToAtlas(masks.get(t)!, width, height, frameOffset(camera, atlas, t), atlas)
const visible = (t: number) => {
  const out = new Uint8Array(atlasSize), o = frameOffset(camera, atlas, t)
  for (let y = 3; y < height - 3; y++) out.fill(1, (y + o.y) * AW + o.x + 3, (y + o.y) * AW + o.x + width - 3)
  return out
}
const changes = readFileSync(`${ref}/motion/changes.bin`), packed = Math.ceil(atlasSize / 8)
const dense = (pair: number) => denseChanges(changes.subarray((pair - 1) * packed, pair * packed), AW, AH)

// 1. Her drawings: a new one wherever the pair's dense changes inside her (both frames' labels, eroded) reach the threshold.
let clockAt = clock()
const changed = new Float64Array(last + 1), inside = new Float64Array(last + 1), union = new Uint8Array(atlasSize)
let previous = onAtlas(first)
for (const a of previous.keys()) union[a] |= previous[a]
for (let t = first + 1; t <= last; t++) {
  const current = onAtlas(t), both = new Uint8Array(atlasSize), seen = visible(t), before = visible(t - 1)
  for (let a = 0; a < atlasSize; a++) { both[a] = previous[a] | current[a]; union[a] |= current[a]; seen[a] &= before[a] }
  const counted = changedInside(dense(t), both, AW, AH, erosion, seen)
  changed[t] = counted.changed; inside[t] = counted.inside
  previous = current
}
const drawings = splitDrawings(first, last, changed, threshold)
timing.drawings = clock() - clockAt
console.log(`pairs (t - 1, t): her points changed densely (eroded ${erosion} px) / counted, a new drawing at ${threshold} or more`)
console.log(Array.from({ length: last - first }, (_, i) => first + 1 + i).map(t => `${t}:${changed[t]}${changed[t] >= threshold ? '*' : ''}`).join(' '))
console.log(`${drawings.length} drawings: ${drawings.map(d => `${d.first}-${d.last}`).join(' ')}`)

// 2. The plate: every atlas point from its longest stretch of frames showing it clear of her (MARGIN px round her
// labels, 1 by default; 3 round her labels' union where a frame has none) with no dense change, solved with the
// render's cubic warp. Her labels take her antialiased edge already; a wider margin hides what stands beside her in
// every frame she holds still, and then the plate learns it from the frames after she moved (market-pan: another
// character's weapon beside her hip, seen only over 86 to 97).
clockAt = clock()
const clearance = Number(process.env.MARGIN ?? 1), aroundAll = dilateMask(union, AW, AH, 3)
const stretch = longestStretches(count, atlasSize, t => {
  const shown = visible(t), around = masks.has(t) ? dilateMask(onAtlas(t), AW, AH, clearance) : aroundAll
  for (let a = 0; a < atlasSize; a++) if (around[a]) shown[a] = 0
  return shown
}, t => dense(t))
timing.stretches = clock() - clockAt
clockAt = clock()
// Workers decode their own frames one at a time (the frames as floats would be 2.9 GB); one shared buffer carries the
// plate to them on every iteration, and the pool is closed once the plate is solved.
const memory = (stage: string) => console.log(`${stage}: rss ${(process.memoryUsage().rss / 2 ** 30).toFixed(2)} GB`)
memory('before the plate')
const pool = await createPool(threads, [new URL('../../src/pixel-extract.ts', import.meta.url).href])
const sharedStretch = shareDeep(stretch), ranges = splitRange(0, count, pool.size), direction = shareDeep(new Float32Array(atlasSize * 3))
const sum = (patches: AtlasPatch[], channels: number) => { const into = new Float32Array(atlasSize * channels); for (const patch of patches) addPatch(into, AW, patch); return into }
const plateFor = async (path: CameraPath) => {
  const observed = sum(await pool.map<AtlasPatch>('observePlate', { camera: path, atlas, stretch: sharedStretch, paths }, ranges), 4)
  memory('plate observed')
  return solvePlate(atlas, observed, async plate => { direction.set(plate); return sum(await pool.map<AtlasPatch>('plateNormal', { plate: direction, camera: path, atlas, stretch: sharedStretch }, ranges), 3) }, {
    iterations: Number(process.env.PLATE_ITERATIONS ?? 12), relax: Number(process.env.RELAX ?? 0), progress: (i, r) => { console.log(`plate iteration ${i}: rms residual ${r.toFixed(4)}`); if (i === 0) memory('plate iteration 0') },
  })
}
let solvedPlate = await plateFor(camera)
// Every frame's camera registered against that plate on textured pixels clear of her (her labels' union, 8 px
// round), then the plate solved again with it; the refined camera is the one exported (REFINE=0 keeps the solved one).
// market-pan: moved a median 0.030 px, at most 0.103, textured rms 2.746 to 2.663 codes.
const registered: { dx: number; dy: number; before: number; after: number; pixels: number }[] = []
if (process.env.REFINE !== '0') {
  const avoid = shareDeep(dilateMask(union, AW, AH, 8))
  registered.push(...(await pool.map<typeof registered>('registerFrames', { plate: shareDeep(solvedPlate.plate), camera, avoid, paths, options: {} }, ranges)).flat())
  const moved = registered.map((r, t) => Math.hypot(r.dx - camera.positions[t].dx, r.dy - camera.positions[t].dy))
  console.log(`camera refined: moved median ${moved.slice().sort((a, b) => a - b)[moved.length >> 1].toFixed(3)} px, over 0.03 px on ${moved.filter(m => m > .03).length} of ${moved.length} frames, most ${Math.max(...moved).toFixed(3)}; textured rms ${(registered.reduce((s, r) => s + r.before, 0) / registered.length).toFixed(3)} to ${(registered.reduce((s, r) => s + r.after, 0) / registered.length).toFixed(3)}`)
  camera.positions = registered.map(r => ({ dx: r.dx, dy: r.dy }))
  solvedPlate = await plateFor(camera)
}
await pool.close()
const plate: LayerPlate = solvedPlate.plate
const seenCount = solvedPlate.seen.reduce((s, v) => s + v, 0)
timing.plate = clock() - clockAt
console.log(`plate: ${seenCount} of ${atlasSize} points seen, ${solvedPlate.filled} filled from the nearest seen`)

// Frames decoded on demand, the last few kept.
const frameCache = new Map<number, PixelFrame>()
const source = {
  frame: async (t: number) => {
    let f = frameCache.get(t)
    if (!f) { f = pixelFrame(await readFrame(paths[t])); frameCache.set(t, f); if (frameCache.size > 8) frameCache.delete(frameCache.keys().next().value!) }
    return f
  },
}

// 3. Every drawing solved against the frames that hold it; with 3 or more frames, also once without its middle frame,
// which is then rebuilt from the others' solve.
clockAt = clock()
const renders = new Map<number, ReturnType<typeof renderPlate>>()
const behind = (t: number) => { let r = renders.get(t); if (!r) { r = renderPlate(plate, camera, t); renders.set(t, r); if (renders.size > 6) renders.delete(renders.keys().next().value!) } return r }
const margin = (solveOptions.outer ?? 2) + 3
type Held = { cel: HeldCel; box: AtlasBox; mask: Uint8Array }
const cels: Held[] = [], heldOut: Record<string, unknown>[] = []
const exclude = (t: number, box: AtlasBox, support: Uint8Array, pixels: Float32Array, back: Float32Array) => {
  // Frame pixels outside her support that are off the plate show something else (another character), so they do not count.
  if (process.env.EXCLUDE === '0') return undefined
  const out = new Uint8Array(size), o = frameOffset(camera, atlas, t)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const u = x + o.x - box.x, v = y + o.y - box.y
    if (u < -4 || v < -4 || u >= box.width + 4 || v >= box.height + 4) continue
    if (u >= 0 && v >= 0 && u < box.width && v < box.height && support[v * box.width + u]) continue
    const p = y * width + x, q = p * 3
    if (Math.max(Math.abs(pixels[q] - back[q]), Math.abs(pixels[q + 1] - back[q + 1]), Math.abs(pixels[q + 2] - back[q + 2])) > 12) out[p] = 1
  }
  return out
}
// GROUP=1 solves drawings that show the same cel (an idle cycle's repeats, `drawingDifference` at most REPEAT, 120,
// between their middle frames) together over every frame that holds it; each drawing still exports its own image.
const middleOf = (d: { first: number; last: number }) => d.first + ((d.last - d.first + 1) >> 1)
const repeat = Number(process.env.REPEAT ?? 120), differences: Record<string, number> = {}
// Each middle frame is kept as a crop round her labels, all of one size, so the comparison reads no full frame.
const CW = 320, CH = 480, crops: { frame: PixelFrame; mask: Uint8Array; position: { dx: number; dy: number } }[] = []
if (process.env.GROUP === '1') for (const drawing of drawings) {
  const t = middleOf(drawing), mask = masks.get(t)!, pixels = (await source.frame(t)).data
  let x0 = width, y0 = height, x1 = 0, y1 = 0
  for (let p = 0; p < size; p++) if (mask[p]) { const x = p % width, y = (p - x) / width; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y) }
  const cx = Math.max(0, Math.min(width - CW, ((x0 + x1) >> 1) - CW / 2)), cy = Math.max(0, Math.min(height - CH, ((y0 + y1) >> 1) - CH / 2))
  const data = new Float32Array(CW * CH * 3), cropped = new Uint8Array(CW * CH)
  for (let y = 0; y < CH; y++) { data.set(pixels.subarray(((y + cy) * width + cx) * 3, ((y + cy) * width + cx + CW) * 3), y * CW * 3); cropped.set(mask.subarray((y + cy) * width + cx, (y + cy) * width + cx + CW), y * CW) }
  crops.push({ frame: { width: CW, height: CH, data }, mask: cropped, position: { dx: camera.positions[t].dx - cx, dy: camera.positions[t].dy - cy } })
}
const groups = process.env.GROUP === '1' ? groupRepeats(drawings.length, (i, j) => {
  const pair: CameraPath = { width: CW, height: CH, positions: [crops[i].position, crops[j].position] }
  const difference = drawingDifference(crops[i].frame, crops[j].frame, crops[i].mask, crops[j].mask, pair, atlas, 0, 1)
  differences[`${i}:${j}`] = difference
  return difference <= repeat
}) : drawings.map((_, i) => i)
if (process.env.GROUP === '1') console.log(`repeats: ${[...new Set(groups)].map(g => drawings.filter((_, i) => groups[i] === g).map(d => `${d.first}-${d.last}`).join('=')).join(' ')}`)
const solveOn = async (frames: number[]) => {
  const together = new Uint8Array(atlasSize)
  for (const t of frames) { const m = onAtlas(t); for (let a = 0; a < atlasSize; a++) together[a] |= m[a] }
  let x0 = AW, y0 = AH, x1 = -1, y1 = -1
  for (let a = 0; a < atlasSize; a++) if (together[a]) { const u = a % AW, v = (a - u) / AW; x0 = Math.min(x0, u); x1 = Math.max(x1, u); y0 = Math.min(y0, v); y1 = Math.max(y1, v) }
  const box: AtlasBox = { x: Math.max(0, x0 - margin), y: Math.max(0, y0 - margin), width: 0, height: 0 }
  box.width = Math.min(AW, x1 + margin + 1) - box.x; box.height = Math.min(AH, y1 + margin + 1) - box.y
  const mask = new Uint8Array(box.width * box.height), plateBox = new Float32Array(box.width * box.height * 3)
  for (let j = 0; j < box.height; j++) for (let i = 0; i < box.width; i++) {
    const a = (box.y + j) * AW + box.x + i, k = j * box.width + i
    mask[k] = together[a]
    for (let c = 0; c < 3; c++) plateBox[k * 3 + c] = plate.data[a * 3 + c]
  }
  const support = dilateMask(mask, box.width, box.height, solveOptions.outer ?? 2), views = []
  for (const t of frames) {
    const pixels = (await source.frame(t)).data, back = behind(t)
    views.push(drawingView(pixels, back, camera, atlas, box, t, exclude(t, box, support, pixels, back.data)))
  }
  return { box, mask, views, plateBox }
}
const framesOf = (members: number[]) => members.flatMap(i => Array.from({ length: drawings[i].last - drawings[i].first + 1 }, (_, k) => drawings[i].first + k))
const solvedGroups = new Map<number, { box: AtlasBox; mask: Uint8Array; alpha: Float32Array; color: Float32Array }>()
for (const [index, drawing] of drawings.entries()) {
  const members = drawings.map((_, i) => i).filter(i => groups[i] === groups[index]), frames = framesOf(members)
  let solved = solvedGroups.get(groups[index])
  if (!solved) {
    const { box, mask, views, plateBox } = await solveOn(frames), result = solveDrawing(views, box, mask, plateBox, solveOptions)
    solved = { box, mask, alpha: result.alpha, color: result.color }
    solvedGroups.set(groups[index], solved)
  }
  const { box, mask } = solved, cel: HeldCel = { layer: 0, drawing: index, first: drawing.first, last: drawing.last, ...box, alpha: solved.alpha, color: solved.color }
  cels.push({ cel, box, mask })
  const own = drawing.last - drawing.first + 1
  if (own >= 3 && process.env.HOLDOUT !== '0') {
    const middle = middleOf(drawing), prepared = await solveOn(frames)
    if (prepared.box.x !== box.x || prepared.box.y !== box.y || prepared.box.width !== box.width || prepared.box.height !== box.height) throw new Error('the held out solve must use the same box')
    const partial = solveDrawing(prepared.views.filter(v => v.frame !== middle), box, mask, prepared.plateBox, solveOptions), pixels = (await source.frame(middle)).data
    const score = (c: HeldCel) => scoreRebuild(pixels, composeDrawing(behind(middle), camera, atlas, c, middle), width, height)
    const inSample = score(cel), outOfSample = score({ ...cel, alpha: partial.alpha, color: partial.color })
    heldOut.push({ drawing: index, frames: `${drawing.first}-${drawing.last}`, solvedOver: frames.length, held: middle, inSample: { interior: inSample.interior, edge: inSample.edge }, heldOut: { interior: outOfSample.interior, edge: outOfSample.edge } })
    const share = (t: RebuildTally, key: 'within3' | 'within6') => t.pixels ? (100 * t[key] / t.pixels).toFixed(1) : '-'
    console.log(`drawing ${index} (${drawing.first}-${drawing.last}, solved over ${frames.length} frames) held out ${middle}: interior within 3 ${share(outOfSample.interior, 'within3')}% (solved with it ${share(inSample.interior, 'within3')}%), within 6 ${share(outOfSample.interior, 'within6')}% (${share(inSample.interior, 'within6')}%), edge within 3 ${share(outOfSample.edge, 'within3')}% (${share(inSample.edge, 'within3')}%), within 6 ${share(outOfSample.edge, 'within6')}% (${share(inSample.edge, 'within6')}%)`)
  } else console.log(`drawing ${index} (${drawing.first}-${drawing.last}) solved over ${frames.length} frames`)
}
timing.drawingSolves = clock() - clockAt
memory('drawings solved')

// 4. The export, in tests/pixel-layers-scene.ts's format: straight-alpha 16-bit PNGs on the world atlas.
clockAt = clock()
const plateRgba = new Uint16Array(atlasSize * 4)
for (let a = 0; a < atlasSize; a++) {
  for (let c = 0; c < 3; c++) plateRgba[a * 4 + c] = Math.round(Math.min(255, Math.max(0, plate.data[a * 3 + c])) * 257)
  plateRgba[a * 4 + 3] = 65535
}
await writeRgba(`${out}/pixel-plate-${shot}.png`, AW, AH, plateRgba)
const seenPreview = new Uint16Array(atlasSize * 4)
for (let a = 0; a < atlasSize; a++) { const v = solvedPlate.seen[a] ? 65535 : 0; seenPreview.fill(v, a * 4, a * 4 + 3); seenPreview[a * 4 + 3] = 65535 }
await writeRgba(`${out}/pixel-plate-seen-${shot}.png`, AW, AH, seenPreview)
const exported: { layer: number; drawing: number; file: string; first: number; last: number; atlas: AtlasBox }[] = []
for (const { cel } of cels) {
  const rgba = new Uint16Array(cel.width * cel.height * 4), file = `pixel-cel-${shot}-L0-D${String(cel.drawing).padStart(2, '0')}.png`
  for (let k = 0; k < cel.width * cel.height; k++) {
    const a = cel.alpha[k]
    if (a < .004) continue
    for (let c = 0; c < 3; c++) rgba[k * 4 + c] = Math.round(Math.min(255, Math.max(0, cel.color[k * 3 + c] / a)) * 257)
    rgba[k * 4 + 3] = Math.round(Math.min(1, a) * 65535)
  }
  await writeRgba(`${out}/${file}`, cel.width, cel.height, rgba)
  exported.push({ layer: 0, drawing: cel.drawing, file, first: cel.first, last: cel.last, atlas: { x: cel.x, y: cel.y, width: cel.width, height: cel.height } })
}
await writeFile(`${out}/pixel-cels-${shot}.json`, JSON.stringify({
  shot, note: 'Atlas pixel (u, v) shows at frame t at x = u + atlas.x + camera[t].dx, y = v + atlas.y + camera[t].dy; the plate and cels share the atlas. To recompose a frame, paint the plate, then the cel whose frames hold it. One layer, taken out from hand labels (tests/reference/extract-layer.ts); no sliding planes.',
  atlas, plate: `pixel-plate-${shot}.png`, camera: camera.positions, cels: exported,
}, null, 1))

// 5. Every frame of her range rebuilt here, the same classes tests/pixel-recompose.ts counts.
const totals = { interior: blankTally(), edge: blankTally(), rest: blankTally() }, perFrame: Record<string, unknown>[] = []
for (const { cel } of cels) for (let t = cel.first; t <= cel.last; t++) {
  const pixels = (await source.frame(t)).data, score = scoreRebuild(pixels, composeDrawing(behind(t), camera, atlas, cel, t), width, height)
  for (const key of ['interior', 'edge', 'rest'] as const) addTally(totals[key], score[key])
  perFrame.push({ frame: t, ...score })
}
timing.export = clock() - clockAt
timing.total = clock() - started
const describe = (t: RebuildTally) => t.pixels ? `${t.pixels} px, within 3 codes ${(100 * t.within3 / t.pixels).toFixed(1)}%, 6 ${(100 * t.within6 / t.pixels).toFixed(1)}%, 12 ${(100 * t.within12 / t.pixels).toFixed(1)}%, mean ${(t.error / t.pixels).toFixed(2)}` : 'none'
for (const key of ['interior', 'edge', 'rest'] as const) console.log(`rebuilt ${first}-${last}, ${key}: ${describe(totals[key])}`)
await writeFile(`${out}/pixel-layers-${shot}.json`, JSON.stringify({
  shot, frames: count, width, height, timingMs: timing, truthDir, label, first, last, threshold, erosion, solveOptions,
  pairs: Array.from({ length: last - first }, (_, i) => ({ pair: first + 1 + i, changed: changed[first + 1 + i], counted: inside[first + 1 + i] })),
  plate: { atlas, knownFraction: 1, seen: seenCount, filled: solvedPlate.filled, residuals: solvedPlate.residuals }, registered,
  sliding: [], layers: [{ id: 0, drawings: drawings.map((d, i) => ({ ...d, box: cels[i].box, group: groups[i] })) }], differences, heldOut, rebuilt: { totals, perFrame },
}, null, 1))
memory('done')
console.log('timing', Object.fromEntries(Object.entries(timing).map(([k, v]) => [k, `${(v / 1000).toFixed(1)} s`])))

function blankTally(): RebuildTally { return { pixels: 0, within3: 0, within6: 0, within12: 0, error: 0 } }
