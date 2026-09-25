import { OTHER_LAYER, measurePairChange, type PairChange, type PairChangeOptions } from './pixel-change.ts'
import { candidateMotions, coarseTranslation, refineTranslation, type CandidateMotion, type TranslationFit } from './pixel-camera.ts'
import { AFTER_SCENERY, BEFORE_SCENERY, VALUED, cameraPath, drawingSilhouette, frameOffset, pairEvidence, worldAtlas, type CameraPath, type DrawingEvidence, type SilhouetteOptions } from './pixel-drawings.ts'
import { pixelLuma, type PixelFrame, type Translation } from './pixel-frame.ts'
import { BORDER_REPLICATE, CV_32FC1, CV_64FC1, CV_8UC1, INTER_CUBIC, MORPH_RECT, Mat, WARP_INVERSE_MAP, dilate, getStructuringElement, matFromArray, warpAffine } from '@banou/opencv-wasm'
import { renderCover, type RigidLayer } from './pixel-rigid.ts'
import { addPlateSamples, finishPlate, measureDrift, mergePlateStatistics, plateReference, plateStatistics, renderPlate, type LayerPlate, type PlateDrift, type PlateReference, type PlateStatistics } from './pixel-plate.ts'
import { shareDeep, splitRange, type FramePool } from './pixel-share.ts'
import type { Box } from './types.ts'

/** Frames of one shot, decoded on demand at full resolution. */
export type PixelFrameSource = { count: number; width: number; height: number; frame: (index: number) => Promise<PixelFrame> }

/** Awaited between frames; throwing cancels the stage. */
export type StageProgress = (done: number, total: number) => void | Promise<void>

/** `motions[p]` lists every rigid motion found for pair p, the camera first. */
export type MeasuredCamera = CameraPath & { fits: TranslationFit[]; coarse: (Translation & { response: number })[]; motions: CandidateMotion[][] }

export type MotionTrack = { support: number; members: (CandidateMotion | undefined)[] }

/**
 * Candidate motions linked across pairs: each continues the track whose latest candidate, at most
 * `maxGap` pairs back, is nearest within `continuity` pixels. A static layer drops out on redraw pairs,
 * where the redrawn drawings break its blocks, and must still be one track.
 */
export function motionTracks(found: CandidateMotion[][], continuity = 2, maxGap = 6): MotionTrack[] {
  const tracks: (MotionTrack & { lastPair: number })[] = []
  for (const [pair, candidates] of found.entries()) {
    const taken = new Set<number>()
    for (const candidate of candidates) {
      let best = -1, distance = continuity
      for (const [i, track] of tracks.entries()) {
        const last = pair - track.lastPair <= maxGap ? track.members[track.lastPair] : undefined
        if (!last || taken.has(i)) continue
        const d = Math.hypot(last.dx - candidate.dx, last.dy - candidate.dy)
        if (d <= distance) { best = i; distance = d }
      }
      if (best < 0) { tracks.push({ support: 0, members: [], lastPair: pair }); best = tracks.length - 1 }
      taken.add(best)
      tracks[best].members[pair] = candidate
      tracks[best].support += candidate.blocks
      tracks[best].lastPair = pair
    }
  }
  return tracks.map(({ support, members }) => ({ support, members }))
}

/** The track with the most block support; `motionTracks` then `referenceTrack` decide the camera when several persist. */
export function cameraTrack(found: CandidateMotion[][], continuity = 2): (CandidateMotion | undefined)[] {
  const tracks = motionTracks(found, continuity)
  return tracks.reduce((a, b) => b.support > a.support ? b : a, tracks[0] ?? { support: 0, members: [] }).members
}

/** Steps of a track for every pair; a missing pair takes the candidate nearest the track's last step, else no motion. */
export function trackSteps(track: MotionTrack, found: CandidateMotion[][]): Translation[] {
  const steps: Translation[] = []
  for (let pair = 0; pair < found.length; pair++) {
    const own = track.members[pair], last = steps[pair - 1] ?? { dx: 0, dy: 0 }
    const nearest = found[pair].reduce<CandidateMotion | undefined>((best, c) => !best || Math.hypot(c.dx - last.dx, c.dy - last.dy) < Math.hypot(best.dx - last.dx, best.dy - last.dy) ? c : best, undefined)
    steps.push(own ?? nearest ?? { dx: 0, dy: 0 })
  }
  return steps
}

/**
 * Among persistent tracks, the reference is the one in whose coordinates the redraws stay put: pixels no
 * candidate explains, accumulated over the shot in each track's own world coordinates, cover the least
 * area. A static character redrawn in place smears by the slide speed per frame in a sliding layer's
 * coordinates. Runs at `scale` of the frame size; ties within 5% go to block support.
 */
export async function referenceTrack(source: PixelFrameSource, found: CandidateMotion[][], tracks: MotionTrack[], scale = .25): Promise<MotionTrack> {
  const span = (t: MotionTrack) => { const pairs = t.members.flatMap((m, i) => m ? [i] : []); return pairs.length ? pairs[pairs.length - 1] - pairs[0] + 1 : 0 }
  const persistent = tracks.filter(t => span(t) >= found.length / 2)
  if (persistent.length < 2) return persistent[0] ?? tracks.reduce<MotionTrack>((a, b) => b.support > a.support ? b : a, { support: 0, members: [] })
  const w = Math.round(source.width * scale), h = Math.round(source.height * scale)
  const reduce = (frame: PixelFrame) => {
    const luma = pixelLuma(frame), out = new Float32Array(w * h)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let sum = 0, n = 0
      for (let sy = Math.floor(y / scale); sy < Math.floor((y + 1) / scale); sy++) for (let sx = Math.floor(x / scale); sx < Math.floor((x + 1) / scale); sx++) { sum += luma[sy * source.width + sx]; n++ }
      out[y * w + x] = sum / n
    }
    return out
  }
  const sample = (plane: Float32Array, x: number, y: number) => {
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, p = y0 * w + x0
    return (plane[p] * (1 - fx) + plane[p + 1] * fx) * (1 - fy) + (plane[p + w] * (1 - fx) + plane[p + w + 1] * fx) * fy
  }
  const paths = persistent.map(track => cameraPath(w, h, trackSteps(track, found).map(s => ({ dx: s.dx * scale, dy: s.dy * scale }))))
  const unions = paths.map(path => { const atlas = worldAtlas(path); return { atlas, seen: new Uint8Array(atlas.width * atlas.height) } })
  let previous = reduce(await source.frame(0))
  for (let pair = 0; pair < found.length; pair++) {
    const next = reduce(await source.frame(pair + 1)), motions = found[pair].map(m => ({ dx: m.dx * scale, dy: m.dy * scale }))
    const changed = new Uint8Array(w * h)
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      const p = y * w + x, v = previous[p]
      const gradient = Math.hypot(previous[p + 1] - previous[p - 1], previous[p + w] - previous[p - w]) / 2
      let best = Infinity
      for (const m of motions) {
        const qx = x + m.dx, qy = y + m.dy
        if (qx < 1 || qy < 1 || qx > w - 2 || qy > h - 2) continue
        best = Math.min(best, Math.abs(sample(next, qx, qy) - v))
      }
      changed[p] = Number(best !== Infinity && best > 10 + .3 * gradient)
    }
    for (const [k, path] of paths.entries()) {
      const offset = frameOffset(path, unions[k].atlas, pair), { atlas, seen } = unions[k]
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (changed[y * w + x]) seen[(y + offset.y) * atlas.width + x + offset.x] = 1
    }
    previous = next
  }
  const areas = unions.map(u => u.seen.reduce((sum, v) => sum + v, 0)), smallest = Math.min(...areas)
  const close = persistent.filter((_, k) => areas[k] <= smallest * 1.05)
  return close.reduce((a, b) => b.support > a.support ? b : a)
}

/**
 * Candidate motions are linked across pairs into tracks, and the camera is the reference track: the one
 * in whose coordinates the redraws hold still (see `referenceTrack`). A single dominant motion is simply
 * that motion. Pairs where the reference has no candidate take the one nearest its last step. `start`
 * overrides the camera for a pair.
 */
export async function measureCameraPath(source: PixelFrameSource,
  options: { start?: (pair: number) => Translation | undefined; continuity?: number; progress?: StageProgress } = {}): Promise<MeasuredCamera> {
  const coarse: MeasuredCamera['coarse'] = [], found: CandidateMotion[][] = [], continuity = options.continuity ?? 2
  let previous = pixelLuma(await source.frame(0))
  for (let pair = 0; pair < source.count - 1; pair++) {
    await options.progress?.(pair, source.count - 1)
    const next = pixelLuma(await source.frame(pair + 1))
    coarse.push(coarseTranslation(previous, next, source.width, source.height))
    found.push(candidateMotions(previous, next, source.width, source.height))
    previous = next
  }
  const tracks = motionTracks(found, continuity), camera = (await referenceTrack(source, found, tracks)).members
  const fits: TranslationFit[] = [], motions: CandidateMotion[][] = []
  const present = camera.flatMap((m, i) => m ? [i] : [])
  for (let pair = 0; pair < found.length; pair++) {
    const start = options.start?.(pair)
    let chosen: TranslationFit | undefined = start ? undefined : camera[pair]
    if (!chosen) {
      // The reference layer went unmeasured on this pair; refine from its nearest measured step, never
      // from another layer's candidate.
      const before = present.filter(i => i < pair).pop(), after = present.find(i => i > pair)
      const expected = before !== undefined && after !== undefined
        ? { dx: camera[before]!.dx + (camera[after]!.dx - camera[before]!.dx) * (pair - before) / (after - before), dy: camera[before]!.dy + (camera[after]!.dy - camera[before]!.dy) * (pair - before) / (after - before) }
        : camera[before ?? after ?? -1] ?? coarse[pair]
      const a = pixelLuma(await source.frame(pair)), b = pixelLuma(await source.frame(pair + 1))
      chosen = refineTranslation(a, b, source.width, source.height, start ?? expected)
      // A textured layer can pull the refinement onto itself; then trust the reference's own neighbors.
      const other = found[pair].some(c => Math.hypot(c.dx - chosen!.dx, c.dy - chosen!.dy) < .5)
      if (!start && other && Math.hypot(chosen.dx - expected.dx, chosen.dy - expected.dy) > 1) chosen = { ...expected, residual: NaN, samples: 0, iterations: 0 }
    }
    fits.push(chosen)
    motions.push([{ ...chosen, blocks: 'blocks' in chosen ? chosen.blocks as number : 0 }, ...found[pair].filter(c => Math.hypot(c.dx - chosen.dx, c.dy - chosen.dy) >= .15)])
  }
  return { ...cameraPath(source.width, source.height, fits), fits, coarse, motions }
}

export type PairSummary = { forward: number; backward: number; noise: number; evidence: number }

/**
 * Pixels within `width` of a boundary of any rigid layer's cover at the frame. The camera's own plane and
 * the backdrop are left out: the camera plane's first-pass cover holds every held drawing, so its edge
 * would mark drawing outlines as occlusion, and the backdrop covers everything.
 */
export function rigidRim(layers: RigidLayer[], frame: number, width: number): Uint8Array {
  const { width: w, height: h } = layers[0].path, edge = new Uint8Array(w * h)
  const covers = layers.filter(layer => !layer.camera && !layer.backdrop).map(layer => renderCover(layer, frame))
  for (const cover of covers) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x
    if (cover[p] && ((x > 0 && !cover[p - 1]) || (x < w - 1 && !cover[p + 1]) || (y > 0 && !cover[p - w]) || (y < h - 1 && !cover[p + w]))) edge[p] = 255
  }
  using source = matFromArray(h, w, CV_8UC1, edge), grown = new Mat(), kernel = getStructuringElement(MORPH_RECT, { width: 2 * width + 1, height: 2 * width + 1 })
  dilate(source, grown, kernel)
  return grown.data.map(v => v ? 1 : 0)
}
const shiftMask = (mask: Uint8Array, dx: number, dy: number, width: number, height: number) => {
  const out = new Uint8Array(mask.length)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const sx = x - dx, sy = y - dy
    if (sx >= 0 && sy >= 0 && sx < width && sy < height) out[y * width + x] = mask[sy * width + sx]
  }
  return out
}
const unite = (a: Uint8Array, b: Uint8Array) => a.map((v, p) => v | b[p])

/**
 * `others[p]` packs, per pixel of frame p, whether only a non-camera motion explains it against frame
 * p + 1; `othersBackward[p]` the same for frame p + 1 against frame p. Those pixels belong to another
 * rigid layer and stay out of the camera plate.
 */
export type MeasuredEvidence = DrawingEvidence & { summaries: PairSummary[]; options: PairChangeOptions; others: Uint8Array[]; othersBackward: Uint8Array[] }

const otherLayer = (change: PairChange) => packMask(change.flags.map(f => f & OTHER_LAYER ? 1 : 0))

/**
 * Every pair's change events under the camera. Besides the camera's own motion, a pixel is explained by
 * another layer's: with `rigid`, only those layers' steps count, since a lone candidate motion is often a
 * drawing's own displacement between two redraws and would explain the redraw away; without it, every
 * candidate the camera measurement found. With `pairs`, only the pairs from its first up to its second
 * are measured, and the arrays hold those alone; with `pool`, ranges of pairs are measured on its threads
 * (see `pixel-pool.ts`) and merged in order.
 */
export async function measureDrawingEvidence(source: PixelFrameSource, camera: CameraPath & { motions?: CandidateMotion[][] },
  options: PairChangeOptions & { dilation?: number; inkDilation?: number; progress?: StageProgress; rigid?: RigidLayer[]; rimWidth?: number; pairs?: [number, number]; pool?: FramePool } = {}): Promise<MeasuredEvidence> {
  const atlas = worldAtlas(camera), dilation = options.dilation ?? 1, inkDilation = options.inkDilation ?? 0
  const { progress, dilation: _, inkDilation: __, rigid, rimWidth, pairs: range, pool, ...changeOptions } = options
  if (pool && !range) {
    const { progress: ___, pool: ____, ...rest } = options
    const parts = await pool.map<MeasuredEvidence>('evidence', shareDeep({ camera, options: rest }), splitRange(0, source.count - 1, pool.size * 3))
    return { ...parts[0], pairs: parts.flatMap(p => p.pairs), summaries: parts.flatMap(p => p.summaries), others: parts.flatMap(p => p.others), othersBackward: parts.flatMap(p => p.othersBackward) }
  }
  const rims = rigid?.length ? (frame: number) => rigidRim(rigid, frame, rimWidth ?? 2) : undefined
  const pairs: DrawingEvidence['pairs'] = [], summaries: PairSummary[] = [], others: Uint8Array[] = [], othersBackward: Uint8Array[] = []
  const [first, end] = range ?? [0, source.count - 1]
  let previous = await source.frame(first)
  for (let pair = first; pair < end; pair++) {
    await progress?.(pair, source.count - 1)
    const next = await source.frame(pair + 1), step = camera.positions[pair + 1], base = camera.positions[pair]
    const d = { dx: step.dx - base.dx, dy: step.dy - base.dy }
    // street-busy's archer moves its bow 51 px between the drawings at pair 54, a three-block candidate.
    const layers = rigid ? rigid.map(({ path }) => ({ dx: path.positions[pair + 1].dx - path.positions[pair].dx, dy: path.positions[pair + 1].dy - path.positions[pair].dy }))
      .filter(m => Math.hypot(m.dx - d.dx, m.dy - d.dy) >= .15) : camera.motions?.[pair]?.slice(1) ?? []
    // Each test's rim is its own frame's, plus the other frame's brought onto its grid.
    const rimA = rims?.(pair), rimB = rims?.(pair + 1), sx = Math.round(d.dx), sy = Math.round(d.dy)
    const rimForward = rimA && rimB && unite(rimA, shiftMask(rimB, -sx, -sy, source.width, source.height))
    const rimBackward = rimA && rimB && unite(rimB, shiftMask(rimA, sx, sy, source.width, source.height))
    const forward = measurePairChange(previous, next, d, { ...changeOptions, otherMotions: layers, ...(rimForward ? { rim: rimForward } : {}) })
    const backward = measurePairChange(next, previous, { dx: -d.dx, dy: -d.dy }, { ...changeOptions, otherMotions: layers.map(m => ({ dx: -m.dx, dy: -m.dy })), ...(rimBackward ? { rim: rimBackward } : {}) })
    const evidence = pairEvidence(camera, atlas, pair, forward, backward, dilation, inkDilation)
    pairs.push(evidence)
    others.push(otherLayer(forward)); othersBackward.push(otherLayer(backward))
    summaries.push({ forward: forward.changed, backward: backward.changed, noise: forward.noise, evidence: evidence.indices.length })
    previous = next
  }
  return { camera, atlas, dilation, inkDilation, pairs, summaries, options: changeOptions, others, othersBackward }
}

/**
 * Mark every change event whose value before or after it is the pixel's scenery: its median luma over the
 * whole shot, within `tolerance` codes, from at least `minimumSamples` observations. A drawing passing
 * over a pixel is a minority of its history unless the drawing stood there, and standing drawings boil in
 * place, which the silhouette stage checks first.
 */
export async function annotateScenery<E extends DrawingEvidence>(source: PixelFrameSource, evidence: E,
  options: { tolerance?: number; minimumSamples?: number; progress?: StageProgress } = {}): Promise<E> {
  const tolerance = options.tolerance ?? 10, minimumSamples = options.minimumSamples ?? 8
  const { camera, atlas, pairs } = evidence, { width, height } = source, slot = new Int32Array(atlas.width * atlas.height).fill(-1)
  let slots = 0
  for (const pair of pairs) for (let i = 0; i < pair.indices.length; i++) if (pair.flags[i] & VALUED && slot[pair.indices[i]] < 0) slot[pair.indices[i]] = slots++
  const frames = source.count, samples = new Uint8Array(slots * frames), seen = new Uint8Array(slots)
  for (let frame = 0; frame < frames; frame++) {
    await options.progress?.(frame, frames)
    const position = camera.positions[frame], offset = frameOffset(camera, atlas, frame)
    using luma = matFromArray(height, width, CV_32FC1, pixelLuma(await source.frame(frame))), warped = new Mat()
    using transform = matFromArray(2, 3, CV_64FC1, [1, 0, position.dx - Math.round(position.dx), 0, 1, position.dy - Math.round(position.dy)])
    warpAffine(luma, warped, transform, { width, height }, INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)
    const w = warped.data32F
    for (let y = 2; y < height - 2; y++) for (let x = 2; x < width - 2; x++) {
      const k = slot[(y + offset.y) * atlas.width + x + offset.x]
      if (k < 0 || seen[k] === 255) continue
      samples[k * frames + seen[k]++] = Math.max(0, Math.min(255, Math.round(w[y * width + x])))
    }
  }
  const median = new Int16Array(slots).fill(-1), histogram = new Uint16Array(256)
  for (let k = 0; k < slots; k++) {
    if (seen[k] < minimumSamples) continue
    histogram.fill(0)
    for (let j = 0; j < seen[k]; j++) histogram[samples[k * frames + j]]++
    let cumulative = 0, v = 0
    for (; v < 256; v++) { cumulative += histogram[v]; if (cumulative * 2 >= seen[k]) break }
    median[k] = v
  }
  const annotated = pairs.map(pair => {
    const flags = pair.flags.slice()
    if (pair.before && pair.after) for (let i = 0; i < flags.length; i++) {
      if (!(flags[i] & VALUED)) continue
      const m = median[slot[pair.indices[i]]]
      if (m < 0) continue
      if (Math.abs(pair.after[i] - m) <= tolerance) flags[i] |= AFTER_SCENERY
      if (Math.abs(pair.before[i] - m) <= tolerance) flags[i] |= BEFORE_SCENERY
    }
    return { ...pair, flags }
  })
  return { ...evidence, pairs: annotated }
}

/** One bit per pixel, row-major, most significant bit first. */
export const packMask = (mask: Uint8Array): Uint8Array => {
  const out = new Uint8Array(Math.ceil(mask.length / 8))
  for (let p = 0; p < mask.length; p++) if (mask[p]) out[p >> 3] |= 128 >> (p & 7)
  return out
}
export const unpackMask = (packed: Uint8Array, length: number): Uint8Array => {
  const out = new Uint8Array(length)
  for (let p = 0; p < length; p++) out[p] = (packed[p >> 3] >> (7 - (p & 7))) & 1
  return out
}

export type SceneSilhouettes = { width: number; height: number; options: SilhouetteOptions; frames: { packed: Uint8Array; area: number; components: { area: number; box: Box }[] }[] }

/**
 * With `source`, held ink is checked against each frame's own luma (see `holdTolerance`); with `frames`, only
 * those from its first up to its second are made; with `pool`, the frames are made on its threads, a range
 * each, checked against the pool's frames when `source` is given.
 */
export async function sceneSilhouettes(evidence: DrawingEvidence, options: SilhouetteOptions & { progress?: StageProgress; source?: PixelFrameSource; frames?: [number, number]; pool?: FramePool } = {}): Promise<SceneSilhouettes> {
  const { progress, source, frames: range, pool, ...silhouetteOptions } = options, { width, height } = evidence.camera, frames: SceneSilhouettes['frames'] = []
  if (pool && !range) {
    const parts = await pool.map<SceneSilhouettes>('silhouettes', { evidence: shareDeep(evidence), options: { ...silhouetteOptions, check: !!source } }, splitRange(0, evidence.pairs.length + 1, pool.size * 3))
    return { width, height, options: silhouetteOptions, frames: parts.flatMap(p => p.frames) }
  }
  const [first, end] = range ?? [0, evidence.pairs.length + 1]
  for (let frame = first; frame < end; frame++) {
    await progress?.(frame, evidence.pairs.length + 1)
    const luma = source && Uint8Array.from(pixelLuma(await source.frame(frame)), v => Math.max(0, Math.min(255, Math.round(v))))
    const silhouette = drawingSilhouette(evidence, frame, silhouetteOptions, luma)
    frames.push({ packed: packMask(silhouette.mask), area: silhouette.components.reduce((sum, c) => sum + c.area, 0), components: silhouette.components })
  }
  return { width, height, options: silhouetteOptions, frames }
}

/** What the camera plate samples: frames outside the drawings, outside the paint of `layers` and outside what only another motion explains. */
/** `clear`: per frame, packed, the pixels the silhouettes gave up as scenery (the still carve's), sampled even beside them. */
export type LayerPlateSampling = { camera: CameraPath; silhouettes: SceneSilhouettes; margin: number; layers?: RigidLayer[]; evidence?: Pick<MeasuredEvidence, 'others' | 'othersBackward'>; clear?: Uint8Array[] }

function plateExclusion(sampling: LayerPlateSampling, size: number) {
  return (frame: number) => {
    const mask = unpackMask(sampling.silhouettes.frames[frame].packed, size), ev = sampling.evidence
    // Pixels a rigid layer paints (or leaves undecided) show that layer, not this plate.
    for (const layer of sampling.layers ?? []) { const cover = renderCover(layer, frame, true); for (let p = 0; p < size; p++) mask[p] |= cover[p] }
    // Another layer only claims a pixel when neither neighbor pair explains it under the camera.
    if (!ev?.others.length) return mask
    const forward = frame < ev.others.length ? unpackMask(ev.others[frame], size) : undefined
    const backward = frame > 0 ? unpackMask(ev.othersBackward[frame - 1], size) : undefined
    for (let p = 0; p < size; p++) if ((forward?.[p] ?? 1) && (backward?.[p] ?? 1) && (forward || backward)) mask[p] = 1
    return mask
  }
}

/** One sampling pass of the camera plate over the frames from `range`'s first up to its second; with `reference`, only samples near it. */
export async function layerPlateSamples(source: PixelFrameSource, sampling: LayerPlateSampling, range: [number, number], reference?: PlateReference): Promise<PlateStatistics> {
  const exclude = plateExclusion(sampling, source.width * source.height), statistics = plateStatistics(worldAtlas(sampling.camera))
  for (let frame = range[0]; frame < range[1]; frame++) {
    const clear = sampling.clear?.[frame] && unpackMask(sampling.clear[frame], source.width * source.height)
    addPlateSamples(statistics, sampling.camera, frame, await source.frame(frame), exclude(frame), sampling.margin, reference, clear || undefined)
  }
  return statistics
}

/** The drift grids of the frames from `range`'s first up to its second, against `plate` (see `measureDrift`). */
export async function layerPlateDrift(source: PixelFrameSource, sampling: LayerPlateSampling, plate: LayerPlate, cell: number, range: [number, number]): Promise<{ columns: number; rows: number; frames: Float32Array[] }> {
  const exclude = plateExclusion(sampling, source.width * source.height), frames: Float32Array[] = []
  let columns = 0, rows = 0
  for (let frame = range[0]; frame < range[1]; frame++) {
    const measured = measureDrift(renderPlate(plate, sampling.camera, frame), await source.frame(frame), exclude(frame), cell)
    columns = measured.columns; rows = measured.rows; frames.push(measured.grid)
  }
  return { columns, rows, frames }
}

/**
 * Two passes: a plain mean outside the drawings and other rigid layers, then a mean of the samples near
 * it. Then, unless `drift` is 0, each frame's drift on cells of that many pixels (see `PlateDrift`). The
 * rigid `layers` paint (or leave undecided, `renderCover`) pixels that show no camera scenery the plate can
 * trust. With `pool`, every pass runs over ranges of frames on its threads; the sums merge in range order, so
 * the plate matches the one made here to within float rounding.
 */
export async function buildLayerPlate(source: PixelFrameSource, camera: CameraPath, silhouettes: SceneSilhouettes,
  options: { margin?: number; floor?: number; progress?: StageProgress; evidence?: Pick<MeasuredEvidence, 'others' | 'othersBackward'>; layers?: RigidLayer[]; drift?: number; clear?: Uint8Array[]; pool?: FramePool } = {}): Promise<LayerPlate> {
  const sampling: LayerPlateSampling = { camera, silhouettes, margin: options.margin ?? 3, ...(options.layers ? { layers: options.layers } : {}), ...(options.evidence ? { evidence: options.evidence } : {}), ...(options.clear ? { clear: options.clear } : {}) }
  const { pool } = options, all: [number, number] = [0, source.count]
  const shared = pool && shareDeep(sampling), ranges = pool && splitRange(0, source.count, pool.size)
  const pass = async (reference?: PlateReference) => {
    if (!pool) return layerPlateSamples(source, sampling, all, reference)
    const parts = await pool.map<PlateStatistics>('layerPlateSamples', { sampling: shared, ...(reference ? { reference: shareDeep(reference) } : {}) }, ranges!)
    for (const part of parts.slice(1)) mergePlateStatistics(parts[0], part)
    return parts[0]
  }
  await options.progress?.(0, 3)
  const reference = plateReference(await pass(), options.floor ?? 4)
  await options.progress?.(1, 3)
  const plate = finishPlate(await pass(reference)), cell = options.drift ?? 64
  if (!cell) return plate
  // What the held paint cannot explain but a smooth field can: the shot's lighting changing.
  await options.progress?.(2, 3)
  const parts = pool ? await pool.map<{ columns: number; rows: number; frames: Float32Array[] }>('layerPlateDrift', { sampling: shared, plate: shareDeep(plate), cell }, ranges!)
    : [await layerPlateDrift(source, sampling, plate, cell, all)]
  const drift: PlateDrift = { cell, columns: parts[0].columns, rows: parts[0].rows, frames: parts.flatMap(p => p.frames) }
  return { ...plate, drift }
}
