import { randomUUID } from 'node:crypto'
import { stat, writeFile } from 'node:fs/promises'
import { basename, join, resolve } from 'node:path'
import { initOpenCV } from '@banou/opencv-wasm'
import { analyzeScene } from './consensus.ts'
import { compareDrawings, type DrawingSample } from './drawings.ts'
import { analysisFrame, discoverFrames, encodeVideo, readFrame, readFrameSnapshot, writeDonorMap, writePreview, writeRgba } from './io.ts'
import { estimateMotion } from './motion.ts'
import { segmentLayer } from './segmentation.ts'
import type { AnalysisFrame, Box, FrameMotion, SceneAnalysis, SourceFrame } from './types.ts'

/** Disk entry point. Inference itself uses only typed arrays and OpenCV WASM. */
export type ExtractOptions = {
  source: string
  output: string
  analysisWidth?: number
  fps?: { numerator: number; denominator: number }
  video?: boolean
  progress?: (message: string) => void
}

type State = { id: number; file: string; home: number; box: Box; pixels: number; frames: number[]; method: string }
type Placement = { frame: number; state: number; x: number; y: number; identityError: number }
type Layer = { id: number; kind: string; plate: string; donors: string; box: Box; states: State[]; placements: Placement[] }
type Atlas = { width: number; height: number; origin: [number, number]; rgba: Uint16Array }

/** Native atlas bounds for integer source-preserving translation. */
export const atlasGeometry = (width: number, height: number, poses: Pick<FrameMotion, 'x' | 'y'>[]) => {
  if (!poses.length || poses.some(p => !Number.isInteger(p.x) || !Number.isInteger(p.y))) {
    throw new Error('Atlas requires nonempty integer placements')
  }
  const left = Math.min(...poses.map(p => p.x)), top = Math.min(...poses.map(p => p.y))
  return {
    width: Math.max(...poses.map(p => p.x)) + width - left,
    height: Math.max(...poses.map(p => p.y)) + height - top,
    origin: [left, top] as [number, number],
  }
}

const buildPlate = async (
  paths: string[], hashes: string[], width: number, height: number, frames: AnalysisFrame[],
  estimates: FrameMotion[], motion: FrameMotion[], scene: SceneAnalysis, log: (message: string) => void,
): Promise<Atlas & { donor: Int32Array }> => {
  const geometry = atlasGeometry(width, height, motion)
  const count = geometry.width * geometry.height
  if (count > 80_000_000) throw new Error('Translation atlas exceeds the 80M pixel memory budget')
  const donor = new Int32Array(count).fill(-1)
  const analysis = frames[0]
  const sx = width / analysis.width, sy = height / analysis.height
  const used = new Set<number>()
  const preference = paths.map((_, i) => i).sort((a, b) => Math.abs(a - paths.length / 2) - Math.abs(b - paths.length / 2))
  for (let y = 0; y < geometry.height; y++) for (let x = 0; x < geometry.width; x++) {
    const ax = Math.floor((x + geometry.origin[0]) / sx - scene.origin[0])
    const ay = Math.floor((y + geometry.origin[1]) / sy - scene.origin[1])
    if (ax < 0 || ay < 0 || ax >= scene.width || ay >= scene.height) continue
    const p = ay * scene.width + ax
    if (!scene.support[p] || scene.donor[p] < 0) continue
    let frame = scene.donor[p]
    const visible = (t: number) => {
      const fx = x + geometry.origin[0] - motion[t].x
      const fy = y + geometry.origin[1] - motion[t].y
      return fx >= 0 && fy >= 0 && fx < width && fy < height
    }
    if (!visible(frame)) {
      // Rounding at analysis and source resolution can disagree at frame edges.
      // Use another observed, color-compatible donor, never clamp an edge pixel.
      frame = -1
      for (const t of preference) {
        if (!visible(t)) continue
        const axSource = ax + scene.origin[0] - Math.round(estimates[t].x)
        const aySource = ay + scene.origin[1] - Math.round(estimates[t].y)
        if (axSource < 0 || aySource < 0 || axSource >= analysis.width || aySource >= analysis.height) continue
        const q = (aySource * analysis.width + axSource) * 3
        let difference = 0
        for (let c = 0; c < 3; c++) difference = Math.max(difference, Math.abs(frames[t].data[q + c] - scene.background[p * 3 + c]))
        if (difference <= scene.threshold) { frame = t; break }
      }
      if (frame < 0) continue
    }
    donor[y * geometry.width + x] = frame
    used.add(frame)
  }
  const rgba = new Uint16Array(count * 4)
  for (const frame of [...used].sort((a, b) => a - b)) {
    const original = await readFrame(paths[frame], hashes[frame])
    for (let y = 0; y < geometry.height; y++) for (let x = 0; x < geometry.width; x++) {
      const p = y * geometry.width + x
      if (donor[p] !== frame) continue
      const fx = x + geometry.origin[0] - motion[frame].x
      const fy = y + geometry.origin[1] - motion[frame].y
      const source = (fy * width + fx) * 3
      for (let c = 0; c < 3; c++) rgba[4 * p + c] = original.data[source + c]
      rgba[4 * p + 3] = 65535
    }
    log(`Background source ${frame + 1}/${paths.length}`)
  }
  return { ...geometry, rgba, donor }
}

/** Source-clock composition: no drawing blends, no hole filling, exact integer placement. */
export const composite = (width: number, height: number, plate: Atlas, pose: Pick<FrameMotion, 'x' | 'y'>,
  drawings: { rgba: Uint16Array; width: number; height: number; x: number; y: number }[]) => {
  const rgba = new Uint16Array(width * height * 4)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const ax = x + pose.x - plate.origin[0], ay = y + pose.y - plate.origin[1]
    if (ax < 0 || ay < 0 || ax >= plate.width || ay >= plate.height) continue
    const source = (ay * plate.width + ax) * 4
    const target = (y * width + x) * 4
    for (let c = 0; c < 4; c++) rgba[target + c] = plate.rgba[source + c]
  }
  for (const drawing of drawings) {
    for (let y = Math.max(0, -drawing.y); y < Math.min(drawing.height, height - drawing.y); y++) {
      for (let x = Math.max(0, -drawing.x); x < Math.min(drawing.width, width - drawing.x); x++) {
        const p = (y * drawing.width + x) * 4
        if (!drawing.rgba[p + 3]) continue
        const target = ((y + drawing.y) * width + x + drawing.x) * 4
        for (let c = 0; c < 4; c++) rgba[target + c] = drawing.rgba[p + c]
      }
    }
  }
  return rgba
}

/** Checkerboard is a display of unavailable data, not filled source artwork. */
export const displayRgba = (rgba: Uint16Array, width: number, height: number) => {
  const result = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const p = y * width + x
    const a = rgba[p * 4 + 3] / 65535
    const gray = (Math.floor(x / 12) + Math.floor(y / 12)) % 2 ? 176 : 128
    for (let c = 0; c < 3; c++) result[p * 3 + c] = Math.round(rgba[p * 4 + c] / 257 * a + gray * (1 - a))
  }
  return result
}

/** Run a whole pre-trimmed shot; refuse a cut or unsupported camera transform. */
export const extractScene = async (options: ExtractOptions) => {
  await initOpenCV()
  const source = resolve(options.source), output = resolve(options.output)
  if (!(await stat(output)).isDirectory()) throw new Error('Reuse an existing output subdirectory')
  if (!['aligned', 'diagnostics'].includes(basename(output))) throw new Error('Use an aligned/ or diagnostics/ output directory')
  const log = options.progress ?? (() => {})
  const paths = await discoverFrames(source)
  const frames: AnalysisFrame[] = [], hashes: string[] = []
  let width = 0, height = 0
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path)
    const frame = snapshot.frame
    if (index && (frame.width !== width || frame.height !== height)) throw new Error('Scene dimensions change')
    width = frame.width; height = frame.height
    frames.push(analysisFrame(frame, options.analysisWidth ?? 640))
    hashes.push(snapshot.sha256)
    log(`Decode ${index + 1}/${paths.length}`)
  }
  const estimates = estimateMotion(frames, index => log(`Register ${index + 1}/${paths.length}`))
  const scene = await analyzeScene(frames, estimates, log)
  const sx = width / frames[0].width, sy = height / frames[0].height
  const motion = estimates.map(p => ({ ...p, x: Math.round(p.x * sx), y: Math.round(p.y * sy) }))
  log(`Found ${scene.regions.length} animation groups; building source-resolution plate`)
  const plate = await buildPlate(paths, hashes, width, height, frames, estimates, motion, scene, log)
  const runId = randomUUID()
  const runStatus = join(output, 'ts-run.json')
  await writeFile(runStatus, JSON.stringify({ runId, status: 'incomplete' }, null, 2) + '\n')
  await writeRgba(join(output, 'ts-background.png'), plate.width, plate.height, plate.rgba)
  await writeDonorMap(join(output, 'ts-background-donors.png'), plate.width, plate.height, plate.donor)
  await writePreview(join(output, 'ts-background-preview.png'), plate.width, plate.height, displayRgba(plate.rgba, plate.width, plate.height))
  const padding = Math.ceil(Math.max(sx, sy) / 2) + 5
  const layers: Layer[] = scene.regions.map(region => {
    const x = Math.floor((region.box[0] + scene.origin[0]) * sx) - padding
    const y = Math.floor((region.box[1] + scene.origin[1]) * sy) - padding
    return { id: region.id, kind: 'animation-group-hypothesis', plate: `ts-layer-${String(region.id).padStart(3, '0')}-plate.png`,
      donors: `ts-layer-${String(region.id).padStart(3, '0')}-donors.png`,
      box: [x, y, Math.ceil(region.box[2] * sx) + 2 * padding, Math.ceil(region.box[3] * sy) + 2 * padding], states: [], placements: [] }
  })
  const anchors = new Map<number, DrawingSample>()
  const staticPlates = layers.map(layer => ({
    rgba: new Uint16Array(layer.box[2] * layer.box[3] * 4),
    changed: new Uint8Array(layer.box[2] * layer.box[3]),
    count: new Uint16Array(layer.box[2] * layer.box[3]),
    visible: new Uint16Array(layer.box[2] * layer.box[3]),
    donor: new Int32Array(layer.box[2] * layer.box[3]).fill(-1),
  }))
  const scoreRows: { frame: number; observed: number; unknown: number; over30: number; meanError: number }[] = []
  const evenWidth = width + width % 2, evenHeight = height + height % 2
  const previewFrames = async function* () {
    for (const [frameIndex, path] of paths.entries()) {
      const frame = await readFrame(path, hashes[frameIndex])
      const visible: { rgba: Uint16Array; width: number; height: number; x: number; y: number }[] = []
      for (const [index, region] of scene.regions.entries()) {
        const layer = layers[index]
        const atlas = staticPlates[index]
        for (let y = 0; y < layer.box[3]; y++) for (let x = 0; x < layer.box[2]; x++) {
          const fx = layer.box[0] + x - motion[frameIndex].x
          const fy = layer.box[1] + y - motion[frameIndex].y
          if (fx >= 0 && fy >= 0 && fx < width && fy < height) atlas.visible[y * layer.box[2] + x]++
        }
        const cut = segmentLayer(frame, frameIndex, frames[0].width, frames[0].height, estimates[frameIndex], scene, region)
        if (!cut) { anchors.delete(layer.id); continue }
        const worldBox: Box = [cut.box[0] + motion[frameIndex].x, cut.box[1] + motion[frameIndex].y, cut.box[2], cut.box[3]]
        const sample = { frame: frameIndex, box: worldBox, rgba: cut.rgba }
        const previous = anchors.get(layer.id)
        const comparison = previous ? compareDrawings(previous, sample, Math.max(8, scene.threshold)) : null
        let state = layer.states.at(-1)
        if (!state || !comparison?.same) {
          const id = layer.states.length
          state = { id, file: `ts-layer-${String(layer.id).padStart(3, '0')}-state-${String(id).padStart(3, '0')}.png`,
            home: frameIndex, box: worldBox, pixels: cut.pixels, frames: [], method: cut.method }
          layer.states.push(state)
          anchors.set(layer.id, sample)
          await writeRgba(join(output, state.file), cut.box[2], cut.box[3], cut.rgba)
        }
        state.frames.push(frameIndex)
        const anchor = anchors.get(layer.id)!
        const x = anchor.box[0] - motion[frameIndex].x, y = anchor.box[1] - motion[frameIndex].y
        layer.placements.push({ frame: frameIndex, state: state.id, x, y, identityError: comparison?.same ? comparison.meanError : 0 })
        visible.push({ rgba: anchor.rgba, width: anchor.box[2], height: anchor.box[3], x, y })
        for (let cy = 0; cy < cut.box[3]; cy++) for (let cx = 0; cx < cut.box[2]; cx++) {
          const from = (cy * cut.box[2] + cx) * 4
          if (!cut.rgba[from + 3]) continue
          const ax = worldBox[0] + cx - layer.box[0], ay = worldBox[1] + cy - layer.box[1]
          if (ax < 0 || ay < 0 || ax >= layer.box[2] || ay >= layer.box[3]) throw new Error('Cutout escaped its layer atlas')
          const p = ay * layer.box[2] + ax
          if (!atlas.count[p]) {
            for (let c = 0; c < 4; c++) atlas.rgba[4 * p + c] = cut.rgba[from + c]
            atlas.donor[p] = frameIndex
          } else for (let c = 0; c < 3; c++) if (Math.abs(atlas.rgba[4 * p + c] - cut.rgba[from + c]) / 257 > Math.max(8, scene.threshold)) atlas.changed[p] = 1
          atlas.count[p]++
        }
      }
      const reconstructed = composite(width, height, plate, motion[frameIndex], visible)
      let observed = 0, over30 = 0, errorSum = 0
      for (let p = 0; p < width * height; p++) if (reconstructed[p * 4 + 3] === 65535) {
        observed++
        let error = 0
        for (let c = 0; c < 3; c++) error = Math.max(error, Math.abs(frame.data[p * 3 + c] - reconstructed[p * 4 + c]) / 257)
        errorSum += error
        if (error > 30) over30++
      }
      scoreRows.push({ frame: frameIndex, observed, unknown: width * height - observed, over30, meanError: observed ? errorSum / observed : 0 })
      const display = displayRgba(reconstructed, width, height)
      const comparison = new Uint8Array(evenWidth * 2 * evenHeight * 3)
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 3; c++) {
        comparison[(y * evenWidth * 2 + x) * 3 + c] = Math.round(frame.data[(y * width + x) * 3 + c] / 257)
        comparison[(y * evenWidth * 2 + evenWidth + x) * 3 + c] = display[(y * width + x) * 3 + c]
      }
      if (frameIndex === 0 || frameIndex === Math.floor(paths.length / 2) || frameIndex === paths.length - 1) {
        await writePreview(join(output, `ts-comparison-${String(frameIndex).padStart(3, '0')}.png`), evenWidth * 2, evenHeight, comparison)
      }
      log(`Extract/recompose ${frameIndex + 1}/${paths.length}: ${visible.length} groups, ${scoreRows.at(-1)!.unknown} unknown pixels`)
      yield comparison
    }
  }
  const fps = options.fps ?? { numerator: 24000, denominator: 1001 }
  if (options.video !== false) await encodeVideo(join(output, 'ts-comparison.mp4'), previewFrames(), evenWidth * 2, evenHeight, fps, paths.length)
  else for await (const _ of previewFrames()) { /* Extraction and checks run without video encoding too. */ }
  for (const [index, layer] of layers.entries()) {
    const atlas = staticPlates[index]
    // This plate is invariant observed artwork only. Changing or singly observed
    // sites belong to drawing states and remain transparent in the static plate.
    for (let p = 0; p < atlas.count.length; p++) if (atlas.changed[p] || atlas.count[p] < 2 || atlas.count[p] !== atlas.visible[p]) {
      atlas.rgba.fill(0, p * 4, p * 4 + 4)
      atlas.donor[p] = -1
    }
    await writeRgba(join(output, layer.plate), layer.box[2], layer.box[3], atlas.rgba)
    await writeDonorMap(join(output, layer.donors), layer.box[2], layer.box[3], atlas.donor)
    await writePreview(join(output, layer.plate.replace('.png', '-preview.png')), layer.box[2], layer.box[3], displayRgba(atlas.rgba, layer.box[2], layer.box[3]))
  }
  const result = {
    schema: 'cadence-scene-layers', schemaVersion: 1, status: 'experimental', runId,
    implementation: { engine: '@banou/opencv-wasm', version: '0.0.6', algorithm: 'translation-consensus-grabcut',
      pixelPolicy: 'unmodified source BGR16, integer placement, binary inferred alpha' },
    source: { directory: source, width, height, frames: paths.map((path, i) => ({ file: basename(path), sha256: hashes[i] })), fps },
    analysis: { width: frames[0].width, height: frames[0].height, noise: scene.noise, threshold: scene.threshold },
    background: { file: 'ts-background.png', donors: 'ts-background-donors.png', width: plate.width, height: plate.height, origin: plate.origin,
      support: 'Conditional repeated observations; alpha zero means no accepted source data.' },
    donorEncoding: 'Gray16 PNG: 0 unknown, otherwise source frame index + 1. Source xy = plate origin + pixel xy - frame motion.',
    motion: motion.map((pose, i) => ({ ...pose, subpixelEstimate: [estimates[i].x * sx, estimates[i].y * sy] })),
    layers, review: scoreRows,
    comparison: { video: options.video !== false ? 'ts-comparison.mp4' : null,
      stills: [...new Set([0, Math.floor(paths.length / 2), paths.length - 1])].map(index => `ts-comparison-${String(index).padStart(3, '0')}.png`),
      left: 'original', right: 'reconstructed with checkerboard for unknowns', clock: 'source fps; not interpolated' },
    limitations: [
      'Translation-only initial model, integer source-preserving placement; rotation/scale and scene cuts refuse.',
      'Animation groups are temporal evidence components, not verified semantic objects or depth ordering.',
      'Independent object transforms and hidden silhouettes are not solved; groups use camera coordinates.',
      'Static objects sharing all background motion are not distinguishable from the background by this evidence.',
      'Binary source-color silhouettes are not recovered physical mattes. Grain is retained in selected source pixels.',
      'Foreground plates contain only observed invariant artwork; changing artwork is stored in states.',
      'Unknown data stays transparent. Reconstruction errors do not prove correct ownership.',
    ],
  }
  await writeFile(join(output, 'ts-layers.json'), JSON.stringify(result, null, 2) + '\n')
  await writeFile(runStatus, JSON.stringify({ runId, status: 'complete', manifest: 'ts-layers.json' }, null, 2) + '\n')
  return result
}
