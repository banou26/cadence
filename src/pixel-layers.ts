import { measurePairChange, type PairChangeOptions } from './pixel-change.ts'
import { candidateMotions, coarseTranslation, refineTranslation, type CandidateMotion, type TranslationFit } from './pixel-camera.ts'
import { cameraPath, drawingSilhouette, pairEvidence, worldAtlas, type CameraPath, type DrawingEvidence, type SilhouetteOptions } from './pixel-drawings.ts'
import { pixelLuma, type PixelFrame, type Translation } from './pixel-frame.ts'
import { addPlateSamples, finishPlate, plateReference, plateStatistics, type LayerPlate } from './pixel-plate.ts'
import type { Box } from './types.ts'

/** Frames of one shot, decoded on demand at full resolution. */
export type PixelFrameSource = { count: number; width: number; height: number; frame: (index: number) => Promise<PixelFrame> }

/** Awaited between frames; throwing cancels the stage. */
export type StageProgress = (done: number, total: number) => void | Promise<void>

/** `motions[p]` lists every rigid motion found for pair p, the camera first. */
export type MeasuredCamera = CameraPath & { fits: TranslationFit[]; coarse: (Translation & { response: number })[]; motions: CandidateMotion[][] }

/** Per pair, the camera track's candidate: tracks follow the nearest candidate within `continuity` pixels, the most block support wins. */
export function cameraTrack(found: CandidateMotion[][], continuity = 2): (CandidateMotion | undefined)[] {
  const tracks: { support: number; members: (CandidateMotion | undefined)[] }[] = []
  for (const [pair, candidates] of found.entries()) {
    const taken = new Set<number>()
    for (const candidate of candidates) {
      let best = -1, distance = continuity
      for (const [i, track] of tracks.entries()) {
        const last = track.members[pair - 1]
        if (!last || taken.has(i)) continue
        const d = Math.hypot(last.dx - candidate.dx, last.dy - candidate.dy)
        if (d <= distance) { best = i; distance = d }
      }
      if (best < 0) { tracks.push({ support: 0, members: [] }); best = tracks.length - 1 }
      taken.add(best)
      tracks[best].members[pair] = candidate
      tracks[best].support += candidate.blocks
    }
  }
  return tracks.reduce((a, b) => b.support > a.support ? b : a, tracks[0] ?? { support: 0, members: [] }).members
}

/**
 * Candidate motions are linked across pairs into tracks, each continuing the nearest candidate of the
 * previous pair within `continuity` pixels. The camera is the track with the most block support over the
 * whole shot, so a layer that wins a single pair, such as trees sliding over a static scene, cannot
 * become the camera. Pairs where that track has no candidate take the one nearest its last step.
 * `start` overrides the camera for a pair.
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
  const camera = cameraTrack(found, continuity)
  const fits: TranslationFit[] = [], motions: CandidateMotion[][] = []
  for (let pair = 0; pair < found.length; pair++) {
    const start = options.start?.(pair), last = fits[fits.length - 1] ?? coarse[pair]
    const nearest = found[pair].reduce<CandidateMotion | undefined>((best, c) => !best || Math.hypot(c.dx - last.dx, c.dy - last.dy) < Math.hypot(best.dx - last.dx, best.dy - last.dy) ? c : best, undefined)
    let chosen: TranslationFit | undefined = start ? undefined : camera[pair] ?? nearest
    if (!chosen) {
      const a = pixelLuma(await source.frame(pair)), b = pixelLuma(await source.frame(pair + 1))
      chosen = refineTranslation(a, b, source.width, source.height, start ?? coarse[pair])
    }
    fits.push(chosen)
    motions.push([{ ...chosen, blocks: 'blocks' in chosen ? chosen.blocks as number : 0 }, ...found[pair].filter(c => Math.hypot(c.dx - chosen.dx, c.dy - chosen.dy) >= .15)])
  }
  return { ...cameraPath(source.width, source.height, fits), fits, coarse, motions }
}

export type PairSummary = { forward: number; backward: number; noise: number; evidence: number }

export type MeasuredEvidence = DrawingEvidence & { summaries: PairSummary[]; options: PairChangeOptions }

export async function measureDrawingEvidence(source: PixelFrameSource, camera: CameraPath & { motions?: CandidateMotion[][] },
  options: PairChangeOptions & { dilation?: number; inkDilation?: number; progress?: StageProgress } = {}): Promise<MeasuredEvidence> {
  const atlas = worldAtlas(camera), dilation = options.dilation ?? 1, inkDilation = options.inkDilation ?? 1
  const { progress, dilation: _, inkDilation: __, ...changeOptions } = options
  const pairs: DrawingEvidence['pairs'] = [], summaries: PairSummary[] = []
  let previous = await source.frame(0)
  for (let pair = 0; pair < source.count - 1; pair++) {
    await progress?.(pair, source.count - 1)
    const next = await source.frame(pair + 1), step = camera.positions[pair + 1], base = camera.positions[pair]
    const d = { dx: step.dx - base.dx, dy: step.dy - base.dy }
    const others = camera.motions?.[pair]?.slice(1) ?? []
    const forward = measurePairChange(previous, next, d, { ...changeOptions, otherMotions: others })
    const backward = measurePairChange(next, previous, { dx: -d.dx, dy: -d.dy }, { ...changeOptions, otherMotions: others.map(m => ({ dx: -m.dx, dy: -m.dy })) })
    const evidence = pairEvidence(camera, atlas, pair, forward, backward, dilation, inkDilation)
    pairs.push(evidence)
    summaries.push({ forward: forward.changed, backward: backward.changed, noise: forward.noise, evidence: evidence.indices.length })
    previous = next
  }
  return { camera, atlas, dilation, inkDilation, pairs, summaries, options: changeOptions }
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

export async function sceneSilhouettes(evidence: DrawingEvidence, options: SilhouetteOptions & { progress?: StageProgress } = {}): Promise<SceneSilhouettes> {
  const { progress, ...silhouetteOptions } = options, { width, height } = evidence.camera, frames: SceneSilhouettes['frames'] = []
  for (let frame = 0; frame <= evidence.pairs.length; frame++) {
    await progress?.(frame, evidence.pairs.length + 1)
    const silhouette = drawingSilhouette(evidence, frame, silhouetteOptions)
    frames.push({ packed: packMask(silhouette.mask), area: silhouette.components.reduce((sum, c) => sum + c.area, 0), components: silhouette.components })
  }
  return { width, height, options: silhouetteOptions, frames }
}

/** Two passes: a plain mean outside the drawings, then a mean of the samples near it. */
export async function buildLayerPlate(source: PixelFrameSource, camera: CameraPath, silhouettes: SceneSilhouettes,
  options: { margin?: number; floor?: number; progress?: StageProgress } = {}): Promise<LayerPlate> {
  const atlas = worldAtlas(camera), margin = options.margin ?? 3, size = source.width * source.height
  const first = plateStatistics(atlas)
  for (let frame = 0; frame < source.count; frame++) {
    await options.progress?.(frame, source.count * 2)
    addPlateSamples(first, camera, frame, await source.frame(frame), unpackMask(silhouettes.frames[frame].packed, size), margin)
  }
  const reference = plateReference(first, options.floor ?? 4), trimmed = plateStatistics(atlas)
  for (let frame = 0; frame < source.count; frame++) {
    await options.progress?.(source.count + frame, source.count * 2)
    addPlateSamples(trimmed, camera, frame, await source.frame(frame), unpackMask(silhouettes.frames[frame].packed, size), margin, reference)
  }
  return finishPlate(trimmed)
}
