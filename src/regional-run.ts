import { randomUUID } from 'node:crypto'
import { readFile, stat, writeFile } from 'node:fs/promises'
import { basename, join, resolve } from 'node:path'
import { initOpenCV } from '@banou/opencv-wasm'
import { analysisFrame, discoverFrames, encodeVideo, readFrame, readFrameSnapshot } from './io.ts'
import { renderRegionalReview } from './regional-render.ts'
import {
  analyzeMotionPairs, analyzeRegionalTiming, regionalFineGrid, trackRegionalMotion,
  type RegionalOptions,
} from './regions.ts'
import type { AnalysisFrame } from './types.ts'

type Clock = { numerator: number; denominator: number }
type SourceIdentity = { file: string; sha256: string }

export type RegionalRunOptions = {
  source: string
  output: string
  analysisWidth?: number
  fps?: Clock
  video?: boolean
  motion?: Omit<RegionalOptions, 'onProgress'>
  progress?: (message: string) => void
}

function validateClock(fps: Clock): void {
  if (!Number.isSafeInteger(fps.numerator) || fps.numerator < 1
    || !Number.isSafeInteger(fps.denominator) || fps.denominator < 1) {
    throw new RangeError('Frame rate must be a positive rational clock')
  }
}

async function sourceClock(source: string, frames: SourceIdentity[], explicit?: Clock) {
  if (explicit) { validateClock(explicit); return { fps: explicit, origin: 'explicit' } }
  try {
    const reference = JSON.parse(await readFile(new URL('../test/reference/scenes.json', import.meta.url), 'utf8')) as {
      fps: string; scenes: { name: string; aliases?: string[]; frames: SourceIdentity[] }[]
    }
    const scene = reference.scenes.find(entry => (entry.name === basename(source) || entry.aliases?.includes(basename(source)))
      && entry.frames.length === frames.length
      && entry.frames.every((frame, index) => frame.file === frames[index].file && frame.sha256 === frames[index].sha256))
    if (scene) {
      const clock = /^(\d+)\/(\d+)$/.exec(reference.fps)
      if (!clock) throw new Error('Invalid frame rate in the source reference manifest')
      const fps = { numerator: Number(clock[1]), denominator: Number(clock[2]) }
      validateClock(fps)
      return { fps, origin: 'matching-source-reference-manifest' }
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error
  }
  return { fps: { numerator: 24000, denominator: 1001 }, origin: 'assumed-default; PNG frames contain no clock' }
}

function measure(frames: AnalysisFrame[], options: RegionalRunOptions, log: (message: string) => void) {
  const sequence = analyzeMotionPairs(frames, {
    ...options.motion, onProgress: (done, total) => log(`Motion pairs ${done}/${total}`),
  })
  log('Track motion support through the whole shot')
  const tracks = trackRegionalMotion(sequence)
  const timing = analyzeRegionalTiming(frames, sequence, tracks, (done, total) => log(`Drawing evidence ${done}/${total}`))
  const pairs = sequence.pairs.map(pair => {
    let accepted = 0, roundTripSum = 0
    for (let p = 0; p < pair.flow.valid.length; p++) {
      if (pair.flow.valid[p]) { accepted++; roundTripSum += pair.flow.roundTrip[p] }
    }
    return {
      frame: pair.frame, nextFrame: pair.frame + 1, pan: pair.flow.pan,
      support: { accepted, total: pair.flow.valid.length, coverage: accepted / pair.flow.valid.length,
        meanRoundTrip: accepted ? roundTripSum / accepted : null },
      grids: pair.grids,
    }
  })
  let sampleCount = 0, unassignedTrackCount = 0, unassignedSampleCount = 0
  for (const track of tracks.tracks) {
    sampleCount += track.samples.length
    if (track.group === null) { unassignedTrackCount++; unassignedSampleCount += track.samples.length }
  }
  const coverage = sequence.pairs.map(pair => {
    const grid = regionalFineGrid(pair), assigned = new Set(tracks.frames[pair.frame].observations.flatMap(observation => observation.cells))
    let coherentCells = 0, coherentArea = 0, assignedArea = 0
    for (const [index, cell] of grid.cells.entries()) {
      if (cell.coherent) { coherentCells++; coherentArea += cell.width * cell.height }
      if (assigned.has(index)) assignedArea += cell.width * cell.height
    }
    const observations = timing.frames[pair.frame].observations
    const visible = observations.filter(observation => observation.cells.length > 0)
    return {
      frame: pair.frame, totalCells: grid.cells.length, coherentCells, assignedCells: assigned.size,
      unassignedCoherentCells: coherentCells - assigned.size,
      coherentCellFootprintFraction: coherentArea / (sequence.width * sequence.height),
      assignedCellFootprintFraction: assignedArea / (sequence.width * sequence.height),
      visibleGroups: visible.length, unobservedGroups: observations.length - visible.length,
      events: {
        held: visible.filter(observation => observation.event.status === 'held').length,
        changed: visible.filter(observation => observation.event.status === 'changed').length,
        unknown: visible.filter(observation => observation.event.status === 'unknown').length,
      },
    }
  })
  return {
    motion: { width: sequence.width, height: sequence.height, frameCount: sequence.frameCount, pairs },
    tracks, timing,
    grouping: {
      trackCount: tracks.tracks.length, assignedTrackCount: tracks.tracks.length - unassignedTrackCount, unassignedTrackCount,
      sampleCount, assignedSampleCount: sampleCount - unassignedSampleCount, unassignedSampleCount,
      sampleMeaning: 'One coherent analysis-grid cell observation in one frame pair; not an object or source pixel.',
      footprintMeaning: 'Coarse cell area, not pixel-accurate motion validity, ownership or correctness.',
      frames: coverage,
    },
    review: sequence.pairs.map(pair => ({ frame: pair.frame, cells: regionalFineGrid(pair).cells })),
  }
}

/** Node-only disk adapter. The three regional-analysis stages remain browser-compatible. */
export async function runRegionalScene(options: RegionalRunOptions) {
  const source = resolve(options.source), output = resolve(options.output)
  if (!(await stat(output)).isDirectory() || !['aligned', 'diagnostics'].includes(basename(output))) {
    throw new Error('Reuse an existing aligned/ or diagnostics/ output directory')
  }
  const analysisWidth = options.analysisWidth ?? 640
  if (!Number.isSafeInteger(analysisWidth) || analysisWidth < 64 || analysisWidth > 1920) {
    throw new RangeError('Analysis width must be an integer from 64 to 1920')
  }
  if (options.fps) validateClock(options.fps)
  if (options.motion?.cellSizes?.length === 0) throw new RangeError('The regional review requires at least one pooling scale')
  await initOpenCV()
  const paths = await discoverFrames(source), frames: AnalysisFrame[] = [], identities: SourceIdentity[] = []
  const log = options.progress ?? (() => {})
  let width = 0, height = 0
  for (const [index, path] of paths.entries()) {
    const snapshot = await readFrameSnapshot(path), frame = snapshot.frame
    if (index && (frame.width !== width || frame.height !== height)) throw new Error('Scene dimensions change')
    width = frame.width; height = frame.height
    frames.push(analysisFrame(frame, analysisWidth))
    identities.push({ file: basename(path), sha256: snapshot.sha256 })
    log(`Decode ${index + 1}/${paths.length}`)
  }
  const clock = await sourceClock(source, identities, options.fps)
  const regional = measure(frames, options, log)
  const scene = basename(source).replace(/[^a-zA-Z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'scene'
  const stem = `regional-${scene}`, reportFile = `${stem}.json`, videoFile = `${stem}.mp4`
  const runFile = `${stem}-run.json`, runId = randomUUID(), video = options.video !== false
  const reviewPairs = new Map(regional.review.map(pair => [pair.frame, pair.cells]))
  const events = new Map(regional.timing.frames.map(frame => [frame.frame, frame.observations.filter(observation => observation.cells.length > 0)]))
  const render = async function* () {
    for (const [frameIndex, path] of paths.entries()) {
      const frame = await readFrame(path, identities[frameIndex].sha256)
      const review = renderRegionalReview(frame, frames[0].width, frames[0].height,
        reviewPairs.get(frameIndex) ?? [], events.get(frameIndex) ?? [], frameIndex)
      log(`Review ${frameIndex + 1}/${paths.length}`)
      yield review.data
    }
  }
  const result = {
    schema: 'cadence-regional-motion', schemaVersion: 1, status: 'experimental', runId,
    source: { directory: source, width, height, frameCount: paths.length, frames: identities, fps: clock.fps, clockOrigin: clock.origin },
    analysis: { width: frames[0].width, height: frames[0].height,
      sourcePixelsPerAnalysisPixel: { x: width / frames[0].width, y: height / frames[0].height } },
    files: { report: reportFile, video: video ? videoFile : null, status: runFile },
    motion: regional.motion, tracks: regional.tracks, timing: regional.timing, grouping: regional.grouping,
    review: { originalSide: 'left', frameCount: paths.length, width: width * 2, height: height + height % 2 + 96,
      originalDisplay: 'Source RGB rounded to 8-bit for display, then lossily H.264 encoded; the video is not a bit-exact source copy.',
      finalFrame: 'No outgoing pair; no repeated motion or drawing-change evidence.' },
    limitations: [
      'Coarse motion groups are hypotheses, not extracted layers or pixel-accurate silhouettes.',
      'All pooling scales summarize the same measurements, not independent motion estimates.',
      'Co-moving artwork remains unresolved. Unsupported observations are not proof of static content.',
      'Tracking follows coarse motion sites, not verified character identity. Unassigned tracklets remain explicit.',
      'Appearance-only timing regrouping is not implemented; shared motion can merge different objects.',
      'Drawing events compare supported interiors under one translation; unknown is not held.',
      'Occlusion, reveal, lighting and registration error can produce appearance changes; changed is not a certified animator redraw.',
      'This source-clock review neither interpolates frames nor exports new artwork.',
      'Dense fields are omitted from this report; use the browser-compatible core API to inspect them.',
    ],
  }
  await writeFile(join(output, runFile), JSON.stringify({ runId, status: 'incomplete', report: reportFile, video: video ? videoFile : null }) + '\n')
  if (video) await encodeVideo(join(output, videoFile), render(), result.review.width, result.review.height, clock.fps, paths.length)
  await writeFile(join(output, reportFile), JSON.stringify(result) + '\n')
  await writeFile(join(output, runFile), JSON.stringify({ runId, status: 'complete', report: reportFile, video: video ? videoFile : null }) + '\n')
  log(`Regional report complete: ${join(output, reportFile)}`)
  return result
}
