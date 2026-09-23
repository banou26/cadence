import { createHash, randomUUID } from 'node:crypto'
import { readFile, stat, writeFile } from 'node:fs/promises'
import { availableParallelism } from 'node:os'
import { basename, join, resolve } from 'node:path'
import { initOpenCV } from '@banou/opencv-wasm'
import type { Remote } from 'osra'
import { discoverFrames, encodeVideo } from './io.ts'
import { regionalJobs, type RegionalWorkerApi } from './regional-jobs.ts'
import { createRegionalPool } from './regional-pool.ts'
import { groupMotionHistories, type MotionHistoryOptions } from './motion-groups.ts'
import { completeMotionSupport, type MotionCompletionOptions } from './motion-completion.ts'
import {
  finishRegionalTiming, regionalFineGrid, trackRegionalMotion,
  type RegionalOptions, type RegionalSupportSequence, type RegionalAnalysis,
} from './regions.ts'
import type { AnalysisFrame } from './types.ts'

type Clock = { numerator: number; denominator: number }
type SourceIdentity = { file: string; sha256: string }
type RunJobs = <Input, Output>(items: readonly Input[], run: (api: RegionalWorkerApi | Remote<RegionalWorkerApi>, item: Input, index: number) => Promise<Output>) => AsyncGenerator<Output>
type StageTimes = Record<'decode' | 'motion' | 'tracking' | 'motionHistory' | 'completion' | 'timing' | 'render', number>

export type RegionalRunOptions = {
  source: string
  output: string
  analysisWidth?: number
  fps?: Clock
  video?: boolean
  /** Zero runs inline; otherwise use this many Osra worker threads (default: up to four). */
  workers?: number
  motion?: Omit<RegionalOptions, 'onProgress'>
  history?: MotionHistoryOptions
  completion?: MotionCompletionOptions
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

async function measure(frames: AnalysisFrame[], options: RegionalRunOptions, log: (message: string) => void, runJobs: RunJobs, ms: StageTimes) {
  const indices = frames.slice(1).map((_, index) => index)
  const measurements: ReturnType<typeof regionalJobs.motion>[] = []
  let started = performance.now()
  for await (const result of runJobs(indices, async (api, index) => api.motion(frames[index], frames[index + 1], index, options.motion))) {
    measurements.push(result)
    log(`Motion pairs ${measurements.length}/${indices.length}`)
  }
  ms.motion = performance.now() - started
  const sequence: RegionalSupportSequence = {
    width: frames[0].width, height: frames[0].height, frameCount: frames.length, pairs: measurements.map(m => m.pair),
  }
  log('Track motion support through the whole shot')
  started = performance.now()
  const tracks = trackRegionalMotion(sequence)
  ms.tracking = performance.now() - started
  started = performance.now()
  const motionHistory = groupMotionHistories(tracks, options.history)
  ms.motionHistory = performance.now() - started
  log(`Motion-history grouping: ${tracks.groups.length} regions -> ${motionHistory.families.length} families`)
  started = performance.now()
  const completion = completeMotionSupport(sequence, motionHistory, options.completion)
  ms.completion = performance.now() - started
  log('Complete bounded support holes and borders; inferred coverage stays separate from measurements')
  started = performance.now()
  // Timing reads only fine-cell geometry; do not copy the other four grids again.
  const timingPairs = sequence.pairs.map(pair => ({ ...pair, grids: [regionalFineGrid(pair)] }))
  const events: RegionalAnalysis['frames'] = [], groupIds = tracks.groups.map(group => group.id)
  for await (const event of runJobs(indices, async (api, index) => api.timing(
    frames[index], frames[index + 1], timingPairs[index], tracks.frames[index].observations,
    { groupIds, previous: index ? { pair: timingPairs[index - 1], observations: tracks.frames[index - 1].observations } : undefined },
  ))) {
    events.push(event)
    log(`Drawing evidence ${events.length}/${indices.length}`)
  }
  const timing = finishRegionalTiming(events, groupIds)
  ms.timing = performance.now() - started
  const pairs = measurements.map(({ pair, pan, support }) => ({
    frame: pair.frame, nextFrame: pair.frame + 1, pan, support, grids: pair.grids,
  }))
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
    tracks, motionHistory, completion, timing,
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

/** Node-only disk adapter. Regional inference remains browser-compatible. */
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
  if (options.workers !== undefined && (!Number.isSafeInteger(options.workers) || options.workers < 0 || options.workers > 32)) {
    throw new RangeError('Workers must be an integer from 0 to 32; zero runs inline')
  }
  if (options.motion?.cellSizes?.length === 0) throw new RangeError('The regional review requires at least one pooling scale')
  const paths = await discoverFrames(source), frames: AnalysisFrame[] = [], identities: SourceIdentity[] = []
  const workers = Math.min(options.workers ?? Math.min(4, availableParallelism()), paths.length)
  const ms: StageTimes = { decode: 0, motion: 0, tracking: 0, motionHistory: 0, completion: 0, timing: 0, render: 0 }
  let started = performance.now()
  const pool = workers ? createRegionalPool(workers) : undefined
  const runJobs: RunJobs = async function* (items, run) {
    if (pool) yield* pool.mapOrdered(items, run)
    else for (const [index, item] of items.entries()) yield await run(regionalJobs, item, index)
  }
  try {
    if (!pool) await initOpenCV()
    const log = options.progress ?? (() => {})
    let width = 0, height = 0
    for await (const snapshot of runJobs(paths, async (api, path) => api.decode(path, analysisWidth))) {
      if (frames.length && (snapshot.width !== width || snapshot.height !== height)) throw new Error('Scene dimensions change')
      width = snapshot.width; height = snapshot.height
      identities.push({ file: basename(paths[frames.length]), sha256: snapshot.sha256 })
      frames.push(snapshot.analysis)
      log(`Decode ${frames.length}/${paths.length}`)
    }
    ms.decode = performance.now() - started
    const clock = await sourceClock(source, identities, options.fps)
    const regional = await measure(frames, options, log, runJobs, ms)
    const scene = basename(source).replace(/[^a-zA-Z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'scene'
    const stem = `regional-${scene}`, reportFile = `${stem}.json`, videoFile = `${stem}.mp4`
    const runFile = `${stem}-run.json`, runId = randomUUID(), video = options.video !== false
    const reviewPairs = new Map(regional.review.map(pair => [pair.frame, pair.cells]))
    const families = new Map(regional.motionHistory.frames.map(frame => [frame.frame, frame.observations]))
    const verifySource = async (index: number) => {
      if (createHash('sha256').update(await readFile(paths[index])).digest('hex') !== identities[index].sha256) {
        throw new Error(`Source frame changed since analysis (SHA-256 mismatch): ${paths[index]}`)
      }
    }
    const verifyAllSources = async () => { for (let i = 0; i < paths.length; i++) await verifySource(i) }
    const render = async function* () {
      let frameIndex = 0
      for await (const review of runJobs(paths, async (api, path, index) => api.review(
        path, identities[index].sha256, frames[0].width, frames[0].height,
        reviewPairs.get(index) ?? [], families.get(index) ?? [], index, 'motion-history',
      ))) {
        // Prefetch must not hide source edits made after a worker read this frame.
        await verifySource(frameIndex)
        log(`Review ${frameIndex + 1}/${paths.length}`)
        yield review.data
        frameIndex++
      }
      // This runs before encodeVideo publishes its temporary movie.
      await verifyAllSources()
    }
    const result = {
      schema: 'cadence-regional-motion', schemaVersion: 1, status: 'experimental', runId,
      source: { directory: source, width, height, frameCount: paths.length, frames: identities, fps: clock.fps, clockOrigin: clock.origin },
      analysis: { width: frames[0].width, height: frames[0].height,
        sourcePixelsPerAnalysisPixel: { x: width / frames[0].width, y: height / frames[0].height } },
      execution: { workers, milliseconds: ms },
      files: { report: reportFile, video: video ? videoFile : null, status: runFile },
      motion: regional.motion, tracks: regional.tracks, motionHistory: regional.motionHistory, completion: regional.completion,
      timing: regional.timing, grouping: regional.grouping,
      review: { originalSide: 'left', frameCount: paths.length, width: width * 2, height: height + height % 2 + 96,
        grouping: 'motion-history families; original region identities and timing remain separate in the report',
        originalDisplay: 'Source RGB rounded to 8-bit for display, then lossily H.264 encoded; the video is not a bit-exact source copy.',
        finalFrame: 'No outgoing pair; no repeated motion or drawing-change evidence.' },
      limitations: [
        'Coarse motion groups are hypotheses, not extracted layers or pixel-accurate silhouettes.',
        'Global families join supported regions with matching translation histories; unknown cells are not filled.',
        'Completion separately proposes bounded holes/borders from geometry. It does not update motion, families, timing or the measured-support review.',
        'No nearby competitor is not proof of ownership: completely unobserved objects can still be included by inferred completion.',
        'A motion family may contain distinct co-moving objects. Original region IDs and drawing timing are preserved.',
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
    started = performance.now()
    if (video) await encodeVideo(join(output, videoFile), render(), result.review.width, result.review.height, clock.fps, paths.length)
    else await verifyAllSources()
    ms.render = performance.now() - started
    await writeFile(join(output, reportFile), JSON.stringify(result) + '\n')
    await writeFile(join(output, runFile), JSON.stringify({ runId, status: 'complete', report: reportFile, video: video ? videoFile : null }) + '\n')
    log(`Regional report complete: ${join(output, reportFile)}`)
    return result
  } finally {
    await pool?.close()
  }
}
