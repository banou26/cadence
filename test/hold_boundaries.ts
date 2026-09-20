/** Preserve independently established drawing boundaries when candidate masks or layer IDs change. */
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { type Entry } from './extract.ts'
import { type Scene, statePaths } from './layer_files.ts'
import { raster, crop, readImage } from './wasm.ts'
import { requireValue } from './io.ts'

/** Visible per-frame silhouettes and the saved drawing identity on each source frame. */
export interface BaselineTrack { layer: number; entries: Map<number, Entry>; states: Map<number, number> }
/** Bidirectional overlap evidence for one proposed baseline identity. */
export interface TrackMatch { layer: number; shared_frames: number; overlap_pixels: number; candidate_pixels: number; baseline_pixels: number; candidate_coverage: number; baseline_coverage: number }
/** Audit of conservative hold splitting; unmatched or ambiguous tracks fall back to single frames. */
export interface HoldReport { status: 'matched' | 'unmatched' | 'ambiguous'; baseline_layer: number | null; matches: TrackMatch[]; input_runs: number; input_frames: number; output_runs: number; new_visibility_frames: number[]; singleton_fallback: boolean }

const area = (entry: Entry) => entry.mask.data.reduce((sum, value) => sum + value, 0)
const entriesByFrame = (entries: Iterable<Entry>) => {
  const at = new Map<number, Entry>()
  for (const entry of entries) {
    requireValue(entry && [entry.frame, entry.x, entry.y, entry.width, entry.height].every(Number.isSafeInteger) && entry.frame >= 0 && entry.width > 0 && entry.height > 0, 'Integer frame/corner and positive entry dimensions required')
    requireValue(entry.mask?.data instanceof Uint8Array && entry.mask.rows === entry.height && entry.mask.cols === entry.width && entry.mask.channels === 1 && entry.mask.data.length === entry.width * entry.height && entry.mask.data.every(v => v === 0 || v === 1) && entry.mask.data.some(Boolean), 'Nonempty binary entry mask required')
    requireValue(!at.has(entry.frame), 'One entry per frame required'); at.set(entry.frame, entry)
  }
  return at
}
/** Load saved alpha masks, clip them to source frames, and retain drawing labels even when invisible. */
export function loadBaselineTracks(root: string, filename = 'layers.json'): BaselineTrack[] {
  const scene = JSON.parse(readFileSync(join(root, filename), 'utf8')) as Pick<Scene, 'size' | 'frames' | 'layers'>
  const [width, height] = scene.size, count = scene.frames, identifiers = new Set<number>()
  requireValue([width, height, count].every(v => Number.isSafeInteger(v) && v > 0), 'Invalid source geometry')
  return scene.layers.map(layer => {
    requireValue(!identifiers.has(layer.layer), 'Duplicate baseline layer ID'); identifiers.add(layer.layer)
    const drawings = statePaths(root, layer).map(path => {
      const rgba = readImage(path)
      requireValue(rgba.channels === 4 && (rgba.data instanceof Uint8Array || rgba.data instanceof Uint16Array), `Invalid state RGBA: ${path}`)
      const alpha = raster(rgba.rows, rgba.cols, 1, Uint8Array)
      for (let p = 0; p < alpha.data.length; p++) alpha.data[p] = Number(rgba.data[p * 4 + 3] > 0)
      return alpha
    })
    const entries = new Map<number, Entry>(), states = new Map<number, number>()
    for (const { frame, state, x, y } of layer.placements) {
      requireValue([frame, state, x, y].every(Number.isSafeInteger) && frame >= 0 && frame < count && state >= 0 && state < drawings.length, 'Invalid baseline placement')
      requireValue(!states.has(frame), 'Duplicate baseline placement frame'); states.set(frame, state)
      const mask = drawings[state], left = Math.max(0, x), top = Math.max(0, y), right = Math.min(width, x + mask.cols), bottom = Math.min(height, y + mask.rows)
      if (right <= left || bottom <= top) continue
      const visible = crop(mask, left - x, top - y, right - left, bottom - top)
      if (visible.data.some(Boolean)) entries.set(frame, { frame, x: left, y: top, width: right - left, height: bottom - top, mask: visible })
    }
    return { layer: layer.layer, entries, states }
  })
}
const intersection = (a: Entry, b: Entry) => {
  let sum = 0
  for (let y = Math.max(a.y, b.y); y < Math.min(a.y + a.height, b.y + b.height); y++) for (let x = Math.max(a.x, b.x); x < Math.min(a.x + a.width, b.x + b.width); x++) sum += Number(!!a.mask.data[(y - a.y) * a.width + x - a.x] && !!b.mask.data[(y - b.y) * b.width + x - b.x])
  return sum
}
/** Split proposed runs at matched baseline changes and gaps; never merge runs or certify a new identity. */
export function constrainHolds(entries: Entry[], candidateRuns: number[][], baselineTracks: BaselineTrack[]): { runs: number[][]; report: HoldReport } {
  const at = entriesByFrame(entries), flattened: number[] = []
  for (const run of candidateRuns) { requireValue(Array.isArray(run) && run.length > 0 && run.every(Number.isSafeInteger), 'Nonempty integer runs required'); flattened.push(...run) }
  requireValue(flattened.length === at.size && flattened.every((v, i) => at.has(v) && (i === 0 || v > flattened[i - 1])), 'Runs must partition entries in source-frame order')
  const scores: TrackMatch[] = [], byId = new Map<number, BaselineTrack>()
  for (const track of baselineTracks) {
    requireValue(Number.isSafeInteger(track.layer) && track.layer > 0 && !byId.has(track.layer), 'Unique positive baseline layer IDs required'); byId.set(track.layer, track)
    const baseline = entriesByFrame(track.entries.values())
    requireValue([...track.states].every(([frame, state]) => [frame, state].every(v => Number.isSafeInteger(v) && v >= 0)), 'Invalid baseline state timeline')
    requireValue([...baseline.keys()].every(frame => track.states.has(frame)), 'Baseline entries missing state labels')
    const common = [...at.keys()].filter(frame => baseline.has(frame)), overlap = common.reduce((s, frame) => s + intersection(at.get(frame)!, baseline.get(frame)!), 0)
    const candidateArea = common.reduce((s, frame) => s + area(at.get(frame)!), 0), baselineArea = common.reduce((s, frame) => s + area(baseline.get(frame)!), 0)
    scores.push({ layer: track.layer, shared_frames: common.length, overlap_pixels: overlap, candidate_pixels: candidateArea, baseline_pixels: baselineArea, candidate_coverage: overlap / Math.max(candidateArea, 1), baseline_coverage: overlap / Math.max(baselineArea, 1) })
  }
  const ranked = scores.slice().sort((a, b) => b.overlap_pixels - a.overlap_pixels || a.layer - b.layer), primary = ranked[0]
  let status: HoldReport['status'] = 'unmatched', track: BaselineTrack | undefined
  if (primary?.overlap_pixels) {
    if (ranked.slice(1).some(row => row.overlap_pixels > 0 && (row.baseline_coverage >= .25 || row.candidate_coverage >= .25))) status = 'ambiguous'
    else if (primary.candidate_coverage >= .5 && primary.baseline_coverage >= .5) { status = 'matched'; track = byId.get(primary.layer) }
  }
  const report: HoldReport = { status, baseline_layer: track?.layer ?? null, matches: scores, input_runs: candidateRuns.length, input_frames: at.size, output_runs: 0, new_visibility_frames: [], singleton_fallback: !track }
  if (!track) { const runs = flattened.map(frame => [frame]); report.output_runs = runs.length; return { runs, report } }
  const segments = new Map<number, number>(); let segment = -1, previousFrame: number | undefined, previousState: number | undefined
  for (const [frame, state] of [...track.states].sort((a, b) => a[0] - b[0])) {
    if (previousFrame === undefined || frame !== previousFrame + 1 || state !== previousState) segment++
    segments.set(frame, segment); previousFrame = frame; previousState = state
  }
  const runs: number[][] = []
  for (const run of candidateRuns) {
    let current: number[] = [], previousToken = ''; previousFrame = undefined
    for (const frame of run) {
      const token = segments.has(frame) ? `known:${segments.get(frame)}` : `new:${frame}`
      if (current.length && (token !== previousToken || frame !== previousFrame! + 1)) { runs.push(current); current = [] }
      current.push(frame); if (!segments.has(frame)) report.new_visibility_frames.push(frame)
      previousToken = token; previousFrame = frame
    }
    if (current.length) runs.push(current)
  }
  report.output_runs = runs.length; return { runs, report }
}
