import { availableParallelism } from 'node:os'
import { Worker } from 'node:worker_threads'
import type { CandidateMotion } from './pixel-camera.ts'
import type { CameraPath } from './pixel-drawings.ts'
import type { PixelFrame } from './pixel-frame.ts'
import type { LayerPlate } from './pixel-plate.ts'
import type { DrawingEvidence } from './pixel-drawings.ts'
import type { MeasuredEvidence, PixelFrameSource, SceneSilhouettes, measureDrawingEvidence, sceneSilhouettes } from './pixel-layers.ts'
import { bandMedianPlate, type growSilhouettes, type refineSilhouettes } from './pixel-refine.ts'

/**
 * Node worker threads for the per-frame stages, which are independent from one frame (or pair) to the
 * next: each worker runs a stage over a range and the ranges are merged in order, so a stage's result is
 * the sequential one. Frames and other large inputs live in shared memory (`shareDeep`), so a task sends
 * a handle, never a copy. Node only: the editor's browser build does not import this module.
 */
export type Pool = {
  size: number
  /** The frames every task reads, in shared memory; set once with `setFrames`. */
  source: PixelFrameSource
  setFrames(frames: PixelFrame[]): Promise<void>
  /** Run `task` (a name in `pixel-pool-worker.ts`) once per range with the same input, results in range order. */
  map<T>(task: string, input: unknown, ranges: [number, number][]): Promise<T[]>
  close(): Promise<void>
}

type Typed = Float32Array | Float64Array | Uint8Array | Uint16Array | Int16Array | Int32Array | Uint32Array

/** A copy of `value` whose typed arrays are backed by shared memory, so that posting it to a worker shares them. */
export function shareDeep<T>(value: T, seen = new Map<unknown, unknown>()): T {
  if (value === null || typeof value !== 'object') return value
  if (seen.has(value)) return seen.get(value) as T
  if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
    const typed = value as unknown as Typed
    if (typed.buffer instanceof SharedArrayBuffer) return value
    const Kind = typed.constructor as new (buffer: SharedArrayBuffer) => Typed, copy = new Kind(new SharedArrayBuffer(typed.byteLength))
    copy.set(typed)
    seen.set(value, copy)
    return copy as unknown as T
  }
  if (Array.isArray(value)) {
    const out: unknown[] = []
    seen.set(value, out)
    for (const item of value) out.push(shareDeep(item, seen))
    return out as T
  }
  const out: Record<string, unknown> = {}
  seen.set(value, out)
  for (const [key, item] of Object.entries(value)) if (typeof item !== 'function') out[key] = shareDeep(item, seen)
  return out as T
}

/** The items from `first` up to `end` in `parts` contiguous ranges of near-equal length, empty ones left out. */
export function splitRange(first: number, end: number, parts: number): [number, number][] {
  const out: [number, number][] = [], n = end - first
  for (let k = 0; k < parts; k++) {
    const a = first + Math.floor(n * k / parts), b = first + Math.floor(n * (k + 1) / parts)
    if (b > a) out.push([a, b])
  }
  return out
}

/** Every worker loads OpenCV once; `size` defaults to the machine's cores less two, at most 12. */
export async function createPool(size = Math.max(1, Math.min(12, availableParallelism() - 2))): Promise<Pool> {
  const workers = Array.from({ length: size }, () => new Worker(new URL('./pixel-pool-worker.ts', import.meta.url)))
  const idle = [...workers], waiting: ((worker: Worker) => void)[] = []
  let next = 0, frames: PixelFrame[] = []
  const pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>()
  for (const worker of workers) worker.on('message', (message: { id: number; result?: unknown; error?: string }) => {
    const job = pending.get(message.id)
    if (!job) return
    pending.delete(message.id)
    if (message.error !== undefined) job.reject(new Error(message.error)); else job.resolve(message.result)
  })
  const acquire = () => new Promise<Worker>(resolve => { const worker = idle.pop(); if (worker) resolve(worker); else waiting.push(resolve) })
  const release = (worker: Worker) => { const wake = waiting.shift(); if (wake) wake(worker); else idle.push(worker) }
  const send = (worker: Worker, body: Record<string, unknown>) => new Promise<unknown>((resolve, reject) => {
    const id = next++
    pending.set(id, { resolve, reject })
    worker.postMessage({ id, ...body })
  })
  await Promise.all(workers.map(worker => send(worker, { task: 'ready' })))
  const pool: Pool = {
    size,
    source: { count: 0, width: 0, height: 0, frame: async index => frames[index] },
    async setFrames(given) {
      frames = given.map(frame => frame.data.buffer instanceof SharedArrayBuffer ? frame : shareDeep(frame))
      pool.source = { count: frames.length, width: frames[0].width, height: frames[0].height, frame: async index => frames[index] }
      await Promise.all(workers.map(worker => send(worker, { task: 'frames', input: frames })))
    },
    async map<T>(task: string, input: unknown, ranges: [number, number][]) {
      return Promise.all(ranges.map(async range => {
        const worker = await acquire()
        try { return await send(worker, { task, input, range }) as T } finally { release(worker) }
      }))
    },
    async close() { await Promise.all(workers.map(worker => worker.terminate())) },
  }
  return pool
}

/** `measureDrawingEvidence` over the pool's frames, a range of pairs per task, merged in pair order. */
export async function parallelEvidence(pool: Pool, camera: CameraPath & { motions?: CandidateMotion[][] }, options: Parameters<typeof measureDrawingEvidence>[2] = {}): Promise<MeasuredEvidence> {
  const { progress: _, ...rest } = options, ranges = splitRange(0, pool.source.count - 1, pool.size * 3)
  const parts = await pool.map<MeasuredEvidence>('evidence', shareDeep({ camera, options: rest }), ranges)
  return { ...parts[0], pairs: parts.flatMap(p => p.pairs), summaries: parts.flatMap(p => p.summaries), others: parts.flatMap(p => p.others), othersBackward: parts.flatMap(p => p.othersBackward) }
}

/** The frames of the pool's shot in ranges, twice as many as workers so a slow range does not hold the rest. */
const frameRanges = (pool: Pool) => splitRange(0, pool.source.count, pool.size * 3)

/** `sceneSilhouettes` over the pool's frames (held ink checked against them), merged in frame order. */
export async function parallelSilhouettes(pool: Pool, evidence: DrawingEvidence, options: Parameters<typeof sceneSilhouettes>[1] = {}): Promise<SceneSilhouettes> {
  const { progress: _, source: __, ...rest } = options
  const parts = await pool.map<SceneSilhouettes>('silhouettes', { evidence: shareDeep(evidence), options: rest }, frameRanges(pool))
  return { ...parts[0], frames: parts.flatMap(p => p.frames) }
}

/** `refineSilhouettes` over the pool's frames, its band median built once here, merged in frame order. */
export async function parallelCarve(pool: Pool, camera: CameraPath, silhouettes: SceneSilhouettes, plate: LayerPlate,
  options: Parameters<typeof refineSilhouettes>[4] = {}): Promise<SceneSilhouettes & { carved: number[] }> {
  const { progress: _, ...rest } = options
  const bandMedian = rest.medianFallback === false ? undefined : rest.bandMedian ?? await bandMedianPlate(pool.source, camera, silhouettes, rest.band ?? 8)
  const input = shareDeep({ camera, silhouettes, plate, options: { ...rest, ...(bandMedian ? { bandMedian } : {}) } })
  const parts = await pool.map<SceneSilhouettes & { carved: number[] }>('carve', input, frameRanges(pool))
  return { ...silhouettes, frames: parts.flatMap(p => p.frames), carved: parts.flatMap(p => p.carved) }
}

/** `growSilhouettes` over the pool's frames, merged in frame order. */
export async function parallelGrow(pool: Pool, camera: CameraPath, silhouettes: SceneSilhouettes, plate: LayerPlate,
  options: Parameters<typeof growSilhouettes>[4] = {}): Promise<SceneSilhouettes & { grown: number[] }> {
  const { progress: _, ...rest } = options
  const parts = await pool.map<SceneSilhouettes & { grown: number[] }>('grow', shareDeep({ camera, silhouettes, plate, options: rest }), frameRanges(pool))
  return { ...silhouettes, frames: parts.flatMap(p => p.frames), grown: parts.flatMap(p => p.grown) }
}
