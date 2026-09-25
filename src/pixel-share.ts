import type { PixelFrameSource } from './pixel-layers.ts'

/**
 * Runs named per-range tasks over a shot's frames on other threads (`pixel-pool.ts` in Node): `map` hands
 * every range the same input and resolves with the results in range order. A stage given one splits its
 * frames into ranges and merges what comes back; given none, it runs them itself. Tasks read `source`,
 * which holds the frames the pool shares.
 */
export type FramePool = {
  size: number
  source: PixelFrameSource
  map<T>(task: string, input: unknown, ranges: [number, number][]): Promise<T[]>
}

/** A worker's task over one range; tasks a pool loads from other modules get the shared frames as `source`. */
export type PoolTask = (input: any, range: [number, number], source: PixelFrameSource) => Promise<unknown>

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

