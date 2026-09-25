import { availableParallelism } from 'node:os'
import { Worker } from 'node:worker_threads'
import type { PixelFrame } from './pixel-frame.ts'
import { shareDeep, splitRange, type FramePool } from './pixel-share.ts'

/**
 * Node worker threads for the per-frame stages, which are independent from one frame (or pair) to the
 * next: each worker runs a stage over a range and the ranges are merged in order, so a stage's result is
 * the sequential one. Frames and other large inputs live in shared memory (`shareDeep`), so a task sends
 * a handle, never a copy. Node only: the editor's browser build does not import this module.
 */
export type Pool = FramePool & {
  setFrames(frames: PixelFrame[]): Promise<void>
  close(): Promise<void>
}

export { shareDeep, splitRange }

/**
 * Every worker loads OpenCV once; `size` defaults to the machine's cores less two, at most 12. Each of
 * `modules` (URLs) is imported by every worker, and the tasks it exports as `tasks` join the built-in ones:
 * a driver's own per-frame work runs there too.
 */
export async function createPool(size = Math.max(1, Math.min(12, availableParallelism() - 2)), modules: string[] = []): Promise<Pool> {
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
  await Promise.all(workers.map(worker => send(worker, { task: 'ready', input: modules })))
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
