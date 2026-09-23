import { Worker } from 'node:worker_threads'
import { expose, type Remote, type Transport } from 'osra'
import type { RegionalWorkerApi } from './regional-jobs.ts'

/** Osra workers with one active job per thread and bounded, input-ordered results. */
export type WorkerPool<Api> = {
  mapOrdered<Input, Output>(items: readonly Input[], run: (api: Remote<Api>, item: Input, index: number) => Promise<Output>): AsyncGenerator<Output>
  close(): Promise<void>
}

/** A failed worker or job closes the entire pool. Breaking an iteration also closes it. */
export function createWorkerPool<Api>(url: URL, size: number): WorkerPool<Api> {
  if (!Number.isSafeInteger(size) || size < 1 || size > 32) throw new RangeError('Worker count must be an integer from 1 to 32')
  const controller = new AbortController(), workers: Worker[] = []
  let stopped = false, busy = false, closing: Promise<void> | undefined
  let rejectFailure!: (reason: unknown) => void
  const failed = new Promise<never>((_, reject) => { rejectFailure = reject })
  void failed.catch(() => {})

  const close = (): Promise<void> => {
    if (closing) return closing
    stopped = true
    const error = new Error('Regional worker pool is closed')
    rejectFailure(error)
    controller.abort(error)
    closing = Promise.allSettled(workers.map(worker => worker.terminate())).then(() => {})
    return closing
  }
  const fail = (error: unknown) => {
    if (stopped) return
    rejectFailure(error)
    controller.abort(error)
    void close()
  }
  const ready: Promise<Remote<Api>>[] = []
  try {
    for (let index = 0; index < size; index++) {
      // An eval caller's --input-type flag is invalid for a file worker entry.
      const execArgv = process.execArgv.filter((arg, i, args) => arg !== '--input-type'
        && !arg.startsWith('--input-type=') && args[i - 1] !== '--input-type')
      const worker = new Worker(url, execArgv.length === process.execArgv.length ? undefined : { execArgv })
      workers.push(worker)
      worker.once('error', fail)
      worker.once('exit', code => { if (!stopped) fail(new Error(`Regional worker exited unexpectedly (${code})`)) })
      const transport: Transport = {
        emit: (message, transferables) => worker.postMessage(message, transferables as never),
        receive: listener => {
          const onMessage = (message: Parameters<typeof listener>[0]) => listener(message, {})
          worker.on('message', onMessage)
          return () => { worker.off('message', onMessage) }
        },
      }
      const remote = Promise.race([Promise.resolve(expose<Api>({}, { transport, unregisterSignal: controller.signal })), failed])
      void remote.catch(fail)
      ready.push(remote)
    }
  } catch (error) { fail(error) }

  return {
    close,
    async *mapOrdered<Input, Output>(items: readonly Input[], run: (api: Remote<Api>, item: Input, index: number) => Promise<Output>) {
      if (stopped) throw new Error('Regional worker pool is closed')
      if (busy) throw new Error('Regional worker pool already has an active iteration')
      busy = true
      let complete = false
      const pending = new Map<number, Promise<Output>>()
      const start = (index: number) => {
        const job = Promise.race([ready[index % size].then(api => run(api, items[index], index)), failed])
        void job.catch(fail)
        pending.set(index, job)
      }
      try {
        for (let index = 0; index < Math.min(size, items.length); index++) start(index)
        for (let index = 0; index < items.length; index++) {
          const result = await pending.get(index)!
          pending.delete(index)
          yield result
          // Replenish only after the consumer resumes: slow encoding cannot
          // accumulate an entire shot of decoded, full-resolution frames.
          if (index + size < items.length) start(index + size)
        }
        complete = true
      } finally {
        busy = false
        if (!complete) await close()
      }
    },
  }
}

/** Each thread owns its OpenCV instance. No WASM memory or mutable Mats cross workers. */
export function createRegionalPool(size: number): WorkerPool<RegionalWorkerApi> {
  return createWorkerPool(new URL('./regional-worker.ts', import.meta.url), size)
}
