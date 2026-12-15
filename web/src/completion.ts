import type { Pace } from './device.ts'

// On some devices completed maps sit in the browser for a full polling interval. A subsequent submission
// delivers them promptly. Share one timer across waits and stop it on the last completion, error or timeout.
type Pending = { count: number, left: number, timer?: ReturnType<typeof setInterval> }
const delayed = new WeakMap<GPUDevice, Pending>()

/** Whether the startup probe found that the browser holds completed work until another submission. */
export const delayedReports = (device: GPUDevice) => delayed.has(device)

/** Await the original GPU promise. On a queue that benefits, give the browser a chance to report completion
 * without encoding or changing any work. No extra submission is made on an ordinary queue. */
export const gpuWait = <T>(device: GPUDevice, work: Promise<T>): Promise<T> => {
  const state = delayed.get(device)
  if (!state) return work
  const stop = () => {
    clearInterval(state.timer)
    state.timer = undefined
  }
  // One wait can overlap the next for a whole shot. Bound the timer from the latest submission,
  // even if an older wait has already exhausted its allowance.
  state.count++
  state.left = 24
  if (state.timer === undefined) {
    const advance = () => {
      try { device.queue.submit([]) } catch { delayed.delete(device); stop() }
      if (--state.left === 0) stop()
    }
    state.timer = setInterval(advance, 2)
    advance()
  }
  return work.finally(() => { if (--state.count === 0) stop() })
}

/** Let a draw that arrived during mapAsync finish before getMappedRange, which
 * can block the worker for hundreds of milliseconds. Time the map before that
 * wait. The caller owns the mapping on success, including the duty to unmap it. */
export const mapForRead = async (device: GPUDevice, buffer: GPUBuffer, pace?: Pace, size = buffer.size) => {
  await gpuWait(device, buffer.mapAsync(GPUMapMode.READ, 0, size))
  const ready = performance.now()
  try {
    const display = pace?.()
    if (display) await display
    return { ready, data: buffer.getMappedRange(0, size) }
  } catch (error) {
    buffer.unmap()
    throw error
  }
}

/** Measure a four-byte read at startup. Opt in only after two slow reads and a repeat that takes less than
 * half as long with the prompt. No browser or adapter names are used. */
export const checkCompletion = async (device: GPUDevice) => {
  const b = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const once = async () => {
    const e = device.createCommandEncoder()
    e.clearBuffer(b)
    const t = performance.now()
    device.queue.submit([e.finish()])
    await gpuWait(device, b.mapAsync(GPUMapMode.READ))
    b.unmap()
    return performance.now() - t
  }
  try {
    const times = [await once(), await once(), await once()].sort((a, b) => a - b)
    if (times[1]! < 30) return false
    delayed.set(device, { count: 0, left: 0 })
    if (await once() * 2 < times[1]!) return true
    delayed.delete(device)
    return false
  } catch (error) {
    delayed.delete(device)
    throw error
  } finally {
    b.destroy()
  }
}
