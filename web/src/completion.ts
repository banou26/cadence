import type { Pace } from './device.ts'

// Chromium looks for finished work when a message for the card arrives, else 2 ms after the last one and then every
// millisecond. Firefox looks at a submission, else ten times a second. An empty submission makes either look at once.
const waiting = new WeakMap<GPUDevice, { open: number, timer?: ReturnType<typeof setInterval> }>()
const delayed = new WeakSet<GPUDevice>()

/** Whether the startup probe found that the browser holds completed work until another submission. */
export const delayedReports = (device: GPUDevice) => delayed.has(device)

/** Await work of the card and make the browser look for its end every millisecond, without encoding or changing any work.
 * (After about five looks browsers stretch the timer to 4 ms.) A wait follows a submission, so the latest one sets the time
 * for all. One that gets no answer stops after 24 looks, some 80 ms. */
export const gpuWait = <T>(device: GPUDevice, work: Promise<T>): Promise<T> => {
  const waits = waiting.get(device) ?? { open: 0 }
  waiting.set(device, waits)
  const stop = () => clearInterval(waits.timer)
  stop()
  waits.open++
  let left = 24
  waits.timer = setInterval(() => {
    device.queue.submit([])
    if (--left === 0) stop()
  }, 1)
  return work.finally(() => { if (--waits.open === 0) stop() })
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

/** Measure a four-byte read at startup. Reports are late after two slow reads of three and one that takes less than half
 * as long once the browser is made to look. No browser or adapter names are used. */
export const checkCompletion = async (device: GPUDevice) => {
  const b = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const once = async (look = false) => {
    const e = device.createCommandEncoder()
    e.clearBuffer(b)
    const t = performance.now()
    device.queue.submit([e.finish()])
    const mapped = b.mapAsync(GPUMapMode.READ)
    await (look ? gpuWait(device, mapped) : mapped)
    b.unmap()
    return performance.now() - t
  }
  try {
    const times = [await once(), await once(), await once()].sort((a, b) => a - b)
    if (times[1]! >= 30 && await once(true) * 2 < times[1]!) delayed.add(device)
  } finally {
    b.destroy()
  }
}
