import type { Pace } from './device.ts'

const waiting = new WeakMap<GPUDevice, { open: number, timer?: ReturnType<typeof setTimeout> }>()
const delayed = new WeakSet<GPUDevice>()

/** Whether the startup probe found that the browser holds completed work until another submission. */
export const delayedReports = (device: GPUDevice) => delayed.has(device)

// Firefox looks for finished work at a submission, else ten times a second. Chromium looks when a message for the card
// arrives, else 2 ms after the last one and then every millisecond. A question is enough there. An empty submission would
// stand in line behind the running work, and at 64 of them on macOS, or 32 on Windows, all graphics of the browser stop.
const look = (queue: GPUQueue) => {
  if (navigator.userAgent.includes('Firefox/')) queue.submit([])
  else queue.onSubmittedWorkDone().catch(() => {})
}

/** Await work of the card and make the browser look for its end, without encoding or changing any work. A wait follows a
 * submission, so the latest one sets the time for all: the first look comes after a millisecond, each later one after
 * another tenth of the time waited. (After about five looks browsers stretch a timer to 4 ms.) */
export const gpuWait = <T>(device: GPUDevice, work: Promise<T>): Promise<T> => {
  const waits = waiting.get(device) ?? { open: 0 }
  waiting.set(device, waits)
  clearTimeout(waits.timer)
  waits.open++
  const began = performance.now()
  const lookAgain = () => {
    look(device.queue)
    waits.timer = setTimeout(lookAgain, Math.max(1, (performance.now() - began) / 10))
  }
  waits.timer = setTimeout(lookAgain, 1)
  return work.finally(() => { if (--waits.open === 0) clearTimeout(waits.timer) })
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
 * as long once the browser is made to look. The times decide it, not a name of the browser or the adapter. */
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
