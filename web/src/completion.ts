import type { Pace } from './device.ts'

import { mapAsync } from '@banou/ponyfill/webgpu'

const delayed = new WeakSet<GPUDevice>()

/** Whether the startup probe found that the browser holds completed work until another submission. */
export const delayedReports = (device: GPUDevice) => delayed.has(device)

/** Let a draw that arrived during mapAsync finish before getMappedRange, which
 * can block the worker for hundreds of milliseconds. Time the map before that
 * wait. The caller owns the mapping on success, including the duty to unmap it. */
export const mapForRead = async (device: GPUDevice, buffer: GPUBuffer, pace?: Pace, size = buffer.size) => {
  await mapAsync(buffer, device.queue, GPUMapMode.READ, 0, size)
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

/** Resolves once the page has done everything it can do at once. */
export const nextTask = () => new Promise<void>((resolve) => {
  const { port1, port2 } = new MessageChannel()
  port1.onmessage = () => { port1.close(); resolve() }
  port2.postMessage(0)
})

/** Measure a four-byte read at startup. Reports are late after two slow reads of three and one that takes less than half
 * as long once the browser is made to look. The times decide it, not a name of the browser or the adapter. */
export const checkCompletion = async (device: GPUDevice) => {
  const b = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const once = async (look = false) => {
    const e = device.createCommandEncoder()
    e.clearBuffer(b)
    const t = performance.now()
    device.queue.submit([e.finish()])
    await (look ? mapAsync(b, device.queue, GPUMapMode.READ) : b.mapAsync(GPUMapMode.READ))
    b.unmap()
    return performance.now() - t
  }
  try {
    const first = await once(), second = await once()
    if (first < 30 && second < 30) return
    const times = [first, second, await once()].sort((a, b) => a - b)
    if (times[1]! >= 30 && await once(true) * 2 < times[1]!) delayed.add(device)
  } finally {
    b.destroy()
  }
}
