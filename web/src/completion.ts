// On some devices completed maps sit in the browser for a full polling interval. A subsequent submission
// delivers them promptly. Share one timer across waits and stop it on the last completion, error or timeout.
type Pending = { count: number, timer?: ReturnType<typeof setInterval> }
const delayed = new WeakMap<GPUDevice, Pending>()

/** Await the original GPU promise. On a queue that benefits, give the browser a chance to report completion
 * without encoding or changing any work. No extra submission is made on an ordinary queue. */
export const gpuWait = <T>(device: GPUDevice, work: Promise<T>): Promise<T> => {
  const state = delayed.get(device)
  if (!state) return work
  const stop = () => {
    clearInterval(state.timer)
    state.timer = undefined
  }
  if (state.count++ === 0) {
    let left = 24
    const advance = () => {
      try { device.queue.submit([]) } catch { delayed.delete(device); stop() }
      if (--left === 0) stop()
    }
    state.timer = setInterval(advance, 2)
    advance()
  }
  return work.finally(() => { if (--state.count === 0) stop() })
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
    delayed.set(device, { count: 0 })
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
