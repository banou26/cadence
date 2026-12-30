import { storage } from '../device.ts'

// Dawn switches to a bulk transfer at 4 MiB. The extra copy can help batched
// analysis without resizing on slow queues. Keep display and resizes tight.
const BULK = 4 * 1024 * 1024
const SAMPLES = 3

/** Write verified samples to the reusable input or a private allocation from keep.
 * The caller owns both kinds of buffer and may reuse the decoder slot immediately. */
export const planeInput = (device: GPUDevice, bytes: number, unscaledScan: boolean) => {
  const { queue } = device
  const eligible = unscaledScan && bytes >= BULK / 2 && bytes < BULK
  const buffer = storage(device, eligible ? BULK : bytes)
  const full = bytes - bytes % 4
  const tail = new Uint8Array(4)
  const direct = (data: Uint8Array, target: GPUBuffer) => {
    if (full) queue.writeBuffer(target, 0, data.buffer, data.byteOffset, full)
    if (full < bytes) {
      tail.set(data.subarray(full))
      queue.writeBuffer(target, full, tail)
    }
  }
  let checks = eligible ? SAMPLES : 0
  let fastest = Infinity, trials = 0, elapsed = 0
  let padded: Uint8Array<ArrayBuffer> | undefined
  const write = (data: Uint8Array, target = buffer) => {
    if (data.byteLength !== bytes) throw new Error('incomplete I420 frame')
    if (checks) {
      const start = performance.now()
      direct(data, target)
      fastest = Math.min(fastest, performance.now() - start)
      checks--
      if (fastest < 0.2) checks = 0
      else if (!checks) padded = new Uint8Array(BULK)
      return
    }
    if (!padded) return direct(data, target)
    // Exclude the first fill, which also touches each page of the allocation.
    const measuring = trials > 0 && trials <= SAMPLES
    const start = measuring ? performance.now() : 0
    padded.set(data)
    queue.writeBuffer(target, 0, padded)
    if (measuring) {
      elapsed += performance.now() - start
      if (trials === SAMPLES && elapsed * 2 >= SAMPLES * fastest) padded = undefined
    }
    trials++
  }
  // Charge the actual write, including any bulk padding. A timing trial
  // can change the size of the next write, never the one in progress.
  const keep = (data: Uint8Array, available: number) => {
    const size = padded ? BULK : Math.max(16, Math.ceil(bytes / 4) * 4)
    if (!(available >= size) || data.byteLength !== bytes) return
    const own = storage(device, size)
    try {
      write(data, own)
      return own
    } catch (error) {
      own.destroy()
      throw error
    }
  }
  return { buffer, write, keep }
}
