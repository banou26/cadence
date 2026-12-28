import { storage } from '../device.ts'

// Dawn switches to a bulk transfer at 4 MiB. The extra copy can help batched
// analysis without resizing on slow queues. Keep display and resizes tight.
const BULK = 4 * 1024 * 1024
const SAMPLES = 3

/** One input buffer per reader. Copy only the verified samples, even from a sliced
 * decoder slot. The caller can reuse the slot immediately and owns the buffer. */
export const planeInput = (device: GPUDevice, bytes: number, unscaledScan: boolean) => {
  const { queue } = device
  const eligible = unscaledScan && bytes >= BULK / 2 && bytes < BULK
  const buffer = storage(device, eligible ? BULK : bytes)
  const full = bytes - bytes % 4
  const tail = new Uint8Array(4)
  const direct = (data: Uint8Array) => {
    if (full) queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, full)
    if (full < bytes) {
      tail.set(data.subarray(full))
      queue.writeBuffer(buffer, full, tail)
    }
  }
  let checks = eligible ? SAMPLES : 0
  let fastest = Infinity, trials = 0, elapsed = 0
  let padded: Uint8Array<ArrayBuffer> | undefined
  const write = (data: Uint8Array) => {
    if (data.byteLength !== bytes) throw new Error('incomplete I420 frame')
    if (checks) {
      const start = performance.now()
      direct(data)
      fastest = Math.min(fastest, performance.now() - start)
      checks--
      if (fastest < 0.2) checks = 0
      else if (!checks) padded = new Uint8Array(BULK)
      return
    }
    if (!padded) return direct(data)
    // Exclude the first fill, which also touches each page of the allocation.
    const measuring = trials > 0 && trials <= SAMPLES
    const start = measuring ? performance.now() : 0
    padded.set(data)
    queue.writeBuffer(buffer, 0, padded)
    if (measuring) {
      elapsed += performance.now() - start
      if (trials === SAMPLES && elapsed * 2 >= SAMPLES * fastest) padded = undefined
    }
    trials++
  }
  return { buffer, write }
}
