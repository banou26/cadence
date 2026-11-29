/** The probe of rule 1 (src/analyse/weak.ts): a made shot the scout sends on to its seeds whatever the device, so that
 * the seeds' cost a frame is known on this GPU's own clock seconds after the analyst starts, before the file's index is
 * even read. A texture of random 4 x 4 blocks panning 4 px a frame: every pair moves, nothing in it holds still or is
 * free, so the seed-free part ends nothing and the seeds run on every linked pair. */

import { f16bits, H, W } from '../host.ts'
import { storage } from '../device.ts'

/** Frames of the probe: 11 linked pairs, about 3.5 s of the integrated AMD part's GPU (its seeds 300 ms a frame). */
export const PROBE = 12
const STEP = 4

/** The probe's luma frames as the scout reads them (W x H half precision, row major); the caller destroys them. */
export const probeShot = (device: GPUDevice, frames = PROBE) => {
  const wide = W + STEP * frames
  const blocks = Math.ceil(wide / 4)
  let seed = 12345
  const random = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32)
  const grid = Array.from({ length: Math.ceil(H / 4) * blocks }, () => f16bits(0.15 + 0.7 * random()))
  const base = new Uint16Array(wide * H)
  for (let y = 0; y < H; y++) for (let x = 0; x < wide; x++) base[y * wide + x] = grid[(y >> 2) * blocks + (x >> 2)]!
  const frame = new Uint16Array(W * H)
  return Array.from({ length: frames }, (_, k) => {
    for (let y = 0; y < H; y++) frame.set(base.subarray(y * wide + STEP * k, y * wide + STEP * k + W), y * W)
    return storage(device, frame)
  })
}
