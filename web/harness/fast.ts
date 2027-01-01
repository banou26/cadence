import type { Power } from '../src/device.ts'

import { open, storage } from '../src/device.ts'
import { fastOn } from '../src/fast/index.ts'
import { f16bits, H, W } from '../src/host.ts'
import { STEP } from '../src/record/timeline.ts'
import { matrixOf } from '../src/record/track.ts'
import { lcg } from './frames.ts'

/** A known pan and a featureless shot through the same pyramids, corner buffers and tracker. */
export const fastPan = async (power: Power) => {
  const g = await open(power)
  const inputs: GPUBuffer[] = []
  try {
    const tracker = await fastOn(g)
    try {
      const count = 6
      const span = { frames: [0, count - 1] as [number, number], first: 0, outputs: 15, step: STEP }
      const random = lcg(137)
      const stride = W / 2 + 2 * count
      const noise = Uint32Array.from({ length: stride * H / 2 }, () => f16bits(random()) * 65537)
      const pixels = new Uint32Array(W * H / 2)
      for (let n = 0; n < count; n++) {
        for (let y = 0; y < H; y++) {
          const at = (y >> 1) * stride + 2 * (count - n)
          pixels.set(noise.subarray(at, at + W / 2), y * W / 2)
        }
        inputs.push(storage(g.device, pixels))
      }
      const pan = await tracker.analyze(inputs, span, 0, () => true)
      const { track } = pan
      const path = track ? Array.from({ length: count }, (_, i) => {
        const m = matrixOf(track, i)
        return [m[2], m[5]]
      }) : []
      pixels.fill(0)
      for (const frame of inputs) g.device.queue.writeBuffer(frame, 0, pixels)
      const blank = await tracker.analyze(inputs, span, 0, () => true)
      return { path, model: track?.model, blank: blank.verdict, pairs: pan.pairs, errors: [...g.uncaptured] }
    } finally { tracker.destroy() }
  } finally {
    for (const frame of inputs) frame.destroy()
    g.device.destroy()
  }
}
