import type { Gpu } from '../device.ts'

import { bind, pipeline, storage } from '../device.ts'
import { H, W } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import i420 from '../wgsl/i420.wgsl?raw'
import { I420_BYTES } from './decode.ts'

/** Convert a checked 1080p planar 4:2:0 frame to the renderer's RGBA16 words. Unless the caller supplies its own
 * destination the buffer is reused. Submit every read of it before the next conversion, in queue order. */
export const i420On = async (g: Gpu, depth: 8 | 10 = 8) => {
  const { device } = g
  const pipe = await pipeline(device, 'I420 to RGB', arithmetic + '\n' + i420, { TEN: depth === 10 ? 1 : 0 })
  const bytes = I420_BYTES * (depth === 10 ? 2 : 1)
  const input = storage(device, bytes)
  const rgba = storage(device, W * H * 8)
  const group = bind(device, pipe, [input, rgba])
  const convert = (data: Uint8Array, target = rgba) => {
    if (data.byteLength !== bytes) throw new Error('incomplete I420 frame')
    if (target.size !== W * H * 8) throw new Error('incorrect RGBA16 buffer size')
    device.queue.writeBuffer(input, 0, data.buffer, data.byteOffset, data.byteLength)
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, target === rgba ? group : bind(device, pipe, [input, target]))
    pass.dispatchWorkgroups(Math.ceil(W / 32), Math.ceil(H / 16))
    pass.end()
    device.queue.submit([encoder.finish()])
    return target
  }
  return { convert, destroy: () => { input.destroy(); rgba.destroy() } }
}
