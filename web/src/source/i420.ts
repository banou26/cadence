import type { Gpu } from '../device.ts'

import { bind, pipeline, storage } from '../device.ts'
import { H, W } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import i420 from '../wgsl/i420.wgsl?raw'
import { I420_BYTES } from './decode.ts'

/** Convert a checked 1080p I420 frame to the renderer's RGBA16 words. The returned buffer is reused.
 * Submit every read of it before the next conversion, in queue order. */
export const i420On = async (g: Gpu) => {
  const { device } = g
  const pipe = await pipeline(device, 'I420 to RGB', arithmetic + '\n' + i420)
  const input = storage(device, I420_BYTES)
  const rgba = storage(device, W * H * 8)
  const group = bind(device, pipe, [input, rgba])
  const convert = (data: Uint8Array) => {
    if (data.byteLength !== I420_BYTES) throw new Error('incomplete I420 frame')
    device.queue.writeBuffer(input, 0, data.buffer, data.byteOffset, data.byteLength)
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(Math.ceil(W / 32), Math.ceil(H / 16))
    pass.end()
    device.queue.submit([encoder.finish()])
    return rgba
  }
  return { convert, destroy: () => { input.destroy(); rgba.destroy() } }
}
