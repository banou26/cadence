import type { Gpu } from '../device.ts'

import { bind, pipeline, storage, uniform } from '../device.ts'
import { H, W } from '../host.ts'
import { arithmetic } from '../wgsl/arithmetic.ts'
import i420 from '../wgsl/i420.wgsl?raw'
import { I420_BYTES } from './decode.ts'
import { BT709, lumaParams } from './host.ts'

/** Convert a checked 1080p planar 4:2:0 frame to the renderer's RGBA16 words. Unless the caller supplies its own
 * destination the buffer is reused. Submit every read of it before the next conversion, in queue order.
 * With scan enabled, convert can also write the scout's packed half precision luma in the same pass.
 * The optional link pass writes only a full precision luma buffer using the same clipped colour codes. */
export const i420On = async (g: Gpu, depth: 8 | 10 = 8, scan = false) => {
  const { device } = g
  const code = arithmetic() + '\n' + i420
  const constants = { TEN: depth === 10 ? 1 : 0 }
  const pipe = await pipeline(device, 'I420 to RGB', code, constants)
  const fused = scan ? await pipeline(device, 'I420 to RGB and luma', code, constants, 'scan') : undefined
  const row = fused && uniform(device, lumaParams(BT709, true))
  const bytes = I420_BYTES * (depth === 10 ? 2 : 1)
  const input = storage(device, bytes)
  const rgba = storage(device, W * H * 8)
  const group = bind(device, pipe, [input, rgba])
  const submit = (data: Uint8Array, kernel: GPUComputePipeline, bindings: GPUBindGroup) => {
    if (data.byteLength !== bytes) throw new Error('incomplete I420 frame')
    device.queue.writeBuffer(input, 0, data.buffer, data.byteOffset, data.byteLength)
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(kernel)
    pass.setBindGroup(0, bindings)
    pass.dispatchWorkgroups(Math.ceil(W / 32), Math.ceil(H / 16))
    pass.end()
    device.queue.submit([encoder.finish()])
  }
  const convert = (data: Uint8Array, target = rgba, frame?: GPUBuffer) => {
    if (target.size !== W * H * 8) throw new Error('incorrect RGBA16 buffer size')
    if (frame) {
      if (!fused || frame.size !== W * H * 2) throw new Error('invalid I420 scan destination')
      submit(data, fused, bind(device, fused, [input, target, row, frame]))
    } else submit(data, pipe, target === rgba ? group : bind(device, pipe, [input, target]))
    return target
  }
  const link = row && (async () => {
    const kernel = await pipeline(device, 'I420 to float32 luma', code, constants, 'linkLuma')
    return (data: Uint8Array, frame: GPUBuffer) => {
      if (frame.size !== W * H * 4) throw new Error('invalid I420 link destination')
      submit(data, kernel, bind(device, kernel, [input, undefined, row, frame]))
    }
  })
  return { convert, link, destroy: () => { input.destroy(); rgba.destroy(); row?.destroy() } }
}
