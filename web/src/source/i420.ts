import type { Gpu } from '../device.ts'

import { bind, pipeline, storage, uniform } from '../device.ts'
import { H, W } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import i420 from '../wgsl/i420.wgsl?raw'
import yuv from '../wgsl/yuv.wgsl?raw'
import { BT709, lumaParams } from './host.ts'
import { resizeOn, resizePipe } from './resize.ts'
import { cellSize, i420Layout, REFERENCE, rgbaPitch, type Size } from './size.ts'
import { planeInput } from './upload.ts'

/** A private filtered picture for the colour checks, valid until the owner destroys it. */
export type RetainedPlanes = { convert: (target: GPUBuffer) => void, destroy: () => void }

const code = [arithmetic, yuv, i420].join('\n')

/** The cut shader reads ten-bit samples after any resize to the reference grid. */
export const cutInputPipe = (device: GPUDevice, source: Size, depth: 8 | 10 = 8) => {
  const ten = depth === 10 || source.width !== W || source.height !== H
  return pipeline(device, 'I420 cuts and luma', code, { TEN: ten ? 1 : 0 }, 'cutScan')
}

const rasterOf = (source: Size, { width, height }: Size, depth: 8 | 10, compact: boolean) => {
  const halve = compact && source.width === 2 * width && source.height === 2 * height && width % 2 === 0 && height % 2 === 0
  const scaled = !halve && (source.width !== width || source.height !== height)
  const constants = { TEN: depth === 10 || scaled ? 1 : 0, ...(width !== W || height !== H ? { W: width, H: height } : {}) }
  return { scaled, constants, halve }
}

const cellPipe = (device: GPUDevice, constants: Record<string, number>, halve: boolean) =>
  pipeline(device, 'I420 cells', code, constants, halve ? 'halfCells' : 'pack420')

/** Compile the display input alongside the renderer without borrowing any pictures. */
export const compileCells = async (device: GPUDevice, source: Size, target: Size, depth: 8 | 10 = 8) => {
  const { scaled, constants, halve } = rasterOf(source, target, depth, true)
  await Promise.all([cellPipe(device, constants, halve), scaled && resizePipe(device, source, target, depth)])
}

const inputOn = async (device: GPUDevice, depth: 8 | 10, source: Size, targetSize: Size, output: 'cells' | 'scan' | 'cuts' | 'rgb' | 'link', signal?: AbortSignal) => {
  const { width, height } = targetSize
  const compact = output === 'cells'
  const { bytes } = i420Layout(source, depth)
  const { scaled, constants, halve } = rasterOf(source, targetSize, depth, compact)
  const link = () => pipeline(device, 'I420 to float32 luma', code, constants, 'linkLuma')
  const [pipe, fused, linked, scale] = await Promise.all([
    compact ? cellPipe(device, constants, halve)
      : output === 'cuts' ? cutInputPipe(device, source, depth)
      : pipeline(device, 'I420 to RGB', code, constants),
    output === 'scan' ? pipeline(device, 'I420 to RGB and luma', code, constants, 'scan') : undefined,
    output === 'link' ? link() : undefined,
    scaled ? resizePipe(device, source, targetSize, depth) : undefined,
  ])
  signal?.throwIfAborted()
  const analysis = output === 'scan' || output === 'cuts' || output === 'link'
  const { buffer, write, keep } = planeInput(device, bytes, analysis && !scaled)
  let input = buffer, row: GPUBuffer | undefined, resize: ReturnType<typeof resizeOn> | undefined
  const release = () => {
    if (input !== buffer) input.destroy()
    buffer.destroy()
    row?.destroy()
  }
  try {
    if (analysis) row = uniform(device, lumaParams(BT709, true))
    if (scale) {
      input = storage(device, i420Layout(targetSize, 10).bytes)
      resize = resizeOn(device, source, targetSize, scale, buffer, input)
    }
  } catch (error) {
    release()
    throw error
  }
  const rows = compact ? cellSize(targetSize).height : height
  const submit = (data: Uint8Array | undefined, kernel: GPUComputePipeline, bindings: GPUBindGroup, filter = resize?.encode, into?: GPUCommandEncoder) => {
    if (data) write(data)
    const encoder = into ?? device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    if (data) filter?.(pass)
    pass.setPipeline(kernel)
    pass.setBindGroup(0, bindings)
    pass.dispatchWorkgroups(Math.ceil(width / 32), Math.ceil(rows / 16))
    pass.end()
    if (!into) device.queue.submit([encoder.finish()])
  }
  const destroy = () => { resize?.destroy(); release() }
  return { pipe, fused, row, link, linked, input, bytes, resize, write, keep, submit, destroy }
}

export type CutWriter = (pass: GPUComputePassEncoder, small: GPUBuffer, slot: GPUBuffer) => void

/** The scan owns each retained input until the corresponding extended luma is handed to linking. */
export type Capture = {
  extend: () => boolean
  retain: (frame: GPUBuffer, keep: (available: number) => GPUBufferBinding | undefined) => GPUBufferBinding | undefined
}

/** One verified cut result, consumed only for the same picture from the scan window. */
export type Scanned = { frame: GPUBuffer, raw?: GPUBufferBinding }

/** Upload verified planes and encode both the small picture and the scout's
 * luma in the cut detector's pass. Submit it before the next upload. */
export const cutInput = async (g: Gpu, depth: 8 | 10 = 8, size: Size, signal?: AbortSignal) => {
  const { pipe, input, row, resize, write, keep, destroy } = await inputOn(g.device, depth, size, REFERENCE, 'cuts', signal)
  const prepare = (data: Uint8Array, luma: GPUBuffer, verified?: Uint8Array<ArrayBuffer>, capture?: Capture): CutWriter => {
    const stored = !resize && luma.size === W * H * 4 ? capture?.retain(luma, left => keep(data, left, verified)) : undefined
    const picture = stored ?? write(data, undefined, verified) ?? input
    return (pass, small, slot) => {
      resize?.encode(pass)
      pass.setPipeline(pipe)
      pass.setBindGroup(0, bind(g.device, pipe, [picture, small, row, luma, slot]))
      pass.dispatchWorkgroups(W / 64, H / 8)
    }
  }
  return { prepare, destroy }
}

/** Pack the verified planes directly into one writable layer of the display history. */
export const cellsOn = async (g: Gpu, depth: 8 | 10 = 8, source: Size, size: Size, signal?: AbortSignal) => {
  const { input, pipe, submit, destroy } = await inputOn(g.device, depth, source, size, 'cells', signal)
  const groups = new WeakMap<GPUTextureView, GPUBindGroup>()
  const pack = (data: Uint8Array, target: GPUTextureView) => {
    let group = groups.get(target)
    if (!group) {
      group = bind(g.device, pipe, [input, target])
      groups.set(target, group)
    }
    submit(data, pipe, group)
  }
  return { pack, destroy }
}

/** Convert a checked planar 4:2:0 frame to the renderer's RGBA16 words. Unless the caller supplies its own
 * destination the buffer is reused. Submit every read of it before the next conversion, in queue order.
 * With scan enabled, convert can also write the scout's packed half precision luma in the same pass.
 * The optional link pass writes only a full precision luma buffer using the same clipped colour codes.
 * With 'float32', prepare that pass in place of the scout conversion. Only
 * give it a byte allowance for views that stay immutable until destroy.
 * With an encoder, append the conversion to it. The caller must submit it before reusing the input.
 */
export const i420On = async (g: Gpu, depth: 8 | 10 = 8, scan: boolean | 'float32' = false, source: Size = REFERENCE,
  targetSize: Size = REFERENCE, signal?: AbortSignal) => {
  const { device } = g
  const { width, height } = targetSize
  if (scan && (width !== W || height !== H)) throw new Error('The scan needs the analysis grid.')
  const { pipe, fused, row, link: linkPipe, linked, input, bytes, resize, write, keep, submit, destroy } =
    await inputOn(device, depth, source, targetSize, scan === 'float32' ? 'link' : scan ? 'scan' : 'rgb', signal)
  const pictureBytes = rgbaPitch(width) * height * 8
  let picture: GPUBuffer | undefined, group: GPUBindGroup | undefined
  // A number defers the upload of a verified view until colour is first
  // requested. A luma-only read after a cut needs no input upload.
  const saved = scan === 'float32' && !resize ? new Map<Uint8Array, GPUBufferBinding | number>() : undefined
  let held = 0
  const inputOf = (data: Uint8Array, allowance = 0) => {
    if (!saved) return
    const previous = saved.get(data)
    if (typeof previous === 'number') {
      allowance = previous
      saved.delete(data)
    } else if (previous) return previous
    if (allowance <= held) return
    const stored = keep(data, allowance - held)
    if (stored) {
      saved.set(data, stored)
      held += stored.buffer.size
    }
    return stored
  }
  const targetOf = () => picture ??= storage(device, pictureBytes)
  // Colour evidence may need many non-consecutive frames after a decoder reuses its slots.
  // A 10-bit UHD copy costs four times as much as its entire filtered analysis picture.
  const retain = scan && resize && bytes > input.size ? (data: Uint8Array): RetainedPlanes => {
    const saved = storage(device, input.size)
    try {
      write(data)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      resize.encode(pass, saved)
      pass.end()
      device.queue.submit([encoder.finish()])
      return {
        convert: (target) => {
          if (target.size !== pictureBytes) throw new Error('incorrect RGBA16 buffer size')
          submit(undefined, pipe, bind(device, pipe, [saved, target]))
        },
        destroy: () => saved.destroy(),
      }
    } catch (error) {
      saved.destroy()
      throw error
    }
  } : undefined
  const foreground = scan && resize?.foreground ? (data: Uint8Array, target = targetOf()) => {
    if (target.size !== pictureBytes) throw new Error('incorrect RGBA16 buffer size')
    submit(data, pipe, bind(device, pipe, [input, target]), resize.foreground)
    return target
  } : undefined
  const convert = (data: Uint8Array, target = targetOf(), frame?: GPUBuffer, into?: GPUCommandEncoder) => {
    if (target.size !== pictureBytes) throw new Error('incorrect RGBA16 buffer size')
    const stored = inputOf(data)
    if (frame) {
      if (!fused || frame.size !== W * H * 2) throw new Error('invalid I420 scan destination')
      submit(data, fused, bind(device, fused, [input, target, row, frame]), resize?.encode, into)
    } else if (stored) {
      submit(undefined, pipe, bind(device, pipe, [stored, target]), undefined, into)
    } else {
      const bindings = target === picture ? group ??= bind(device, pipe, [input, target]) : bind(device, pipe, [input, target])
      submit(data, pipe, bindings, resize?.encode, into)
    }
    return target
  }
  const link = row && (async () => {
    const kernel = linked ?? await linkPipe()
    return (data: Uint8Array, frame: GPUBuffer, allowance = 0, previous?: Scanned) => {
      if (frame.size !== W * H * 4) throw new Error('invalid I420 link destination')
      if (previous) {
        if (!saved || previous.frame.size !== frame.size || previous.frame === frame || saved.has(data)) {
          throw new Error('invalid I420 scan handoff')
        }
        submit(undefined, kernel, bind(device, kernel, [previous.frame, undefined, row, frame]))
        // The scan reserved these bytes before any new inputs could be kept.
        if (previous.raw) saved.set(data, previous.raw)
        else if (allowance > held) saved.set(data, allowance)
        return
      }
      const stored = inputOf(data, allowance)
      submit(stored ? undefined : data, kernel, bind(device, kernel, [stored ?? input, undefined, row, frame]))
    }
  })
  const close = () => {
    destroy()
    picture?.destroy()
    if (saved) for (const b of saved.values()) if (typeof b !== 'number') b.buffer.destroy()
    saved?.clear()
  }
  return { convert, foreground, retain, link, destroy: close }
}
