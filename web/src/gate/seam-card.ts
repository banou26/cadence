import type { Track } from '../record/track.ts'
import type { Engine } from '../render/index.ts'
import type { Area, Pair } from './seam.ts'

import { matrixOf, readingOf } from '../record/track.ts'
import { moveOf } from '../render/host.ts'
import { renderShader } from '../render/shaders.ts'
import seam from '../wgsl/seam.wgsl?raw'
import { areasOf, gaussian, PIECES_PER_SIDE, seamCutoff, startsOf } from './seam.ts'

const BYTES = 240
const entries = ['seamAcross', 'seamDown', 'seamMismatch', 'seamSearch', 'seamRefine'] as const
const kernels = [0.7, 1.5, 3].map(gaussian)
const weights = Float32Array.from({ length: 40 }, (_, i) => kernels[i % 4]?.[i >> 2] ?? 0)

const make = async (device: GPUDevice, reference: boolean, search: boolean) => {
  const module = device.createShaderModule({ label: 'seam', code: renderShader() + '\n' + seam })
  const messages = (await module.getCompilationInfo()).messages.filter((m) => m.type !== 'info')
  if (messages.length) throw new Error(`seam.wgsl: ${messages.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`)
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
      { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: 4, buffer: { type: 'uniform' } },
      ...[6, 7, 9, 12].map((binding) => ({ binding, visibility: 4, buffer: { type: 'storage' as const } })),
      { binding: 11, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: BYTES } },
    ],
  })
  const common = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const pipes = await Promise.all(entries.slice(0, search ? entries.length : 3).map((entryPoint) => device.createComputePipelineAsync({
    label: entryPoint, layout: common, compute: { module, entryPoint, constants: { REFERENCE: Number(reference), SEAM_RADIUS: search ? 9 : 3 } },
  })))
  return { layout, pipes }
}
const made = new WeakMap<GPUDevice, Map<string, ReturnType<typeof make>>>()

/** A seam pass borrows the engine's temporary pictures after the batch. The store, the frame prepared
 * for the next batch and the proof and detail buffers remain untouched. Two uniform entries per pair. */
export const seamOn = async (device: GPUDevice, e: Engine, params: GPUBuffer, results: GPUBuffer, stride: number, search: boolean, readingsOnly = false) => {
  if (!made.has(device)) made.set(device, new Map())
  const kept = made.get(device)!
  const key = `${e.source} ${search}`
  if (!kept.has(key)) {
    const p = make(device, e.source === 'reference', search)
    p.catch(() => kept.delete(key))
    kept.set(key, p)
  }
  const { layout, pipes } = await kept.get(key)!
  const b = e.sides
  const group = device.createBindGroup({
    layout, entries: [
      { binding: 0, resource: b.store },
      ...([[1, b.table], [2, b.colour], [6, b.tmp], [7, b.moved], [9, b.n], [12, results]] as const)
        .map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      { binding: 11, resource: { buffer: params, size: BYTES } },
    ],
  })
  return (pass: GPUComputePassEncoder, pair: Pair, index: number, track: Track, tau: number, base: number,
    words: Uint32Array, entry: () => number) => {
    const { n, m, side } = pair
    const a = readingOf(track, m, matrixOf(track, n))
    const { own, other } = areasOf(side, a, search)
    const move = moveOf(a)
    const floats = new Float32Array(words.buffer)
    const blur = (area: Area, which: number, layer: number) => {
      const offset = entry() * stride, at = offset / 4
      words.set([...area, which, layer, side, index * PIECES_PER_SIDE], at)
      floats[at + 8] = tau * 255
      floats[at + 9] = search && readingsOnly ? seamCutoff(tau * 255) : 0
      floats.set(move.e, at + 12)
      floats.set(weights, at + 20)
      pass.setPipeline(pipes[0]!)
      pass.setBindGroup(0, group, [offset])
      pass.dispatchWorkgroups(Math.ceil(area[2] / 16), Math.ceil((area[3] + (search ? 18 : 6)) / 16))
      pass.setPipeline(pipes[1]!)
      pass.dispatchWorkgroups(Math.ceil(area[2] / 16), Math.ceil(area[3] / 16))
    }
    blur(own, 0, e.layerOf(base + n))
    blur(other, 1, e.layerOf(base + m))
    const count = startsOf(side).length
    pass.setPipeline(pipes[2]!)
    pass.dispatchWorkgroups(count)
    if (search) {
      pass.setPipeline(pipes[3]!)
      pass.dispatchWorkgroups(count, 169)
      pass.setPipeline(pipes[4]!)
      pass.dispatchWorkgroups(count)
    }
  }
}
