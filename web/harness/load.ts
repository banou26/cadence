import type { Power } from '../src/device.ts'

import { bind, pipeline, storage } from '../src/device.ts'
import busyWgsl from './busy.wgsl?raw'

// What a viewer's machine does beside the engine: a page whose main thread is late, and another device on the same
// adapter keeping the GPU busy. The check of the second pass ran both by hand (out/agents/check-scout2a); the pace's GPU
// test runs them here.

/** Keeps the page's main thread busy `blockMs` of every `blockMs + idleMs`. Returns the stop. */
export const blocker = (blockMs: number, idleMs: number) => {
  let stop = false
  let blocks = 0
  const tick = () => {
    if (stop) return
    const until = performance.now() + blockMs
    while (performance.now() < until) { /* the page is late */ }
    blocks++
    setTimeout(tick, idleMs)
  }
  setTimeout(tick, 0)
  return () => {
    stop = true
    return { blocks }
  }
}

// one pass of `iterations` on the other device, its own time read by timestamp queries
const timedPass = async (device: GPUDevice, run: (pass: GPUComputePassEncoder) => void) => {
  const set = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
  run(pass)
  pass.end()
  encoder.resolveQuerySet(set, 0, 2, resolve, 0)
  encoder.copyBufferToBuffer(resolve, 0, read, 0, 16)
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const [a, b] = new BigUint64Array(read.getMappedRange())
  read.unmap()
  for (const x of [read, resolve]) x.destroy()
  set.destroy()
  return Number(b! - a!) / 1e6
}

/** Another device on the adapter `power` gives, submitting passes of about `target` ms of GPU time back to back. The
 * passes are calibrated by timestamp queries, grown by at most 4 times a step, so no calibration pass runs long. Returns
 * the stop, which says what ran. */
export const secondDevice = async (power: Power, target: number) => {
  const adapter = await navigator.gpu.requestAdapter(power === 'default' ? {} : { powerPreference: power })
  if (!adapter) throw new Error(`no adapter for ${power}`)
  const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] })
  const pipe = await pipeline(device, 'busy', busyWgsl)
  const out = storage(device, 4 * 65536)
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const group = bind(device, pipe, [out, params])
  const passOf = (iterations: number) => (pass: GPUComputePassEncoder) => {
    device.queue.writeBuffer(params, 0, new Uint32Array([iterations, 0, 0, 0]))
    pass.setPipeline(pipe)
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(256)
  }
  let iterations = 16
  let ms = await timedPass(device, passOf(iterations))
  for (let i = 0; i < 16 && Math.abs(ms - target) > 0.1 * target; i++) {
    iterations = Math.max(1, Math.round(iterations * Math.min(4, Math.max(0.25, target / Math.max(ms, 0.066)))))
    ms = await timedPass(device, passOf(iterations))
  }
  let stop = false
  const times: number[] = []
  const loop = (async () => {
    while (!stop) times.push(await timedPass(device, passOf(iterations)))
  })()
  return async () => {
    stop = true
    await loop
    device.destroy()
    const sorted = [...times].sort((a, b) => a - b)
    return { target, iterations, calibrated: ms, passes: times.length, median: sorted[sorted.length >> 1] ?? 0, longest: sorted.at(-1) ?? 0 }
  }
}
