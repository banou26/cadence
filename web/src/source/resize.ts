import type { Size } from './size.ts'

import { bind, pipeline, storage } from '../device.ts'
import resize from '../wgsl/resize.wgsl?raw'
import { i420Layout, smallPicture } from './size.ts'

/** Consecutive tap lists for the columns and rows of Y, then those of U and V together.
 * Each tap packs a source coordinate and its weight in 2048ths. Rounding the cumulative
 * overlap keeps the sum exactly 2048 even for non-integral reductions. Only the foreground
 * comparison can smooth detail at the source sampling limit. */
export const resizeTable = (source: Size, target: Size, foreground = false) => {
  const input = i420Layout(source), output = i420Layout(target)
  const axes = [[source.width, target.width], [source.height, target.height],
    [input.stride, output.stride], [input.rows, output.rows]] as const
  const table = Array<number>(axes.reduce((n, [, m]) => n + m, 1))
  let at = 0
  const add = (index: number, weight: number) => {
    if (weight) table.push((weight << 16) | index)
  }
  for (const [n, m] of axes) {
    for (let i = 0; i < m; i++) {
      table[at++] = table.length
      if (n <= m) {
        const x = Math.max(0, Math.min(n - 1, (i + 0.5) * n / m - 0.5))
        const lo = Math.floor(x), t = x - lo
        if (foreground && m >= 2 * n) {
          // Linear enlargement of a fractional step can make moving edges look fixed.
          // Cumulative cubic B-spline weights, with repeated edge taps folded into the end pixel.
          const a = lo > 0 ? Math.round(2048 * (1 - t) * (1 - t) * (1 - t) / 6) : 0
          const b = lo + 1 < n ? Math.round(2048 * (5 + t * (-3 + t * (-3 + 2 * t))) / 6) : 2048
          const c = lo + 2 < n ? Math.round(2048 * t * t * t / 6) : 0
          add(lo - 1, a)
          add(lo, b - a)
          add(lo + 1, 2048 - b - c)
          add(lo + 2, c)
          continue
        }
        const fraction = Math.round(t * 2048)
        add(lo, 2048 - fraction)
        add(lo + 1, fraction)
      } else {
        let previous = 0
        for (let k = Math.floor(i * n / m); k * m < (i + 1) * n; k++) {
          const end = Math.min(n, (k + 1) * m - i * n)
          const sum = Math.round(end * 2048 / n)
          add(k, sum - previous)
          previous = sum
        }
      }
    }
  }
  table[at] = table.length
  return Uint32Array.from(table)
}

/** Compile the exact resize for the two raster sizes and native input depth. */
export const resizePipe = (device: GPUDevice, source: Size, target: Size, depth: 8 | 10) =>
  pipeline(device, 'scale I420', resize, {
    SW: source.width, SH: source.height, DW: target.width, DH: target.height, TEN: depth === 10 ? 1 : 0,
  })

/** Filter a complete packed source into 10-bit planes for analysis or the given display.
 * The caller owns both buffers and must queue their use before the next frame. */
export const resizeOn = (device: GPUDevice, source: Size, target: Size, kernel: GPUComputePipeline, raw: GPUBuffer, dest: GPUBuffer) => {
  const output = i420Layout(target, 10)
  const taps = storage(device, resizeTable(source, target))
  let group: GPUBindGroup
  try { group = bind(device, kernel, [raw, taps, dest]) }
  catch (error) { taps.destroy(); throw error }
  const filter = (pass: GPUComputePassEncoder, bindings: GPUBindGroup) => {
    pass.setPipeline(kernel)
    pass.setBindGroup(0, bindings)
    pass.dispatchWorkgroups(Math.ceil(output.bytes / 4 / 256))
  }
  const encode = (pass: GPUComputePassEncoder, target = dest) =>
    filter(pass, target === dest ? group : bind(device, kernel, [raw, taps, target]))
  let smooth: GPUBuffer | undefined, comparison: GPUBindGroup | undefined
  const foreground = smallPicture(source, target) ? (pass: GPUComputePassEncoder) => {
    smooth ??= storage(device, resizeTable(source, target, true))
    comparison ??= bind(device, kernel, [raw, smooth, dest])
    filter(pass, comparison)
  } : undefined
  return { encode, foreground, destroy: () => { taps.destroy(); smooth?.destroy() } }
}
