import type { Size } from './size.ts'

import { bind, pipeline, storage } from '../device.ts'
import resize from '../wgsl/resize.wgsl?raw'
import { i420Layout } from './size.ts'

/** Consecutive tap lists for the columns and rows of Y, then those of U and V together.
 * Each tap packs a source coordinate and its weight in 2048ths. Rounding the cumulative
 * overlap keeps the sum exactly 2048 even for non-integral reductions. */
export const resizeTable = (source: Size, target: Size) => {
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
        const lo = Math.floor(x), fraction = Math.round((x - lo) * 2048)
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

/** Filter a complete packed source into 10-bit planes before the common colour conversion.
 * The caller owns the destination and must queue its use before the next frame. */
export const resizeOn = async (device: GPUDevice, source: Size, target: Size, depth: 8 | 10, dest: GPUBuffer) => {
  const input = i420Layout(source, depth), output = i420Layout(target, 10)
  const kernel = await pipeline(device, 'scale I420', resize, {
    SW: source.width, SH: source.height, DW: target.width, DH: target.height, TEN: depth === 10 ? 1 : 0,
  })
  const raw = storage(device, input.bytes)
  const taps = storage(device, resizeTable(source, target))
  const group = bind(device, kernel, [raw, taps, dest])
  const encode = (pass: GPUComputePassEncoder, target = dest) => {
    pass.setPipeline(kernel)
    pass.setBindGroup(0, target === dest ? group : bind(device, kernel, [raw, taps, target]))
    pass.dispatchWorkgroups(Math.ceil(output.bytes / 4 / 256))
  }
  return { raw, encode, destroy: () => { raw.destroy(); taps.destroy() } }
}
