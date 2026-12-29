import { expect, it } from 'vite-plus/test'
import { cellsOn, compileCells } from '../../src/source/i420.ts'
import { displaySize, i420Layout, rgbaPitch, smallPicture } from '../../src/source/size.ts'
import { resizeTable } from '../../src/source/resize.ts'
import { recorder } from '../render/recorder.ts'

it.for([
  [68, 36, 34, 18, 1],
  [70, 36, 35, 18, 2],
  [68, 38, 34, 19, 2],
  [72, 36, 34, 18, 2],
] as const)('packs directly only when all three planes halve exactly, %j', async ([w, h, width, height, passes]) => {
  const { g, calls, made } = recorder()
  const source = { width: w, height: h }
  const input = await cellsOn(g, 8, source, { width, height })
  try {
    input.pack(new Uint8Array(i420Layout(source).bytes), {} as GPUTextureView)
    expect(calls.filter((c) => c.includes('dispatchWorkgroups'))).toHaveLength(passes)
  } finally { input.destroy() }
  expect(made.every((item) => item.destroyed)).toBe(true)
})

it.for([
  [1920, 1080, 1920, 1080, 8, 1],
  [854, 478, 854, 478, 10, 1],
  [7680, 4320, 3840, 2160, 8, 1],
  [68, 36, 34, 18, 10, 1],
  [68, 38, 34, 19, 8, 2],
  [720, 480, 720, 540, 10, 2],
] as const)('prepares precisely the display input programs without allocating pictures, %j', async ([w, h, width, height, depth, count]) => {
  const { g, calls, made } = recorder()
  const source = { width: w, height: h }, target = { width, height }
  const compiles = () => calls.filter(c => c.startsWith('createComputePipelineAsync '))
  await compileCells(g.device, source, target, depth)
  expect(compiles()).toHaveLength(count)
  expect(made).toEqual([])
  const input = await cellsOn(g, depth, source, target)
  input.destroy()
  expect(compiles()).toHaveLength(count)
  expect(made.every((item) => item.destroyed)).toBe(true)
})

it('fits 8K to an exact two-to-one grid and leaves a picture that fits the whole binding alone', () => {
  const size = (codedWidth: number, codedHeight: number) => displaySize({ codec: 'avc1', codedWidth, codedHeight })
  expect(size(7680, 4320)).toEqual({ width: 3840, height: 2160 })
  expect(size(4320, 7680)).toEqual({ width: 2160, height: 3840 })
  expect(size(4096, 2048)).toEqual({ width: 4096, height: 2048 })
})

it('gives a picture whose pixels are not square the size it is shown at', () => {
  expect(displaySize({ codec: 'avc1', codedWidth: 720, codedHeight: 480, displayAspectWidth: 720, displayAspectHeight: 540 }))
    .toEqual({ width: 720, height: 540 })
})

it('calls a picture small when a side at least doubles and neither shrinks', () => {
  const small = (width: number, height: number) => smallPicture({ width, height })
  for (const [w, h] of [[960, 540], [960, 1080], [1920, 540], [360, 640]] as const) expect(small(w, h)).toBe(true)
  for (const [w, h] of [[961, 541], [1280, 720], [1920, 1080], [720, 1280], [3840, 540]] as const) expect(small(w, h)).toBe(false)
  expect(smallPicture({ width: 1920, height: 1080 }, { width: 3840, height: 2160 })).toBe(true)
})

it('keeps native geometry through UHD and fits larger rasters within the default texture and storage limits', () => {
  for (const [w, h] of [[640, 480], [641, 479], [1280, 720], [720, 1280], [3840, 2160], [7680, 4320], [16384, 640]] as const) {
    const size = { width: w, height: h }
    const { width, height } = displaySize({ codec: 'avc1', codedWidth: w, codedHeight: h })
    if (w <= 3840) expect({ width, height }).toEqual(size)
    expect(width * height * 16).toBeLessThanOrEqual(128 * 1024 * 1024)
    expect(Math.max(width, height)).toBeLessThanOrEqual(8192)
    expect(Math.abs(width * h - height * w)).toBeLessThanOrEqual(Math.max(w, h))
    expect(rgbaPitch(width) * 8 % 256).toBe(0)
    expect(rgbaPitch(width) - width).toBeLessThan(32)
    const layout = i420Layout(size, 10)
    expect(layout.bytes).toBe(2 * (w * h + 2 * Math.ceil(w / 2) * Math.ceil(h / 2)))
  }
  for (const width of [0, -1, 0.5, NaN, Infinity, 65536, 16000]) {
    expect(() => i420Layout({ width, height: 4320 }, 10)).toThrow(/dimensions/)
  }
  // no side over 65535, however few bytes the picture has
  for (const [width, height] of [[65536, 2], [2, 65536]] as const) expect(() => i420Layout({ width, height })).toThrow(/dimensions/)
  expect(i420Layout({ width: 65535, height: 2 }).bytes).toBe(3 * 65535 + 1)
})

it.for([false, true])('normalizes every filter exactly, including partial chroma axes (foreground %s)', (foreground) => {
  for (const [w, h, u, v] of [[1, 1, 35, 55], [854, 478, 1920, 1080], [8192, 4320, 3, 5], [641, 479, 352, 721]] as const) {
    const table = resizeTable({ width: w, height: h }, { width: u, height: v }, foreground)
    let at = 0, bad = 0
    for (const [n, m] of [[w, u], [h, v], [Math.ceil(w / 2), Math.ceil(u / 2)], [Math.ceil(h / 2), Math.ceil(v / 2)]] as const) {
      for (let i = 0; i < m; i++, at++) {
        let sum = 0, last = -1
        for (let k = table[at]!; k < table[at + 1]!; k++) {
          const tap = table[k]!, pos = tap & 65535
          if (pos <= last || pos >= n || !(tap >>> 16)) bad++
          last = pos
          sum += tap >>> 16
        }
        if (sum !== 2048) bad++
      }
    }
    expect(bad).toBe(0)
    expect(table[0]).toBe(at + 1)
    expect(table[at]).toBe(table.length)
  }
})

it('maps pixel centres when enlarging and integrates the entire footprint when shrinking', () => {
  const horizontal = (n: number, m: number) => {
    const table = resizeTable({ width: n, height: 1 }, { width: m, height: 1 })
    return Array.from({ length: m }, (_, i) =>
      Array.from(table.subarray(table[i], table[i + 1]), (p) => [p & 65535, p >>> 16]))
  }
  expect(horizontal(2, 4)).toEqual([[[0, 2048]], [[0, 1536], [1, 512]], [[0, 512], [1, 1536]], [[1, 2048]]])
  expect(horizontal(5, 2)).toEqual([[[0, 819], [1, 819], [2, 410]], [[2, 410], [3, 819], [4, 819]]])
})

it('smooths only foreground comparison axes enlarged at least twice', () => {
  const hd = { width: 1920, height: 1080 }
  const taps = (table: Uint32Array, i: number) =>
    Array.from(table.subarray(table[i], table[i + 1]), (p) => [p & 65535, p >>> 16])
  const size = { width: 960, height: 1080 }
  const measured = resizeTable(size, hd, true)
  expect(taps(measured, 0)).toEqual([[0, 1707], [1, 341]])
  expect(taps(measured, 3)).toEqual([[0, 144], [1, 1253], [2, 646], [3, 5]])
  expect(taps(measured, 4)).toEqual([[0, 5], [1, 646], [2, 1253], [3, 144]])
  expect(taps(measured, 1919)).toEqual([[958, 341], [959, 1707]])
  expect(taps(measured, 1920 + 3)).toEqual([[3, 2048]])
  expect(taps(measured, 3000 + 3)).toEqual(taps(measured, 3))
  expect(taps(resizeTable(size, hd), 3)).toEqual([[1, 1536], [2, 512]])
  expect(taps(resizeTable({ width: 961, height: 540 }, hd, true), 3)).toHaveLength(2)
  expect(taps(resizeTable({ width: 1, height: 1 }, hd, true), 3)).toEqual([[0, 2048]])
})
