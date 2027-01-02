/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vite-plus/test'

const file = process.env.CADENCE_KERNELS

type Kernels = {
  _initialize: () => void, detail: (n: number) => number,
  motion: (bits: number, chroma: number, kind: number, seed: number) => number,
  transforms: (bits: number, seed: number) => number, loops: (bits: number, seed: number) => number, compare: (seed: number) => number,
  avc: (kind: number, seed: number) => number,
  avc_rows: () => number,
  avc_edges: (seed: number) => number,
  avc_bins: (seed: number) => number,
  edge_rows: (bits: number, seed: number) => number,
  hevc_squares: (bits: number, seed: number) => number,
  paired: (bits: number, seed: number) => number,
  macroblocks: (seed: number) => number,
  boundaries: (seed: number) => number,
  prediction_grids: (seed: number) => number,
  coefficients: (seed: number) => number,
}

/** The vector code of the decoder and its reader of coefficients against FFmpeg's C code. decoder/build.sh makes the module. */
describe.skipIf(!file)('the code of decoder/ gives the same as the C code', () => {
  const seeds = [1, 2]
  const module = file ? new WebAssembly.Module(readFileSync(file)) : undefined!
  const nothing = new Proxy({}, { get: () => () => 8 })
  const kernels = () => {
    const imports = Object.fromEntries(WebAssembly.Module.imports(module).map((i) => [i.module, nothing]))
    const m = new WebAssembly.Instance(module, imports).exports as unknown as Kernels
    m._initialize()
    return m
  }
  const check = (run: (m: Kernels, seed: number) => number, least: number) => {
    const m = kernels()
    for (const seed of seeds) {
      const count = run(m, seed)
      const where = count < 0 ? Array.from({ length: 8 }, (_, n) => m.detail(n)).join(' ') : ''
      expect(where, `seed ${seed}`).toBe('')
      expect(count).toBeGreaterThanOrEqual(least)
    }
  }
  it.for([
    ['luma', 0, 2560], ['chroma', 1, 51_200], ['deblocking', 2, 16_384], ['weighting', 3, 24_672],
    ['two-reference weighting', 4, 32_768],
  ] as const)('checks 8-bit H.264 %s', { timeout: 60_000 }, ([, kind, count]) => {
    check((m, seed) => m.avc(kind, seed), count)
  })
  // Earlier test modules returned 32768 weighting cases for an unknown AVC kind.
  it('checks 8-bit H.264 chroma deblocking', () => {
    const m = kernels()
    for (const seed of seeds) expect(m.avc(5, seed)).toBe(16_384)
  })
  it.for([['luma', 6], ['chroma', 7]] as const)('checks 8-bit H.264 intra %s deblocking', ([, kind]) => {
    const m = kernels()
    for (const seed of seeds) expect(m.avc(kind, seed)).toBe(8192)
  })
  it('checks H.264 arithmetic coding at every interval boundary', () => check((m, seed) => m.avc_bins(seed), 2_611_200))
  describe.for([8, 10])('at %i bits', (bits) => {
    it.for(['put', 'uni', 'bi', 'uni_w', 'bi_w'].flatMap((name, kind) => [['luma', name, kind], ['chroma', name, kind]] as const))(
      'moves %s blocks, %s', { timeout: 60_000 }, ([plane, mode, kind]) => {
        const cases = mode === 'bi_w' ? 7 : mode === 'uni_w' ? 4 : 1
        check((m, seed) => m.motion(bits, plane === 'chroma' ? 1 : 0, kind, seed), (plane === 'chroma' ? 7680 : 1536) * cases)
      })
    it('copies clipped AVC and HEVC rows and extends only the requested borders', () => {
      expect(kernels().edge_rows).toBeTypeOf('function')
      check((m, seed) => m.edge_rows(bits, seed), 145 * 16 + 1024)
    })
    it('predicts whole HEVC squares on three packed planes with neutral weights', () => {
      expect(kernels().hevc_squares).toBeTypeOf('function')
      check((m, seed) => m.hevc_squares(bits, seed), (bits === 10 ? 2048 : 1024) + 21)
    })
    it('averages two whole HEVC references only with neutral weights and safe output', () => {
      expect(kernels().paired).toBeTypeOf('function')
      check((m, seed) => m.paired(bits, seed), 2048)
    })
    it('transforms coefficients and adds them through the last sample', { timeout: 60_000 }, () => check((m, seed) => m.transforms(bits, seed), 6082))
    it('filters edges and adds offsets', { timeout: 60_000 }, () => check((m, seed) => m.loops(bits, seed), 42_304))
  })
  it('preserves the filter caches and saved border after consecutive H.264 skips', () => {
    expect(kernels().avc_rows()).toBe(192)
  })
  it('skips only H.264 edges with zero strength and a fresh cache before the next row', () => {
    expect(kernels().avc_edges).toBeTypeOf('function')
    check((m, seed) => m.avc_edges(seed), 32 * 57)
  })
  it('predicts a whole H.264 macroblock on all three planes', () => {
    expect(kernels().macroblocks).toBeTypeOf('function')
    check((m, seed) => m.macroblocks(seed), 4096 + 4 * 193)
  })
  it('fills HEVC prediction grids without changing neighbouring cells', () => {
    expect(kernels().prediction_grids).toBeTypeOf('function')
    check((m, seed) => m.prediction_grids(seed), 4 * 16 * 16 + 16 * 33)
  })
  it('computes HEVC deblocking strengths across complete, split and neighbouring blocks', () => {
    expect(kernels().boundaries).toBeTypeOf('function')
    check((m, seed) => m.boundaries(seed), 8192)
  })
  it('compares memory', () => check((m, seed) => m.compare(seed), 20_100))
  it('reads coefficients, also past the end of the data', { timeout: 60_000 }, () => check((m, seed) => m.coefficients(seed), 120_000))
})
