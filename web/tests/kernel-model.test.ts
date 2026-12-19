import { describe, expect, it } from 'vite-plus/test'

import * as M from '../harness/kernel-model.ts'
import { permutation, twiddles } from '../src/seeds/transform.ts'
import { hann } from '../src/seeds/host.ts'

// (pin1, step 3) The host model of the pinned kernels (harness/kernel-model.ts), which tests/kernels.gpu.test.ts holds
// the cards to word for word, against the mathematics in doubles: the transform a DFT, the cross power's inverse a peak
// at the shift, the vertex the parabola's, the reads bilinear. So the cards are held to a model that computes what the
// kernels mean, not only to itself.

const f = Math.fround
const seeded = (seed: number) => () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff - 0.5

describe('the kernels\' model', () => {
  it('transforms a line as the DFT does, forward and inverse, for every length of the library', () => {
    const rnd = seeded(7)
    for (const n of [960, 540, 480, 270, 240, 135]) {
      const data = Array.from({ length: n }, () => [f(rnd()), f(rnd())] as [number, number])
      const perm = permutation(n)
      for (const inverse of [false, true]) {
        const line = M.transform(Array.from({ length: n }, (_, i) => [...data[perm[i]!]!] as [number, number]), twiddles(n), inverse)
        let worst = 0, largest = 0
        for (let k = 0; k < n; k++) {
          let re = 0, im = 0
          for (let j = 0; j < n; j++) {
            const a = (inverse ? 2 : -2) * Math.PI * j * k / n
            re += data[j]![0] * Math.cos(a) - data[j]![1] * Math.sin(a)
            im += data[j]![0] * Math.sin(a) + data[j]![1] * Math.cos(a)
          }
          largest = Math.max(largest, Math.hypot(re, im))
          worst = Math.max(worst, Math.hypot(line[k]![0] - re, line[k]![1] - im))
        }
        expect(worst / largest, `${n} ${inverse}`).toBeLessThan(1e-5)
      }
    }
  })

  it('finds a window moved by (5, -3) at its shift: windowMeans, rows, columns, the cross power and its inverse', () => {
    const h = 135, w = 240, bins = w / 2 + 1, rnd = seeded(11)
    const a = Float32Array.from({ length: h * w }, () => f(rnd()))
    const b = new Float32Array(2 * h * w)
    b.set(a)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) b[h * w + y * w + x] = a[((y - 3 + h) % h) * w + (x + 5) % w]!
    const items: M.Item[] = [{ map: 0, r0: 0, c0: 0, mean: 0, a: 0, b: 0, out: 0 }, { map: h * w, r0: 0, c0: 0, mean: 1, a: 0, b: 0, out: 1 }]
    const rows = { perm: permutation(w), tw: twiddles(w), hann: hann(w) }, cols = { perm: permutation(h), tw: twiddles(h), hann: hann(h) }
    const means = new Float32Array(2), spec = new Float32Array(2 * h * bins * 2), cross = new Float32Array(h * bins * 2), surface = new Float32Array(h * w)
    const batch = { h, w, mapW: w }
    M.windowMeans(b, items, batch, means)
    let s = 0
    for (let i = 0; i < h * w; i++) s += a[i]!
    expect(Math.abs(means[0]! - s / (h * w))).toBeLessThan(1e-7)
    expect(Math.abs(means[1]! - s / (h * w))).toBeLessThan(1e-7)
    M.rowsForward(b, means, items, batch, rows, cols, spec)
    M.cols(items, batch, cols, spec)
    M.crossCols([{ map: 0, r0: 0, c0: 0, mean: 0, a: 0, b: 1, out: 0 }], batch, cols, spec, spec, cross, f(1e-12))
    M.rowsInverse([{ map: 0, r0: 0, c0: 0, mean: 0, a: 0, b: 0, out: 0 }], batch, rows, cross, surface, f(1 / (h * w)))
    const at = surface.indexOf(Math.max(...surface))
    // b(x) = a(x + 5, y - 3): the correlation of b against a peaks at (-5, 3), wrapped
    expect([Math.floor(at / w), at % w]).toEqual([3, w - 5])
    const best = new Uint32Array(Math.ceil(h * w / M.TILE) * 4 * 2), slots = new Float32Array(4)
    const sizes = { h, w, count: 1, tiny: f(-1e-9), halfW: w / 2, halfH: h / 2, thirdW: f(w / 3), thirdH: f(h / 3) }
    M.tiles(surface, 0, sizes, 0, best)
    M.merge(surface, 0, sizes, 0, best, slots, 0)
    expect(Math.abs(slots[0]! + 5)).toBeLessThan(0.5)
    expect(Math.abs(slots[1]! - 3)).toBeLessThan(0.5)
    expect(slots[2]).toBe(surface[at])
  })

  it('takes the parabola\'s vertex and reads bilinear as in doubles', () => {
    for (const [lo, mid, hi] of [[0.5, 1, 0.75], [0.2, 0.9, 0.1], [0.3, 0.3001, 0.2]]) {
      const exact = (lo! - hi!) / (2 * (lo! - 2 * mid! + hi!))
      expect(Math.abs(M.vertex(f(lo!), f(mid!), f(hi!), f(-1e-9)) - Math.min(Math.max(exact, -0.5), 0.5))).toBeLessThan(1e-5)
    }
    const rnd = seeded(13), w = 9, h = 7
    const src = Float32Array.from({ length: w * h }, () => f(rnd()))
    for (const [ix, iy] of [[0, 0], [3.25, 2.5], [8, 6], [7.9, 0.1]]) {
      const x0 = Math.floor(ix!), y0 = Math.floor(iy!), x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1), fx = ix! - x0, fy = iy! - y0
      const want = src[y0 * w + x0]! * (1 - fx) * (1 - fy) + src[y0 * w + x1]! * fx * (1 - fy) + src[y1 * w + x0]! * (1 - fx) * fy + src[y1 * w + x1]! * fx * fy
      expect(Math.abs(M.bilinear(src, w, h, f(ix!), f(iy!)) - want)).toBeLessThan(1e-6)
    }
  })

  it('halves, high passes and averages 3 x 3 as in doubles; reads half precision words exactly', () => {
    expect([0, 0x3c00, 0x3800, 0x0001, 0x03ff].map(M.halfValue)).toEqual([0, 1, 0.5, 2 ** -24, 1023 * 2 ** -24])
    const rnd = seeded(17), W = 8, H = 6
    const frame = Uint32Array.from({ length: W * H / 2 }, () => ((Math.floor((rnd() + 0.5) * 0x3c00)) | (Math.floor((rnd() + 0.5) * 0x3c00) << 16)) >>> 0)
    const v = (x: number, y: number) => { const i = y * W + x; return M.halfValue((frame[i >>> 1]! >>> (16 * (i & 1))) & 0xffff) }
    const half = M.halveFrame(frame, W, H)
    expect(half[W / 2 + 1]).toBeCloseTo((v(2, 2) + v(3, 2) + v(2, 3) + v(3, 3)) / 4, 6)
    const m = M.means3(frame, W, H)
    expect(m[0]).toBeCloseTo((v(0, 0) + v(1, 0) + v(0, 1) + v(1, 1)) / 4, 6)
    const hp = M.highpass(half, W / 2, H / 2)
    let s = 0
    for (const x of half) s += x
    expect(hp[0]).toBeCloseTo(half[0]! - s / half.length, 6)
  })
})
