import { describe, expect, it } from 'vite-plus/test'

import * as M from '../harness/kernel-model.ts'
import { permutation, twiddles } from '../src/seeds/transform.ts'
import { hann } from '../src/seeds/host.ts'
import { fmaRef } from '../harness/pinned-model.ts'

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
    const h = 135, w = 240, bins = M.binsOf(w), rnd = seeded(11)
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

  // (pin1, step 4) align.wgsl and normal.wgsl
  it('weighs bicubic as torch\'s cubic convolution (A = -0.75) and reads B and its differences as the convolution does in doubles', () => {
    const A = -0.75
    const far = (x: number) => ((A * x - 5 * A) * x + 8 * A) * x - 4 * A, near = (x: number) => ((A + 2) * x - (A + 3)) * x * x + 1
    const weights = (t: number) => [far(t + 1), near(t), near(1 - t), far(2 - t)]
    for (const t of [0, 0.25, 0.5, f(0.3141592), f(0.9999)]) {
      const w = M.cubicWeights(t), exact = weights(t)
      w.forEach((v, i) => expect(Math.abs(v - exact[i]!)).toBeLessThan(1e-6))
      expect(Math.abs(w.reduce((s, v) => s + v, 0) - 1)).toBeLessThan(1e-6)
    }
    const w = 64, h = 48, rnd = seeded(17)
    const lb = Float32Array.from({ length: w * h }, () => f(0.5 + rnd()))
    const at = (x: number, y: number) => lb[Math.min(Math.max(y, 0), h - 1) * w + Math.min(Math.max(x, 0), w - 1)]!
    const channels = (x: number, y: number) => [at(x, y), x > 0 && x < w - 1 ? (at(x + 1, y) - at(x - 1, y)) / 2 : 0, y > 0 && y < h - 1 ? (at(x, y + 1) - at(x, y - 1)) / 2 : 0]
    for (const [sx, sy] of [[10.25, 7.5], [f(30.123), f(20.987)], [3, 4], [0.4, 46.6], [62.9, 0.2]]) {
      const x0 = Math.floor(sx!), y0 = Math.floor(sy!), wx = weights(sx! - x0), wy = weights(sy! - y0)
      const want = [0, 1, 2].map((ch) => wy.reduce((s, b, r) => s + b * wx.reduce((t, a, c) => t + a * channels(x0 - 1 + c, y0 - 1 + r)[ch]!, 0), 0))
      M.bicubicAt(lb, w, h, sx!, sy!).forEach((v, ch) => expect(Math.abs(v - want[ch]!), `${sx} ${sy} ${ch}`).toBeLessThan(1e-6))
    }
  })

  it('adds the normal equations as in doubles, and solves them as Cholesky does in doubles', () => {
    const rnd = seeded(13)
    const lanes = Array.from({ length: 128 }, () => new Float32Array(20))
    const exact = new Float64Array(20)
    for (let i = 0; i < 1024; i++) {
      const [x, y, u, v, w, r] = [f(rnd() * 0.1), f(rnd() * 0.1), f(rnd()), f(rnd()), f(rnd() + 0.5), f(rnd() * 0.01)]
      M.addSimilarity(lanes[i >> 3]!, x, y, u, v, w, r)
      const J = [x, y, x * u + y * v, y * u - x * v, 1]
      let k = 0
      for (let a = 0; a < 5; a++) for (let c = a; c < 5; c++) exact[k++]! += J[a]! * w * J[c]!
      for (let a = 0; a < 5; a++) exact[15 + a]! += J[a]! * w * r
    }
    const sums = M.writeNormal(lanes)
    for (let k = 0; k < 20; k++) expect(Math.abs(sums[k]! - exact[k]!)).toBeLessThan(1e-4 * (1 + Math.abs(exact[k]!)))
    // the solve: a translation job, its system H s = g with H = diag(4, 9, 1) + damping, g = (2, -3, 0.5)
    const c: M.AlignCall = { w: 960, h: 540, model: 0, every: 0, weighted: true, blocks: 1, s: 480, cx: 479.5, cy: 269.5, invS: f(1 / 480), damp: f(1e-6), tiny: f(1e-12) }
    const partial = new Float32Array(20)
    partial.set([4, 0, 0, 9, 0, 1], 0)
    partial.set([2, -3, 0.5], 15)
    const jobs = new Float32Array([1, 0, 0, 0, 1, 0, 0.1, 0])
    M.alignSolve(c, jobs, 1, 1, partial)
    const mean = 14 / 3, add = 1e-6 * mean + 1e-12
    const want = [-2 / (4 + add) / 480, 3 / (9 + add) / 480, 0.1 - 0.5 / (1 + add)]
    expect(Math.abs(jobs[2]! - want[0]!)).toBeLessThan(1e-9)
    expect(Math.abs(jobs[5]! - want[1]!)).toBeLessThan(1e-9)
    expect(Math.abs(jobs[6]! - want[2]!)).toBeLessThan(1e-6)
  })

  // (pin1 step 5, step 4's review K4) the solve on dense similarity systems: a random symmetric positive definite H and g,
  // the job updated by the model's solve, against a Cholesky in doubles and the same update in doubles
  const denseCase = (rnd: () => number) => {
    const A = Array.from({ length: 5 }, () => Array.from({ length: 5 }, () => rnd()))
    const H = Array.from({ length: 5 }, (_, a) => Array.from({ length: 5 }, (_, c) => f(A.reduce((s, row) => s + row[a]! * row[c]!, 0) + (a === c ? 0.5 + 2 * (rnd() + 0.5) : 0))))
    const g = Array.from({ length: 5 }, () => f(rnd()))
    const partial = new Float32Array(20)
    let k = 0
    for (let a = 0; a < 5; a++) for (let c = a; c < 5; c++) partial[k++] = H[a]![c]!
    partial.set(g, 15)
    return { H, g, partial }
  }
  const denseSolve = (H: number[][], g: number[], job: Float32Array, invS: number) => {
    const mean = (H[0]![0]! + H[1]![1]! + H[2]![2]! + H[3]![3]! + H[4]![4]!) / 5, add = 1e-6 * mean + 1e-12
    const Hd = H.map((row, a) => row.map((v, c) => (a === c ? v + add : v)))
    const L = Array.from({ length: 5 }, () => Array.from({ length: 5 }, () => 0))
    for (let c = 0; c < 5; c++) {
      L[c]![c] = Math.sqrt(Hd[c]![c]! - L[c]!.slice(0, c).reduce((s, v) => s + v * v, 0))
      for (let a = c + 1; a < 5; a++) L[a]![c] = (Hd[a]![c]! - L[a]!.slice(0, c).reduce((s, v, e) => s + v * L[c]![e]!, 0)) / L[c]![c]!
    }
    const y = Array.from({ length: 5 }, () => 0), x = Array.from({ length: 5 }, () => 0)
    for (let a = 0; a < 5; a++) y[a] = (g[a]! - L[a]!.slice(0, a).reduce((s, v, e) => s + v * y[e]!, 0)) / L[a]![a]!
    for (let a = 4; a >= 0; a--) {
      let v = y[a]!
      for (let e = a + 1; e < 5; e++) v -= L[e]![a]! * x[e]!
      x[a] = v / L[a]![a]!
    }
    const step = x.map((v) => -v)
    const e = 1 + step[2]! * invS, r = step[3]! * invS, q0 = step[0]! * invS, q1 = step[1]! * invS
    const [a, b, tx, c, d, ty, off] = Array.from(job)
    return [e * a! - r * c!, e * b! - r * d!, e * tx! - r * ty! + q0, r * a! + e * c!, r * b! + e * d!, r * tx! + e * ty! + q1, off! + step[4]!]
  }
  const denseApart = () => {
    const rnd = seeded(23)
    const c: M.AlignCall = { w: 960, h: 540, model: 1, every: 0, weighted: true, blocks: 1, s: 480, cx: 479.5, cy: 269.5, invS: f(1 / 480), damp: f(1e-6), tiny: f(1e-12) }
    let worst = 0
    for (let n = 0; n < 50; n++) {
      const { H, g, partial } = denseCase(rnd)
      const start = Float32Array.from([1.01, 0.003, 0.0042, -0.002, 0.993, -0.0061, 0.1, 0].map(f))
      const want = denseSolve(H, g, start, c.invS)
      const jobs = start.slice()
      M.alignSolve(c, jobs, 1, 1, partial)
      want.forEach((v, i) => { worst = Math.max(worst, Math.abs(jobs[i]! - v) / (1 + Math.abs(v))) })
    }
    return worst
  }

  it('solves dense similarity systems as Cholesky does in doubles (the review\'s K4)', () => {
    expect(denseApart()).toBeLessThan(1e-5)
  })

  it('sees, on the dense systems alone, a back substitution that reads the upper triangle of the scaled matrix', () => {
    M.modelPlant.name = 'back-upper'
    let worst: number
    try { worst = denseApart() } finally { M.modelPlant.name = '' }
    expect(worst).toBeGreaterThan(1e-5)
  })

  // (pin1, step 5) pairs.wgsl, identity.wgsl and interval.wgsl
  const halfFrame = (rnd: () => number, w: number, h: number) => Uint32Array.from({ length: w * h / 2 }, () => ((Math.floor((rnd() + 0.5) * 0x3c00)) | (Math.floor((rnd() + 0.5) * 0x3c00) << 16)) >>> 0)
  const pixel = (fr: Uint32Array, w: number, x: number, y: number) => { const i = y * w + x; return M.halfValue((fr[i >>> 1]! >>> (16 * (i & 1))) & 0xffff) }

  it('prepares the 3 x 3 ranges and means of a frame as in doubles', () => {
    const rnd = seeded(29), w = 10, h = 6
    const fr = halfFrame(rnd, w, h)
    const t = M.prepare(fr, w, h, true)
    const means = new Float32Array(t.buffer, 4 * w * h, w * h)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const vs: number[] = []
      for (let r = Math.max(0, y - 1); r <= Math.min(h - 1, y + 1); r++) for (let c = Math.max(0, x - 1); c <= Math.min(w - 1, x + 1); c++) vs.push(pixel(fr, w, c, r))
      expect([M.halfValue(t[y * w + x]! & 0xffff), M.halfValue(t[y * w + x]! >>> 16)]).toEqual([Math.min(...vs), Math.max(...vs)])
      expect(Math.abs(means[y * w + x]! - vs.reduce((s, v) => s + v, 0) / vs.length)).toBeLessThan(1e-6)
    }
  })

  it('places, reads and weighs a pair as in doubles; counts the bound as in doubles', () => {
    const rnd = seeded(31), w = 1920, h = 1080
    const fa = halfFrame(rnd, w, 8), fb = halfFrame(rnd, w, 8)
    const pad = (fr: Uint32Array) => { const out = new Uint32Array(w * h / 2); out.set(fr); return out }
    const around = M.prepare(pad(fb), w, h, false)
    const xs = Float32Array.from({ length: w + h }, (_, i) => (i < w ? i : i - w))
    const sim: M.PairCand = { six: [f(1.003), f(-0.002), f(0.0011), f(0.0015), f(0.997), f(0.0004)], model: 2 }
    const tau = 3 / 255
    const p: M.PairInputs = { fa: pad(fa), xs, around, w, h, cands: [sim], t1: f(tau), t2: f(2 * tau), tt: f(tau * tau), inv: f(1 / tau), told: 0, four: f(4 / 255), t3: f(3 * tau) }
    for (const [x, y] of [[0, 0], [100, 2], [1919, 1079], [960, 540], [37, 3]]) {
      const u = (x! - 959.5) / 960, v = (y! - 539.5) / 960
      const pl = M.placeOf(p, sim, x!, y!)
      const sx = 960 * (1.003 * u - 0.002 * v + 0.0011) + 959.5, sy = 960 * (0.0015 * u + 0.997 * v + 0.0004) + 539.5
      expect(Math.abs(pl.sx - Math.min(Math.max(sx, 0), w - 1))).toBeLessThan(2e-3)
      expect(Math.abs(pl.sy - Math.min(Math.max(sy, 0), h - 1))).toBeLessThan(2e-3)
      expect(pl.valid).toBe(sx >= 0 && sx <= w - 1 && sy >= 0 && sy <= h - 1)
    }
    // the reading at points of the first rows under a translation: B's ranges read bilinear, the residual outside them
    const tr: M.PairCand = { six: [1, 0, f(2.375 / 960), 0, 1, f(0.625 / 960)], model: 1 }
    for (let j = 0; j < 900; j += 37) {
      const a = pixel(p.fa, w, 2 * j, 2)
      const rd = M.pairReading(p, tr, 1, j, a, false)
      const sx = 2 * j + 960 * f(2.375 / 960), sy = 2 + 960 * f(0.625 / 960), x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0
      const at = (x: number, y: number) => around[y * w + x]!
      const read = (sh: number) => [[x0, y0, (1 - fx) * (1 - fy)], [x0 + 1, y0, fx * (1 - fy)], [x0, y0 + 1, (1 - fx) * fy], [x0 + 1, y0 + 1, fx * fy]]
        .reduce((s, [x, y, wt]) => s + M.halfValue((at(x!, y!) >>> sh) & 0xffff) * wt!, 0)
      const want = Math.max(read(0) - a, 0) + Math.max(a - read(16), 0)
      expect(Math.abs(rd.r - want)).toBeLessThan(1e-6)
    }
    // one band of energies: the cell's sum of r^2 / (1 + (r / tau)^2) plus tau^2
    const energy = new Float32Array(32400), table = new Uint32Array(2)
    M.energies(p, [0], 0, 1, energy, table)
    for (const cell of [0, 17, 200]) {
      let want = tau * tau
      for (let dy = 0; dy < 4; dy++) for (let dx = 0; dx < 4; dx++) {
        const px = 4 * cell + dx, r = M.pairReading(p, sim, dy, px, pixel(p.fa, w, 2 * px, 2 * dy), false).r
        want += r * r / (1 + (r / tau) ** 2)
      }
      expect(Math.abs(energy[cell]! - want) / want).toBeLessThan(1e-5)
    }
    expect(table[0]! + table[1]!).toBe(240 * 16)
    // the bound: cells of r0 0 (none counted), large (16 each), one point over tau in a cell of small energy (1)
    const r0 = new Float32Array(960 * 540)
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { r0[i * 960 + 4 + j] = 0.2; r0[i * 960 + 8 + j] = 0.001 }
    r0[8] = f(tau * 1.01)
    expect(M.identityBound(r0, f(tau), f(tau * tau), f(1 / tau))).toBe(16 + 1)
  })

  it('sees a fused cubic weight in the zoom\'s sums on drawn places (the kernel words\' inputs), in the model', () => {
    const w = 96, h = 54, rnd = seeded(19)
    const la = Float32Array.from({ length: w * h }, () => f(0.5 + rnd())), lb = Float32Array.from({ length: w * h }, () => f(0.5 + rnd()))
    const c: M.AlignCall = { w, h, model: 1, every: 1, weighted: false, blocks: Math.ceil(w * h / 1024), s: 48, cx: 47.5, cy: 26.5, invS: f(1 / 48), damp: f(1e-6), tiny: f(1e-12) }
    const job = () => Float32Array.from([f(1.01), f(0.003), f(0.0042), f(-0.002), f(0.993), f(-0.0061), 0, 0])
    const sums = () => {
      const partial = new Float32Array(c.blocks * 20)
      M.alignSums(c, { la, lb }, job(), 1, f(40), 0, 0, c.blocks, partial)
      return partial
    }
    const plain = sums()
    M.modelPlant.name = 'fused-weight'
    let fused: Float32Array
    try { fused = sums() } finally { M.modelPlant.name = '' }
    expect(plain.filter((v, i) => v !== fused[i]).length).toBeGreaterThan(plain.length / 4)
  })
})

// (pin1, step 5c) the barrier's shapes (harness/kernel-model.ts barrierWords, barrierCases): the model rounds each
// operation alone in the kernel's order (in doubles, Math.fround after each), the fused form is a true fma of the
// product the folded operation leaves bare (BigInt, fmaRef), and every drawn case parts the two in the shape's word
describe('the barrier\'s shapes', () => {
  const r = Math.fround
  it.for(M.BARRIER_SHAPES)('%s: the model each operation rounded alone, the fused form a true fma, every case apart', (shape) => {
    const c = M.barrierCases(shape, 512, 7)
    const word = M.BARRIER_FUSED_WORD[shape]
    for (let i = 0; i < c.n; i++) {
      const x = Array.from(c.inputs.subarray(i * M.BARRIER_STRIDE, (i + 1) * M.BARRIER_STRIDE))
      const at = i * M.BARRIER_WORDS + word
      expect(c.model[at], `${shape} ${i}: apart`).not.toBe(c.fused[at])
      const [a, b, cc] = x as [number, number, number]
      let model: number, fused: number
      if (shape === 'first-two') { model = r(r(a * a) + r(b * b)); fused = fmaRef(a, a, r(b * b)) }
      else if (shape === 'loop16') {
        model = 0
        for (const d of x) model = r(model + r(d * d))
        fused = fmaRef(a, a, r(b * b))
        for (const d of x.slice(2)) fused = r(fused + r(d * d))
      } else if (shape === 'normal-lane') { model = r(x[5]! + r(x[0]! * x[2]!)); fused = fmaRef(x[0]!, x[2]!, x[5]!) }
      else { model = r(r(a * b) + cc); fused = fmaRef(a, b, cc) }
      expect([c.model[at], c.fused[at]], `${shape} ${i}`).toEqual([model, fused])
    }
    expect(c.draws).toBeGreaterThanOrEqual(c.n)
  })
})
