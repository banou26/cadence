/** (pin1, step 3) The host model of the pinned kernels, operation by operation, from the exact model of the pinned
 * functions (src/link/pinned.ts): src/wgsl/fft.wgsl (the transform's passes, crossCols, windowMeans), peaks.wgsl (tiles
 * and merge), maps.wgsl (halveFrame, halveMap, highpass, means, zoomed), and the luma makers' luma16P (luma32.wgsl,
 * i420.wgsl, small.wgsl's lumaHalf). Each function is written in the order its kernel computes, every f32 + - * as the
 * kernel's named call, so that a card whose words equal these equals every other such card. tests/kernels.gpu.test.ts
 * holds the cards to it (harness/kernels.ts); tests/kernel-model.test.ts holds the model to the mathematics. */

import * as P from '../src/link/pinned.ts'

const { pmul, padd } = P
type C = [number, number]

// ---------------------------------------------------------------------------------------------------------------
// fft.wgsl

/** cmul: each product rounded alone, then the difference and the sum */
export const cmul = (a: C, b: C): C => [padd(pmul(a[0], b[0]), -pmul(a[1], b[1])), padd(pmul(a[0], b[1]), pmul(a[1], b[0]))]
const csum = (a: C, b: C): C => [padd(a[0], b[0]), padd(a[1], b[1])]
const sum3 = (a: C, b: C, c: C) => csum(csum(a, b), c)
const sum5 = (a: C, b: C, c: C, d: C, e: C) => csum(csum(sum3(a, b, c), d), e)

/** transform(): a line of n points in place (after the permutation), every 2, then 3, then 5; tw the baked twiddles
 * (cos, -sin) of length n, conjugated for the inverse */
export const transform = (line: C[], tw: Float32Array, inverse: boolean) => {
  const n = line.length
  const twiddle = (k: number): C => [tw[2 * k]!, inverse ? -tw[2 * k + 1]! : tw[2 * k + 1]!]
  const w0 = twiddle(0)
  let rest = n, m = 1
  while (rest > 1 && rest % 2 === 0) {
    rest /= 2
    const w1 = twiddle(n / 2)
    for (let g = 0; g < n / 2; g++) {
      const j = g & (m - 1), at = 2 * g - j
      const a = cmul(line[at]!, w0), b = cmul(line[at + m]!, twiddle(j * rest))
      line[at] = csum(a, cmul(b, w0))
      line[at + m] = csum(a, cmul(b, w1))
    }
    m *= 2
  }
  while (rest > 1 && rest % 3 === 0) {
    rest /= 3
    const w1 = twiddle(n / 3), w2 = twiddle(2 * (n / 3))
    for (let g = 0; g < n / 3; g++) {
      const j = g % m, at = 3 * g - 2 * j
      const a = cmul(line[at]!, w0), b = cmul(line[at + m]!, twiddle(j * rest)), c = cmul(line[at + 2 * m]!, twiddle(2 * j * rest))
      line[at] = sum3(a, cmul(b, w0), cmul(c, w0))
      line[at + m] = sum3(a, cmul(b, w1), cmul(c, w2))
      line[at + 2 * m] = sum3(a, cmul(b, w2), cmul(c, w1))
    }
    m *= 3
  }
  while (rest > 1) {
    rest /= 5
    const w1 = twiddle(n / 5), w2 = twiddle(2 * (n / 5)), w3 = twiddle(3 * (n / 5)), w4 = twiddle(4 * (n / 5))
    for (let g = 0; g < n / 5; g++) {
      const j = g % m, at = 5 * g - 4 * j
      const a = cmul(line[at]!, w0), b = cmul(line[at + m]!, twiddle(j * rest)), c = cmul(line[at + 2 * m]!, twiddle(2 * j * rest))
      const d = cmul(line[at + 3 * m]!, twiddle(3 * j * rest)), e = cmul(line[at + 4 * m]!, twiddle(4 * j * rest))
      line[at] = sum5(a, cmul(b, w0), cmul(c, w0), cmul(d, w0), cmul(e, w0))
      line[at + m] = sum5(a, cmul(b, w1), cmul(c, w2), cmul(d, w3), cmul(e, w4))
      line[at + 2 * m] = sum5(a, cmul(b, w2), cmul(c, w4), cmul(d, w1), cmul(e, w3))
      line[at + 3 * m] = sum5(a, cmul(b, w3), cmul(c, w1), cmul(d, w4), cmul(e, w2))
      line[at + 4 * m] = sum5(a, cmul(b, w4), cmul(c, w3), cmul(d, w2), cmul(e, w1))
    }
    m *= 5
  }
  return line
}

/** a window of the batch, as fft.wgsl's Item */
export type Item = { map: number, r0: number, c0: number, mean: number, a: number, b: number, out: number }
/** the tables of a length: the permutation, the twiddles (2 floats a point) and the Hann window */
export type Tables = { perm: Uint32Array, tw: Float32Array, hann: Float32Array }
export type Batch = { h: number, w: number, mapW: number }

/** windowMeans: each row added in order, the rows in order, divOdd by h w; written at `means[it.mean]` */
export const windowMeans = (maps: Float32Array, items: Item[], b: Batch, means: Float32Array) => {
  for (const it of items) {
    let s = 0
    for (let y = 0; y < b.h; y++) {
      const row = it.map + (it.r0 + y) * b.mapW + it.c0
      let r = 0
      for (let x = 0; x < b.w; x++) r = padd(r, maps[row + x]!)
      s = padd(s, r)
    }
    means[it.mean] = P.divOdd(s, b.h * b.w)
  }
}

/** rowsForward: every row of every window, (a - mean) (hann_h[y] hann_w[x]), transformed; bins 0 .. w/2 into spec */
export const rowsForward = (maps: Float32Array, means: Float32Array, items: Item[], b: Batch, rows: Tables, cols: Tables, spec: Float32Array) => {
  const bins = b.w / 2 + 1
  for (const it of items) {
    const mean = means[it.mean]!
    for (let y = 0; y < b.h; y++) {
      const hy = cols.hann[y]!
      const row = it.map + (it.r0 + y) * b.mapW + it.c0
      const line: C[] = Array.from({ length: b.w }, (_, i) => {
        const x = rows.perm[i]!
        return [pmul(padd(maps[row + x]!, -mean), pmul(hy, rows.hann[x]!)), 0]
      })
      transform(line, rows.tw, false)
      for (let i = 0; i < bins; i++) {
        spec[2 * ((it.out * b.h + y) * bins + i)] = line[i]![0]
        spec[2 * ((it.out * b.h + y) * bins + i) + 1] = line[i]![1]
      }
    }
  }
}

/** cols: every column of every window's spectrum in place (forward) */
export const cols = (items: Item[], b: Batch, t: Tables, spec: Float32Array, inverse = false) => {
  const bins = b.w / 2 + 1
  for (const it of items) {
    for (let x = 0; x < bins; x++) {
      const at = (y: number) => 2 * ((it.out * b.h + y) * bins + x)
      const line: C[] = Array.from({ length: b.h }, (_, i) => [spec[at(t.perm[i]!)]!, spec[at(t.perm[i]!) + 1]!])
      transform(line, t.tw, inverse)
      for (let i = 0; i < b.h; i++) { spec[at(i)] = line[i]![0]; spec[at(i) + 1] = line[i]![1] }
    }
  }
}

/** crossCols: c = fb conj(fa), |c| by pinSqrt plus tiny, 1 / |c| by divCR, c times it; the column's inverse into `out` */
export const crossCols = (items: Item[], b: Batch, t: Tables, specA: Float32Array, specB: Float32Array, out: Float32Array, tiny: number) => {
  const bins = b.w / 2 + 1
  for (const it of items) {
    for (let x = 0; x < bins; x++) {
      const line: C[] = Array.from({ length: b.h }, (_, i) => {
        const y = t.perm[i]!
        const ia = 2 * ((it.a * b.h + y) * bins + x), ib = 2 * ((it.b * b.h + y) * bins + x)
        const c = cmul([specB[ib]!, specB[ib + 1]!], [specA[ia]!, -specA[ia + 1]!])
        const mag = padd(P.pinSqrt(padd(pmul(c[0], c[0]), pmul(c[1], c[1]))), tiny)
        const inv = P.divCR(1, mag)
        return [pmul(c[0], inv), pmul(c[1], inv)]
      })
      transform(line, t.tw, true)
      for (let i = 0; i < b.h; i++) {
        out[2 * ((it.out * b.h + i) * bins + x)] = line[i]![0]
        out[2 * ((it.out * b.h + i) * bins + x) + 1] = line[i]![1]
      }
    }
  }
}

/** rowsInverse: bins w/2 + 1 .. w - 1 the conjugates of w/2 - 1 .. 1, the inverse, the real part times `scale` */
export const rowsInverse = (items: Item[], b: Batch, t: Tables, spec: Float32Array, surface: Float32Array, scale: number) => {
  const bins = b.w / 2 + 1
  for (const it of items) {
    for (let y = 0; y < b.h; y++) {
      const base = (it.out * b.h + y) * bins
      const line: C[] = Array.from({ length: b.w }, (_, i) => {
        const k = t.perm[i]!
        return k < bins ? [spec[2 * (base + k)]!, spec[2 * (base + k) + 1]!] : [spec[2 * (base + b.w - k)]!, -spec[2 * (base + b.w - k) + 1]!]
      })
      transform(line, t.tw, true)
      for (let i = 0; i < b.w; i++) surface[(it.out * b.h + y) * b.w + i] = pmul(line[i]![0], scale)
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// peaks.wgsl

export type PeakSizes = { h: number, w: number, count: number, tiny: number, halfW: number, halfH: number, thirdW: number, thirdH: number }
export const TILE = 2048
const MOST = 4
const better = (v: number, i: number, u: number, j: number) => v > u || (v === u && i < j)

/** the best `count` of a list of (height, index) by peaks.wgsl's `better` (a strict order: its result does not depend
 * on the order of the inserts or of the reduction), padded with (-3e38, 0xffffffff) */
const topOf = (list: [number, number][], count: number): [number, number][] => {
  const out = list.slice().sort((p, q) => (better(p[0], p[1], q[0], q[1]) ? -1 : better(q[0], q[1], p[0], p[1]) ? 1 : 0)).slice(0, count)
  while (out.length < count) out.push([Math.fround(-3.0e38), 0xffffffff])
  return out
}

/** tiles: every point a top when no point of the 5 x 5 around it (wrapped) is higher (with count 1, every point over
 * -1), else -1; each tile's best `count`; `best` as (height bits, index), MOST a tile */
export const tiles = (surface: Float32Array, base: number, s: PeakSizes, item: number, best: Uint32Array) => {
  const size = s.h * s.w, n = Math.ceil(size / TILE)
  const at = (y: number, x: number) => surface[base + (y < 0 ? y + s.h : y >= s.h ? y - s.h : y) * s.w + (x < 0 ? x + s.w : x >= s.w ? x - s.w : x)]!
  for (let t = 0; t < n; t++) {
    const list: [number, number][] = []
    for (let p = t * TILE; p < Math.min((t + 1) * TILE, size); p++) {
      const v = surface[base + p]!
      let top = true
      if (s.count !== 1 || v <= -1) {
        const y = Math.floor(p / s.w), x = p % s.w
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) if (at(y + dy, x + dx) > v) top = false
      }
      list.push([top ? v : -1, p])
    }
    topOf(list, s.count).forEach(([v, i], r) => {
      best[2 * ((item * n + t) * MOST + r)] = P.bitsOf(v)
      best[2 * ((item * n + t) * MOST + r) + 1] = i
    })
  }
}

/** vertex: the parabola's vertex, divCR, clipped to [-0.5, 0.5] */
export const vertex = (lo: number, mid: number, hi: number, tiny: number) => {
  const d = padd(padd(lo, -pmul(2, mid)), hi)
  return Math.min(Math.max(P.divCR(padd(lo, -hi), Math.min(pmul(2, d), tiny)), -0.5), 0.5)
}

/** merge: the best `count` of the item's tiles, then each one's vertex along each axis, the shift folded, its height -1
 * past a third; `slots` (dx, dy, height, 0) at `slot` */
export const merge = (surface: Float32Array, base: number, s: PeakSizes, item: number, best: Uint32Array, slots: Float32Array, slot: number) => {
  const n = Math.ceil(s.h * s.w / TILE)
  const list: [number, number][] = []
  for (let t = 0; t < n; t++) for (let r = 0; r < s.count; r++) list.push([P.ofBits(best[2 * ((item * n + t) * MOST + r)]!), best[2 * ((item * n + t) * MOST + r) + 1]!])
  const at = (y: number, x: number) => surface[base + (y < 0 ? y + s.h : y >= s.h ? y - s.h : y) * s.w + (x < 0 ? x + s.w : x >= s.w ? x - s.w : x)]!
  const w = P.wholeP(s.w), h = P.wholeP(s.h)
  topOf(list, s.count).forEach(([height, i], r) => {
    const ys = Math.floor(i / s.w), xs = i % s.w
    const centre = at(ys, xs)
    const vx = vertex(at(ys, xs - 1), centre, at(ys, xs + 1), s.tiny)
    const vy = vertex(at(ys - 1, xs), centre, at(ys + 1, xs), s.tiny)
    let tx = padd(padd(P.wholeP(xs), vx), s.halfW)
    if (tx >= w) tx = padd(tx, -w)
    let ty = padd(padd(P.wholeP(ys), vy), s.halfH)
    if (ty >= h) ty = padd(ty, -h)
    const dx = padd(tx, -s.halfW), dy = padd(ty, -s.halfH)
    const far = Math.abs(dx) > s.thirdW || Math.abs(dy) > s.thirdH
    slots.set([dx, dy, far ? -1 : height, 0], 4 * (slot + r))
  })
}

// ---------------------------------------------------------------------------------------------------------------
// maps.wgsl

const half16 = new DataView(new ArrayBuffer(2))
/** a half precision word's value (exact in f32) */
export const halfValue = (bits: number) => { half16.setUint16(0, bits); return half16.getFloat16(0) }

/** halveFrame: a W x H frame of half precision luma, two a word, to (W/2) x (H/2): (((a + b) + c) + d) times 1/4 */
export const halveFrame = (frame: Uint32Array, W: number, H: number) => {
  const f = (x: number, y: number) => { const i = y * W + x; return halfValue((frame[i >>> 1]! >>> (16 * (i & 1))) & 0xffff) }
  const out = new Float32Array((W / 2) * (H / 2))
  for (let y = 0; y < H / 2; y++) {
    for (let x = 0; x < W / 2; x++) {
      const s = padd(padd(padd(f(2 * x, 2 * y), f(2 * x + 1, 2 * y)), f(2 * x, 2 * y + 1)), f(2 * x + 1, 2 * y + 1))
      out[y * (W / 2) + x] = pmul(s, 0.25)
    }
  }
  return out
}

/** halveMap: (2 w) x (2 h) to w x h, as halveFrame */
export const halveMap = (src: Float32Array, w: number, h: number) => {
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = 2 * y * 2 * w + 2 * x
      out[y * w + x] = pmul(padd(padd(padd(src[i]!, src[i + 1]!), src[i + 2 * w]!), src[i + 2 * w + 1]!), 0.25)
    }
  }
  return out
}

/** highpass: the point less the mean of the 9 x 9 window clipped to the map (added in raster order, divOdd) */
export const highpass = (src: Float32Array, w: number, h: number) => {
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const r0 = Math.max(y - 4, 0), r1 = Math.min(y + 4, h - 1), c0 = Math.max(x - 4, 0), c1 = Math.min(x + 4, w - 1)
      let s = 0
      for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) s = padd(s, src[r * w + c]!)
      out[y * w + x] = padd(src[y * w + x]!, -P.divOdd(s, (r1 - r0 + 1) * (c1 - c0 + 1)))
    }
  }
  return out
}

/** means: the 3 x 3 mean of a frame around every pixel over the pixels inside (raster order, divOdd) */
export const means3 = (frame: Uint32Array, W: number, H: number) => {
  const f = (x: number, y: number) => { const i = y * W + x; return halfValue((frame[i >>> 1]! >>> (16 * (i & 1))) & 0xffff) }
  const out = new Float32Array(W * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const r0 = Math.max(y - 1, 0), r1 = Math.min(y + 1, H - 1), c0 = Math.max(x - 1, 0), c1 = Math.min(x + 1, W - 1)
      let s = 0
      for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) s = padd(s, f(c, r))
      out[y * W + x] = P.divOdd(s, (r1 - r0 + 1) * (c1 - c0 + 1))
    }
  }
  return out
}

/** bilinear: a product, then three fmaExact, as grid_sample accumulates */
export const bilinear = (src: Float32Array, w: number, h: number, ix: number, iy: number) => {
  const fx = Math.floor(ix), fy = Math.floor(iy)
  const x0 = fx, y0 = fy, x1 = Math.min(x0 + 1, w - 1), y1 = Math.min(y0 + 1, h - 1)
  const ex = padd(fx, 1), ey = padd(fy, 1)
  const west = padd(ex, -ix), east = padd(ix, -fx), north = padd(ey, -iy), south = padd(iy, -fy)
  let acc = pmul(src[y0 * w + x0]!, pmul(west, north))
  acc = P.fmaExact(src[y0 * w + x1]!, pmul(east, north), acc)
  acc = P.fmaExact(src[y1 * w + x0]!, pmul(west, south), acc)
  return P.fmaExact(src[y1 * w + x1]!, pmul(east, south), acc)
}

/** zoomed: map j of the scale search, read at (places[j w + x], places[count w + j h + y]) */
export const zoomed = (src: Float32Array, w: number, h: number, places: Float32Array, count: number, j: number) => {
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = bilinear(src, w, h, places[j * w + x]!, places[count * w + j * h + y]!)
  return out
}

// ---------------------------------------------------------------------------------------------------------------
// the luma makers

/** luma32.wgsl, RGBA bytes: (r u[R] + g u[G]) + b u[B], each product rounded alone, times the gain */
export const lumaBytes = (p: number, row: Float32Array, unit: Float32Array) =>
  pmul(row[3]!, padd(padd(pmul(row[0]!, unit[p & 0xff]!), pmul(row[1]!, unit[(p >>> 8) & 0xff]!)), pmul(row[2]!, unit[(p >>> 16) & 0xff]!)))

/** i420.wgsl's colour in integers (chroma, pixel): the (rg, ba) words of pixels i and i + 1 of row y, 8 bit planes */
export const i420Pair = (planes: Uint8Array, W: number, H: number, x2: number, y: number): [number, number, number, number] => {
  const sample = (i: number) => planes[i]!
  const uv = (x: number, row: number) => {
    const i = W * H + Math.min(Math.max(row, 0), H / 2 - 1) * (W / 2) + x
    return [sample(i), sample(i + W * H / 4)] as const
  }
  const row = Math.floor(y / 2), step = (y & 1) !== 0 ? 1 : -1
  const a = uv(x2, row - step), b = uv(x2, row), c = uv(x2, row + step), d = uv(x2, row + 2 * step)
  const sum = [0, 1].map((k) => {
    if (y === 0) return 4432 * b[k]! - 336 * a[k]!
    if (y === 2) return -336 * a[k]! + 3473 * b[k]! + 959 * c[k]!
    return -346 * a[k]! + 3572 * b[k]! + 985 * c[k]! - 115 * d[k]!
  }).map((s) => (s >> 3) - 65536)
  const colour = [14686 * sum[1]!, -1747 * sum[0]! - 4366 * sum[1]!, 17305 * sum[0]!]
  const pixel = (i: number) => {
    const yy = (sample(i) - 128) * (9539 * 512)
    const c = colour.map((v) => Math.min(Math.max(((yy + v) >> 14) + 33387, 0), 65535))
    return [(c[0]! | (c[1]! << 16)) >>> 0, (c[2]! | 0xffff0000) >>> 0] as const
  }
  const i = y * W + 2 * x2
  return [...pixel(i), ...pixel(i + 1)] as [number, number, number, number]
}

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 4) normal.wgsl and align.wgsl

/** normal.wgsl's NormalSums of one lane: 5 vec4, 20 words in row order */
export const addTranslation = (s: Float32Array, x: number, y: number, w: number, r: number) => {
  const a = pmul(x, w), b = pmul(y, w)
  const add = (k: number, v: number) => { s[k] = padd(s[k]!, v) }
  ;[pmul(a, x), pmul(a, y), pmul(a, 1), pmul(b, y)].forEach((v, k) => add(k, v))
  ;[b, w, 0, 0].forEach((v, k) => add(4 + k, v))
  add(15, pmul(a, r))
  ;[pmul(b, r), pmul(w, r), pmul(0, r), pmul(0, r)].forEach((v, k) => add(16 + k, v))
}
export const addSimilarity = (s: Float32Array, x: number, y: number, u: number, v: number, w: number, r: number) => {
  const scale = padd(pmul(x, u), pmul(y, v)), rotation = padd(pmul(y, u), -pmul(x, v))
  const a = pmul(x, w), b = pmul(y, w), c = pmul(scale, w), d = pmul(rotation, w)
  const rows = [
    [pmul(a, x), pmul(a, y), pmul(a, scale), pmul(a, rotation)],
    [pmul(a, 1), pmul(b, y), pmul(b, scale), pmul(b, rotation)],
    [pmul(b, 1), pmul(c, scale), pmul(c, rotation), pmul(c, 1)],
    [pmul(d, rotation), pmul(d, 1), pmul(w, 1), pmul(a, r)],
    [pmul(b, r), pmul(c, r), pmul(d, r), pmul(w, r)],
  ]
  rows.forEach((row, i) => row.forEach((p, k) => { s[4 * i + k] = padd(s[4 * i + k]!, p) }))
}
/** writeNormal: the 128 lanes' sums added by the tree (stride 64 down to 1), the first lane's 20 words */
export const writeNormal = (lanes: Float32Array[]) => {
  for (let stride = 64; stride > 0; stride >>= 1) {
    for (let lane = 0; lane < stride; lane++) for (let k = 0; k < 20; k++) lanes[lane]![k] = padd(lanes[lane]![k]!, lanes[lane + stride]![k]!)
  }
  return lanes[0]!
}

/** align.wgsl's Call, as the host writes it (src/seeds/align.ts callData): f32 values */
export type AlignCall = { w: number, h: number, model: number, every: number, weighted: boolean, blocks: number, s: number, cx: number, cy: number,
  invS: number, damp: number, tiny: number }
/** the inputs of a call: the levels A and B (w x h), and for a weighted call the chosen points, their bits by list index
 * (`marks`) and the list's length */
export type AlignMaps = { la: Float32Array, lb: Float32Array, points?: Uint32Array, marks?: Uint32Array, length?: number }

/** stack: B, its central differences halved (0 on the first and last column and row), at a pixel clipped to the map */
const stackAt = (lb: Float32Array, w: number, h: number, x: number, y: number): [number, number, number] => {
  const cx = Math.min(Math.max(x, 0), w - 1), cy = Math.min(Math.max(y, 0), h - 1)
  const v = lb[cy * w + cx]!
  const dx = cx > 0 && cx < w - 1 ? pmul(padd(lb[cy * w + cx + 1]!, -lb[cy * w + cx - 1]!), 0.5) : 0
  const dy = cy > 0 && cy < h - 1 ? pmul(padd(lb[(cy + 1) * w + cx]!, -lb[(cy - 1) * w + cx]!), 0.5) : 0
  return [v, dx, dy]
}
/** a planted fault of the model alone (tests/kernel-model.test.ts): 'fused-weight' fuses the far weight's second product
 * and sum, as a compiler that fuses would; 'back-upper' reads the back substitution's L^T from the scaled matrix's upper
 * triangle (right only on a diagonal system); never set elsewhere */
export const modelPlant = { name: '' }
/** torch's cubic weights (A = -0.75), each product and sum rounded alone */
const cubicFar = (x: number) => {
  const inner = padd(pmul(-0.75, x), 3.75)
  return padd(pmul(modelPlant.name === 'fused-weight' ? P.fmaRef(inner, x, -6) : padd(pmul(inner, x), -6), x), 3)
}
const cubicNear = (x: number) => padd(pmul(pmul(padd(pmul(1.25, x), -2.25), x), x), 1)
export const cubicWeights = (t: number) => [cubicFar(padd(t, 1)), cubicNear(t), cubicNear(padd(1, -t)), cubicFar(padd(2, -t))]
const mul3 = (a: number[], w: number) => a.map((x) => pmul(x, w))
const add3 = (a: number[], b: number[]) => a.map((x, i) => padd(x, b[i]!))
/** bicubic: the three channels at (sx, sy), four rows by the x weights, then the column by the y weights */
export const bicubicAt = (lb: Float32Array, w: number, h: number, sx: number, sy: number) => {
  const x0 = Math.floor(sx), y0 = Math.floor(sy)
  const wx = cubicWeights(padd(sx, -x0)), wy = cubicWeights(padd(sy, -y0))
  const s = (x: number, y: number) => stackAt(lb, w, h, x, y)
  const rows = [0, 1, 2, 3].map((r) => add3(add3(add3(mul3(s(x0 - 1, y0 - 1 + r), wx[0]!), mul3(s(x0, y0 - 1 + r), wx[1]!)),
    mul3(s(x0 + 1, y0 - 1 + r), wx[2]!)), mul3(s(x0 + 2, y0 - 1 + r), wx[3]!)))
  return add3(add3(add3(mul3(rows[0]!, wy[0]!), mul3(rows[1]!, wy[1]!)), mul3(rows[2]!, wy[2]!)), mul3(rows[3]!, wy[3]!))
}

/** a job at step `it` as align.wgsl's current(): the offset 0 at the first step */
const currentJob = (jobs: Float32Array, j: number, it: number) => {
  const job = jobs.slice(8 * j, 8 * j + 8)
  if (it === 0) job[6] = 0
  return job
}

/** align.wgsl sums: the partial sums of blocks first .. first + count - 1 of every job, into `partial` (20 a job and block) */
export const alignSums = (c: AlignCall, m: AlignMaps, jobs: Float32Array, count: number, inv: number, it: number, first: number, blocks: number,
  partial: Float32Array) => {
  const n = c.every > 0 ? Math.floor((c.w * c.h + c.every - 1) / c.every) : m.length!
  for (let j = 0; j < count; j++) {
    const job = currentJob(jobs, j, it)
    for (let wx = 0; wx < blocks; wx++) {
      const lanes = Array.from({ length: 128 }, () => new Float32Array(20))
      for (let li = 0; li < 128; li++) {
        const mine = lanes[li]!
        for (let e = 0; e < 8; e++) {
          const i = ((wx + first) * 128 + li) * 8 + e
          if (i >= n) break
          let p = i * c.every
          if (c.weighted) {
            if (((m.marks![i]! >>> job[7]!) & 1) === 0) continue
            p = m.points![i]!
          }
          const x = P.wholeP(p % c.w), y = P.wholeP(Math.floor(p / c.w))
          const u = pmul(padd(x, -c.cx), c.invS), v = pmul(padd(y, -c.cy), c.invS)
          const up = padd(padd(pmul(job[0]!, u), pmul(job[1]!, v)), job[2]!)
          const vp = padd(padd(pmul(job[3]!, u), pmul(job[4]!, v)), job[5]!)
          const sx = padd(pmul(c.s, up), c.cx), sy = padd(pmul(c.s, vp), c.cy)
          const valid = sx >= 0 && sx <= c.w - 1 && sy >= 0 && sy <= c.h - 1
          const b = bicubicAt(m.lb, c.w, c.h, sx, sy)
          const r = padd(padd(b[0]!, job[6]!), -m.la[p]!)
          const q = pmul(r, inv)
          const g = padd(1, pmul(q, q))
          const wt = P.divCR(valid ? 1 : 0, pmul(g, g))
          if (c.model === 1) addSimilarity(mine, b[1]!, b[2]!, up, vp, wt, r)
          else addTranslation(mine, b[1]!, b[2]!, wt, r)
        }
      }
      partial.set(writeNormal(lanes), (j * c.blocks + wx + first) * 20)
    }
  }
}

/** align.wgsl solve: each job's blocks added in order, the damping, the Cholesky solve, the update (in place) */
export const alignSolve = (c: AlignCall, jobs: Float32Array, count: number, it: number, partial: Float32Array) => {
  const tiny30 = Math.fround(1e-30)
  for (let j = 0; j < count; j++) {
    const t = Array.from({ length: 20 }, (_, k) => {
      let s = 0
      for (let b = 0; b < c.blocks; b++) s = padd(s, partial[(j * c.blocks + b) * 20 + k]!)
      return s
    })
    const m = c.model === 1 ? 5 : 3
    const hs = Array.from({ length: 5 }, () => Array.from({ length: 5 }, () => 0))
    let k = 0
    for (let a = 0; a < m; a++) for (let cc = a; cc < m; cc++) { hs[a]![cc] = t[k]!; hs[cc]![a] = t[k]!; k++ }
    let mean = 0
    for (let a = 0; a < m; a++) mean = padd(mean, hs[a]![a]!)
    mean = P.divOdd(mean, m)
    const add = padd(pmul(c.damp, mean), c.tiny)
    const d = Array.from({ length: 5 }, () => 0), g = Array.from({ length: 5 }, () => 0)
    for (let a = 0; a < m; a++) {
      hs[a]![a] = padd(hs[a]![a]!, add)
      d[a] = P.divCR(1, P.pinSqrt(hs[a]![a]!))
      g[a] = pmul(t[15 + a]!, d[a]!)
    }
    for (let a = 0; a < m; a++) for (let cc = 0; cc < m; cc++) hs[a]![cc] = pmul(pmul(hs[a]![cc]!, d[a]!), d[cc]!)
    for (let cc = 0; cc < m; cc++) {
      let s = hs[cc]![cc]!
      for (let e = 0; e < cc; e++) s = padd(s, -pmul(hs[cc]![e]!, hs[cc]![e]!))
      const l = P.pinSqrt(Math.max(s, tiny30))
      hs[cc]![cc] = l
      for (let a = cc + 1; a < m; a++) {
        let v = hs[a]![cc]!
        for (let e = 0; e < cc; e++) v = padd(v, -pmul(hs[a]![e]!, hs[cc]![e]!))
        hs[a]![cc] = P.divCR(v, l)
      }
    }
    const y = Array.from({ length: 5 }, () => 0)
    for (let a = 0; a < m; a++) {
      let v = g[a]!
      for (let e = 0; e < a; e++) v = padd(v, -pmul(hs[a]![e]!, y[e]!))
      y[a] = P.divCR(v, hs[a]![a]!)
    }
    const step = Array.from({ length: 5 }, () => 0)
    for (let ai = 0; ai < m; ai++) {
      const a = m - 1 - ai
      let v = y[a]!
      for (let e = a + 1; e < m; e++) v = padd(v, -pmul(modelPlant.name === 'back-upper' ? hs[a]![e]! : hs[e]![a]!, step[e]!))
      step[a] = P.divCR(v, hs[a]![a]!)
    }
    for (let a = 0; a < m; a++) step[a] = -pmul(step[a]!, d[a]!)
    const job = currentJob(jobs, j, it)
    const q0 = pmul(step[0]!, c.invS), q1 = pmul(step[1]!, c.invS)
    if (c.model === 1) {
      const e = padd(1, pmul(step[2]!, c.invS)), r = pmul(step[3]!, c.invS)
      const [a, b, tx, cc, dd, ty] = [job[0]!, job[1]!, job[2]!, job[3]!, job[4]!, job[5]!]
      job.set([padd(pmul(e, a), -pmul(r, cc)), padd(pmul(e, b), -pmul(r, dd)), padd(padd(pmul(e, tx), -pmul(r, ty)), q0), padd(pmul(r, a), pmul(e, cc)),
        padd(pmul(r, b), pmul(e, dd)), padd(padd(pmul(r, tx), pmul(e, ty)), q1), padd(job[6]!, step[4]!)])
    } else {
      job[2] = padd(job[2]!, q0)
      job[5] = padd(job[5]!, q1)
      job[6] = padd(job[6]!, step[2]!)
    }
    jobs.set(job, 8 * j)
  }
}

/** align.wgsl load: each chosen point's bits (the 3 x 3 around it in the pixel mask, clipped), each job from its candidate
 * (`which`: the index, from bit 16 the job's bit), its offset 0 */
export const alignLoad = (w: number, h: number, points: Uint32Array, length: number, mask: Uint32Array, cands: Float32Array, which: Uint32Array) => {
  const marks = new Uint32Array(length)
  for (let g = 0; g < length; g++) {
    const p = points[g]!, x = p % w, y = Math.floor(p / w)
    let bits = 0
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const px = x + dx, py = y + dy
      if (px >= 0 && px < w && py >= 0 && py < h) bits |= mask[py * w + px]!
    }
    marks[g] = bits >>> 0
  }
  const jobs = new Float32Array(8 * which.length)
  which.forEach((wh, g) => {
    const k = wh & 0xffff
    jobs.set([...cands.subarray(8 * k, 8 * k + 4), cands[8 * k + 4]!, cands[8 * k + 5]!, 0, P.wholeP(wh >>> 16)], 8 * g)
  })
  return { marks, jobs }
}

/** align.wgsl store: each job back into its candidate, the candidate's last two words kept */
export const alignStore = (jobs: Float32Array, cands: Float32Array, which: Uint32Array) => {
  which.forEach((wh, g) => {
    const k = wh & 0xffff
    cands.set(jobs.subarray(8 * g, 8 * g + 4), 8 * k)
    cands.set([jobs[8 * g + 4]!, jobs[8 * g + 5]!], 8 * k + 4)
  })
}
