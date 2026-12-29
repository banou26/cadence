/** (pin1, step 3) The host model of the pinned kernels, operation by operation, from the exact model of the pinned
 * functions (harness/pinned-model.ts): src/wgsl/fft.wgsl (the transform's passes, crossCols, windowMeans), peaks.wgsl (tiles
 * and merge), maps.wgsl (halveFrame, halveMap, highpass, means, zoomed), and the luma makers' luma16P (luma32.wgsl,
 * i420.wgsl, small.wgsl's lumaHalf). Each function is written in the order its kernel computes, every f32 + - * as the
 * kernel's named call, so that a card whose words equal these equals every other such card. tests/kernels.gpu.test.ts
 * holds the cards to it (harness/kernels.ts); tests/kernel-model.test.ts holds the model to the mathematics. */

import * as P from './pinned-model.ts'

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
 * (cos, -sin) of length n, conjugated for the inverse. A product by twiddle 0, exactly 1, is left out as in the shader:
 * it would only turn a -0 into +0. */
export const transform = (line: C[], tw: Float32Array, inverse: boolean) => {
  const n = line.length
  const twiddle = (k: number): C => [tw[2 * k]!, inverse ? -tw[2 * k + 1]! : tw[2 * k + 1]!]
  let rest = n, m = 1
  while (rest > 1 && rest % 2 === 0) {
    rest /= 2
    const w1 = twiddle(n / 2)
    for (let g = 0; g < n / 2; g++) {
      const j = g & (m - 1), at = 2 * g - j
      const a = line[at]!, b = m === 1 ? line[at + m]! : cmul(line[at + m]!, twiddle(j * rest))
      line[at] = csum(a, b)
      line[at + m] = csum(a, cmul(b, w1))
    }
    m *= 2
  }
  while (rest > 1 && rest % 3 === 0) {
    rest /= 3
    const w1 = twiddle(n / 3), w2 = twiddle(2 * (n / 3))
    for (let g = 0; g < n / 3; g++) {
      const j = g % m, at = 3 * g - 2 * j
      const a = line[at]!, b = cmul(line[at + m]!, twiddle(j * rest)), c = cmul(line[at + 2 * m]!, twiddle(2 * j * rest))
      line[at] = sum3(a, b, c)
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
      const a = line[at]!, b = cmul(line[at + m]!, twiddle(j * rest)), c = cmul(line[at + 2 * m]!, twiddle(2 * j * rest))
      const d = cmul(line[at + 3 * m]!, twiddle(3 * j * rest)), e = cmul(line[at + 4 * m]!, twiddle(4 * j * rest))
      line[at] = sum5(a, b, c, d, e)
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

/** the bins a spectrum holds of each row: 0 .. w/2 and the one that fills the last pair */
export const binsOf = (w: number) => 2 * Math.ceil((w / 2 + 1) / 2)
/** where slot s keeps bin x of row y (2 floats a bin): a window's spectrum pair of bins after pair, a cross power's row
 * after row */
const byPairs = (b: Batch, s: number, y: number, x: number) => 2 * ((s * binsOf(b.w) + (x & ~1)) * b.h + 2 * y + (x & 1))
const byRows = (b: Batch, s: number, y: number, x: number) => 2 * ((s * b.h + y) * binsOf(b.w) + x)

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

/** rowsForward: every row of every window, (a - mean) (hann_h[y] hann_w[x]), transformed; its bins into spec */
export const rowsForward = (maps: Float32Array, means: Float32Array, items: Item[], b: Batch, rows: Tables, cols: Tables, spec: Float32Array) => {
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
      for (let i = 0; i < binsOf(b.w); i++) spec.set(line[i]!, byPairs(b, it.out, y, i))
    }
  }
}

/** cols: every column of every window's spectrum in place (forward) */
export const cols = (items: Item[], b: Batch, t: Tables, spec: Float32Array, inverse = false) => {
  for (const it of items) {
    for (let x = 0; x < binsOf(b.w); x++) {
      const line: C[] = Array.from(t.perm, (y) => [spec[byPairs(b, it.out, y, x)]!, spec[byPairs(b, it.out, y, x) + 1]!])
      transform(line, t.tw, inverse).forEach((c, y) => spec.set(c, byPairs(b, it.out, y, x)))
    }
  }
}

/** crossCols: c = fb conj(fa), |c| by pinSqrt plus tiny, 1 / |c| by divCR, c times it; the column's inverse into `out` */
export const crossCols = (items: Item[], b: Batch, t: Tables, specA: Float32Array, specB: Float32Array, out: Float32Array, tiny: number) => {
  for (const it of items) {
    for (let x = 0; x < binsOf(b.w); x++) {
      const line: C[] = Array.from(t.perm, (y) => {
        const ia = byPairs(b, it.a, y, x), ib = byPairs(b, it.b, y, x)
        const c = cmul([specB[ib]!, specB[ib + 1]!], [specA[ia]!, -specA[ia + 1]!])
        const mag = padd(P.pinSqrt(padd(pmul(c[0], c[0]), pmul(c[1], c[1]))), tiny)
        const inv = P.divCR(1, mag)
        return [pmul(c[0], inv), pmul(c[1], inv)]
      })
      transform(line, t.tw, true).forEach((c, y) => out.set(c, byRows(b, it.out, y, x)))
    }
  }
}

/** rowsInverse: bins w/2 + 1 .. w - 1 the conjugates of w/2 - 1 .. 1, the inverse, the real part times `scale` */
export const rowsInverse = (items: Item[], b: Batch, t: Tables, spec: Float32Array, surface: Float32Array, scale: number) => {
  for (const it of items) {
    for (let y = 0; y < b.h; y++) {
      const line: C[] = Array.from(t.perm, (k) => {
        const mirrored = k > b.w / 2
        const at = byRows(b, it.out, y, mirrored ? b.w - k : k)
        return [spec[at]!, mirrored ? -spec[at + 1]! : spec[at + 1]!]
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

/** bilinear: a product, then three fused steps (the fused value, the model's fmaExact: maps.wgsl's fmaP gives it on a
 * card whose fma is a true fma), as grid_sample accumulates */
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

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 5) pairs.wgsl, identity.wgsl and interval.wgsl

/** a frame of half precision luma, two pixels a word, w x h: pixel (x, y)'s value and bits */
const halfBitsAt = (f: Uint32Array, w: number, x: number, y: number) => { const i = y * w + x; return (f[i >>> 1]! >>> (16 * (i & 1))) & 0xffff }
const lumaAt = (f: Uint32Array, w: number, x: number, y: number) => halfValue(halfBitsAt(f, w, x, y))
const PW = 960, PH = 540, CW = 240, CELLS = 32400
/** 1 / 960 as pairs.wgsl writes it: the bits of Math.fround(1 / 960) */
export const INV960 = P.ofBits(0x3a888889)

/** prepRange and prepAround: every pixel's 3 x 3 range of the frame as half bits (lo | hi << 16), and with `mean` its
 * 3 x 3 mean (the pixels inside added in raster order, divOdd by their count) after the w h range words */
export const prepare = (fb: Uint32Array, w: number, h: number, mean: boolean) => {
  const out = new Uint32Array((mean ? 2 : 1) * w * h)
  const means = new Float32Array(out.buffer, 4 * w * h, mean ? w * h : 0)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let lo = 0x7bff, hi = 0, s = 0
      const r0 = Math.max(y - 1, 0), r1 = Math.min(y + 1, h - 1), c0 = Math.max(x - 1, 0), c1 = Math.min(x + 1, w - 1)
      for (let r = r0; r <= r1; r++) {
        for (let c = c0; c <= c1; c++) {
          const b = halfBitsAt(fb, w, c, r)
          lo = Math.min(lo, b)
          hi = Math.max(hi, b)
          s = padd(s, halfValue(b))
        }
      }
      out[y * w + x] = (lo | (hi << 16)) >>> 0
      if (mean) means[y * w + x] = P.divOdd(s, (r1 - r0 + 1) * (c1 - c0 + 1))
    }
  }
  return out
}

/** a candidate as pairs.wgsl reads it: six numbers (a, b, tx, c, d, ty) and the model (0 identity, 1, 2) */
export type PairCand = { six: number[], model: number }
/** what the pairs' kernels read: the frames A and B, the identity's positions, the table of B (ranges, then means), tau's
 * numbers as the Pair uniform holds them, the candidates */
export type PairInputs = { fa: Uint32Array, xs: Float32Array, around: Uint32Array, w: number, h: number, cands: PairCand[],
  t1: number, t2: number, tt: number, inv: number, told: number, four: number, t3: number }

/** placeOf: the identity's positions, x + 960 tx under a translation, the similarity in units of 960 about the centre */
export const placeOf = (p: PairInputs, c: PairCand, x: number, y: number) => {
  if (c.model === 0) return { sx: p.xs[x]!, sy: p.xs[p.w + y]!, valid: true }
  let sx: number, sy: number
  const s = c.six
  if (c.model === 1) {
    sx = padd(P.wholeP(x), pmul(960, s[2]!))
    sy = padd(P.wholeP(y), pmul(960, s[5]!))
  } else {
    const u = pmul(padd(P.wholeP(x), -959.5), INV960), v = pmul(padd(P.wholeP(y), -539.5), INV960)
    const up = padd(padd(pmul(s[0]!, u), pmul(s[1]!, v)), s[2]!), vp = padd(padd(pmul(s[3]!, u), pmul(s[4]!, v)), s[5]!)
    sx = padd(pmul(960, up), 959.5)
    sy = padd(pmul(960, vp), 539.5)
  }
  const right = P.wholeP(p.w - 1), bottom = P.wholeP(p.h - 1)
  const valid = sx >= 0 && sx <= right && sy >= 0 && sy <= bottom
  return { sx: Math.min(Math.max(sx, 0), right), sy: Math.min(Math.max(sy, 0), bottom), valid }
}

/** reading: point (i, j) of the half grid under candidate c, against A's luma a: the residual outside B's range read
 * bilinear (biP, mix4P), the mean read so when `full`, whether the place lies inside */
export const pairReading = (p: PairInputs, c: PairCand, i: number, j: number, a: number, full: boolean) => {
  const pl = placeOf(p, c, 2 * j, 2 * i)
  const b = P.biP(pl.sx, pl.sy, p.w, p.h)
  const at = [b.y0 * p.w + b.x0, b.y0 * p.w + b.x1, b.y1 * p.w + b.x0, b.y1 * p.w + b.x1]
  const lo = at.map((k) => halfValue(p.around[k]! & 0xffff)), hi = at.map((k) => halfValue(p.around[k]! >>> 16))
  const l = P.mix4P(b, lo[0]!, lo[1]!, lo[2]!, lo[3]!), u = P.mix4P(b, hi[0]!, hi[1]!, hi[2]!, hi[3]!)
  const mean = full ? P.mix4P(b, ...at.map((k) => P.ofBits(p.around[p.w * p.h + k]!)) as [number, number, number, number]) : 0
  return { r: padd(Math.max(padd(l, -a), 0), Math.max(padd(a, -u), 0)), mean, valid: pl.valid }
}
const lumaOfA = (p: PairInputs, px: number, py: number) => lumaAt(p.fa, p.w, 2 * px, 2 * py)

/** energies: each alive candidate's Geman-McClure energy of every cell of cell rows [r0, r1), and the count of the
 * points of every pattern of the candidates within tau, inside and of an energy at most twice the cell's least */
export const energies = (p: PairInputs, alive: number[], r0: number, r1: number, energy: Float32Array, table: Uint32Array, proof?: Uint32Array) => {
  const k = alive.length
  for (let cell = r0 * CW; cell < r1 * CW; cell++) {
    const e: number[] = [], bits: number[] = []
    for (let slot = 0; slot < k; slot++) {
      const c = p.cands[alive[slot]!]!
      let s = 0, m = 0
      for (let dy = 0; dy < 4; dy++) {
        for (let dx = 0; dx < 4; dx++) {
          const py = 4 * Math.floor(cell / CW) + dy, px = 4 * (cell % CW) + dx
          const rd = pairReading(p, c, py, px, lumaOfA(p, px, py), false)
          if (rd.r <= p.t1 && rd.valid) m |= 1 << (4 * dy + dx)
          if (proof && rd.valid) {
            proof[py * PW + px]! |= 1 << (13 + slot)
            if (rd.r <= p.t1) proof[py * PW + px]! |= 1 << slot
          }
          if (rd.r > 0) {
            const q = pmul(rd.r, p.inv)
            s = padd(s, P.divCR(pmul(rd.r, rd.r), padd(1, pmul(q, q))))
          }
        }
      }
      e.push(padd(s, p.tt))
      bits.push(m)
      energy[slot * CELLS + cell] = e[slot]!
    }
    const least = Math.min(Math.fround(3e38), ...e)
    for (let slot = 0; slot < k; slot++) if (!(e[slot]! <= pmul(2, least))) bits[slot] = 0
    for (let pt = 0; pt < 16; pt++) {
      let pattern = 0
      for (let slot = 0; slot < k; slot++) pattern |= ((bits[slot]! >>> pt) & 1) << slot
      table[pattern]!++
    }
  }
}

/** decisive: tracks._decisive on the kept candidates (positions in alive) over cell rows [r0, r1): each point's mask of
 * the decisive candidate, each kept candidate's count (`counts`) and, with `cells`, each cell's decisive points */
export const decisive = (p: PairInputs, alive: number[], kept: number[], r0: number, r1: number, energy: Float32Array,
  counts: Uint32Array, mask: Uint32Array, cells?: Uint32Array) => {
  const n = kept.length, allValid = (1 << n) - 1
  let winners = 0
  for (let cy = r0; cy < r1; cy++) {
    for (let cx = 0; cx < CW; cx++) {
      const cellIndex = cy * CW + cx
      const means: number[][] = [], ev: [number, number][] = [], points: number[] = []
      for (let pt = 0; pt < 16; pt++) {
        const i = 4 * cy + Math.floor(pt / 4), j = 4 * cx + pt % 4
        const a = lumaOfA(p, j, i)
        let e = 0, v = 0
        const m: number[] = []
        for (let q = 0; q < n; q++) {
          const rd = pairReading(p, p.cands[alive[kept[q]!]!]!, i, j, a, true)
          m.push(rd.mean)
          if (rd.valid) v |= 1 << q
          if (rd.r <= p.t1 && rd.valid) e |= 1 << q
        }
        let pk = 0
        if (v === allValid && e !== 0 && (e & (e - 1)) === 0) {
          const q = Math.log2(e)
          pk = e
          for (let o = 0; o < n; o++) {
            if (o === q) continue
            if (!(Math.abs(padd(m[q]!, -m[o]!)) > p.t2)) { pk = 0; break }
          }
        }
        means.push(m)
        ev.push([e, v])
        points.push(pk)
      }
      let winner = n
      for (let pt = 0; pt < n; pt++) {
        let hits = 0, ok = true
        for (let q = 0; q < 16; q++) {
          if (points[q] !== 0 || ev[q]![1] !== allValid) { ok = false; break }
          hits += (ev[q]![0] >>> pt) & 1
        }
        if (ok && hits >= 12) {
          const limit = pmul(2, energy[kept[pt]! * CELLS + cellIndex]!)
          for (let o = 0; o < n; o++) if (o !== pt && !(energy[kept[o]! * CELLS + cellIndex]! > limit)) { ok = false; break }
          if (ok) winner = pt
        }
      }
      const sumsq: number[] = []
      if (winner < n) winners++
      if (winner < n) {
        for (let pt = 0; pt < n; pt++) {
          if (pt === winner) continue
          const lo = Math.min(winner, pt), hi = Math.max(winner, pt)
          let s = 0
          for (let q = 0; q < 16; q++) {
            const d = padd(means[q]![lo]!, -means[q]![hi]!)
            s = padd(s, pmul(d, d))
          }
          sumsq[pt] = s
        }
      }
      const out: number[] = []
      for (let pt = 0; pt < 16; pt++) {
        let bits = points[pt]!
        if (winner < n) {
          bits = 1 << winner
          for (let o = 0; o < n; o++) {
            if (o === winner) continue
            const d = padd(means[pt]![winner]!, -means[pt]![o]!)
            if (!(Math.abs(d) > p.t2 || sumsq[o]! > p.told)) { bits = 0; break }
          }
        }
        if (bits !== 0) counts[Math.log2(bits & -bits)]!++
        mask[(4 * cy + Math.floor(pt / 4)) * PW + 4 * cx + pt % 4] = bits
        out.push(bits)
      }
      if (cells) for (let pt = 0; pt < n; pt++) cells[pt * CELLS + cellIndex] = out.reduce((s, b) => s + ((b >>> pt) & 1), 0)
    }
  }
  return winners
}

/** gains: over point rows [4 r0, 4 r1), the points over 4 codes under the identity (list index 0) that each other
 * candidate (list index k) reads within 4 codes, an outside place counting as r = 1 */
export const gains = (p: PairInputs, r0: number, r1: number, counts: Uint32Array) => {
  for (let y = 4 * r0; y < 4 * r1; y++) {
    for (let x = 0; x < PW; x++) {
      const a = lumaOfA(p, x, y)
      if (pairReading(p, p.cands[0]!, y, x, a, false).r <= p.four) continue
      for (let k = 1; k < p.cands.length; k++) {
        const rd = pairReading(p, p.cands[k]!, y, x, a, false)
        if ((rd.valid ? rd.r : 1) <= p.four) counts[k]!++
      }
    }
  }
}

/** rbest: over cell rows [r0, r1), the residuals of each cell's points under the first candidate (list index) of least
 * sum (raster order; r = 1 outside), as bits in `mask` */
export const rbest = (p: PairInputs, r0: number, r1: number, mask: Uint32Array) => {
  for (let gy = r0; gy < r1; gy++) {
    for (let gx = 0; gx < CW; gx++) {
      let least = Math.fround(3e38), rs: number[] = []
      for (let k = 0; k < p.cands.length; k++) {
        let s = 0
        const mine: number[] = []
        for (let pt = 0; pt < 16; pt++) {
          const i = 4 * gy + Math.floor(pt / 4), j = 4 * gx + pt % 4
          const rd = pairReading(p, p.cands[k]!, i, j, lumaOfA(p, j, i), false)
          mine.push(rd.valid ? rd.r : 1)
          s = padd(s, mine[pt]!)
        }
        if (s < least) { least = s; rs = mine }
      }
      for (let pt = 0; pt < 16; pt++) mask[(4 * gy + Math.floor(pt / 4)) * PW + 4 * gx + pt % 4] = P.bitsOf(rs[pt]!)
    }
  }
}

/** okKeys: a point is ok when rbest is at most 3 tau over its 5 x 5 around (clipped); its key rbest's bits, else all
 * ones; and the count of ok. ranks: torch.quantile's two ranks of 0.995 among that count, in integers */
export const okKeys = (rb: Uint32Array, t3: number) => {
  const keys = new Uint32Array(PW * PH)
  let count = 0
  for (let y = 0; y < PH; y++) {
    for (let x = 0; x < PW; x++) {
      let ok = true
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const px = x + dx, py = y + dy
        if (px >= 0 && px < PW && py >= 0 && py < PH && !(P.ofBits(rb[py * PW + px]!) <= t3)) ok = false
      }
      keys[y * PW + x] = ok ? rb[y * PW + x]! : 0xffffffff
      if (ok) count++
    }
  }
  return { keys, count }
}
export const ranks = (n: number): [number, number] => {
  if (n === 0) return [0, 0]
  const k = n - 1, k1 = k >>> 12, k0 = k & 4095
  const t = 4075 * k0 + 2130 * k1 + ((2130 * k0) >>> 12)
  const lo = 4075 * k1 + (t >>> 12)
  return [lo, (t & 4095) === 0 && ((2130 * k0) & 4095) === 0 ? lo : lo + 1]
}

/** interval.wgsl's outside under the identity: A's luma at (x, y) against B's 3 x 3 ranges (over the pixels inside) of
 * the four corners at the identity's positions, read by biP and mix4P */
export const identityReading = (fa: Uint32Array, fb: Uint32Array, w: number, h: number, xs: Float32Array, four: number) => {
  const r0 = new Float32Array(PW * PH)
  let over = 0
  const range3 = (x: number, y: number) => {
    let lo = 65504, hi = -65504
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const px = x + dx, py = y + dy
      if (px >= 0 && px < w && py >= 0 && py < h) { const v = lumaAt(fb, w, px, py); lo = Math.min(lo, v); hi = Math.max(hi, v) }
    }
    return [lo, hi] as const
  }
  for (let gy = 0; gy < PH; gy++) {
    for (let gx = 0; gx < PW; gx++) {
      const x = 2 * gx, y = 2 * gy, a = lumaAt(fa, w, x, y)
      const b = P.biP(xs[x]!, xs[w + y]!, w, h)
      const nw = range3(b.x0, b.y0), ne = range3(b.x1, b.y0), sw = range3(b.x0, b.y1), se = range3(b.x1, b.y1)
      const lo = P.mix4P(b, nw[0], ne[0], sw[0], se[0]), hi = P.mix4P(b, nw[1], ne[1], sw[1], se[1])
      const r = padd(Math.max(padd(lo, -a), 0), Math.max(padd(a, -hi), 0))
      r0[gy * PW + gx] = r
      if (r > four) over++
    }
  }
  return { r0, over }
}

/** identity.wgsl's bound: each cell's energy of r0 (raster order) plus tau^2; its 16 points when that is over 2 tau^2,
 * else those over tau */
export const identityBound = (r0: Float32Array, tau: number, tau2: number, inv: number, energies?: Float32Array) => {
  let found = 0
  for (let gy = 0; gy < PH / 4; gy++) {
    for (let gx = 0; gx < PW / 4; gx++) {
      let sum = 0, failed = 0
      for (let dy = 0; dy < 4; dy++) for (let dx = 0; dx < 4; dx++) {
        const r = r0[(4 * gy + dy) * PW + 4 * gx + dx]!
        const q = pmul(r, inv)
        sum = padd(sum, P.divCR(pmul(r, r), padd(1, pmul(q, q))))
        if (!(r <= tau)) failed++
      }
      const energy = padd(sum, tau2)
      if (energies) energies[gy * (PW / 4) + gx] = energy
      found += energy > pmul(2, tau2) ? 16 : failed
    }
  }
  return found
}

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 5c) the barrier's shapes: where a compiler folds a pinned operation away (0 + x, x * 1, x - 0, an
// accumulator started at the literal 0.0 in a loop of constant count, a written pin of a pinned value), the barriers
// before and after it meet; an XOR with the same zero twice is no barrier, so the product before reaches the next sum
// bare and may be fused with it (the pin1-5-amd study, 20 Dec 2026). harness/kernels.ts runs each shape in a kernel of
// its own, written with the library's named functions as the kernels write them.

/** the shapes, in the order of the brief: (a) a sum's two first steps from 0.0, (b) the same as decisive's loop of 16,
 * (c) pmul(x, 1.0) between a product and a sum, (d) padd(x, -0.0) there, (e) normal.wgsl's lanes times 1.0, (f) a
 * written pin of a pinned product before a sum */
export const BARRIER_SHAPES = ['first-two', 'loop16', 'times-one', 'minus-zero', 'normal-lane', 'pin-of-pinned'] as const
export type BarrierShape = typeof BARRIER_SHAPES[number]
/** operands a case (the loop's 16 values; the others use the first few), words a case (normal-lane's four lanes) */
export const BARRIER_STRIDE = 16
export const BARRIER_WORDS = 4
/** the word of a case where the fused form shows (normal-lane: the lane times 1.0, z) */
export const BARRIER_FUSED_WORD: Record<BarrierShape, number> = { 'first-two': 0, loop16: 0, 'times-one': 0, 'minus-zero': 0, 'normal-lane': 2, 'pin-of-pinned': 0 }

/** a shape's words on operands x: the model's (each operation rounded alone, in the kernel's order) and the fused form
 * (the product before the folded operation fused into the sum after it, rounded once: a true fma) */
export const barrierWords = (shape: BarrierShape, x: ArrayLike<number>): { model: number[], fused: number[] } => {
  const at = (k: number) => x[k]!
  switch (shape) {
    case 'first-two': {
      const d0 = at(0), d1 = at(1)
      return { model: [padd(padd(0, pmul(d0, d0)), pmul(d1, d1)), 0, 0, 0], fused: [P.fmaExact(d0, d0, pmul(d1, d1)), 0, 0, 0] }
    }
    case 'loop16': {
      let s = 0, t = P.fmaExact(at(0), at(0), pmul(at(1), at(1)))
      for (let p = 0; p < 16; p++) s = padd(s, pmul(at(p), at(p)))
      for (let p = 2; p < 16; p++) t = padd(t, pmul(at(p), at(p)))
      return { model: [s, 0, 0, 0], fused: [t, 0, 0, 0] }
    }
    case 'times-one': return { model: [padd(pmul(pmul(at(0), at(1)), 1), at(2)), 0, 0, 0], fused: [P.fmaExact(at(0), at(1), at(2)), 0, 0, 0] }
    case 'minus-zero': return { model: [padd(padd(pmul(at(0), at(1)), -0), at(2)), 0, 0, 0], fused: [P.fmaExact(at(0), at(1), at(2)), 0, 0, 0] }
    case 'normal-lane': {
      // normal.wgsl addTranslation's first line: s + (a, a, a, b) (x, y, 1, y), a = x w, b = y w
      const [px, py, w, s0, s1, s2, s3] = [at(0), at(1), at(2), at(3), at(4), at(5), at(6)]
      const a = pmul(px, w), b = pmul(py, w)
      const model = [padd(s0, pmul(a, px)), padd(s1, pmul(a, py)), padd(s2, pmul(a, 1)), padd(s3, pmul(b, py))]
      return { model, fused: [model[0]!, model[1]!, P.fmaExact(px, w, s2), model[3]!] }
    }
    case 'pin-of-pinned': return { model: [padd(P.pin(pmul(at(0), at(1))), at(2)), 0, 0, 0], fused: [P.fmaExact(at(0), at(1), at(2)), 0, 0, 0] }
  }
}

/** n cases of a shape (operands, BARRIER_STRIDE a case; the model's words and the fused form's, BARRIER_WORDS a case),
 * each drawn until the fused form gives another f32 than the model in the shape's fused word: so a card whose compiler
 * passes the barrier there differs in every case */
export const barrierCases = (shape: BarrierShape, n: number, seed: number) => {
  let s = seed >>> 0 || 1
  const next = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s }
  /** an f32 of full significand in +-[2^lo, 2^(hi + 1)) (signed) */
  const drawn = (lo: number, hi: number, signed = true) =>
    P.ofBits((((signed ? next() & 0x80000000 : 0) | ((lo + (next() % (hi - lo + 1)) + 127) << 23) | (next() & 0x7fffff)) >>> 0))
  const inputs = new Float32Array(n * BARRIER_STRIDE), model = new Float32Array(n * BARRIER_WORDS), fused = new Float32Array(n * BARRIER_WORDS)
  const word = BARRIER_FUSED_WORD[shape]
  let draws = 0
  for (let i = 0; i < n; i++) {
    const x = new Float32Array(BARRIER_STRIDE)
    for (;;) {
      draws++
      if (shape === 'first-two' || shape === 'loop16') {
        // decisive's differences of means: about 2^-8 to 2^-7 (the study's draws)
        for (let k = 0; k < (shape === 'loop16' ? 16 : 2); k++) x[k] = drawn(-8, -7)
      } else if (shape === 'normal-lane') {
        // normal.wgsl's samples (harness/kernels.ts normalWords): x, y, the weight, then the partial sums of the lanes
        x.set([drawn(-9, -3), drawn(-9, -3), drawn(-3, -1, false), drawn(-12, -4), drawn(-12, -4), drawn(-12, -4), drawn(-12, -4)])
      } else {
        const a = drawn(-4, 1), b = drawn(-4, 1)
        x.set([a, b, P.ofBits((P.bitsOf(drawn(-2, 2)) & 0x807fffff | (((P.bitsOf(pmul(a, b)) >>> 23) & 0xff) << 23)) >>> 0)])
      }
      const w = barrierWords(shape, x)
      if (P.bitsOf(w.model[word]!) === P.bitsOf(w.fused[word]!)) continue
      inputs.set(x, i * BARRIER_STRIDE)
      model.set(w.model, i * BARRIER_WORDS)
      fused.set(w.fused, i * BARRIER_WORDS)
      break
    }
  }
  return { shape, n, inputs, model, fused, draws }
}
