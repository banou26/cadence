import { gridOf, MEAN_HALF, PEAK, PEAKS, TEXTURED, TILE } from '../../src/gate/drag.ts'
import { f32 } from '../../src/host.ts'
import { hann } from '../../src/seeds/host.ts'

// (slice 6, step 7) evaluate.dragged (ev:290-313) in plain TypeScript, step by step as the reference makes it and as
// src/wgsl/drag.wgsl and gate.wgsl `gateDetail` lay it out: the model the WGSL is read against, and the rules the unit
// tests hold on made-up tiles. The comparisons the reference makes in float32 are made here in float32 (Math.fround);
// the transforms in doubles (the reference's are torch's float32 FFT on CUDA, the card's its own: a bound, not bits,
// so the model's own FFT need only be exact enough to hold made-up tiles far from every bound).

/** An image as made_up hands it to dragged: three float planes of w x h, row major. */
export type Image = { w: number, h: number, c: [Float32Array, Float32Array, Float32Array] }

/** float32(1 / 3): torch's mean over the channels takes the sum times it (MeanOps' factor). */
const THIRD = f32(1 / 3)

/** evaluate._tiles' map (ev:273-274): y = (r + g + b) / 3 in float32, less avg_pool2d(y, 9, 1, 4,
 * count_include_pad=False): the window's rows in order, each row's columns in order, from 0, then one division by the
 * pixels inside the frame. Rows [0, rows) only (the tiles read DETAIL_ROWS). */
export const detailOf = (im: Image, rows = im.h) => {
  const { w, h } = im
  const y = new Float32Array(w * h)
  for (let i = 0; i < w * h; i++) y[i] = f32(f32(f32(im.c[0][i]! + im.c[1][i]!) + im.c[2][i]!) * THIRD)
  const out = new Float32Array(w * rows)
  for (let r = 0; r < rows; r++) {
    for (let x = 0; x < w; x++) {
      let s = 0, n = 0
      for (let rr = Math.max(0, r - MEAN_HALF); rr <= Math.min(h - 1, r + MEAN_HALF); rr++) {
        for (let xx = Math.max(0, x - MEAN_HALF); xx <= Math.min(w - 1, x + MEAN_HALF); xx++) {
          s = f32(s + y[rr * w + xx]!)
          n++
        }
      }
      out[r * w + x] = f32(y[r * w + x]! - f32(s / n))
    }
  }
  return out
}

/** The half overlapping tiles of a map of w floats a row (unfold, row major): TILE x TILE each. */
export const tilesOf = (map: Float32Array, w: number, h: number) => {
  const g = gridOf(w, h)
  return Array.from({ length: g.tiles }, (_, t) => {
    const [c0, r0] = g.origin(t)
    const tile = new Float32Array(TILE * TILE)
    for (let y = 0; y < TILE; y++) tile.set(map.subarray((r0 + y) * w + c0, (r0 + y) * w + c0 + TILE), y * TILE)
    return tile
  })
}

// a complex line of 2^k points in place (doubles), forward or inverse (no scale)
const line = (re: Float64Array, im: Float64Array, inverse: boolean) => {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) {
      ;[re[i], re[j]] = [re[j]!, re[i]!]
      ;[im[i], im[j]] = [im[j]!, im[i]!]
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (inverse ? 2 : -2) * Math.PI / len
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(a * k), wi = Math.sin(a * k)
        const xr = re[i + k + len / 2]! * wr - im[i + k + len / 2]! * wi, xi = re[i + k + len / 2]! * wi + im[i + k + len / 2]! * wr
        re[i + k + len / 2] = re[i + k]! - xr
        im[i + k + len / 2] = im[i + k]! - xi
        re[i + k] = re[i + k]! + xr
        im[i + k] = im[i + k]! + xi
      }
    }
  }
}
// a 2D transform of TILE x TILE in place: every row, then every column
const plane = (re: Float64Array, im: Float64Array, inverse: boolean) => {
  const r = new Float64Array(TILE), i = new Float64Array(TILE)
  for (let pass = 0; pass < 2; pass++) {
    for (let a = 0; a < TILE; a++) {
      const at = (b: number) => (pass === 0 ? a * TILE + b : b * TILE + a)
      for (let b = 0; b < TILE; b++) {
        r[b] = re[at(b)]!
        i[b] = im[at(b)]!
      }
      line(r, i, inverse)
      for (let b = 0; b < TILE; b++) {
        re[at(b)] = r[b]!
        im[at(b)] = i[b]!
      }
    }
  }
}

/** The window (ev:280-281): hann_window(TILE, periodic=False) in float32, its outer product rounded. */
const WINDOW = (() => {
  const v = hann(TILE)
  return Float32Array.from({ length: TILE * TILE }, (_, i) => f32(v[Math.floor(i / TILE)]! * v[i % TILE]!))
})()

/** evaluate._surfaces of one tile (ev:278-283): the phase correlation of `a` with `b`, F(b) conj(F(a)) over its modulus
 * plus 1e-9, transformed back (real, over TILE^2): a motion of `b` against `a` by (dx, dy) peaks at index dy TILE + dx
 * (wrapped). */
export const surfaceOf = (a: Float32Array, b: Float32Array) => {
  const ar = Float64Array.from(a, (v, i) => f32(v * WINDOW[i]!)), ai = new Float64Array(a.length)
  const br = Float64Array.from(b, (v, i) => f32(v * WINDOW[i]!)), bi = new Float64Array(b.length)
  plane(ar, ai, false)
  plane(br, bi, false)
  const cr = new Float64Array(a.length), ci = new Float64Array(a.length)
  for (let i = 0; i < a.length; i++) {
    const xr = br[i]! * ar[i]! + bi[i]! * ai[i]!, xi = bi[i]! * ar[i]! - br[i]! * ai[i]!
    const m = Math.hypot(xr, xi) + 1e-9
    cr[i] = xr / m
    ci[i] = xi / m
  }
  plane(cr, ci, true)
  return Float32Array.from(cr, (v) => f32(v / (TILE * TILE)))
}

/** _pool(r, k) at one point (ev:286-287): the most of its circular (2k + 1)^2. */
export const poolAt = (r: Float32Array, index: number, k: number) => {
  const x = index % TILE, y = Math.floor(index / TILE)
  let m = -Infinity
  for (let dy = -k; dy <= k; dy++) for (let dx = -k; dx <= k; dx++) m = Math.max(m, r[((y + dy + TILE) % TILE) * TILE + (x + dx + TILE) % TILE]!)
  return m
}

/** The PEAKS tops of a surface (ev:307): a point that equals its circular 5 x 5's most counts as itself, any other as
 * -1; the highest, equal heights the lower index first (drag.wgsl `above`). */
export const topsOf = (within: Float32Array) => {
  const all = Array.from(within, (v, i) => ({ v: poolAt(within, i, 2) === v ? v : -1, i }))
  all.sort((p, q) => q.v - p.v || p.i - q.i)
  const best = all.slice(0, PEAKS)
  return { tops: best.map((p) => p.v), index: best.map((p) => p.i) }
}

/** A flat index's column or row folded into [-TILE / 2, TILE / 2) (ev:308). */
export const fold = (v: number) => ((v + TILE / 2) % TILE) - TILE / 2

/** ev:310: the share of `here`'s tile over 2 tau (float32 2 tau, strict) at least float32(TEXTURED); the mean of 0s
 * and 1s is exact in float32. */
export const texturedOf = (here: Float32Array, tau: number) => {
  const thr = f32(2 * tau)
  let n = 0
  for (const v of here) if (Math.abs(v) > thr) n++
  return { count: n, textured: f32(n / here.length) >= f32(TEXTURED) }
}

/** ev:308-313 for one tile, as drag.wgsl `dragDecide` makes it: each peak's `there` (the circular 3 x 3 of across at its
 * index), judged (textured, a pixel or more from the origin, PEAK high or more: float32), dragged (judged and
 * there / most(across) < 0.5 top / tops[0], each side one float32 division). */
export const decideTile = (tops: number[], index: number[], across: Float32Array, textured: boolean) => {
  let most = -Infinity
  for (const v of across) most = Math.max(most, v)
  const peaks = tops.map((v, q) => {
    const x = fold(index[q]! % TILE), y = fold(Math.floor(index[q]! / TILE))
    const there = poolAt(across, index[q]!, 1)
    const judged = textured && Math.max(Math.abs(x), Math.abs(y)) >= 1 && f32(v) >= f32(PEAK)
    const dragged = judged && f32(there / most) < f32(f32(0.5 * v) / tops[0]!)
    return { tops: v, there, x, y, judged, dragged }
  })
  return { peaks, most }
}

/** evaluate.dragged (ev:290-313) of three images: (dragged, judged) and each tile's peaks; (0, 0) under a tile. */
export const draggedOf = (before: Image, here: Image, after: Image, tau: number) => {
  const { w, h } = here
  const g = gridOf(w, h)
  if (!g.tiles) return { dragged: 0, judged: 0, tiles: [] }
  const rows = (g.rows - 1) * (TILE / 2) + TILE
  const [a, b, c] = [before, here, after].map((im) => tilesOf(detailOf(im, rows), w, rows))
  const tiles = b!.map((bt, t) => {
    const within = surfaceOf(a![t]!, bt), across = surfaceOf(bt, c![t]!)
    const { tops, index } = topsOf(within)
    const { count, textured } = texturedOf(bt, tau)
    return { ...decideTile(tops, index, across, textured), count, textured }
  })
  const sum = (k: 'judged' | 'dragged') => tiles.reduce((s, t) => s + t.peaks.filter((p) => p[k]).length, 0)
  return { dragged: sum('dragged'), judged: sum('judged'), tiles }
}
