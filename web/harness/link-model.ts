/** Independent word models for the link kernels. One f32 rounding at every named operation. */
import type { Two } from '../src/link/pinned.ts'
import { H, W } from '../src/host.ts'
import { biP, df, dfAdd, dfDiv, dfMul, dfMulF, dfNeg, dfSub, divCR, divOdd, fmaExact, mix4P, padd, pmul, prcp } from '../src/link/pinned.ts'
import { addSimilarity, addTranslation, bicubicAt, halfValue, writeNormal } from './kernel-model.ts'

/** A block consists of 128 lanes. Each lane takes eight adjacent entries of the chosen list in order. */
export const measureSums = (
  w: number, h: number, similarity: boolean, la: Float32Array, lb: Float32Array, chosen: Uint32Array,
  jobs: Float32Array, weights: Float32Array,
) => {
  const c = Math.max(w, h) / 2
  const data = new Uint32Array(jobs.buffer, jobs.byteOffset, jobs.length)
  const out = new Float32Array(jobs.length * 128)
  const coord = (x: number, last: number) => {
    const g = padd(pmul(pmul(x, 2), Math.fround(1 / last)), -1)
    return pmul(pmul(padd(g, 1), 0.5), last)
  }
  for (let j = 0; j < jobs.length; j += 20) {
    const [offset, width, factor, aOff, bOff] = Array.from(data.slice(j + 12, j + 17)) as [number, number, number, number, number]
    const b = lb.subarray(bOff, bOff + w * h)
    for (let block = 0; block * 1024 < chosen.length; block++) {
      const lanes = Array.from({ length: 128 }, () => new Float32Array(20))
      for (let k = block * 1024; k < Math.min(chosen.length, (block + 1) * 1024); k++) {
        const p = chosen[k]!, x = p % w, y = Math.floor(p / w)
        const weight = weights[offset + Math.floor(y / factor) * width + Math.floor(x / factor)]!
        if (!weight) continue
        const row = (i: number) => padd(padd(pmul(jobs[j + i]!, x), pmul(jobs[j + i + 1]!, y)), jobs[j + i + 2]!)
        const d = row(6), sx = divCR(row(0), d), sy = divCR(row(3), d)
        const [v, dx, dy] = bicubicAt(b, w, h, coord(sx, w - 1), coord(sy, h - 1))
        const valid = sx >= 0 && sx <= w - 1 && sy >= 0 && sy <= h - 1
        const r = padd(padd(v!, jobs[j + 9]!), -la[aOff + p]!)
        const q = pmul(r, jobs[j + 10]!), g = padd(1, pmul(q, q))
        const wt = divCR(valid ? weight : 0, pmul(g, g))
        const mine = lanes[(k % 1024) >> 3]!
        if (similarity) addSimilarity(mine, dx!, dy!, pmul(padd(sx, -(w - 1) / 2), Math.fround(1 / c)),
          pmul(padd(sy, -(h - 1) / 2), Math.fround(1 / c)), wt, r)
        else addTranslation(mine, dx!, dy!, wt, r)
      }
      out.set(writeNormal(lanes), j * 128 + 20 * block)
    }
  }
  return out
}

const product3 = (a: Two[], b: Two[]) => Array.from({ length: 9 }, (_, k) => {
  const r = k - k % 3, c = k % 3
  return dfAdd(dfAdd(dfMul(a[r]!, b[c]!), dfMul(a[r + 1]!, b[c + 3]!)), dfMul(a[r + 2]!, b[c + 6]!))
})

const greater = (a: Two, b: Two) => {
  const abs = (v: Two) => v.hi < 0 || (v.hi === 0 && v.lo < 0) ? dfNeg(v) : v
  const x = abs(a), y = abs(b)
  return x.hi > y.hi || (x.hi === y.hi && x.lo > y.lo)
}

/** Damped normal equations with partial pivoting, then the update about the level's centre.
 * Return both the matrix used by the next pass and the low parts carried to the next solve. */
export const measureStep = (
  similarity: boolean, partial: Float32Array, state: Float32Array, jobs: Float32Array, constants: Float32Array, inv: number,
) => {
  const n = similarity ? 5 : 3
  const matrix = (src: Float32Array, at: number) => Array.from({ length: 9 }, (_, i) => df(src[at + i]!, src[at + i + 9]!))
  const left = matrix(constants, 0), right = matrix(constants, 18)
  const next = state.slice(), updated = jobs.slice()
  for (let j = 0; j < state.length; j += 20) {
    const total = Array.from({ length: 20 }, (_, lane) => {
      let s = df(0)
      for (let b = 0; b < 128; b++) s = dfAdd(s, df(partial[128 * j + 20 * b + lane]!))
      return s
    })
    const a = Array.from({ length: n }, (): Two[] => [])
    let k = 0, mean = df(0)
    for (let r = 0; r < n; r++) {
      for (let c = r; c < n; c++) a[r]![c] = a[c]![r] = total[k++]!
      mean = dfAdd(mean, a[r]![r]!)
      a[r]![n] = total[15 + r]!
    }
    const eps = dfAdd(dfMul(df(constants[36]!, constants[37]!), dfDiv(mean, df(n))), df(constants[38]!, constants[39]!))
    for (let r = 0; r < n; r++) a[r]![r] = dfAdd(a[r]![r]!, eps)
    for (let c = 0; c < n; c++) {
      let pivot = c
      for (let r = c + 1; r < n; r++) if (greater(a[r]![c]!, a[pivot]![c]!)) pivot = r
      ;[a[c], a[pivot]] = [a[pivot]!, a[c]!]
      for (let r = c + 1; r < n; r++) {
        const f = dfDiv(a[r]![c]!, a[c]![c]!)
        for (let i = c; i <= n; i++) a[r]![i] = dfSub(a[r]![i]!, dfMul(f, a[c]![i]!))
      }
    }
    const x: Two[] = []
    for (let r = n - 1; r >= 0; r--) {
      let s = a[r]![n]!
      for (let q = r + 1; q < n; q++) s = dfSub(s, dfMul(a[r]![q]!, x[q]!))
      x[r] = dfDiv(s, a[r]![r]!)
    }
    const change = (i: number) => dfDiv(dfNeg(x[i]!), df(constants[40]!))
    const scale = similarity ? dfAdd(df(1), change(2)) : df(1)
    const turn = similarity ? change(3) : df(0)
    const d = [scale, similarity ? dfNeg(turn) : df(0), change(0), turn, scale, change(1), df(0), df(0), df(1)]
    const m = product3(product3(product3(left, d), right), matrix(state, j))
    m.forEach((v, i) => {
      next[j + i] = v.hi
      next[j + 9 + i] = v.lo
      updated[j + i] = pmul(v.hi, state[j + 19]!)
    })
    updated[j + 9] = next[j + 18] = padd(state[j + 18]!, -x[n - 1]!.hi)
    updated[j + 10] = inv
  }
  return { state: next, jobs: updated }
}

/** Project using both parts of the uploaded matrix. The two flags describe the point before clipping. */
export const project = (m: Float32Array, x: number, y: number, w = W, h = H) => {
  const entry = (i: number) => df(m[i]!, m[i + 9]!)
  const row = (i: number) => dfAdd(dfAdd(dfMulF(entry(i), x), dfMulF(entry(i + 1), y)), entry(i + 2))
  const d = row(6), inv = prcp(d.hi)
  const inside = (s: Two, last: number) => (s.hi > 0 || (s.hi === 0 && s.lo >= 0)) &&
    (s.hi < last || (s.hi === last && s.lo <= 0))
  const coordinate = (s: Two, last: number) => {
    const q = dfDiv(dfMulF(s, 2), df(last), Math.fround(1 / last))
    const g = dfAdd(q, df(-1)).hi
    return Math.max(0, Math.min(last, pmul(pmul(padd(g, 1), 0.5), last)))
  }
  const sx = dfDiv(row(0), d, inv), sy = dfDiv(row(3), d, inv)
  return { x: coordinate(sx, w - 1), y: coordinate(sy, h - 1), insideX: inside(sx, w - 1), insideY: inside(sy, h - 1) }
}

/** The carry uses the fractional parts directly, with a fused accumulation in corner order. */
export const carry = (m: Float32Array, region: Float32Array, enter: number) => {
  const w = W / 8, h = H / 8
  return Float32Array.from(region, (_, i) => {
    const p = project(m, i % w, Math.floor(i / w), w, h)
    if (!(p.insideX && p.insideY)) return enter
    const x = Math.floor(p.x), y = Math.floor(p.y), at = y * w + x
    const wx = padd(p.x, -x), wy = padd(p.y, -y)
    const ex = padd(1, -wx), ey = padd(1, -wy)
    let v = pmul(region[at]!, pmul(ey, ex))
    v = fmaExact(x + 1 < w ? region[at + 1]! : 0, pmul(ey, wx), v)
    v = fmaExact(y + 1 < h ? region[at + w]! : 0, pmul(wy, ex), v)
    return fmaExact(x + 1 < w && y + 1 < h ? region[at + w + 1]! : 0, pmul(wy, wx), v)
  })
}

export const luma = (frame: Uint32Array, x: number, y: number) => halfValue((frame[(y * W + x) >>> 1]! >>> (16 * (x & 1))) & 65535)

/** Read all four neighbourhoods independently, including the clipped ones at the edge. */
export const reading = (fa: Uint32Array, fb: Uint32Array, m: Float32Array, x: number, y: number) => {
  const point = project(m, x, y)
  const b = biP(point.x, point.y, W, H)
  const patch = (cx: number, cy: number) => {
    let lo = 65504, hi = -65504, sum = 0, count = 0
    for (let i = Math.max(0, cy - 1); i <= Math.min(H - 1, cy + 1); i++) {
      for (let j = Math.max(0, cx - 1); j <= Math.min(W - 1, cx + 1); j++) {
        const v = luma(fb, j, i)
        lo = Math.min(lo, v)
        hi = Math.max(hi, v)
        sum = padd(sum, v)
        count++
      }
    }
    return [lo, hi, luma(fb, cx, cy), divOdd(sum, count)]
  }
  const nw = patch(b.x0, b.y0), ne = patch(b.x1, b.y0), sw = patch(b.x0, b.y1), se = patch(b.x1, b.y1)
  const mix = (k: number) => mix4P(b, nw[k]!, ne[k]!, sw[k]!, se[k]!)
  const lo = mix(0), hi = mix(1), a = luma(fa, x, y)
  const r = padd(Math.max(0, padd(lo, -a)), Math.max(0, padd(a, -hi)))
  return { r, value: mix(2), mean: mix(3), range: padd(hi, -lo), inside: point.insideX && point.insideY }
}

/** One workgroup's strided sum followed by the eight stages of its reduction tree. */
export const reduced = (length: number, value: (i: number) => number) => {
  const sums = new Float32Array(256)
  for (let i = 0; i < length; i++) sums[i % 256] = padd(sums[i % 256]!, value(i))
  for (let stride = 128; stride; stride >>= 1) {
    for (let i = 0; i < stride; i++) sums[i] = padd(sums[i]!, sums[i + stride]!)
  }
  return sums[0]!
}

/** The four cells of each group vote in raster order. Ownership additionally reads a competing motion
 * and does not depend on the region's weights or the cell threshold. */
export const votes = (fa: Uint32Array, fb: Uint32Array, matrices: Float32Array[], region: Float32Array, tau: number, rows: number) => {
  const parts = new Float32Array(8100 * 7), counts = new Uint32Array(8), sums = new Float32Array(8)
  const owned = [new Uint32Array(8), new Uint32Array(8)]
  const t1 = Math.fround(tau), t2 = Math.fround(2 * tau), threshold = Math.fround((4 + 2 * 16 / 9) * (tau * tau))
  for (let cell = 0; cell < 240 * rows; cell++) {
    const cx = (cell % 240) * 8, cy = Math.floor(cell / 240) * 8
    const points = Array.from({ length: 16 }, (_, i) => {
      const x = cx + 2 * (i % 4), y = cy + 2 * Math.floor(i / 4)
      const read = (k: number) => reading(fa, fb, matrices[k]!, x, y)
      const base = read(0), other = read(1)
      const d = padd(base.mean, -other.mean)
      const e0 = base.r <= t1 && base.inside, e1 = other.r <= t1 && other.inside
      const both = base.inside && other.inside
      if (both && Math.abs(d) > t2) {
        const third = read(2)
        const claimed = third.inside && third.r <= t1
        for (let hold = 0; hold < 2; hold++) {
          const mine = hold ? e1 : e0, c = owned[hold]!
          if (mine) c[0] = c[0]! + 1
          if (mine || (!claimed && (hold || !e1))) c[1] = c[1]! + 1
        }
      }
      const a = luma(fa, x, y)
      return { d, both, e0, e1, closer: Math.abs(padd(a, -base.value)) <= Math.abs(padd(a, -other.value)),
        shows: other.inside && other.range > t2 }
    })
    const energy = points.reduce((s, p) => padd(s, pmul(p.d, p.d)), 0)
    const w = region[cell]!, at = Math.floor(cell / 4) * 7
    for (const p of points) {
      const told = p.both && (Math.abs(p.d) > t2 || energy > threshold)
      const either = told && (p.e0 || p.e1)
      ;[told, told && p.e0, told && p.e1, either && p.closer, either, p.shows, true].forEach((yes, k) => {
        if (yes && w > 0) {
          counts[k] = counts[k]! + 1
          parts[at + k] = padd(parts[at + k]!, w)
        }
      })
    }
  }
  for (let k = 0; k < 7; k++) sums[k] = reduced(8100, (i) => parts[7 * i + k]!)
  sums[7] = reduced(region.length, (i) => region[i]!)
  return { parts, counts, sums, owned }
}

const textured = (frame: Uint32Array, x: number, y: number, t2: number) => {
  let lo = 65504, hi = -65504
  for (let r = Math.max(0, y - 2); r <= Math.min(H - 1, y + 2); r += 2) {
    for (let c = Math.max(0, x - 2); c <= Math.min(W - 1, x + 2); c += 2) {
      const v = luma(frame, c, r)
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
  }
  return padd(hi, -lo) > t2
}

/** Each point probes all nine offsets. Cell counts decide the contribution of each weight to the sums. */
export const strict = (fa: Uint32Array, fb: Uint32Array, ms: Float32Array[], weights: Float32Array, tau: number, rows: number) => {
  const out = new Float32Array(rows * 60 * 3)
  for (let cell = 0; cell < rows * 240; cell++) {
    const w = weights[cell]!
    if (w === 0) continue
    let seen = 0, bad = 0, passed = 0, off = 0
    for (let k = 0; k < 16; k++) {
      const x = 8 * (cell % 240) + 2 * (k % 4), y = 8 * Math.floor(cell / 240) + 2 * Math.floor(k / 4)
      if (!textured(fa, x, y, Math.fround(2 * tau))) continue
      const pos = ms.map((m) => project(m, x, y))
      if (!pos.every((p) => p.insideX && p.insideY)) continue
      seen++
      const mid = reading(fa, fb, ms[1]!, x, y)
      if (mid.r > Math.fround(tau)) { bad++; continue }
      passed++
      let lo = mid.value, hi = mid.value
      for (const col of pos) for (const row of pos) {
        const b = biP(col.x, row.y, W, H)
        const v = mix4P(b, luma(fb, b.x0, b.y0), luma(fb, b.x1, b.y0), luma(fb, b.x0, b.y1), luma(fb, b.x1, b.y1))
        lo = Math.min(lo, v)
        hi = Math.max(hi, v)
      }
      const a = luma(fa, x, y)
      if (padd(lo, -a) > Math.fround(tau) || padd(a, -hi) > Math.fround(tau)) { bad++; off++ }
    }
    const start = Math.floor(cell / 4) * 3
    const contributions = [seen >= 8 && bad <= pmul(Math.fround(0.1), seen) ? 16 : 0, off, passed]
    contributions.forEach((count, i) => {
      for (let k = 0; k < count; k++) out[start + i] = padd(out[start + i]!, w)
    })
  }
  return out
}

/** Frame halves and quarters, summing the samples in row order before scaling. */
export const pooled = (a: Uint32Array, scale: number, rows: number) => {
  const width = W / scale
  return Float32Array.from({ length: width * rows }, (_, i) => {
    const x = scale * (i % width), y = scale * Math.floor(i / width)
    let sum = 0
    for (let r = y; r < y + scale; r++) for (let c = x; c < x + scale; c++) sum = padd(sum, luma(a, c, r))
    return pmul(sum, 1 / (scale * scale))
  })
}

/** The sum and the count inside the map at every shift in the square search window. */
export const costs = (a: Float32Array, b: Float32Array, points: Int32Array, reach: number, inv: number) => {
  const side = 2 * reach + 1, out = new Float32Array(side * side * 2)
  for (let k = 0; k < side * side; k++) {
    let count = 0
    out[k * 2] = reduced(points.length / 4, (i) => {
      const x = points[4 * i + 2]! + k % side - reach, y = points[4 * i + 3]! + Math.floor(k / side) - reach
      if (x < 0 || x >= 480 || y < 0 || y >= 270) return 0
      count++
      const d = padd(b[y * 480 + x]!, -a[points[4 * i + 1]! * 480 + points[4 * i]!]!)
      const t = pmul(d, inv)
      return divCR(pmul(d, d), padd(1, pmul(t, t)))
    })
    out[k * 2 + 1] = count
  }
  return out
}

/** Points unexplained by the identity on a textured region, and what remains after a second warp. */
export const free = (a: Uint32Array, b: Uint32Array, ms: Float32Array[], tau: number, rows: number) => {
  const mask = Uint32Array.from({ length: rows * 960 }, (_, k) => {
    const x = 2 * (k % 960), y = 2 * Math.floor(k / 960)
    const r = reading(a, b, ms[0]!, x, y)
    return +(textured(a, x, y, Math.fround(2 * tau)) && !(r.inside && r.r <= Math.fround(tau)))
  })
  const remaining = mask.map((v, k) => {
    if (!v) return 0
    const r = reading(a, b, ms[1]!, 2 * (k % 960), 2 * Math.floor(k / 960))
    return +(r.r > Math.fround(2 * tau) || !r.inside)
  })
  return { mask, remaining }
}

/** Prefer an individual point's evidence to that of its whole cell. */
export const held = (fa: Uint32Array, fb: Uint32Array, ms: Float32Array[], tau: number, cells: number) => {
  const t1 = Math.fround(tau), t2 = Math.fround(2 * tau), inv = Math.fround(1 / tau), floor = Math.fround(tau * tau)
  const energy = (v: number) => {
    const q = pmul(v, inv)
    return divCR(pmul(v, v), padd(1, pmul(q, q)))
  }
  return Float32Array.from({ length: cells }, (_, cell) => {
    let base = 0, trend = 0, squares = 0, held = 0, points = 0, different = 0
    let allInside = true, decisive = false
    for (let k = 0; k < 16; k++) {
      const x = 8 * (cell % 240) + 2 * (k % 4), y = 8 * Math.floor(cell / 240) + 2 * Math.floor(k / 4)
      const a = reading(fa, fb, ms[0]!, x, y), b = reading(fa, fb, ms[1]!, x, y)
      const d = padd(a.mean, -b.mean)
      base = padd(base, energy(a.r))
      trend = padd(trend, energy(b.r))
      squares = padd(squares, pmul(d, d))
      const passes = a.inside && a.r <= t1
      if (passes) points++
      if (!a.inside || !b.inside) allInside = false
      if (Math.abs(d) > t2) {
        different++
        if (a.inside && b.inside && passes !== (b.r <= t1)) {
          decisive = true
          if (passes) held++
        }
      }
    }
    if (!decisive && allInside && points >= 12 && padd(trend, floor) > pmul(2, padd(base, floor))) {
      held = squares > Math.fround((4 + 2 * 16 / 9) * (tau * tau)) ? 16 : different
    }
    return 1 - held / 16
  })
}
