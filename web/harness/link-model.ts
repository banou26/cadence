/** Independent word models for the link kernels. One f32 rounding at every named operation. */
import type { Two } from '../src/link/pinned.ts'
import { df, dfAdd, dfDiv, dfMul, dfNeg, dfSub, divCR, padd, pmul } from '../src/link/pinned.ts'
import { addSimilarity, addTranslation, bicubicAt, writeNormal } from './kernel-model.ts'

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
    m.forEach((v, i) => { next[j + i] = updated[j + i] = v.hi; next[j + 9 + i] = v.lo })
    updated[j + 9] = next[j + 18] = padd(state[j + 18]!, -x[n - 1]!.hi)
    updated[j + 10] = inv
  }
  return { state: next, jobs: updated }
}
