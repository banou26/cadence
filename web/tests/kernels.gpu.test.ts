/// <reference types="node" />
import type { Page } from 'playwright'

import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'
import { call, openHarness, writeResult } from './rig.ts'

// (pin1, step 3) The kernel words: each pinned kernel (src/wgsl/fft.wgsl's passes, crossCols and windowMeans; peaks.wgsl's
// tiles, vertex and merge; maps.wgsl; luma16P in luma32.wgsl, i420.wgsl and small.wgsl), as the library compiles it, on
// made-up inputs, every word it writes equal to the host model of harness/kernel-model.ts (operation by operation on
// src/link/pinned.ts). The model is the same on every machine, so a card that passes gives the same words as every other
// card that passes. What the inputs catch (harness/kernels.ts):
// - a product fused into the sum after it, or a sum regrouped: drawn values of full significand everywhere (the maps,
//   the spectra, the surfaces, the channels), so most such words move;
// - the fold of ((x + vx) + w/2) - w/2 in merge: peaks at fractional places, so every vx has low bits that x + w/2 loses;
//   peaks by every edge, so the shift is folded past w and h;
// - a plain root or quotient: crossCols' |c| and 1 / |c| on 24 windows of drawn spectra, the vertex on every peak, the
//   means' quotients on every pixel of the maps and on 48 windows (a card's root and division are not correctly rounded
//   on all of them: on this Mac 15 and 16 of 64 in exactOf's controls);
// - a split fma in the bilinear read: drawn maps and places, where the fma's single rounding shows.
// (pin1, step 4) align.wgsl's zoom, refinements (load, sums, solve, store) and solve alone, and normal.wgsl's sums alone:
// - a fused cubic weight or a regrouped tap sum: drawn levels and places, so every weight and tap has full significands;
// - a regrouped sum of the normal equations (a lane's, the tree's, the blocks'): drawn samples and partial sums;
// - a plain quotient or root: the loss weight 1 / g^2 at every point, and the solves' 1 / sqrt, Cholesky and
//   substitutions over 4,396 solves (4,096 of made-up sums, half of them with diagonals 2^20 or more apart, where the
//   diagonals' mean by divOdd shows: step 4's review K2).
// CADENCE_PLANT=<name> plants one fault of PLANTS (one named call replaced by the plain operation, or an operand order
// changed) into the module the card compiles: the test must then fail (the red runs of web/NOTES.md, 20 Dec 2026).
// CADENCE_COST=1 also times the transform's, the peaks', the maps', the zoom's and the refinement's kinds against the kernel
// files of CADENCE_COST_BEFORE (a git revision; 9c83a9b by default, step 3's last: step 3 timed against 6470417, step 2's),
// written to results/kernel-cost-<power>.json, not held.

type Plant = { file: string, from: string, to: string }
const PLANTS: Record<string, { kernel: Kernel } & Plant> = {
  'fft-root': { kernel: 'fft', file: 'fft.wgsl', from: 'pinSqrt(padd(pmul(c.x, c.x, z), pmul(c.y, c.y, z), z), z)', to: 'sqrt(padd(pmul(c.x, c.x, z), pmul(c.y, c.y, z), z))' },
  'fft-quotient': { kernel: 'fft', file: 'fft.wgsl', from: 'divCR(1.0, mag, z)', to: '(1.0 / mag)' },
  'fft-fused': { kernel: 'fft', file: 'fft.wgsl', from: 'padd(pmul(a.x, b.x, z), -pmul(a.y, b.y, z), z)', to: 'fma(a.x, b.x, -pmul(a.y, b.y, z))' },
  'fft-order': { kernel: 'fft', file: 'fft.wgsl', from: 'complexSum(complexSum(sumThree(a, b, c, z), d, z), e, z)', to: 'complexSum(a, complexSum(b, complexSum(c, complexSum(d, e, z), z), z), z)' },
  // (pin1 step 4, step 3's verifier P7) one factor 2 left in divOdd's odd part
  'odd-even-part': { kernel: 'fft', file: 'arithmetic.wgsl', from: '  let k = countTrailingZeros(n);', to: '  let k = max(countTrailingZeros(n), 1u) - 1u;' },
  'fft-mean': { kernel: 'fft', file: 'fft.wgsl', from: 'divOdd(s, batch.h * batch.w)', to: '(s / f32(batch.h * batch.w))' },
  // the machine2 form: ((x + vx) + w/2) - w/2 in plain sums along x, which a compiler may fold
  'peaks-fold': {
    kernel: 'peaks', file: 'peaks.wgsl',
    from: `var tx = padd(padd(wholeP(u32(xs), z), vx, z), peaks.halfW, z);
      if (tx >= w) { tx = padd(tx, -w, z); }
      var ty = padd(padd(wholeP(u32(ys), z), vy, z), peaks.halfH, z);
      if (ty >= h) { ty = padd(ty, -h, z); }
      let dx = padd(tx, -peaks.halfW, z);`,
    to: `var tx = (wholeP(u32(xs), z) + vx) + peaks.halfW;
      if (tx >= w) { tx = tx - w; }
      var ty = padd(padd(wholeP(u32(ys), z), vy, z), peaks.halfH, z);
      if (ty >= h) { ty = padd(ty, -h, z); }
      let dx = tx - peaks.halfW;`,
  },
  'peaks-quotient': { kernel: 'peaks', file: 'peaks.wgsl', from: 'divCR(padd(lo, -hi, z), min(pmul(2.0, d, z), peaks.tiny), z)', to: '(padd(lo, -hi, z) / min(pmul(2.0, d, z), peaks.tiny))' },
  'peaks-order': { kernel: 'peaks', file: 'peaks.wgsl', from: 'padd(padd(lo, -pmul(2.0, mid, z), z), hi, z)', to: 'padd(lo, padd(-pmul(2.0, mid, z), hi, z), z)' },
  'maps-mean': { kernel: 'maps', file: 'maps.wgsl', from: 'divOdd(s, u32((r1 - r0 + 1) * (c1 - c0 + 1)));\n  dst', to: '(s / f32((r1 - r0 + 1) * (c1 - c0 + 1)));\n  dst' },
  'maps-unfused': { kernel: 'maps', file: 'maps.wgsl', from: 'acc = fmaExact(src[y0 * w + x1], pmul(east, north, z), acc, z);', to: 'acc = padd(pmul(src[y0 * w + x1], pmul(east, north, z), z), acc, z);' },
  'maps-order': { kernel: 'maps', file: 'maps.wgsl', from: 'padd(padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), frameAt(x, y + 1u), z), frameAt(x + 1u, y + 1u), z)', to: 'padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), padd(frameAt(x, y + 1u), frameAt(x + 1u, y + 1u), z), z)' },
  'luma-order': { kernel: 'luma', file: 'arithmetic.wgsl', from: 'return padd(padd(red, green, z), blue, z);', to: 'return padd(red, padd(green, blue, z), z);' },
  'luma-fused': { kernel: 'luma', file: 'arithmetic.wgsl', from: 'return padd(padd(red, green, z), blue, z);', to: 'return padd(fma(wholeP(rg >> 16u, z), weights.y, red), blue, z);' },
  // (pin1, step 4) align.wgsl and normal.wgsl
  // the cubic weight's second product and sum, ((A x - 5A) x + 8A), written as one fma, and as plain arithmetic that a
  // compiler may fuse (the study's AMD fusion of prod(A, x, zero) + constant). Its first, A x - 5A, is no plant: x = t + 1
  // has the bits of the place below the integer only, so A x is exact wherever the place is 1 or more (web/NOTES.md)
  'align-fused': { kernel: 'align', file: 'align.wgsl', from: 'padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z)', to: 'fma(padd(pmul(-0.75, x, z), 3.75, z), x, -6.0)' },
  'align-unpinned': { kernel: 'align', file: 'align.wgsl', from: 'padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z)', to: '(padd(pmul(-0.75, x, z), 3.75, z) * x - 6.0)' },
  'align-quotient': { kernel: 'align', file: 'align.wgsl', from: 'divCR(select(0.0, 1.0, valid), pmul(g, g, z), z)', to: '(select(0.0, 1.0, valid) / pmul(g, g, z))' },
  'align-root': { kernel: 'align', file: 'align.wgsl', from: 'd[a] = divCR(1.0, pinSqrt(hs[a][a], z), z);', to: 'd[a] = divCR(1.0, sqrt(hs[a][a]), z);' },
  'align-solve-quotient': { kernel: 'align', file: 'align.wgsl', from: 'hs[a][c] = divCR(v, l, z);', to: 'hs[a][c] = v / l;' },
  'align-mean': { kernel: 'align', file: 'align.wgsl', from: 'mean = divOdd(mean, m);', to: 'mean = mean / f32(m);' },
  // (pin1 step 5, step 4's review K2) a deterministic quotient that is not the exact one: seen only by the solves whose
  // diagonals are 2^20 or more apart (the damping 1e-6 of the mean is then of the small diagonal's size)
  'align-mean-divn': { kernel: 'align', file: 'align.wgsl', from: 'mean = divOdd(mean, m);', to: 'mean = divN(mean, wholeP(m, z), z);' },
  'align-order': {
    kernel: 'align', file: 'align.wgsl',
    from: 'rows[r] = add3(add3(add3(mul3(stack(ix - 1, iy - 1 + r), wx.x, z), mul3(stack(ix, iy - 1 + r), wx.y, z), z),\n      mul3(stack(ix + 1, iy - 1 + r), wx.z, z), z), mul3(stack(ix + 2, iy - 1 + r), wx.w, z), z);',
    to: 'rows[r] = add3(add3(mul3(stack(ix - 1, iy - 1 + r), wx.x, z), mul3(stack(ix, iy - 1 + r), wx.y, z), z),\n      add3(mul3(stack(ix + 1, iy - 1 + r), wx.z, z), mul3(stack(ix + 2, iy - 1 + r), wx.w, z), z), z);',
  },
  'align-blocks': { kernel: 'align', file: 'align.wgsl', from: 's = padd(s, partial[(j * call.blocks + b) * 20u + li], z);', to: 's = padd(s, partial[(j * call.blocks + call.blocks - 1u - b) * 20u + li], z);' },
  'normal-fused': { kernel: 'normal', file: 'normal.wgsl', from: '(*s)[4] = pin4((*s)[4] + pin4(vec4f(b, c, d, w) * vec4f(r), z), z);', to: '(*s)[4] = pin4(fma(vec4f(b, c, d, w), vec4f(r), (*s)[4]), z);' },
  'normal-order': {
    kernel: 'normal', file: 'normal.wgsl',
    from: 'for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {\n    if (lane < stride) {',
    to: 'for (var stride = 1u; stride < LANES; stride *= 2u) {\n    if (lane % (2u * stride) == 0u) {',
  },
}

const POWERS = ['default', 'low-power'] as const
const KERNELS = ['fft', 'peaks', 'maps', 'luma', 'align', 'normal'] as const
type Kernel = typeof KERNELS[number]
/** the least words a kernel writes (a run that compares fewer proves less than this test says) */
const LEAST: Record<Kernel, number> = { fft: 1_000_000, peaks: 1000, maps: 1_000_000, luma: 1_000_000, align: 100_000, normal: 10_000 }
const planted = process.env.CADENCE_PLANT ? PLANTS[process.env.CADENCE_PLANT] : undefined
if (process.env.CADENCE_PLANT && !planted) throw new Error(`no plant ${process.env.CADENCE_PLANT}: ${Object.keys(PLANTS).join(', ')}`)

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) }, 180_000)
afterAll(async () => { await close?.() })

describe('the plants', () => {
  it('are each in the source they plant into', () => {
    for (const [name, p] of Object.entries(PLANTS)) {
      const text = readFileSync(join(import.meta.dirname, '..', 'src', 'wgsl', p.file), 'utf8')
      expect(text.includes(p.from), name).toBe(true)
    }
  })
})

describe.for(POWERS)('the pinned kernels\' words on %s', (power) => {
  it.for(KERNELS)('%s: every word the model\'s', async (kernel) => {
    const plant = planted?.kernel === kernel ? planted : undefined
    const r = await call(page, 'kernelWords', [power, kernel, plant], 240_000)
    writeResult(`kernel-words-${kernel}-${power}${plant ? `-${process.env.CADENCE_PLANT}` : ''}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.words).toBeGreaterThan(LEAST[kernel])
    expect({ apart: r.apart, first: r.first }).toEqual({ apart: 0, first: [] })
    if ('odd' in r) {
      // divOdd and divCR of the same sum by the same count: both correctly rounded, so the same bits
      for (const v of Object.values(r.odd as Record<string, { apart: number, oddOff: number, crOff: number }>)) expect(v).toEqual({ apart: 0, oddOff: 0, crOff: 0 })
    }
    if ('against' in r) expect(r.against).toEqual({ cases: 1 << 20, apart: 0, off: 0 })
  })
})

if (process.env.CADENCE_COST === '1') describe.for(POWERS)('the kinds\' cost on %s (written, not held)', (power) => {
  it('the kernel files of the library against those of CADENCE_COST_BEFORE, in turn', async () => {
    const rev = process.env.CADENCE_COST_BEFORE ?? '9c83a9b'
    const web = join(import.meta.dirname, '..')
    const before = Object.fromEntries(['fft.wgsl', 'peaks.wgsl', 'maps.wgsl', 'normal.wgsl', 'align.wgsl'].map((f) => [f, execFileSync('git', ['-C', web, 'show', `${rev}:web/src/wgsl/${f}`], { encoding: 'utf8' })]))
    const runs = Number(process.env.CADENCE_COST_RUNS ?? 7)
    const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!
    const now: Record<string, number[]> = {}, then: Record<string, number[]> = {}
    for (let round = 0; round < 3; round++) {
      for (const [texts, into] of [[before, then], [{}, now]] as const) {
        const r = await call(page, 'kernelCost', [power, runs, texts], 600_000)
        expect(r.timestamps).toBe(true)
        for (const [k, ms] of Object.entries(r.kinds)) (into[k] ??= []).push(...ms)
      }
    }
    const kinds = Object.fromEntries(Object.keys(now).map((k) => [k, { before: median(then[k]!), after: median(now[k]!), ratio: median(now[k]!) / median(then[k]!), runs: now[k]!.length }]))
    writeResult(`kernel-cost-${power}.json`, { power, rev, kinds, before: then, after: now })
  }, 1_800_000)
})
