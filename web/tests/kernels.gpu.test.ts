/// <reference types="node" />
import type { Page } from 'playwright'

import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'
import { call, onBoth, openHarness, writeResult } from './rig.ts'

// (pin1, step 3) The kernel words: each pinned kernel (src/wgsl/fft.wgsl's passes, crossCols and windowMeans; peaks.wgsl's
// tiles, vertex and merge; maps.wgsl; luma16P in luma32.wgsl, i420.wgsl and small.wgsl), as the library compiles it, on
// made-up inputs, every word it writes equal to the host model of harness/kernel-model.ts (operation by operation on
// harness/pinned-model.ts). The model is the same on every machine, so a card that passes gives the same words as every other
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
// - a point of a block left out or made twice by the order of its terms, and a term that a compiler fuses otherwise since
//   it goes through the block's memory (Firefox on a Mac): every sum of the tracks' alignments (measure.wgsl) against the
//   same shader with each term added as soon as it is made, over nine lists. Check both words of the step's update.
// (pin1, step 5) pairs.wgsl (prepRange, prepAround also with FULL_LUMA, energies, decisive, rbest, okKeys, ranks)
// and identity.wgsl with interval.wgsl (reading, bound), on a made-up pair of frames (B is A moved by 3.25, -1.5 pixels)
// and five candidates:
// - a split fma in the bilinear read (mix4P) or a fused or regrouped sum: drawn frames and places, so every weight,
//   corner and product has full significands; the old mix4 against mix4P on 2^20 drawn reads (written, not held);
// - a plain quotient or a fused 1 + q^2 in the energies and the bound: r > 0 at most points under four of the five
//   candidates, and every cell's energy compared;
// - a regrouped or plainly divided 3 x 3 mean: the means table of every pixel (counts 4, 6, 9);
// - a fused place under a similarity: two similarities whose six numbers have full significands;
// - a reordered or fused sum of squares in decisive: made-up means whose every cell's sum lies on told or the f32 above.
// CADENCE_PLANT=<name> plants one fault of PLANTS (one named call replaced by the plain operation, or an operand order
// changed) into the module the card compiles: the test must then fail (the red runs of web/NOTES.md, 20 Dec 2026).
// (pin1, step 5c) `barrier`: the barrier's shapes (harness/kernel-model.ts BARRIER_SHAPES), where a compiler folds a
// pinned operation away (0 + x on a sum's first step from the literal 0.0, alone and in decisive's loop of 16; x * 1.0;
// x - 0.0; normal.wgsl's lanes times 1.0; a written pin of a pinned product), each on 16,384 drawn cases where a fused
// product and sum gives another f32 than the model: so a card that cancels two barriers there and fuses differs in
// every case of the shape (each shape's `fused` count says how many equal the fused form: written, not held).

type Plant = { file: string, from: string, to: string }
const PLANTS: Record<string, { kernel: Kernel } & Plant> = {
  'fft-repeated-row': { kernel: 'fft', file: 'drag.wgsl', from: 'map0 == map1 && y0 == y1', to: 'map0 == map1' },
  'fft-direction-map': { kernel: 'fft', file: 'drag.wgsl', from: 'let ob = drag.mapB + tileAt(drag.t0 + j);', to: 'let ob = tileAt(drag.t0 + j);' },
  'fft-direction-record': { kernel: 'fft', file: 'drag.wgsl', from: 'rec[drag.rec + (drag.t0 + j) * RECW + 21u + r]', to: 'rec[(drag.t0 + j) * RECW + 21u + r]' },
  'fft-direction': { kernel: 'fft', file: 'drag.wgsl', from: 'touched += detailCounts(d, before);', to: 'touched += detailCounts(before, d);' },
  'fft-direction-start': { kernel: 'fft', file: 'drag.wgsl', from: '(row & ~mask) * 8u', to: '(row & ~mask) * 4u' },
  'fft-direction-wrap': { kernel: 'fft', file: 'drag.wgsl', from: 'vec4f(a.yzw, b.x)', to: 'vec4f(a.yzw, a.x)' },
  'fft-across-row': { kernel: 'fft', file: 'drag.wgsl', from: '(fourRows(y) + TS + 1u - centre)', to: '(fourRows(y) + TS + 2u - centre)' },
  'fft-across-max': { kernel: 'fft', file: 'drag.wgsl', from: 'max(h.z, h.w)', to: 'max(h.y, h.w)' },
  'fft-tile-order': { kernel: 'fft', file: 'drag.wgsl', from: 'halves(v[1], v[3], half, z)', to: 'halves(v[3], v[1], half, z)' },
  'fft-row-tail': { kernel: 'fft', file: 'fft.wgsl', from: 'g + 2u * stride < 2u * pairs()', to: 'g + 2u * stride < batch.bins' },
  'fft-row-order': { kernel: 'fft', file: 'fft.wgsl', from: 'mirroredAt(row, next, x + N / 4u)', to: 'mirroredAt(row, next, x + N / 2u)' },
  'scale-tail': { kernel: 'fft', file: 'fft.wgsl', from: 'let b = lines[y];', to: 'let b = lines[select(y, 0u, k == 4u)];' },
  'fft-root': { kernel: 'fft', file: 'fft.wgsl', from: 'pinSqrt(padd(pmul(c.x, c.x, z), pmul(c.y, c.y, z), z), z)', to: 'sqrt(padd(pmul(c.x, c.x, z), pmul(c.y, c.y, z), z))' },
  'fft-quotient': { kernel: 'fft', file: 'fft.wgsl', from: 'divCR(1.0, mag, z)', to: '(1.0 / mag)' },
  'fft-fused': { kernel: 'fft', file: 'fft.wgsl', from: 'return on(products(a, b, z), z);', to: 'return pin4(fma(a, vec4f(b.x), products(a, b, z).q), z);' },
  'fft-order': { kernel: 'fft', file: 'fft.wgsl', from: 'sumTwo(sumTwo(sumThree(a, b, c, z), d, z), e, z)', to: 'sumTwo(a, sumTwo(b, sumTwo(c, sumTwo(d, e, z), z), z), z)' },
  // (pin1 step 4, step 3's verifier P7) one factor 2 left in divOdd's odd part
  'odd-even-part': { kernel: 'fft', file: 'arithmetic.wgsl', from: '  let k = countTrailingZeros(n);', to: '  let k = max(countTrailingZeros(n), 1u) - 1u;' },
  'fft-mean-rows': { kernel: 'fft', file: 'fft.wgsl', from: 'rowSums[y + 6u], rowSums[y + 7u]', to: 'rowSums[y + 7u], rowSums[y + 6u]' },
  'maps-interior': { kernel: 'maps', file: 'maps.wgsl', from: 'divOdd(s[k], 81u)', to: 'divOdd(s[k], 80u)' },
  'maps-zoom-last': { kernel: 'maps', file: 'maps.wgsl', from: 'places[ix + 3u]', to: 'places[ix + 2u]' },
  'fft-mean': { kernel: 'fft', file: 'fft.wgsl', from: 'divOdd(s, batch.h * batch.w)', to: '(s / f32(batch.h * batch.w))' },
  // the machine2 form: ((x + vx) + w/2) - w/2 in plain sums along x, which a compiler may fold
  'peak-tie': { kernel: 'peaks', file: 'peaks.wgsl', from: 'if (better(heights[j].x, indices[j].x, heights[li].x, indices[li].x))', to: 'if (heights[j].x >= heights[li].x)' },
  'peak-pair': { kernel: 'peaks', file: 'peaks.wgsl', from: 'p.i.xzwy', to: 'p.i.xzyw' },
  'peak-merge': { kernel: 'peaks', file: 'peaks.wgsl', from: '((h == a.h) & (i < a.i))', to: '((h == a.h) & (i > a.i))' },
  'peak-last': { kernel: 'peaks', file: 'peaks.wgsl', from: 'if (li < peaks.tiles)', to: 'if (li < peaks.tiles && li < 253u)' },
  'peaks-fold': {
    kernel: 'peaks', file: 'peak-axis.wgsl',
    from: `var t = padd(padd(wholeP(at, z), delta, z), half, z);
  if (t >= extent) { t = padd(t, -extent, z); }
  return padd(t, -half, z);`,
    to: `var t = (wholeP(at, z) + delta) + half;
  if (t >= extent) { t = t - extent; }
  return t - half;`,
  },
  'peaks-quotient': { kernel: 'peaks', file: 'peak-axis.wgsl', from: 'divCR(padd(lo, -hi, z), min(pmul(2.0, d, z), tiny), z)', to: '(padd(lo, -hi, z) / min(pmul(2.0, d, z), tiny))' },
  'peaks-order': { kernel: 'peaks', file: 'peak-axis.wgsl', from: 'padd(padd(lo, -pmul(2.0, mid, z), z), hi, z)', to: 'padd(lo, padd(-pmul(2.0, mid, z), hi, z), z)' },
  'scale-tie': { kernel: 'fft', file: 'fft.wgsl', from: 'y == x && b.y < a.y', to: 'y == x && b.y > a.y' },
  'scale-reverse': { kernel: 'fft', file: 'fft.wgsl', from: 'select(v.yx, v, above < below)', to: 'v' },
  'maps-mean': { kernel: 'maps', file: 'maps.wgsl', from: '-divOdd(s[k], (r1 - r0 + 1u) * cols)', to: '-(s[k] / f32((r1 - r0 + 1u) * cols))' },
  'maps-unfused': { kernel: 'maps', file: 'maps.wgsl', from: 'acc = fmaP(src[y0 * w + x1], pmul(east, north, z), acc, z);', to: 'acc = padd(pmul(src[y0 * w + x1], pmul(east, north, z), z), acc, z);' },
  'maps-order': { kernel: 'maps', file: 'maps.wgsl', from: 'padd(padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), frameAt(x, y + 1u), z), frameAt(x + 1u, y + 1u), z)', to: 'padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), padd(frameAt(x, y + 1u), frameAt(x + 1u, y + 1u), z), z)' },
  'luma-order': { kernel: 'luma', file: 'arithmetic.wgsl', from: 'return padd(padd(red, green, z), blue, z);', to: 'return padd(red, padd(green, blue, z), z);' },
  'luma-restore-sign': { kernel: 'luma', file: 'i420.wgsl', from: 'return approx + ((extra + 32768u - approx) & 65535u) - 32768u;', to: 'return approx + ((extra - approx) & 65535u);' },
  'luma-fused': { kernel: 'luma', file: 'arithmetic.wgsl', from: 'return padd(padd(red, green, z), blue, z);', to: 'return padd(fma(wholeP(rg >> 16u, z), weights.y, red), blue, z);' },
  // (pin1, step 4) align.wgsl and normal.wgsl
  // the cubic weight's second product and sum, ((A x - 5A) x + 8A), written as one fma, and as plain arithmetic that a
  // compiler may fuse (the study's AMD fusion of prod(A, x, zero) + constant). Its first, A x - 5A, is no plant: x = t + 1
  // has the bits of the place below the integer only, so A x is exact wherever the place is 1 or more (web/NOTES.md)
  'align-fused': { kernel: 'align', file: 'align.wgsl', from: 'padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z)', to: 'fma(padd(pmul(-0.75, x, z), 3.75, z), x, -6.0)' },
  'align-unpinned': { kernel: 'align', file: 'align.wgsl', from: 'padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z)', to: '(padd(pmul(-0.75, x, z), 3.75, z) * x - 6.0)' },
  'align-quotient': { kernel: 'align', file: 'align.wgsl', from: 'divCR(select(0.0, 1.0, valid), pmul(g, g, z), z)', to: '(select(0.0, 1.0, valid) / pmul(g, g, z))' },
  'align-point': { kernel: 'align', file: 'align.wgsl', from: 'return mask[i] >> 13u;', to: 'return mask[i] >> 14u;' },
  'align-last-bit': { kernel: 'align', file: 'align.wgsl', from: 'mask[i] & 0x1fffu', to: 'mask[i] & 0x0fffu' },
  'align-neighbours': { kernel: 'align', file: 'align.wgsl', from: 'rowBits(above, x)', to: 'rowBits(p, x)' },
  'align-row': { kernel: 'align', file: 'align.wgsl', from: 'p / 480u, call.w == 480u', to: 'p / 960u, call.w == 480u' },
  'align-root': { kernel: 'align', file: 'align.wgsl', from: 'divCR(1.0, pinSqrt(diag, z), z)', to: 'divCR(1.0, sqrt(diag), z)' },
  'align-raw-brightness': {
    kernel: 'align', file: 'align.wgsl',
    from: 'padd(job.six1.z, brightness, z)', to: 'padd(job.six1.z, select(brightness, step[4], iter.it == 1u), z)',
  },
  'align-raw-third': {
    kernel: 'align', file: 'align.wgsl',
    from: 'padd(job.six1.z, third, z)', to: 'padd(job.six1.z, select(third, step[2], iter.it == 1u), z)',
  },
  'align-solve-quotient': { kernel: 'align', file: 'align.wgsl', from: 'divCR(select(v, rhs[a], a == c), hs[c][c], z)', to: 'select(v, rhs[a], a == c) / hs[c][c]' },
  'align-mean': { kernel: 'align', file: 'align.wgsl', from: 'mean = divOdd(mean, m);', to: 'mean = mean / f32(m);' },
  // (pin1 step 5, step 4's review K2) a deterministic quotient that is not the exact one: seen only by the solves whose
  // diagonals are 2^20 or more apart (the damping 1e-6 of the mean is then of the small diagonal's size)
  'align-mean-divn': { kernel: 'align', file: 'align.wgsl', from: 'mean = divOdd(mean, m);', to: 'mean = divN(mean, wholeP(m, z), z);' },
  'align-order': { kernel: 'align', file: 'align.wgsl', from: 'return padd(padd(padd(q.x, q.y, z), q.z, z), q.w, z);', to: 'return padd(padd(q.x, q.y, z), padd(q.z, q.w, z), z);' },
  'align-blocks': { kernel: 'align', file: 'align.wgsl', from: 's = padd(s, partial[(j * call.blocks + b) * 20u + li], z);', to: 's = padd(s, partial[(j * call.blocks + call.blocks - 1u - b + call.blocks / 8u * 8u) * 20u + li], z);' },
  'align-eight': { kernel: 'align', file: 'align.wgsl', from: 's = padd(s, value2, z);\n      s = padd(s, value3, z);', to: 's = padd(s, value3, z);\n      s = padd(s, value2, z);' },
  'align-forward': { kernel: 'align', file: 'align.wgsl', from: 'hs[a][c - 1u], rhs[c - 1u]', to: 'hs[a][c - 1u], rhs[a]' },
  'align-scale-order': { kernel: 'align', file: 'align.wgsl', from: 'pmul(pmul(value, scales[row], z), scales[col], z)', to: 'pmul(pmul(value, scales[col], z), scales[row], z)' },
  'normal-fused': { kernel: 'normal', file: 'normal.wgsl', from: '(*s)[4] = pin4((*s)[4] + pin4(vec4f(b, c, d, w) * vec4f(r), z), z);', to: '(*s)[4] = pin4(fma(vec4f(b, c, d, w), vec4f(r), (*s)[4]), z);' },
  'normal-order': {
    kernel: 'normal', file: 'normal.wgsl',
    from: 'let even = pin4(cells[k] + cells[k + 2u * step], z);\n  let odd = pin4(cells[k + step] + cells[k + 3u * step], z);',
    to: 'let even = pin4(cells[k] + cells[k + step], z);\n  let odd = pin4(cells[k + 2u * step] + cells[k + 3u * step], z);',
  },
  // the tracks' sums, unpinned, against their own words with the terms made in the list's order
  'measure-perspective': { kernel: 'measure', file: 'measure.wgsl', from: 'if (d == 1.0 && abs(x)', to: 'if (d == d && abs(x)' },
  'measure-tail': { kernel: 'measure', file: 'measure.wgsl', from: '(head[2] + BLOCK - 1u) / BLOCK', to: 'head[2] / BLOCK' },
  'measure-last-block': { kernel: 'measure', file: 'measure.wgsl', from: 'let blocks = min(128u,', to: 'let blocks = min(127u,' },
  'measure-tie': { kernel: 'measure', file: 'measure.wgsl', from: 'dfGt(dfAbs(grid[k][c]), dfAbs(grid[p][c]))', to: '!dfGt(dfAbs(grid[p][c]), dfAbs(grid[k][c]))' },
  'measure-pivot': { kernel: 'measure', file: 'measure.wgsl', from: 'select(row, c, row == p)', to: 'row' },
  'measure-product': { kernel: 'measure', file: 'measure.wgsl', from: 'total[c + 6u]', to: 'total[c + 3u]' },
  'measure-four': { kernel: 'measure', file: 'measure.wgsl', from: 'partial[at + 60u]', to: 'partial[at + 40u]' },
  'measure-centre': { kernel: 'measure', file: 'measure.wgsl', from: 'dfMul(xy, cy)', to: 'dfMul(yx, cy)' },
  'measure-samples': { kernel: 'measure', file: 'measure.wgsl', from: 'second[index]', to: 'second[index ^ 1u]' },
  'measure-short': { kernel: 'measure', file: 'measure.wgsl', from: 'let down = (count + across - 1u) / across;', to: 'let down = count / across;' },
  // (pin1, step 5) pairs.wgsl, identity.wgsl and interval.wgsl, and the twins in arithmetic.wgsl
  'quantile-prefix': { kernel: 'pairs', file: 'select.wgsl', from: 'paired && state[0].prefix == state[1].prefix', to: 'paired' },
  'noise-radius': { kernel: 'pairs', file: 'pairs.wgsl', from: 'max(g.y, 2u) - 2u', to: 'max(g.y, 1u) - 1u' },
  'noise-gains': { kernel: 'pairs', file: 'pairs.wgsl', from: 'countOneBits(missed & fits)', to: 'countOneBits(fits)' },
  'pairs-quotient': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: '(pmul(r, r, z) / padd(1.0, pmul(q, q, z), z))' },
  'pairs-energy-fused': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: 'divCR(pmul(r, r, z), fma(q, q, 1.0), z)' },
  'direct-proof': { kernel: 'pairs', file: 'pairs.wgsl', from: '((valid >> p) & 1u) << 14u', to: '((valid >> p) & 1u) << 13u' },
  'direct-comparison': { kernel: 'pairs', file: 'pairs.wgsl', from: 'min(still, moving)', to: 'max(still, moving)' },
  'direct-histogram': { kernel: 'pairs', file: 'pairs.wgsl', from: 'sum += matches[i];', to: 'sum += matches[i & 31u];' },
  'pairs-direct': { kernel: 'pairs', file: 'pairs.wgsl', from: 'outside(value, pl.sx, pl.sy, z)', to: 'outside(value, pl.sx, floor(pl.sy), z)' },
  'pairs-inside': { kernel: 'pairs', file: 'pairs.wgsl', from: 'proof >> (13u + slot)', to: 'proof >> (14u + slot)' },
  'pairs-interior-mean': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divOdd(s.x, 9u)', to: 'divOdd(s.x, 8u)' },
  'pairs-mean': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divOdd(s.x, h * select(3u, 2u, left))', to: '(s.x / f32(h * select(3u, 2u, left)))' },
  'pairs-reuse': { kernel: 'pairs', file: 'pairs.wgsl', from: 'bits &= ~1u | identity;', to: 'bits &= ~1u;' },
  'decisive-sample': { kernel: 'pairs', file: 'pairs.wgsl', from: 'unique || separated', to: 'separated' },
  'decisive-cell': { kernel: 'pairs', file: 'pairs.wgsl', from: 'unique || separated', to: 'unique' },
  'decisive-equal': { kernel: 'pairs', file: 'pairs.wgsl', from: 'second > pmul(2.0, least, z)', to: 'second >= pmul(2.0, least, z)' },
  'decisive-distinct': { kernel: 'pairs', file: 'pairs.wgsl', from: 'second = min(second, max(least, score));', to: 'if (score != least) { second = min(second, max(least, score)); }' },
  'decisive-runner': { kernel: 'pairs', file: 'pairs.wgsl', from: 'max(least, score)', to: 'min(least, score)' },
  'pairs-status': { kernel: 'pairs', file: 'pairs.wgsl', from: 'pk != 0u || v != allValid', to: 'v != allValid' },
  'pairs-order': {
    kernel: 'pairs', file: 'pairs.wgsl',
    from: 's = pin4(s + bc, z);\n      s = pin4(s + vec4f(bc.y, select(bc.z, 0.0, tail), bc.w, select(ad.y, 0.0, right)), z);',
    to: 's = pin4(s + vec4f(bc.y, select(bc.z, 0.0, tail), bc.w, select(ad.y, 0.0, right)), z);\n      s = pin4(s + bc, z);',
  },
  'pairs-place-fused': { kernel: 'pairs', file: 'pairs.wgsl', from: 'padd(padd(pmul(c.six0.x, u, z), pmul(c.six0.y, v, z), z), c.six0.z, z)', to: 'fma(c.six0.x, u, fma(c.six0.y, v, c.six0.z))' },
  // (step 5 repair, review K1) decisive's sum of squares reaches a word only through its comparison with told in a cell a
  // candidate wins: seen on the made-up means whose sums lie on told (harness/kernels.ts decisiveEdge), in reverse order
  // and with fused squares
  'pairs-sumsq-order': { kernel: 'pairs', file: 'pairs.wgsl', from: 'let d = padd(means[16u * c + p][lo], -means[16u * c + p][hi], z);', to: 'let d = padd(means[16u * c + 15u - p][lo], -means[16u * c + 15u - p][hi], z);' },
  'pairs-sumsq-fused': { kernel: 'pairs', file: 'pairs.wgsl', from: 's = padd(s, pmul(d, d, z), z);', to: 's = fma(d, d, s);' },
  'pairs-halfp': { kernel: 'pairs', file: 'arithmetic.wgsl', from: 'return u32(round(pmul(x, 16777216.0, z)));', to: 'return u32(floor(pmul(x, 16777216.0, z)));' },
  'mix4-split': { kernel: 'pairs', file: 'arithmetic.wgsl', from: 'acc = fmaP(ne, b.ne, acc, z);', to: 'acc = padd(pmul(ne, b.ne, z), acc, z);' },
  'mix4-split-identity': { kernel: 'identity', file: 'arithmetic.wgsl', from: 'acc = fmaP(ne, b.ne, acc, z);', to: 'acc = padd(pmul(ne, b.ne, z), acc, z);' },
  'interval-edge': { kernel: 'identity', file: 'interval.wgsl', from: 'let low = max(first, 1u) - 1u;', to: 'let low = first;' },
  'sample-grid': { kernel: 'measure', file: 'measure.wgsl', from: 'rows[n + grid] * (y % call.cell)', to: '0u' },
  'identity-order': { kernel: 'identity', file: 'identity.wgsl', from: 'dy * 64u + li * CELL + dx', to: 'dy * 64u + li * CELL + (3u - dx)' },
  'identity-quotient': { kernel: 'identity', file: 'identity.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: '(pmul(r, r, z) / padd(1.0, pmul(q, q, z), z))' },
  'identity-fused': { kernel: 'identity', file: 'identity.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: 'divCR(pmul(r, r, z), fma(q, q, 1.0), z)' },
  // (pin1, step 5b) fmaP's fma as a plain product and sum (which a card may fuse back into its fma, or not), and as a
  // product rounded alone before the sum (a split fma). On this Mac's GPU the plain forms give 0 words apart (its compiler
  // fuses a * b + c into a true fma): only the lint refuses them there (tests/wgsl/lint.test.ts, "fmaP's fma as a plain
  // product and sum"); the split is red
  'fused-plain': { kernel: 'maps', file: 'arithmetic.wgsl', from: 'return pin(fma(a, b, c), z);', to: 'return pin(a * b + c, z);' },
  'fused-plain-pairs': { kernel: 'pairs', file: 'arithmetic.wgsl', from: 'return pin(fma(a, b, c), z);', to: 'return pin(a * b + c, z);' },
  'fused-split': { kernel: 'maps', file: 'arithmetic.wgsl', from: 'return pin(fma(a, b, c), z);', to: 'return padd(pmul(a, b, z), c, z);' },
  // (pin1, step 5c) no barrier at all: pin returns x, so every shape is a plain product and sum, which this Mac's compiler
  // fuses (step 5b): the shapes' cover on a card that fuses
  'barrier-none': { kernel: 'barrier', file: 'arithmetic.wgsl', from: 'fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }', to: 'fn pin(x: f32, z: f32) -> f32 { return x; }' },
  // (pin1, step 5c) the barrier an XOR again, as before this step (pin, pin3 and pin4): the shapes where this card's
  // compiler cancels two barriers and fuses are red (the test's red at the commit before the OR, at this commit)
  'barrier-xor': {
    kernel: 'barrier', file: 'arithmetic.wgsl',
    from: `fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }
fn pmul(a: f32, b: f32, z: f32) -> f32 { return pin(a * b, z); }
fn padd(a: f32, b: f32, z: f32) -> f32 { return pin(a + b, z); }
fn pin3(x: vec3f, z: f32) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(x) | vec3u(bitcast<u32>(z))); }
fn pin4(x: vec4f, z: f32) -> vec4f { return bitcast<vec4f>(bitcast<vec4u>(x) | vec4u(bitcast<u32>(z))); }`,
    to: `fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(z)); }
fn pmul(a: f32, b: f32, z: f32) -> f32 { return pin(a * b, z); }
fn padd(a: f32, b: f32, z: f32) -> f32 { return pin(a + b, z); }
fn pin3(x: vec3f, z: f32) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(x) ^ vec3u(bitcast<u32>(z))); }
fn pin4(x: vec4f, z: f32) -> vec4f { return bitcast<vec4f>(bitcast<vec4u>(x) ^ vec4u(bitcast<u32>(z))); }`,
  },
}

const KERNELS = ['fft', 'peaks', 'maps', 'luma', 'align', 'normal', 'measure', 'pairs', 'identity', 'barrier'] as const
type Kernel = typeof KERNELS[number]
/** the least words a kernel writes (a run that compares fewer proves less than this test says) */
const LEAST: Record<Kernel, number> = { fft: 1_000_000, peaks: 1000, maps: 1_000_000, luma: 1_000_000, align: 100_000, normal: 10_000, measure: 30_000, pairs: 5_000_000, identity: 1_000_000, barrier: 300_000 }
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

onBoth('the pinned kernels\' words', (power) => {
  it.for(KERNELS)('%s: every word the model\'s', async (kernel) => {
    const plant = planted?.kernel === kernel ? planted : undefined
    const r = await call(page, 'kernelWords', [power, kernel, plant], 240_000)
    writeResult(`kernel-words-${kernel}-${power}${plant ? `-${process.env.CADENCE_PLANT}` : ''}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.words).toBeGreaterThan(LEAST[kernel])
    expect({ apart: r.apart, first: r.first }).toEqual({ apart: 0, first: [] })
    if (kernel === 'luma') {
      const n = 1920 * 1080
      expect(r.stages['luma correction boundaries']).toMatchObject({ words: 45314, apart: 0 })
      for (const key of ['I420 8', 'I420 10', 'RGB']) {
        expect(r.stages[`${key} packed luma`]).toMatchObject({ words: n, apart: 0 })
        expect(r.stages[`${key} restored link`]).toMatchObject({ words: n, apart: 0 })
        if (key === 'RGB') continue
        expect(r.stages[`${key} ordinary link`]).toMatchObject({ words: n, apart: 0 })
        expect(r.stages[`${key} ordinary half`]).toMatchObject({ words: n / 2, apart: 0 })
        expect(r.stages[`${key} cut slots`]).toMatchObject({ words: 3 * n / 16 * 3 / 2, apart: 0 })
      }
    }
    if (kernel === 'peaks') {
      expect(r.stages['tiles 270x480 keep 2']).toMatchObject({ words: 3 * 64 * 2 * 2, apart: 0 })
      expect(r.stages['tiles 135x960 keep 3']).toMatchObject({ words: 3 * 64 * 3 * 2, apart: 0 })
      expect(r.stages['tiles 540x960 keep 4']).toMatchObject({ words: 254 * 4 * 2, apart: 0 })
      expect(r.stages['merge 540x960 keep 4']).toMatchObject({ words: 4 * 4, apart: 0 })
    }
    if (kernel === 'measure') {
      expect(r.stages['sample counts']).toMatchObject({ words: 9, apart: 0 })
      expect(r.stages['partial sampled luma']!.words).toBeGreaterThan(122000)
      expect(r.stages['sampled luma']).toMatchObject({ words: 4 * 131072, apart: 0 })
      expect(r.stages['pivot similarity state']).toMatchObject({ words: 20, apart: 0 })
      expect(r.stages['pivot translation state']).toMatchObject({ words: 20, apart: 0 })
      expect(r.stages['projective similarity state']).toMatchObject({ words: 20, apart: 0 })
      expect(r.stages['full translation job']).toMatchObject({ words: 20, apart: 0 })
      expect(r.stages['last similarity state']).toMatchObject({ words: 20, apart: 0 })
    }
    if (kernel === 'identity') {
      for (const i of [0, 1, 2]) expect(r.stages[`identity energy ${i}`]).toMatchObject({ words: 32400, apart: 0 })
      expect(r.stages.failures).toMatchObject({ words: 2, apart: 0 })
    }
    if (kernel === 'pairs') {
      for (const other of [1, 3]) {
        expect(r.stages[`direct ${other} energy`]).toMatchObject({ words: 2 * 32400, apart: 0 })
        expect(r.stages[`direct ${other} table`]).toMatchObject({ words: 4, apart: 0 })
        expect(r.stages[`direct ${other} matches`]).toMatchObject({ words: 960 * 540, apart: 0 })
      }
      expect(r.stages['decisive thresholds']).toMatchObject({ words: 4 * 960, apart: 0 })
      expect(r.stages['decisive winners']).toMatchObject({ words: 3, apart: 0 })
      expect(r.stages['matches after reuse']).toMatchObject({ words: 960 * 540, apart: 0 })
      expect(r.stages['matches before pruning']).toMatchObject({ words: 960 * 540, apart: 0 })
      expect(r.stages.quantile).toMatchObject({ words: 10, apart: 0 })
    }
    if (kernel === 'fft') {
      for (const w of [480, 960]) {
        expect(r.stages[`rowsForward ${w}`]).toMatchObject({ words: 3 * (w + 4), apart: 0 })
        expect(r.stages[`rowsInverse ${w}`]).toMatchObject({ words: 3 * w, apart: 0 })
      }
      expect(r.stages['detail row reads']).toMatchObject({ words: 12, apart: 0 })
      expect(r.stages['packed reversal rows']).toMatchObject({ words: 14 * 256 * 65 * 4, apart: 0 })
      expect(r.stages['inverse groups']).toMatchObject({ words: 3, apart: 0 })
      expect(r.stages['reset bounds']).toMatchObject({ words: 4, apart: 0 })
      expect(r.stages['second inverse']).toMatchObject({ words: 6, apart: 0 })
      expect(r.stages['sparse peaks']).toMatchObject({ words: 22, apart: 0 })
      expect(r.stages['dense peaks']).toMatchObject({ words: 22, apart: 0 })
      expect(r.stages.across).toMatchObject({ words: 2 * 256 * 256, apart: 0 })
      expect(r.stages.directions).toMatchObject({ words: 66 * 3, apart: 0 })
      expect(r.stages.reversal).toMatchObject({ words: 32 * 256 * 4, apart: 0 })
      expect(r.stages.scalePeak).toMatchObject({ words: 112 * 4, apart: 0 })
      expect(r.stages.scaleColumns).toMatchObject({ words: 2 * 270 * 18 * 2, apart: 0 })
    }
    if (kernel === 'align') {
      for (const model of ['translation', 'similarity']) {
        expect(r.stages[`refine ${model} sums 0`]).toMatchObject({ words: 13 * 30 * 20, apart: 0 })
        for (const blocks of [8, 9]) expect(r.stages[`solve ${blocks} blocks ${model} 5`]).toMatchObject({ words: 8 * 8, apart: 0 })
        expect(r.stages[`brightness ${model}`]).toMatchObject({ words: 8, apart: 0 })
        const repeats = r.info.vendor === 'apple' ? 512 : 1
        expect(r.stages[`solve wide ${model} 0`]?.words).toBe(512 * 8 * repeats)
      }
    }
    if ('odd' in r) {
      // divOdd and divCR of the same sum by the same count: both correctly rounded, so the same bits
      for (const v of Object.values(r.odd as Record<string, { apart: number, oddOff: number, crOff: number }>)) expect(v).toEqual({ apart: 0, oddOff: 0, crOff: 0 })
    }
    if ('against' in r) expect(r.against).toEqual({ cases: 1 << 20, apart: 0, off: 0 })
    // (pin1, step 5) mix4P is the model's on every card; the old mix4 equals it only where the card's fma is a true fma
    // (written, `apart`, not held)
    if ('mix4' in r) expect((r.mix4 as { cases: number, off: number }).off).toBe(0)
    // (pin1, step 5b; step 5's verifier V1) the made-up means of decisive cover what they are for: every cell's sum
    // drawn onto told, and enough cells where the reversed sum and the fused squares cross it (24,271 and 20,297 at
    // 993a96d): with no draw, the sums are 0 and no plant of their order moves a word
    // (pin1, step 5c) every shape ran on all its cases
    if ('shapes' in r) for (const v of Object.values(r.shapes as Record<string, { cases: number }>)) expect(v.cases).toBe(16_384)
    if ('edge' in r) {
      const edge = r.edge as { hit: number, reversed: number, fused: number }
      expect(edge.hit).toBe(32_400)
      expect(edge.reversed).toBeGreaterThan(12_000)
      expect(edge.fused).toBeGreaterThan(12_000)
    }
  })

  // A read costs the small cards more than the sums made of it, and a double float place 400 steps.
  it('neighbouring points share their reads and their places', async () => {
    const r = await call(page, 'kernelReads', [power], 120_000)
    expect(r.uncaptured).toEqual([])
    // The four overlapping 3 by 3 ranges fit in one 4 by 4 square.
    expect(r.interval).toBe(16)
    // nine rows of three vectors and the middle one for four points, not 81 reads a point
    expect(r.highpass).toBeLessThan(28 / 4)
    // five rows of four vectors for eight points, not 26 reads a point; the two of the points alone where one peak is asked
    expect(r.four).toBe(20 / 8)
    expect(r.one).toBe(2 / 8)
    // one read of the picture for the three channels of two small pixels, not three
    expect(r.small).toBe(16 / 2)
    // five rows of three vectors and the middle one for four points
    expect(r.peaks).toBeLessThan(16.1 / 4)
    // the vectors of a block of 32 x 32 points and those around it, not 400 points for 256
    expect(r.tops).toBe(360 / 1024)
    expect(r.textureTiles).toEqual([0, 0xffffffff, 0])
    expect(r.texture).toBe((64 + 256 + 256) * 256 / 4)
    // At a vertical step, one predecessor and eight vectors per lane.
    expect(r.direction).toBe(16 * 128 * 9)
    // For eight pixels in two rows, five rows of both chroma planes and two or four luma words.
    expect(r.planes).toEqual([{ cut: 12, link: 12, restored: 8 }, { cut: 14, link: 14, restored: 8 }])
    // The outer groups read six vectors per row, the middle one eight. The two bands reach 28 and 21 source rows.
    expect(r.patch).toEqual({ reads: (6 + 8 + 6) * (28 + 21), most: [1, 2, 0, 3, 4, 5, 16], depth: 18, rows: [28, 28, 28] })
    expect(r.shift).toEqual({ reads: 23 * 23, rows: 16, samples: 16 * 16 })
    // Four workgroups, including the two partial axes. At scale 1.25 two columns need full reads.
    expect(r.zoom).toEqual([
      { reads: 4 * 25 * 25, different: 0, active: true },
      { reads: 4 * 25 * 25 + 2 * 21 * 64, different: 0, active: true },
      // The rotated grid misses on the left at 42 points and below at another 28.
      { reads: 4 * 25 * 25 + (42 + 28) * 64, different: 0, active: true },
    ])
    // sixteen places for the rows and columns of 256 cells
    expect(r.apart).toBe(135 * 16 / 32400)
    expect(r.turned).toBe(135 * 256 / 32400)
  })
})

onBoth('the experimental camera tracker', (power) => {
  it('keeps the ordered sums of each optical flow patch through signed cancellation', async () => {
    const r = await call(page, 'flowSums', [power])
    expect(r).toEqual({ words: 1792, differences: 0, errors: [] })
  })

  it('normalizes adjacent windows through partial tiles and an odd width', async () => {
    const r = await call(page, 'contrastTiles', [power])
    expect(r).toEqual({ pixels: 67 * 35, differences: 0, errors: [] })
  })

  it('counts a whole block and checks every valid three by three mask neighbourhood', async () => {
    const r = await call(page, 'gateWords', [power])
    expect(r).toEqual({ words: 9432, neighbours: 956 * 536, differences: 0, errors: [] })
  })

  it('keeps the tile means, masks and counts identical across the direct and shared reads', async () => {
    const r = await call(page, 'gateTiles', [power])
    expect(r.errors).toEqual([])
    expect(r.words).toEqual([3060, 16320, 4080, 16320])
    expect(r.same).toEqual([true, true, true, true])
  })

  it('cancels a uniform fade through the partial bottom tiles on both sampling paths', async () => {
    const r = await call(page, 'gateTiles', [power, true])
    expect(r.errors).toEqual([])
    const expected = { changed: 0, valid: 955 * 535 }
    expect(r.votes).toEqual([expected, expected])
  })

  it('follows a four-pixel pan and rejects a featureless repeat', async () => {
    const r = await call(page, 'fastPan', [power])
    expect(r.errors).toEqual([])
    // Keep the corner but reject the seed if either direction never solved.
    expect(r.markers.filter((_, i) => i % 4 >= 2)).toEqual([
      4, 4, 954, 535, 955, 0, 48, 0, 80, 0, 112, 0, 144, 0, 0, 0,
    ])
    expect(r.markers.slice(-4)).toEqual([0, 0, 0, 0])
    for (const i of [0, 4]) {
      expect(r.markers[i]).toBeCloseTo(4, 2)
      expect(r.markers[i + 1]).toBeCloseTo(0, 2)
    }
    expect(r.blank).toBe('repeat')
    expect(r.model).toBe('translation')
    expect(r.pairs).toBe(5)
    expect(r.path).toHaveLength(6)
    for (const [i, point] of r.path.entries()) {
      expect(Math.abs(point[0]! - i * 4)).toBeLessThan(0.25)
      expect(Math.abs(point[1]!)).toBeLessThan(0.25)
    }
  })
})
