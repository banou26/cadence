/// <reference types="node" />
import type { Page } from 'playwright'
import type { LinkSources } from '../harness/link-cost.ts'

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
// (pin1, step 5) pairs.wgsl (prepRange, prepAround also with FULL_LUMA, energies, decisive, gains, rbest, okKeys, ranks)
// and identity.wgsl with interval.wgsl (reading, bound), on a made-up pair of frames (B is A moved by 3.25, -1.5 pixels)
// and five candidates:
// - a split fma in the bilinear read (mix4P) or a fused or regrouped sum: drawn frames and places, so every weight,
//   corner and product has full significands; the old mix4 against mix4P on 2^20 drawn reads (written, not held);
// - a plain quotient or a fused 1 + q^2 in the energies and the bound: r > 0 at most points under four of the five
//   candidates, and every cell's energy compared;
// - a regrouped or plainly divided 3 x 3 mean: the means table of every pixel (counts 4, 6, 9);
// - a fused place under a similarity: two similarities whose six numbers have full significands;
// - a reordered or fused sum of squares in decisive: made-up means whose every cell's sum lies on told or the f32 above.
// The link tests compare the selected points, alignment sums, paired solve, coordinates, vote reductions,
// ownership and region updates. The track strip also covers the motion search and the stationary points.
// CADENCE_PLANT=<name> plants one fault of PLANTS (one named call replaced by the plain operation, or an operand order
// changed) into the module the card compiles: the test must then fail (the red runs of web/NOTES.md, 20 Dec 2026).
// CADENCE_COST=1 also times the transform's, the peaks', the maps', the zoom's, the refinement's, the pairs' and the
// bound's kinds against the kernel files of CADENCE_COST_BEFORE (git revisions, a comma list; (pin1, step 5b) 3651ace,
// step 4's last, and 6470417, before any pin, by default: step 5 timed against 3651ace and the twinless files, step 4
// against 9c83a9b, step 3 against 6470417), the library's in both modes of the switch, written to
// results/kernel-cost-<power>.json, not held.
// (pin1, step 5b) Every kernel runs in both modes of arithmetic.wgsl's switch (fmaP: the card's own fma, or fmaExact),
// against the one model. CADENCE_FUSED=exact (tests/rig.ts) sets the mode of the whole page's session (the other tests
// of gpu-local, the seeds' total), not of this test's kernel words.
// (pin1, step 5c) `barrier`: the barrier's shapes (harness/kernel-model.ts BARRIER_SHAPES), where a compiler folds a
// pinned operation away (0 + x on a sum's first step from the literal 0.0, alone and in decisive's loop of 16; x * 1.0;
// x - 0.0; normal.wgsl's lanes times 1.0; a written pin of a pinned product), each on 16,384 drawn cases where a fused
// product and sum gives another f32 than the model: so a card that cancels two barriers there and fuses differs in
// every case of the shape (each shape's `fused` count says how many equal the fused form: written, not held).

type Plant = { file: string, from: string, to: string }
const PLANTS: Record<string, { kernel: Kernel } & Plant> = {
  'tracks-cost': { kernel: 'tracks', file: 'tracks.wgsl', from: 'divCR(pmul(select(0.0, d, inside), d, z), padd(1.0, pmul(t, t, z), z), z)', to: 'pmul(select(0.0, d, inside), d, z) / padd(1.0, pmul(t, t, z), z)' },
  'tracks-order': { kernel: 'tracks', file: 'tracks.wgsl', from: 'padd(s, wsums[p][li], pr.zero)', to: 'padd(s, wsums[63u - p][li], pr.zero)' },
  'tracks-pooled': { kernel: 'tracks', file: 'tracks.wgsl', from: '4u * g.y + r), pr.zero);', to: '4u * g.y + 3u - r), pr.zero);' },
  'tracks-held': { kernel: 'tracks', file: 'tracks.wgsl', from: 'if (decisive && a0)', to: 'if (decisive && a1)' },
  'vote-order': { kernel: 'vote', file: 'vote.wgsl', from: 'let v = terms[p][li];', to: 'let v = terms[63u - p][li];' },
  'vote-shared-product': { kernel: 'vote', file: 'vote.wgsl', from: 'fmaP(pin(a, z), b, -region', to: 'fmaP(a, b, -region' },
  'vote-unfused': { kernel: 'vote', file: 'vote.wgsl', from: 'v = fmaP(vse, pmul(ny, wx, z), v, z);', to: 'v = padd(pmul(vse, pmul(ny, wx, z), z), v, z);' },
  'vote-place': { kernel: 'vote', file: 'vote.wgsl', from: 'let g = dfAdd(q, Two(-1.0, z), z).hi;', to: 'let g = padd(q.hi, -1.0, z);' },
  // The arbitrary weights, perspective row and second iteration expose both the fitting and the update arithmetic.
  'measure-fused': { kernel: 'measure', file: 'measure.wgsl', from: 'padd(1.0, pmul(q, q, z), z)', to: 'fma(q, q, 1.0)' },
  'measure-quotient': { kernel: 'measure', file: 'measure.wgsl', from: 'divCR(select(0.0, weight, valid), pmul(g, g, z), z)', to: 'select(0.0, weight, valid) / pmul(g, g, z)' },
  'measure-order': { kernel: 'measure', file: 'measure.wgsl', from: 'padd(padd(b.x, job.m2.y, z), -la[job.aOff + p], z)', to: 'padd(b.x, padd(job.m2.y, -la[job.aOff + p], z), z)' },
  'measure-remainder': { kernel: 'measure', file: 'double.wgsl', from: 'let t = twoProdP(a.hi, b.hi, z);', to: 'let t = Two(pmul(a.hi, b.hi, z), z);' },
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
  'maps-unfused': { kernel: 'maps', file: 'maps.wgsl', from: 'acc = fmaP(src[y0 * w + x1], pmul(east, north, z), acc, z);', to: 'acc = padd(pmul(src[y0 * w + x1], pmul(east, north, z), z), acc, z);' },
  'maps-order': { kernel: 'maps', file: 'maps.wgsl', from: 'padd(padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), frameAt(x, y + 1u), z), frameAt(x + 1u, y + 1u), z)', to: 'padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), padd(frameAt(x, y + 1u), frameAt(x + 1u, y + 1u), z), z)' },
  'luma-order': { kernel: 'luma', file: 'arithmetic.wgsl', from: 'return padd(padd(red, green, z), blue, z);', to: 'return padd(red, padd(green, blue, z), z);' },
  'luma-fused': { kernel: 'luma', file: 'arithmetic.wgsl', from: 'return padd(padd(red, green, z), blue, z);', to: 'return padd(fma(wholeP(rg >> 16u, z), weights.y, red), blue, z);' },
  // (pin1, step 4) align.wgsl and normal.wgsl
  // the cubic weight's second product and sum, ((A x - 5A) x + 8A), written as one fma, and as plain arithmetic that a
  // compiler may fuse (the study's AMD fusion of prod(A, x, zero) + constant). Its first, A x - 5A, is no plant: x = t + 1
  // has the bits of the place below the integer only, so A x is exact wherever the place is 1 or more (web/NOTES.md)
  'align-fused': { kernel: 'align', file: 'normal.wgsl', from: 'padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z)', to: 'fma(padd(pmul(-0.75, x, z), 3.75, z), x, -6.0)' },
  'align-unpinned': { kernel: 'align', file: 'normal.wgsl', from: 'padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z)', to: '(padd(pmul(-0.75, x, z), 3.75, z) * x - 6.0)' },
  'align-quotient': { kernel: 'align', file: 'align.wgsl', from: 'divCR(select(0.0, 1.0, valid), pmul(g, g, z), z)', to: '(select(0.0, 1.0, valid) / pmul(g, g, z))' },
  'align-root': { kernel: 'align', file: 'align.wgsl', from: 'd[a] = divCR(1.0, pinSqrt(hs[a][a], z), z);', to: 'd[a] = divCR(1.0, sqrt(hs[a][a]), z);' },
  'align-raw-brightness': {
    kernel: 'align', file: 'align.wgsl',
    from: 'padd(job.six1.z, brightness, z)', to: 'padd(job.six1.z, select(brightness, step[4], iter.it == 1u), z)',
  },
  'align-raw-third': {
    kernel: 'align', file: 'align.wgsl',
    from: 'padd(job.six1.z, third, z)', to: 'padd(job.six1.z, select(third, step[2], iter.it == 1u), z)',
  },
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
  // (pin1, step 5) pairs.wgsl, identity.wgsl and interval.wgsl, and the twins in arithmetic.wgsl
  'pairs-quotient': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: '(pmul(r, r, z) / padd(1.0, pmul(q, q, z), z))' },
  'pairs-energy-fused': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: 'divCR(pmul(r, r, z), fma(q, q, 1.0), z)' },
  'pairs-mean': { kernel: 'pairs', file: 'pairs.wgsl', from: 'divOdd(s.x, h * select(3u, 2u, left))', to: '(s.x / f32(h * select(3u, 2u, left)))' },
  'pairs-order': {
    kernel: 'pairs', file: 'pairs.wgsl',
    from: 's = vec2f(padd(s.x, select(ad.x, 0.0, left), z), padd(s.y, bc.x, z));\n      s = vec2f(padd(s.x, bc.x, z), padd(s.y, bc.y, z));\n      s = vec2f(padd(s.x, bc.y, z), padd(s.y, select(ad.y, 0.0, right), z));',
    to: 's = vec2f(padd(s.x, padd(select(ad.x, 0.0, left), padd(bc.x, bc.y, z), z), z), padd(s.y, padd(bc.x, padd(bc.y, select(ad.y, 0.0, right), z), z), z));',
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
  'identity-quotient': { kernel: 'identity', file: 'identity.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: '(pmul(r, r, z) / padd(1.0, pmul(q, q, z), z))' },
  'identity-fused': { kernel: 'identity', file: 'identity.wgsl', from: 'divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z)', to: 'divCR(pmul(r, r, z), fma(q, q, 1.0), z)' },
  // (pin1, step 5b) the switch, a plant for each mode: in the mode 'card', fmaP's fma as a plain product and sum (which
  // a card may fuse back into its fma, or not), and as a product rounded alone before the sum (a split fma); in the mode
  // 'exact', fmaExact as a product and a sum. Each changes one arm of fmaP only: the other mode's words stay the model's.
  // On this Mac's GPU the plain forms give 0 words apart (its compiler fuses a * b + c into a true fma): only the lint
  // refuses them there (tests/wgsl/lint.test.ts, "fmaP's fma as a plain product and sum"); the splits are red
  'fused-card-plain': { kernel: 'maps', file: 'arithmetic.wgsl', from: 'if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }', to: 'if (FUSED_BY_CARD) { return pin(a * b + c, z); }' },
  'fused-card-plain-pairs': { kernel: 'pairs', file: 'arithmetic.wgsl', from: 'if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }', to: 'if (FUSED_BY_CARD) { return pin(a * b + c, z); }' },
  'fused-card-split': { kernel: 'maps', file: 'arithmetic.wgsl', from: 'if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }', to: 'if (FUSED_BY_CARD) { return padd(pmul(a, b, z), c, z); }' },
  'fused-exact-split': { kernel: 'maps', file: 'arithmetic.wgsl', from: '  return fmaExact(a, b, c, z);\n}', to: '  return padd(pmul(a, b, z), c, z);\n}' },
  'fused-exact-split-pairs': { kernel: 'pairs', file: 'arithmetic.wgsl', from: '  return fmaExact(a, b, c, z);\n}', to: '  return padd(pmul(a, b, z), c, z);\n}' },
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

const POWERS = ['default', 'low-power'] as const
/** (pin1, step 5b) the two modes of arithmetic.wgsl's switch: every kernel's words are the model's in both */
const MODES = ['card', 'exact'] as const
const KERNELS = ['fft', 'peaks', 'maps', 'luma', 'align', 'normal', 'pairs', 'identity', 'barrier', 'measure', 'vote', 'tracks'] as const
type Kernel = typeof KERNELS[number]
/** the least words a kernel writes (a run that compares fewer proves less than this test says) */
const LEAST: Record<Kernel, number> = {
  fft: 1_000_000, peaks: 1000, maps: 1_000_000, luma: 1_000_000, align: 100_000, normal: 10_000, pairs: 5_000_000,
  identity: 1_000_000, barrier: 300_000, measure: 30_000, vote: 375_000, tracks: 225_000,
}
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
  describe.for(MODES)('with the switch on %s', (mode) => it.for(KERNELS)('%s: every word the model\'s', async (kernel) => {
    const plant = planted?.kernel === kernel ? planted : undefined
    const r = await call(page, 'kernelWords', [power, kernel, plant, mode], 240_000)
    writeResult(`kernel-words-${kernel}-${power}${mode === 'exact' ? '-exact' : ''}${plant ? `-${process.env.CADENCE_PLANT}` : ''}.json`, r)
    expect(r.mode).toBe(mode)
    expect(r.uncaptured).toEqual([])
    expect(r.words).toBeGreaterThan(LEAST[kernel])
    expect({ apart: r.apart, first: r.first }).toEqual({ apart: 0, first: [] })
    if (kernel === 'align') {
      for (const model of ['translation', 'similarity']) {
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
  }))
})

if (process.env.CADENCE_COST === '1') describe.for(POWERS)('the kinds\' cost on %s (written, not held)', (power) => {
  it('the kernel files of the library in both modes of the switch against those of CADENCE_COST_BEFORE, in turn', async () => {
    // (pin1, step 5b) the revisions before, a comma list: step 4's last (3651ace) and the kernels before any pin (6470417)
    // by default; their kernel files with the library's arithmetic.wgsl (which only grew). Then the library's own in the
    // mode 'card' and in the mode 'exact', alternated with them, 3 rounds
    const revs = (process.env.CADENCE_COST_BEFORE ?? '3651ace,6470417').split(',')
    const web = join(import.meta.dirname, '..')
    // (pin1, step 5c) CADENCE_COST_ARITHMETIC=1: the revisions' own arithmetic.wgsl too (the barrier XOR or OR)
    const files = ['fft.wgsl', 'peaks.wgsl', 'maps.wgsl', 'normal.wgsl', 'align.wgsl', 'pairs.wgsl', 'identity.wgsl', 'interval.wgsl',
      ...(process.env.CADENCE_COST_ARITHMETIC === '1' ? ['arithmetic.wgsl'] : [])]
    const textsOf = (rev: string) => Object.fromEntries(files.map((f) => [f, execFileSync('git', ['-C', web, 'show', `${rev}:web/src/wgsl/${f}`], { encoding: 'utf8' })]))
    const sides: [string, Record<string, string>, 'card' | 'exact'][] = [...revs.map((rev): [string, Record<string, string>, 'card'] => [rev, textsOf(rev), 'card']), ['card', {}, 'card'], ['exact', {}, 'exact']]
    const runs = Number(process.env.CADENCE_COST_RUNS ?? 7)
    // (step 5b repair, review K4) each kind's submit awaited before the next (CADENCE_COST_APART=0: back to back, as
    // step 5b first measured), in the kinds' order or the other (CADENCE_COST_ORDER=reverse)
    const apart = process.env.CADENCE_COST_APART !== '0', reverse = process.env.CADENCE_COST_ORDER === 'reverse'
    const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!
    const ms: Record<string, Record<string, number[]>> = Object.fromEntries(sides.map(([name]) => [name, {}]))
    for (let round = 0; round < 3; round++) {
      for (const [name, texts, mode] of sides) {
        const r = await call(page, 'kernelCost', [power, runs, texts, mode, apart, reverse], 600_000)
        expect(r.timestamps).toBe(true)
        expect([r.apart, r.reverse]).toEqual([apart, reverse])
        for (const [k, xs] of Object.entries(r.kinds)) (ms[name]![k] ??= []).push(...xs)
      }
    }
    const kinds = Object.fromEntries(Object.keys(ms.card!).map((k) => [k, Object.fromEntries(sides.map(([name]) => [name, median(ms[name]![k]!)]))]))
    writeResult(`kernel-cost-${power}${apart ? '' : '-together'}${reverse ? '-reverse' : ''}.json`, { power, revs, files, runs: 3 * runs, apart, reverse, kinds, ms })
  }, 3_600_000)
})

// (pin1, step 5 repair, review K2) CADENCE_SEEDS_COST=1: the seeds' total, the library's scout with its seeds on a
// made-up shot (harness/seeds-cost.ts), each kind's GPU time a run, written to results/seeds-cost-<power>.json, not
// held. The same file and test run in a tree of an earlier commit give the total before (web/NOTES.md, step 5's cost).
if (process.env.CADENCE_SEEDS_COST === '1') describe.for(POWERS)('the seeds\' total on %s (written, not held)', (power) => {
  it('the scout with its seeds on a made-up shot', async () => {
    const r = await call(page, 'seedsCost', [power, 24, Number(process.env.CADENCE_COST_RUNS ?? 7)], 1_200_000)
    expect(r.uncaptured).toEqual([])
    expect(r.timestamps).toBe(true)
    writeResult(`seeds-cost-${power}.json`, r)
  }, 1_800_000)
})

if (process.env.CADENCE_LINK_COST === '1') it('times the link kernels separately and as a pair on the Apple GPU', async () => {
  if (process.platform !== 'darwin' || process.env.CADENCE_GPU_LOCAL !== '1') throw new Error('Use the local Apple GPU for link timings')
  const web = join(import.meta.dirname, '..')
  const before = process.env.CADENCE_COST_BEFORE ?? 'cda6fd7'
  const sources = (old: boolean): LinkSources => {
    const load = (name: string) => {
      const path = `src/wgsl/${name}.wgsl`
      return old ? execFileSync('git', ['-C', web, 'show', `${before}:web/${path}`], { encoding: 'utf8' })
        : readFileSync(join(web, path), 'utf8')
    }
    return { normal: load('normal'), measure: load('measure'), vote: load('vote'), tracks: load('tracks'), double: old ? '' : load('double') }
  }
  const table = { before: sources(true), card: sources(false), exact: sources(false) }
  const samples: Record<string, Record<string, number[]>> = {}
  const runs = Number(process.env.CADENCE_COST_RUNS ?? 5)
  const order = [['before', 'card', 'exact'], ['card', 'exact', 'before'], ['exact', 'before', 'card']] as const
  for (const reverse of [false, true]) {
    for (const group of order) {
      for (const name of reverse ? [...group].reverse() : group) {
        const r = await call(page, 'linkKernelCost', [table[name], name === 'exact' ? 'exact' : 'card', runs, reverse], 240_000)
        expect(r.errors).toEqual([])
        for (const [k, values] of Object.entries(r.samples)) {
          expect(values).toHaveLength(runs)
          const row = samples[k] ??= { before: [], card: [], exact: [] }
          row[name]!.push(...values)
        }
      }
    }
  }
  const median = (xs: number[]) => {
    const sorted = [...xs].sort((a, b) => a - b)
    expect(sorted.length).toBe(6 * runs)
    return (sorted[3 * runs - 1]! + sorted[3 * runs]!) / 2
  }
  expect(Object.keys(samples)).toContain('one alignment')
  expect(Object.keys(samples)).toContain('one vote')
  const kinds = Object.fromEntries(Object.entries(samples).map(([k, row]) =>
    [k, Object.fromEntries(Object.entries(row).map(([name, values]) => [name, median(values)]))]))
  writeResult('link-cost.json', { before, runs: 6 * runs, kinds, samples })
}, 1_800_000)
