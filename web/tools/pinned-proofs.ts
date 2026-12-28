/// <reference types="node" />
// pin1, step 2: the proofs on the host of the pinned functions of src/wgsl/arithmetic.wgsl, through their exact model
// (harness/pinned-model.ts). Each proof is a list of chunks; a chunk's result is written to <out>/<proof>/<chunk>.json as
// it ends, so a run stopped and started again goes on where it stopped. Every chunk ends with a line in <out>/log.txt
// (its counts and its seconds). The quick forms of the same checks run in the unit project (tests/pinned-model.test.ts).
//
// usage: nice -n 19 node tools/pinned-proofs.ts <out> [--jobs <n, at most 4>] [--only <proof>,...] [--plant <fault>]
//        [--chunks <n>]   (the first n chunks of each proof only: for a planted fault's red run)
// A planted fault (harness/pinned-model.ts `plant`) must make its proof red: prcp-one-step, divcr-no-move, divcr-no-down,
// divcr-one-move, divodd-truncate, sqrt-no-move, fma-round-nearest, twosum-fast, twoprod-no-lolo.
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { availableParallelism } from 'node:os'
import { join } from 'node:path'
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads'

import * as P from '../harness/pinned-model.ts'
import { DIVISORS, divExpected, nearMidpoint, randomF32, samplePositionRef, same, sameBits, ulpOf, words32 } from './pinned-cases.ts'

const f = Math.fround
const { bitsOf, ofBits } = P

// ---------------------------------------------------------------------------------------------------------------
// the proofs: a chunk is (proof, index) and returns counts; `off` is the count of cases that fail

export type Counts = { [k: string]: number | string[] }
type Proof = { chunks: number, run: (chunk: number) => Counts, merge?: (all: Counts[]) => Counts }

/** counts added, a `max...` key the largest, `first` the first eight */
export const merged = (all: Counts[]): Counts => {
  const out: Counts = {}
  for (const c of all) {
    for (const [k, v] of Object.entries(c)) {
      if (Array.isArray(v)) out[k] = [...((out[k] as string[] | undefined) ?? []), ...v].slice(0, 8)
      else if (k.startsWith('max')) out[k] = Math.max((out[k] as number | undefined) ?? -Infinity, v)
      else if (k.startsWith('min')) out[k] = Math.min((out[k] as number | undefined) ?? Infinity, v)
      else if (typeof out[k] === 'number' || out[k] === undefined) out[k] = ((out[k] as number | undefined) ?? 0) + v
    }
  }
  return out
}

const note = (list: string[], text: () => string) => { if (list.length < 8) list.push(text()) }

export const PROOFS: Record<string, Proof> = {
  // prcp's largest error in ulp over ALL 2^23 mantissas of b in [1, 2) (its exponent is moved by bits alone)
  prcp: {
    chunks: 8,
    run: (chunk) => {
      let maxUlp = 0, at = 0, over1 = 0
      for (let k = chunk << 20; k < (chunk + 1) << 20; k++) {
        const b = ofBits((0x3f800000 | k) >>> 0)
        const exact = 1 / b
        const e = Math.abs(P.prcp(b) - exact) / ulpOf(exact)
        if (e > maxUlp) { maxUlp = e; at = b }
        if (e > 1) over1++
      }
      return { cases: 1 << 20, maxUlp, over1, at }
    },
    merge: (all) => {
      const best = all.reduce((x, y) => ((y.maxUlp as number) > (x.maxUlp as number) ? y : x))
      return { cases: all.reduce((s, c) => s + (c.cases as number), 0), maxUlp: best.maxUlp!, at: best.at!, over1: all.reduce((s, c) => s + (c.over1 as number), 0) }
    },
  },
  // the start of divCR over ALL 2^23 mantissas m of b: the largest |m y - 1| in units of 2^-24, y = inverseOf(m). Where it
  // is under 2, the start Q is at most two from the answer, which lies within 0.5 of the exact quotient q, 2^23 to 2^24 - 1.
  // The product lies within 2 q / 2^24 of q, and rounding it adds 0.5. Under 2^23, where it is about 1 from q at most, that
  // is 0.25, and the cut to a whole number 0.5. From 2^24 on its steps are 2, but it is under 2^24 + 1 there: Q is 2^24, and
  // q over 2^24 - 2
  'divcr-start': {
    chunks: 8,
    run: (chunk) => {
      let off = 0, maxUnits = 0
      for (let k = chunk << 20; k < (chunk + 1) << 20; k++) {
        const m = ofBits(0x3f800000 | k)
        const units = Math.abs(P.inverseOf(m) * m - 1) * 2 ** 24
        maxUnits = Math.max(maxUnits, units)
        if (!(units < 2)) off++
      }
      return { cases: 1 << 20, off, maxUnits }
    },
  },
  // every b mantissa with 64 a mantissas (8 fixed, 56 drawn), the exponents drawn in [-8, 8], signs drawn
  'divcr-mantissas': {
    chunks: 64,
    run: (chunk) => {
      const next = words32(1000 + chunk)
      let cases = 0, off = 0
      const first: string[] = []
      const fixed = [0x800000, 0x800001, 0xffffff, 0, 1, -1, 0xc00000, 0xb504f3]
      for (let k = chunk << 17; k < (chunk + 1) << 17; k++) {
        const mb = (0x800000 | k) >>> 0
        for (let j = 0; j < 64; j++) {
          let ma = j < 8 ? fixed[j]! : (next() & 0x7fffff) | 0x800000
          if (j >= 3 && j <= 5) ma = Math.min(Math.max(mb + ma, 0x800000), 0xffffff)
          const ea = (next() % 17) - 8, eb = (next() % 17) - 8
          const s = next()
          const a = ofBits(((s & 0x80000000) | ((ea + 127) << 23) | (ma & 0x7fffff)) >>> 0)
          const b = ofBits((((s << 1) & 0x80000000) | ((eb + 127) << 23) | (mb & 0x7fffff)) >>> 0)
          cases++
          const got = P.divCR(a, b), want = f(a / b)
          if (!sameBits(got, want)) { off++; note(first, () => `${a} / ${b}: ${got}, not ${want}`) }
        }
      }
      return { cases, off, first }
    },
  },
  // 10^9 random pairs, both exponents in [-64, 63]: the kernels' operands (luma sums and squares, energies, counts up to
  // 2^21, places up to 2^11, spectra) lie inside; a quotient outside the normal range is counted (`flushed`)
  'divcr-random': {
    chunks: 1000,
    run: (chunk) => {
      const next = words32(2_000_000 + chunk)
      let cases = 0, off = 0, flushed = 0
      const first: string[] = []
      for (let k = 0; k < 1_000_000; k++) {
        const a = randomF32(next, -64, 63), b = randomF32(next, -64, 63)
        cases++
        const got = P.divCR(a, b), want = divExpected(a, b)
        if (want === 0) flushed++
        if (!sameBits(got, want)) { off++; note(first, () => `${a} / ${b}: ${got}, not ${want}`) }
      }
      return { cases, off, flushed, first }
    },
  },
  // 10^7 random pairs over every normal exponent (quotients under and over the range included)
  'divcr-wide': {
    chunks: 10,
    run: (chunk) => {
      const next = words32(3_000_000 + chunk)
      let cases = 0, off = 0, flushed = 0, infinite = 0
      const first: string[] = []
      for (let k = 0; k < 1_000_000; k++) {
        const a = randomF32(next, -126, 127), b = randomF32(next, -126, 127)
        cases++
        const got = P.divCR(a, b), want = divExpected(a, b)
        if (want === 0) flushed++
        if (!Number.isFinite(want)) infinite++
        if (!sameBits(got, want)) { off++; note(first, () => `${a} / ${b}: ${got}, not ${want}`) }
      }
      return { cases, off, flushed, infinite, first }
    },
  },
  // 10^7 pairs whose quotient lies d / (2 b) ulp from a midpoint, d odd in [-255, 255]: at most 2^-16 ulp away
  'divcr-midpoints': {
    chunks: 10,
    run: (chunk) => {
      const next = words32(4_000_000 + chunk)
      let cases = 0, off = 0, tried = 0, maxAway = 0
      const first: string[] = []
      while (cases < 1_000_000) {
        tried++
        const pair = nearMidpoint(next, 2 * (next() % 256) - 255)
        if (!pair) continue
        const [a, b] = pair
        cases++
        const q = Math.abs(a / b), u = ulpOf(q)
        maxAway = Math.max(maxAway, Math.abs(q / u - Math.floor(q / u) - 0.5))
        const got = P.divCR(a, b), want = f(a / b)
        if (!sameBits(got, want)) { off++; note(first, () => `${a} / ${b}: ${got}, not ${want}`) }
      }
      return { cases, off, tried, maxAway, first }
    },
  },
  // zero, the signs, the smallest and largest normals and subnormals, infinities and NaN, against divExpected
  'divcr-edges': {
    chunks: 1,
    run: () => {
      const base = [0, 2 ** -149, 2 ** -126 - 2 ** -149, 2 ** -126, f(2 ** -126 * (1 + 2 ** -23)), f(2 ** -125 * 1.5), 1, f(1 + 2 ** -23),
        f(2 - 2 ** -23), 3, f(2 ** 127 * (2 - 2 ** -23)), 2 ** 127, Infinity, NaN]
      const values = base.flatMap((v) => (Number.isNaN(v) ? [v] : [v, -v]))
      let cases = 0, off = 0
      const first: string[] = []
      for (const a of values) {
        for (const b of values) {
          cases++
          const got = P.divCR(a, b), want = divExpected(a, b)
          if (!sameBits(got, want)) { off++; note(first, () => `${a} / ${b}: ${got}, not ${want}`) }
        }
      }
      return { cases, off, first }
    },
  },
  // every significand of s for each divisor's odd part o, as o and as o 2^k (k 1 to 4)
  divodd: {
    chunks: DIVISORS.length,
    run: (chunk) => {
      const o = DIVISORS[chunk]!
      let cases = 0, off = 0
      const first: string[] = []
      for (let k = 0; k <= 4; k++) {
        const n = o * P.twoTo(k)
        for (let m = 0; m < 1 << 23; m++) {
          const s = ofBits((((m & 1) ? 0x80000000 : 0) | ((k + 20 + 127) << 23) | m) >>> 0)
          cases++
          const got = P.divOdd(s, n), want = f(s / n)
          if (!sameBits(got, want)) { off++; note(first, () => `${s} / ${n}: ${got}, not ${want}`) }
        }
      }
      return { cases, off, first }
    },
  },
  // every mantissa at both parities of the exponent, every subnormal, and every exponent with 2^12 mantissas
  sqrt: {
    chunks: 4,
    run: (chunk) => {
      let cases = 0, off = 0
      const first: string[] = []
      const check = (x: number) => {
        cases++
        const got = P.pinSqrt(x), want = f(Math.sqrt(x))
        if (!sameBits(got, want)) { off++; note(first, () => `sqrt ${x}: ${got}, not ${want}`) }
      }
      if (chunk < 2) for (let m = 0; m < 1 << 23; m++) check(ofBits((((127 + chunk) << 23) | m) >>> 0))
      if (chunk === 2) for (let m = 1; m < 1 << 23; m++) check(ofBits(m))
      if (chunk === 3) {
        const next = words32(5_000_000)
        for (let e = 1; e < 255; e++) for (let j = 0; j < 1 << 12; j++) check(ofBits(((e << 23) | (j === 0 ? 0 : j === 1 ? 0x7fffff : next() & 0x7fffff)) >>> 0))
      }
      return { cases, off, first }
    },
  },
  // 10^7 random triples (a, b in 2^[-30, 30], c within 2^30 of a b's size) against the true fma in BigInt rationals;
  // `doubleOff` counts where Math.fround(a * b + c) is NOT the true fma (why the model of an fma is not that)
  'fma-random': {
    chunks: 10,
    run: (chunk) => {
      const next = words32(6_000_000 + chunk)
      let cases = 0, off = 0, doubleOff = 0
      const first: string[] = []
      for (let k = 0; k < 1_000_000; k++) {
        const a = randomF32(next, -30, 30), b = randomF32(next, -30, 30)
        const ep = Math.floor(Math.log2(Math.abs(a * b)))
        const c = randomF32(next, Math.max(-126, ep - 30), Math.min(127, ep + 30))
        cases++
        const got = P.fmaExact(a, b, c), want = P.fmaRef(a, b, c)
        if (f(a * b + c) !== want) doubleOff++
        if (!same(got, want)) { off++; note(first, () => `fma(${a}, ${b}, ${c}): ${got}, not ${want}`) }
      }
      return { cases, off, doubleOff, first }
    },
  },
  // 10^7 constructed cases: c = -RN(a b) (the result is the product's error), c = -RN(a b) moved by up to 4 ulps,
  // c = -RN(a b) with its last 8 or 12 bits cut, c = RN(t - a b) with t 20 to 48 binades under a b (deep
  // cancellation), and the double rounding cases: a = 1 + x, b = (1 - x) 2^s with x = j 2^-23 (j < 362), c an f32 of
  // odd significand whose half ulp is 2^s, so that a b + c lies j^2 2^(s - 46) under a midpoint: a double rounds it
  // onto the midpoint and fround then to the even neighbour, the true fma to c
  'fma-cancel': {
    chunks: 10,
    run: (chunk) => {
      const next = words32(7_000_000 + chunk)
      let cases = 0, off = 0, doubleOff = 0
      const first: string[] = []
      for (let k = 0; k < 1_000_000; k++) {
        const a = randomF32(next, -30, 30), b = randomF32(next, -30, 30)
        const p = f(a * b)
        const ep = Math.floor(Math.log2(Math.abs(p)))
        const kind = next() % 5
        let c: number
        if (kind === 4) {
          const j = 1 + (next() % 361), sgn = next() & 1 ? -1 : 1, sh = (next() % 41) - 20
          const x = j * 2 ** -23
          const a4 = f(1 + x) * sgn, b4 = f((1 - x) * P.twoTo(sh))
          const c4 = ofBits((((sgn < 0 ? 0x80000000 : 0) | ((sh + 24 + 127) << 23) | ((next() & 0x7ffffe) | 1)) >>> 0))
          cases++
          const got = P.fmaExact(a4, b4, c4), want = P.fmaRef(a4, b4, c4)
          if (f(a4 * b4 + c4) !== want) doubleOff++
          if (!same(got, want)) { off++; note(first, () => `fma(${a4}, ${b4}, ${c4}): ${got}, not ${want}`) }
          continue
        }
        if (kind === 0) c = -p
        else if (kind === 1) c = -ofBits(bitsOf(p) + ((next() % 9) - 4))
        else if (kind === 2) c = -ofBits((bitsOf(p) & (next() & 1 ? 0xfffff000 : 0xffffff00)) >>> 0)
        else c = f(randomF32(next, Math.max(-126, ep - 48), ep - 20) - a * b)
        cases++
        const got = P.fmaExact(a, b, c), want = P.fmaRef(a, b, c)
        if (f(a * b + c) !== want) doubleOff++
        if (!same(got, want)) { off++; note(first, () => `fma(${a}, ${b}, ${c}): ${got}, not ${want}`) }
      }
      return { cases, off, doubleOff, first }
    },
  },
  // 10^7 pairs, the sum recovered exactly (BigInt): exponents in [-60, 60] and up to 40 apart, signs drawn
  twosum: {
    chunks: 10,
    run: (chunk) => {
      const next = words32(8_000_000 + chunk)
      let cases = 0, off = 0, inexact = 0
      const first: string[] = []
      for (let k = 0; k < 1_000_000; k++) {
        const a = randomF32(next, -60, 60)
        const ea = Math.floor(Math.log2(Math.abs(a)))
        const b = randomF32(next, Math.max(-126, ea - 40), Math.min(127, ea + 2))
        const [x, y] = next() & 1 ? [a, b] : [b, a]
        cases++
        const t = P.twoSumP(x, y)
        if (t.lo !== 0) inexact++
        if (P.big149(t.hi) + P.big149(t.lo) !== P.big149(x) + P.big149(y) || f(t.lo) !== t.lo) { off++; note(first, () => `${x} + ${y}: ${t.hi} + ${t.lo}`) }
      }
      return { cases, off, inexact, first }
    },
  },
  // 10^7 pairs, the product recovered exactly (BigInt): exponents in [-50, 50]
  twoprod: {
    chunks: 10,
    run: (chunk) => {
      const next = words32(9_000_000 + chunk)
      let cases = 0, off = 0, inexact = 0
      const first: string[] = []
      for (let k = 0; k < 1_000_000; k++) {
        const a = randomF32(next, -50, 50), b = randomF32(next, -50, 50)
        cases++
        const t = P.twoProdP(a, b)
        if (t.lo !== 0) inexact++
        if ((P.big149(t.hi) + P.big149(t.lo)) << 149n !== P.big149(a) * P.big149(b) || f(t.lo) !== t.lo) { off++; note(first, () => `${a} x ${b}: ${t.hi} + ${t.lo}`) }
      }
      return { cases, off, inexact, first }
    },
  },
  // the model's premise, by run: Math.fround of a double / and of Math.sqrt equals the exact result rounded once
  // (BigInt), on random pairs over every normal exponent and on pairs near a midpoint
  premise: {
    chunks: 10,
    run: (chunk) => {
      const next = words32(10_000_000 + chunk)
      let cases = 0, divOff = 0, sqrtOff = 0
      const first: string[] = []
      while (cases < 100_000) {
        const pair = cases % 2 ? nearMidpoint(next, 2 * (next() % 8) - 7) : [randomF32(next, -126, 127), randomF32(next, -126, 127)]
        if (!pair) continue
        const [x, y] = pair as [number, number]
        cases++
        if (!sameBits(f(x / y), P.divRef(x, y))) { divOff++; note(first, () => `${x} / ${y}`) }
        const s = Math.abs(x)
        if (!sameBits(f(Math.sqrt(s)), P.sqrtRef(s))) { sqrtOff++; note(first, () => `sqrt ${s}`) }
      }
      return { cases, off: divOff + sqrtOff, divOff, sqrtOff, first }
    },
  },
  // samplePositionP against samplePosition on an exact card: every i of the kernels' ends, 200 displacements each
  samplepos: {
    chunks: 6,
    run: (chunk) => {
      const end = [1919, 1079, 959, 539, 239, 134][chunk]!
      const next = words32(11_000_000 + chunk)
      let cases = 0, off = 0
      const first: string[] = []
      const inv = f(1 / end)
      for (let i = 0; i <= end; i++) {
        for (let j = 0; j < 200; j++) {
          const dx = j === 0 ? 0 : j === 1 ? 0.25 : j === 2 ? -0.25 : randomF32(next, -30, 9)
          const dy = j % 3 === 0 ? 0 : randomF32(next, -40, -1)
          cases++
          const got = P.samplePositionP(i, dx, dy, end, inv), want = samplePositionRef(i, dx, dy, end)
          if (!sameBits(got, want)) { off++; note(first, () => `i ${i} d (${dx}, ${dy}) end ${end}: ${got}, not ${want}`) }
        }
      }
      return { cases, off, first }
    },
  },
}

// ---------------------------------------------------------------------------------------------------------------
// the runner

// a worker of this tool only (never another program's worker that imports this file, as a test runner's)
const ours = !isMainThread && (workerData as { pinnedProofs?: boolean } | null)?.pinnedProofs === true
if (ours) {
  P.plant.name = (workerData as { plant: string }).plant
  parentPort!.on('message', ({ proof, chunk }: { proof: string, chunk: number }) => {
    const t0 = performance.now()
    const counts = PROOFS[proof]!.run(chunk)
    parentPort!.postMessage({ proof, chunk, counts, seconds: (performance.now() - t0) / 1000 })
  })
} else if (import.meta.main) {
  const args = process.argv.slice(2)
  const opt = (name: string) => { const i = args.indexOf(name); return i >= 0 ? args.splice(i, 2)[1] : undefined }
  const jobs = Math.min(4, Number(opt('--jobs') ?? 4), availableParallelism())
  const only = opt('--only')?.split(',')
  const plant = opt('--plant') ?? ''
  const limit = Number(opt('--chunks') ?? Infinity)
  const [out] = args
  if (!out || !(jobs >= 1) || (only && only.some((p) => !PROOFS[p]))) {
    console.error(`usage: nice -n 19 node tools/pinned-proofs.ts <out> [--jobs <n>] [--only ${Object.keys(PROOFS).join(',')}] [--plant <fault>] [--chunks <n>]`)
    process.exit(2)
  }
  mkdirSync(out, { recursive: true })
  const log = join(out, 'log.txt')
  const say = (line: string) => { appendFileSync(log, `${new Date().toISOString()} ${line}\n`); console.log(line) }
  const names = only ?? Object.keys(PROOFS)
  const count = (proof: string) => Math.min(limit, PROOFS[proof]!.chunks)
  const todo: { proof: string, chunk: number }[] = []
  for (const proof of names) {
    mkdirSync(join(out, proof), { recursive: true })
    for (let chunk = 0; chunk < count(proof); chunk++) if (!existsSync(join(out, proof, `${chunk}.json`))) todo.push({ proof, chunk })
  }
  say(`begin: ${todo.length} chunks to run, ${jobs} workers${plant ? `, planted fault ${plant}` : ''}`)
  const t0 = performance.now()
  await new Promise<void>((resolve) => {
    let live = Math.min(jobs, todo.length)
    if (!live) return resolve()
    for (let i = Math.min(jobs, todo.length); i > 0; i--) {
      const w = new Worker(new URL(import.meta.url), { workerData: { pinnedProofs: true, plant } })
      const feed = () => {
        const job = todo.shift()
        if (job) return w.postMessage(job)
        void w.terminate()
        if (--live === 0) resolve()
      }
      w.on('message', ({ proof, chunk, counts, seconds }: { proof: string, chunk: number, counts: Counts, seconds: number }) => {
        writeFileSync(join(out, proof, `${chunk}.json`), JSON.stringify({ proof, chunk, plant, seconds, counts }))
        say(`${proof} ${chunk}: ${Object.entries(counts).filter(([k]) => k !== 'first').map(([k, v]) => `${k} ${String(v)}`).join(', ')} (${seconds.toFixed(1)} s)`)
        feed()
      })
      w.on('error', (e) => {
        say(`a worker failed: ${String(e)}`)
        process.exitCode = 1
        if (--live === 0) resolve()
      })
      feed()
    }
  })
  const summary: Record<string, Counts> = {}
  for (const proof of names) {
    const results: { counts: Counts, seconds: number }[] = []
    for (let chunk = 0; chunk < count(proof); chunk++) {
      const file = join(out, proof, `${chunk}.json`)
      if (existsSync(file)) results.push(JSON.parse(readFileSync(file, 'utf8')) as { counts: Counts, seconds: number })
    }
    summary[proof] = { ...(PROOFS[proof]!.merge ?? merged)(results.map((r) => r.counts)), chunks: results.length, of: PROOFS[proof]!.chunks, seconds: Math.round(results.reduce((s, r) => s + r.seconds, 0)) }
    say(`${proof}: ${JSON.stringify(summary[proof])}`)
  }
  writeFileSync(join(out, 'summary.json'), JSON.stringify(summary, null, 1))
  say(`end: ${((performance.now() - t0) / 1000).toFixed(1)} s wall`)
}
