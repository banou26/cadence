import type { Gpu, Power } from '../src/device.ts'

import { open, storage } from '../src/device.ts'
import { f16bits, H, W } from '../src/host.ts'
import { scout } from '../src/scout/index.ts'

// (pin1, step 5 repair, review K2) The seeds' total on the GPU's clock: the library's scout with its seeds (as
// harness/seeds.ts seedsShot runs a golden shot) on a made-up shot, every kind's passes summed by src/submit.ts. This
// file uses only the scout's run, so the same file runs in a tree of an earlier commit (the cost before and after).

const devices = new Map<Power, Promise<Gpu>>()
const scouts = new Map<Power, ReturnType<typeof scout>>()

/** a made-up shot of `n` W x H frames of half precision luma (two a word): a texture of waves and 8 x 8 blocks with drawn
 * noise, panned by (3.25, -1.5) pixels a frame, and a block of 400 x 300 pixels that moves on its own by (-2.5, 1.75) */
const madeShot = (n: number) => {
  let s = 20261234
  const next = () => {
    s ^= s << 13; s >>>= 0
    s ^= s >>> 17
    s ^= s << 5; s >>>= 0
    return s
  }
  const blocks = Float32Array.from({ length: 300 * 200 }, () => (next() % 1000) / 1000 - 0.5)
  const tex = (x: number, y: number) => 0.45 + 0.15 * Math.sin(0.13 * x + 0.09 * y) + 0.1 * Math.cos(0.31 * y - 0.23 * x) +
    0.15 * blocks[Math.min(199, Math.max(0, Math.floor(y / 8) + 30)) * 300 + Math.min(299, Math.max(0, Math.floor(x / 8) + 30))]!
  const half = (v: number) => f16bits(Math.min(1, Math.max(0, v)))
  return Array.from({ length: n }, (_, k) => {
    const words = new Uint32Array(W * H / 2)
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x += 2) {
        const at = (px: number) => {
          const inBlock = px >= 700 + 2.5 * k && px < 1100 + 2.5 * k && y >= 400 - 1.75 * k && y < 700 - 1.75 * k
          const v = inBlock ? tex(px + 2.5 * k + 160, y - 1.75 * k + 90) : tex(px - 3.25 * k, y + 1.5 * k)
          return half(v + 0.003 * ((next() % 2001) / 1000 - 1))
        }
        words[(y * W + x) >>> 1] = (at(x) | (at(x + 1) << 16)) >>> 0
      }
    }
    return words
  })
}
let shot: Uint32Array[] | undefined

/** the scout with its seeds on the made-up shot of `n` frames, `runs` times after one run that warms the pipelines: each
 * run's GPU time a kind (and its longest pass), its pairs and their candidates, its verdict */
export const seedsCost = async (power: Power, n = 24, runs = 5) => {
  if (!devices.has(power)) devices.set(power, open(power))
  const g = await devices.get(power)!
  if (!scouts.has(power)) scouts.set(power, scout(g))
  const s = await scouts.get(power)!
  if (!shot || shot.length !== n) shot = madeShot(n)
  const frames = shot.map((words) => storage(g.device, words))
  await g.device.queue.onSubmittedWorkDone()
  try {
    const results = []
    for (let i = 0; i <= runs; i++) {
      const r = await s.run(frames, undefined, { seeds: true })
      if (i > 0) results.push(r)
    }
    const last = results.at(-1)!
    return {
      power, info: g.info, timestamps: g.timestamps, n, runs, verdict: last.verdict, allows: last.allows,
      pairs: (last.pairs ?? []).length, skipped: (last.pairs ?? []).filter((p) => p.skipped).length,
      candidates: (last.pairs ?? []).map((p) => p.candidates.length),
      gpu: results.map((r) => r.ms.gpu), longest: results.map((r) => r.ms.longest ?? {}), longestGpu: Math.max(0, ...results.map((r) => r.longestGpu ?? 0)),
      longestJob: Math.max(0, ...results.map((r) => r.longestJob ?? 0)), uncaptured: [...g.uncaptured],
    }
  } finally {
    for (const f of frames) f.destroy()
  }
}
