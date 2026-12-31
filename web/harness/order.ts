import type { Gpu, Power } from '../src/device.ts'
import type { Matrix, Track } from '../src/record/track.ts'

import { bind, open, pipeline, read, storage, uniform } from '../src/device.ts'
import { H, W } from '../src/host.ts'
import { cardOn } from '../src/link/card.ts'
import { chains, rigidOf } from '../src/link/chains.ts'
import { estimateOf } from '../src/link/solve.ts'
import { tracksOn } from '../src/link/tracks.ts'
import { matrixOf, moves } from '../src/record/track.ts'
import { evidenceShader, frameWords, holdsShader, NO_NOISE, orderOn } from '../src/gate/evidence.ts'
import { identityRecord } from '../src/gate/holds.ts'
import { scale16Of, units16 } from '../src/source/host.ts'
import { apartOf, finished, GRID, leadOf, meanOf, noisePairs, orderOf, shareOf, speedOf, stepBetween, stepOf } from '../src/gate/order.ts'
import { golden, goldenBytes, goldenJson } from './golden.ts'

// The order's page of the harness (order1, slice 5): the order of the modes held to the reference's golden shots
// (web/tools/analysis.py order, served from $CADENCE_GOLDEN/order/): tau and every sampled frame's front count made on
// the card fed the reference's frames and tracks, the shares, the order and its reason made by the host (`orderCase`).

const FRAME = W * H * 3 * 2
const gpus = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}
/** A golden case of `analysis.py order`, as its case.json has it. */
export type OrderCase = {
  run: string, shot: number, frames: [number, number], n: number, size: [number, number], lead: number | null, tau: number | null,
  tracks: { model: string, support: number, moves: boolean, speed: number | null }[],
  noise: ({ n: number, step: number[], translation: boolean, inside: number, count: number, k: number, low: number } | { tau: number, track: number })[],
  others: { track: number, apart: number[], picks: number[], share: number, seen: number[] }[],
  picks: { n: number, back: number, front: number | null, thr: number, alone: boolean, count: number, mean: number, sides: { m: number, back: number[], front: number[], inside: number, proven: number, follows: number, off: number, cells: number[] }[] }[],
  shares: number[], share: number, near: boolean, order: string[], reason: string, kept: number[],
  checks: Record<string, boolean>,
}

/** The case's tracks from tracks.f64 (every track's matrices in order, its frames each). */
const tracksOf = (c: OrderCase, f64: Float64Array): Track[] => c.tracks.map((t, i) => ({
  model: t.model as Track['model'], support: t.support, size: c.size, frames: c.n, matrices: f64.subarray(9 * c.n * i, 9 * c.n * (i + 1)),
}))

const largest = (a: Matrix, b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - b[i]!)))

/** The tab's own tracks of a golden shot of the tracks (/golden/link/<name>: link1's case, the reference's candidates
 * and luma): link1's chains and link3's tracks on the card, as harness/tracks.ts `tracksOwn` makes them. */
const ownTracks = async (g: Gpu, name: string): Promise<Track[]> => {
  const CELLS = 32400, FRAME16 = W * H * 2, FRAME32 = W * H * 4
  const base = `link/${name}`
  type LinkCase = { n: number, stride: number, tau: number, strict: boolean, linked: number, pairs: { matrices: number[][], models: string[], supports: number[], decisive: number }[] }
  const c = await goldenJson<LinkCase>(`${base}/case.json`)
  const frames: GPUBuffer[] = [], f32s: GPUBuffer[] = []
  for (let k = 0; k < c.n; k++) frames.push(storage(g.device, await goldenBytes(`${base}/luma.f16`, k * FRAME16, FRAME16)))
  for (let k = 0; k < c.n; k++) f32s.push(storage(g.device, await goldenBytes(`${base}/luma.f32`, k * FRAME32, FRAME32)))
  const arrays = new Float32Array(await golden(`${base}/arrays.f32`))
  const decisive = (q: number, k: number) => arrays.subarray(c.pairs[q]!.decisive + k * CELLS, c.pairs[q]!.decisive + (k + 1) * CELLS)
  const pairs = c.pairs.map((p) => ({ matrices: p.matrices, supports: p.supports }))
  const chainCard = await cardOn(g, Array.from({ length: c.linked }, (_, q) => frames[q * c.stride]!), c.tau, decisive)
  const got = await chains(chainCard, pairs, c.strict)
  const rigid = await rigidOf(chainCard, pairs, got.merged)
  const card = await cardOn(g, frames, c.tau, () => new Float32Array(CELLS))
  const merged = []
  for (const ch of got.merged) {
    const regions = new Map<number, number>()
    for (const [q, r] of ch.regions) regions.set(q, card.put(await chainCard.region(r)))
    merged.push({ states: ch.states, picks: ch.picks, regions })
  }
  chainCard.destroy()
  const tr = await tracksOn(g, card, frames, (q) => f32s[q]!, c.tau)
  const est = await estimateOf(tr.ops, c.pairs.map((p) => ({ matrices: p.matrices, models: p.models, supports: p.supports })), merged, rigid, c.stride, c.n)
  tr.destroy()
  card.destroy()
  for (const b of [...frames, ...f32s]) b.destroy()
  return est.tracks
}

/** The order of a golden shot on `power`'s card fed the reference's frames and tracks (or, `own`, the tab's own tracks
 * of the reference's luma: `ownTracks`); its cost. `stamps` false: the card's work timed as on a device without
 * timestamp-query (wire2, H4: by the wall). */
const orderCase = async (power: Power, name: string, own = false, stamps = true) => {
  const g = stamps ? await gpu(power) : { ...await gpu(power), timestamps: false }
  const base = `order/${name}`
  const c = await goldenJson<OrderCase>(`${base}/case.json`)
  const tracks = own ? await ownTracks(g, name) : tracksOf(c, new Float64Array(await golden(`${base}/tracks.f64`)))
  const table = new Float32Array(await golden('to_float.f32'))
  const t0 = performance.now()
  const buffers = new Map<number, GPUBuffer>()
  for (const [i, q] of c.kept.entries()) buffers.set(q, storage(g.device, frameWords(new Uint16Array(await golden(`${base}/frames.u16`, i * FRAME, FRAME)))))
  const upload = performance.now() - t0
  const frame = (q: number) => {
    const b = buffers.get(q)
    if (!b) throw new Error(`frame ${q} is not among the case's kept frames`)
    return b
  }
  const o = await orderOn(g, table, { readGrids: true })
  const result: Record<string, unknown> = { name, power, info: g.info, upload, own }
  try {
    // the host's own lead, speeds and frames apart against the reference's
    const lead = leadOf(tracks)
    result.lead = [lead ?? null, c.lead]
    result.speeds = tracks.map((t, i) => [moves(t) ? speedOf(t) : null, c.tracks[i]?.speed ?? null])
    // tau: the track of most support (the first of equals), its eight pairs
    const pairs = c.noise.filter((e): e is Extract<OrderCase['noise'][number], { n: number }> => 'n' in e)
    const which = c.noise.find((e): e is { tau: number, track: number } => 'tau' in e)
    if (which) {
      // the track of most support (the first of equals): the reference's own, or the tab's
      let most = 0
      tracks.forEach((t, i) => { if (t.support > tracks[most]!.support) most = i })
      const track = tracks[own ? most : which.track]!
      const steps = pairs.map((p) => stepOf(track, p.n))
      const t1 = performance.now()
      const got = await o.noise(frame, pairs.map((p) => p.n), steps)
      result.noise = {
        ms: performance.now() - t1, pairs: [noisePairs(c.n), pairs.map((p) => p.n)], steps: steps.map((s, k) => largest(s, pairs[k]!.step)),
        lows: got.lows.map((l, k) => ({ ...l, ref: { inside: pairs[k]!.inside, count: pairs[k]!.count, k: pairs[k]!.k, low: pairs[k]!.low } })),
        tau: [got.tau, which.tau], translation: pairs.every((p) => p.translation), track: which.track,
      }
    }
    // each other track's sampled frames: their front counts on the card, the share's median by the host
    const lead0 = own ? lead : c.lead
    const shares: number[] = tracks.map((_, i) => (i === lead0 ? 1 : 0))
    const others: unknown[] = []
    const tau = (result.noise as { tau: [number, number] } | undefined)?.tau[0] ?? c.tau!
    const othersOf = own ? tracks.flatMap((_, i) => (lead0 === undefined || lead0 === null || i === lead0 ? [] : [{ track: i, apart: [] as number[], picks: [] as number[], share: NaN, seen: [] as number[] }])) : c.others
    for (const other of othersOf) {
      const back = tracks[lead0!]!, front = tracks[other.track]!
      const { apart, picks } = apartOf(back, front)
      const t1 = performance.now()
      // the card's own tau (wire2, T2: as the analyst's shadow runs it), the reference's where the case has none
      const thr = tau
      const want = own ? picks : other.picks
      // (the tab's own tracks) a sampled frame the reference did not sample has no frames in the case: said, not run
      const missing = want.flatMap((n) => [n - 1, n, n + 1]).filter((q) => !buffers.has(q))
      if (missing.length) {
        others.push({ track: other.track, picks: [picks, other.picks], missing })
        continue
      }
      const step = (n: number, m: number) => stepBetween((q) => matrixOf(front, q), n, m)
      const samples = want.map((n) => ({ n, step, moving: moves(front) }))
      const got = await o.fronts(frame, samples, (n, m) => stepBetween((q) => matrixOf(back, q), n, m), thr)
      const ms = performance.now() - t1
      const seen = got.map((p) => meanOf(p.count, W * H))
      shares[other.track] = shareOf(seen)
      const ref = c.picks.filter((p) => p.front === other.track)
      // each neighbour's counts of `_pair` against the tool's, and the lighting's grid against its cells: exact where
      // both steps are translations (the grid's values are differences of an exact warp), else the largest difference
      const translationOf = (m: number[]) => m[0] === 1 && m[1] === 0 && m[3] === 0 && m[4] === 1 && m[6] === 0 && m[7] === 0 && m[8] === 1
      const sides = own ? [] : got.flatMap((p, k) => (ref[k]?.sides ?? []).map((rs, j) => {
        const mine = p.sides[j]!, grid = p.grids!.subarray(j * GRID, (j + 1) * GRID)
        let off = 0, largest = 0
        rs.cells.forEach((v, x) => { const d = Math.abs(grid[x]! - v); if (d > 0) off++; largest = Math.max(largest, d) })
        return { n: p.n, m: rs.m, exact: translationOf(rs.back) && translationOf(rs.front), gridOff: off, gridLargest: largest,
          inside: [mine.inside, rs.inside], proven: [mine.proven, rs.proven], follows: [mine.follows, rs.follows], off: [mine.off, rs.off] }
      }))
      others.push({
        sides,
        track: other.track, ms, apart: own || JSON.stringify(apart) === JSON.stringify(other.apart), picks: [picks, own ? picks : other.picks],
        counts: got.map((p, k) => [p.count, ref[k]?.count ?? null]), proves: got.map((p) => p.proves), seen: [seen, other.seen], share: [shares[other.track], other.share],
      })
    }
    result.others = others
    // the cases were recorded from the reference with layers on (before e5e9bb3): held to it with the switch on
    const mine = orderOf(tracks, () => shares, true)
    result.order = { mine, ref: { order: c.order, reason: c.reason }, share: c.share, own }
    if (own) result.tracks = tracks.map((t) => ({ model: t.model, support: t.support, moves: moves(t) }))
    result.cost = { ...o.stats, wall: o.stats.wall, picks: c.picks.length, pairs: pairs.length }
  } finally {
    o.destroy()
    for (const b of buffers.values()) b.destroy()
  }
  result.uncaptured = [...g.uncaptured]
  return result
}

/** Count every pair of four-bit masks, then saturate each counter in a full group and a partial group. */
export const frontCounts = async (power: Power) => {
  const g = await gpu(power), { device } = g
  const pipe = await pipeline(device, 'front counts', evidenceShader, {}, 'frontCounts')
  const pixels = new Uint32Array(W * H + W * 64).fill(15)
  for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) {
    pixels[y * W + x] = x
    pixels[(H + y) * W + x] = y
  }
  for (let y = 16; y < 32; y++) {
    pixels.fill(13, y * W, y * W + 16)
    pixels.fill(13, (H + y) * W, (H + y) * W + 16)
  }
  const masks = storage(device, pixels), counts = storage(device, 3 * 16 * 4)
  const inputs: GPUBuffer[] = []
  try {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipe)
    for (const [i, rows] of [16, 16, 17].entries()) {
      const u = new Uint32Array(16)
      u[5] = i * 16
      u[6] = rows
      u[11] = i * 16
      const params = uniform(device, u)
      inputs.push(params)
      const resources = [params]
      resources[10] = masks
      resources[11] = counts
      pass.setBindGroup(0, bind(device, pipe, resources))
      pass.dispatchWorkgroups(1, Math.ceil(rows / 16))
    }
    pass.end()
    device.queue.submit([encoder.finish()])
    const values = new Uint32Array(await read(device, counts, counts.size))
    return { counts: [...values], uncaptured: [...g.uncaptured] }
  } finally {
    for (const b of [masks, counts, ...inputs]) b.destroy()
  }
}

/** Count quarter-pixel samples around a black centre with a red neighbour. */
export const colourRange = async (power: Power) => {
  const g = await gpu(power), { device } = g
  const header = 'fn bilinear(p: Place) -> vec3f {'
  const source = evidenceShader.replace(header, `var<private> visits: u32;\n${header} visits++;`) + `
    @compute @workgroup_size(4)
    fn testRange(@builtin(local_invocation_index) i: u32) {
      let lit = array<vec3f, 4>(vec3f(0.0625, 0, 0), vec3f(0.125, 0, 0), vec3f(0.5, 0, 0), vec3f(0, 0, 0.125));
      let miss = missAt(0u, 1, 1, Place(1, 1, true), vec3f(0), lit[i]);
      masks[2u * i] = u32(miss < u.thr);
      masks[2u * i + 1u] = visits;
    }`
  const pipe = await pipeline(device, 'quarter-pixel samples', source, {}, 'testRange')
  const pixels = new Uint32Array(3 * W * 2)
  for (let y = 0; y < 3; y++) pixels[2 * (y * W + 2)] = 65535
  const params = new Float32Array(16)
  params[0] = 0.125
  const buffers = [uniform(device, params), storage(device, units16()), storage(device, pixels),
    storage(device, identityRecord()), storage(device, 32)]
  const [u, table, neighbour, plan, out] = buffers
  try {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, [u, table, undefined, neighbour, plan,
      undefined, undefined, undefined, undefined, undefined, out]))
    pass.dispatchWorkgroups(1)
    pass.end()
    device.queue.submit([encoder.finish()])
    return { result: [...new Uint32Array(await read(device, out!, 32))], uncaptured: [...g.uncaptured] }
  } finally { for (const b of buffers) b.destroy() }
}

/** A moving boundary gives evidence only above the contrast threshold.
 * A flat neighbour can be far from the source even where the steps agree. */
export const motionContrast = async (power: Power) => {
  const g = await gpu(power)
  const card = await orderOn(g, units16())
  const pixels = new Uint16Array(W * H * 4)
  const black = storage(g.device, pixels)
  for (let y = 0; y < H; y++) pixels.fill(65535, (y * W + W / 2) * 4, (y + 1) * W * 4)
  const split = storage(g.device, pixels)
  const still = () => [1, 0, 0, 0, 1, 0, 0, 0, 1]
  const step = () => [1, 0, 16, 0, 1, 0, 0, 0, 1]
  try {
    const result = []
    for (const thr of [0.5, 0.49]) {
      const [row] = await card.fronts(() => split, [{ n: 1, step: still, moving: false }], step, thr)
      result.push(row!.sides[0])
    }
    const [flat] = await card.fronts((n) => n === 1 ? split : black, [{ n: 1, step, moving: false }], step, 0.02)
    result.push(flat!.sides[0])
    return { result, uncaptured: [...g.uncaptured] }
  } finally {
    card.destroy()
    split.destroy()
    black.destroy()
  }
}

/** What `graphic` counts of squares over a flat picture that the camera carries by `step` px a frame and `zoom` more for each
 * pixel to the right. Look k compares the frames `every` k and 4 on, and a square is drawn in both at the looks `at`. Each has a
 * block of 16 x 16 for itself. On the right a bar stands still whose edge lies between two blocks: 16 pixels in each of them, 8 in those
 * the frame cuts. At the bottom a line lies along the camera's path, in a light that changes. Gives the pixels, those of them that last,
 * the blocks of the zone to keep in place, `row`: how many of the 20 squares that always stand still lie in it, and `early`: the frames
 * read before the looks at them were announced. */
export const stillGraphic = async (power: Power, runs: { step: number, looks?: number, zoom?: number, every?: number }[]) => {
  const g = await gpu(power)
  type Square = { column: number, row: number, at?: readonly number[], size?: number, wide?: number, level?: number, change?: number, tint?: number, striped?: boolean, woven?: number, beside?: number }
  const line = (n: number, row: number, more: Omit<Square, 'column' | 'row'> = {}): Square[] => Array.from({ length: n }, (_, i) => ({ column: 4 + 4 * i, row, ...more }))
  const squares = [
    ...line(20, 8), // 28 pixels of outline each
    ...line(7, 2, { at: [3, 4, 5] }),
    ...line(2, 14, { at: [0, 1] }), ...line(3, 20, { at: [0, 2] }), ...line(4, 26, { at: [1] }), ...line(5, 32, { at: [7, 8] }),
    ...line(20, 38, { size: 4 }), ...line(20, 11, { size: 4, wide: 5 }), // 12 and 14 pixels of outline
    ...line(20, 44, { level: 20_000 + 20 * 257 }), ...line(20, 17, { level: 20_000 + 28 * 257 }), // faint
    ...line(20, 29, { level: 20_000, tint: 60 * 257 }), // red, as light as the ground
    ...line(6, 50, { change: -80 * 257 }), ...line(20, 56, { change: -100 * 257 }), // they fade by 4 frames on, to 37 and 17 codes
    ...line(20, 23, { striped: true }), // redrawn 4 frames on, with edges in another direction
    ...line(20, 34, { size: 28, wide: 1 }), // upright lines of one pixel
    ...line(20, 41, { woven: 16 * 257 }), // under a faint pattern 4 frames on, which turns the shape of their edges by 12 to 16 degrees
    ...line(20, 47, { level: 30_000, change: -20_000, beside: 60_000 }), // from lighter to darker than the ground
    ...line(20, 53, { change: -100 * 257, beside: 5000 }), // nearly gone 4 frames on
    ...line(3, 5, { at: [2, 3, 4, 5] }), ...line(2, 59, { at: [0, 1, 2] }),
  ]
  const results = []
  for (const { step, looks = 3, zoom = 0, every = 10 } of runs) {
    const card = await orderOn(g, units16())
    const frames = new Map<number, GPUBuffer>(), ready = new Set<number>()
    let early = 0
    const frame = (n: number) => {
      if (!ready.has(n)) early++
      const made = frames.get(n)
      if (made) return made
      const pixels = new Uint16Array(W * H * 4).fill(20_000), later = n % every > 0
      const draw = (x: number, y: number, size: number, level: number, wide = size, tint = 0, striped = false, woven = 0) => {
        for (let r = 0; r < size; r++) if (!striped || r % 4 < 2) for (let c = 0; c < wide; c++) {
          const v = c % 2 ? level + woven : level - woven
          pixels.set([v + tint, v, v - tint], ((y + r) * W + x + c) * 4)
        }
      }
      for (const { column, row, at, size = 8, wide, level = 50_000, change = 0, tint, striped, woven = 0, beside } of squares) {
        if (!at || at.includes(Math.floor(n / every))) draw(16 * column + 4, 16 * row + 4, size, level + (later ? change : 0), wide, tint, striped && later, later ? woven : 0)
        // where a step of 5 px a frame brings the square to, so that the camera explains it far worse than its own place does
        if (beside) draw(16 * column + (later ? 21 : -19), 16 * row + 1, 14, beside)
      }
      // the camera carries a line along itself, whose light rises and falls: with the step taken the wrong way it seems to stand
      for (let i = 0; i < 700; i++) draw(400 + Math.round(step * n) + i, 16 * 65 + 4, 4, (140 + 2 * Math.abs(i % 100 - 50)) * 257, 1)
      for (let r = 0; r < H; r++) pixels.fill(50_000, (r * W + 16 * 105) * 4, (r + 1) * W * 4)
      draw(0, H - 4, 4, later ? 50_000 - 60 * 257 : 50_000, W)
      const buffer = storage(g.device, pixels)
      frames.set(n, buffer)
      return buffer
    }
    const batches: number[] = []
    try {
      const { pixels, lasting, zone } = await card.graphic(frame, Array.from({ length: looks }, (_, k) => [every * k, every * k + 4] as const),
        (n, m) => [1 + zoom * (m - n), 0, step * (m - n), 0, 1, 0, 0, 0, 1], async (batch) => {
          await new Promise((resolve) => setTimeout(resolve))
          batches.push(batch.length)
          for (const n of batch.flat()) ready.add(n)
        })
      const kept = (i: number) => zone ? zone[i >> 5]! >>> (i & 31) & 1 : 0
      results.push({
        pixels, lasting, blocks: Array.from({ length: 256 * 32 }, (_, i) => kept(i)).reduce((a, b) => a + b), batches, early,
        row: squares.slice(0, 20).reduce((sum, { column, row }) => sum + kept(row * (W / 16) + column), 0),
      })
    } finally {
      card.destroy()
      for (const b of frames.values()) b.destroy()
    }
  }
  return { results, uncaptured: [...g.uncaptured] }
}

/** Stationary RGB test on three strips, including a colour change at equal luma and one just below the bound. */
export const colourStrips = async (power: Power) => {
  const g = await gpu(power)
  const o = await orderOn(g, units16())
  const base = new Uint16Array(W * H * 4).fill(32_768)
  const plain = storage(g.device, base)
  for (let y = 0; y < H; y++) {
    const i = y * W * 4
    base[i] = 32_768 + 7152
    base[i + 1] = 32_768 - 2126
    base[i + 6] = 32_768 + 9 * 257
    base[i + 10] = 32_768 + 5 * 257
  }
  const striped = storage(g.device, base)
  try {
    const frame = (q: number) => q === 0 ? striped : plain
    const low = await o.outside(frame, [0, 1], 4 / 255)
    const high = await o.outside(frame, [0, 1], 8 / 255)
    // Moving the 2074th difference into the band proves motion only
    // above the maximum noise threshold, even on a quiet picture.
    const proofs = []
    for (const [codes, last] of [[10, 524 * W - 1], [10, 556 * W - 1], [6, 556 * W - 1]] as const) {
      base.fill(32_768)
      for (let i = 0; i < 2073; i++) base[4 * (524 * W + i)] = 32_768 + codes * 257
      base[4 * last] = 32_768 + codes * 257
      g.device.queue.writeBuffer(striped, 0, base)
      const sample = await o.noise(frame, [0], [[1, 0, 2.25, 0, 1, -1.5, 0, 0, 1]], true)
      proofs.push({ motion: !!sample.motion, complete: await o.outside(frame, [0], 8 / 255) })
    }
    return { low, high, proofs, uncaptured: [...g.uncaptured] }
  } finally {
    o.destroy()
    plain.destroy()
    striped.destroy()
  }
}

/** Compare both noise selectors with a sorted list for tiny, cropped and full-frame overlaps. */
export const noiseRanks = async (power: Power) => {
  const g = await gpu(power)
  const table = units16()
  const pixels = new Uint16Array(W * H * 4)
  const zero = storage(g.device, pixels)
  for (let i = 1; i < W * H; i++) pixels[i * 4] = 300 + (i * 7919) % 509
  const source = storage(g.device, pixels)
  const frame = (q: number) => q === 0 ? source : zero
  const crops = [[1, 1], [7, 1], [8, 1], [9, 7], [8, 8], [10, 7], [71, 1], [W, H]] as const
  const steps = crops.map(([w, h]) => [1, 0, W - w, 0, 1, H - h, 0, 0, 1])
  const expected = crops.map(([w, h]) => {
    const inside = w * h, count = Math.ceil(inside / 7), k = Math.trunc(0.3 * count) + 1
    const sorted = Float32Array.from({ length: count }, (_, i) => {
      const x = (7 * i) % w, y = Math.floor(7 * i / w)
      return table[pixels[4 * (y * W + x)]!]!
    }).sort()
    return { inside, count, k, low: sorted[k - 1]! }
  })
  const measure = async (hostNoise: boolean) => {
    const card = await orderOn(g, table, { hostNoise })
    try {
      const result = await card.noise(frame, steps.map(() => 0), steps)
      const bytes = card.stats.readBytes - (g.timestamps ? 16 * card.stats.bands : 0)
      let refused = false
      try {
        await card.noise(frame, [0], [[1, 0, W, 0, 1, 0, 0, 0, 1]])
      } catch (error) {
        if (error !== NO_NOISE) throw error
        refused = true
      }
      return { ...result, bytes, refused }
    } finally {
      card.destroy()
    }
  }
  try {
    return { expected, host: await measure(true), device: await measure(false), uncaptured: [...g.uncaptured] }
  } finally {
    source.destroy()
    zero.destroy()
  }
}

/** Compare the selected noise values on coloured inputs with the original full scan.
 * Include a cropped overlap, a zoom and a nonseparable fallback in the same call. */
export const noiseMotion = async (power: Power) => {
  const g = await gpu(power), table = units16()
  const pixels = new Uint16Array(W * H * 4)
  let seed = 413
  const picture = () => {
    for (let i = 0; i < pixels.length; i++) {
      seed = Math.imul(seed, 1664525) + 1013904223
      pixels[i] = seed >>> 16
    }
    return storage(g.device, pixels)
  }
  const images = [picture(), picture()]
  const move = (x: number, y: number): Matrix => [1, 0, x, 0, 1, y, 0, 0, 1]
  const steps = [
    move(-13.375, 2.625), move(0.5, -0.5), move(7, -12.125), move(-3.75, 0),
    move(-1919.25, 1062.375), move(1910.75, -1079.125),
    [1.013, 0, -12.5, 0, 0.981, 6.75, 0, 0, 1],
    [1, 0.001, 1, -0.001, 1, 2.5, 0, 0, 1],
  ]
  const measure = async (hostNoise: boolean) => {
    const card = await orderOn(g, table, { hostNoise, perRow: { noiseSample: 0.5 } })
    try {
      const result = await card.noise(q => images[q]!, steps.map(() => 0), steps)
      return { result, sampled: 'noiseSample' in card.stats.longestOf, scanned: 'noiseDiff' in card.stats.longestOf }
    } finally {
      card.destroy()
    }
  }
  try {
    return { full: await measure(true), live: await measure(false), uncaptured: [...g.uncaptured] }
  } finally {
    for (const b of images) b.destroy()
  }
}

/** A translated colour ramp with a known nonzero lighting difference in every cell, including the cropped sides. */
export const shiftedLight = async (power: Power) => {
  const g = await gpu(power), table = units16()
  const pixels = new Uint16Array(W * H * 4)
  const ramp = (dx: number, dy: number, lift: number) => {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const i = 4 * (y * W + x)
      pixels[i] = 35000 + 10 * (x - dx) + lift
      pixels[i + 1] = 37000 + 16 * (y - dy) + lift
      pixels[i + 2] = 33000 + 7 * (x - dx + y - dy) + lift
    }
    return storage(g.device, pixels)
  }
  const frames = [ramp(-9, 7, 1024), ramp(0, 0, 0), ramp(9, -7, 1024)]
  const movement = (n: number, m: number) => [1, 0, 9 * (m - n), 0, 1, -7 * (m - n), 0, 0, 1]
  const card = await orderOn(g, table, { readGrids: true })
  try {
    const [r] = await card.fronts((i) => frames[i]!, [{ n: 1, step: movement, moving: false }], movement, 0.02)
    const difference = table[35000 + 1024]! - table[35000]!
    const errors = r?.grids?.filter((v) => v !== difference).length
    // The second front uses the scratch image between two reads of the lead.
    const lead = (n: number, m: number) => [1, 0, 4.5 * (m - n), 0, 1, -3.5 * (m - n), 0, 0, 1]
    const samples = [
      { n: 1, step: () => [1, 0, 0, 0, 1, 0, 0, 0, 1], moving: false },
      { n: 1, step: (n: number, m: number) => lead(m, n), moving: true },
      { n: 1, step: movement, moving: true },
    ]
    const together = await card.fronts((i) => frames[i]!, samples, lead, 0.02)
    let sharedErrors = 0
    for (const [i, sample] of samples.entries()) {
      const [single] = await card.fronts((j) => frames[j]!, [sample], lead, 0.02)
      const { grids: a, ...counts } = single!
      const { grids: b, ...actual } = together[i]!
      if (a?.length !== 2 * GRID || b?.length !== a.length || JSON.stringify(counts) !== JSON.stringify(actual)) {
        sharedErrors++
      } else sharedErrors += a.filter((v, j) => !Object.is(v, b[j])).length
    }
    return { errors, sharedErrors, length: r?.grids?.length, uncaptured: [...g.uncaptured] }
  } finally {
    card.destroy()
    for (const f of frames) f.destroy()
  }
}

/** Use constant neighbours so every qualifying pixel of a cell has a known signed difference. */
export const lighting = async (power: Power) => {
  const g = await gpu(power), table = units16()
  const mid = storage(g.device, new Uint16Array(W * H * 4).fill(32768))
  const dark = storage(g.device, W * H * 8)
  const pixels = new Uint16Array(W * H * 4), cells = new Float32Array(GRID * 2)
  for (let k = 0; k < GRID / 3; k++) {
    const n = [0, 320, 321, 1600][k % 4]!
    for (let c = 0; c < 3; c++) {
      const code = 32768 + ((k * 13 + c * 7) % 37 - 18) * 79
      cells.set([table[32768]! - table[code]!, n], 2 * (c * GRID / 3 + k))
      const start = Math.floor(k / 48) * 40 * W + (k % 48) * 40
      for (let p = 0; p < n; p++) pixels[4 * (start + Math.floor(p / 40) * W + p % 40) + c] = code
    }
  }
  const field = storage(g.device, pixels)
  const expected = new Uint32Array(finished(cells).buffer)
  const frame = (q: number) => q === 1 ? field : q === 3 ? dark : mid
  const identity = () => [1, 0, 0, 0, 1, 0, 0, 0, 1]
  const measure = async (hostGrid: boolean) => {
    const card = await orderOn(g, table, { hostGrid, readGrids: true })
    try {
      const result = await card.fronts(frame, [1, 3].map((n) => ({ n, step: identity, moving: false })), identity, 0.02)
      let errors = 0
      for (const { n, grids } of result) {
        if (grids?.length !== 2 * GRID) throw new Error('Missing diagnostic grids')
        new Uint32Array(grids.buffer, grids.byteOffset, grids.length).forEach((v, i) => {
          if (v !== (n === 1 ? expected[i % GRID] : 0)) errors++
        })
      }
      return { errors, reads: card.stats.reads, counts: result.map((p) => p.counts) }
    } finally {
      card.destroy()
    }
  }
  try {
    return { host: await measure(true), device: await measure(false), uncaptured: [...g.uncaptured] }
  } finally {
    for (const b of [mid, dark, field]) b.destroy()
  }
}

/** Compare all three grid channels and their accounting, including untouched words on both sides. */
export const gridMedians = async (power: Power) => {
  const g = await gpu(power), { device } = g
  const n = GRID / 3, slots = 9, at = 14, grid = 13, side = 1, p1 = 5
  const counts = p1 + 8 + 4 * side
  const inf = Math.fround(3e38), guard = 0x47abcd12
  const data = new Float32Array(at + 2 * GRID * slots + 17)
  const expected = new Uint32Array(grid + GRID * slots + 19).fill(guard)
  const sums = [0, 1].map(() => new Uint32Array(counts + 4 * slots + 9).fill(guard))
  let selections = 0
  for (let c = 0; c < slots * 3; c++) {
    const valid: number[] = []
    const index = counts + 4 * Math.floor(c / 3) + c % 3
    for (const result of sums) result[index] = 0
    for (let k = 0; k < n; k++) {
      let value = ((k * 73 + c) % 113 - 56) / 1024
      let count = [320, 321, 1600, 1, 0][k % 5]!
      if (c === 0) { count = 1600; value = k % 3 ? -0 : 0 }
      if (c === 1) count = 0
      if (c === 2) count = 320
      if (c === 3 || c === 4) {
        count = k === 255 || k === 256 ? 321 : 320
        value = (k === 255) === (c === 3) ? -0 : 0
      }
      if (c === 5) {
        // One negative, two zeros in raster order, two positives. The second zero is last.
        count = [0, 1, 2, 256, n - 1].includes(k) ? 1600 : 1
        value = k < 3 ? [1, -1, 2][k]! : k === n - 1 ? -0 : 0
      }
      if (c >= 6 && c < 12) {
        count = k < (c < 8 ? n - 1 : 648) ? 321 : 320
        const v = c < 8 ? 0.125 + ((k * 311) % 65536) * 2 ** -26
          : c < 10 ? (k % 2 ? 2 ** -32 : 2) : (k < 324 ? 0.125 : 0.125 + 2 ** -26)
        value = c % 2 ? -v : v
      }
      if (c === 12) { count = 321; value = k + 1 }
      if (c === 13) { count = k === n - 1 ? 321 : 0; value = -0.125 }
      if (c === 14) { count = k === 0 ? 1600 : 320; value = 0.125 }
      if (c === 15 || c === 16) {
        count = k % 2 ? 320 : 1600
        value = k < 512 ? -1 : k < 544 ? (k % 4 ? 0 : -0) : (c === 15 ? 0.001 : -0.001)
      }
      if (c === 17) { count = k % 2 ? 321 : 0; value = k % 3 ? 0 : -0 }
      if (c >= 18) { count = 0; value = inf }
      if (count === 0) value = inf
      if (c >= 18 && (k === n - 1 || c === 26)) {
        value = [0, inf, -inf, 0, -0.5, -inf, inf, 0.25, 0][c - 18]!
        count = [0, 1, 0, 1601, 320.5, 321, 1600, 0, 0][c - 18]!
      }
      data.set([value, count], at + 2 * (c * n + k))
      if (count > 320) valid.push(Math.fround(value))
      const bad = c >= 18 && (k === n - 1 || c === 26)
      sums[0]![index]! += Math.trunc(count)
      sums[1]![index]! += bad ? W * H + 1 : count
    }
    if (valid.length > 0 && valid.length < n && valid.sort((a, b) => a - b)[(valid.length - 1) >> 1] !== 0) selections++
  }
  for (let i = 0; i < slots; i++) {
    expected.set(new Uint32Array(finished(data, at + i * 2 * GRID).buffer), grid + i * GRID)
    for (const result of sums) result[counts + 4 * i + 3] = 3
  }
  const cells = storage(device, data)
  const errors: string[] = []
  let reads = 0
  try {
    for (const mode of [0, 1, 2]) {
      const marked = Math.min(mode, 1)
      const code = mode === 2 ? holdsShader.replace('let flip = select(0u, 0xffffffffu, negative);',
        'if (li == 0u) { atomicAdd(&hres[u.p1], 1u); } let flip = select(0u, 0xffffffffu, negative);') : holdsShader
      const pipe = await pipeline(device, 'direct grid medians', code, { HOLDS: 0, TAG: 0 }, 'holdsGrid')
      const params = new Uint32Array(16)
      params.set([side, at, 0, grid, marked, p1], 10)
      const u = uniform(device, params)
      const initial = new Uint32Array(sums[marked]!.length).fill(guard)
      initial.fill(0, counts, counts + slots * 4)
      initial[p1] = 0
      const result = storage(device, initial)
      const output = storage(device, new Uint32Array(expected.length).fill(guard))
      try {
        const resources = [u]
        resources[8] = cells
        resources[17] = result
        resources[18] = output
        const enc = device.createCommandEncoder(), pass = enc.beginComputePass()
        pass.setPipeline(pipe)
        pass.setBindGroup(0, bind(device, pipe, resources))
        pass.dispatchWorkgroups(3, slots)
        pass.end()
        device.queue.submit([enc.finish()])
        const got = new Uint32Array(await read(device, output))
        const words = new Uint32Array(await read(device, result))
        if (mode === 2) reads = words[p1]!
        const expectedCounts = sums[marked]!.slice()
        expectedCounts[p1] = mode === 2 ? selections : 0
        const compare = (a: Uint32Array, b: Uint32Array, kind: string) => {
          if (a.length !== b.length) throw new Error('Incomplete grid read')
          a.forEach((v, i) => {
            if (v !== b[i] && errors.length < 8) errors.push(`${kind} ${mode}/${i}: ${v} != ${b[i]}`)
          })
        }
        compare(got, expected, 'grid')
        compare(words, expectedCounts, 'counts')
      } finally {
        for (const b of [u, result, output]) b.destroy()
      }
    }
  } finally {
    cells.destroy()
  }
  return { errors, reads, selections, uncaptured: [...g.uncaptured] }
}

// Exact old lower median, including the sign of tied zeros. Descending stages swap equal values.
const bitonic = (values: Float32Array, n: number) => {
  for (let size = 2; size <= 2048; size *= 2) {
    for (let stride = size / 2; stride; stride >>= 1) {
      for (let t = 0; t < 1024; t++) {
        const i = 2 * t - (t & (stride - 1)), j = i + stride
        const a = values[i]!, b = values[j]!
        if ((a > b) === ((i & size) === 0)) { values[i] = b; values[j] = a }
      }
    }
  }
  return values[(n - 1) >> 1]!
}

/** Check a band away from the first row and output slot, including a stale last pixel and both tag modes. */
export const cellMedians = async (power: Power) => {
  const g = await gpu(power), { device } = g
  const y0 = 1, base = 16
  const data = new Float32Array((y0 + 1) * W * 40 * 4)
  const sizes = [0, 1, 319, 320, 321, 322, 799, 800, 1599, 1600, 1111, 1600]
  const inf = Math.fround(3e38)
  const expected = Array.from({ length: 48 }, (_, cell) => {
    const n = sizes[cell % sizes.length]!
    const values = Array.from({ length: 3 }, () => new Float32Array(2048).fill(inf))
    for (let k = 0; k < 1600; k++) {
      const offset = 4 * ((y0 * 40 + Math.floor(k / 40)) * W + cell * 40 + k % 40)
      const i = (k * 397 + cell) % 1600
      data[offset + 3] = i < n ? 7 : -7
      if (i >= n) continue
      data[offset] = ((k * 65537 + cell * 251) % 1601 - 800) / 8192
      // The lower middle key is unique after two or three bytes.
      // In another cell a repeated suffix wraps the high bits of its bin.
      if (cell === 11) data[offset] = k === 0 ? 0.15 + 43981 * 2 ** -26 : k < 800 ? 0.14 : 0.16
      if (cell === 23) data[offset] = -0.1875 - (k === 1599 ? 471 : k < 799 ? 768 : 128) * 2 ** -26
      if (cell === 35) data[offset] = 0.125 + 65535 * 2 ** -26
      // Either sign, a common leading nibble or an outlier, and a sum
      // of 33 suffixes that wraps to zero while the median ends in ones.
      if (cell === 9) data[offset] = k < 800 ? -0.125 : 0.125
      if (cell === 21) data[offset] = k < 783 ? 0.12 : k < 816 ? 0.125 + (k === 783 ? 32 : 65535) * 2 ** -26 : 2
      if (cell === 33) data[offset] = k < 800 ? 2 ** -32 : 2 ** -28
      if (cell === 45) data[offset] = k < 800 ? -2 : -0.5
      data[offset + 1] = Math.sign(i - ((n - 1) >> 1) + (cell % 3) - 1)
      // 799 or 800 values before the cut. Four lane residues each hold up to 200.
      if (cell === 9 || cell === 11 || cell === 21 || cell === 23) {
        const first = k % 8 < 4 && (cell % 12 === 9 || k !== 0)
        const negative = cell >= 20
        const magnitude = first !== negative ? 2 ** -7 - 2 ** -31 : 2 ** -7
        data[offset + 1] = negative ? -magnitude : magnitude
      }
      data[offset + 2] = cell < 24 ? (k % 3 ? -0 : 0) : Math.fround(0.125 + ((k * 31) % 71) * 2 ** -26)
      values.forEach((v, c) => { v[k] = data[offset + c]! })
    }
    return { n, medians: values.map((v) => n === 0 ? inf : n <= 320 ? 0 : bitonic(v, n)) }
  })
  data[data.length - 1] = 6
  const diff = storage(device, data)
  const errors: string[] = []
  let rounds = 0
  try {
    for (const slot of [0, 7]) {
      const source = slot ? evidenceShader : holdsShader
      const pipe = await pipeline(device, 'direct cell medians', source, slot ? {} : { HOLDS: 0, TAG: 0 }, 'cellMedians')
      const u = uniform(device, new Uint32Array(16).fill(y0, 5, 6).fill(slot, 7, 8).fill(base, 11, 12))
      const cells = storage(device, (base + GRID * 2) * 4)
      try {
        const enc = device.createCommandEncoder(), pass = enc.beginComputePass()
        pass.setPipeline(pipe)
        pass.setBindGroup(0, bind(device, pipe, [u, ...Array<undefined>(6), diff, cells]))
        pass.dispatchWorkgroups(48, 3)
        pass.end()
        device.queue.submit([enc.finish()])
        const raw = new Float32Array(await read(device, cells, cells.size))
        expected.forEach(({ n, medians }, cell) => medians.forEach((v, c) => {
          const at = base + 2 * (y0 * 48 + cell + c * GRID / 3)
          const stale = slot !== 0 && cell === 47
          if (raw[at + 1] !== (stale ? 0 : n) || !Object.is(raw[at], stale ? 0 : v)) errors.push(`${slot}/${cell}/${c}`)
        }))
        if (slot) {
          // One cell. The middle green is unique at 20 bits. The other
          // channels have constant low bytes, one of each sign.
          for (let k = 0; k < 1600; k++) {
            const at = 4 * ((40 * y0 + Math.floor(k / 40)) * W + k % 40)
            const green = 0.125 + (k < 799 ? 0 : k === 799 ? 1 : 2) * 2 ** -14
            const cut = 1 / 128, below = cut - 2 ** -31
            data.set([k < 799 ? below : cut, green, k < 800 ? -cut : -below, 7], at)
            // The next three groups read cell 3. Exactly 32 keys share
            // the median's first two bytes. Red settles at zero, green
            // at the largest suffix. Blue must visit the last byte.
            const low = k < 784, high = k >= 816
            const value = (suffix: number) => low ? 1 / 256 : high ? 2 : 0.125 + suffix * 2 ** -26
            data.set([value(k < 800 ? 0 : 1), value(k < 799 ? 65534 : 65535), value(k - 784), 7], at + 3 * 40 * 4)
          }
          device.queue.writeBuffer(diff, 0, data)
          const code = source.replace('let shift = 24u - 8u * round;',
            'if (li == 0u) { atomicAdd(&visits, 1u); } let shift = 24u - 8u * round;')
            .replace('let hit = 1u |', 'if (round == 0u) { atomicAdd(&visits, 256u); } let hit = 1u |')
            + '\n@group(0) @binding(19) var<storage, read_write> visits: atomic<u32>;'
          const counted = await pipeline(device, 'count median rounds', code, {}, 'cellMedians')
          const counter = storage(device, 4)
          try {
            const fields: GPUBuffer[] = [u]
            fields[7] = diff
            fields[8] = cells
            fields[19] = counter
            const e = device.createCommandEncoder(), p = e.beginComputePass()
            p.setPipeline(counted)
            p.setBindGroup(0, bind(device, counted, fields))
            p.dispatchWorkgroups(6, 1)
            p.end()
            device.queue.submit([e.finish()])
            const visits = new Uint32Array(await read(device, counter, 4))[0]!
            rounds = visits & 255
            // The 1/128 cut belongs to the larger magnitude range on both sides of zero.
            if ((visits >>> 8) !== 801 + 1600 + 800 + 3 * 816) errors.push(`first histogram: ${visits >>> 8} hits`)
            const result = new Float32Array(await read(device, cells, cells.size))
            for (const [c, suffix] of [0, 65535, 15].entries()) {
              const offset = base + 2 * (y0 * 48 + 3 + c * GRID / 3)
              if (result[offset] !== 0.125 + suffix * 2 ** -26 || result[offset + 1] !== 1600) errors.push(`32 hits/${c}`)
            }
          } finally { counter.destroy() }
        }
      } finally {
        u.destroy()
        cells.destroy()
      }
    }
  } finally {
    diff.destroy()
  }
  return { errors, rounds, uncaptured: [...g.uncaptured] }
}

/** Check every native RGB code in each channel, with and without the exact scale. */
export const nativeChannels = async (power: Power) => {
  const g = await gpu(power)
  const { device } = g
  const source = evidenceShader + `
    @group(0) @binding(14) var<storage, read_write> channels: array<vec4f>;
    @compute @workgroup_size(128)
    fn ramp(@builtin(global_invocation_id) id: vec3u) {
      let k = id.x;
      let c = codeOf(k | ((65535u - k) << 16u), (k ^ 43690u) | 0xffff0000u);
      channels[k] = vec4f(c, 1.0);
    }`
  const table = units16().slice()
  const input = storage(device, table)
  const out = storage(device, 65536 * 16)
  const u = uniform(device, new Uint32Array(16))
  const errors: number[] = []
  try {
    for (const modified of [false, true]) {
      if (modified) {
        table[65535] = 0.75
        device.queue.writeBuffer(input, 0, table)
      }
      const pipe = await pipeline(device, 'native channels', source, { UNIT16: scale16Of(table) }, 'ramp')
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipe)
      pass.setBindGroup(0, bind(device, pipe, [u, input, ...Array<undefined>(12), out]))
      pass.dispatchWorkgroups(512)
      pass.end()
      device.queue.submit([encoder.finish()])
      const data = new Float32Array(await read(device, out, out.size))
      let wrong = 0
      for (let i = 0; i < 65536; i++) {
        if (!Object.is(data[4 * i], table[i]) || !Object.is(data[4 * i + 1], table[65535 - i]) ||
          !Object.is(data[4 * i + 2], table[i ^ 43690]) || data[4 * i + 3] !== 1) wrong++
      }
      errors.push(wrong)
    }
  } finally {
    for (const b of [input, out, u]) b.destroy()
  }
  return { errors, uncaptured: [...g.uncaptured] }
}

declare global { interface Window { order: Record<string, (...a: never[]) => unknown> } }
window.order = { orderCase, shiftedLight, colourStrips, colourRange, noiseMotion, noiseRanks, lighting, cellMedians, gridMedians, nativeChannels, frontCounts, motionContrast, stillGraphic }
const info = document.createElement('pre')
info.textContent = 'order: window.order.orderCase(power, name)'
document.body.append(info)
