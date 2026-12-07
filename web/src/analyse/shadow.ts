/** The tab's own analysis IN SHADOW (wire2, the lead's decision of 2026-12-06; analysis1 spec slices 3 to 5): per shot
 * the scout and its seeds let through, on a card whose arithmetic check passed, the chains (src/link/chains.ts), the
 * tracks (src/link/solve.ts on the card) and the order of the modes (src/gate) run on the tab's own frames. What it finds
 * is kept beside the oracle's entry and changes nothing the page converts. The analyst loads this module only when it is
 * asked for it (its option `shadow`, the page's `?shadow=1`).
 *
 * The reads, on a frame source of its own (its own decoder; the player's word holds them as it holds the analyst's):
 * - the first read is the analyst's: the shot's half precision luma, let go once the scout has run, as before;
 * - the second reads the shot again in order and keeps every frame's luma twice, half precision (the scout's, for the
 *   chains and the tracks' card) and float32 (`_measure`'s, src/wgsl/luma32.wgsl), until the tracks are made: 12.4 MB a
 *   frame, 4.5 GB at the longest shot (360 frames). The design of a window instead (order1's NOTES) needs the tracks'
 *   reads made asynchronous and a seek a judged run; not built;
 * - the third, only where the order asks the shares, reads the shot from the first frame tau or the evidence reads to
 *   the last, and keeps the RGBA bytes of those frames only (8.3 MB each, at most 16 and 24 a track other than the
 *   lead), read as the renderer reads the tab's frames (src/gate/evidence.ts `tabTable`). */

import type { Gpu } from '../device.ts'
import type { Feed, Kind } from '../source/index.ts'
import type { Scouted } from '../scout/index.ts'
import type { Track } from '../record/track.ts'
import type { Chain } from '../link/chains.ts'
import type { TrackPair } from '../link/solve.ts'

import { bind, caught, pipeline, storage, uniform } from '../device.ts'
import { H, W } from '../host.ts'
import { cardOn } from '../link/card.ts'
import { chains, inverse, rigidOf, shareOf } from '../link/chains.ts'
import { estimateOf } from '../link/solve.ts'
import { tracksOn } from '../link/tracks.ts'
import { matrixOf, moves, runs } from '../record/track.ts'
import { GAIN, repairOf, rowOf, UNIT } from '../source/host.ts'
import { frameSource } from '../source/index.ts'
import { orderOn, tabTable } from '../gate/evidence.ts'
import { apartOf, leadOf, meanOf, noisePairs, orderOf, shareOf as medianShare, stepBetween, stepOf } from '../gate/order.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import luma32Wgsl from '../wgsl/luma32.wgsl?raw'

const CELLS = 32400
const CHUNK = 24
/** (wire3) Bytes of the scout's decisive cells read back at once at most: 64 MiB, 518 candidates (a pair holds 13 at
 * most, 1.7 MB) */
const CELLS_PIECE = 64 * 1024 * 1024

/** (wire3, the review of 5c6c457, 6) The pairs whose cells are read (`sizes[q]` bytes, 0: none), in order, cut in
 * pieces of at most `cap` bytes (a pair larger than `cap` alone). */
export const piecesOf = (sizes: number[], cap: number) => {
  const out: number[][] = []
  let cur: number[] = [], at = 0
  sizes.forEach((n, q) => {
    if (!n) return
    if (cur.length && at + n > cap) { out.push(cur); cur = []; at = 0 }
    cur.push(q)
    at += n
  })
  if (cur.length) out.push(cur)
  return out
}
/** The longest shot the shadow links (wire2, measured): its two lumas, 12.4 MB a frame, come on top of the analyst's
 * own (the GPU process at 4.7 GB with the shadow off, 7.05 GB with it on beside a shot of 191 frames): 240 frames keep
 * it near 7.6 GiB, under the 8 GiB a process may take here. A longer one is `long`: not linked (slice 6 needs the
 * window of order1's design for it). */
export const LONGEST = 240
export const linkable = (frames: number) => frames <= LONGEST

/** episode._brief of a track: its model, support, holds, px a frame and largest step at the frame's centre. */
export const briefOf = (t: Track) => {
  const ms = t.matrices ? Array.from({ length: t.frames }, (_, n) => Array.from(t.matrices!.subarray(9 * n, 9 * n + 9))) : [[1, 0, 0, 0, 1, 0, 0, 0, 1]]
  const seen = ms.map((m) => { const v = inverse(m), d = v[6]! * 959.5 + v[7]! * 539.5 + v[8]!; return [(v[0]! * 959.5 + v[1]! * 539.5 + v[2]!) / d, (v[3]! * 959.5 + v[4]! * 539.5 + v[5]!) / d] })
  const steps = seen.length > 1 ? seen.slice(1).map((p, n) => Math.hypot(p[0]! - seen[n]![0]!, p[1]! - seen[n]![1]!)) : [0]
  const r2 = (x: number) => Math.round(x * 100) / 100
  return { model: t.model, support: Math.round(t.support * 1e4) / 1e4, holds: t.matrices ? runs(t).length : 1, 'px per frame': r2(steps.reduce((a, b) => a + b, 0) / steps.length), 'largest step': r2(Math.max(...steps)) }
}

/** The stage that ends a shot by the tab's own account (spec 1.1): no moving track, too slow, too little support, the
 * shares over 0.5% (layers first: source timing in the tab), or on to the moved attempt; `unreadable` a read refused;
 * `failed` the card's work could not run (an error of the card, its words kept: never a result made of what it read
 * back then); (wire3) `left` given up: the viewer sought away, or the analysis stopped; `behind` not linked: its
 * linking would not have ended before the shot is due (src/analyse/loop.ts `linkIn`). */
export type Stage = 'none' | 'slow' | 'under' | 'layers' | 'moved' | 'unreadable' | 'failed' | 'long' | 'left' | 'behind'
export type Shadowed = {
  a: number, b: number, stage: Stage, reason: string, tracks: ReturnType<typeof briefOf>[], tau?: number, shares?: number[],
  /** ms of each part, the frames each read read, the frames kept at most (float32 and half luma; RGBA) */
  ms: Record<'cells' | 'read2' | 'chains' | 'tracks' | 'read3' | 'order', number>, frames: { read2: number, read3: number, kept: number }
  longestGpu: number
  /** (wire3) the cards' submits, and how many of them waited on the player's word first (all) */
  paced: { submits: number, paced: number }
  /** (wire3, the profile) a stage's submits, their wait (ms from a submit to its work done, maps included), their time
   * on the card's clock, the bytes read back; a read's decode, copy, check and luma (ms) and its frames; the tracks' ops
   * by kind (wall) */
  cost?: Record<string, Record<string, number>>
}

/** (wire3, the review of 5c6c457, 5) Every buffer of the lists let go, the lists emptied. A list may have holes: a
 * read refused at a frame hands on the frames after it that passed (a hole at the refused one), and a hole spread into
 * a loop made the cleanup throw: the shot counted failed where it was unreadable, 17 frames (141 MB) left behind. */
export const release = (...lists: ({ destroy: () => void } | undefined)[][]) => {
  for (const l of lists) {
    for (const x of l) x?.destroy()
    l.length = 0
  }
}

const stageOf = (order: string[], reason: string): Stage =>
  order[0] === 'moved' ? 'moved' : order[0] === 'layers' ? 'layers' : reason.startsWith('no moving track was found') ? 'none' : reason.startsWith('nothing moves faster') ? 'slow' : 'under'

/** (wire3, cut 2) A shot's luma kept from the first read, frame by frame: half precision (the scout's) and float32. */
export type Kept = { f16: GPUBuffer[], f32: (GPUBuffer | undefined)[] }

const LEFT = new Error('given up: the viewer sought away, or the analysis stopped')

/** The shadow on the analyst's device: `feed` the file's, `gate` the analyst's (a read waits while it holds);
 * `broken` (a test's question) its float32 luma's module does not compile, so it cannot start. */
export const shadowOn = async (g: Gpu, feed: Feed, gate: () => Promise<void> | undefined, broken = false) => {
  const { device } = g
  const lumaPipe = await pipeline(device, 'luma32', arithmetic + '\n' + luma32Wgsl + (broken ? '\nfn broken( {' : ''))
  const unit = storage(device, UNIT)
  const rows = new Map<string, GPUBuffer>()
  const rowBuffer = (kind: Kind) => {
    const row = rowOf(kind.format, kind.matrix)
    const key = row.join()
    if (!rows.has(key)) rows.set(key, uniform(device, new Float32Array([row[0], row[1], row[2], GAIN, 0, 0, 0, 0])))
    return rows.get(key)!
  }
  // what the source's frame on the card is wanted for: its float32 luma (second read), its bytes (third)
  let sink: ((n: number, rgba: GPUBuffer, kind: Kind) => void) | undefined
  const src = await frameSource(g, feed, { gate, onCard: (n, rgba, kind) => sink?.(n, rgba, kind) })
  let longestGpu = 0
  // (wire3, the review of 5c6c457, 7 and 9) what every submit of the cards waits on: the player's word; and the
  // shot's `gone`, asked there and before each read: true ends its linking at once
  let gone: () => boolean = () => false
  const pace = () => {
    if (gone()) throw LEFT
    return gate()
  }
  const held = () => pace() ?? Promise.resolve()

  /** (wire3, cut 2) a frame's float32 luma (`_measure`'s, src/wgsl/luma32.wgsl) from its RGBA on the card, in a submit
   * of its own made at once (the source writes its next frame over `rgba` after) */
  const luma32 = (rgba: GPUBuffer, kind: Kind) => {
    const l = storage(device, W * H * 4)
    const enc = device.createCommandEncoder()
    const pass = enc.beginComputePass()
    pass.setPipeline(lumaPipe)
    pass.setBindGroup(0, bind(device, lumaPipe, [rgba, unit, rowBuffer(kind), l]))
    pass.dispatchWorkgroups(Math.min(65535, Math.ceil(W * H / 256)), Math.ceil(W * H / 256 / 65535))
    pass.end()
    device.queue.submit([enc.finish()])
    return l
  }

  /** frames a .. b (the file's numbers) read in order, a chunk at a time, each handed to `each` (its index in the shot);
   * false when the source refused a range */
  const readShot = async (a: number, b: number, each: (k: number, rgba: GPUBuffer, kind: Kind) => void, luma?: GPUBuffer[], took?: (ms: Record<string, number>) => void) => {
    sink = (n, rgba, kind) => each(n - a, rgba, kind)
    try {
      for (let x = a; x <= b; x += CHUNK) {
        await held()
        const got = await src.range(x, Math.min(b, x + CHUNK - 1))
        took?.(got.ms)
        if (got.verdict === 'refused') { for (const l of luma ?? []) l.destroy(); return false }
        if (luma) luma.push(...got.luma)
        else for (const l of got.luma) l.destroy()
      }
      return true
    } finally {
      sink = undefined
    }
  }

  /** The tab's own chains, tracks and order of the shot a .. b (`base` the file's first frame number) from its scout's
   * seeds (asked with `keep`: its cells are let go here), inside validation, out-of-memory and internal error scopes,
   * the device's uncaught errors watched meanwhile (src/device.ts `caught`): an error of the card there ends the shot's
   * linking, its words kept (and added to the device's uncaptured errors: the scopes also catch what the analyst's
   * other work on the device does meanwhile). (wire3) `wanted` is asked before each submit and read: once false, the
   * shot's linking ends there, `left` (a seek or a stop then waits for one submit, not for the shot); (wire3, cut 2)
   * `kept`: the shot's half and float32 luma from the first read, the caller's (not let go here): no second read. */
  const judge = async (a: number, b: number, base: number, s: Scouted, wanted: () => boolean = () => true, kept?: Kept): Promise<Shadowed> => {
    gone = () => !wanted()
    const { value: got, thrown, errors } = await caught(g, () => linked(a, b, base, s, kept)).finally(() => { gone = () => false })
    if (errors.length) {
      return { a, b, stage: 'failed', reason: `could not run: ${errors[0]!.split('\n')[0]}`, tracks: [], ms: got?.ms ?? { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: got?.frames ?? { read2: 0, read3: 0, kept: 0 }, longestGpu, paced: got?.paced ?? { submits: 0, paced: 0 } }
    }
    if (thrown === LEFT) return { a, b, stage: 'left', reason: LEFT.message, tracks: [], ms: { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: { read2: 0, read3: 0, kept: 0 }, longestGpu, paced: { submits: 0, paced: 0 } }
    if (thrown !== undefined) throw thrown
    return got!
  }

  const linked = async (a: number, b: number, base: number, s: Scouted, kept?: Kept): Promise<Shadowed> => {
    const count = b - a + 1
    const ms = { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }
    const frames = { read2: 0, read3: 0, kept: 0 }
    const paced = { submits: 0, paced: 0 }
    const tally = (x: { submits: number, paced: number }) => { paced.submits += x.submits; paced.paced += x.paced }
    const cost: Record<string, Record<string, number>> = {}
    const add = (stage: string, x: Record<string, unknown>, keys: string[]) => {
      const c = (cost[stage] ??= {})
      for (const k of keys) if (typeof x[k] === 'number') c[k] = (c[k] ?? 0) + (x[k] as number)
    }
    const CARD = ['submits', 'gpuMs', 'waitMs', 'readBytes']
    const out = (stage: Stage, reason: string, more: Partial<Shadowed> = {}): Shadowed => ({ a, b, stage, reason, tracks: [], ms, frames, longestGpu, paced, cost, ...more })
    if (!linkable(count)) {
      for (const c of s.cells ?? []) c?.destroy()
      return out('long', `${count} frames, over ${LONGEST}: not linked in the shadow (the memory of its two lumas)`)
    }
    const pairs = s.pairs!, tau = s.noise!.tau, stride = s.stride!
    // the decisive cells of every pair of two or more candidates, read back in pieces of at most CELLS_PIECE bytes
    // (wire3: one read-back of them all could pass the device's maxBufferSize, 256 MiB, from about 2,072 candidates on);
    // the scout's cells let go whatever happens
    let t0 = performance.now()
    const sizes = pairs.map((p, q) => (s.cells?.[q] && p.candidates.length >= 2 ? p.candidates.length * CELLS * 4 : 0))
    const cells: Float32Array[][] = pairs.map(() => [])
    try {
      for (const piece of piecesOf(sizes, Math.min(CELLS_PIECE, device.limits.maxBufferSize))) {
        await held()
        const total = piece.reduce((x, q) => x + sizes[q]!, 0)
        const staging = device.createBuffer({ size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
        try {
          const e = device.createCommandEncoder()
          let at = 0
          for (const q of piece) { e.copyBufferToBuffer(s.cells![q]!, 0, staging, at, sizes[q]!); at += sizes[q]! }
          device.queue.submit([e.finish()])
          await staging.mapAsync(GPUMapMode.READ)
          const words = new Uint32Array(staging.getMappedRange().slice(0))
          at = 0
          for (const q of piece) {
            cells[q] = pairs[q]!.candidates.map((_, k) => Float32Array.from(words.subarray(at / 4 + k * CELLS, at / 4 + (k + 1) * CELLS), (v) => v / 16))
            at += sizes[q]!
          }
        } finally {
          staging.destroy()
        }
      }
    } finally {
      for (const c of s.cells ?? []) c?.destroy()
    }
    ms.cells = performance.now() - t0

    // the second read: every frame's half and float32 luma; (wire3, cut 2) none where the first read's are kept
    t0 = performance.now()
    const own = !(kept && kept.f16.length === count && kept.f32.length === count && kept.f32.every((x) => x))
    const f16: GPUBuffer[] = own ? [] : [...kept!.f16], f32s: GPUBuffer[] = own ? [] : kept!.f32.map((x) => x!)
    const free = () => { if (own) release(f16, f32s); else { f16.length = 0; f32s.length = 0 } }
    try {
      if (own) {
        const ok = await readShot(base + a, base + b, (k, rgba, kind) => {
          f32s[k]?.destroy()
          f32s[k] = luma32(rgba, kind)
        }, f16, (t) => add('read2', t, ['decode', 'copy', 'check', 'luma', 'wall']))
        frames.read2 = count
        ms.read2 = performance.now() - t0
        if (!ok || f16.length !== count) return out('unreadable', 'the second read was refused')
      }
      frames.kept = count

      // the chains (link1) over the linked frames, then the tracks (link3) over every frame
      await held()
      t0 = performance.now()
      const linkPairs = pairs.map((p) => ({ matrices: p.candidates.map((x) => x.matrix), supports: p.candidates.map((x, k) => (k ? shareOf(x.support) : NaN)) }))
      const trackPairs: TrackPair[] = pairs.map((p, q) => ({ matrices: linkPairs[q]!.matrices, models: p.candidates.map((x) => x.model), supports: linkPairs[q]!.supports.map((v, k) => (k ? v : shareOf(p.candidates[0]!.support))) }))
      const zero = new Float32Array(CELLS)
      const linked = Array.from({ length: pairs.length + 1 }, (_, q) => f16[q * stride]!)
      const chainCard = await cardOn(g, linked, tau, (q, k) => cells[q]?.[k] ?? zero, undefined, pace)
      let tracks: Track[]
      try {
        const ch = await chains(chainCard, linkPairs, stride === 1 && !s.noise!.stepped)
        const rigid = await rigidOf(chainCard, linkPairs, ch.merged)
        ms.chains = performance.now() - t0
        longestGpu = Math.max(longestGpu, chainCard.stats.longestGpu)
        await held()
        t0 = performance.now()
        const card = await cardOn(g, f16, tau, () => zero, undefined, pace)
        try {
          const merged: Chain<number>[] = []
          for (const c of ch.merged) {
            const regions = new Map<number, number>()
            for (const [q, r] of c.regions) regions.set(q, card.put(await chainCard.region(r)))
            merged.push({ states: c.states, picks: c.picks, regions })
          }
          const tr = await tracksOn(g, card, f16, (q) => f32s[q]!, tau, pace)
          try {
            tracks = (await estimateOf(tr.ops, trackPairs, merged, rigid, stride, count)).tracks
          } finally {
            longestGpu = Math.max(longestGpu, tr.align.stats.longestGpu, card.stats.longestGpu)
            tally(tr.align.stats)
            add('tracks', tr.align.stats, CARD)
            add('tracksOps', tr.stats.opsMs, Object.keys(tr.stats.opsMs))
            tr.destroy()
          }
        } finally {
          tally(card.stats)
          add('tracks', card.stats, CARD)
          card.destroy()
        }
      } finally {
        tally(chainCard.stats)
        add('chains', chainCard.stats, CARD)
        chainCard.destroy()
      }
      ms.tracks = performance.now() - t0
      free()

      // the order: the shares asked only where the reference asks them
      const NEED = new Error('the shares')
      let first
      try {
        first = orderOf(tracks, () => { throw NEED })
      } catch (error) {
        if (error !== NEED) throw error
      }
      const briefs = tracks.map(briefOf)
      if (first) return out(stageOf(first.order, first.reason), first.reason, { tracks: briefs })

      // the third read: the frames tau and the evidence read, their bytes kept
      await held()
      t0 = performance.now()
      const lead = leadOf(tracks)!
      let most = 0
      tracks.forEach((t, i) => { if (t.support > tracks[most]!.support) most = i })
      const tauPairs = noisePairs(count)
      const others = tracks.flatMap((t, i) => (i === lead ? [] : [{ i, picks: apartOf(tracks[lead]!, t).picks }]))
      const want = new Set<number>([...tauPairs.flatMap((n) => [n, n + 1]), ...others.flatMap((o) => o.picks.flatMap((n) => [n - 1, n, n + 1]))])
      const lo = Math.min(...want), hi = Math.max(...want)
      const bytes = new Map<number, GPUBuffer>()
      let kind: Kind | undefined, mixed = false
      try {
        const ok3 = await readShot(base + a + lo, base + a + hi, (k, rgba, kd) => {
          const q = k + lo
          if (!want.has(q)) return
          if (kind && (kind.format !== kd.format || kind.matrix !== kd.matrix)) mixed = true
          kind ??= kd
          const copy = storage(device, W * H * 4)
          const enc = device.createCommandEncoder()
          enc.copyBufferToBuffer(rgba, 0, copy, 0, W * H * 4)
          device.queue.submit([enc.finish()])
          bytes.set(q, copy)
        }, undefined, (t) => add('read3', t, ['decode', 'copy', 'check', 'luma', 'wall']))
        frames.read3 = hi - lo + 1
        frames.kept = Math.max(frames.kept, want.size)
        ms.read3 = performance.now() - t0
        if (!ok3 || bytes.size !== want.size) return out('unreadable', 'the third read was refused', { tracks: briefs })
        if (mixed) return out('unreadable', 'the shot\'s frames came in two kinds', { tracks: briefs })

        await held()
        t0 = performance.now()
        const o = await orderOn(g, tabTable(repairOf(kind!)), { tab: true, pace })
        try {
          const frame = (q: number) => bytes.get(q)!
          const noise = await o.noise(frame, tauPairs, tauPairs.map((n) => stepOf(tracks[most]!, n)))
          const shares: number[] = tracks.map((_, i) => (i === lead ? 1 : 0))
          for (const other of others) {
            if (!other.picks.length) continue
            await held()
            const back = tracks[lead]!, front = tracks[other.i]!
            const got = await o.fronts(frame, other.picks, (n, m) => stepBetween((q) => matrixOf(back, q), n, m), (n, m) => stepBetween((q) => matrixOf(front, q), n, m), noise.tau, moves(front))
            shares[other.i] = medianShare(got.map((p) => meanOf(p.count, W * H)))
          }
          const done = orderOf(tracks, () => shares)
          ms.order = performance.now() - t0
          longestGpu = Math.max(longestGpu, o.stats.longestGpu)
          return out(stageOf(done.order, done.reason), done.reason, { tracks: briefs, tau: noise.tau, shares })
        } finally {
          tally(o.stats)
          add('order', o.stats, CARD)
          o.destroy()
        }
      } finally {
        for (const x of bytes.values()) x.destroy()
      }
    } finally {
      free()
    }
  }

  const destroy = () => {
    src.close()
    unit.destroy()
    for (const r of rows.values()) r.destroy()
  }
  return { judge, luma32, destroy }
}
export type Shadow = Awaited<ReturnType<typeof shadowOn>>
