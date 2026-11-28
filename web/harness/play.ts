import type { Gpu, Power } from '../src/device.ts'
import type { Engine } from '../src/render/index.ts'
import type { Kind } from '../src/source/index.ts'

import { open } from '../src/device.ts'
import { H, W } from '../src/host.ts'
import { pacer } from '../src/pace.ts'
import { parse, parseShot } from '../src/record/index.ts'
import { instantsOf, stepOf } from '../src/record/timeline.ts'
import { planOf, shotOf } from '../src/render/host.ts'
import { drawer, engine } from '../src/render/index.ts'
import { repairOf, repairMatrix } from '../src/source/host.ts'
import { stages } from '../src/source/decode.ts'
import { frameSource } from '../src/source/index.ts'
import { submitter, tally } from '../src/submit.ts'
import { texelOf } from '../src/render/host.ts'
import recordEp from '../tests/golden/record-ep.json?raw'
import recordYs from '../tests/golden/record-ys.json?raw'
import { feedOf } from './source.ts'

// Class 3 (spec 7): the tab's own frames, read by the frame source into the store and put right, through the engine,
// against the reference's frames and written outputs of the golden cases; the times of the built path on both adapters
// by the engine's own timestamps; and the page that plays a range of an episode from its record on a canvas.

const FRAME16 = W * H * 3 * 2
const STEP = stepOf([24000, 1001], [60000, 1001])
const records = { ep: recordEp, ys: recordYs }

const bytes = async (url: string, start?: number, length?: number) => {
  const headers: Record<string, string> = start === undefined ? {} : { Range: `bytes=${start}-${start + length! - 1}` }
  const r = await fetch(url, { headers })
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return new Uint8Array(await r.arrayBuffer())
}
const gunzip = async (b: Uint8Array) =>
  new Uint8Array(await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer())
const post = async (name: string, body: BodyInit) => {
  const r = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!r.ok) throw new Error(`/out/${name}: ${r.status}`)
}

/** Differences in 8 bit codes (the reference's u16 / 256), per channel: the mean of |d|, the mean of d, a histogram of
 * |d| in 1/64 of a code to 64 codes for the 99.9th percentile, the largest, and the pixels whose largest channel is over
 * 2 and over 4 codes. */
const tallyOf = () => ({ n: 0, abs: [0, 0, 0], sum: [0, 0, 0], hist: [0, 1, 2].map(() => new Float64Array(4097)), largest: [0, 0, 0], over2: 0, over4: 0 })
type Tally = ReturnType<typeof tallyOf>
const add = (t: Tally, d: [number, number, number]) => {
  t.n++
  let worst = 0
  for (let c = 0; c < 3; c++) {
    const a = Math.abs(d[c]!)
    t.abs[c]! += a
    t.sum[c]! += d[c]!
    t.hist[c]![Math.min(4096, Math.floor(a * 64))]!++
    t.largest[c] = Math.max(t.largest[c]!, a)
    worst = Math.max(worst, a)
  }
  if (worst > 2) t.over2++
  if (worst > 4) t.over4++
}
const summary = (t: Tally) => {
  const p999 = t.hist.map((h) => {
    let left = t.n * 0.001
    for (let i = 4096; i >= 0; i--) {
      left -= h[i]!
      if (left < 0) return i / 64
    }
    return 0
  })
  const r = (x: number) => Math.round(x * 1000) / 1000
  return { pixels: t.n, mean: t.abs.map((a) => r(a / t.n)), bias: t.sum.map((s) => r(s / t.n)), p999, largest: t.largest.map(r), over2: t.over2 / t.n, over4: t.over4 / t.n }
}

type Case = { frames: [number, number], count: number, record: unknown, stored: number[], outputs: { k: number }[] }

const engines = new Map<string, Promise<{ g: Gpu, e: Engine }>>()
const tabEngine = (power: Power) => {
  if (!engines.has(power)) engines.set(power, (async () => { const g = await open(power); return { g, e: await engine(g, 'tab') } })())
  return engines.get(power)!
}

/** A shot's own outputs from the tab's frames: the frame source reads its frames (in order, from the key frame before),
 * each into the store, as the outputs need them (up to FAR past the frame shown). `each(k, plan)` after each output is
 * made into `codes`, with `u16` also made where `values(k)`. `awaited`: every submit is awaited before the page goes on,
 * so that the page's clock of a submit holds that submit alone: unawaited, a submit's work done is told after the source
 * work the page starts behind it in Chrome's GPU process (copyTo, the frames written), up to 236 ms by the page's clock for a pass of
 * 1 to 10 ms on the GPU's (check-web1, both adapters). */
const ownShot = async (power: Power, clip: string, accel: HardwareAcceleration, first: number, c: Case,
  onFrame: (n: number, rgba: Uint8Array, kind: Kind) => Promise<void> | void,
  each: (k: number, e: Engine, sub: ReturnType<typeof submitter>, t: ReturnType<typeof tally>, u16: GPUBuffer, codes: GPUBuffer) => Promise<void>,
  values: (k: number) => boolean, repeat = false, awaited = false) => {
  const { g, e } = await tabEngine(power)
  e.forget()
  const sub = submitter(g, pacer())
  const t = tally()
  const s = shotOf(parseShot(c.record, 0, [H, W]))
  const shot = parseShot(c.record, 0, [H, W])
  const ts = instantsOf(c.frames[0], shot.first, shot.outputs, STEP)
  const pending: Promise<void>[] = []
  let kind: Kind | undefined
  const src = await frameSource(g, await feedOf(clip, accel), {
    into: (n, rgba, _row, k) => {
      e.put(n - first, rgba)
      kind = k
      // the bytes are the reader's again once this returns: the measure reads its own copy
      pending.push(Promise.resolve(onFrame(n - first, rgba.slice(), k)))
    },
  })
  const ms = stages()
  let read = 0, refused = 0, prepared = -1
  const codes = e.buffer(W * H * 4), u16 = e.buffer(W * H * 8)
  const t0 = performance.now()
  try {
    for (let k = 0; k < ts.length; k++) {
      const plan = planOf(s, ts[k]!)
      const need = repeat ? plan.n : Math.min(s.count - 1, Math.max(plan.n, ...plan.candidates.map((x) => x.m), ...plan.readings.map((r) => r.frame)))
      if (need >= read) {
        const got = await src.range(first + read, first + need)
        for (const b of got.luma) b.destroy()
        for (const key of ['decode', 'copy', 'check', 'luma', 'lumaGpu', 'wall', 'frames', 'reads'] as const) ms[key] += got.ms[key]
        if (got.verdict !== 'frames') refused++
        read = need + 1
        await Promise.all(pending.splice(0))
        e.setColour(repairOf(kind!))
      }
      if (plan.n !== prepared) {
        await sub.group('prepare', [e.prepare(plan.n)], t)
        if (awaited) await t.submits.at(-1)
        prepared = plan.n
      }
      if (values(k)) {
        // the border's flags of this output alone (MISSING marks the pixels it wrote)
        const encoder = g.device.createCommandEncoder()
        encoder.clearBuffer(e.sides.v)
        g.device.queue.submit([encoder.finish()])
      }
      if (repeat) {
        await sub.group('repeat', [e.repeated(plan.n, codes)], t)
        if (awaited) await t.submits.at(-1)
        continue
      }
      await sub.group(plan.lead.translation ? 'pan' : 'zoom', [e.output(plan, s.tau, codes)], t)
      if (awaited) await t.submits.at(-1)
      if (values(k)) await sub.group('u16', [e.u16(plan, u16)], t)
      await each(k, e, sub, t, u16, codes)
    }
  } finally {
    src.close()
  }
  const wall = performance.now() - t0
  const settled = await sub.settle(t)
  codes.destroy()
  u16.destroy()
  return { g, settled, wall, source: ms, refused, frames: s.count, outputs: ts.length, u16 }
}

/** Class 3 on one golden shot: its frames as the tab reads them, put right, against the reference's own (every frame,
 * every pixel, and apart the pixels with no channel at 0 or 255 as delivered); its outputs stored whole against the
 * reference's written ones, with the border's guard pixels (bad or a ghost) of both. */
export const renderOwn = async (power: Power, set: string, number: number, clip: string, accel: HardwareAcceleration) => {
  const c = await (await fetch(`/golden/cases/${set}/${number}/case.json`)).json() as Case
  const record = parse(records[set as 'ep' | 'ys'])
  const first = record.media.first + c.frames[0]
  const frames = tallyOf(), unclipped = tallyOf(), outputs = tallyOf()
  const perFrame: { n: number, bias: number[] }[] = []
  const guard: { k: number, ours: number, theirs: number, differing: number }[] = []
  let repair: unknown
  const onFrame = async (n: number, rgba: Uint8Array, kind: Kind) => {
    const r = repairOf(kind)
    repair = r
    const { m, o } = repairMatrix(r)
    const ref = new Uint16Array((await bytes(`/golden/cases/${set}/${number}/frames.u16`, n * FRAME16, FRAME16)).buffer)
    const one = tallyOf()
    for (let i = 0; i < W * H; i++) {
      const v = texelOf(rgba, i, m, o)
      const d: [number, number, number] = [v[0]! * 65535 / 256 - ref[3 * i]! / 256, v[1]! * 65535 / 256 - ref[3 * i + 1]! / 256, v[2]! * 65535 / 256 - ref[3 * i + 2]! / 256]
      add(frames, d)
      add(one, d)
      const p = 4 * i
      if (rgba[p]! > 0 && rgba[p]! < 255 && rgba[p + 1]! > 0 && rgba[p + 1]! < 255 && rgba[p + 2]! > 0 && rgba[p + 2]! < 255) add(unclipped, d)
    }
    perFrame.push({ n, bias: summary(one).bias })
  }
  const each = async (k: number, e: Engine, sub: ReturnType<typeof submitter>, t: ReturnType<typeof tally>, u16: GPUBuffer) => {
    if (!c.stored.includes(k)) return
    const back = await sub.readBack(t, [[u16, W * H * 8], [e.sides.v, W * H * 16]])
    const words = new Uint32Array(back, 0, W * H * 2), flags = new Uint32Array(back, W * H * 8, W * H * 4)
    const want = new Uint16Array((await bytes(`/golden/cases/${set}/${number}/out/${k}.u16`)).buffer)
    const map = await gunzip(await bytes(`/golden/cases/${set}/${number}/out/${k}.map.gz`))
    let ours = 0, theirs = 0, differing = 0
    for (let i = 0; i < W * H; i++) {
      const w0 = words[2 * i]!, w1 = words[2 * i + 1]!
      add(outputs, [((w0 & 0xffff) - want[3 * i]!) / 256, ((w0 >>> 16) - want[3 * i + 1]!) / 256, ((w1 & 0xffff) - want[3 * i + 2]!) / 256])
      const f = flags[4 * i + 3]!
      const mine = (f & 32) !== 0 && (f & 6) !== 0, ref = (map[i]! & 6) !== 0
      if (mine) ours++
      if (ref) theirs++
      if (mine !== ref) differing++
    }
    guard.push({ k, ours, theirs, differing })
  }
  const run = await ownShot(power, clip, accel, first, c, onFrame, each, (k) => c.stored.includes(k))
  return { set, number, clip, accel, power, repair, frames: summary(frames), unclipped: summary(unclipped), outputs: summary(outputs), perFrame, guard, refused: run.refused, info: run.g.info, uncaptured: [...run.g.uncaptured] }
}

/** The built path's time on one shot: the frame source (its check on) into the store, prepare once a source frame, every
 * output to codes; the GPU's own time of each kind of pass by timestamp queries, the wall from the first range asked to
 * the last output's codes, and the source's stages. Per source frame and per output. */
export const renderTime = async (power: Power, set: string, number: number, clip: string, accel: HardwareAcceleration, repeat = false, awaited = false) => {
  const c = await (await fetch(`/golden/cases/${set}/${number}/case.json`)).json() as Case
  const record = parse(records[set as 'ep' | 'ys'])
  const first = record.media.first + c.frames[0]
  const run = await ownShot(power, clip, accel, first, c, () => undefined, async () => undefined, () => false, repeat, awaited)
  const per = (x: number, n: number) => Math.round((x / n) * 1000) / 1000
  const gpu = Object.fromEntries(Object.entries(run.settled.gpu).map(([k, v]) => [k, per(v, k === 'prepare' ? run.frames : run.outputs)]))
  return {
    set, number, power, clip, accel, repeat, info: run.g.info, frames: run.frames, outputs: run.outputs, refused: run.refused,
    wallPerFrame: per(run.wall, run.frames), gpuPerOutput: gpu, gpuPerFrame: per(Object.values(run.settled.gpu).reduce((a, b) => a + b, 0), run.frames),
    source: Object.fromEntries((['wall', 'decode', 'copy', 'check', 'luma', 'lumaGpu'] as const).map((k) => [k, per(run.source[k], run.frames)])),
    submits: run.settled.submits, awaited: run.settled.awaited, longestSubmit: run.settled.longestSubmit, longestGpu: run.settled.longestGpu,
    longestJob: run.settled.longestJob, uncaptured: [...run.g.uncaptured],
  }
}

/** The page: shots `from` .. `to` of a record played from the tab's own frames, every frame of the film made by the tab
 * (spec 5.6), paced by requestAnimationFrame from the first output made. A moved shot is converted as the record says;
 * any other is shown repeated, its drawings changing half a source frame early as the reference's do. The page makes
 * each output at most LEAD outputs ahead of the one due (`tune.lead`, 24: a shot's first output reads 13 frames ahead, a
 * burst of about 210 ms; with 2, 514 to 662 of 805 outputs were late, with 8, 11 and 18, with 24 none, check-web1), and
 * makes no luma (`tune.luma`, false: the scout's, which a page that plays from a record does not need, 3.4 to 8.0 ms a
 * source frame); at a refresh whose output is not finished it keeps the picture
 * shown, shows the newest finished next, and counts that output late, per shot. Drawn to a canvas on the default
 * adapter; on the low-power one no canvas is drawn (configuring one loses the device in this rig, spec 5.5), the rest is
 * the same. What it reports: every output's time finished against its due time (t0 + (k - k0) / fps from the first
 * output finished: late when after it), the outputs a refresh showed, and each stage's time a source frame: the
 * decoder, copyTo, the check, the luma, the frames written into the store (`upload`, the page's side), the GPU's clock of
 * each kind of pass, and the draw (the page's side). `capture`: the index of one shot (-1: every shot) whose every
 * output's codes are posted gzip'd to $CADENCE_OUT/results/<label>/<k - k0>.rgba.gz (then the times are not the play's). */
export const play = async (set: string, from: number, to: number, clip: string, accel: HardwareAcceleration, label: string, capture?: number, power: Power = 'default',
  tune: { lead?: number, luma?: boolean } = {}) => {
  const LEAD = tune.lead ?? 24, RING = LEAD + 2
  const { g, e } = await tabEngine(power)
  e.forget()
  const { device } = g
  const record = parse(records[set as 'ep' | 'ys'])
  const shots = record.shots.slice(from, to + 1)
  const fps = record.fpsOut[0] / record.fpsOut[1]
  const k0 = shots[0]!.first, k1 = shots.at(-1)!.first + shots.at(-1)!.outputs
  const moved = shots.map((s) => (s.verdict === 'moved' && s.moved!.tracks.every((t) => t.model !== 'homography') ? shotOf(s) : undefined))
  const shotOfOutput = (k: number) => shots.findIndex((s) => k >= s.first && k < s.first + s.outputs)
  for (const old of document.querySelectorAll('canvas')) old.remove()
  const draws = power === 'default'
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  canvas.style.cssText = 'position:fixed;left:0;top:0;width:960px;height:540px'
  document.body.append(canvas)
  const d = draws ? await drawer(g, canvas) : undefined
  const sub = submitter(g, pacer())
  const t = tally()
  const ring = Array.from({ length: RING }, () => e.buffer(W * H * 4))
  const done = new Map<number, number>()
  const finished = new Float64Array(k1 - k0)
  const ms = stages()
  let upload = 0, uploads = 0, drawMs = 0, drawn = 0
  let kind: Kind | undefined
  const src = await frameSource(g, await feedOf(clip, accel), {
    luma: tune.luma ?? false,
    into: (n, rgba, _row, k) => {
      const u0 = performance.now()
      e.put(n, rgba)
      upload += performance.now() - u0
      uploads++
      kind = k
    },
  })
  const show = (b: GPUBuffer) => {
    if (!d) return
    const d0 = performance.now()
    d.show(b)
    drawMs += performance.now() - d0
    drawn++
  }
  const base = record.media.first
  let read = shots[0]!.frames[0], prepared = -1, due = k0, made = k0
  const late = shots.map(() => 0), refused: number[] = []
  const posted: Promise<void>[] = []
  const w0 = performance.now()
  let waiting = 0
  const produce = async () => {
    for (let k = k0; k < k1; k++) {
      const a0 = performance.now()
      while (k - due >= LEAD && due < k1) await new Promise((r) => requestAnimationFrame(r))
      waiting += performance.now() - a0
      const i = shotOfOutput(k)
      const s = shots[i]!
      const a = s.frames[0]
      const tLocal = (k * STEP[0]) / STEP[1] - a
      const m = moved[i]
      const plan = m && planOf(m, tLocal)
      const n = plan ? plan.n : Math.min(s.frames[1] - a, Math.floor(tLocal + 0.5))
      const need = a + (plan ? Math.max(plan.n, ...plan.candidates.map((x) => x.m), ...plan.readings.map((r) => r.frame)) : n)
      if (need >= read) {
        const got = await src.range(base + read, base + need)
        for (const b of got.luma) b.destroy()
        for (const key of ['decode', 'copy', 'check', 'luma', 'lumaGpu', 'wall', 'frames', 'reads'] as const) ms[key] += got.ms[key]
        if (got.verdict !== 'frames') refused.push(read)
        read = need + 1
        e.setColour(repairOf(kind!))
      }
      if (a + n !== prepared) {
        await sub.group('prepare', [e.prepare(n, a)], t)
        prepared = a + n
      }
      const target = ring[k % RING]!
      if (plan) await sub.group(plan.lead.translation ? 'pan' : 'zoom', [e.output(plan, m!.tau, target, a)], t)
      else await sub.group('repeat', [e.repeated(n, target, false, a)], t)
      await device.queue.onSubmittedWorkDone()
      finished[k - k0] = performance.now()
      done.set(k, k % RING)
      made = k
      if (capture === i || capture === -1) {
        // gzip'd: a page's posted bodies are kept by the browser while the harness's CDP session watches the network
        const codes = await sub.readBack(t, [[target, W * H * 4]])
        await post(`${label}/${String(k - k0).padStart(5, '0')}.rgba.gz`, await new Response(new Blob([codes]).stream().pipeThrough(new CompressionStream('gzip'))).blob())
      }
    }
  }
  const producing = produce()
  // the consumer: from the first output made, a refresh shows the output due if it is finished
  while (!done.has(k0)) await new Promise((r) => setTimeout(r, 5))
  const t0 = performance.now()
  let shown = -1, refreshes = 0
  const lateOutputs: number[] = []
  const seen = new Set<number>()
  while (due < k1) {
    await new Promise((r) => requestAnimationFrame(r))
    refreshes++
    due = Math.min(k1, k0 + Math.floor(((performance.now() - t0) / 1000) * fps))
    if (due >= k1) break
    if (done.has(due) && due !== shown) {
      show(ring[done.get(due)!]!)
      shown = due
      seen.add(due)
    } else if (!done.has(due)) {
      if (!lateOutputs.includes(due)) {
        lateOutputs.push(due)
        late[shotOfOutput(due)]!++
      }
      if (made > shown && made <= due) {
        show(ring[done.get(made)!]!)
        shown = made
        seen.add(made)
      }
    }
    for (const k of done.keys()) if (k < due - RING) done.delete(k)
  }
  await producing
  const seconds = (performance.now() - t0) / 1000
  await Promise.all(posted)
  src.close()
  const settled = await sub.settle(t)
  for (const b of ring) b.destroy()
  d?.unconfigure()
  canvas.remove()
  // every output against its due time from the first one finished
  const lateness = Array.from(finished, (f, j) => f - (finished[0]! + (j * 1000) / fps))
  const lateBy = shots.map((s) => lateness.filter((_, j) => shotOfOutput(k0 + j) === shots.indexOf(s)).filter((x) => x > 0).length)
  const r3 = (x: number) => Math.round(x * 1000) / 1000
  const frames = ms.reads || 1
  return {
    set, from, to, power, outputs: k1 - k0, seconds, refreshes, refreshRate: r3(refreshes / seconds), refused, info: g.info,
    shots: shots.map((s, i) => ({ frames: s.frames, verdict: s.verdict, shown: moved[i] ? 'moved' : 'repeated', outputs: s.outputs, late: late[i], finishedLate: lateBy[i] })),
    finishedLate: lateness.filter((x) => x > 0).length, latest: r3(Math.max(...lateness)), shownByRefresh: seen.size,
    lateAtRefresh: lateOutputs.length, wallPerOutput: r3((finished.at(-1)! - w0) / (k1 - k0)), lead: LEAD, luma: tune.luma ?? false,
    // the producer's own time an output, its waits for the consumer left out: what the page can make flat out
    busyPerOutput: r3((finished.at(-1)! - w0 - waiting) / (k1 - k0)),
    lateness: [0.5, 0.9, 0.99].map((q) => r3([...lateness].sort((x, y) => x - y)[Math.floor(q * (lateness.length - 1))]!)),
    perSourceFrame: {
      frames: ms.reads, decode: r3(ms.decode / frames), copy: r3(ms.copy / frames), check: r3(ms.check / frames), luma: r3(ms.luma / frames),
      lumaGpu: r3(ms.lumaGpu / frames), source: r3(ms.wall / frames), upload: r3(upload / Math.max(1, uploads)),
      gpu: Object.fromEntries(Object.entries(settled.gpu).map(([k, v]) => [k, r3(v / frames)])), draw: r3(drawMs / frames), drawn,
    },
    gpuPerPass: Object.fromEntries(Object.entries(settled.gpu).map(([k, v]) => [k, r3(v)])),
    longestSubmit: settled.longestSubmit, longestGpu: settled.longestGpu, uncaptured: [...g.uncaptured],
  }
}

/** For looking at: every output's codes of one golden shot made from the tab's own frames (what the canvas shows,
 * unchanged), posted as RGBA to $CADENCE_OUT/results/<label>/<k>.rgba. Not timed. */
export const renderCapture = async (power: Power, set: string, number: number, clip: string, accel: HardwareAcceleration, label: string) => {
  const c = await (await fetch(`/golden/cases/${set}/${number}/case.json`)).json() as Case
  const record = parse(records[set as 'ep' | 'ys'])
  const first = record.media.first + c.frames[0]
  const run = await ownShot(power, clip, accel, first, c, () => undefined, async (k, _e, sub, t, _u16, codes) => {
    await post(`${label}/${String(k).padStart(4, '0')}.rgba`, await sub.readBack(t, [[codes, W * H * 4]]))
  }, () => false)
  return { set, number, outputs: run.outputs, refused: run.refused, info: run.g.info, uncaptured: [...run.g.uncaptured] }
}
