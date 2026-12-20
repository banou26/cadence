import type { Power } from '../src/device.ts'
import type { Costs } from '../src/gate/card.ts'
import type { Shot } from '../src/record/index.ts'
import type { Kind } from '../src/source/index.ts'
import type { ReadOptions } from '../src/source/decode.ts'

import { bind, open, pipeline, storage, uniform } from '../src/device.ts'
import { f16bits, H, W } from '../src/host.ts'
import { feedOfMkv, urlBytes } from '../src/play/mkv.ts'
import { player } from '../src/play/player.ts'
import { scout } from '../src/scout/index.ts'
import { GAIN, rowOf, UNIT } from '../src/source/host.ts'
import { frameSource } from '../src/source/index.ts'
import { gateShot, shadowOn } from '../src/analyse/shadow.ts'
import { DEFAULT } from '../src/gate/policy.ts'
import { outputsIn, parse, policyBack, stringify } from '../src/record/index.ts'
import { instantsOf, stepOf } from '../src/record/timeline.ts'
import { arithmetic } from '../src/wgsl/arithmetic.ts'
import luma32Wgsl from '../src/wgsl/luma32.wgsl?raw'

// The shadow's page of the harness (wire2): the tab's own chains, tracks and order of the modes (src/analyse/shadow.ts)
// on a shot of a file under /golden/, its frames read as the analyst reads them (the frame source, the scout with its
// seeds); and every frame's float32 luma (src/wgsl/luma32.wgsl) held to the half precision luma of the same read.

const read = async (device: GPUDevice, buffer: GPUBuffer, bytes: number) => {
  const staging = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const e = device.createCommandEncoder()
  e.copyBufferToBuffer(buffer, 0, staging, 0, bytes)
  device.queue.submit([e.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const out = staging.getMappedRange().slice(0)
  staging.destroy()
  return out
}

/** `fault` (wire2, H2): one of the scout's cell buffers destroyed before the shadow reads it back, so the card's copy of
 * it is a validation error; (wire3) `uncaught`: an error the device records uncaught while the shot is linked (as an
 * earlier submit's error delivered late), told at the shadow's first pass of the player's word; `gone` (wire3): the shot
 * no longer wanted (a seek, a stop) from the shadow's 30th pass of the player's word on. */
const shadowTab = async (power: Power, file: string, a: number, b: number, fault: boolean | 'uncaught' | 'gone' | 'reread' | 'float32' = false) => {
  const g = await open(power)
  try {
    const feed = await feedOfMkv(await urlBytes(`/golden/${file}`), [24000, 1001], 'prefer-hardware')
    // the first read, as the analyst's, each frame's float32 luma made beside its half precision one
    const pipe = await pipeline(g.device, 'luma32', arithmetic() + '\n' + luma32Wgsl)
    const unit = storage(g.device, UNIT)
    const f32s = new Map<number, GPUBuffer>()
    const src = await frameSource(g, feed, {
      onCard: (n, rgba, kind) => {
        const row = rowOf(kind.format, kind.matrix)
        const out = storage(g.device, W * H * 4)
        const e = g.device.createCommandEncoder()
        const p = e.beginComputePass()
        p.setPipeline(pipe)
        p.setBindGroup(0, bind(g.device, pipe, [rgba, unit, uniform(g.device, new Float32Array([row[0], row[1], row[2], GAIN, 0, 0, 0, 0])), out]))
        p.dispatchWorkgroups(Math.min(65535, Math.ceil(W * H / 256)), 1)
        p.end()
        g.device.queue.submit([e.finish()])
        f32s.get(n)?.destroy()
        f32s.set(n, out)
      },
    })
    const got = await src.range(a, b)
    src.close()
    if (got.verdict === 'refused') return { refused: true }
    let lumaOff = 0
    for (const [k, l] of got.luma.entries()) {
      const half = new Uint16Array(await read(g.device, l, W * H * 2))
      const full = new Float32Array(await read(g.device, f32s.get(a + k)!, W * H * 4))
      for (let i = 0; i < half.length; i++) if (f16bits(full[i]!) !== half[i]) lumaOff++
    }
    unit.destroy()
    const sc = await scout(g)
    const s = await sc.run(got.luma, undefined, { seeds: true, keep: true })
    // (wire3, cut 2) the first read's half and float32 luma kept for the shadow, as the analyst keeps them
    const free = () => { for (const x of f32s.values()) x.destroy(); for (const l of got.luma) l.destroy() }
    if (s.verdict !== 'goes on' || !s.pairs) { free(); return { verdict: s.verdict, lumaOff } }
    if (fault === true) s.cells![s.pairs.findIndex((p, q) => s.cells?.[q] && p.candidates.length >= 2)]!.destroy()
    const t0 = performance.now()
    let told = false, passes = 0
    const sh = await shadowOn(g, feed, () => {
      passes++
      if (fault === 'uncaught' && !told) { told = true; g.uncaptured.push('an error recorded uncaught') }
      return undefined
    })
    // (wire3, the review of 7af19b1, B7) `reread`: no luma kept, the shadow reads the shot a second time (its fallback)
    const again = fault === 'reread' || fault === 'float32'
    if (again) free()
    const input = again ? (fault === 'float32' ? 'float32' : undefined) : { f16: got.luma, f32: got.luma.map((_, k) => f32s.get(a + k)) }
    const judged = await sh.judge(a, b, 0, s, () => fault !== 'gone' || passes < 30, input)
    sh.destroy()
    if (!again) free()
    return { power, info: g.info, file, a, b, lumaOff, frames: got.luma.length, judged, passes, wall: performance.now() - t0, uncaptured: [...g.uncaptured] }
  } finally {
    g.device.destroy()
  }
}

/** The device's buffers, textures and query sets counted as they are made and destroyed (harness/gate.ts's ledger). */
const counted = (g: { device: GPUDevice }) => {
  const ledger = { live: new Map<object, number>(), what: new Map<object, string>(), bytes: 0, peak: 0 }
  const d = g.device as unknown as Record<string, (x: never) => { destroy: () => void }>
  const watch = (name: string, size: (x: never) => number) => {
    const create = d[name]!.bind(g.device)
    d[name] = (desc: never) => {
      const made = create(desc), bytes = size(desc)
      const destroy = made.destroy.bind(made)
      ledger.live.set(made, bytes)
      ledger.what.set(made, `${name} ${bytes} ${JSON.stringify(desc).slice(0, 80)} ${new Error().stack?.split('\n').slice(2, 5).map((x) => x.trim().replace(/^at /, '').replace(/https?:\/\/[^/]+/g, '')).join(' < ')}`)
      ledger.bytes += bytes
      ledger.peak = Math.max(ledger.peak, ledger.bytes)
      made.destroy = () => {
        if (ledger.live.has(made)) { ledger.bytes -= ledger.live.get(made)!; ledger.live.delete(made) }
        destroy()
      }
      return made
    }
  }
  watch('createBuffer', (x: GPUBufferDescriptor) => x.size)
  watch('createTexture', (x: GPUTextureDescriptor) => { const [w, h, l] = x.size as number[]; return w! * (h ?? 1) * (l ?? 1) * (x.format === 'rgba16uint' ? 8 : 4) })
  watch('createQuerySet', (x: GPUQuerySetDescriptor) => 8 * x.count)
  return ledger
}

/** (slice 6, step 8b) A shot of the file judged by the shadow with its gate, as the analyst asks it: the first read
 * (each frame's float32 luma kept), the scout, the linking and order, then the gate on the fourth read under the policy,
 * its outputs at the record's instants (`frames` the file's, 24000/1001 to 60000/1001), never behind and never due; its
 * room let go of the shot's half and float32 luma first, as the analyst does. What it gives: the shadow's account, the
 * instants, the room asked with the float32 frames alive before and when the gate allocated and those let go, and the
 * ledger: the bytes alive before the judge, at most during it, and what it left made. */
export const shadowGate = async (power: Power, file: string, a: number, b: number, frames: number, local = false) => {
  const g = await open(power)
  try {
    const ledger = counted(g)
    const feed = await feedOfMkv(await urlBytes(`/golden/${file}`), [24000, 1001], local ? 'prefer-software' : 'prefer-hardware')
    const sc = await scout(g)
    let passes = 0
    const sh = await shadowOn(g, feed, () => { passes++; return undefined }, { native: local, local })
    const f32s = new Map<number, GPUBuffer>()
    const src = await frameSource(g, feed, { native: local, onCard: (n, rgba, kind) => { f32s.get(n)?.destroy(); f32s.set(n, sh.luma32(rgba, kind)) } })
    const got = await src.range(a, b)
    src.close()
    if (got.verdict === 'refused') return { refused: true }
    const s = await sc.run(got.luma, undefined, { seeds: true, keep: true, deferStill: local })
    const free = () => { for (const x of f32s.values()) x.destroy(); f32s.clear(); for (const l of got.luma) l.destroy(); got.luma.length = 0 }
    if (s.verdict !== 'goes on' || !s.pairs) { free(); for (const c of s.cells ?? []) c?.destroy(); return { verdict: s.verdict } }
    const step = stepOf([24000, 1001], [60000, 1001])
    const span = outputsIn(a, b, frames, step)
    const instants = instantsOf(a, span.first, span.outputs, step)
    const room: { frames: number, before: number, dropped: number, alive: number, given: number, left?: string[] }[] = []
    let atRoom = new Set<object>()
    const kept = { f16: [...got.luma], f32: got.luma.map((_, k) => f32s.get(a + k)) }
    const before = { live: new Set(ledger.live.keys()), bytes: ledger.bytes }
    ledger.peak = ledger.bytes
    const t0 = performance.now()
    const judged = await sh.judge(a, b, 0, s, () => true, kept, {
      span: { frames: [a, b], ...span }, instants, inTime: () => true, due: () => true,
      room: (n) => {
        const was = f32s.size
        free()
        room.push({ frames: n, before: was, dropped: was, alive: f32s.size, given: 0 })
        atRoom = new Set(ledger.live.keys())
        // what the gate made that is alive when it gives its room back (its attempt destroyed everything it made)
        return () => { const r = room.at(-1)!; r.given++; r.left = [...ledger.live.keys()].filter((x) => !atRoom.has(x)).map((x) => ledger.what.get(x)!) }
      },
    })
    const wall = performance.now() - t0
    free()
    // (the review of 8b, 7) the costs the shadow keeps for its device: its gate's card learned into them
    const costs = Object.keys(sh.costs)
    // what the judge left made once the shadow is let go (its frame source's buffers are its own until then)
    sh.destroy()
    const left = [...ledger.live.keys()].filter((x) => !before.live.has(x))
    const alive = { before: before.bytes, peak: ledger.peak, left: left.length, leftBytes: left.reduce((t, x) => t + ledger.live.get(x)!, 0), what: left.map((x) => ledger.what.get(x)!) }
    return { power, info: g.info, file, a, b, instants, judged, tau: s.noise?.tau, room, alive, costs, passes, wall, uncaptured: [...g.uncaptured] }
  } finally {
    g.device.destroy()
  }
}

/** Run the tab's gate on its own decode with the record's tracks and noise threshold held fixed. The input is a
 * version 2 record restricted to the attempts of interest. No result is published to the player. */
export const recordGate = async (power: Power, file: string, json: string, native = false, observe?: ReadOptions['observe']) => {
  const record = parse(json)
  const step = stepOf(record.fpsIn, record.fpsOut)
  const feed = await feedOfMkv(await urlBytes(`/golden/${file}`), record.fpsIn, native ? 'prefer-software' : 'prefer-hardware')
  const g = await open(power)
  try {
    const costs: Costs = {}
    const shots: Shot[] = []
    const results = []
    let sink: ((n: number, rgba: GPUBuffer, kind: Kind) => void) | undefined
    const src = await frameSource(g, feed, { native, luma: false, observe, onCard: (n, rgba, kind) => sink?.(n, rgba, kind) })
    const read = async (first: number, last: number, each: NonNullable<typeof sink>) => {
      sink = each
      try {
        return (await src.range(first, last, 'card')).verdict === 'frames'
      } finally {
        sink = undefined
      }
    }
    try {
      for (const { frames, first, outputs, moved, tried } of record.shots) {
        const ref = moved ?? tried
        if (!ref) throw new Error(`no reference tracks at ${frames[0]}`)
        const a = frames[0] + record.media.first
        let kind: Kind | undefined
        if (!await read(a, a, (_n, _rgba, k) => { kind = k }) || !kind) {
          results.push({ frames, end: 'unreadable', why: 'could not read the first frame' })
          continue
        }
        const { tracks, lead, tau } = ref
        const { entry, ...result } = await gateShot({
          g, count: frames[1] - frames[0] + 1, first: a, m: { tracks, lead, tau, kind }, costs, read,
          ask: {
            span: { frames, first, outputs }, instants: instantsOf(frames[0], first, outputs, step),
            inTime: () => true, due: () => true, room: () => () => {},
          },
          wanted: () => true, abandon: src.close,
        })
        results.push({ frames, ...result })
        if (entry) shots.push(entry)
      }
    } finally {
      src.close()
    }
    const made = { by: 'tab' as const, commit: 'harness', run: 'record tracks' }
    const measured = stringify({ ...record, made, policy: policyBack(DEFAULT), attempts: shots.length, shots })
    return { power, info: g.info, file, results, measured, uncaptured: [...g.uncaptured] }
  } finally {
    g.device.destroy()
  }
}

/** Compare every accepted I420 byte in a gate read and an independent play through the same range. */
export const sameInputs = async (file: string, json: string) => {
  const record = parse(json)
  const [a, b] = record.shots[0]!.frames
  const seen = new Map<number, string>(), played = new Set<number>()
  const off = new Set<number>()
  const collect = (play: boolean): ReadOptions['observe'] => async (n, bytes, _row, ok) => {
    if (!ok || n < a || n > b) return
    const digest = await crypto.subtle.digest('SHA-256', bytes as BufferSource)
    const hash = Array.from(new Uint8Array(digest), (x) => x.toString(16).padStart(2, '0')).join('')
    if ((play || seen.has(n)) && hash !== seen.get(n)) off.add(n)
    if (play) played.add(n)
    else seen.set(n, hash)
  }
  const gate = await recordGate('default', file, json, true, collect(false))
  const p = await player({ bytes: await urlBytes(`/golden/${file}`), record: json, native: true, observe: collect(true) })
  try {
    const ms = (n: number) => n * 1000 * record.fpsIn[1] / record.fpsIn[0]
    if (a) p.seek(ms(Math.max(0, a - 12)))
    p.play()
    const until = performance.now() + 30_000
    while (played.size < b - a + 1 && performance.now() < until && p.stats().media < ms(b + 2)) {
      await new Promise((r) => setTimeout(r, 100))
    }
    const { native, errors } = p.stats()
    return { file, first: a, last: b, gate: gate.results[0]!.end, native, seen: seen.size, played: played.size, off: [...off], errors: [...gate.uncaptured, ...errors] }
  } finally {
    await p.close()
  }
}

/** (wire3, the review of 5c6c457, 10) a shot of 241 frames given to the shadow's judge (made up: no frame of it read,
 * its scout's kept cells counted as they are let go): `long`, nothing linked, every cell let go. */
const shadowLong = async (power: Power, frames: number) => {
  const g = await open(power)
  try {
    const feed = await feedOfMkv(await urlBytes('/golden/ep.mkv'), [24000, 1001], 'prefer-hardware')
    const sh = await shadowOn(g, feed, () => undefined)
    let freed = 0
    const cells = Array.from({ length: frames - 1 }, () => ({ destroy: () => { freed++ } }) as unknown as GPUBuffer)
    const pairs = Array.from({ length: frames - 1 }, () => ({ candidates: [] }))
    const s = { verdict: 'goes on', pairs, cells, noise: { tau: 0.02, stepped: false }, stride: 1 } as unknown as Parameters<typeof sh.judge>[3]
    const judged = await sh.judge(0, frames - 1, 0, s)
    sh.destroy()
    return { judged, cells: cells.length, freed, uncaptured: [...g.uncaptured] }
  } finally {
    g.device.destroy()
  }
}

/** (wire3, the profile) shots [a, b] of a file (its frame numbers) linked one after another on one device and one
 * shadow, as the analyst links them: the first read, the scout with its seeds and kept cells, then the shadow; per
 * shot the first read's and the scout's wall and the shadow's account with its cost by stage. Each result posted to
 * $CADENCE_OUT/results/<out> as it comes (a long run keeps what it made). */
const shadowShots = async (power: Power, file: string, shots: [number, number][], out: string, keep = true) => {
  const g = await open(power)
  const done: unknown[] = []
  try {
    const feed = await feedOfMkv(await urlBytes(`/golden/${file}`), [24000, 1001], 'prefer-hardware')
    const sc = await scout(g)
    const sh = await shadowOn(g, feed, () => undefined)
    // (wire3, cut 2) each frame's float32 luma from the first read, as the analyst makes it (`keep`)
    const f32s = new Map<number, GPUBuffer>()
    const src = await frameSource(g, feed, keep ? { onCard: (n, rgba, kind) => { f32s.get(n)?.destroy(); f32s.set(n, sh.luma32(rgba, kind)) } } : {})
    const drop = () => { for (const x of f32s.values()) x.destroy(); f32s.clear() }
    for (const [a, b] of shots) {
      const t0 = performance.now()
      const got = await src.range(a, b)
      const t1 = performance.now()
      if (got.verdict === 'refused') { drop(); done.push({ a, b, refused: true }); continue }
      const s = await sc.run(got.luma, undefined, { seeds: true, keep: true })
      const t2 = performance.now()
      const free = () => { drop(); for (const l of got.luma) l.destroy() }
      if (s.verdict !== 'goes on' || !s.pairs || !s.noise || !s.stride) {
        free()
        for (const c of s.cells ?? []) c?.destroy()
        done.push({ a, b, verdict: s.verdict, read1: t1 - t0, scout: t2 - t1 })
        continue
      }
      const judged = await sh.judge(a, b, 0, s, undefined, keep ? { f16: got.luma, f32: got.luma.map((_, k) => f32s.get(a + k)) } : undefined)
      free()
      done.push({ a, b, verdict: s.verdict, read1: t1 - t0, read1ms: got.ms, scout: t2 - t1, judged, shadow: performance.now() - t2 })
      await fetch(`/out/${out}`, { method: 'POST', body: JSON.stringify({ power, info: g.info, file, done, uncaptured: [...g.uncaptured] }) })
    }
    sh.destroy()
    src.close()
    return { power, info: g.info, file, shots: done.length, uncaptured: [...g.uncaptured] }
  } finally {
    g.device.destroy()
  }
}

/** (wire3, the profile) What an awaited submit costs the host when the card's work is tiny, by way of waiting, on
 * this browser and card: `n` times each, ms (median, 90th percentile): a submit of one small pass then
 * onSubmittedWorkDone; then a map of a 16-byte copy; then both one after the other (the alignments' pattern before
 * wire3: work done, then the timestamps mapped); and a map with nothing submitted before it. */
const roundTrips = async (power: Power, n: number) => {
  const g = await open(power)
  try {
    const { device } = g
    const pipe = await pipeline(device, 'trivial', '@group(0) @binding(0) var<storage, read_write> o: array<u32>;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) i: vec3u) { o[i.x] = i.x; }')
    const buf = storage(device, 4096 * 4)
    const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const work = (copy: boolean) => {
      const e = device.createCommandEncoder()
      const p = e.beginComputePass()
      p.setPipeline(pipe)
      p.setBindGroup(0, bind(device, pipe, [buf]))
      p.dispatchWorkgroups(64)
      p.end()
      if (copy) e.copyBufferToBuffer(buf, 0, read, 0, 16)
      device.queue.submit([e.finish()])
    }
    const ways: Record<string, () => Promise<void>> = {
      done: async () => { work(false); await device.queue.onSubmittedWorkDone() },
      map: async () => { work(true); await read.mapAsync(GPUMapMode.READ); read.unmap() },
      'done then map': async () => { work(true); await device.queue.onSubmittedWorkDone(); await read.mapAsync(GPUMapMode.READ); read.unmap() },
    }
    const out: Record<string, [number, number]> = {}
    for (const [k, f] of Object.entries(ways)) {
      for (let i = 0; i < 5; i++) await f()
      const t: number[] = []
      for (let i = 0; i < n; i++) { const t0 = performance.now(); await f(); t.push(performance.now() - t0) }
      t.sort((x, y) => x - y)
      out[k] = [t[Math.floor(n / 2)]!, t[Math.floor(0.9 * n)]!]
    }
    buf.destroy()
    read.destroy()
    return { power, info: g.info, n, ms: out }
  } finally {
    g.device.destroy()
  }
}

declare global { interface Window { shadow: Record<string, (...a: never[]) => unknown> } }
window.shadow = { shadowTab, shadowLong, shadowShots, roundTrips, shadowGate, recordGate, sameInputs }
const info = document.createElement('pre')
info.textContent = 'shadow: window.shadow.shadowTab(power, file, a, b)'
document.body.append(info)
