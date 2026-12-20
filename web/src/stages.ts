/** A DIAGNOSTIC, NOT A STABLE INTERFACE: the stage tap. Off unless the page sends a `DiagnosticAsk` with `on: true` to
 * the worker before the session's first message (src/stream/worker.ts); then every stage of a shot's analysis is posted
 * as it is made, by its name, its order, the canonical text of its value and that text's SHA-256, and every submit of
 * the link card, alignment and evidence with its kind, its size and its measured ms. Two machines that give the same text
 * at a stage computed the same value there. Off, nothing here builds a text, hashes, reads a buffer back, submits or
 * posts: every caller asks `tapOn()` first, and tests/stages.test.ts refuses a call outside that test. */

import type { Diagnostic, DiagnosticAsk, DiagnosticSubmit } from './stream/messages.ts'
import type { TrackOps } from './link/solve.ts'
import type { Chain, Chained } from './link/chains.ts'
import type { Track } from './record/track.ts'

import { askFused } from './wgsl/arithmetic.ts'

type Power = 'default' | 'low-power'
type State = { on: boolean, power: Power, post: (m: Diagnostic) => void, stage: number, submit: number, notes: Map<string, unknown[]> }

let state: State | undefined

/** Takes the page's ask (in the worker: before the session's first message). `post` sends what the tap makes. An ask
 * that holds `fused` ('card' or 'exact') also sets the session's mode of the fused step (pin1, step 5b;
 * src/wgsl/arithmetic.ts); an ask without it (or with another value) leaves the mode as it is (pin1, step 5c: the
 * harness asks the tap again and again in one page, tests/stages-harness.test.ts; a worker starts at the default). */
export const askTap = (ask: DiagnosticAsk, post: (m: Diagnostic) => void) => {
  state = { on: ask.on === true, power: ask.power === 'low-power' ? 'low-power' : 'default', post, stage: 0, submit: 0, notes: new Map() }
  if (ask.fused === 'card' || ask.fused === 'exact') askFused(ask.fused)
}
/** (tests) Back to no ask of the tap. The mode of the fused step is not the tap's: it stays as asked. */
export const tapStop = () => { state = undefined }
export const tapOn = () => state?.on === true
/** The adapter the session opens: the one asked, else 'default' (what it opened before the tap). */
export const tapPower = (): Power => state?.power ?? 'default'

const hex = (b: ArrayBuffer) => Array.from(new Uint8Array(b), (x) => x.toString(16).padStart(2, '0')).join('')
/** The SHA-256 of bytes, in hex. The bytes are read when it is called (a view of shared memory is copied first, as
 * `digest` refuses one): the caller may reuse them at once. */
export const tapSha = (data: Uint8Array) => {
  const bytes = data.buffer instanceof ArrayBuffer ? data as Uint8Array<ArrayBuffer> : data.slice()
  return crypto.subtle.digest('SHA-256', bytes).then(hex)
}

/** Two 32-bit lanes of a multiply-xorshift hash over the bytes a view sees (the machine2 study's): a fingerprint of
 * equal bytes, not a cryptographic hash. */
export const h64 = (view: ArrayBufferView | ArrayBuffer) => {
  const u8 = view instanceof ArrayBuffer ? new Uint8Array(view) : new Uint8Array(view.buffer, view.byteOffset, view.byteLength)
  let a = 0x9e3779b9 ^ u8.length, b = 0x85ebca6b ^ u8.length
  for (let i = 0; i < u8.length; i++) {
    a = Math.imul(a ^ u8[i]!, 0x01000193)
    b = Math.imul(b ^ u8[i]!, 0x5bd1e995)
    b ^= b >>> 15
  }
  a = Math.imul(a ^ (a >>> 16), 0x85ebca6b) ^ Math.imul(b, 0xc2b2ae35)
  b = Math.imul(b ^ (b >>> 13), 0xc2b2ae35) ^ a
  return (a >>> 0).toString(16).padStart(8, '0') + (b >>> 0).toString(16).padStart(8, '0')
}

/** Typed arrays over this many entries are written as their length and the h64 of their bytes. */
export const LISTED = 64

const tag = (x: object) => Object.prototype.toString.call(x).slice(8, -1)

/** The canonical text of a value: JSON whose equal values give equal text on every machine and unequal values unequal
 * text. Object keys sorted; a Map's entries and a Set's members sorted by their own text; NaN, the infinities, minus
 * zero, undefined and bigints as tagged objects (JSON prints -0 as 0 and NaN as null); a typed array as
 * `{"$Float32Array": [...]}` up to LISTED entries, else its length and the h64 of its bytes (so -0 and 0 differ there
 * too, and so do two NaNs of other bit patterns, which a listed array writes alike); a GPU handle as its kind alone. A
 * key that starts with `$`, a cycle or a function throws. Map keys of equal text keep their insertion order. */
export const canonical = (value: unknown): string => {
  const seen = new Set<object>()
  const num = (x: number) => (Object.is(x, -0) ? '{"$n":"-0"}' : Number.isFinite(x) ? JSON.stringify(x) : `{"$n":"${String(x)}"}`)
  const write = (x: unknown): string => {
    if (x === null) return 'null'
    if (x === undefined) return '{"$undefined":true}'
    if (typeof x === 'number') return num(x)
    if (typeof x === 'string' || typeof x === 'boolean') return JSON.stringify(x)
    if (typeof x === 'bigint') return `{"$bigint":"${x}"}`
    if (typeof x !== 'object') throw new TypeError(`a ${typeof x} has no canonical text`)
    const kind = tag(x)
    if (kind.startsWith('GPU')) return `{"$gpu":${JSON.stringify(kind)}}`
    if (x instanceof ArrayBuffer) return `{"$ArrayBuffer":{"n":${x.byteLength},"h64":"${h64(x)}"}}`
    if (ArrayBuffer.isView(x)) {
      if (x instanceof DataView) return `{"$DataView":{"n":${x.byteLength},"h64":"${h64(x)}"}}`
      const a = x as unknown as ArrayLike<number | bigint>
      const body = a.length > LISTED ? `{"n":${a.length},"h64":"${h64(x)}"}` : `[${Array.from(a, (v) => write(v)).join(',')}]`
      return `{"$${kind}":${body}}`
    }
    if (seen.has(x)) throw new TypeError('a cycle has no canonical text')
    seen.add(x)
    try {
      if (Array.isArray(x)) return `[${x.map((v) => write(v)).join(',')}]`
      if (x instanceof Map) {
        const entries = [...x].map(([k, v]) => [write(k), write(v)] as const).sort((p, q) => (p[0] < q[0] ? -1 : p[0] > q[0] ? 1 : 0))
        return `{"$Map":[${entries.map(([k, v]) => `[${k},${v}]`).join(',')}]}`
      }
      if (x instanceof Set) return `{"$Set":[${[...x].map((v) => write(v)).sort().join(',')}]}`
      const keys = Object.keys(x).sort()
      for (const k of keys) if (k.startsWith('$')) throw new TypeError(`the key ${k} could be read as a mark of the canonical text`)
      return `{${keys.map((k) => `${JSON.stringify(k)}:${write((x as Record<string, unknown>)[k])}`).join(',')}}`
    } finally {
      seen.delete(x)
    }
  }
  return write(value)
}

/** Posts a stage: its name, its order among the stages, its canonical text and that text's SHA-256. A value with no
 * canonical text is posted as the error that refused it. */
export const tapStage = (stage: string, value: unknown) => {
  const s = state
  if (!s?.on) return
  const seq = ++s.stage
  let text: string
  try {
    text = canonical(value)
  } catch (error) {
    text = `{"$error":${JSON.stringify(String(error))}}`
  }
  const at = performance.now()
  // a failure here must not reach the worker's unhandled rejections, which end the session
  void tapSha(new TextEncoder().encode(text)).then((hash) => hash, (error: unknown) => `unhashed: ${String(error)}`)
    .then((hash) => s.post({ type: 'diagnostic-stage', seq, stage, hash, text, at }))
}

/** Posts one GPU submit: where it ran, what it held (`kind`), its size as the code knows it and its measured ms (the
 * time the code already takes for its pacing). `after` is the last stage posted before it. */
export const tapSubmit = (submit: Omit<DiagnosticSubmit, 'type' | 'seq' | 'after' | 'at'>) => {
  const s = state
  if (!s?.on) return
  s.post({ type: 'diagnostic-submit', seq: ++s.submit, after: s.stage, at: performance.now(), ...submit })
}

/** Keeps a value under `stage` until `tapTaken` posts every value kept there as one stage. */
export const tapNote = (stage: string, value: unknown) => {
  const s = state
  if (!s?.on) return
  const list = s.notes.get(stage)
  if (list) list.push(value)
  else s.notes.set(stage, [value])
}
/** The stages whose kept values are posted sorted by their canonical text: what the host read, whatever order or
 * submit carried it. */
const SORTED = new Set(['tracks.votes'])
/** Values sorted by their canonical text (equal texts kept: a question read twice is there twice). */
export const sortedByText = (list: unknown[]) => list.map((v) => [canonical(v), v] as const).sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).map(([, v]) => v)
/** Posts what `tapNote` kept under each stage named, in the order given (a stage with nothing kept is not posted). */
export const tapTaken = (...stages: string[]) => {
  const s = state
  if (!s?.on) return
  for (const stage of stages) {
    const list = s.notes.get(stage)
    s.notes.delete(stage)
    if (list) tapStage(stage, SORTED.has(stage) ? sortedByText(list) : list)
  }
}
/** Drops what `tapNote` kept (a shot begins). */
export const tapForget = () => { state?.notes.clear() }

/** Copies buffers (whole or their first `bytes`) to the host after the work already submitted, one submit each,
 * outside every pacing: the tap's own read-backs, made only with the tap on. */
export const tapRead = async (device: GPUDevice, buffers: GPUBuffer[], bytes?: number) => {
  const out: ArrayBuffer[] = []
  for (const buffer of buffers) {
    const size = bytes ?? buffer.size
    const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const e = device.createCommandEncoder()
    e.copyBufferToBuffer(buffer, 0, staging, 0, size)
    device.queue.submit([e.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    out.push(staging.getMappedRange().slice(0))
    staging.unmap()
    staging.destroy()
  }
  return out
}

/** The SHA-256 of each buffer's bytes, read back one at a time. */
export const tapHashes = async (device: GPUDevice, buffers: GPUBuffer[]) => {
  const hashes: string[] = []
  for (const b of buffers) hashes.push(await tapSha(new Uint8Array((await tapRead(device, [b]))[0]!)))
  return hashes
}

/** The dispatches queued for a card's next submit, by entry point: their count and their workgroups. */
export type Dispatched = Map<string, { n: number, groups: number }>
export const tapDispatch = (queued: Dispatched, entry: string, groups: number) => {
  const d = queued.get(entry)
  if (d) { d.n++; d.groups += groups } else queued.set(entry, { n: 1, groups })
}
/** A card's submit from its queued dispatches: its kind (the entry points in order) and size (dispatches,
 * workgroups). Empties `queued`. */
export const tapTakenDispatches = (queued: Dispatched) => {
  const kind = [...queued].map(([e, d]) => (d.n > 1 ? `${e} x${d.n}` : e)).join('+') || 'copy'
  let dispatches = 0, workgroups = 0
  for (const d of queued.values()) { dispatches += d.n; workgroups += d.groups }
  queued.clear()
  return { kind, size: { dispatches, workgroups } }
}

/** A submit's kinds in order, a run of one kind written once with its count: `warpRows x3+noiseDiff`. */
export const kindsText = (kinds: string[]) => {
  const out: [string, number][] = []
  for (const k of kinds) {
    const last = out.at(-1)
    if (last?.[0] === k) last[1]++
    else out.push([k, 1])
  }
  return out.map(([k, n]) => (n > 1 ? `${k} x${n}` : k)).join('+')
}

/** A grouped read's answers as the host gets them: those required noted at once, a trailing one (past `required`)
 * noted when the host first reads it (an answer it never reads is never noted). */
const readOf = <T>(out: T[], required: number, note: (i: number) => void): T[] => {
  for (let i = 0; i < Math.min(required, out.length); i++) note(i)
  const read = new Set<number>()
  return new Proxy(out, {
    get: (t, p, r) => {
      if (typeof p === 'string' && /^\d+$/.test(p)) {
        const i = Number(p)
        if (i >= required && i < t.length && !read.has(i)) {
          read.add(i)
          note(i)
        }
      }
      return Reflect.get(t, p, r) as unknown
    },
  })
}

/** The tracks' ops with every call kept (tapNote) under its sub-stage, the card's region handles left out. The votes
 * (vote, votes, strict, holds, redrawnShare: what the card read) twice: `tracks.votes`, one entry an answer the host
 * READ (`op` vote, held or share, its question and its answer), posted sorted, whatever submit carried it, so a
 * function of the shot; and `tracks.asked`, the calls as the card was asked them, in order, with their grouping and
 * every trailing answer: a DIAGNOSTIC, not a function of the shot (src/link/card.ts quickReadings and votesPerSubmit,
 * src/link/tracks.ts strictPace: the grouping follows the card's measured time). Then the refined places (refined),
 * the measures (measure, with `sums`: the h64 of the alignment's last workgroup sums, read back after the call) and the
 * searches. carry, heldOf and times only queue card work whose effect the next reading shows. */
export const tapTrackOps = <R>(ops: TrackOps<R>, sums?: () => Promise<string>): TrackOps<R> => {
  const kept = <A extends unknown[], T>(stage: string, f: (...a: A) => Promise<T>, what: (a: A, out: T) => unknown) =>
    async (...a: A) => {
      const out = await f(...a)
      tapNote(stage, what(a, out))
      return out
    }
  const vote = (q: number, m: unknown, base: unknown, out: unknown) => tapNote('tracks.votes', { op: 'vote', q, m, base, out })
  const strictRead = (kind: string, q: number, m: unknown, out: unknown) => tapNote('tracks.votes', { op: kind, q, m, out })
  return {
    ...ops,
    vote: kept('tracks.asked', ops.vote, ([q, , m, base], out) => (vote(q, m, base, out), { op: 'vote', q, m, base, out })),
    ...(ops.votes && {
      votes: async (jobs, required) => {
        const out = await ops.votes!(jobs, required)
        tapNote('tracks.asked', { op: 'votes', jobs: jobs.map(({ q, m, base }) => ({ q, m, base })), required, out })
        return readOf(out, required, (i) => vote(jobs[i]!.q, jobs[i]!.m, jobs[i]!.base, out[i]))
      },
    }),
    ...(ops.strict && {
      strict: async (jobs, required, kind) => {
        const out = await ops.strict!(jobs, required, kind)
        tapNote('tracks.asked', { op: 'strict', jobs: jobs.map(({ q, m }) => ({ q, m })), required, kind, out })
        return readOf(out, required, (i) => strictRead(kind, jobs[i]!.q, jobs[i]!.m, out[i]))
      },
    }),
    holds: kept('tracks.asked', ops.holds, ([q, , m], out) => (strictRead('held', q, m, out), { op: 'holds', q, m, out })),
    redrawnShare: kept('tracks.asked', ops.redrawnShare, ([q, m], out) => (strictRead('share', q, m, out), { op: 'redrawnShare', q, m, out })),
    refined: kept('tracks.refined', ops.refined, ([q, , m, model], out) => ({ q, m, model, out })),
    measure: async (jobs, model) => {
      const out = await ops.measure(jobs, model)
      tapNote('tracks.measure', { jobs: jobs.map(({ q, span, init }) => ({ q, span, init })), model, out, sums: sums ? await sums() : null })
      return out
    },
    search: kept('tracks.search', ops.search, ([q, start, , others, model], out) => ({ q, start, others, model, out: out && { reach: out.reach, best: out.best, found: out.found } })),
  }
}

/** A chain with its card region handles left out: the frames that have a region. */
const regionless = <R>(c: Chain<R>) => ({ states: c.states, picks: c.picks, regions: [...c.regions.keys()] })
/** The chains' stage: every chain kept and merged, every follow and agreement, region handles left out. */
export const chainsValue = <R>(ch: Chained<R>) => ({
  kept: ch.kept.map(regionless), merged: ch.merged.map(regionless), agrees: ch.agrees,
  follows: ch.follows.map((f) => ({ ...f, chain: regionless(f.chain) })),
})
/** A track with every matrix listed (the compare then says how far two tracks are apart). */
export const trackValue = (t: Track) => ({ ...t, matrices: t.matrices ? Array.from(t.matrices) : null })
