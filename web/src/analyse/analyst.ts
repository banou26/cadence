/** The analyst (analysis1 spec 6.3, slices 1 and 2): reads the viewer's file ahead of the play head with a frame source
 * and a GPU device of its own, finds the shots itself, and posts the record's entries a shot at a time, each the
 * instant its verdict stands. Every frame the source hands on goes, in order, into the cut scan (src/analyse/cuts-gpu.ts,
 * wire1). A shot is known whole when the next cut is found. A reference supplies decisions only at its own shot
 * boundaries. A local analysis starts empty and publishes an attempt only after the card and decode checks pass
 * and the gate has measured every output. Gaps keep the source timing. The reader follows src/analyse/loop.ts
 * and yields to playback under the rules of src/analyse/weak.ts. */

import type { Bytes, Index } from '../play/mkv.ts'
import type { Power } from '../device.ts'
import type { Record as Film, Shot } from '../record/index.ts'
import type { Scouted } from '../scout/index.ts'
import type { Input } from './cuts-gpu.ts'
import type { Head, Spans, Tune } from './loop.ts'
import type { FrameSource, Kind } from '../source/index.ts'
import type { Stage } from './waits.ts'
import type { Weak } from './weak.ts'
import type { GateAsk, Gated, Shadowed } from './shadow.ts'

import { open, storage } from '../device.ts'
import { H, LONGEST, W } from '../host.ts'
import { exactOf } from '../link/exact.ts'
import { feedOfMkv } from '../play/mkv.ts'
import { outputsIn, parse, withShot } from '../record/index.ts'
import { instantsOf, stepOf } from '../record/timeline.ts'
import { scout } from '../scout/index.ts'
import { stages } from '../source/decode.ts'
import { repairOf } from '../source/host.ts'
import { frameSource } from '../source/index.ts'
import { AHEAD, cutScan } from './cuts-gpu.ts'
import { firstFree, frameAt, gateIn, gateLearn, gateMs, linkedWhole, linkIn, lostAt, nextRead, TUNE, withSpan } from './loop.ts'
import { PROBE, probeShot } from './probe.ts'
import { acceptsNative, measuredEntry, measuredOf } from './measured.ts'
import { boundsOf, entryFor, reached } from './oracle.ts'
import { scaled } from './waits.ts'
import { busy, endedWith, finished, heldFor, lateNow, may, played, seedsCost, weakOf } from './weak.ts'
import { gateOf, turnOf } from './yield.ts'

export type Options = {
  bytes: Bytes
  /** the file's video index, read by the player (check-ahead1: the analyst then walks no index of its own: under a
   * starved CPU its second walk of the whole file made the player late at the start) */
  index?: Promise<Index>
  /** the reference's record of the file in its version 2 form (tools/oracle.ts): the oracle */
  oracle?: string
  /** Start from an empty native record. Only the tab's completed decisions can reach the player. */
  local?: Film
  power?: Power
  accel?: HardwareAcceleration
  /** Measure the software decoder's native I420 planes, including the cut scan. */
  native?: boolean
  /** Comparison rig only. Measure every order the unmodified reference rule admits, including those inside a band. */
  survey?: boolean
  /** the waits' stages scaled (a measure's question: the linking at twice its estimate) */
  waits?: Partial<Record<Stage, number>>
  tune?: Partial<Tune>
  /** entries already in hand (the store's), asked once the file's index is read (the store's key needs its frames and
   * codec): their shots are not analysed again */
  known?: (file: { frames: number, codec: string, hardware: boolean }) => Promise<Shot[]>
  /** Each settled decision with its index in the reference list, or -1 for a local measurement. */
  entry: (shot: Shot, i: number) => void
  /** the play head when the file is opened */
  head?: Head
  ended?: (why: string) => void
  /** what the player says (src/analyse/yield.ts), from the moment the analyst opens: `to` is called with each word */
  listen?: (to: (hold: boolean, late: number) => void) => void
  /** a measure's analyst cut down (ahead2: what it takes from the player, stage by stage): `reads` its frames read and
   * scanned and nothing else, `scout` read and scouted with no wait and no second read, `nocheck` whole but its frames
   * read once */
  cut?: 'reads' | 'scout' | 'nocheck'
  /** a measure's question: frames a..b read as one shot, a cut at b + 1 and none the scan finds between taken (the
   * memory over a shot of 360 frames) */
  join?: [number, number]
  /** a test's question: the card's arithmetic checked with the XOR barrier taken out of its double-float (link2): the
   * check fails, the analysis goes on (link3); `broken`: its module does not compile, the check cannot run */
  plain?: boolean | 'broken'
  /** Compare the tab's own analysis with the reference when present. A local analysis always runs these checks.
   * (wire3) `broken`, a test's question: its module does not compile, the shadow cannot start; `every`, a measure's
   * question: every shot linked, whatever the time (else a shot whose linking would not end before it is due is not
   * linked: `behind`) */
  shadow?: boolean | 'broken' | 'every'
}

/** The longest shot the shadow links with both half and full precision copies on the card. */
export const SHADOW_LONGEST = 240
/** Frames of float32 luma kept alongside half precision frames. A longer shot in local analysis or `every` has one copy
 * at float32 and pauses the first reader until the shot gives the room back. */
export const F32_KEPT = 240

/** Float32 frames to release as the scan confirms frame f belongs to the shot starting at a. */
export const releasePastLimit = (a: number, f: number, drop: (frame: number) => void) => {
  if (f - a < SHADOW_LONGEST) return false
  if (f - a === SHADOW_LONGEST) for (let x = a; x < f; x++) drop(x)
  drop(f)
  return true
}

/** (wire3) ms a frame the shadow's linking is taken to cost before it has linked a shot here (wire2 measured 76 to 225) */
const SHADOW_PRIOR = 100
/** ms the analyst waits, after the player beside it first lets go, before its probe and its first reads. */
const SETTLE = 2000
/** Frames read at a time. */
const CHUNK = 24
/** The longest shot the analyst holds (frames): one longer is given up, its luma let go, and read through to the next
 * cut with no entry (it plays at its source's timing). The reference's own bound (episode.SHOT, the scout's LONGEST):
 * it converts no longer shot. */
export const LONG = LONGEST
/** Frames of luma the analyst holds at most (4.15 MB each): the shots being judged, the open shot, the reads under
 * way. The peak at the commit before the cut scan was a shot of LONGEST frames and 48 read ahead beside it; the scan
 * holds about 30 MB more on the card, 8 frames' worth. */
export const BUDGET = LONGEST + 48 - 8
/** The scout's passes that run before any seed: the rest of its GPU time is the seeds'. */
const SEED_FREE = new Set(['still samples', 'still select', 'picks', 'still counts', 'bound'])

const seedsMs = (r: Scouted) => {
  let s = 0, free = 0
  for (const [k, v] of Object.entries(r.ms.gpu)) {
    if (SEED_FREE.has(k)) free += v
    else s += v
  }
  return { seeds: s, free }
}

const r3 = (x: number) => Math.round(x * 1000) / 1000
/** (wire2) The stage that ended a shot in the reference, by its record's `why`, in the shadow's words (a moved
 * attempt, kept or refused, is `moved`: the order sent it there). */
const refStage = (why: string) => (why === 'moved' || why.startsWith('refused') ? 'moved' : why === 'layers first' ? 'layers' : why)
const now = () => performance.timeOrigin + performance.now()

/** A shot as the analyst holds it: its first frame, whether that is a cut found or known (else a restart's frame: the
 * shot began before it, and gets no entry), the luma of its frames so far in order, its last frame once the next cut
 * is found, and why it was let go (lost: due too soon; long: over LONG; refused: a range of it unreadable; left: a seek
 * away from it). */
type Held = { a: number, whole: boolean, luma: GPUBuffer[], b?: number, gone?: 'lost' | 'long' | 'refused' | 'left' }

/** The analyst on its own GPU device; (link3) a start that fails for any reason releases the device it opened (the
 * worker's `a` is then never set, so its stop() cannot). */
export const analyst = async (o: Options) => {
  const opened = now()
  const g = await open(o.power ?? 'default')
  return analystOn(o, g, opened).catch((error: unknown) => {
    g.device.destroy()
    throw error
  })
}

const analystOn = async (o: Options, g: Awaited<ReturnType<typeof open>>, opened: number) => {
  const local = o.local !== undefined
  if (local === (o.oracle !== undefined)) throw new Error('the analyst needs one source of decisions')
  const film = o.local ?? parse(o.oracle!)
  if (local && (film.shots.length || film.attempts !== 0 || o.cut || o.join || o.survey)) throw new Error('local analysis needs a new, empty record')
  const native = local || o.native
  const measure = local || o.shadow
  const tune = { ...TUNE, ...o.tune }
  const waits = scaled(o.waits)
  const frameMs = (1000 * film.fpsIn[1]) / film.fpsIn[0]
  const last = film.media.frames - 1
  // the oracle, by a shot's two bounds
  const find = boundsOf(film.shots)
  const refCuts = new Set(film.shots.map((s) => s.frames[0]))
  let longestSubmit = 0, longestGpu = 0, longestShot = 0
  const marks: Record<string, number> = {}
  const mark = (what: string) => { marks[what] = r3(now() - opened) }
  mark('device')
  const accel = native ? 'prefer-software' : o.accel ?? 'prefer-hardware'
  // the bytes of the file read, counted
  let bytesRead = 0
  const bytes: Bytes = { size: o.bytes.size, read: (at, n) => { bytesRead += n; return o.bytes.read(at, n) } }
  // the file's index, the player's or read here, while the GPU's pipelines are made and the probe runs
  const indexed = (o.index ? o.index.then((x) => feedOfMkv(bytes, film.fpsIn, accel, undefined, x)) : feedOfMkv(bytes, film.fpsIn, accel)).then((f) => { mark('index'); return f })
  // the store read the moment the index is in, beside the probe (check-ahead1: the player waits for it before its first
  // picture, so that a shot kept from before converts from the file's first frame)
  const loadKept = (f: Awaited<typeof indexed>) => o.known?.({ frames: f.units.length, codec: f.config.codec, hardware: accel !== 'prefer-software' }) ?? []
  const kept = local ? undefined : indexed.then(loadKept)
  void (kept ?? indexed).catch(() => undefined)
  let weak: Weak = weakOf()
  let late = 0
  // where the play head is (the page tells it twice a second): rule 3's pause holds only while the film plays
  let head: Head = o.head ?? { ms: 0, playing: false }
  // ahead2: the analyst holds at its next read of a frame while the player asks it to, or while rule 3 pauses it; it
  // hears the player from the start, so that its probe too waits while the player starts
  const gate = gateOf(undefined, turnOf())
  let playerHolds = false
  const regate = () => gate.set(playerHolds || (!weak.ended && !may(weak, head.playing)))
  /** What the player says, the moment it changes (src/analyse/yield.ts): hold or go on, and its late and dropped
   * outputs so far (rule 3 at once) */
  const hold = (h: boolean, lateSoFar: number) => {
    late = Math.max(late, lateSoFar)
    weak = lateNow(weak, late)
    playerHolds = h
    regate()
  }
  // with a player to hear, held until its first word: it says hold from its first refresh, and lets go once its start
  // is made
  if (o.listen) { playerHolds = true; regate() }
  o.listen?.(hold)
  const sc = await scout(g)
  mark('scout')
  // rule 1, on the probe: the seeds' cost on this GPU's own clock, a frame (once the player has made its start: on one
  // core the probe's work beside the player's start made outputs late)
  // A local player is waiting for the store, which cannot answer before the probe and arithmetic check. Finish
  // those checks now. The first actual read still waits for the player's go-ahead through readGate.
  if (!local) {
    const waited = gate.pass()
    if (waited) await waited
    if (o.listen) {
      await new Promise((r) => setTimeout(r, SETTLE))
      const again = gate.pass()
      if (again) await again
    }
  }
  mark('probe begun')
  let probed: { verdict: string, seeded: boolean, ms: number, clock: string, longestSubmit: number } | undefined
  if (!weak.ended) {
    const shot = probeShot(g.device)
    const p = await sc.run(shot, undefined, { seeds: true })
    for (const b of shot) b.destroy()
    longestSubmit = p.longestSubmit
    longestGpu = p.longestGpu ?? 0
    const probeMs = g.timestamps ? seedsMs(p).seeds : p.ms.wall
    probed = { verdict: p.verdict, seeded: !!p.pairs, ms: r3(probeMs / PROBE), clock: g.timestamps ? 'gpu' : 'wall', longestSubmit: r3(p.longestSubmit) }
    weak = p.pairs ? seedsCost(weak, probeMs, PROBE, frameMs) : { ...weak, ended: `the probe did not reach the seeds (${p.verdict})` }
  }
  mark('probe')
  // the card's arithmetic checked once (link2's src/link/exact.ts), behind the player's start like the probe: the
  // chains' places rest on it. Only what needs that arithmetic is off on a card that fails it (link3: the tab's own
  // linking, once a later slice wires it); the analysis that does not (the cuts, the scout, the oracle's entries) goes
  // on, and the page says the check failed. A check that cannot run (its module does not compile on this driver, a
  // pipeline fails, the device is lost) is a check that failed, its reason kept: it never ends the analysis
  const e0 = now()
  // (pin1, step 1) the host word with it, loaded with the shadow's modules (dynamically: the page's graph stays lean)
  const exact = weak.ended ? undefined : await exactOf(g, o.plain, true, 0, () => import('../link/host-word.ts').then((m) => m.hostReport())).catch((error: unknown) => ({
    exact: false, ran: false, why: (error instanceof Error ? error.message : String(error)).split('\n')[0]!, off: [] as string[], ms: now() - e0,
  }))
  mark('exact')
  let told = false
  if (weak.ended) { told = true; o.ended?.(weak.ended) }
  // a device that cannot keep up reads nothing more
  const feed = weak.ended ? undefined : await indexed
  if (local) {
    if (!exact?.exact) throw new Error('the card could not pass the motion arithmetic check')
    if (!feed || feed.units.length !== film.media.frames || !acceptsNative(film, feed.config.codec, !!native)) {
      throw new Error('the local decode does not match the video')
    }
  }
  // frames analysed (an entry posted, or the shot judged to have none), and the cuts known: bounds of entries, and the
  // cuts the scan found
  let analysed: Spans = []
  // the frames of shots passed as lost while the film plays (src/analyse/loop.ts `passed`): forgotten when the play
  // head goes back or stops
  let passed: Spans = []
  // the frames of restart pieces (a stretch from the scan's restart inside a shot to the next cut, judged `restart`): not
  // analysed, and their first frame is no cut. Taken for what lies ahead, as `passed` (else the analyst seeks to the same
  // key frame and reads the same piece again); read through, and the shot judged whole, once the open shot reaches one
  // (8 Dec 2026: a piece counted analysed, its first frame a known cut, split its shot when read from its start; the
  // read held both sides as one shot, sought past it, let it go and came back: 34,873 seeks in 3 s)
  let pieces: Spans = []
  const known = new Set<number>([0])
  // when each whole read of a frame began, on the epoch's clock (the player's too), the first 20,000: a test holds them out
  // of the player's work
  const starts: number[] = []
  const begun = () => { if (starts.length < 20_000) starts.push(r3(now())) }

  // the cut scan: each frame the source hands on, in order; its steps wait for the player's word too
  const scan = feed && await cutScan(g, false, () => gate.pass())
  // (wire2) the shadow, only when asked and only on a card whose arithmetic check passed; (wire3) one that cannot start
  // (its module not fetched, a pipeline that does not compile, its decoder refused) is off, its words kept: the
  // shadow never costs the viewer the oracle's analysis (the review of 5c6c457: it ended it, nothing converted)
  let shadowFailed: string | undefined
  const shadow = feed && measure && exact?.exact
    ? await import('./shadow.ts').then((m) => m.shadowOn(g, feed, () => gate.pass(), {
      broken: o.shadow === 'broken', ...(o.survey && o.shadow === 'every' && { bands: {} }), native: !!native, local,
    })).catch((error: unknown) => {
      shadowFailed = (error instanceof Error ? error.message : String(error)).split('\n')[0]!
      return undefined
    })
    : undefined
  if (local && !shadow) throw new Error(`the local analysis could not start (${shadowFailed})`)
  for (const k of feed ? await (kept ?? loadKept(feed)) : []) {
    analysed = withSpan(analysed, k.frames)
    known.add(k.frames[0])
    known.add(k.frames[1] + 1)
  }
  // `refHeld`: (held1) the outputs the record holds of the shot (its moved entry's `held`, by k), where it holds any
  const shadowed: ((Shadowed | { a: number, b: number, failed: string }) & { ref?: string, refHeld?: number[] })[] = []
  const shadowWhy = !measure ? 'off' : !feed ? 'no analysis' : !exact?.exact ? 'the card\'s arithmetic check failed' : shadowFailed !== undefined ? `it could not start (${shadowFailed})` : 'on'
  const base = film.media.first
  // the scan's next frame, the frames handed on ahead of it (a frame the check rejected comes in the reader's next pass,
  // after later ones: their bytes kept until it comes), and room in the scan
  let scanAt = 0
  const early = new Map<number, { bytes: Uint8Array, kind: Kind }>()
  let room: (() => void) | undefined
  let failure: unknown
  const roomed = () => { const r = room; room = undefined; r?.() }

  const readGate = () => {
    const w = gate.pass()
    const full = scan && scan.waiting() >= AHEAD ? new Promise<void>((r) => { room = r }) : undefined
    if (!w && !full) { begun(); return undefined }
    return Promise.all([w, full]).then(begun)
  }
  const againGate = () => {
    const w = gate.pass()
    if (!w) { begun(); return undefined }
    return w.then(begun)
  }
  const spentScan = { push: 0, idle: 0 }
  const give = (f: number, input: Input) => {
    const t0 = performance.now()
    scan!.push(input).then(verdict, (e: unknown) => { failure ??= e })
    scanAt = f + 1
    spentScan.push += performance.now() - t0
  }
  let retry: GPUBuffer | undefined
  const pump = () => {
    for (let e = early.get(scanAt); e && scan!.waiting() < AHEAD; e = early.get(scanAt)) {
      early.delete(scanAt)
      if (e.kind.native) {
        // The source may be using its own destination for another frame while the scan answers.
        retry ??= storage(g.device, W * H * 8)
        give(scanAt, { kind: 'rgba16', buffer: src!.planes!.convert(e.bytes, retry) })
      } else give(scanAt, { kind: 'rgba', bytes: e.bytes, repair: repairOf(e.kind) })
    }
  }
  // the scan's next frame, given from the source's own buffer on the card once its bytes are there (`onCard` comes
  // after `into`): its 8 MB cross to the GPU process once, not twice (wire1: the second upload slowed the reads'
  // copies by 3.8 ms a frame)
  let direct: number | undefined
  const into = (n: number, b: Uint8Array, kind: Kind) => {
    const f = n - base
    if (f === scanAt && !early.size && scan!.waiting() < AHEAD) direct = f
    else if (f >= scanAt) {
      early.set(f, { bytes: b.slice(), kind })
      pump()
    }
  }
  // (wire3, cut 2) with the shadow on, every frame's float32 luma made from the first read beside its half one, kept
  // with it: the shadow then reads no shot a second time
  const f32Of = new Map<number, GPUBuffer>()
  // (the review of df5e0de, b) THE ONE CAP: the float32 frames kept and those a second read holds of its own (`reread`,
  // the shot's count while the shadow reads it again) are F32_KEPT at most together (beside each other, 240 of each took
  // the GPU process to 8,593 MiB: measured). A frame read past the cap keeps its half luma only, and its shot is read a
  // second time when linked (the fallback)
  let reread = 0
  // (slice 6, step 8b; tabgate1 design 2.2 (5)) the cap's other part while the tab's gate runs: its room, the float32
  // frames its bytes are worth (asked before it allocates, given back on every end)
  let gateRoom = 0
  // each gate's room: frames asked, float32 frames alive before, dropped for it, alive when it allocated and at most
  // while it ran
  const rooms: { a: number, frames: number, before: number, dropped: number, alive: number, most: number }[] = []
  const onCard = (n: number, buffer: GPUBuffer, kind: Kind) => {
    if (shadow && (f32Of.has(n - base) || f32Of.size + reread + gateRoom < F32_KEPT)) {
      f32Of.get(n - base)?.destroy()
      f32Of.set(n - base, shadow.luma32(buffer, kind))
      if (gateRoom) rooms.at(-1)!.most = Math.max(rooms.at(-1)!.most, f32Of.size)
    }
    if (n - base !== direct) return
    direct = undefined
    give(n - base, kind.native ? { kind: 'rgba16', buffer } : { kind: 'card', buffer, repair: repairOf(kind) })
  }
  const options = { gate: readGate, into: (n: number, b: Uint8Array, _row: unknown, kind: Kind) => into(n, b, kind), onCard, ...(o.cut === 'nocheck' && { check: 'none' as const }) }
  const src = feed && await frameSource(g, feed, { ...options, native })
  mark('ready')
  const ready = now()

  let stopped = false
  let wake: (() => void) | undefined
  const sleep = (ms?: number) => new Promise<void>((r) => {
    wake = r
    if (ms !== undefined) setTimeout(r, ms)
  })

  // where the time went, ms in all, and the frames each stage ran on
  const ms = stages()
  const spent = { read: 0, again: 0, scout: 0, seedFree: 0, seeds: 0, link: 0, attempt: 0, idle: 0, seeks: 0, room: 0, shadow: 0, gate: 0 }
  // (step 8b) the gate's wall ms and frames by kind, of the gates judged to their end, raised by those cut at the
  // deadline (loop.ts `gateMs`, `gateLearn`)
  const gateSeen = new Map<string, { ms: number, frames: number }>()
  const step = stepOf(film.fpsIn, film.fpsOut)
  const frames = { read: 0, again: 0, scouted: 0, seeded: 0, link: 0, attempt: 0, analysed: 0, scanned: 0, shadow: 0, gate: 0 }
  const counts = { entries: 0, moved: 0, unreadable: 0, seeks: 0, jumps: 0, shots: 0, differ: 0, restarts: 0, long: 0, lost: 0, refused: 0 }
  const agree = new Map<string, number>()
  const log: { a: number, b: number, i: number, posted: number, head: number, playing: boolean, verdict: string, scout: string, ms: number }[] = []
  // the cuts the scan found, and where it ran (its frames from each restart on)
  const found: number[] = []
  let scanned: Spans = []

  // the luma held: the open shot's, the shots closed and not yet judged; and the frames read whose verdicts have not
  // come (their luma waits for its shot), or judged before their luma came (their shot waits for it)
  let cur: Held | undefined
  const lumaEarly = new Map<number, GPUBuffer>()
  const owner = new Map<number, Held>()
  const queue: Held[] = []
  // the shots closed and not judged yet
  const hands: Held[] = []
  // the frames each restart of the scan began at (a cut there is one by construction)
  const begins = new Set<number>()
  let judging: Held | undefined
  let heldLuma = 0, mostLuma = 0
  let at = -1
  let roomFor: (() => void) | undefined

  const dropF32 = (f: number) => { f32Of.get(f)?.destroy(); f32Of.delete(f) }
  /** the frames of luma in hand whose shot the shadow may link (not over SHADOW_LONGEST so far): each has, or needs, a
   * float32 frame under F32_KEPT (the shot read again holds its own in place of its kept ones) */
  const linkable = () => {
    let n = heldLuma
    for (const h of cur ? [cur, ...hands] : hands) if ((h.b ?? at - 1) - h.a + 1 > SHADOW_LONGEST) n -= h.luma.length
    return n
  }
  // (the review of df5e0de, a) every luma let go wakes a read waiting for room in the budget: a shot judged `behind`, or
  // not sent to the shadow after its scout, lets its luma go before its linking's wait (13.5 ms a frame)
  const letGo = (n: number) => {
    heldLuma -= n
    if (n) roomFor?.()
  }
  const release = (h: Held, why: Held['gone']) => {
    for (const l of h.luma) l.destroy()
    for (let k = 0; k < h.luma.length; k++) dropF32(h.a + k)
    letGo(h.luma.length)
    h.luma = []
    h.gone ??= why
  }
  /** (wire3) the float32 luma of frames no shot in hand holds, let go (a range refused, a restart) */
  const sweepF32 = () => {
    for (const f of f32Of.keys()) if (!((cur && f >= cur.a) || hands.some((h) => f >= h.a && f <= h.b!) || lumaEarly.has(f))) dropF32(f)
  }
  const take = (h: Held, l: GPUBuffer, f: number) => {
    if (h.gone) {
      l.destroy()
      dropF32(f)
      letGo(1)
    } else h.luma.push(l)
    toJudge(h)
  }
  /** a shot closed and all its luma in hand (or let go): to the judge */
  const toJudge = (h: Held) => {
    if (h.b === undefined || queue.includes(h) || h === judging) return
    if (!h.gone && h.luma.length < h.b - h.a + 1) return
    queue.push(h)
    nudge()
  }
  /** a shot closed: in hand until it is judged */
  const close = (h: Held, b: number) => {
    h.b = b
    hands.push(h)
    toJudge(h)
  }
  const verdict = (v: { n: number, found: boolean, finished?: { frames: [number, number], whole: boolean } }) => {
    const f = v.n
    const joined = o.join && o.join[0] < f && f <= o.join[1] + 1
    if (joined ? f === o.join![1] + 1 : v.found) {
      found.push(f)
      known.add(f)
      // (a cut known already may have closed the open shot here: see `run`)
      if (cur?.a !== f) {
        if (cur) close(cur, f - 1)
        cur = { a: f, whole: true, luma: [] }
      }
    }
    // frame f is cur's: its luma now, or when its range is in
    if (cur && f - cur.a + 1 > LONG && !cur.gone) release(cur, 'long')
    // A longer shot cannot use the two copies from the first read.
    if (shadow && cur && releasePastLimit(cur.a, f, dropF32)) roomFor?.()
    const l = lumaEarly.get(f)
    if (l) {
      lumaEarly.delete(f)
      take(cur!, l, f)
    } else owner.set(f, cur!)
    pump()
    roomed()
  }

  const read = async (a: number, b: number) => {
    const got = await src!.range(base + a, base + b)
    for (const k of ['decode', 'copy', 'check', 'luma', 'wall', 'frames', 'reads'] as const) ms[k] += got.ms[k]
    return got
  }
  const wait = async (stage: Stage, count: number) => {
    const w = waits[stage] * count
    frames[stage] += count
    spent[stage] += w
    if (w > 0) await new Promise((r) => setTimeout(r, w))
  }
  const tallied = (r: Scouted) => {
    longestSubmit = Math.max(longestSubmit, r.longestSubmit)
    longestGpu = Math.max(longestGpu, r.longestGpu ?? 0)
  }
  const scouted = (count: number) => count > 3 && count <= LONGEST
  // the second read of a moved attempt's shot, on a frame source of its own: the first reads on ahead meanwhile
  let againSrc: FrameSource | undefined
  // (wire3) the viewer's seeks, counted
  let sought = 0

  /** A shot closed: the scout, the waits, the second read of an attempt, its entry posted when its bounds are the
   * reference's; its frames analysed (but a shot lost: it is due too soon, and read again later). */
  const judge = async (h: Held) => {
    const a = h.a, b = h.b!
    const count = b - a + 1
    const t0 = performance.now()
    const unreadable = h.gone === 'refused'
    const what = entryFor(film.shots, find, a, b, h.whole, LONG, unreadable)
    const i = what.why === 'reference' ? what.i : undefined
    counts.shots++
    let scoutSaid = 'not scouted'
    let shadowNext: Scouted | undefined
    let verdict: string = what.why
    // a shot due too soon now (its first frame within the bound of a playing head) is lost: passed, not judged, read again
    // later (ahead2's reads ahead counted such a shot read through)
    if (h.gone === 'lost' || lostAt(a, b, head, frameMs, tune)) {
      counts.lost++
      verdict = 'lost'
      passed = withSpan(passed, [a, b])
    } else if (analysed.some(([p, q]) => p <= b && a <= q)) {
      // read again on the way to where the analyst seeks: judged before
      verdict = 'known'
    } else if (what.why === 'restart') counts.restarts++
    else if (what.why !== 'long') {
      frames.read += count
      if (unreadable) counts.refused++
      else if (!scouted(count)) scoutSaid = count <= 3 ? 'short' : 'passed'
      else if (o.cut !== 'reads') {
        const held = gate.pass()
        if (held) await held
        const s0 = performance.now()
        const r = await sc.run(h.luma, undefined, { seeds: true, deferStill: local, ...(shadow && { keep: true }) })
        tallied(r)
        scoutSaid = r.verdict
        const gpu = seedsMs(r)
        spent.scout += performance.now() - s0
        spent.seedFree += gpu.free
        frames.scouted += count
        if (r.pairs) {
          spent.seeds += gpu.seeds
          frames.seeded += count
        }
        if (shadow && r.verdict === 'goes on' && r.pairs && r.noise && r.stride) shadowNext = r
        else for (const c of r.cells ?? []) c?.destroy()
      }
      // (wire3, cut 2) a shot the shadow links keeps its luma until then: the shadow's own frames
      if (!shadowNext) release(h, undefined)
      // (wire2) the tab's own linking and order, in shadow: the real work in the place of the linking's wait
      let linked = false
      let gated: Gated | undefined
      let original = ['still', 'stopped', 'bound', 'short'].includes(scoutSaid) ? scoutSaid : undefined
      const ref = i === undefined ? undefined : film.shots[i]!.why
      if (shadowNext && o.shadow !== 'every' && !linkIn(a, count, head, frameMs, frames.shadow ? spent.shadow / frames.shadow : SHADOW_PRIOR, tune, weak.speeds.at(-1), aheadOf(head))) {
        // (wire3) its linking would not end before the shot is due: not linked, the linking's wait in its place
        for (const c of shadowNext.cells ?? []) c?.destroy()
        shadowed.push({ a, b, stage: 'behind', reason: 'not linked: its linking would not have ended before the shot is due', tracks: [], ms: { cells: 0, read2: 0, chains: 0, tracks: 0, read3: 0, order: 0 }, frames: { read2: 0, read3: 0, kept: 0 }, longestGpu: 0, paced: { submits: 0, paced: 0 }, ...(ref !== undefined && { ref }) })
        shadowNext = undefined
        // (wire3, the review of 7af19b1, B2) its luma let go now: it was held through the link wait and the attempt's read
        release(h, undefined)
      }
      if (shadowNext) {
        const held = gate.pass()
        if (held) await held
        const k0 = performance.now()
        const s0 = sought
        // (the review of df5e0de, b) a shot some of whose frames have no float32 is read a second time by the shadow,
        // under the one cap: its own float32 let go (that read makes them again), and of the others only the farthest
        // ahead the cap needs (all of them let go made the next shot read again, and the next: a chain).
        // In a full measurement a long shot trades both copies for a single float32 copy after the scout.
        const single = count > SHADOW_LONGEST && (local || o.shadow === 'every')
        if (single) {
          release(h, undefined)
          for (const f of f32Of.keys()) dropF32(f)
          reread = count
        } else if (count <= SHADOW_LONGEST && h.luma.some((_, k) => !f32Of.has(a + k))) {
          for (let f = a; f <= b; f++) dropF32(f)
          const ahead = [...f32Of.keys()].sort((x, y) => y - x)
          while (ahead.length && f32Of.size + count > F32_KEPT) dropF32(ahead.shift()!)
          reread = count
        }
        const kept = single ? 'float32' : { f16: h.luma, f32: h.luma.map((_, k) => f32Of.get(a + k)) }
        // (step 8b) the tab's gate of a shot its order sends on: the time guard, the deadline, the room
        const span = outputsIn(a, b, film.media.frames, step)
        const every = o.shadow === 'every'
        const ask: GateAsk = {
          span: { frames: [a, b], ...span }, instants: instantsOf(a, span.first, span.outputs, step),
          inTime: (k) => every || gateIn(a, gateMs(k.count, k, gateSeen), head, frameMs, tune, weak.speeds.at(-1), aheadOf(head)),
          due: () => every || !lostAt(a, b, head, frameMs, tune),
          room: (n) => {
            // the shot's luma let go first (its linking is over), then float32 frames ahead, the farthest first
            const before = f32Of.size
            release(h, undefined)
            const ahead = [...f32Of.keys()].sort((x, y) => y - x)
            while (ahead.length && f32Of.size + n > F32_KEPT) dropF32(ahead.shift()!)
            gateRoom = n
            // (a shot read again holds its own float32 no more: its linking is over)
            reread = 0
            if (single) roomFor?.()
            rooms.push({ a, frames: n, before, dropped: before - f32Of.size, alive: f32Of.size, most: f32Of.size })
            return () => {
              gateRoom = 0
              roomFor?.()
            }
          },
        }
        const sh = await shadow!.judge(a, b, base, shadowNext, () => !stopped && sought === s0, kept, ask).catch((error: unknown) => ({ a, b, failed: error instanceof Error ? error.message : String(error) }))
        reread = 0
        if (single) roomFor?.()
        gated = 'gate' in sh ? sh.gate : undefined
        if ('stage' in sh && sh.stage !== 'moved' && linkedWhole(sh.stage)) original = sh.reason
        const gateWall = gated?.cost?.wallMs ?? 0
        if (gated?.cost) {
          spent.gate += gateWall
          frames.gate += count
        }
        if (gated?.cost) gateLearn(gateSeen, gated.end, gated, gateWall, count, gated.cost.frames)
        const refHeld = i === undefined ? undefined : film.shots[i]!.moved?.held?.map((x) => x.k)
        shadowed.push({ ...sh, ...(ref !== undefined && { ref }), ...(refHeld?.length && { refHeld }) })
        // (a shot too long for the shadow: the linking's wait stands in for it, as with the shadow off)
        linked = !('stage' in sh && sh.stage === 'long')
        // (wire3, the review of 7af19b1, B1) the mean that decides `behind` from shots linked to their end only (one
        // given up, failed or unreadable added its frames and a few ms)
        if ('stage' in sh && linkedWhole(sh.stage)) {
          spent.shadow += performance.now() - k0 - gateWall
          frames.shadow += count
        }
      }
      const s = i === undefined ? undefined : film.shots[i]!
      const goes = reached(s?.why)
      const cut = o.cut === 'reads' || o.cut === 'scout'
      if (!local && !cut && !unreadable && !linked && (scoutSaid === 'goes on' || goes.attempt)) await wait('link', count)
      // (step 8b) a shot the tab's gate judged: its real work stood in for the attempt's wait and second read
      if (!local && !cut && !unreadable && goes.attempt && gated?.end !== 'judged') {
        await wait('attempt', count)
        const g0 = performance.now()
        againSrc ??= await frameSource(g, feed!, { gate: againGate, native: o.native, ...(o.cut === 'nocheck' && { check: 'none' as const }) })
        for (let x = a; x <= b; x += CHUNK) {
          const got = await againSrc.range(base + x, base + Math.min(b, x + CHUNK - 1))
          for (const k of ['decode', 'copy', 'check', 'luma', 'wall', 'frames', 'reads'] as const) ms[k] += got.ms[k]
          for (const l of got.luma) l.destroy()
        }
        spent.again += performance.now() - g0
        frames.again += count
      }
      if (local) {
        const span = { frames: [a, b] as [number, number], ...outputsIn(a, b, film.media.frames, step) }
        const entry = gated ? measuredEntry(gated, span) : original ? { ...span, verdict: 'repeat' as const, why: original } : undefined
        if (entry && !stopped) {
          counts.entries++
          if (entry.verdict === 'moved') counts.moved++
          o.entry(entry, -1)
        }
        verdict = entry?.verdict ?? 'unmeasured'
      } else if (what.why === 'reference') {
        counts.entries++
        if (what.entry.verdict === 'moved') counts.moved++
        if (unreadable) counts.unreadable++
        verdict = what.entry.verdict
        o.entry(what.entry, what.i)
      } else counts.differ++
      const key = `${local ? verdict : s?.why ?? 'not the reference\'s bounds'} / ${scoutSaid}`
      agree.set(key, (agree.get(key) ?? 0) + 1)
    } else counts.long++
    release(h, undefined)
    sweepF32()
    if (verdict === 'restart') pieces = withSpan(pieces, [a, b])
    else if (verdict !== 'lost' && verdict !== 'known') {
      analysed = withSpan(analysed, [a, b])
      pieces = pieces.filter(([p, q]) => q < a || p > b)
      known.add(a)
      known.add(b + 1)
    }
    if (verdict !== 'lost' && verdict !== 'known') {
      frames.analysed += count
      weak = finished(weak, count)
    }
    const took = performance.now() - t0
    longestShot = Math.max(longestShot, took)
    log.push({ a, b, i: i ?? -1, posted: r3(now()), head: r3(head.ms), playing: head.playing, verdict, scout: scoutSaid, ms: r3(took) })
  }

  // the judge: the shots closed, one after another, while the reads go on
  let nudged: (() => void) | undefined
  const nudge = () => { const r = nudged; nudged = undefined; r?.() }
  const judged = (async () => {
    while (!stopped) {
      const h = queue.shift()
      if (!h) {
        await new Promise<void>((r) => { nudged = r })
        continue
      }
      judging = h
      await judge(h)
      judging = undefined
      hands.splice(hands.indexOf(h), 1)
      roomFor?.()
    }
  })()

  /** The frames analysed or in hand: the plan's `taken`. */
  const taken = () => {
    let t = analysed
    for (const h of hands) t = withSpan(t, [h.a, h.b!])
    if (cur && at > cur.a) t = withSpan(t, [cur.a, at - 1])
    return t
  }
  /** Every frame given to the scan judged; the verdicts in. */
  const settle = async () => {
    const t0 = performance.now()
    while (early.size && early.has(scanAt)) { pump(); await scan!.idle() }
    await scan!.idle()
    spentScan.idle += performance.now() - t0
  }
  /** The scan started again at frame `f`: the open shot let go (it is read again from its start later). */
  const restart = async (f: number) => {
    await settle()
    for (const e of early.keys()) early.delete(e)
    direct = undefined
    if (cur) release(cur, 'left')
    for (const [k, l] of lumaEarly) { l.destroy(); letGo(1); lumaEarly.delete(k) }
    owner.clear()
    sweepF32()
    scan!.restart(f, known.has(f))
    cur = { a: f, whole: known.has(f), luma: [] }
    scanAt = f
    at = f
    begins.add(f)
  }

  const run = async () => {
    while (!stopped && !weak.ended && !failure) {
      if (!may(weak, head.playing)) { await sleep(); continue }
      const speed = weak.speeds.at(-1)
      // the open shot's first frame due too soon: lost for now (read on: the scan goes on to the next cut)
      if (cur && !cur.gone && at > cur.a && lostAt(cur.a, at - 1, head, frameMs, tune)) release(cur, 'lost')
      // the next frame is a cut known already (a bound of a shot in the record): the open shot ends before it, whether or
      // not the scan finds it (else a stretch that ends where kept entries begin stays open for ever: the analyst went
      // back and forth between it and the frames after them, 17 seeks and nothing judged)
      if (cur && at > cur.a && at <= last && known.has(at)) {
        await settle()
        if (cur.a < at) {
          close(cur, at - 1)
          cur = { a: at, whole: true, luma: [] }
        }
      }
      // a piece the open shot has reached is that shot's own frames (no cut found between them): read on through it
      const ahead = cur ? pieces.filter(([p]) => !(cur!.a <= p && p <= at)) : pieces
      const step = at > last ? undefined : nextRead({ taken: taken(), passed: [...passed, ...ahead], at, last, frameMs, head, speed, keyBefore: (f) => src!.keyBefore(base + f) - base, known: (f) => known.has(f) }, tune)
      weak = busy(weak, !!step || queue.length > 0 || judging !== undefined)
      if (!step) {
        if (at > last && cur) {
          // the file's end closes the open shot
          await settle()
          close(cur, last)
          cur = undefined
          at = -1
          continue
        }
        const w0 = performance.now()
        await sleep()
        spent.idle += performance.now() - w0
        continue
      }
      if (step.seek) {
        const s0 = performance.now()
        counts.seeks++
        if (step.jump) counts.jumps++
        await restart(step.from)
        spent.seeks += performance.now() - s0
      }
      // room in the luma held for a chunk more (the judge frees it)
      // (not once stopped: the judge then frees nothing more, and the analyst's stop waited here for ever, 480 s)
      // (wire3, the review of 7af19b1, B3: counted in the budget, the kept float32 luma held the first read to 48 frames
      // ahead of a linked shot) the float32 luma kept is bounded apart (F32_KEPT), the budget is the half luma's.
      // (the review of df5e0de, b) with the shadow on, the read also holds while a shot waits at F32_KEPT frames in hand
      // of shots it may link: a frame read past them would have no float32, its shot read a second time
      // (step 8b) and while the gate runs, its room counts in the cap
      while (!stopped && (queue.length || judging) && (reread > F32_KEPT || heldLuma + CHUNK > BUDGET || (shadow && linkable() + gateRoom + CHUNK > F32_KEPT))) {
        const r0 = performance.now()
        await new Promise<void>((r) => { roomFor = r })
        roomFor = undefined
        spent.room += performance.now() - r0
      }
      if (stopped) break
      const a = at
      let b = Math.min(last, at + CHUNK - 1)
      // a read ends before a known cut, so that the check above closes the open shot there: one the scan does not find
      // (a kept entry's bound) inside a chunk left the open shot running into analysed frames, and the same seeks for ever
      for (let f = a + 1; f <= b; f++) {
        if (known.has(f)) {
          b = f - 1
          break
        }
      }
      const r0 = performance.now()
      const got = await read(a, b)
      spent.read += performance.now() - r0
      at = b + 1
      scanned = withSpan(scanned, [a, b])
      frames.scanned += b - a + 1
      if (got.verdict === 'refused') {
        // nothing of the range is had right: the shots it touches are unreadable, and the scan starts again after it
        // with the shot open there carried on (a refused range breaks the reading, not the shot)
        await settle()
        for (let f = a; f <= b; f++) {
          const h = owner.get(f) ?? cur
          owner.delete(f)
          if (h && !h.gone) {
            release(h, 'refused')
            toJudge(h)
          }
        }
        for (const e of early.keys()) early.delete(e)
        direct = undefined
        // the open shot goes on (a refused range breaks the reading, not the shot): it is unreadable
        scan!.restart(b + 1)
        scanAt = b + 1
        begins.add(b + 1)
        continue
      }
      got.luma.forEach((l, k) => {
        const f = a + k
        heldLuma++
        const h = owner.get(f)
        if (h) {
          owner.delete(f)
          take(h, l, f)
        } else lumaEarly.set(f, l)
      })
      mostLuma = Math.max(mostLuma, heldLuma)
    }
    // (wire3) the speed rule ending an analysis whose shadow links every shot: its time, not the card's, said
    if (weak.ended && !told) o.ended?.(endedWith(weak.ended, !!shadow))
    if (failure) throw failure
  }
  const running = feed
    ? run().catch((e: unknown) => { if (!stopped) o.ended?.(`the analysis failed: ${e instanceof Error ? e.message : String(e)}`) }).finally(() => { stopped = true; nudge() })
    : Promise.resolve()

  /** Where the play head is now: media ms, whether it plays, and the player's late and dropped outputs so far. */
  let heldBefore = 0
  const tell = (h: Head, lateSoFar = late) => {
    // (wire3) the viewer sought (back, or on by more than play moves between two words): the shadow's shot is given up
    if (h.ms < head.ms - 500 || h.ms > head.ms + 5000) sought++
    late = Math.max(late, lateSoFar)
    // the time held by the player since the last word of the page: a window held half its play counts no speed
    const heldNow = gate.stats().ms
    weak = heldFor(weak, heldNow - heldBefore)
    heldBefore = heldNow
    if (h.playing && head.playing && h.ms > head.ms && h.ms - head.ms < 5000) weak = played(weak, h.ms - head.ms, late, frameMs, aheadOf(h))
    if (!h.playing || h.ms < head.ms) passed = []
    head = h
    regate()
    const w = wake
    wake = undefined
    w?.()
  }

  /** (rule1) The lead the speed rule and the linking's guard take, media ms at the head `h`: as `lead()`, but Infinity
   * when every frame from the head to the file's end is analysed (nothing left ahead: no speed ends a finished analysis).
   * A restart piece is not analysed: 0 while the head stands in one, as `lead()`. */
  const aheadOf = (h: Head) => {
    const x = firstFree(analysed, frameAt(h.ms, frameMs), last)
    return x === undefined ? Infinity : Math.max(0, x * frameMs - h.ms)
  }
  /** The analysed frames ahead of the play head, as media seconds: from the head to the first frame not analysed. */
  const lead = () => {
    const x = firstFree(analysed, frameAt(head.ms, frameMs), last) ?? last + 1
    return r3(Math.max(0, x * frameMs - head.ms) / 1000)
  }

  /** The cuts found against the reference's, over the frames the scan ran on (each restart's own frame left out: a cut
   * there is one by construction). */
  const against = () => {
    const inScan = (f: number) => !begins.has(f) && scanned.some(([p, q]) => p <= f && f <= q)
    const mine = new Set(found)
    let both = 0, missed = 0
    for (const c of refCuts) if (inScan(c)) { if (mine.has(c)) both++; else missed++ }
    return { found: found.length, reference: both + missed, both, missed, added: found.filter((c) => !refCuts.has(c)).length }
  }

  const shadowStats = () => {
    const stages: Record<string, number> = {}, reference: Record<string, number> = {}
    const ms: Record<string, number> = {}
    let same = 0
    let read2 = 0, read3 = 0, kept = 0, gpu = 0
    for (const x of shadowed) {
      const stage = 'failed' in x ? 'failed' : x.stage
      stages[stage] = (stages[stage] ?? 0) + 1
      // the reference's stage of the same shot (its record's `why`, where its bounds are the record's)
      if (x.ref !== undefined) {
        const r = refStage(x.ref)
        reference[r] = (reference[r] ?? 0) + 1
        if (r === stage) same++
      }
      if ('failed' in x) continue
      for (const [k, v] of Object.entries(x.ms)) ms[k] = r3((ms[k] ?? 0) + v)
      read2 += x.frames.read2
      read3 += x.frames.read3
      kept = Math.max(kept, x.frames.kept)
      gpu = Math.max(gpu, x.longestGpu)
    }
    return { why: shadowWhy, shots: shadowed.length, stages, reference, same, ms, frames: { read2, read3, mostKept: kept }, longestGpu: r3(gpu), gate: gateStats() }
  }

  /** (step 8b) The tab's gates: how each ended; the verdicts, and each beside the record's (`<record> / <gate>`, the
   * record's 'moved' or 'repeat' for its moved attempt, else its why); the shots fallen back and the outputs held; the
   * bytes estimated against reported (the most, and how many gates reported their estimate exactly); the room (frames
   * asked at most, float32 frames dropped in all, alive at most while a gate ran); ms a frame by kind, as the time guard
   * takes it (loop.ts `gateLearn`). `heldBeside` (held1): over the judged gates of shots whose record holds outputs, the
   * outputs held by both, by the record only and by the tab only. */
  const gateStats = () => {
    const ends: Record<string, number> = {}, verdicts: Record<string, number> = {}, beside: Record<string, number> = {}
    let fell = 0, held = 0, estimate = 0, reported = 0, equal = 0, costed = 0
    const heldBeside = { shots: 0, both: 0, record: 0, tab: 0 }
    for (const x of shadowed) {
      const gt = 'gate' in x ? x.gate : undefined
      if (!gt) continue
      ends[gt.end] = (ends[gt.end] ?? 0) + 1
      if (gt.end === 'judged') {
        verdicts[gt.verdict] = (verdicts[gt.verdict] ?? 0) + 1
        const r = x.ref === undefined ? 'no record' : x.ref === 'moved' ? 'moved' : x.ref.startsWith('refused') ? 'repeat' : x.ref
        beside[`${r} / ${gt.verdict}`] = (beside[`${r} / ${gt.verdict}`] ?? 0) + 1
        if (gt.fell) fell++
        held += gt.held.length
        if (x.refHeld) {
          const tab = new Set(gt.held.map((h) => h.k)), mine = new Set(x.refHeld)
          heldBeside.shots++
          for (const k of mine) heldBeside[tab.has(k) ? 'both' : 'record']++
          for (const k of tab) if (!mine.has(k)) heldBeside.tab++
        }
        if (gt.bytes.reported === gt.bytes.estimate) equal++
        costed++
      }
      estimate = Math.max(estimate, gt.bytes.estimate)
      reported = Math.max(reported, gt.bytes.reported)
    }
    return {
      ends, verdicts, beside, fell, held, heldBeside, bytes: { estimate, reported, equal, of: costed },
      room: { most: Math.max(0, ...rooms.map((x) => x.frames)), dropped: rooms.reduce((t, x) => t + x.dropped, 0), alive: Math.max(0, ...rooms.map((x) => x.most)) },
      perFrame: Object.fromEntries([...gateSeen].map(([k, v]) => [k, r3(v.ms / v.frames)])),
    }
  }

  const stats = () => {
    const per = (x: number, f: number) => (f ? r3(x / f) : 0)
    const analysedFrames = analysed.reduce((sum, [p, q]) => sum + q - p + 1, 0)
    const ss = scan?.stats
    const sum = (r: Record<string, number> | undefined) => Object.values(r ?? {}).reduce((x, y) => x + y, 0)
    return {
      info: g.info, power: g.power, timestamps: g.timestamps, opened: r3(opened), ready: r3(ready - opened), marks, head, lead: lead(),
      share: r3(analysedFrames / film.media.frames), ended: weak.ended, paused: !may(weak, head.playing) && !weak.ended, speeds: weak.speeds.map(r3), probed, exact: exact && { ms: r3(exact.ms), off: exact.off.length, why: exact.why, ran: exact.ran },
      local, complete: analysedFrames === film.media.frames, counts: { ...counts }, frames: { ...frames },
      // ms a source frame of the frames each stage ran on; the scan's: its submits' GPU time, the wall from a frame's
      // submit to its answer (overlapped), and the reader's own time in it (the submits made, the waits for its answers)
      perFrame: {
        decode: per(ms.decode, ms.frames), copy: per(ms.copy, ms.reads), check: per(ms.check, ms.frames), luma: per(ms.luma, ms.frames),
        read: per(spent.read, frames.scanned), again: per(spent.again, frames.again),
        scout: per(spent.scout, frames.scouted), seedFreeGpu: per(spent.seedFree, frames.scouted), seedsGpu: per(spent.seeds, frames.seeded),
        link: per(spent.link, frames.link), attempt: per(spent.attempt, frames.attempt), shadow: per(spent.shadow, frames.shadow), gate: per(spent.gate, frames.gate),
        scanGpu: per(sum(ss?.gpu), ss?.frames ?? 0), scanAnswer: per(ss?.wall.frame ?? 0, ss?.frames ?? 0), scanReader: per(spentScan.push + spentScan.idle, frames.scanned),
      },
      spent: Object.fromEntries(Object.entries({ ...spent, scanPush: spentScan.push, scanIdle: spentScan.idle }).map(([k, v]) => [k, r3(v)])),
      longestSubmit: r3(Math.max(longestSubmit, ss?.longestSubmit ?? 0)), longestGpu: r3(Math.max(longestGpu, ss?.longestGpu ?? 0)), longestShot: r3(longestShot), bytes: bytesRead,
      luma: { held: heldLuma, most: mostLuma, budget: BUDGET },
      cuts: [...found], against: against(),
      agree: Object.fromEntries(agree), uncaptured: [...g.uncaptured],
      // (wire2) the shadow: why it runs or not, the shots it judged by the stage that ended them, where its time went
      shadow: shadowStats(),
      // held for the player (or rule 3): times, ms in all, the longest, and the ms a read of it waited
      held: Object.fromEntries(Object.entries(gate.stats()).map(([k, v]) => [k, r3(v)])),
    }
  }

  return {
    tell,
    hold,
    stats,
    log: () => [...log],
    starts: () => ({ reads: [...starts], gate: gate.changes() }),
    analysed: () => analysed.map((x) => [...x] as [number, number]),
    shadowed: () => [...shadowed],
    /** The tab's completed attempts in timeline order. Kept separate from the reference entries sent to play. */
    shadowRecord: () => {
      let r = measuredOf(film)
      for (const s of shadowed) if ('gate' in s && s.gate?.entry) r = withShot(r, s.gate.entry)
      return r
    },
    /** (step 8b) each gate's room, in order */
    rooms: () => rooms.map((x) => ({ ...x })),
    stop: async () => {
      stopped = true
      gate.close()
      wake?.()
      roomed()
      roomFor?.()
      nudge()
      await running.catch(() => undefined)
      await judged.catch(() => undefined)
      await scan?.idle()
      for (const h of [cur, ...hands]) if (h) release(h, 'left')
      for (const l of lumaEarly.values()) l.destroy()
      for (const l of f32Of.values()) l.destroy()
      src?.close()
      retry?.destroy()
      againSrc?.close()
      scan?.destroy()
      shadow?.destroy()
      g.device.destroy()
    },
    ran: running,
  }
}
export type Analyst = Awaited<ReturnType<typeof analyst>>
