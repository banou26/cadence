import type { BufferedEnd, CadenceChecks, CadenceDecision, CadenceEvent, CadenceMode, CadenceMotionBlur, CadencePictureRate, CadencePlan, DisplayColour, Input, Output, Picture, PlaybackOutput, Sample } from './messages.js'
import { CADENCE_PICTURE_RATES } from './messages.js'
import { matchVideo, sameDrawing } from './colour.js'

export { CADENCE_PICTURE_RATES }
export type { CadenceAction, CadenceCheck, CadenceChecks, CadenceDecision, CadenceEvent, CadenceMode, CadenceMotionBlur, CadencePictureRate, CadencePlan, DisplayColour, PlaybackOutput } from './messages.js'

/** Valid playback buffer targets in whole milliseconds at normal speed. */
export const CADENCE_BUFFER_MS = Object.freeze({ min: 100, default: 300, max: 1000 })
/** Supported motion blur modes. Defaults to off. */
export const CADENCE_MOTION_BLURS = Object.freeze(['off', 'light', 'sphinx30'] as const satisfies readonly CadenceMotionBlur[])

export type CadenceOptions = {
  /** The media element remains in charge of its picture, sound, timing and controls. */
  video: HTMLVideoElement
  /** A dedicated, initially hidden overlay. Position it over the video with the same object fit. */
  canvas: HTMLCanvasElement
  /** Same-origin URL of @banou/cadence/worker.js (Fast) or @banou/cadence/reference-worker.js. */
  workerUrl: string | URL
  /** Optional WebAssembly decoder for HEVC and missing I420 planes. Preferred on H.264 pictures
   * above 2,073,600 samples of luma to avoid delaying playback. Supplying this URL also enables
   * the embedded SIMD comparison on native WebCodecs reads. */
  decoderUrl?: string | URL
  /** Initial display mode. Defaults to auto. */
  mode?: CadenceMode
  /** Analyse shots in overlapping sections after 48 source frames with Fast or 360 with the reference worker. Defaults to true. */
  longShots?: boolean
  /** How far ahead to queue finished pictures. Defaults to 300 ms. Does not delay playback. */
  bufferMs?: number
  /** Requested pictures per second for 24 source drawings. Defaults to 60. */
  pictureRate?: CadencePictureRate
  /** Optional motion blur along the camera's path ('off', 'light', or 'sphinx30'). Defaults to 'off'. */
  motionBlur?: CadenceMotionBlur
  /** Receive live decisions and the reason for a fallback. No file or network access is required. */
  onEvent?: (event: CadenceEvent) => void
}

export type CadenceStats = {
  mode: CadenceMode
  longShots: boolean
  /** Number of sections analysed within long shots. The shots count includes their parent only once. */
  pieces: number
  /** Requested lead at normal speed. The actual picture count is in queued. */
  bufferMs: number
  /** Requested pictures per second. */
  pictureRate: CadencePictureRate
  /** Nominal rate of the picture on the overlay. Absent while showing the original video. */
  effectivePictureRate?: CadencePictureRate
  motionBlur: CadenceMotionBlur
  displayColour?: DisplayColour
  runs: number, fragments: number, bytes: number, shots: number, approved: number, held: number,
  received: number, shown: number, expired: number, discarded: number, queued: number, visible: boolean,
}

export type Cadence = {
  /** Pass directly to the media player's onOutput. The player keeps ownership of every buffer. */
  onOutput: (output: PlaybackOutput) => void
  /** Switch without interrupting playback. Fast reuses its measurements. The reference worker can finish deferred checks. */
  setMode: (mode: CadenceMode) => void
  /** Disable long-shot plans immediately. Re-enabling cannot recover input already discarded. */
  setLongShots: (enabled: boolean) => void
  /** Change the target without restarting analysis. Already queued pictures play out on a decrease. */
  setBufferMs: (ms: number) => void
  /** Apply to compatible buffered shots and new checks. A pan already being drawn keeps its rate. */
  setPictureRate: (rate: CadencePictureRate) => void
  /** Change the motion blur without restarting analysis. Already queued pictures play out as they are. */
  setMotionBlur: (blur: CadenceMotionBlur) => void
  /** The selected conversions in the rolling buffer. A mode change clears the list until the worker replies. */
  plans: () => readonly CadencePlan[]
  /** Decisions in the rolling buffer under the current checks. Clears and refreshes alongside plans. */
  decisions: () => readonly CadenceDecision[]
  /** A new snapshot. Shown counts unique pictures handed to the display, not video refreshes. */
  stats: () => CadenceStats
  /** Stop processing, release queued pictures and remove all listeners. Safe to call more than once. */
  destroy: () => void
}

type Queued = Picture & { readyAtCut?: number, continuous?: boolean }
type Presentation = {
  pts: number, wall: number, expected: number,
  delayedUntil?: number, awaitingCopy?: boolean,
  checked?: number, conflict?: number,
}

const MAX_PENDING = 48 * 1024 * 1024
/** Minimum delay in milliseconds before restarting on fresh video. */
const RESTART = 10_000
const checkedLongShots = (value: boolean) => {
  if (typeof value !== 'boolean') throw new TypeError('longShots must be a boolean.')
  return value
}
const checkedBuffer = (ms: number) => {
  const { min, max } = CADENCE_BUFFER_MS
  if (!Number.isInteger(ms) || ms < min || ms > max) {
    throw new RangeError(`bufferMs must be an integer from ${min} to ${max}.`)
  }
  return ms
}
const checkedBlur = (blur: CadenceMotionBlur): CadenceMotionBlur => {
  if (!CADENCE_MOTION_BLURS.includes(blur)) {
    throw new RangeError(`motionBlur must be one of ${CADENCE_MOTION_BLURS.join(', ')}.`)
  }
  return blur
}

const checkedPictureRate = (rate: CadencePictureRate) => {
  if (!CADENCE_PICTURE_RATES.includes(rate)) throw new RangeError('pictureRate must be 30, 36, 40, 48, 60 or 120.')
  return rate
}

// The worker can use up to the default lead while matching or at a high rate.
// Allow a tenth of a second more for the grid straddling a clock tick.
const slots = (ms: number, rate: CadencePictureRate) => Math.ceil((Math.max(CADENCE_BUFFER_MS.default, ms) + 100) * rate / 1000)
const HALF_FRAME = 1001 / 48000
const EMPTY: readonly never[] = Object.freeze([])

// After showing the original, wait for a full cycle of outputs over two drawings.
// A source copy covers its own slot. A gap or another shot ends the run.
// Scale down with the worker's queue horizon at slow playback rates.
const bufferedRun = (queue: readonly Queued[], time: number, rate: number, disputed: boolean, end = Infinity) => {
  const first = queue[0]!
  if (disputed && queue.some((p) => p.join.shot === first.join.shot && p.sourceOnly)) return false
  const until = Math.min(end, time + Math.min(1, rate) * 2 / 24)
  let through = first.to
  for (let i = 1; through < until; i++) {
    const p = queue[i]
    if (!p || p.join.shot !== first.join.shot || p.notBefore !== first.notBefore || p.from > through) return false
    through = p.to
  }
  return true
}

const keys = ['edge', 'blob', 'stuck', 'torn', 'carried', 'dragged', 'edgeDepth', 'fallback',
  'heldPercent', 'frameErrorPercent', 'shotErrorPercent', 'reversedPercent', 'dragEverywhere', 'independentPercent'] as const
const checkedMode = (input: CadenceMode): CadenceMode => {
  if (input === 'auto' || input === 'strict' || input === 'original' || input === 'keep') return input
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new TypeError('Invalid Cadence mode.')
  const copy: CadenceChecks = { ...input }
  for (const [key, value] of Object.entries(copy)) {
    if (!keys.some((k) => k === key)) throw new TypeError(`Unknown Cadence check ${key}.`)
    if (value === undefined) continue
    if (key === 'edgeDepth') {
      if (typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > 32) {
        throw new RangeError('edgeDepth must be an integer from 1 to 32.')
      }
    } else if (key === 'fallback' || key === 'dragEverywhere') {
      if (typeof value !== 'boolean') throw new TypeError(`${key} must be true or false.`)
    } else if (key.endsWith('Percent')) {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 100) {
        throw new RangeError(`${key} must be between 0 and 100.`)
      }
    } else if (value !== 'skip' && value !== 'shot' && value !== 'keep') {
      throw new TypeError(`Invalid action for ${key}.`)
    }
  }
  return Object.freeze(copy)
}

const sameMode = (a: CadenceMode, b: CadenceMode) => a === b ||
  (typeof a === 'object' && typeof b === 'object' && keys.every((key) => a[key] === b[key]))

const probeSurface = (video: HTMLVideoElement, worker: Worker, time: number) => {
  let frame: VideoFrame | undefined
  try {
    frame = new VideoFrame(video)
    const pts = frame.timestamp / 1e6
    if (!Number.isFinite(pts) || Math.abs(pts - time) > 0.0011) return false
    worker.postMessage({ type: 'surface', frame, time } satisfies Input, [frame])
    return true
  } catch {
    return false
  } finally {
    frame?.close()
  }
}

// Ask a finished worker only on a same-source backward seek that retained its final range.
// Both the packets and the host's later confirmation are needed, in either order.
const takeEnd = (previous: Worker, { from, to }: BufferedEnd, room: () => number, deliver: (samples: Sample[], size: number) => void) => {
  let saved: Sample[] | undefined
  let confirmed = false, retired = false, bytes = 0
  const retire = () => {
    if (retired) return
    retired = true
    previous.terminate()
  }
  const cancel = () => {
    retire()
    clearTimeout(timer)
    saved = undefined
    bytes = 0
  }
  let timer = setTimeout(cancel, 1000)
  const complete = () => {
    if (!saved || !confirmed) return
    const packets = saved, size = bytes
    cancel()
    if (size && size <= room()) deliver(packets, size)
  }
  previous.onmessage = ({ data }: MessageEvent<Output>) => {
    if (data.type === 'picture') data.image.close()
    if (retired || data.type !== 'saved-end') return
    retire()
    clearTimeout(timer)
    bytes = data.samples.reduce((n, p) => n + p.data.byteLength, 0)
    if (!bytes || bytes > room()) return cancel()
    saved = data.samples
    timer = setTimeout(cancel, 60_000)
    complete()
  }
  previous.onerror = previous.onmessageerror = cancel
  try { previous.postMessage({ type: 'give-end', from, to, packed: true } satisfies Input) }
  catch { cancel() }
  return {
    cancel, bytes: () => bytes,
    confirm: (range: BufferedEnd) => {
      if (range.from !== from || range.to !== to) return
      confirmed = true
      complete()
    },
  }
}

/** Analyse the player's remuxed video as it arrives. The worker and optional decoder are the only assets.
 * The host keeps its media clock and source. No analysis is loaded from storage. */
export const attachCadence = ({
  video, canvas, workerUrl, decoderUrl, onEvent, mode: initial = 'auto', bufferMs: target = CADENCE_BUFFER_MS.default,
  longShots: enabled = true, pictureRate: wanted = 60, motionBlur: blur = 'off',
}: CadenceOptions): Cadence => {
  let mode = checkedMode(initial), revision = 0
  let longShots = checkedLongShots(enabled)
  let pictureRate = checkedPictureRate(wanted), effectivePictureRate: CadencePictureRate | undefined
  const capacity = (ms: number) => slots(ms, pictureRate)
  let bufferMs = checkedBuffer(target), maxPictures = capacity(bufferMs)
  let motionBlur = checkedBlur(blur)
  let plans: readonly CadencePlan[] = EMPTY
  let decisions: readonly CadenceDecision[] = EMPTY
  const doc = video.ownerDocument
  const queue: Queued[] = []
  const totals = { runs: 0, fragments: 0, bytes: 0, shots: 0, pieces: 0, approved: 0, held: 0, received: 0, shown: 0, expired: 0, discarded: 0 }
  let init: ArrayBuffer | undefined
  let zero: number | undefined
  let colour: DisplayColour | undefined
  let match: ReturnType<typeof matchVideo> | undefined
  let worker: Worker | undefined
  let retained: ReturnType<typeof takeEnd> | undefined
  let finishedAt: number | undefined
  let offset = 0
  let context: ImageBitmapRenderingContext | null = null
  let pending = 0, epoch = 0, closed = false, stalled = false
  let protectedStream = false
  let from = 0, to = 0, until = 0, ticked = -Infinity
  let sourceOnly = false
  let afterCopy: Queued | undefined
  let disputed: { pts: number, matches: number } | undefined
  let surfaceAdvanced = -Infinity
  let lastTime = NaN, changedAt = 0, step = 0
  let joined: number | undefined
  let lastStart = 0, lastAt = 0, shownAt = 0
  let restartAt = Infinity, restartAfter = RESTART, retriedLoad = false
  let comparing: number | undefined
  let comparisons = 0
  let request: number | undefined
  let frameRequest: number | undefined
  let entryCheck: ReturnType<typeof setTimeout> | undefined
  const cancelEntryCheck = () => {
    if (entryCheck !== undefined) clearTimeout(entryCheck)
    entryCheck = undefined
  }
  let presented: Presentation | undefined
  // The last report whose display time had come. Its successor counts only a refresh later.
  let proven: Presentation | undefined
  const say = (event: CadenceEvent) => {
    try { onEvent?.(event) } catch { /* An observer cannot interrupt an append. */ }
  }
  const hide = () => {
    if (!canvas.hidden) canvas.hidden = true
    surfaceAdvanced = -Infinity
    effectivePictureRate = undefined
    from = to = until = 0
    sourceOnly = false
  }
  hide()
  const flush = () => {
    epoch++
    cancelEntryCheck()
    disputed = undefined
    afterCopy = undefined
    lastTime = NaN
    step = 0
    joined = undefined
    comparing = undefined
    comparisons = 0
    if (request !== undefined) cancelAnimationFrame(request)
    request = undefined
    if (frameRequest !== undefined) video.cancelVideoFrameCallback?.(frameRequest)
    frameRequest = undefined
    presented = proven = undefined
    totals.discarded += queue.length
    for (const p of queue) p.image.close()
    queue.length = 0
    maxPictures = capacity(bufferMs)
    hide()
  }
  const stop = () => {
    restartAt = Infinity
    retained?.cancel()
    retained = undefined
    finishedAt = undefined
    flush()
    plans = EMPTY
    decisions = EMPTY
    match = undefined
    worker?.terminate()
    worker = undefined
    pending = 0
  }
  const fallback = (reason: string, again = false) => {
    stop()
    if (again) {
      restartAt = performance.now() + restartAfter
      restartAfter *= 2
    }
    if (!closed) say({ type: 'original', reason })
  }
  const send = (m: Input, transfer: Transferable[] = []) => {
    try { worker?.postMessage(m, transfer) }
    catch { fallback('The Cadence worker could not receive data.') }
  }
  const background = () => doc.hidden || doc.pictureInPictureElement === video
  const playing = () => !video.paused && !video.ended && !video.seeking && !stalled && video.readyState >= 2 &&
    !background() && video.playbackRate > 0
  const clock = () => {
    ticked = performance.now()
    send({ type: 'clock', epoch, time: video.currentTime, playing: playing(), rate: video.playbackRate, mode, bufferMs, motionBlur, pieces: longShots,
      paused: video.paused && !video.seeking && !stalled && video.readyState >= 2,
      joined, recovering: canvas.hidden && joined !== undefined, compares, revision,
      ...(match && !colour && { sampledThrough: match.received() }),
      colour, sampleColour: canObserve, measuringColour: canObserve && match?.waiting(),
      background: background(), ended: video.ended })
  }
  let canObserve = typeof video.requestVideoFrameCallback === 'function'
  // Firefox 161 on Linux counts the pictures of the surface in place of their time. Then only the pixels tell the drawing.
  let compares = false
  const surfaceIs = (pts: number) => {
    if (typeof VideoFrame !== 'function') return false
    let frame: VideoFrame | undefined
    try {
      frame = new VideoFrame(video)
      return Math.abs(frame.timestamp / 1e6 - pts) <= 0.0011
    } catch { return false } finally { frame?.close() }
  }
  const observe = () => {
    if (!canObserve || frameRequest !== undefined || (!queue.length && !match?.waiting()) || !playing()) return
    const id = epoch
    try {
      frameRequest = video.requestVideoFrameCallback((wall, { mediaTime, expectedDisplayTime }) => {
        if (epoch !== id) return
        frameRequest = undefined
        const ahead = expectedDisplayTime - wall
        const expected = ahead > 0 && ahead <= 1000 * HALF_FRAME ? expectedDisplayTime : wall
        // After a page stall the callback timestamp can be a refresh old.
        // Wait for the announced refresh before retiring a visible drawing.
        // A delayed callback cannot extend the deadline for joining a shot.
        let delayedUntil: number | undefined
        if (ahead > 1000 * HALF_FRAME) {
          const now = performance.now()
          const remaining = expectedDisplayTime - now
          if (remaining > 0 && remaining <= 1000 * HALF_FRAME && (now - wall) * video.playbackRate <= 42) delayedUntil = expectedDisplayTime
        }
        // A delayed presentation replaced before it was checked breaks
        // the sequence of matching drawings required to resume.
        if (disputed && presented?.delayedUntil !== undefined && presented.pts > disputed.pts + 0.0011) disputed.matches = 0
        if (presented && presented.expected <= wall + 1) proven = presented
        presented = Number.isFinite(mediaTime) ? { pts: mediaTime, wall, expected, delayedUntil } : undefined
        if (presented) match?.present(mediaTime)
        if (disputed && (!presented || mediaTime <= disputed.pts + 0.0011)) disputed.matches = 0
        observe()
      })
    } catch {
      canObserve = false
      presented = undefined
    }
  }
  // The video can already show the drawing after the one suggested by currentTime. Enter a
  // moving shot on a whole instant only when the video itself can confirm that exact drawing.
  const onSurface = (pts: number, picture: Queued, wall: number, estimated: number) => {
    if (typeof VideoFrame !== 'function') return false
    if (presented && presented.expected <= wall + 1 && presented.pts > pts + 0.0011 &&
      (wall - presented.wall) * video.playbackRate <= 42) return false
    let frame: VideoFrame | undefined
    try {
      frame = new VideoFrame(video)
      const time = frame.timestamp / 1e6, counts = time >= 0 && time < pts - 3 * HALF_FRAME
      // What the worker smeared before it knew cannot open the shot.
      if (counts && !compares) for (const p of queue) if (p.join.blurred) p.join.pts = null
      compares = counts
      if (Math.abs(time - pts) <= 0.0011) return true
      // Never overrule the previous or next drawing. A timestamp older than the preceding
      // drawing is unusable. Then require a fresh presentation AND the actual picture.
      if (!counts || picture.join.blurred || !presented || comparisons >= 8) return false
      const report = presented
      if (report.wall > wall + 1 || Math.abs(report.pts - pts) > 0.0011) return false
      // currentTime can be fixed for the whole refresh. Charge the time spent reading the
      // pixels to that clock, even if the element has not yet reported its next tick.
      // Reserve a millisecond at each end for clock rounding and the transfer.
      const current = () => {
        const now = Math.max(wall, performance.now())
        const rate = video.playbackRate / 1000
        return (now - report.expected) * rate <= HALF_FRAME &&
          Math.max(video.currentTime, estimated + (now - wall + 2) * rate) <= pts + HALF_FRAME
      }
      if (!current()) return false
      comparisons++
      return sameDrawing(video, picture.image) && current()
    } catch {
      return false
    } finally {
      frame?.close()
    }
  }
  // Where the uninterrupted pictures on screen end or, during a hold, the ones that follow it.
  const runEnd = () => {
    const next = canvas.hidden ? queue[0] : undefined
    const start = next ? next.notBefore : lastStart
    let through = next ? next.to : to
    for (const p of queue) {
      if (p.join.shot !== joined || p.notBefore !== start || p.from > through) break
      through = p.to
    }
    return through
  }
  // A tiny change in currentTime need not be the full delay of a drawing.
  // Only a due presentation and the video together can confirm its boundary.
  // An undefined result means playback reached a gap, a cut or a video hold.
  const copyBoundary = (raw: number, limit: number, wall: number, report?: Presentation) => {
    if (!report) return raw
    const wasWaiting = report.awaitingCopy
    report.awaitingCopy = false
    if (canvas.hidden || report.pts < raw) return raw
    if (report.checked !== undefined) return Math.max(raw, report.checked)
    let through = to, copy = sourceOnly
    for (const p of queue) {
      if (p.join.shot !== joined || p.notBefore !== lastStart || p.from > through || through > report.pts + 0.0011) break
      copy ||= !!p.sourceOnly
      if (Math.abs(through - report.pts) <= 0.0011) {
        // A remuxed boundary can be just beyond the identical clock and
        // compositor timestamps. The surface must still confirm the copy.
        if (!copy || !step || (report.pts === raw && through <= raw)) return raw
        // Only this uninterrupted run can wait. Recheck it on the next
        // refresh because the clock may have passed the copy in the meantime.
        if (report.delayedUntil !== undefined && wall + 1 < report.delayedUntil) {
          report.awaitingCopy = true
          return raw
        }
        const stale = wasWaiting && report.delayedUntil !== undefined &&
          (Math.max(wall, performance.now()) - report.delayedUntil) * video.playbackRate > 1000 * HALF_FRAME
        if (!stale && report.pts <= limit && surfaceIs(through)) report.checked = through
        else {
          report.conflict = through
          if (!stale) disputed = { pts: report.pts, matches: 0 }
        }
        return Math.max(raw, report.checked ?? raw)
      }
      through = p.to
    }
    return report.pts > raw && through <= report.pts + 0.0011 ? undefined : raw
  }
  const draw = (wall: number) => {
    cancelEntryCheck()
    request = undefined
    if (!worker || !playing() || mode === 'original') { afterCopy = undefined; hide(); return }
    const raw = video.currentTime
    const delta = raw - lastTime
    // Firefox can report one unchanged currentTime for two or three refreshes. Advance between readings
    // only after observing movement, by at most the last step and never farther than one source frame.
    if (lastTime !== raw) {
      step = delta > 0 && delta < 0.1 ? Math.min(delta, 1001 / 24000) : 0
      if (!step) afterCopy = undefined
      lastTime = raw
      changedAt = wall
      surfaceAdvanced = -Infinity
    }
    const elapsed = (wall - changedAt) / 1000 * video.playbackRate
    const limit = raw + Math.min(2 * HALF_FRAME, step + HALF_FRAME) + 0.0011
    const last = presented && presented.expected <= wall + 1 ? presented : undefined
    const current = last && (wall - last.wall) * video.playbackRate <= 42 ? last : undefined
    // The surface can trail alternate reports. Check distinct drawings at
    // their display time, since a report may arrive one refresh early.
    if (disputed && current && (current.delayedUntil ?? current.expected) <= wall + 1 && current.pts > disputed.pts + 0.0011) {
      disputed.pts = current.pts
      disputed.matches = current.pts <= limit && surfaceIs(current.pts) ? disputed.matches + 1 : 0
      if (disputed.matches === 8) disputed = undefined
    }
    // A delayed report that was fresh on arrival may confirm this one
    // boundary within half a frame of its expected display time.
    const boundary = copyBoundary(raw, limit, wall, presented?.awaitingCopy ? presented : current)
    const awaitingCopy = presented?.awaitingCopy
    const reached = boundary ?? raw
    // An old report cannot confirm a drawing. But the video only moves forward: while the clock
    // is behind that report, it still proves that the video has left this pan.
    const left = last ?? proven
    const shown = current ?? (left && raw < left.pts ? left : undefined)
    const over = !!shown && (canvas.hidden ? queue[0]?.join.shot === joined : !current) && runEnd() <= shown.pts + 0.0011
    const gap = boundary === undefined || over
    // A due but disputed report can retire the old drawing. It cannot
    // authorize a new one or repeated handoffs between nearby holds.
    const conflict = presented?.conflict !== undefined && raw < presented.conflict
    let time = awaitingCopy ? reached : Math.max(reached, presented?.conflict ?? raw, raw + Math.min(step, Math.max(0, elapsed)))
    // Protect only a source copy with a contiguous successor in this pan.
    // The clock can cross a whole slot between ticks. Do not rewind to the
    // previous drawing or hold the last picture across a cut.
    if (time > reached && !canvas.hidden) {
      const contiguous = (end: number, next?: Queued) => reached < end && end <= time &&
        next && next.join.shot === joined && next.notBefore === lastStart && next.from === end && next.holdEnd === end
      const waiting = (end: number) => !presented || wall < presented.expected - 1 || presented.pts < end - 0.0011
      if (sourceOnly && contiguous(to, queue[0])) {
        if (waiting(to)) time = reached
        // The compositor already left this drawing. Expose the video until
        // currentTime catches up, preserving only the queued continuation.
        else afterCopy = queue[0]
      } else for (let i = 0; i < queue.length; i++) {
        const p = queue[i]!
        if (p.join.shot !== joined || p.notBefore !== lastStart || p.to > time) break
        if (p.sourceOnly && contiguous(p.to, queue[i + 1]) && waiting(p.to)) {
          time = Math.max(reached, p.from)
          break
        }
      }
    }
    if (performance.now() - ticked >= 30) clock()
    // A delayed media clock can repeat while the video keeps presenting new
    // drawings. Advance only to a confirmed boundary in this uninterrupted pan.
    if (elapsed >= 2 * HALF_FRAME && step && !canvas.hidden && !sourceOnly && !gap && !conflict && !disputed &&
      !awaitingCopy && current && current.delayedUntil === undefined && current.wall >= changedAt &&
      current.pts > time && current.pts <= raw + elapsed + HALF_FRAME) {
      let through = to
      for (const p of queue) {
        if (p.join.shot !== joined || p.notBefore !== lastStart || p.sourceOnly || p.from > through) break
        if (Math.abs(p.from - current.pts) <= 0.0011) {
          if (surfaceIs(p.from) && (Math.max(wall, performance.now()) - current.expected) * video.playbackRate <= 42) {
            time = Math.max(p.from, p.at)
            surfaceAdvanced = current.expected
          }
          break
        }
        through = p.to
      }
    }
    if (elapsed > 0.08 && wall - changedAt > 80 && (wall - surfaceAdvanced) * video.playbackRate > 80) {
      afterCopy = undefined
      hide()
      wake()
      return
    }
    const entry = (p: Queued) => {
      // An intended hold ends on a known boundary. After an unexpected underrun
      // the source can be on another drawing, so match a whole picture again.
      const afterHold = (p.notBefore > lastStart && p.continuous) || p === afterCopy
      if (p.join.shot === joined && (!canvas.hidden || (afterHold && !p.sourceOnly))) return
      // The compositor can present the new drawing before currentTime reaches the cut.
      if (p.readyAtCut !== undefined && (!presented || presented.pts < p.readyAtCut - 0.0011)) return
      return compares && p.join.blurred ? null : p.join.pts
    }
    // Retire the previous drawing at a gap, but let the new one use its
    // normal entry check on this refresh before exposing the video.
    const passed = (end: number) => !awaitingCopy && shown && end <= shown.pts + 0.0011
    const overtaken = (p: Queued) => (gap || p.sourceOnly || (canvas.hidden && p === afterCopy)) && passed(p.to)
    while (queue.length && (entry(queue[0]!) === null || overtaken(queue[0]!) || queue[0]!.until <= time)) {
      const missed = queue.shift()!
      if (missed === afterCopy) {
        const following = queue[0]
        afterCopy = following && following.join.shot === joined && following.notBefore === lastStart &&
          following.from <= missed.to ? following : undefined
      }
      missed.image.close()
      totals.expired++
    }
    const next = queue[0]
    const due = (p: Queued) => {
      const pts = entry(p)
      if (reached < (p.holdEnd ?? p.notBefore)) {
        // The video can already show this drawing before the clock leaves
        // its predecessor. A hold inside this drawing can also be satisfied
        // by the identical unwarped picture. Never show a moved pose early.
        const report = presented
        if (!canvas.hidden || joined === p.join.shot || p.sourceOnly ||
          pts == null || pts <= p.notBefore || raw < pts - HALF_FRAME ||
          !step || disputed || !report || report.delayedUntil !== undefined ||
          Math.abs(report.pts - pts) > 0.0011) return false
        const same = p.join.unmoved && p.holdEnd === p.from && pts < p.from && p.from <= pts + HALF_FRAME
        if (!same && (!p.continuous || pts !== p.holdEnd)) return false
        const now = Math.max(wall, performance.now())
        if ((now - report.wall) * video.playbackRate > 42) return false
        // A callback can announce this drawing one refresh early. By the next
        // refresh the video surface may already contain its successor.
        if (now + 1 < report.expected) {
          entryCheck = setTimeout(() => {
            entryCheck = undefined
            const at = performance.now()
            if (presented !== report || queue[0] !== p || at + 1 < report.expected ||
              (at - report.expected) * video.playbackRate > 1000 * HALF_FRAME) return
            if (request !== undefined) cancelAnimationFrame(request)
            draw(at)
          }, Math.ceil(report.expected - now))
          return false
        }
        return surfaceIs(pts) && (Math.max(wall, performance.now()) - report.expected) * video.playbackRate <= 1000 * HALF_FRAME
      }
      if (pts != null) {
        if (comparing !== p.join.shot) {
          comparing = p.join.shot
          comparisons = 0
        }
        return raw >= pts - HALF_FRAME && onSurface(pts, p, wall, time)
      }
      // The clock is read a few ms late, and in some browsers it moves in steps. Below 60 a second it shows when a picture
      // stays a refresh less than its neighbours. So once one had its full time the next may be a little early, else a
      // little late, but never past the end of either.
      const loose = (p.pictureRate ?? 60) < 60 && time < until && p.to < p.until ? 0.005 : 0
      const stayed = (wall - shownAt) / 1000 * video.playbackRate
      return p.at <= time + (stayed > p.at - lastAt - 0.002 ? loose : -loose)
    }
    const ready = (p: Queued) => {
      if (p.join.shot === joined) return !canvas.hidden || bufferedRun(queue, time, video.playbackRate, !!disputed)
      if (p.readyAtCut !== undefined || p.continuous) return true
      // A late first picture can match the video just as the queue runs dry.
      // Wait for a cycle or the rest of a short tail before switching surfaces.
      // A shot the worker stopped converting (a refused display read) is no longer a plan, but its decision
      // still bounds the run: its pictures already sent must not flash in without one.
      const covers = (s: { start: number, end: number }) => s.start <= p.from && p.from < s.end
      const shot = plans.find(covers) ?? decisions.find(covers)
      const rate = video.playbackRate
      const halfOutput = 1001 / (2000 * (p.pictureRate ?? 60))
      const start = Math.max(p.from, time - halfOutput * Math.min(1, rate))
      // Never enter during a copy without evidence of continuous coverage.
      return shot ? bufferedRun(queue, start, rate, false, shot.end) : reached >= (p.holdEnd ?? p.notBefore)
    }
    if (next && !conflict && raw >= next.notBefore && ready(next) && due(next)) {
      const pic = queue.shift()!
      try {
        if (canvas.width !== pic.image.width) canvas.width = pic.image.width
        if (canvas.height !== pic.image.height) canvas.height = pic.image.height
        context!.transferFromImageBitmap(pic.image)
      } catch {
        pic.image.close()
        totals.discarded++
        fallback('The browser could not display a Cadence frame.')
        return
      }
      totals.shown++
      effectivePictureRate = pic.pictureRate ?? 60
      afterCopy = undefined
      const entering = joined !== pic.join.shot
      if (entering) disputed = undefined
      joined = pic.join.shot
      lastStart = pic.notBefore
      lastAt = pic.at
      shownAt = wall
      // A picture can be due before its own part of the drawing begins. Do not switch back to the
      // original between those ticks.
      from = Math.max(pic.notBefore, Math.min(raw, pic.from))
      to = pic.to
      until = pic.until
      sourceOnly = !!pic.sourceOnly
      if (canvas.hidden) canvas.hidden = false
      if (entering) clock()
    } else if (time < from || time >= until || ((gap || sourceOnly) && passed(to))) hide()
    if (worker) request = requestAnimationFrame(draw)
  }
  const wake = () => {
    observe()
    if (worker && mode !== 'original' && request === undefined && playing()) request = requestAnimationFrame(draw)
  }
  const reviseSelection = () => {
    revision++
    plans = EMPTY
    decisions = EMPTY
    flush()
    clock()
    wake()
  }
  // Invalid values throw even after destroy(). Valid ones are then ignored.
  const setMode = (value: CadenceMode) => {
    const next = checkedMode(value)
    if (closed || sameMode(mode, next)) return
    mode = next
    reviseSelection()
  }
  const setLongShots = (value: boolean) => {
    const next = checkedLongShots(value)
    if (closed || longShots === next) return
    longShots = next
    reviseSelection()
  }
  const setBufferMs = (ms: number) => {
    const next = checkedBuffer(ms)
    if (closed || bufferMs === next) return
    bufferMs = next
    // Accept transfers already in flight under the old limit until the next flush.
    maxPictures = Math.max(maxPictures, capacity(bufferMs))
    clock()
  }
  const setPictureRate = (rate: CadencePictureRate) => {
    const next = checkedPictureRate(rate)
    if (closed || next === pictureRate) return
    pictureRate = next
    maxPictures = Math.max(maxPictures, capacity(bufferMs))
    send({ type: 'picture-rate', pictureRate })
  }
  const setMotionBlur = (value: CadenceMotionBlur) => {
    const next = checkedBlur(value)
    if (closed || motionBlur === next) return
    motionBlur = next
    clock()
  }
  const protect = () => {
    if (protectedStream) return
    protectedStream = true
    init = undefined
    fallback('Protected video stays with the media player.')
  }
  const changed = (event: Event) => {
    if (event.type === 'encrypted' || video.mediaKeys) return protect()
    if (event.type === 'timeupdate') {
      if (worker && mode === 'original') clock()
      return
    }
    if (event.type === 'error' || event.type === 'emptied') {
      init = undefined
      stalled = false
      stop()
      return
    }
    if (event.type === 'waiting') stalled = true
    if (event.type === 'playing' || event.type === 'canplay' || event.type === 'seeked') stalled = false
    if (!worker) return
    if (!playing() || event.type === 'seeking' || event.type === 'seeked' || event.type === 'ratechange') flush()
    clock()
    wake()
  }
  const events = ['playing', 'canplay', 'pause', 'ended', 'waiting', 'seeking', 'seeked', 'emptied', 'error',
    'ratechange', 'enterpictureinpicture', 'leavepictureinpicture', 'encrypted', 'timeupdate']
  for (const name of events) video.addEventListener(name, changed)
  doc.addEventListener('visibilitychange', changed)
  const start = (pts: number, startTime: number, tail?: BufferedEnd) => {
    const previous = tail && finishedAt === pts && startTime < tail.from && tail.from < tail.to ? worker : undefined
    if (previous) worker = undefined
    stop()
    offset = pts
    if (previous && tail) retained = takeEnd(previous, tail, () => MAX_PENDING - pending, (samples, bytes) => {
      pending += bytes
      finishedAt = pts
      send({ type: 'restore-end', samples }, [...new Set(samples.map((x) => x.data.buffer))])
    })
    if (!init) return
    if (!navigator.gpu) return fallback('WebGPU is unavailable in this browser.')
    if (!decoderUrl && typeof VideoDecoder !== 'function') {
      return fallback('WebCodecs video decoding is unavailable. This browser needs the optional decoder.')
    }
    if (typeof OffscreenCanvas !== 'function' || typeof Worker !== 'function') {
      return fallback('This browser cannot render video on a worker canvas.')
    }
    context ??= canvas.getContext('bitmaprenderer')
    if (!context) return fallback('The browser cannot display transferred pictures.')
    const w = new Worker(workerUrl, { type: 'module', name: 'Cadence' })
    worker = w
    totals.runs++
    let answered = false
    let parent: number | undefined, approved = false
    w.onerror = () => {
      if (worker !== w) return
      // A response of any kind proves the module started. Only a silent
      // failure can use the single script retry for this movie run.
      const retry = !answered && !retriedLoad && finishedAt === undefined
      if (retry) retriedLoad = true
      fallback('The Cadence worker could not run.', retry)
    }
    w.onmessageerror = () => { if (worker === w) fallback('The browser could not transfer a picture.') }
    w.onmessage = (event: MessageEvent<Output>) => {
      answered = true
      const m = event.data
      if (m.type === 'picture') {
        if (worker !== w || m.epoch !== epoch) { m.image.close(); return }
        totals.received++
        if (!m.join || m.until === undefined) {
          m.image.close()
          totals.discarded++
          fallback('Load the Cadence worker from the same build as the library.')
          return
        }
        const time = video.currentTime
        // After a seek an already checked shot can still supply its original, faster grid.
        const actual = m.pictureRate ?? 60
        if (actual > pictureRate) maxPictures = Math.max(maxPictures, slots(bufferMs, actual))
        if (queue.length >= maxPictures || m.until <= time) {
          m.image.close()
          totals.expired++
          return
        }
        // The display device, the first draw or the message itself can be late even
        // when analysis finished early. Only a picture already here can make the cut.
        const pic: Queued = m
        if (m.join.cut !== undefined && time <= m.join.cut) pic.readyAtCut = m.join.cut
        // A buffered recheck can approve a shot after the next one has started
        // arriving. Pictures within each shot still arrive in order.
        let at = queue.length
        while (at && queue[at - 1]!.join.shot > m.join.shot) at--
        // A coarse clock can pass over the first interval after a hold. Remember
        // that it reached the queue only while the following intervals overlap.
        const prev = queue[at - 1]
        pic.continuous = m.from === m.notBefore || !!(prev?.continuous && prev.join.shot === m.join.shot &&
          prev.notBefore === m.notBefore && prev.to >= m.from)
        if (at === queue.length) queue.push(pic)
        else queue.splice(at, 0, pic)
        wake()
        return
      }
      if (worker !== w || m.type === 'saved-end' || m.type === 'diagnostic-stage' || m.type === 'diagnostic-submit') return
      if (m.type === 'plans') {
        if (m.revision === revision) {
          plans = Object.freeze(m.plans.map((p) => Object.freeze({ ...p, heldOutputs: Object.freeze(p.heldOutputs) })))
          decisions = Object.freeze(m.decisions.map((d) => Object.freeze(d)))
        }
        return
      }
      if (m.type === 'swatch') {
        if (!colour && canObserve) {
          match ??= matchVideo(video, (c) => { colour = c; clock() }, (time) => probeSurface(video, w, time), m.matrix)
          const waiting = match.waiting()
          match.add(m)
          if (!waiting && match.waiting()) clock()
          observe()
        }
        return
      }
      if (m.type === 'surface') { match?.surface(m.time, m.grid); return }
      if (m.type === 'origin') { zero = m.time; return }
      if (m.type === 'received') { pending -= m.bytes; return }
      // The card can be full for a moment, or gone while its driver starts again.
      if (m.type === 'original') { fallback(m.reason, !('final' in m)); return }
      if (m.type === 'shot') {
        // Earlier sections can leave the buffer before the first report.
        if (!m.piece || m.piece.shotStart !== parent) { totals.shots++; approved = false }
        parent = m.piece?.shotStart
        if (m.piece) totals.pieces++
        if (m.converted && !approved) { totals.approved++; approved = true }
        totals.held += m.held
      }
      say(m)
    }
    send({
      type: 'start', init, pts, from: startTime, ...(zero !== undefined && { zero }), ...(pictureRate !== 60 && { pictureRate }),
      ...(decoderUrl && { decoderUrl: new URL(decoderUrl, doc.baseURI).href }),
    })
    clock()
    wake()
  }
  const onOutput = (o: PlaybackOutput) => {
    if (closed || protectedStream) return
    if (video.mediaKeys) return protect()
    try {
      // A worker that joins a run on the way begins at the next keyframe, as after a seek.
      if (o.type === 'fragment' && performance.now() >= restartAt) start(offset, video.currentTime)
      if (o.type === 'init') {
        stop()
        init = undefined
        zero = undefined
        colour = undefined
        if (o.data.byteLength > MAX_PENDING) return fallback('The video header is too large.')
        init = o.data.slice(0)
      } else if (o.type === 'run') {
        restartAfter = RESTART
        retriedLoad = false
        start(o.pts, o.from, o.bufferedEnd)
      } else if (worker && o.type === 'buffered-end') retained?.confirm(o)
      else if (worker && o.type === 'fragment') {
        if (o.data.byteLength + pending > MAX_PENDING) return fallback('Analysis could not keep up with incoming video.')
        if (retained && o.data.byteLength + pending + retained.bytes() > MAX_PENDING) retained.cancel()
        const data = o.data.slice(0)
        pending += data.byteLength
        totals.bytes += data.byteLength
        totals.fragments++
        send({ type: 'fragment', data }, [data])
      } else if (!worker && o.type === 'end') restartAt = Infinity
      else if (worker && o.type === 'end' && finishedAt === undefined) {
        retained?.cancel()
        retained = undefined
        finishedAt = offset
        send({ type: 'end' })
      }
    } catch (e) {
      fallback(e instanceof Error ? e.message : 'The stream could not be processed.')
    }
  }
  const destroy = () => {
    if (closed) return
    closed = true
    stop()
    init = undefined
    for (const name of events) video.removeEventListener(name, changed)
    doc.removeEventListener('visibilitychange', changed)
    try { context?.transferFromImageBitmap(null) } catch { /* The canvas may have lost its context. */ }
  }
  const stats = () => ({ ...totals, mode, longShots, bufferMs, pictureRate, effectivePictureRate, motionBlur, displayColour: colour, queued: queue.length, visible: !canvas.hidden })
  return { onOutput, setMode, setLongShots, setBufferMs, setPictureRate, setMotionBlur, plans: () => plans, decisions: () => decisions, stats, destroy }
}
