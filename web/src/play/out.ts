/** The sound's output (sound1): what the AudioWorklet (src/play/worklet.ts) does at each render quantum, as plain
 * functions so that node tests run it. The worker posts the decoded chunks and the controls over a MessagePort; the
 * output plays the samples from `read` on, in order, one a frame, and says on the port where it is.
 *
 * - `play` starts the output at `read` once `start` samples lie ahead of it, faded in over `fade` samples; `stop`
 *   fades it out over `fade` samples and leaves `read` after them: a `play` after resumes at that very sample.
 * - When fewer than a quantum and a fade lie ahead while playing, it fades out there (an underrun, counted, unless the
 *   track ends there) and starts again, faded in at the same sample, once `start` samples (or the rest of the track)
 *   lie ahead; a gap in the samples is passed over to the chunk after it.
 * - `flush` (a seek) drops every chunk and sets `read` to its sample, after the fade out a playing output takes
 *   first: messages after a flush wait until then. Chunks of an older epoch are dropped.
 * - It posts `start` (the frame a playing span begins at and its sample) and `stop` (the frame it ends at and the
 *   sample after its last) as they happen, `ended` once a playing output is at the track's end (it played the last
 *   sample, or a seek put it past it), and `status` (where it reads, where the samples ahead end) every
 *   `every` quanta. A frame is the context's: currentFrame at a quantum's start plus the sample's place in it.
 */

export type ToOut =
  | { type: 'data', epoch: number, at: number, planes: Float32Array[] }
  | { type: 'play' } | { type: 'stop' }
  | { type: 'flush', epoch: number, at: number }
  /** the track's last sample ends at `at`: reaching it is the end, not an underrun */
  | { type: 'end', epoch: number, at: number }

export type FromOut =
  | { type: 'start', epoch: number, frame: number, sample: number }
  | { type: 'stop', epoch: number, frame: number, sample: number, underrun: boolean }
  | { type: 'status', epoch: number, frame: number, read: number, ahead: number, underruns: number, playing: boolean }
  /** the track's last sample was played (or a seek landed past it) at `frame`: nothing more comes in this epoch */
  | { type: 'ended', epoch: number, frame: number, sample: number }

export type Out = {
  epoch: number
  chunks: { at: number, planes: Float32Array[] }[]
  read: number
  want: boolean
  /** silent, fading in (`ramp` samples done), on, fading out */
  mode: 'silent' | 'in' | 'on' | 'out'
  ramp: number
  end: number
  /** the track's end said in this epoch */
  ended: boolean
  queue: ToOut[]
  underruns: number
  quanta: number
  fade: number
  start: number
  every: number
}

export const outOf = (rate: number): Out => ({
  epoch: 0, chunks: [], read: 0, want: false, mode: 'silent', ramp: 0, end: Infinity, ended: false, queue: [], underruns: 0, quanta: 0,
  fade: Math.round(rate * 0.005), start: Math.round(rate * 0.2), every: 8,
})

/** The samples ahead of `read` without a gap. */
export const ahead = (o: Out) => {
  let at = o.read
  for (const c of o.chunks) {
    if (c.at > at) break
    at = Math.max(at, c.at + c.planes[0]!.length)
  }
  return at - o.read
}

const apply = (o: Out, m: ToOut) => {
  if (m.type === 'data') {
    if (m.epoch !== o.epoch || m.at + m.planes[0]!.length <= o.read) return
    let i = o.chunks.length
    while (i > 0 && o.chunks[i - 1]!.at > m.at) i--
    o.chunks.splice(i, 0, { at: m.at, planes: m.planes })
  } else if (m.type === 'play') o.want = true
  else if (m.type === 'stop') o.want = false
  else if (m.type === 'end') { if (m.epoch === o.epoch) o.end = m.at }
  else { o.epoch = m.epoch; o.chunks = []; o.read = m.at; o.end = Infinity; o.ended = false }
}

// a raised cosine from 0 to 1 over the fade
const shape = (x: number) => 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, Math.max(0, x)))

/** One render quantum into `out` (one array a channel, all of one length), the quantum starting at context frame
 * `frame`; what it has to say goes to `post`. */
export const render = (o: Out, out: Float32Array[], frame: number, post: (m: FromOut) => void) => {
  while (o.queue.length) {
    const m = o.queue[0]!
    // the playing output fades out first, then the flush is taken
    if (m.type === 'flush' && o.mode !== 'silent') break
    o.queue.shift()
    apply(o, m)
  }
  const pendingFlush = o.queue[0]?.type === 'flush'
  const n = out[0]!.length
  for (const ch of out) ch.fill(0)
  // where in this quantum the output fell silent (its stop's frame)
  let silentFrom = 0
  if (o.mode === 'silent' && o.want && !pendingFlush) {
    // a gap in the samples (a jump in the stream) is passed over: the output starts again at the chunk after it
    const e = o.read + ahead(o)
    const after = o.chunks.find((c) => c.at > e)
    if (after && e - o.read < o.start) o.read = after.at
  }
  if (o.mode === 'silent' && o.want && !pendingFlush && o.read < o.end && ahead(o) >= Math.min(o.start, o.end - o.read)) {
    o.mode = 'in'
    o.ramp = 0
    post({ type: 'start', epoch: o.epoch, frame, sample: o.read })
  }
  if (o.mode !== 'silent') {
    const left = ahead(o)
    if (o.mode !== 'out' && (!o.want || pendingFlush || (left < n + o.fade && o.read + left < o.end))) {
      // a fade in cut short turns into a fade out from the gain it reached
      o.ramp = o.mode === 'in' ? o.fade - o.ramp : 0
      o.mode = 'out'
    }
    // drop the chunks behind
    while (o.chunks.length && o.chunks[0]!.at + o.chunks[0]!.planes[0]!.length <= o.read) o.chunks.shift()
    let i = 0, k = 0
    for (; i < n; i++) {
      while (k < o.chunks.length && o.chunks[k]!.at + o.chunks[k]!.planes[0]!.length <= o.read) k++
      const c = o.chunks[k]
      if (!c || c.at > o.read) break
      const g = o.mode === 'in' ? shape(o.ramp / o.fade) : o.mode === 'out' ? shape(1 - o.ramp / o.fade) : 1
      for (let ch = 0; ch < out.length; ch++) out[ch]![i] = (c.planes[ch] ?? c.planes[0]!)[o.read - c.at]! * g
      o.read++
      if (o.mode === 'in' || o.mode === 'out') {
        o.ramp++
        if (o.ramp >= o.fade) {
          if (o.mode === 'in') o.mode = 'on'
          else { i++; break }
        }
      }
    }
    if (o.mode === 'out' && o.ramp >= o.fade || i < n) {
      const underrun = o.want && !pendingFlush && o.read < o.end
      if (underrun) o.underruns++
      o.mode = 'silent'
      silentFrom = i
      post({ type: 'stop', epoch: o.epoch, frame: frame + i, sample: o.read, underrun })
    }
  }
  if (o.mode === 'silent' && o.want && !pendingFlush && !o.ended && o.read >= o.end) {
    o.ended = true
    post({ type: 'ended', epoch: o.epoch, frame: frame + silentFrom, sample: o.read })
  }
  if (++o.quanta % o.every === 0) post({ type: 'status', epoch: o.epoch, frame, read: o.read, ahead: ahead(o), underruns: o.underruns, playing: o.mode !== 'silent' })
}
