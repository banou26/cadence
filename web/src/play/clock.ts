import type { FromOut } from './out.ts'
import type { Heard } from './speaker.ts'

/** The player's clock (play1): the one object the player asks for "now", in ms of media time (0 at the range's first
 * frame): the page's monotonic clock (`monotonic`, performance.now of the worker), or the sound's (`soundClock`) with
 * the same five calls: `now` the media time of the sample being heard, `run` and `hold` the sound resumed and stopped,
 * `set` the sound moved to a time, `running` whether it plays. Nothing else in the player reads a time to decide what
 * is shown. */
export type Clock = {
  now: () => number
  running: () => boolean
  run: () => void
  hold: () => void
  set: (ms: number) => void
}

/** A clock on a monotonic wall clock (`wall`, ms): media time runs with it while running, stands while held. */
export const monotonic = (wall: () => number = () => performance.now()): Clock => {
  let anchor = 0, since = 0, on = false
  const now = () => (on ? anchor + (wall() - since) : anchor)
  return {
    now,
    running: () => on,
    run: () => {
      if (on) return
      since = wall()
      on = true
    },
    hold: () => {
      if (!on) return
      anchor = now()
      on = false
    },
    set: (ms) => {
      anchor = ms
      since = wall()
    },
  }
}

/** What the sound's clock drives and hears (src/play/sound.ts soundOut): a seek gives the epoch whose messages count. */
export type Sound = {
  seek: (at: number) => number
  play: () => void
  stop: () => void
  listen: (l: (m: FromOut) => void) => void
}

/** The sound's clock (sound1): `now` is the media time of the sample the viewer hears. The output (src/play/out.ts)
 * says at which context frame a playing span begins and with which sample, and where it ends; the page says which
 * context time is heard at which moment (`heard`: getOutputTimestamp, src/play/speaker.ts). Between the two, the
 * sample heard now is the span's first plus the frames heard since it began, up to its end: the clock stands still
 * until a span's first sample is heard (after a start, a resume, a seek or an underrun) and again from its end on, and
 * never runs back (monotonic within a seek). `hold` stops the sound and the clock runs on to where the sound really
 * stops (a fade of 5 ms after the latency of the output), `running` true until then; `run` plays from the very sample
 * it stopped at. Without a sound attached, or while the page hears nothing (`heard(undefined)`: no context, or one
 * not running), it is the page's clock (`monotonic`'s rules), on from where the sound's clock stood; so it is from the
 * moment the track's last sample is heard (the output's `ended`) until a seek. `wall` is the clock `heard` is stamped
 * by, in ms. */
export const soundClock = (o: { rate: number, baseMs?: number, wall?: () => number }) => {
  const wall = o.wall ?? (() => performance.timeOrigin + performance.now())
  const base = o.baseMs ?? 0
  const msOf = (sample: number) => (sample * 1000) / o.rate - base
  const sampleOf = (ms: number) => Math.round(((ms + base) * o.rate) / 1000)
  let sound: Sound | undefined
  let map: Heard | undefined
  let want = false, last = 0, epoch = -1
  // the sound's track has ended (its last sample played, or a seek past it): the clock goes on as the page's from
  // the moment that sample is heard, until a seek asks for the sound again (a track's sound may end before its
  // picture: the reference episode's by a second)
  let over = false
  // the page's clock (while no sound is heard)
  let anchor = 0, since = 0
  let span: { frame: number, sample: number, end?: number, endSample?: number } | undefined
  const stats = { switches: 0, spans: 0, underruns: 0, ended: 0 }
  // the last calls and messages, with the page's time: what a run that went wrong did
  const events: (string | number)[][] = []
  const note = (...e: (string | number)[]) => {
    events.push([Math.round(wall() % 1e7), ...e])
    if (events.length > 40) events.shift()
  }
  const hearing = () => !!(sound && map)
  const live = () => hearing() && !over
  const frameHeard = () => (map!.ctx + (wall() - map!.at) / 1000) * o.rate
  const value = () => {
    if (!live()) return want ? anchor + (wall() - since) : anchor
    // before a span's first frame is heard this is less than where the clock stands: `now` keeps it standing
    return span ? msOf(span.sample + Math.min(frameHeard(), span.end ?? Infinity) - span.frame) : last
  }
  const now = () => (last = Math.max(last, value()))
  // the page's clock's time, taken before the sound is heard, is where the sound starts
  const toSound = (at: number) => {
    stats.switches++
    last = at
    span = undefined
    epoch = sound!.seek(sampleOf(at))
    if (want) sound!.play()
  }
  const toWall = () => {
    anchor = now()
    since = wall()
    stats.switches++
  }
  return {
    now,
    running: () => want || (live() && !!span && (span.end === undefined || frameHeard() < span.end)),
    run: () => {
      note('run', want ? 1 : 0, Math.round(now()))
      if (want) return
      want = true
      if (live()) sound!.play()
      else since = wall()
    },
    hold: () => {
      note('hold', want ? 1 : 0, Math.round(now()))
      if (!want) return
      if (live()) sound!.stop()
      else anchor = now()
      want = false
    },
    set: (ms: number) => {
      last = ms
      if (hearing()) {
        over = false
        span = undefined
        epoch = sound!.seek(sampleOf(ms))
      } else {
        anchor = ms
        since = wall()
      }
    },
    /** the sound this clock follows, once the page has an output for it */
    attach: (s: Sound) => {
      const at = now()
      sound = s
      over = false
      s.listen((m) => {
        if (m.type !== 'status') note(m.type, m.epoch, epoch, m.frame, m.sample, map ? Math.round(frameHeard()) : -1)
        if (m.epoch !== epoch) return
        if (m.type === 'start') { span = { frame: m.frame, sample: m.sample }; stats.spans++ }
        else if (m.type === 'ended' && map) {
          // the page's clock from the end's sample, at the moment its frame is heard
          over = true
          anchor = msOf(m.sample)
          since = map.at + (m.frame / o.rate - map.ctx) * 1000
          stats.ended++
        }
        else if (m.type === 'stop' && span) {
          span.end = m.frame
          span.endSample = m.sample
          if (m.underrun) stats.underruns++
        }
      })
      if (live()) toSound(at)
    },
    /** the context's time heard at a moment (the page's), or undefined while it is not running */
    heard: (h: Heard | undefined) => {
      const was = live(), at = now()
      if (was && !h) toWall()
      map = h
      if (!was && live()) toSound(at)
    },
    sounding: live,
    stats: () => ({ ...stats, sounding: live(), span: span && { ...span }, events: [...events] }),
  }
}
export type SoundClock = ReturnType<typeof soundClock>
