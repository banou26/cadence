/** The rules of a weak device (analysis1 spec 5, rules 1 to 3; rule 4, a record given with the video, is the page's):
 * the analyst times itself with what the engine already measures and ends itself, early, where it cannot help, so that
 * a computer with weak graphics plays the original and nothing more. Nothing reads adapter.info. Pure. */

/** Media ms of play a window of the speed and the lateness rules spans. */
export const WINDOW = 30_000
/** Frames analysed over frames played under which, over two windows in a row, the analyst ends. */
export const SLOWEST = 0.5
/** (rule1, 2026-12-08) The lead (media ms from the play head to the first frame not analysed ahead of it) at or over
 * which a window under SLOWEST does not count toward rule 2's end: two windows of play. A slow analysis this far ahead
 * still converts every shot it has in hand. Its lead falls by at most a window's play a window, so the first window
 * that ends under the bound ends a window or more ahead, and the next one ends before the play head catches it: if both
 * are slow, rule 2 ends it as before, no later than it is caught. Measured on the whole episode (RTX 5090, the tab's
 * own linking on), rule 2 ended an analysis 319 s ahead (and one 187 s ahead) in the dense last third, and that third
 * played with no analysis at all; a weak device's lead is near nothing from its first window, so it ends as before. */
export const FAR_AHEAD = 2 * WINDOW

export type Weak = {
  /** why the analyst ended for the session, once it has */
  ended?: string
  /** the window being counted: media ms played in it, frames analysed in it, and the player's late and dropped outputs
   * at its start */
  played: number
  frames: number
  late: number
  /** windows still to sit out (rule 3) */
  pause: number
  /** whether the analyst has a shot in hand now, and whether it had one at any time in the window: a window it spent
   * with nothing left to analyse tells nothing of its speed */
  busy: boolean
  worked: boolean
  /** the speeds of the windows ended, the last last */
  speeds: number[]
  /** the speeds of the last windows counted in a row under SLOWEST with the lead under FAR_AHEAD (rule 2 ends at two):
   * a window at or over SLOWEST, or one that ended FAR_AHEAD or more ahead, empties it */
  slow: number[]
  /** ms of the window the analyst was held by the player (src/analyse/yield.ts) */
  held: number
}

export const weakOf = (late = 0): Weak => ({ played: 0, frames: 0, late, pause: 0, busy: false, worked: false, speeds: [], slow: [], held: 0 })

/** The analyst was held `ms` by the player. A window held for half its play or more counts no speed (ahead2): the
 * player, loaded by others, holds it, and that says nothing of what this device can do; rule 2 would end it for the
 * session after a load of a minute. */
export const heldFor = (w: Weak, ms: number): Weak => ({ ...w, held: w.held + ms })

/** The analyst took a shot in hand (true) or has none left to analyse (false). */
export const busy = (w: Weak, b: boolean): Weak => ({ ...w, busy: b, worked: w.worked || b })

/** Rule 1: the seeds' cost on the GPU's own clock, ms a source frame of the first shot that reaches them, over a
 * frame's time: the analyst cannot keep up whatever else is true. */
export const seedsCost = (w: Weak, gpuMs: number, frames: number, frameMs: number): Weak =>
  (!w.ended && frames > 0 && gpuMs / frames > frameMs ? { ...w, ended: `the seeds cost ${(gpuMs / frames).toFixed(1)} ms a frame on the GPU's clock, a frame lasts ${frameMs.toFixed(1)}` } : w)

/** Frames the analyst finished (a shot's, when its entry is posted). */
export const finished = (w: Weak, frames: number): Weak => ({ ...w, frames: w.frames + frames })

/** Rule 3 as the specification words it (ahead2): the player counts late or dropped outputs (`late`, in all) in a
 * window in which the analyst worked (had a shot in hand at any time in it, finished or not): the analyst pauses for
 * the rest of this window and the next. Told by the player itself the moment its count grows, the pause holds the
 * analyst at its next read (src/analyse/yield.ts), inside a shot. */
export const lateNow = (w: Weak, late: number): Weak => (!w.ended && !w.pause && late > w.late && (w.worked || w.busy) ? { ...w, pause: 2 } : w)

/** The play head moved `ms` of media time while the film played, and the player has counted `late` late or dropped
 * outputs in all; `lead`: the analysis's lead now, media ms (Infinity: nothing left to analyse ahead). Rule 3
 * (`lateNow`). Rule 2: at a window's end its speed (frames finished over frames played) is kept; under SLOWEST twice in
 * a row with the lead under FAR_AHEAD at both ends, the analyst ends. A window sat out, or one with nothing to
 * analyse, counts no speed and breaks no row; a slow window that ended FAR_AHEAD or more ahead breaks the row (rule1:
 * else it and the first slow window under the bound made a pair, and an analysis a window ahead ended at once). */
export const played = (w: Weak, ms: number, late: number, frameMs: number, lead = 0): Weak => {
  if (w.ended) return w
  const x = lateNow({ ...w, played: w.played + ms }, late)
  if (x.played < WINDOW) return x
  const counted = !x.pause && x.worked && x.held < x.played / 2
  const speed = counted ? x.frames / (x.played / frameMs) : undefined
  const speeds = speed === undefined ? x.speeds : [...x.speeds, speed]
  const slow = speed === undefined ? x.slow : speed < SLOWEST && lead < FAR_AHEAD ? [...x.slow, speed].slice(-2) : []
  const ended = speed !== undefined && slow.length === 2 ? `its speed was ${slow.map((s) => s.toFixed(2)).join(' and ')} of play over two windows` : undefined
  return { ...x, played: 0, frames: 0, late, pause: Math.max(0, x.pause - 1), worked: x.busy, speeds, slow, held: 0, ...(ended && { ended }) }
}

/** Whether the analyst may work now. Rule 3's pause holds it only while the film plays (band1): a paused film has no
 * output to make late, and the analyst goes on while the film is paused (analysis1 spec 4.4); its windows are of play,
 * so with the film paused after a late start the pause lasted the whole session's pauses (190 s of a seek test). */
export const may = (w: Weak, playing = true) => !w.ended && (w.pause === 0 || !playing)
/** (wire3, the review of 7af19b1, B5) Why the analyst ended, as it tells the page: the speed rule with the tab's own
 * analysis on (the page's `?shadow=1` as well as a measure's `every`) is that analysis's time, said so (src/play/say.ts
 * `endedLine`); the seeds' cost is the card's. */
export const endedWith = (why: string, shadow: boolean) => (shadow && !why.startsWith('the seeds cost') ? `${why}, the tab's own analysis on` : why)
