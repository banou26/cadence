/** What the analyst reads next, and when it gives up (analysis1 spec 4.3, 5 and 6.3, with the owner's decision of
 * 2026-11-30: the analysis starts when the file is opened and goes on while the page is paused). Pure: plain data and
 * functions; the analyst (src/analyse/analyst.ts) does what this says and tells it what came of it.
 *
 * The analyst works a shot at a time in the file's order from where it stands. A shot whose first output is due within
 * BOUND of the play head while the film plays is LOST for now: the player decides a shot when its producer reaches
 * it, up to a second ahead of the play head, and an entry after that changes nothing. A lost shot is passed: read
 * through when the next shot worth analysing starts within NEAR frames (reading on in order costs less than a seek),
 * else the analyst seeks to it. An analyst slower than play over its last window JUMPS instead: to the first shot due
 * JUMP after the play head (the specification's jump rule), since reading on behind a play head it cannot catch would
 * convert nothing. With every shot ahead of the play head analysed, the analyst goes back to the first shot not
 * analysed (a seek back, or a second viewing, then converts it). */

export type Tune = {
  /** ms before its first output is due within which a shot's entry can no longer be taken (the player's lead: 60
   * outputs, a second; and its reads ahead) */
  bound: number
  /** frames a lost stretch may span and still be read through rather than seeked over */
  near: number
  /** the jump rule, for an analyst slower than play: when the next shot is due within `soon` ms, to the first shot due
   * `jump` ms after the play head (0: never) */
  soon: number
  jump: number
  /** the speed (frames analysed over frames played, last window) under which the analyst jumps */
  slow: number
}

export const TUNE: Tune = { bound: 1500, near: 48, soon: 3000, jump: 20_000, slow: 1 }

/** The cut list as the analyst needs it: each shot's frames and the media time (ms) its first output is due. */
export type Plan = { shots: { a: number, b: number, due: number }[] }

/** Where the play head is: media ms, and whether the film plays. */
export type Head = { ms: number, playing: boolean }

/** What to read next: shot `shot`, read from frame `from` (its own first frame, or earlier: the frames between are read
 * through and dropped), and whether that is a seek (not where the decoder stands). */
export type Step = { shot: number, from: number, seek: boolean }

const lost = (t: Tune, s: Plan['shots'][number], head: Head) => head.playing && s.due - head.ms < t.bound

/** The next shot to analyse, or none (every shot is). `done[i]`: shot i analysed; `at`: the frame the decoder reads
 * next in order (-1: none yet); `speed`: frames analysed over frames played in the last window, when one ended. */
export const nextStep = (plan: Plan, done: boolean[], at: number, head: Head, speed?: number, t: Tune = TUNE): Step | undefined => {
  const { shots } = plan
  const usable = (i: number) => !done[i] && !lost(t, shots[i]!, head)
  // the first shot whose first output is not yet due: those before it have begun playing
  let i = shots.findIndex((s) => s.due >= head.ms)
  if (i < 0) i = shots.length
  while (i < shots.length && !usable(i)) i++
  if (i < shots.length && t.jump > 0 && head.playing && speed !== undefined && speed < t.slow && shots[i]!.due - head.ms < t.soon) {
    let j = i
    while (j < shots.length && (done[j] || shots[j]!.due - head.ms < t.jump)) j++
    i = j
  }
  if (i >= shots.length) {
    // nothing ahead is left: the first shot not analysed in the file
    i = done.findIndex((x, k) => !x && k < shots.length)
    if (i < 0) return undefined
  }
  const s = shots[i]!
  if (at >= 0 && at <= s.a && s.a - at <= t.near) return { shot: i, from: at, seek: false }
  return { shot: i, from: s.a, seek: at !== s.a }
}

/** The plan of a cut list: shot i's frames and its first output's due time (first outputs a record's timeline gives). */
export const planOf = (shots: { frames: [number, number], first: number }[], fpsOut: [number, number]): Plan => ({
  shots: shots.map((s) => ({ a: s.frames[0], b: s.frames[1], due: (s.first * fpsOut[1] * 1000) / fpsOut[0] })),
})
