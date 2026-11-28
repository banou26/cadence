/** The player's clock (play1): the one object the player asks for "now", in ms of media time (0 at the range's first
 * frame). Today it is the page's monotonic clock (`monotonic`, performance.now of the worker); a clock of the sound
 * takes its place later with the same five calls: `now` the media time of the sample being heard, `run` and `hold`
 * the sound resumed and suspended, `set` the sound moved to a time, `running` whether it plays. Nothing else in the
 * player reads a time to decide what is shown. */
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
