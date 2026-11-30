/** The analyst yields to the player (ahead2). What the analyst takes from the player is measured in web/NOTES.md (the
 * analyst beside the player): the frames' reads of both workers go through one path of Chrome's GPU process (a
 * `copyTo` of a hardware frame is a read-back there, one at a time), so that each read of the player waits behind the
 * analyst's; on a starved CPU the analyst's work takes the player's cores as well. The player knows first when it is
 * short, so it tells the analyst directly (a MessagePort between the two workers, not the page) whether to HOLD, and the
 * analyst holds at its next read of a frame: within a read's time, inside a shot, and goes on where it stopped.
 *
 * The player asks the analyst to hold (`holdOf`):
 * - while it starts or seeks (its clock held for the preroll), and while the viewer's play is late on its slack;
 * - from the moment its slack (the media time it has made ahead of the clock, src/play/queue.ts `slackOf`) falls under
 *   LOW until it has made everything it may make ahead (its producer waits for the clock or for a slot);
 * - whenever its producer is at work while its loop over the last second of play is over LOOP ms a source frame (on
 *   one or two cores, where the analyst's work takes the player's own: measured, the slack rule alone left the loop at
 *   1.4 to 2 times its loop alone there), and in `busy` mode whenever it is at work at all: the analyst's reads then
 *   fall into the time the player's do not use. Measured (web/NOTES.md): `busy` keeps the loop nearer its loop alone
 *   everywhere and costs the analyst a fifth to a quarter of its speed beside the player, which is a fifth of the
 *   shots it converts at those speeds: the line between the two aims.
 * Pure but for the gate, which is the analyst's end of the message. */

/** ms of slack under which the player is short. A converted shot keeps at most its 26 slots ahead (434 ms of
 * outputs), a shot at source timing a second (the lead): LOW is under both, so a player that has made what it may is
 * never short. */
export const LOW = 300

export type Mode = 'slack' | 'busy'

/** ms of the producer's work a source frame (of 41.7) over which the analyst also holds while the player works: 0.6 of
 * a frame. On four cores and more the loop beside the analyst stays under it (18 to 23 ms measured). */
export const LOOP = 25

/** What the player knows at a moment: its slack (ms), whether its clock is held for a start or a seek, whether its
 * producer is at work and whether it waits with everything it may make made, and its loop over the last second. */
export type State = { slack: number, buffering: boolean, working: boolean, full: boolean, loop?: number }

/** Whether the player asks the analyst to hold now, given what it asked last (`was`). */
export const holdOf = (was: boolean, s: State, mode: Mode = 'slack', low = LOW): boolean => {
  if (s.buffering || s.slack < low) return true
  if (s.working && (mode === 'busy' || (s.loop !== undefined && s.loop > LOOP))) return true
  // short since its slack fell under LOW: held until the player has made what it may
  return was && !s.full
}

/** A turn of this thread's event loop: the messages already queued for it (the player's word) run before it resolves.
 * A frame's reads run on as microtasks (a copyTo's promise settles at once when the read is done), so without a turn the
 * player's word waits behind a whole stretch of them (measured: the hold 7 ms late at the median, 99 at the 95th
 * percentile). */
export const turnOf = () => {
  const c = new MessageChannel()
  const queue: (() => void)[] = []
  c.port1.onmessage = () => queue.shift()?.()
  return () => new Promise<void>((r) => { queue.push(r); c.port2.postMessage(0) })
}

/** The analyst's end: `pass()` resolves when it may go on (after a turn of the event loop, so that what the player said
 * is known), or is undefined when no turn is asked for and it may; `set` is what the player said (and the analyst's
 * own pause, rule 3, src/analyse/weak.ts). Tallies the time held. */
export const gateOf = (now: () => number = () => performance.now(), turn?: () => Promise<void>) => {
  let held = false
  let since = 0
  let waiters: (() => void)[] = []
  const tally = { holds: 0, ms: 0, longest: 0, during: 0 }
  // the time held while a pass waited: what the analyst lost to the player (the rest of `ms` it had nothing in hand)
  let waiting = 0
  // the moments it changed, on the epoch's clock, the first 4,000 (a test lays them beside the player's work)
  const changes: [number, boolean][] = []
  let closed = false
  const set = (h: boolean) => {
    if (closed || h === held) return
    held = h
    if (changes.length < 4000) changes.push([performance.timeOrigin + performance.now(), h])
    if (h) {
      since = now()
      tally.holds++
      return
    }
    const d = now() - since
    tally.ms += d
    tally.longest = Math.max(tally.longest, d)
    const woken = waiters
    waiters = []
    for (const w of woken) w()
  }
  const hold = () => {
    waiting++
    const t0 = now()
    return new Promise<void>((r) => waiters.push(() => { waiting--; tally.during += now() - t0; r() }))
  }
  const pass = (): Promise<void> | undefined => {
    if (turn) return turn().then(() => (held ? hold() : undefined))
    return held ? hold() : undefined
  }
  return {
    set,
    pass,
    /** open for good: an analyst stopped while held (a pause of rule 3 lasts a minute) ends its shot, whatever is said
     * after (ahead2: a stop waited behind a held gate, and the run hung) */
    close: () => { set(false); closed = true },
    held: () => held,
    changes: () => [...changes],
    stats: () => ({ ...tally, ms: tally.ms + (held ? now() - since : 0), waiting }),
  }
}
export type Gate = ReturnType<typeof gateOf>
