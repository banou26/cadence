import type { Linked } from '../seeds/index.ts'

import { median, noisePicks, strideOf } from '../host.ts'
import { restingIn } from '../seeds/index.ts'

// The search costs by the pair of frames, everything else by the frame.
type Stage = 'read' | 'pair' | 'linked' | 'checked' | 'fast'

const KEEP = 3
// While everything looks too expensive nothing is begun, so nothing is measured either. A price that another
// program's work drove up must end by itself.
const LIFE = 60_000
// Reading a group and a search have a small fixed cost. Fewer frames or pairs than this would carry too much of it.
const TELLING = 12
// Until a pan was linked and checked here, a frame of these stages is priced in searched pairs. Both together took 2.24
// on a Radeon 890M (the middle of 24 pans) and 2.42 on an Apple GPU (of 3). How they share it differs by device.
const FROM_PAIR = { linked: 1.3, checked: 1.05 }
/** Reserve a third more time for checking the finer grid. */
export const FINER = 4 / 3

/** The pairs a pan of `count` frames has searched: all it links, and the threshold's picks when the links skip frames. */
const pairsIn = (count: number) => {
  const stride = strideOf(count)
  return Math.ceil(count / stride) - 1 + (stride > 1 ? noisePicks(count).picks.length : 0)
}

/** The most pairs a second search of it has: every step that did not rest in the pairs of the first, and the threshold's picks. */
const closerIn = (count: number, pairs: Linked[]) => {
  const rests = restingIn(pairs), { picks } = noisePicks(count)
  return Array.from({ length: count - 1 }, (_, q) => !rests[q] || picks.includes(q)).filter(Boolean).length
}

/** What the stages of a shot take on this device, waits and the display's turns included, as the last shots showed. */
export const prices = (now: () => number) => {
  const readings: Record<Stage, { at: number, each: number }[]> = { read: [], pair: [], linked: [], checked: [], fast: [] }
  // The first whole linking and checks also make their programs. The search is timed without its own.
  const cold = new Set<Stage>(['linked', 'checked'])
  const each = (stage: Stage): number | undefined => {
    const fresh = readings[stage].filter((r) => now() - r.at < LIFE)
    if (fresh.length) return median(fresh.map((r) => r.each))
    if (stage !== 'linked' && stage !== 'checked') return
    const pair = each('pair')
    return pair === undefined ? undefined : pair * FROM_PAIR[stage]
  }
  return {
    /** A stage took `ms` for `count` pairs or frames. One cut short (`whole` false) can only show that it costs more. */
    took: (stage: Stage, ms: number, count: number, whole = true) => {
      const minimum = stage === 'linked' || stage === 'checked' ? 1 : TELLING
      if (!(count >= minimum) || !Number.isFinite(count) || !(ms > 0) || !Number.isFinite(ms) ||
        (whole ? cold.delete(stage) : cold.has(stage))) return
      const reading = { at: now(), each: ms / count }
      if (whole || reading.each > (each(stage) ?? Infinity)) readings[stage] = [...readings[stage], reading].slice(-KEEP)
    },
    /** The ms until a pan of `count` frames is linked, and until its pictures are checked; undefined while unknown.
     * `closer`: a second search of it, from picture to picture, after these pairs of the first. The next pan must not lose
     * its time to that, so one as long as this has to fit behind it. `finer`: checked for 120 pictures a second. */
    pan: (count: number, closer?: Linked[], finer = false) => {
      // The fast pass includes the checks for all output rates. It must finish by the first deadline.
      const fast = each('fast')
      if (fast !== undefined) {
        const cost = fast * count * (closer ? 2 : 1)
        return { linked: cost, checked: cost }
      }
      const pair = each('pair'), frame = each('linked'), check = each('checked')
      if (pair === undefined || frame === undefined || check === undefined) return
      const look = closer ? pair * closerIn(count, closer) + (frame + check) * count : 0
      const linked = look + pair * pairsIn(count) + frame * count
      return { linked, checked: linked + check * count * (finer ? FINER : 1) }
    },
    /** The ms a picture takes to read, and a pan of `count` frames from its first read until it is linked. The search
     * counts for nothing until one was timed: a guess that is too high leaves film out for no reason. */
    lead: (count: number) => {
      const read = each('read')
      if (read === undefined) return
      const fast = each('fast')
      if (fast !== undefined) return { read, pan: (read + fast) * count }
      const pair = each('pair') ?? 0, frame = each('linked') ?? pair * FROM_PAIR.linked
      return { read, pan: (read + frame) * count + pair * pairsIn(count) }
    },
  }
}
