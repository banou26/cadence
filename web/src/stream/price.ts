import { median, noisePicks, strideOf } from '../host.ts'

// The search costs by the pair of frames, linking and the checks of the pictures by the frame.
type Stage = 'pair' | 'linked' | 'checked'

const KEEP = 3
// While everything looks too expensive nothing is begun, so nothing is measured either. A price that another
// program's work drove up must end by itself.
const LIFE = 60_000
// A search has a small fixed cost. Fewer pairs than this would carry too much of it.
const TELLING = 12
// Until a pan was linked and checked here, a frame of these stages is priced in searched pairs. A Radeon 890M and an
// Apple GPU agree on both within a fifth, though one is four times as fast.
const FROM_PAIR = { linked: 1, checked: 1.35 }

/** The pairs a pan of `count` frames has searched: all it links, and the threshold's picks when the links skip frames. */
const pairsIn = (count: number) => {
  const stride = strideOf(count)
  return Math.ceil(count / stride) - 1 + (stride > 1 ? noisePicks(count).picks.length : 0)
}

/** What the stages of a shot take on this device, waits and the display's turns included, as the last shots showed. */
export const prices = (now: () => number) => {
  const readings: Record<Stage, { at: number, each: number }[]> = { pair: [], linked: [], checked: [] }
  // The first linking and the first checks also make their programs. The search is timed without its own.
  const cold = new Set<Stage>(['linked', 'checked'])
  const each = (stage: Stage): number | undefined => {
    const fresh = readings[stage].filter((r) => now() - r.at < LIFE)
    if (fresh.length) return median(fresh.map((r) => r.each))
    if (stage === 'pair') return
    const pair = each('pair')
    return pair === undefined ? undefined : pair * FROM_PAIR[stage]
  }
  return {
    /** A stage took `ms` for `count` pairs or frames. One cut short (`whole` false) can only show that it costs more. */
    took: (stage: Stage, ms: number, count: number, whole = true) => {
      if (count < (stage === 'pair' ? TELLING : 1) || !(ms > 0) || cold.delete(stage)) return
      const reading = { at: now(), each: ms / count }
      if (whole || reading.each > (each(stage) ?? Infinity)) readings[stage] = [...readings[stage], reading].slice(-KEEP)
    },
    /** The ms until a pan of `count` frames is linked, and until its pictures are checked; undefined while unknown. */
    pan: (count: number) => {
      const pair = each('pair'), frame = each('linked'), check = each('checked')
      if (pair === undefined || frame === undefined || check === undefined) return
      const linked = pair * pairsIn(count) + frame * count
      return { linked, checked: linked + check * count }
    },
  }
}
export type Prices = ReturnType<typeof prices>
