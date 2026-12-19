/** tracks._align's loss scale over `iters` steps, falling from 8 times `scale` to `scale`: the f32 of its inverse a
 * step, as the tracks' alignments (src/link/measure.ts) and the seeds' zoom (src/seeds/align.ts, 10 steps) read it.
 * (pin1) 8 ** (1 - it / max(iters - 1, 1)) is baked (src/baked.ts STEPS_8, tools/bake.ts): a fractional power is
 * implementation-approximated. */

import { STEPS_8 } from './baked.ts'
import { f32 } from './host.ts'

export const lossInvs = (scale: number, iters: number) => {
  const steps = STEPS_8[iters]
  if (!steps) throw new RangeError(`no loss scale of ${iters} steps is baked (tools/bake.ts STEPS)`)
  return steps.map((s) => f32(1 / (scale * s)))
}
