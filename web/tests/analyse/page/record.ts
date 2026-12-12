import type { Shot } from '../../../src/record/index.ts'

import { emptyOf } from '../../../src/analyse/store.ts'
import { outputsIn, parse, stringify } from '../../../src/record/index.ts'
import { stepOf } from '../../../src/record/timeline.ts'

/** The reference with one stretch treated as a single shot for a memory test. */
export const joined = (text: string, [a, b]: [number, number]) => {
  const r = parse(text)
  const step = stepOf(r.fpsIn, r.fpsOut)
  // the shots cut at a and after b, the frames between one shot
  const piece = (x: number, y: number, why: string): Shot => ({ frames: [x, y], ...outputsIn(x, y, r.media.frames, step), verdict: 'repeat', why })
  const shots: Shot[] = []
  for (const s of r.shots) {
    const [x, y] = s.frames
    if (y < a || x > b) shots.push(s)
    else {
      if (x < a) shots.push(piece(x, a - 1, 'stopped'))
      if (y > b) shots.push(piece(b + 1, y, 'stopped'))
    }
  }
  shots.push(piece(a, b, 'stopped'))
  shots.sort((p, q) => p.frames[0] - q.frames[0])
  const attempts = r.attempts === undefined ? {} : { attempts: shots.filter((s) => s.moved || s.tried).length }
  return stringify({ ...r, ...attempts, shots })
}

/** The empty record sent to the player before the analyst posts the first entry. */
export const initial = (oracle: string) => stringify(emptyOf(parse(oracle), undefined))
