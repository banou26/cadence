import { expect, it, vi } from 'vite-plus/test'
import { MARGIN, outputSpan, PIECE, pieceAt } from '../../src/stream/pieces.ts'

vi.mock('../../src/stream/engine.ts', () => ({ fastScan: true }))

it('uses complete overlapping windows and counts the last drawing exactly once in a fast scan', () => {
  expect([PIECE, MARGIN]).toEqual([36, 12])
  expect(pieceAt(7, 0, 53)).toBeUndefined()
  expect(pieceAt(7, 0, 54)?.frames).toEqual([7, 54])
  for (const count of [48, 49, 72, 83, 84, 101, 384]) {
    const last = 7 + count - 1
    const span = outputSpan([7, last], 0, true)
    let cursor = span.first, next = 7
    for (let i = 0; i < Math.ceil(count / PIECE); i++) {
      const part = pieceAt(7, i, last, 'end')!
      expect(part.core[0]).toBe(next)
      expect(part.frames).toEqual([Math.max(7, next - MARGIN), part.final ? last : part.core[1] + MARGIN])
      const core = outputSpan(part.core, 0, part.end)
      expect(core.first).toBe(cursor)
      cursor += core.outputs
      next = part.core[1] + 1
      if (part.final) break
    }
    expect(cursor).toBe(span.first + span.outputs)
    expect(next).toBe(last + 1)
  }
})
