import { expect, it } from 'vite-plus/test'

import { parse, stringify } from '../../src/record/index.ts'
import { recordText } from '../cases.ts'
import { replayInput } from './replay.ts'

it('a subset of a record without readings supplies its tracks without claiming to have measured them', () => {
  const r = parse(recordText('ep'))
  const shot = r.shots.find((s) => s.moved)!
  const input = parse(stringify(replayInput(r, [shot.frames[0]])))
  expect(input.attempts).toBeUndefined()
  expect(input.shots).toEqual([shot])
  expect(() => replayInput(r, [shot.frames[0], shot.frames[0]])).toThrow('one start')
})

it('a subset carrying readings counts both a converted shot and a refused attempt', () => {
  const r = parse(recordText('ep-readings'))
  const starts = [r.shots.find((s) => s.moved)!, r.shots.find((s) => s.tried)!].map((s) => s.frames[0])
  const input = parse(stringify(replayInput(r, starts)))
  expect(input.attempts).toBe(2)
  expect(input.shots).toEqual(r.shots.filter((s) => starts.includes(s.frames[0])))
})
