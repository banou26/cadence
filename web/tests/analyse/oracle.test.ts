/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { LONG } from '../../src/analyse/analyst.ts'
import { boundsOf, entryFor, entryOf, whyOf } from '../../src/analyse/oracle.ts'
import { parse, stringify } from '../../src/record/index.ts'
import { initial, joined } from './page/record.ts'

// The oracle cut down to what it still stands for (wire1): the verdict and tracks of a shot the tab found, by its two
// bounds. A shot whose bounds are not both the reference's gets no entry: it plays whole at its source's timing.

const r = parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'oracle-ep.json'), 'utf8'))
const find = boundsOf(r.shots)
const at = (i: number) => r.shots[i]!.frames

it('the playback and memory tests count only the attempts retained from a measured reference', () => {
  const text = readFileSync(join(import.meta.dirname, '..', 'golden', 'oracle-ep-readings.json'), 'utf8')
  const source = parse(text)
  const empty = parse(initial(text))
  expect([empty.shots, empty.policy, empty.attempts]).toEqual([[], source.policy, 0])
  const span = parse(joined(text, [5107, 5466]))
  const kept = source.shots.filter((s) => s.frames[1] < 5107 || s.frames[0] > 5466)
  expect(span.attempts).toBeLessThan(source.attempts!)
  expect(span.attempts).toBe(kept.filter((s) => s.moved || s.tried).length)
  expect(span.shots.filter((s) => s.moved || s.tried)).toEqual(kept.filter((s) => s.moved || s.tried))
  expect(span.shots.find((s) => s.frames[0] === 5107)).toMatchObject({ frames: [5107, 5466], verdict: 'repeat' })
  expect(parse(initial(stringify(r))).attempts).toBeUndefined()
  expect(parse(joined(stringify(r), [5107, 5466])).attempts).toBeUndefined()
})

describe('the entry of a shot the tab found', () => {
  it('equal bounds: the oracle\'s entry, to the bit (the moved shot 40 and a repeated one)', () => {
    for (const i of [40, 41]) {
      const [a, b] = at(i)
      const got = entryFor(r.shots, find, a, b, true, LONG)
      expect(got).toEqual({ why: 'reference', i, entry: entryOf(r.shots[i]!) })
    }
    expect(entryFor(r.shots, find, ...at(40), true, LONG, true)).toEqual({ why: 'reference', i: 40, entry: entryOf(r.shots[40]!, true) })
  })

  it('a shot whose frames the source refused: shown at its source\'s timing, whatever the reference made of it (band1)', () => {
    // shot 40 is moved in the reference: nothing is ever made from frames that were not had right
    expect(r.shots[40]!.verdict).toBe('moved')
    const got = entryFor(r.shots, find, ...at(40), true, LONG, true)
    expect(got.why === 'reference' && got.entry).toEqual({ frames: at(40), first: r.shots[40]!.first, outputs: r.shots[40]!.outputs, verdict: 'repeat', why: 'unreadable' })
  })

  it('a cut the tab missed: the two shots it merges get none', () => {
    const [a] = at(40), [, b] = at(41)
    expect(entryFor(r.shots, find, a, b, true, LONG)).toEqual({ why: 'differs' })
  })

  it('a cut the tab added: neither piece gets one', () => {
    const [a, b] = at(40)
    expect(entryFor(r.shots, find, a, a + 9, true, LONG)).toEqual({ why: 'differs' })
    expect(entryFor(r.shots, find, a + 10, b, true, LONG)).toEqual({ why: 'differs' })
  })

  it('a shot whose first frame is a cut only by construction (the scan began there) gets none, even on the reference\'s bounds', () => {
    expect(entryFor(r.shots, find, ...at(40), false, LONG)).toEqual({ why: 'restart' })
  })

  it('a shot over the bound gets none; at it, its own', () => {
    const long = r.shots.findIndex((s) => s.frames[1] - s.frames[0] + 1 > 200)
    const [a, b] = at(long)
    const count = b - a + 1
    expect(entryFor(r.shots, find, a, b, true, count - 1)).toEqual({ why: 'long' })
    expect(entryFor(r.shots, find, a, b, true, count).why).toBe('reference')
  })
})

// (layers switched off, cli.AUTO_LAYERS at e5e9bb3) tools/oracle.ts maps a run made with the switch off: the kind of
// shot by the words its reasons keep (tests/test_cli.py, the two tests "with layers switched off")
describe('the why of a run\'s shot', () => {
  const frames: [number, number] = [5303, 5350]
  const refusal = 'a drawing of 59 pixels moved though the frames show it holding still, in a 15 px window, over 50 in two frame pairs or more'
  it('layers first over one moving track, switched on or off', () => {
    expect(whyOf({ frames, mode: 'layers', why: ['8.51% of the frame holds still over one moving track'] })).toBe('layers first')
    expect(whyOf({ frames, mode: 'repeat', why: ['layers are switched off: 8.51% of the frame holds still over one moving track'] })).toBe('layers first')
    expect(whyOf({ frames, mode: 'repeat', why: ['layers are switched off: 0.50% of the frame moves on a track of its own over one moving track'] })).toBe('layers first')
  })
  it('a carried drawing, layers switched off: refused, by the moved attempt\'s refusal', () => {
    const why = ['0.32% of the frame holds still, under 0.5%: one moving image', `moved ruled out: ${refusal}`, 'layers are switched off: the held drawing is not tried under layers']
    expect(whyOf({ frames, mode: 'repeat', why })).toBe(`refused: ${refusal}`)
    // the card's encoder failed: a reason after it
    expect(whyOf({ frames, mode: 'repeat', why: [...why, 'written by the software encoder: no card'] })).toBe(`refused: ${refusal}`)
    expect(whyOf({ frames, mode: 'moved', why: why.slice(0, 1) })).toBe('moved')
  })
  it('words it does not know throw', () => {
    expect(() => whyOf({ frames, mode: 'repeat', why: ['layers are switched off'] })).toThrow('no stage for')
    expect(() => whyOf({ frames, mode: 'repeat', why: ['0.32% of the frame holds still, under 0.5%: one moving image'] })).toThrow('a moved attempt with no reason')
  })
})
