/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import { LONG } from '../../src/analyse/analyst.ts'
import { boundsOf, entryFor, entryOf } from '../../src/analyse/oracle.ts'
import { parse } from '../../src/record/index.ts'

// The oracle cut down to what it still stands for (wire1): the verdict and tracks of a shot the tab found, by its two
// bounds. A shot whose bounds are not both the reference's gets no entry: it plays whole at its source's timing.

const r = parse(readFileSync(join(import.meta.dirname, '..', 'golden', 'oracle-ep.json'), 'utf8'))
const find = boundsOf(r.shots)
const at = (i: number) => r.shots[i]!.frames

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
