/// <reference types="node" />
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vite-plus/test'

import { differences, format, stored, type Stored } from './ratchet.ts'

// pin1 step 0b: the ratchet of the two arithmetic lints. The real files equal their stored counts, so they cannot show a
// fault of the ratchet itself: these fixtures do.

describe('the ratchet names each difference', () => {
  it('a count above the stored one (a new unpinned operation)', () => {
    expect(differences({ a: { '+': 1 } }, { a: { '+': 2 } })).toEqual(['a +: 2, above the stored 1 (a new unpinned operation)'])
  })

  it('a kind that was not stored is above zero', () => {
    expect(differences({ a: { '+': 1 } }, { a: { '+': 1, '*': 1 } })).toEqual(['a *: 1, above the stored 0 (a new unpinned operation)'])
  })

  it('a count below the stored one (lower it in the same commit)', () => {
    expect(differences({ a: { '+': 2 } }, { a: { '+': 1 } }))
      .toEqual(['a +: 1, below the stored 2 (lower the stored number in this commit)'])
  })

  it('a kind that is no longer found is below', () => {
    expect(differences({ a: { '+': 1, '*': 3 } }, { a: { '+': 1 } }))
      .toEqual(['a *: 0, below the stored 3 (lower the stored number in this commit)'])
  })

  it('a file that is not stored', () => {
    expect(differences({}, { a: {} })).toEqual(['a: not stored (a new file is stored with its counts in the same commit)'])
  })

  it('a file that is stored but not scanned', () => {
    expect(differences({ a: {} }, {})).toEqual(['a: stored but not scanned (remove it in the same commit)'])
  })

  it('nothing when the counts are equal, a pinned file (all zero) included', () => {
    expect(differences({ a: { '+': 1 }, b: {} }, { a: { '+': 1 }, b: {} })).toEqual([])
  })
})

describe('the ratchet in lowering mode', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ratchet-'))
  afterAll(() => rmSync(dir, { recursive: true, force: true }))
  let n = 0
  const file = (s: Stored) => {
    const path = join(dir, `counts-${n++}.json`)
    writeFileSync(path, format(s))
    return path
  }
  const was: Stored = { counts: { a: { '+': 2, '*': 1 }, b: {} }, unknown: { a: ['x'] } }

  it('rewrites the file when counts only fell, and returns the new counts', () => {
    const path = file(was)
    const now: Stored = { counts: { a: { '+': 1 }, b: {} }, unknown: {} }
    expect(stored(path, now, true)).toEqual(now)
    expect(readFileSync(path, 'utf8')).toBe(format(now))
  })

  it('refuses to write when a count rose, even beside one that fell', () => {
    const path = file(was)
    expect(stored(path, { counts: { a: { '+': 3 }, b: {} }, unknown: { a: ['x'] } }, true)).toEqual(was)
    expect(readFileSync(path, 'utf8')).toBe(format(was))
  })

  it('refuses to write when a kind appeared in a pinned file', () => {
    const path = file(was)
    expect(stored(path, { counts: { a: { '+': 2, '*': 1 }, b: { '-': 1 } }, unknown: { a: ['x'] } }, true)).toEqual(was)
    expect(readFileSync(path, 'utf8')).toBe(format(was))
  })

  it('refuses to write when a file appeared', () => {
    const path = file(was)
    expect(stored(path, { counts: { ...was.counts, c: {} }, unknown: was.unknown }, true)).toEqual(was)
    expect(readFileSync(path, 'utf8')).toBe(format(was))
  })

  it('refuses to write when a name of unknown type appeared', () => {
    const path = file(was)
    expect(stored(path, { counts: was.counts, unknown: { a: ['x', 'y'] } }, true)).toEqual(was)
    expect(readFileSync(path, 'utf8')).toBe(format(was))
  })

  it('writes nothing outside lowering mode, even when counts fell', () => {
    const path = file(was)
    expect(stored(path, { counts: { a: {}, b: {} }, unknown: {} }, false)).toEqual(was)
    expect(readFileSync(path, 'utf8')).toBe(format(was))
  })

  it('a missing file is empty outside lowering mode, and written in it', () => {
    const path = join(dir, 'missing.json')
    expect(stored(path, was, false)).toEqual({ counts: {}, unknown: {} })
    expect(stored(path, was, true)).toEqual(was)
    expect(readFileSync(path, 'utf8')).toBe(format(was))
  })
})
