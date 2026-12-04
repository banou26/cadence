/// <reference types="node" />
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Record } from '../src/record/index.ts'
import type { Track } from '../src/record/track.ts'

import { analysed, outputsIn, parse, parseShot, stringify, withShot } from '../src/record/index.ts'
import { bracketsOf, instantsOf, nearest, outputsOf, stepOf } from '../src/record/timeline.ts'
import { axisOf, curveOf, isTranslation, normalized, readingOf, sample, taps } from '../src/record/track.ts'
import { bitsOf, caseOf, f32Of, f64Of, fromHex, GOLDEN, haveCase, recordText, SHOTS } from './cases.ts'

// The record (tools/record.py record), the timeline and the track at any instant, against the reference: the record's
// doubles to the bit, every shot's outputs of both records, and on every output of the 14 golden shots (tools/record.py
// case) its time, its frame, every track's matrix, every reading's and the kernel's weights.

type Constants = { FAR: number, REST: number, EQUAL: number, LOBES: number, matrices: { frames: [number, number], model: string, matrix: number[], hex: string }[] }
const constants = JSON.parse(readFileSync(join(import.meta.dirname, 'golden', 'render-constants.json'), 'utf8')) as Constants
const RUNS = { ep: 85230, ys: 85115 }

// (wi: Wistoria's record from run 1874, made by tools/record.py beside its case, in $CADENCE_GOLDEN: not in git)
const wiRecord = join(GOLDEN, 'record-wi.json')
const records: { [set: string]: Record } = {
  ep: parse(recordText('ep')), ys: parse(recordText('ys')),
  ...(GOLDEN && existsSync(wiRecord) && { wi: parse(readFileSync(wiRecord, 'utf8')) }),
}

const hexOf = (values: Float64Array) => Buffer.from(values.buffer, values.byteOffset, values.byteLength).toString('hex')

describe('the record', () => {
  it('its doubles come through JSON to the bit', () => {
    for (const m of constants.matrices) {
      const shot = records.ep!.shots.find((s) => s.frames[0] === m.frames[0])!
      const track = shot.moved!.tracks.find((t) => t.model === m.model && t.matrices)!
      expect(hexOf(track.matrices!.subarray(9, 18))).toBe(m.hex)
    }
  })

  it('another version, an unknown field, a gap or a wrong count of outputs throws', () => {
    const r = JSON.parse(recordText('ep')) as { version: number, shots: { first: number, frames: number[], extra?: number }[], extra?: number }
    expect(() => parse(JSON.stringify({ ...r, version: 3 }))).toThrow('unknown record version 3')
    expect(() => parse(JSON.stringify({ ...r, decode: { codec: 'hev1', hardware: true, repair: 'bt601' } }))).toThrow('no decode')
    expect(() => parse(JSON.stringify({ ...r, extra: 1 }))).toThrow('unknown field extra')
    const shots = r.shots.map((s, i) => (i === 3 ? { ...s, extra: 1 } : s))
    expect(() => parse(JSON.stringify({ ...r, shots }))).toThrow('unknown field extra')
    const gap = r.shots.map((s, i) => (i === 3 ? { ...s, frames: [s.frames[0]! + 1, s.frames[1]!] } : s))
    expect(() => parse(JSON.stringify({ ...r, shots: gap }))).toThrow('covers')
    const off = r.shots.map((s, i) => (i === 3 ? { ...s, first: s.first + 1 } : s))
    expect(() => parse(JSON.stringify({ ...r, shots: off }))).toThrow('the timeline gives')
  })

  it.for(['ep', 'ys'])('%s: every shot\'s first output and count, and their sum is the run\'s', (set) => {
    const r = records[set]!
    const timeline = outputsOf(r.shots.map((s) => s.frames), stepOf(r.fpsIn, r.fpsOut))
    expect(timeline).toEqual(r.shots.map((s) => ({ first: s.first, outputs: s.outputs })))
    const last = timeline.at(-1)!
    expect(last.first + last.outputs).toBe(RUNS[set as 'ep' | 'ys'])
  })

  it.for(['ep', 'ys'])('%s: a shot\'s outputs from its own frames are the whole cut list\'s', (set) => {
    const r = records[set]!
    const step = stepOf(r.fpsIn, r.fpsOut)
    expect(r.shots.map((s) => outputsIn(s.frames[0], s.frames[1], r.media.frames, step))).toEqual(r.shots.map((s) => ({ first: s.first, outputs: s.outputs })))
  })

  it('the constants the port uses are the reference\'s', () => {
    expect([constants.FAR, constants.REST, constants.EQUAL, constants.LOBES]).toEqual([12, 4, 1e-3, 4])
  })
})

// Version 2 (analysis1 spec 6.1): the tab's record, a shot at a time, with gaps
describe('the record, version 2', () => {
  const whole = records.ep!
  const empty = { ...whole, version: 2 as const, shots: [] }
  const decode = { codec: 'hev1.2.4.L120.90', hardware: true, repair: 'bt601-cut' }
  // every third shot, and the moved ones
  const some = whole.shots.filter((s, i) => i % 3 === 0 || s.verdict === 'moved').map((s) => ({ ...s, why: s.verdict }))

  it('parses with gaps, its decode and each shot\'s why, and comes back through its JSON equal', () => {
    const r = { ...empty, decode, shots: some }
    const back = parse(stringify(r))
    expect(back).toEqual(r)
    expect(back.shots.filter((s) => s.verdict === 'moved').length).toBe(8)
    expect(parse(stringify(empty)).shots).toEqual([])
    // version 1 through the same JSON
    expect(parse(stringify(whole))).toEqual(whole)
  })

  it('shots out of order, overlapping or past the end throw; so does a count of outputs not the timeline\'s', () => {
    const swap = [some[1]!, some[0]!, ...some.slice(2)]
    expect(() => parse(stringify({ ...empty, shots: swap }))).toThrow('covers')
    const over = some.map((s, i) => (i === 4 ? { ...s, frames: [some[3]!.frames[1], s.frames[1]] as [number, number] } : s))
    expect(() => parse(stringify({ ...empty, shots: over }))).toThrow('covers')
    const last = whole.shots.at(-1)!
    expect(() => parse(stringify({ ...empty, shots: [{ ...last, frames: [last.frames[0], whole.media.frames] as [number, number] }] }))).toThrow('covers')
    const off = some.map((s, i) => (i === 5 ? { ...s, outputs: s.outputs + 1 } : s))
    expect(() => parse(stringify({ ...empty, shots: off }))).toThrow('the timeline gives')
    // the range's last shot takes every output to its end; the same frames not at the end do not
    const end = { ...empty, media: { ...whole.media, frames: whole.media.frames + 10 }, shots: [last] }
    expect(() => parse(stringify(end))).toThrow('the timeline gives')
  })

  it('grows a shot at a time in any order to the whole record; an overlap or a wrong count throws', () => {
    let r = empty as typeof whole
    const order = whole.shots.map((_, i) => i).sort((a, b) => ((a * 7919) % 541) - ((b * 7919) % 541))
    for (const i of order) r = withShot(r, whole.shots[i]!)
    expect(r.shots).toEqual(whole.shots)
    expect(analysed(r)).toEqual([[0, whole.media.frames - 1]])
    const part = withShot(withShot(empty, whole.shots[5]!), whole.shots[7]!)
    expect(analysed(part)).toEqual([whole.shots[5]!.frames, whole.shots[7]!.frames])
    expect(analysed(withShot(part, whole.shots[6]!))).toEqual([[whole.shots[5]!.frames[0], whole.shots[7]!.frames[1]]])
    expect(() => withShot(part, whole.shots[5]!)).toThrow('overlaps')
    const s6 = whole.shots[6]!
    expect(() => withShot(part, { ...s6, frames: [s6.frames[0], s6.frames[1] + 1] })).toThrow()
    expect(() => withShot(part, { ...s6, frames: [s6.frames[0] - 1, s6.frames[1]] })).toThrow()
    expect(() => withShot(part, { ...s6, first: s6.first + 1 })).toThrow('the timeline gives')
  })
})

// the case's own entry: the record's, or for a shot the gate no longer moves the tracks made now (tools/record.py)
const shotOf = (set: string, c: ReturnType<typeof caseOf>) => {
  const shot = parseShot(c.record, 0, [1080, 1920])
  const there = records[set]!.shots.find((x) => x.frames[0] === shot.frames[0])!
  expect([there.frames, there.first, there.outputs]).toEqual([shot.frames, shot.first, shot.outputs])
  if (there.verdict === 'moved') expect(there).toEqual(shot)
  return shot
}

describe.skipIf(!GOLDEN)('on every output of the golden shots', () => {
  it.for(SHOTS.filter(([set, shot]) => haveCase(set, shot)))('%s %i: t, n, every track\'s matrix and every reading\'s; the weights', { timeout: 600_000 }, ([set, number]) => {
    const c = caseOf(set, number)
    const shot = shotOf(set, c)
    const step = stepOf(records[set]!.fpsIn, records[set]!.fpsOut)
    const { tracks } = shot.moved!
    expect(shot.outputs).toBe(c.outputs.length)
    const ts = instantsOf(c.frames[0], shot.first, shot.outputs, step)
    const mats = f64Of(set, number, 'matrices.f64'), weights = f32Of(set, number, 'taps.f32')
    const curves = tracks.map((t) => curveOf(t))
    let at = 0, exact = 0, near = 0
    const same = (t: Track, got: number[], want: Float64Array) => {
      if (t.model === 'identity' || t.model === 'translation') {
        expect(got.map(bitsOf)).toEqual(Array.from(want, bitsOf))
        exact++
      } else {
        for (let i = 0; i < 9; i++) expect(Math.abs(got[i]! - want[i]!)).toBeLessThanOrEqual(1e-11 * Math.max(1, Math.abs(want[i]!)))
        near++
      }
    }
    c.outputs.forEach((o, k) => {
      const t = ts[k]!
      expect(bitsOf(t)).toBe(bitsOf(fromHex(o.thex)))
      expect(nearest(t, c.count)).toBe(o.n)
      const mt = tracks.map((tr, j) => sample(tr, t, curves[j]))
      tracks.forEach((tr, j) => same(tr, mt[j]!, mats.subarray(9 * (at + j), 9 * (at + j + 1))))
      at += tracks.length
      for (const m of bracketsOf(t, c.count)) {
        tracks.forEach((tr, j) => {
          same(tr, readingOf(tr, m, mt[j]!), mats.subarray(9 * at, 9 * at + 9))
          at++
        })
      }
      const lead = tracks[shot.moved!.lead]!
      const r = normalized(readingOf(lead, o.n, mt[shot.moved!.lead]!))
      expect(isTranslation(r)).toBe(o.translation)
      if (o.translation) {
        for (const [j, axis, d] of [[0, o.y!, r[5]!], [1, o.x!, r[2]!]] as const) {
          const a = axisOf(d)
          expect([a.base, a.whole]).toEqual([axis.base, axis.whole])
          // a zoom read at one of its own frames is a translation within 1e-9: its fraction is LAPACK's 1e-16 or mine
          if (lead.model === 'translation') expect(bitsOf(a.frac)).toBe(bitsOf(axis.frac))
          else expect(Math.abs(a.frac - axis.frac)).toBeLessThanOrEqual(1e-11)
          const want = weights.subarray(16 * k + 8 * j, 16 * k + 8 * j + 8)
          if (!a.whole) expect(Array.from(taps(a.frac))).toEqual(Array.from(want))
        }
      }
    })
    expect(at * 9).toBe(mats.length)
    expect(exact + near).toBeGreaterThan(0)
  })
})
