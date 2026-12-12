/// <reference types="node" />
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Policy, Record } from '../src/record/index.ts'
import type { Track } from '../src/record/track.ts'

import { analysed, outputsIn, parse, parseShot, policyLine, stringify, withShot } from '../src/record/index.ts'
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

// held1: a moved shot's held outputs and the record's policy (the reference's run.json and shots.json since 11 Dec)
describe('the record, held outputs and the policy', () => {
  const text = recordText('ep')
  const whole = records.ep!
  const i = whole.shots.findIndex((s) => s.frames[0] === 5107)
  const shot = whole.shots[i]!
  const step = stepOf(whole.fpsIn, whole.fpsOut)
  const ts = instantsOf(shot.frames[0], shot.first, shot.outputs, step)
  const DEFAULT = { edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip', edge_deep: 8, fill: 'own', ends: false, held_share: 0.5, held_run: 1e9, drag_everywhere: false }
  type Raw = { shots: { moved?: { held?: unknown[] } }[], policy?: unknown, version?: number }
  const withHeld = (held: unknown[], policy: unknown = DEFAULT) => {
    const r = JSON.parse(text) as Raw
    r.shots[i]!.moved!.held = held
    return JSON.stringify({ ...r, policy })
  }
  const at = (k: number) => ({ k, t: ts[k]!, why: `held ${k}` })

  it('a moved shot carries its held outputs and the record its policy, and they come back through its JSON equal', () => {
    const r = parse(withHeld([at(0), at(50), at(51), at(179)]))
    expect(r.shots[i]!.moved!.held).toEqual([at(0), at(50), at(51), at(179)])
    expect(r.policy).toEqual(DEFAULT)
    expect(parse(stringify(r))).toEqual(r)
    // the rest of the record as it was
    expect({ ...r, policy: undefined, shots: r.shots.map((s, j) => (j === i ? { ...s, moved: { ...s.moved!, held: undefined } } : s)) })
      .toEqual({ ...whole, policy: undefined, shots: whole.shots.map((s, j) => (j === i ? { ...s, moved: { ...s.moved!, held: undefined } } : s)) })
    expect(parse(withHeld([])).shots[i]!.moved!.held).toEqual([])
  })

  it('an old record, with no held output and no policy, reads as before: no key added', () => {
    const r = parse(text)
    expect('policy' in r).toBe(false)
    expect(r.shots.every((s) => !s.moved || !('held' in s.moved))).toBe(true)
    expect(JSON.parse(stringify(r))).toEqual(JSON.parse(text))
  })

  it('a held output that is not an output of the shot, out of order, twice, or off its instant is refused in plain words', () => {
    expect(() => parse(withHeld([at(0), { k: 180, t: ts[179]! + 0.4, why: 'x' }]))).toThrow('record: shot 40: held output 180 is not one of its 180 outputs')
    expect(() => parse(withHeld([{ k: -1, t: -0.4, why: 'x' }]))).toThrow('held output -1 is not one of its 180 outputs')
    expect(() => parse(withHeld([at(51), at(50)]))).toThrow('record: shot 40: held output 50 comes after 51')
    expect(() => parse(withHeld([at(50), at(50)]))).toThrow('record: shot 40: held output 50 is held twice')
    expect(() => parse(withHeld([{ ...at(50), t: ts[51] }]))).toThrow(`record: shot 40: held output 50 at ${ts[51]} where its instant is ${ts[50]}`)
    // one bit off is another instant
    const off = new Float64Array([ts[50]!])
    new BigInt64Array(off.buffer)[0]! += 1n
    expect(() => parse(withHeld([{ ...at(50), t: off[0] }]))).toThrow('where its instant is')
    expect(() => parse(withHeld([{ ...at(50), extra: 1 }]))).toThrow('unknown field extra')
    expect(() => parse(withHeld([{ k: 50, t: ts[50] }]))).toThrow('has no why')
    expect(() => parse(withHeld([{ k: 50.5, t: ts[50], why: 'x' }]))).toThrow('k is not an integer')
    expect(() => parse(withHeld({ k: 50 } as unknown as unknown[]))).toThrow('held is not a list')
    // only a moved shot has held outputs
    const r = JSON.parse(text) as { shots: { verdict: string, held?: unknown }[] }
    r.shots[0]!.held = []
    expect(() => parse(JSON.stringify(r))).toThrow('shot 0 has an unknown field held')
  })

  it('a policy that is not cli.Policy\'s is refused in plain words', () => {
    expect(() => parse(withHeld([], { ...DEFAULT, edge: 'drop' }))).toThrow('record: policy.edge drop: one of keep, skip, shot')
    expect(() => parse(withHeld([], { ...DEFAULT, edge_deep: 0 }))).toThrow('policy.edge_deep 0: at least 1')
    expect(() => parse(withHeld([], { ...DEFAULT, fill: 'both' }))).toThrow('policy.fill both: own or neighbour')
    expect(() => parse(withHeld([], { ...DEFAULT, held_share: 1.5 }))).toThrow('policy.held_share 1.5: from 0 to 1')
    expect(() => parse(withHeld([], { ...DEFAULT, ends: 'off' }))).toThrow('policy.ends is not a boolean')
    expect(() => parse(withHeld([], { ...DEFAULT, extra: 1 }))).toThrow('policy has an unknown field extra')
    const { fill: _, ...short } = DEFAULT
    expect(() => parse(withHeld([], short))).toThrow('policy has no fill')
  })

  it('a shot added to a record that grows has its held outputs checked too', () => {
    const empty = { ...whole, version: 2 as const, shots: [] }
    const good = { ...shot, moved: { ...shot.moved!, held: [at(3)] } }
    expect(withShot(empty, good).shots[0]!.moved!.held).toEqual([at(3)])
    expect(() => withShot(empty, { ...shot, moved: { ...shot.moved!, held: [{ ...at(3), t: ts[4]! }] } })).toThrow('a shot of 5107 .. 5178: held output 3 at')
    // a golden case's single shot: no timeline, its outputs and order still checked
    const raw = JSON.parse(withHeld([at(9), at(8)])) as { shots: unknown[] }
    expect(() => parseShot(raw.shots[i], 0, [1080, 1920])).toThrow('held output 8 comes after 9')
  })

  it('a real record of the default (run 1905, tools/record.py at 6ba9f99): the whip pan\'s 12 held outputs as shots.json has them', () => {
    const r = parse(readFileSync(join(import.meta.dirname, 'golden', 'record-tb.json'), 'utf8'))
    expect(r.policy).toEqual(DEFAULT)
    expect(r.made.run).toBe('1905-20261212-1012-tongari-boushi-no-atelier-01-1209-land-ge-default')
    // the run of 7 s from 729 s: its first frame in the file (shots.json's `first frame`)
    expect(r.media.first).toBe(17479)
    expect(r.shots.map((s) => s.verdict)).toEqual(['repeat', 'moved', 'repeat'])
    const held = r.shots[1]!.moved!.held!
    // shots.json's `held` of shot 1, as the run wrote them
    expect(held.map((h) => h.t)).toEqual([56.400000000000006, 57.599999999999994, 58.400000000000006, 59.599999999999994, 60.400000000000006, 60.8, 61.2, 61.599999999999994, 62.400000000000006, 62.8, 63.2, 63.599999999999994])
    expect(held.map((h) => h.k)).toEqual([142, 145, 147, 150, 152, 153, 154, 155, 157, 158, 159, 160])
    expect(held.filter((h) => h.why.includes('at the frame\'s edge') || h.why.includes('at the bottom edge'))).toHaveLength(12)
  })

  it('the record of the whole reference episode under the default (run 1908): the 8 shots moved before with their very tracks, and shot 458', () => {
    const r = parse(readFileSync(join(import.meta.dirname, 'golden', 'record-ep-default.json'), 'utf8'))
    expect(r.policy).toEqual(DEFAULT)
    expect(r.made.run).toBe('1908-20261212-1315-mushoku-tensei-s2-01-0000-whole-episode-6ba9f99-default')
    expect(r.media).toEqual(whole.media)
    expect(r.shots.map((s) => [s.frames, s.first, s.outputs])).toEqual(whole.shots.map((s) => [s.frames, s.first, s.outputs]))
    const moved = r.shots.flatMap((s, j) => (s.verdict === 'moved' ? [j] : []))
    expect(moved).toEqual([40, 44, 45, 204, 226, 246, 342, 458, 491])
    for (const j of moved.filter((x) => x !== 458)) expect({ ...r.shots[j]!.moved!, held: undefined }).toEqual({ ...whole.shots[j]!.moved!, held: undefined })
    expect(moved.map((j) => r.shots[j]!.moved!.held!.length)).toEqual([0, 0, 2, 0, 0, 0, 0, 56, 0])
    expect(r.shots[45]!.moved!.held!.map((h) => h.k)).toEqual([44, 59])
  })

  it('the page\'s words for a policy', () => {
    expect(policyLine(DEFAULT as Policy)).toBe('every check skip, the edge from 8 px, the original past 50% held')
    expect(policyLine({ ...DEFAULT, edge: 'keep', blob: 'shot', stuck: 'shot', torn: 'shot', carried: 'shot', dragged: 'shot', held_share: 1 } as Policy))
      .toBe('edge keep, blob shot, stuck shot, torn shot, carried shot, dragged shot, the edge from 8 px, no fallback')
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
