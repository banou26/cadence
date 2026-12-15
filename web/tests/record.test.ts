/// <reference types="node" />
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vite-plus/test'

import type { Policy, Record } from '../src/record/index.ts'
import type { Track } from '../src/record/track.ts'
import type { Hand } from './readings.ts'

import { policyLine } from '../src/play/say.ts'
import { analysed, attemptOf, outputsIn, parse, parseShot, policyOf, selfCheck, stringify, undecidable, withShot } from '../src/record/index.ts'
import { bracketsOf, instantsOf, nearest, outputsOf, stepOf } from '../src/record/timeline.ts'
import { axisOf, curveOf, inv3, isTranslation, moves, normalized, readingOf, runs, sample, solve, taps, toTrack } from '../src/record/track.ts'
import { bitsOf, caseOf, f32Of, f64Of, fromHex, GOLDEN, haveCase, recordText, SHOTS } from './cases.ts'
import { handRecord } from './readings.ts'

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

describe('track coordinates and holds', () => {
  it('uses the same solves for upper triangular matrices, including signed zeros and nonunit scales', () => {
    const points: [number, number][] = [[0, -0], [-0, 1], [1919, 1079]]
    for (const m of [[1, 0, 0, -0, 1, -0, 0, 0, 1], [-1.1, 0.3, 3.2, 0, 1.7, -0.6, -0, 0, 0.7], [1, 0, 3, 1e-13, 1, 4, 0, 0, 1]]) {
      const rows = [m.slice(0, 3), m.slice(3, 6), m.slice(6)]
      const cols = [0, 1, 2].map((j) => solve(rows, [0, 1, 2].map((i) => Number(i === j))))
      expect(inv3(m)).toEqual([0, 1, 2].flatMap((i) => cols.map((c) => c[i])))
      expect(toTrack(m, points)).toEqual(points.map(([x, y]) => {
        const [u, v, w] = solve(rows, [x, y, 1])
        return [u! / w!, v! / w!]
      }))
    }
  })

  it('solves the frames once until the size or a matrix changes, and never exposes cached holds', () => {
    const matrices = Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 1.000001, 0, 0, 0, 1, 0, 0, 0, 1])
    const t: Track = { model: 'similarity', frames: 2, size: [1080, 1920], support: 1, matrices }
    const reads = vi.spyOn(matrices, 'subarray')
    expect(moves(t)).toBe(true)
    runs(t)[0]![1] = 1
    expect(runs(t)).toEqual([[0, 0], [1, 1]])
    expect(reads).toHaveBeenCalledTimes(2)
    t.size[1] = 500
    expect(moves(t)).toBe(false)
    matrices[11] = 1
    expect(moves(t)).toBe(true)
    matrices[13] = 0
    expect(() => moves(t)).toThrow('singular matrix')
  })
})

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
    expect(policyLine(DEFAULT as Policy)).toBe('Skip for every check, frame edge from 8 px, original if over 50% skipped')
    expect(policyLine({ ...DEFAULT, edge: 'keep', blob: 'shot', stuck: 'shot', torn: 'shot', carried: 'shot', dragged: 'shot', held_share: 1 } as Policy))
      .toBe('Show (Frame edge), Whole shot original (Made-up pixels, Stuck pixels, Torn pixels, Motion taken back), Shot original if a drawing is carried over two frame pairs, frame edge from 8 px')
  })
})

// flags1 F2: the readings of every attempted shot, the count of attempts, the self-check (design A2)
describe('the record, its readings and the self-check', () => {
  const tb = parse(recordText('tb'))
  const step = stepOf(tb.fpsIn, tb.fpsOut)
  const json = (r: Hand) => JSON.stringify(r)
  const s1 = (r: Hand) => r.shots[1]! as { moved: { readings: { tau: number | null, outputs: unknown[][], changes: unknown[] }, held: { k: number, why: string }[] } }
  const s0 = (r: Hand) => r.shots[0]! as { tried?: { tau: number, readings: { tau: number | null, outputs: unknown[][] }, [k: string]: unknown } }

  it('an old record counts no attempts and reads as before', () => {
    for (const set of ['ep', 'tb', 'ep-default']) {
      const r = parse(recordText(set))
      expect('attempts' in r).toBe(false)
      expect(r.shots.every((s) => !('tried' in s) && !(s.moved && 'readings' in s.moved))).toBe(true)
      expect(JSON.parse(stringify(r))).toEqual(JSON.parse(recordText(set)))
    }
  })

  it('the attempts, a moved shot\'s readings and a refused one\'s tried come back through JSON equal', () => {
    const hand = handRecord()
    const r = parse(json(hand))
    expect(r.attempts).toBe(2)
    expect(r.shots[1]!.moved!.readings).toEqual(s1(hand).moved.readings)
    expect(r.shots[0]!.tried!.readings).toEqual(s0(hand).tried!.readings)
    expect(r.shots[0]!.tried!.tracks[0]!.matrices).toBeInstanceOf(Float64Array)
    expect(r.shots[0]!.tried!.tracks[0]!.size).toEqual(r.media.size)
    expect('tried' in r.shots[2]!).toBe(false)
    expect(parse(stringify(r))).toEqual(r)
    expect(JSON.parse(stringify(r))).toEqual(JSON.parse(json(hand)))
  })

  it('the reader gives decide\'s inputs: the dropped counts 0, the edge where a reading is, the pair at the output its call closes on', () => {
    const r = parse(json(handRecord()))
    const shot = r.shots[1]!
    const ts = instantsOf(shot.frames[0], shot.first, shot.outputs, step)
    const a = attemptOf(r, shot)!
    expect([a.count, a.tau, a.inputs.map((o) => o.t)]).toEqual([111, 3, ts])
    const k = ts.findIndex((t) => t !== Math.floor(t))
    expect(a.inputs[k]!.counts).toEqual({ 'made up': 0, 'moved': 0.3, 'repetition': 0, 'blob': 0, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 0, 'torn blob': 0, 'carried blob': 0, 'border blob': 0, 'held back': 0, 'held back twice': 0 })
    expect(a.inputs.filter((o) => o.counts === undefined).map((o) => o.t)).toEqual(ts.filter((t) => t === Math.floor(t)))
    // each of the seven counts to its key
    const seven = handRecord()
    s1(seven).moved.readings.outputs[k] = [[1, 2, 3, 4, 5, 6, 7]]
    const r7 = parse(json(seven), false)
    expect(attemptOf(r7, r7.shots[1]!)!.inputs[k]!.counts).toEqual({ 'made up': 1, 'moved': 2, 'repetition': 0, 'blob': 3, 'ghost': 0, 'ghost blob': 0, 'stuck': 0, 'stuck blob': 4, 'torn blob': 5, 'carried blob': 6, 'border blob': 7, 'held back': 0, 'held back twice': 0 })
    expect(a.inputs[142]!.edge).toEqual({ bare: [80, 158, 8], pieces: [] })
    expect(a.inputs[153]!.edge).toEqual({ bare: [0, 0, 0], pieces: [{ side: 3, depth: 8, reading: 3.7, mismatch: 5 }] })
    expect(a.inputs.filter((o) => o.edge).length).toBe(12)
    // frame 10 is shown at 9.6, 10 and 10.4: its call closes at the first output of frame 11
    const at = ts.findIndex((t) => t > 10.5)
    expect(a.inputs.flatMap((o, j) => (o.drag ? [[j, o.drag]] : []))).toEqual([[at, [0, 12]]])
    expect(attemptOf(r, r.shots[0]!)!.tau).toBe(0)
    expect(attemptOf(r, r.shots[2]!)).toBeUndefined()
    // the policy as decide takes it
    expect(policyOf(r.policy!)).toEqual({ edge: 'skip', blob: 'skip', stuck: 'skip', torn: 'skip', carried: 'skip', dragged: 'skip', edgeDeep: 8, heldShare: 0.5, dragEverywhere: false })
  })

  it('the self-check: the record\'s own policy on its readings gives its verdict and its held list on every attempt', () => {
    expect(selfCheck(parse(json(handRecord())))).toEqual([])
  })

  it('a reading changed, a tried removed, or a verdict the readings do not give: the record is refused in plain words', () => {
    // a bare block where the record holds nothing
    const more = handRecord()
    s1(more).moved.readings.outputs[10] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158, 8], []]
    expect(() => parse(json(more))).toThrow('record: its readings do not give its decision at shot 1: the readings hold output 10, the record does not')
    // one held output's block taken away
    const less = handRecord()
    s1(less).moved.readings.outputs[142] = [[0, 0.3, 0, 0, 0, 0, 0]]
    expect(() => parse(json(less))).toThrow('record: its readings do not give its decision at shot 1: the record holds output 142, the readings do not')
    // the refused attempt's readings convert
    const converts = handRecord()
    s0(converts).tried!.readings.outputs = s0(converts).tried!.readings.outputs.map(([c]) => [c === 0 ? 0 : [0, 0.3, 0, 0, 0, 0, 0]])
    expect(() => parse(json(converts))).toThrow('record: its readings do not give its decision at shot 0: moved where the record has repeat')
    // a lost tried cannot pass for a shot never attempted
    const lost = handRecord()
    delete s0(lost).tried
    expect(() => parse(json(lost))).toThrow('record: the record counts 2 attempts where 1 shot carries readings')
    // the words the record plays for a held output are the readings' too (f2-repair: decidedShots plays decide's words)
    const words = handRecord()
    const k = s1(words).moved.held[3]!.k
    s1(words).moved.held[3]!.why = 'a frame filled in at the left edge'
    expect(() => parse(json(words))).toThrow(`record: its readings do not give its decision at shot 1: the readings hold output ${k} for other words`)
    // structure only: parsed, and the self-check lists every failure
    const both = handRecord()
    s1(both).moved.readings.outputs[10] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158, 8], []]
    s0(both).tried!.readings.outputs = s0(converts).tried!.readings.outputs
    expect(selfCheck(parse(json(both), false))).toEqual([
      'its readings do not give its decision at shot 0: moved where the record has repeat',
      'its readings do not give its decision at shot 1: the readings hold output 10, the record does not',
    ])
  })

  it('a record its readings cannot decide again is not checked and its readings are not read', () => {
    for (const [policy, why] of [
      [{ fill: 'neighbour' }, 'its policy fills the edge from the neighbouring frames'],
      [{ ends: true }, 'its policy holds the track at its end knots'],
      [{ held_run: 1000 }, 'its policy falls back on a run of held outputs'],
    ] as const) {
      const r = handRecord()
      r.policy = { ...r.policy, ...policy }
      s1(r).moved.readings.outputs[10] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158, 8], []]
      const parsed = parse(json(r))
      expect(undecidable(parsed)).toBe(why)
      expect(attemptOf(parsed, parsed.shots[1]!)).toBeUndefined()
    }
    expect(undecidable(tb)).toBe('it carries no readings')
    expect(undecidable(parse(json(handRecord())))).toBeUndefined()
  })

  it('each malformed reading, a count of attempts that does not match, readings with no policy: refused in plain words', () => {
    const bad = (change: (r: Hand) => void, words: string) => {
      const r = handRecord()
      change(r)
      expect(() => parse(json(r))).toThrow(words)
    }
    const out = (r: Hand) => s1(r).moved.readings.outputs
    bad((r) => { (s1(r).moved.readings as { extra?: number }).extra = 1 }, 'record: shot 1 readings has an unknown field extra')
    bad((r) => { delete (s1(r).moved.readings as { tau?: unknown }).tau }, 'record: shot 1 readings has no tau')
    bad((r) => { s1(r).moved.readings.tau = 'x' as unknown as number }, 'record: shot 1 readings tau is not a finite number')
    // the readings' tau is the shot's, in codes (decide reads the readings', the tab's gate the shot's times 255)
    bad((r) => { s1(r).moved.readings.tau = 127.5 }, 'record: shot 1 readings tau 127.5 where the shot\'s tau is 3 codes')
    bad((r) => { r.shots[1]!.moved!.tau = 0.5 }, 'record: shot 1 readings tau 3 where the shot\'s tau is 127.5 codes')
    bad((r) => { s0(r).tried!.tau = 2 }, 'record: shot 0 tau 2: from 0 to 1')
    bad((r) => { s0(r).tried!.readings.tau = 5 }, 'record: shot 0 readings tau 5 where the shot\'s tau is 2.55')
    bad((r) => { r.shots[1]!.moved!.tau = -0.1 }, 'record: shot 1 tau -0.1: from 0 to 1')
    bad((r) => { out(r).pop() }, 'record: shot 1 readings: 277 outputs where the shot has 278')
    bad((r) => { out(r)[1] = [[0, 0.3, 0, 0, 0, 0]] }, 'record: shot 1 readings output 1: its counts are 7 numbers or 0')
    bad((r) => { out(r)[1] = [] }, 'record: shot 1 readings output 1: 1 to 3 readings')
    bad((r) => { out(r)[1] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158]] }, 'record: shot 1 readings output 1: its bare block is 3 integers or 0')
    bad((r) => { out(r)[1] = [[0, 0.3, 0, 0, 0, 0, 0], 0, [[0, 9, 2.5]]] }, 'record: shot 1 readings output 1 piece 0 is not [side, depth, reading, mismatch]')
    bad((r) => { out(r)[1] = [[0, 0.3, 0, 0, 0, 0, 0], 0, [[4, 9, 2.5, 3]]] }, 'record: shot 1 readings output 1 piece 0: side 4 is not 0 to 3')
    bad((r) => { out(r)[1] = [[0, 0.3, 0, 0, 0, 0, 0], 0, {}] }, 'record: shot 1 readings output 1: its pieces are not a list')
    // output 1 is at the whole instant 0; output 0 at -0.4
    bad((r) => { out(r)[1] = [[0, 0.3, 0, 0, 0, 0, 0]] }, 'record: shot 1 readings output 1 at 0 shows a source frame and has counts')
    const first = instantsOf(28, 69, 278, step)[0]!
    bad((r) => { out(r)[0] = [0] }, `record: shot 1 readings output 0 at ${first} lies between source frames and has no counts`)
    bad((r) => { s1(r).moved.readings.changes = [[10, 12]] }, 'record: shot 1 readings change 0 is not three integers')
    bad((r) => { s1(r).moved.readings.changes = [[110, 12, 0]] }, 'record: shot 1 readings: no output closes the change from frame 110')
    bad((r) => { s1(r).moved.readings.changes = [[10, 12, 0], [10, 3, 1]] }, 'record: shot 1 readings: two changes close at output')
    bad((r) => { (s0(r).tried as { extra?: number }).extra = 1 }, 'record: shot 0 tried has an unknown field extra')
    bad((r) => { delete s0(r).tried!.lead }, 'record: shot 0 tried has no lead')
    bad((r) => { (r.shots[1] as { tried?: unknown }).tried = s0(r).tried }, 'record: shot 1: a moved shot has no tried')
    bad((r) => { r.attempts = 3 }, 'record: the record counts 3 attempts where 2 shots carry readings')
    bad((r) => { r.attempts = -1 }, 'record: attempts -1 is not a count')
    bad((r) => { delete r.attempts }, 'record: shot 0 carries readings in a record that does not count its attempts')
    bad((r) => { delete (s1(r).moved as { readings?: unknown }).readings; r.attempts = 1 }, 'record: shot 1 is moved and carries no readings, in a record that counts its attempts')
    bad((r) => { delete r.policy }, 'record: a record with readings names its policy')
  })

  it('the node helper (tools/selfcheck.ts): one line a failure, and a line of what passed', () => {
    const run = (text: string) => spawnSync(process.execPath, [join(import.meta.dirname, '..', 'tools', 'selfcheck.ts'), '-'], { input: text, encoding: 'utf8' })
    const good = run(json(handRecord()))
    expect([good.status, good.stdout]).toEqual([0, '-: 2 attempts, 1 moved, 12 held: each gives its decision\n'])
    const both = handRecord()
    s1(both).moved.readings.outputs[10] = [[0, 0.3, 0, 0, 0, 0, 0], [80, 158, 8], []]
    delete s0(both).tried
    both.attempts = 1
    const failed = run(json(both))
    expect([failed.status, failed.stdout]).toEqual([1, '-: its readings do not give its decision at shot 1: the readings hold output 10, the record does not\n'])
    const old = run(recordText('tb'))
    expect([old.status, old.stdout]).toEqual([1, '-: not checked: it carries no readings\n'])
    const broken = run('{')
    expect(broken.status).toBe(1)
    expect(broken.stdout).toMatch(/^-: /)
    // no file: nothing was checked, so it does not pass
    const none = spawnSync(process.execPath, [join(import.meta.dirname, '..', 'tools', 'selfcheck.ts')], { encoding: 'utf8' })
    expect([none.status, none.stdout, none.stderr]).toEqual([1, '', 'selfcheck: no record given: node tools/selfcheck.ts <record.json>... (- reads standard input)\n'])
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
