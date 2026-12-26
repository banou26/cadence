import type { CadenceMode } from '../../src/stream/messages.ts'
import type { Reading, Shot } from '../../src/record/index.ts'

import { expect, it } from 'vite-plus/test'
import { decideShot, DEFAULT } from '../../src/gate/policy.ts'
import { inputsOf, outputsIn } from '../../src/record/index.ts'
import { instantsOf } from '../../src/record/timeline.ts'
import { playbackShot, selectionOf, selectShot } from '../../src/stream/selection.ts'
import { films } from '../cases.ts'

const keepChecks = { edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' } as const

const attempt = (flags: number[], offset = 0, refused = false): Shot => {
  const frames: [number, number] = [11, 30]
  const span = outputsIn(frames[0] + offset, frames[1] + offset, 48 + offset, [2, 5])
  const times = instantsOf(frames[0] + offset, span.first, span.outputs, [2, 5])
  const outputs = times.map((t, k): Reading => {
    const c = Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0] as const
    return flags.includes(k) ? [c, [17, 25, 16]] : [c]
  })
  const data = { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [] } }
  return refused ? { ...span, frames, verdict: 'repeat', tried: data }
    : { ...span, frames, verdict: 'moved', moved: { ...data, held: flags.map((k) => ({ k, t: times[k]!, why: 'edge' })) } }
}

it('keeps checked pictures between holds and marks only the flagged slots for source copies', () => {
  const offset = 175
  const flags = [1, 2, 3, 5, 20, 36, 37, 40]
  const shot = attempt(flags, offset)
  const plan = playbackShot(shot)!
  const held = plan.moved!.held!
  const times = instantsOf(shot.frames[0] + offset, shot.first, shot.outputs, [2, 5])
  expect(held.map((h) => h.k)).toEqual(flags)
  expect([...plan.sourceHolds!]).toEqual(flags)
  expect(held.map((h) => h.t)).toEqual(held.map((h) => times[h.k]))
  expect(shot.moved?.held?.map((h) => h.k)).toEqual(flags)
  expect(held.filter((h) => h.why === 'edge')).toEqual(shot.moved?.held)
  expect(plan.moved?.tracks).toBe(shot.moved?.tracks)
})

it('keeps isolated holds on the canvas and leaves the opening and trailing holds on the video', () => {
  for (const flags of [[5], [5, 6, 7], [5, 7], [1, 2, 3, 15, 16], [1, 17, 32]]) {
    const shot = attempt(flags)
    expect(playbackShot(shot)?.sourceHolds).toEqual(new Set(flags))
  }
  const edges = attempt([0, 1, 2, 5, 47, 48, 49])
  expect(playbackShot(edges)?.sourceHolds).toEqual(new Set([5]))
  const checked = attempt([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49])
  const auto = playbackShot(selectShot(checked, 0, 'auto')!)!
  expect(auto.sourceHolds?.size).toBe(9)
  expect(auto.sourceHolds?.has(1)).toBe(false)
  expect(playbackShot(attempt(Array.from({ length: checked.outputs }, (_, k) => k)))).toBeUndefined()
  const keep = selectShot(checked, 0, 'keep')!
  expect(playbackShot(keep)).toBe(keep)
  expect(keep.moved!.held).toEqual([])
})

it('keeps a graphic in place in every mode that plays the shot, also in one that Auto refused', () => {
  const zone = new Uint32Array([7]), shot = attempt([]), refused = attempt([], 0, true)
  shot.moved!.zone = refused.tried!.zone = zone
  for (const mode of ['auto', 'strict', 'keep'] as const) expect(selectShot(shot, 0, mode)!.moved!.zone).toBe(zone)
  expect(selectShot(refused, 0, 'keep')!.moved!.zone).toBe(zone)
  expect(playbackShot(selectShot(shot, 0, 'auto')!)!.moved!.zone).toBe(zone)
})

it('counts an edge defect from 8 pixels in Strict and from 16 where Auto\'s numbers decide', () => {
  const pick = (depth: number, mode: CadenceMode) => {
    const s = attempt([]), readings = s.moved!.readings!
    s.moved!.readings = { ...readings, outputs: readings.outputs.map((r, k): Reading => k === 5 ? [r[0], [17, 25, depth]] : r) }
    return selectShot(s, 0, mode)?.moved?.held?.map((h) => h.k)
  }
  expect([7, 8, 15, 16].map((depth) => pick(depth, 'strict'))).toEqual([[], undefined, undefined, undefined])
  expect([7, 8, 15, 16].map((depth) => pick(depth, {}))).toEqual([[], [], [], [5]])
})

it('uses the very same checked instants across settings, including after a seek to an odd frame', () => {
  const offset = 26949
  const s = attempt([5, 9], offset)
  const pick = (mode: CadenceMode) => selectShot(s, offset, mode)
  expect(pick('auto')?.moved?.held?.map((h) => h.k)).toEqual([5, 9])
  expect(pick('strict')).toBeUndefined()
  s.moved!.held![1]!.why = 'torn'
  expect(selectionOf(s, offset, 'strict').reason).toBe('edge')
  expect(pick('original')).toBeUndefined()
  expect(pick({ edge: 'shot' })).toBeUndefined()
  expect(pick('keep')?.moved?.held).toEqual([])
  expect(pick({ edgeDepth: 17 })?.moved?.held).toEqual([])
  expect(pick({ edgeDepth: 16 })?.moved?.held?.map(({ k, t }) => [k, t])).toEqual(s.moved!.held!.map(({ k, t }) => [k, t]))
  expect(pick({ edge: 'keep' })?.moved?.tracks).toBe(s.moved!.tracks)
  expect(pick('auto')?.moved?.held).toHaveLength(2)
  expect(pick('auto')?.moved?.readings).toBeUndefined()
})

it('reconsiders a fully measured refusal only under the requested checks', () => {
  const flags = Array.from({ length: 26 }, (_, i) => i)
  const refused = attempt(flags, 0, true)
  for (const mode of ['auto', 'strict', 'original', {}, { fallback: true }] as const) {
    expect(selectShot(refused, 0, mode)).toBeUndefined()
  }
  expect(selectShot(refused, 0, { fallback: false })?.moved?.held).toHaveLength(26)
  expect(selectShot(refused, 0, 'keep')?.moved?.held).toHaveLength(0)
  const unmeasured: Shot = { frames: [0, 10], first: 0, outputs: 0, verdict: 'repeat' }
  expect(selectShot(unmeasured, 0, 'keep')).toBeUndefined()
  expect(selectShot({ ...refused, verdict: 'layers' }, 0, 'keep')).toBeUndefined()
  expect(selectShot({ ...refused, outputs: refused.outputs + 1 }, 0, 'keep')).toBeUndefined()
})

it('never uses an unverified output even with every check set to keep', () => {
  const s = attempt([])
  s.moved!.readings!.faults = [[5, 'bad pair']]
  expect(selectShot(s, 0, 'keep')).toBeUndefined()
  expect(selectShot(s, 0, { edge: 'keep' })?.moved?.held?.map((h) => h.k)).toEqual([5])
})

it('holds a whole instant over which a graphic could not be kept in place alone, also with every check set to keep', () => {
  const s = attempt([], 0, true), readings = s.tried!.readings, k = readings.outputs.findIndex(([c], i) => i > 4 && c === 0)
  readings.faults = [[k, 'torn']]
  for (const mode of [{ fallback: false }, 'keep', keepChecks] as const) expect(selectShot(s, 0, mode)?.moved?.held?.map((h) => h.k)).toEqual([k])
  expect(selectShot(s, 0, { ...keepChecks, torn: 'shot' })).toBeUndefined()
})

it('checks a percentage of unsupported pixels separately for one frame and the shot average', () => {
  const s = attempt([], 0, true)
  const readings = s.tried!.readings
  const replace = (fraction: number) => {
    readings.outputs = readings.outputs.map(([c]): Reading => [c ? [fraction, 0.3, 190, 0, 0, 0, 0] : 0])
  }
  const custom = { frameErrorPercent: 3, shotErrorPercent: 3 }
  replace(0.03)
  expect(selectShot(s, 0, 'keep')?.moved?.held).toEqual([])
  expect(selectShot(s, 0, custom)?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { frameErrorPercent: 3 })).toBeUndefined()
  expect(selectShot(s, 0, { shotErrorPercent: 3 })).toBeUndefined()
  replace(Math.fround(0.05))
  expect(selectShot(s, 0, { frameErrorPercent: 5, shotErrorPercent: 5 })?.moved?.held).toEqual([])
  replace(0.029)
  const k = readings.outputs.findIndex(([c]) => !!c)
  readings.outputs = readings.outputs.map((o, i) => i === k ? [[0.031, 0.3, 0, 0, 0, 0, 0]] : o)
  const held = selectShot(s, 0, custom)?.moved?.held
  expect(held?.map((h) => h.k)).toEqual([k])
  expect(held?.[0]?.why).toContain('3%')
  expect(selectShot(s, 0, { ...custom, blob: 'shot' })).toBeUndefined()
  expect(selectShot(s, 0, { ...custom, blob: 'keep' })?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { ...custom, shotErrorPercent: 2.9 })).toBeUndefined()
  expect(selectShot(s, 0, { ...custom, heldPercent: 2.5 })?.moved?.held).toHaveLength(1)
  expect(selectShot(s, 0, { ...custom, heldPercent: 2.49 })).toBeUndefined()
  expect(selectShot(s, 0, { ...custom, heldPercent: 0, fallback: false })?.moved?.held).toHaveLength(1)
})

it('allows exact reversal limits per shot and per change, each change alone or only in a shot over the limit', () => {
  const s = attempt([])
  const r = s.moved!.readings!
  r.changes = [[4, 100, 3], [5, 100, 3]]
  expect(selectShot(s, 0, { reversedPercent: 3 })?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { reversedPercent: 2.99 })?.moved?.held).toHaveLength(6)
  expect(selectShot(s, 0, { reversedPercent: 2.99, dragged: 'shot' })).toBeUndefined()
  expect(selectShot(s, 0, { reversedPercent: 2.99, dragged: 'keep' })?.moved?.held).toEqual([])
  r.changes = [[4, 100, 29], [5, 100, 29], [8, 400, 0]]
  expect(selectShot(s, 0, {})?.moved?.held).toHaveLength(6)
  expect(selectShot(s, 0, { dragEverywhere: false })?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { reversedPercent: 29 })?.moved?.held).toEqual([])
})

it('keeps a checked pan despite both independent motion and unsupported pixels only on explicit override', () => {
  const s = { ...attempt([], 0, true), independentShare: 0.0291, autoRefusal: 'layers are switched off: 2.91%' }
  const readings = s.tried!.readings
  readings.outputs = readings.outputs.map(([c]): Reading => [c ? [0.04, 0.3, 190, 0, 0, 0, 0] : 0])
  expect(selectShot(s, 0, 'keep')?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { ...keepChecks, independentPercent: 3 })).toBeUndefined()
  expect(selectShot(s, 0, { ...keepChecks, shotErrorPercent: 4 })).toBeUndefined()
  expect(selectShot(s, 0, { ...keepChecks, independentPercent: 3, shotErrorPercent: 4 })?.moved?.held).toEqual([])
  readings.faults = [[1, 'bad pair']]
  expect(selectShot(s, 0, 'keep')).toBeUndefined()
})

it('never admits extra motion in Auto, Strict or default custom checks after a switch', () => {
  const s = { ...attempt([]), independentShare: 0.03, autoRefusal: '3.00% of the frame holds still' }
  expect(selectShot(s, 0, 'keep')?.moved).toBeDefined()
  for (const mode of ['auto', 'original', 'strict', {}, { independentPercent: 2.99 }] as const) {
    expect(selectShot(s, 0, mode)).toBeUndefined()
  }
  expect(selectShot(s, 0, { independentPercent: 3 })?.moved).toBeDefined()
  const normal = { ...attempt([]), independentShare: 0.001 }
  expect(selectShot(normal, 0, { independentPercent: 0 })).toBeUndefined()
  expect(selectShot(normal, 0, { independentPercent: 0.1 })?.moved).toBeDefined()
})

it('leaves a shot with a homography on the video in every mode', () => {
  const s = attempt([])
  s.moved!.tracks = [{ model: 'homography', support: 1, size: [1080, 1920], frames: 20 }]
  for (const mode of ['auto', 'strict', 'keep', {}] as const) expect(selectionOf(s, 0, mode)).toEqual({ reason: 'unsupported transform' })
})

it('refuses in Strict a shot taken back over all its changes, though no change alone is', () => {
  const s = attempt([])
  s.moved!.readings!.changes = [4, 5, 6, 7, 8, 9, 10].map((m) => [m, 8, 2])
  expect(selectShot(s, 0, 'auto')?.moved?.held).toEqual([])
  expect(selectShot(s, 0, 'strict')).toBeUndefined()
})

const records = films()
const custom = { edge: 'keep', stuck: 'shot', dragged: 'shot', torn: 'skip', blob: 'skip', carried: 'keep', edgeDepth: 12, fallback: false } as const

it('decides the 283 attempts of seven episodes by the reference\'s policy as the reference did', () => {
  let attempts = 0
  for (const s of records.flatMap((film) => film.shots)) {
    const m = s.moved ?? s.tried
    if (!m) continue
    attempts++
    const count = s.frames[1] - s.frames[0] + 1, inputs = inputsOf(m.readings!, instantsOf(s.frames[0], s.first, s.outputs, [2, 5]), count)
    const got = decideShot({ count, tau: m.readings!.tau!, inputs }, DEFAULT)
    expect(got.verdict === 'moved' ? got.held.map(({ k, t, why }) => ({ k, t, why })) : undefined).toEqual(s.moved?.held)
  }
  expect(attempts).toBe(283)
})

it.for([
  ['auto', 241, 915], [{}, 254, 1138], ['strict', 179, 0], ['keep', 266, 0], [keepChecks, 266, 0], ['original', 0, 0],
  [{ edgeDepth: 1 }, 250, 1925], [{ edgeDepth: 8 }, 254, 1221], [custom, 202, 37],
] as const)('decides them again in another mode, %j', ([mode, converted, skipped]) => {
  let attempts = 0, moved = 0, held = 0
  for (const film of records) {
    for (const s of film.shots) {
      if (!s.moved && !s.tried) continue
      attempts++
      const offset = s.frames[0] > 0 ? 1 : 0
      const got = selectShot({ ...s, frames: [s.frames[0] - offset, s.frames[1] - offset] }, offset, mode)
      if (!got) continue
      moved++
      held += got.moved!.held!.length
    }
  }
  expect([attempts, moved, held]).toEqual([283, converted, skipped])
})
