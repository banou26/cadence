import type { CadenceMode } from '../../src/stream/messages.ts'
import type { Reading, Shot } from '../../src/record/index.ts'

import { expect, it } from 'vite-plus/test'
import { decideShot, DEFAULT } from '../../src/gate/policy.ts'
import { inputsOf, outputsIn } from '../../src/record/index.ts'
import { checkedAt, instantsOf, stepAt, timeOf } from '../../src/record/timeline.ts'
import { heldAtJoint } from '../../src/stream/pieces.ts'
import { displayChoice, playbackShot, selectionOf, selectShot, thinned } from '../../src/stream/selection.ts'
import { films } from '../cases.ts'

const keepChecks = { edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' } as const

const attempt = (flags: number[], offset = 0, refused = false, step = stepAt(60)): Shot => {
  const frames: [number, number] = [11, 30]
  const span = outputsIn(frames[0] + offset, frames[1] + offset, 48 + offset, step)
  const times = instantsOf(frames[0] + offset, span.first, span.outputs, step)
  const outputs = times.map((t, k): Reading => {
    const c = Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0] as const
    return flags.includes(k) ? [c, [17, 25, 16]] : [c]
  })
  const data = { tracks: [], lead: 0, tau: 0.02, readings: { tau: 5, outputs, changes: [], changes60: [] } }
  return refused ? { ...span, step, frames, verdict: 'repeat', tried: data }
    : { ...span, step, frames, verdict: 'moved', moved: { ...data, held: flags.map((k) => ({ k, t: times[k]!, why: 'edge' })) } }
}

it('keeps a required redraw in permissive modes while releasing an ordinary hold', () => {
  const shot = attempt([1, 2])
  shot.moved!.held![0]!.required = true
  for (const mode of ['keep', { ...keepChecks, fallback: false }] as const) {
    const plan = selectShot(shot, 0, mode)
    expect(plan?.moved?.held?.map(h => h.k)).toEqual([1])
  }
})

it('preserves a required redraw at the even poses of a 120 to 60 fallback', () => {
  const entry = attempt([], 0, false, stepAt(120))
  const times = instantsOf(entry.frames[0], entry.first, entry.outputs, entry.step)
  const k = 9 - ((entry.first + 9) % 2)
  entry.moved!.held = [{ k, t: times[k]!, why: 'redraw', required: true }]
  expect(selectShot(entry, 0, 'strict')).toBeUndefined()
  expect(displayChoice(entry, entry, 0, 'strict', stepAt(60)).shot).toBeUndefined()
  entry.moved!.held[0]!.k = k + 1
  entry.moved!.held[0]!.t = times[k + 1]!
  expect(selectShot(entry, 0, 'strict')?.step).toEqual(stepAt(60))
})

it.for([1, -3])('thins required holds by movie position from %i', first => {
  const entry = attempt([], 0, false, stepAt(120))
  entry.first = first
  entry.outputs = 4
  entry.moved!.held = [{ k: 3, t: timeOf(first + 3, entry.step), why: 'redraw', required: true }]
  const half = thinned(entry, stepAt(60))
  expect(half.moved!.held).toEqual([{ ...entry.moved!.held[0], k: 1 }])
  const fourth = thinned(half, stepAt(30))
  expect(fourth).toEqual(thinned(entry, stepAt(30)))
  expect(fourth.moved!.held).toEqual([{ ...entry.moved!.held[0], k: 0 }])
})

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

it.for([[36, 3, 8], [48, 4, 10], [60, 4, 9], [120, 4, 9]] as const)('uses the very same checked instants across settings, including after a seek to an odd frame, at %i pictures a second', ([rate, ...flags]) => {
  const offset = 26949
  const s = attempt(flags, offset, false, checkedAt(stepAt(rate)))
  const pick = (mode: CadenceMode) => selectShot(s, offset, mode)
  expect(pick('auto')?.moved?.held?.map((h) => h.k)).toEqual(flags)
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

it.for([30, 36, 40, 60] as const)('checks the retained fraction and mean at %i pictures a second', (rate) => {
  const step = rate === 60 ? stepAt(120) : checkedAt(stepAt(rate))
  const target = stepAt(rate), stride = target[0] / step[0], offset = 26949
  const entry = attempt([], offset, false, step)
  const readings = entry.moved!.readings!
  const slots = readings.outputs.flatMap(([c], k) => c && (entry.first + k) % stride === 0 ? [k] : [])
  const show = (mode: CadenceMode) => displayChoice(selectShot(entry, offset, mode)!, entry, offset, mode, target)
  readings.outputs = readings.outputs.map(([c], k): Reading => !c ? [0] : [[slots.includes(k) ? 0.018 : 0, 0.3, 0, 0, 0, 0, 0]])
  for (const mode of ['auto', 'strict', {}] as const) expect(show(mode).reason).toContain('made up 1.80%')
  expect(show({ shotErrorPercent: 1.8 }).shot).toBeDefined()
  expect(show('keep').shot).toBeDefined()
  const flags = slots.slice(0, Math.floor(slots.length / 2) + 1)
  readings.outputs = readings.outputs.map(([c], k): Reading => !c ? [0] : [[0, 0.3, 0, 0, 0, 0, 0], flags.includes(k) ? [17, 25, 16] : 0])
  entry.moved!.held = flags.map((k) => ({ k, t: timeOf(entry.first + k, step) - (11 + offset), why: 'guard' }))
  expect(show('auto').reason).toContain(`${flags.length} of its ${slots.length}`)
  expect(show({}).shot).toBeUndefined()
  expect(show({ fallback: false }).shot!.moved!.held).toHaveLength(flags.length)
  expect(show({ edgeDepth: 17 }).shot!.moved!.held).toEqual([])
  expect(show('keep').shot!.moved!.held).toEqual([])
})

it.for([30, 36, 40, 48, 60, 120] as const)('separates required join holds from missing readings at %i fps', (rate) => {
  const target = stepAt(rate), step = rate === 60 ? stepAt(120) : checkedAt(target)
  const entry = attempt([], 0, false, step), stride = target[0] / step[0]
  const first = Math.ceil(entry.first / stride)
  const k = first % target[1] ? first : first + 1
  for (const mode of ['keep', keepChecks] as const) {
    const initial = selectShot(entry, 0, mode)!
    const joined = heldAtJoint(initial, { frame: 11, held: [k * stride] }, 0)
    const result = displayChoice(joined, entry, 0, mode, target, true)
    expect(result.shot?.moved?.held).toEqual([{ k: k - first, t: timeOf(k, target) - 11, why: 'motions disagree at the join' }])
    const bad = attempt([], 0, false, step)
    bad.moved!.readings!.faults = [[k * stride - entry.first, 'bad pair']]
    expect(displayChoice(joined, bad, 0, mode, target, true).shot).toBeUndefined()
  }
})

it('keeps the selected reversal holds when a 120 check plays its 60 fallback at 30', () => {
  const offset = 17, step = stepAt(120), entry = attempt([], offset, true, step)
  const sixty = thinned(attempt([], offset, false, step), stepAt(60))
  const times = instantsOf(11 + offset, sixty.first, sixty.outputs, sixty.step)
  const k = times.findIndex((t, i) => i > 2 && !Number.isInteger(t) && (sixty.first + i) % 2 === 0)
  const mark = { k, t: times[k]!, why: 'measured reversal' }
  sixty.moved!.held = [mark, { ...mark, why: 'later reason' }]
  const few = displayChoice(sixty, entry, offset, 'auto', stepAt(30)).shot!
  expect(few.moved!.held).toEqual([{ ...mark, k: (sixty.first + k) / 2 - few.first }])
  expect(displayChoice(sixty, entry, offset, 'auto', stepAt(60)).shot).toBe(sixty)
  expect(sixty.moved!.held).toHaveLength(2)
})

it('keeps the measured reversal and adds the step back next to it on the displayed grid', () => {
  const step = stepAt(60), span = outputsIn(0, 15, 16, step)
  const times = instantsOf(0, span.first, span.outputs, step)
  const readings = times.map((t): Reading => Number.isInteger(t) ? [0] : [[0, 0.3, 0, 0, 0, 0, 0]])
  const matrices = Float64Array.from(Array.from({ length: 16 }, (_, n) => [1, 0, 9 * (n - n % 2), 0, 1, 0, 0, 0, 1]).flat())
  const entry: Shot = { ...span, frames: [0, 15], step, verdict: 'moved', moved: {
    tracks: [{ frames: 16, model: 'translation', support: 1, size: [1080, 1920], matrices }], lead: 0, tau: 0.02,
    readings: { tau: 5, outputs: readings, changes: [] }, held: [{ k: 4, t: 1.6, why: 'measured reversal' }],
  } }
  const full = selectShot(entry, 0, 'auto')!
  expect(displayChoice(full, entry, 0, 'auto', stepAt(30)).shot!.moved!.held).toEqual([
    { k: 2, t: 1.6, why: 'measured reversal' }, { k: 3, t: 2.4, why: expect.stringContaining('step back') },
  ])
  expect(full.moved!.held).toEqual([{ k: 4, t: 1.6, why: 'measured reversal' }])
})

it('rejects a display rate whose poses do not belong to the checked grid', () => {
  const shot = attempt([], 0, false, stepAt(60))
  expect(() => thinned(shot, stepAt(48))).toThrow(RangeError)
  expect(() => thinned(shot, stepAt(36))).toThrow(RangeError)
})

it.for([
  { checks: 120, pictures: 120, every: 1 }, { checks: 120, pictures: 60, every: 2 }, { checks: 120, pictures: 40, every: 3 },
  { checks: 120, pictures: 30, every: 4 }, { checks: 60, pictures: 60, every: 1 }, { checks: 60, pictures: 30, every: 2 },
  { checks: 48, pictures: 48, every: 1 }, { checks: 36, pictures: 36, every: 2 },
  // Checked for 60 alone, it has nothing finer, and 30 where 40 were asked for.
  { checks: 60, pictures: 120, every: 1 }, { checks: 60, pictures: 40, every: 2 },
] as const)('shows $pictures pictures a second of a shot checked for $checks, one of every $every', ({ checks, pictures, every }) => {
  const own = checkedAt(stepAt(checks))
  for (const offset of [0, 1, 2, 3, 26949]) {
    const shot = attempt([0, 1, 6, 7, 8, 11, 17, 18, 24], offset, false, own)
    const few = thinned(shot, stepAt(pictures)), step = few.step!
    expect(step).toEqual([own[0] * every, own[1]])
    // Just the outputs that a shot measured at that step would have, each hold still at its instant.
    expect([few.first, few.outputs]).toEqual(Object.values(outputsIn(11 + offset, 30 + offset, 48 + offset, step)))
    const held = shot.moved!.held!.filter((h) => (shot.first + h.k) % every === 0)
    expect(few.moved!.held!.map((h) => h.t)).toEqual(held.map((h) => h.t))
    for (const h of few.moved!.held!) expect(timeOf(few.first + h.k, step) - (11 + offset)).toBe(h.t)
    expect(few.moved!.tracks).toBe(shot.moved!.tracks)
    expect(few.frames).toEqual(shot.frames)
  }
})

it.for([3, 4])('keeps whole drawing holds at the same movie instants on the 60 and 30 grids after seek %i', (offset) => {
  const fine = attempt([], offset, false, stepAt(120)), m = fine.moved!, readings = m.readings!
  const times = instantsOf(11 + offset, fine.first, fine.outputs, fine.step)
  const held = times.flatMap((t, k) => Number.isInteger(t) && t >= 2 && t < 6 ? [{ k, t, why: `graphic at ${t}` }] : [])
  m.held = held
  m.zone = new Uint32Array([1])
  readings.faults = held.map(({ k, why }) => [k, why])
  const refused: Shot = { ...fine, verdict: 'repeat', moved: undefined, tried: { ...m, readings } }
  const fallback = selectShot(refused, offset, 'auto')!
  expect(fallback?.step).toEqual(stepAt(60))
  expect(selectShot(fine, offset, 'strict')).toBeUndefined()
  for (const rate of [60, 30] as const) {
    const step = stepAt(rate), { first } = outputsIn(11 + offset, 30 + offset, 48 + offset, step)
    const want = held.flatMap(({ t, why }) => {
      const k = (11 + offset + t) * 5 / step[0] - first
      return Number.isInteger(k) ? [{ k, t, why }] : []
    })
    expect(want).toHaveLength(rate === 60 ? 2 : 1)
    expect(displayChoice(fallback, refused, offset, 'auto', step).shot?.moved?.held).toEqual(want)
    for (const mode of ['auto', 'keep', {}] as const) {
      const all = selectShot(fine, offset, mode)!
      expect(displayChoice(all, fine, offset, mode, step).shot?.moved?.held).toEqual(want)
    }
  }
  const original = readings.faults
  for (const parity of [0, 1]) {
    const k = times.findIndex((t, i) => !Number.isInteger(t) && (fine.first + i) % 2 === parity)
    readings.faults = [...original, [k, 'bad pair']]
    expect(selectShot(refused, offset, 'auto')).toBeUndefined()
  }
  readings.faults = original
  delete readings.changes60
  expect(selectShot(refused, offset, 'auto')).toBeUndefined()
})

it('requires the reversal at the opening of the 60 grid when falling back from 120', () => {
  const step = stepAt(120)
  const times = instantsOf(0, 0, 20, step)
  const outputs = times.map((t, i): Reading => {
    const counts = Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0] as const
    return i === 1 ? [counts, [17, 25, 16]] : [counts]
  })
  const readings = { tau: 5, outputs, changes: [[1, 100, 0], [2, 100, 0]], changes60: [[0, 100, 100], [1, 100, 0], [2, 100, 0]] } as const
  const moved = { tracks: [], lead: 0, tau: 0.02, readings, held: [{ k: 1, t: 0.2, why: 'edge' }] }
  const fine: Shot = { frames: [0, 3], first: 0, outputs: 20, verdict: 'moved', step, moved }
  const verify = (previous: typeof readings.changes60 | []) => {
    const trial = { ...fine, moved: { ...moved, readings: { ...readings, changes60: previous } } }
    return selectShot(trial, 0, 'strict')
  }
  expect(verify([])?.step).toEqual(stepAt(60))
  expect(verify(readings.changes60)).toBeUndefined()
  const accepted = selectShot(fine, 0, 'auto')!
  expect(displayChoice(accepted, fine, 0, 'strict', stepAt(60)).shot).toBeUndefined()
  expect(displayChoice(accepted, fine, 0, { dragged: 'shot' }, stepAt(60)).shot).toBeUndefined()
  const incomplete = { ...fine, moved: { ...moved, readings: { tau: 5, outputs, changes: readings.changes } } }
  expect(selectShot(incomplete, 0, 'strict')).toBeUndefined()
  expect(displayChoice(accepted, incomplete, 0, 'auto', stepAt(60)).shot).toBeUndefined()
})

it.for((['auto', 'strict', {}] as CadenceMode[]).flatMap((mode) => [3, 4].map((offset) => ({ mode, offset }))))(
  'shows 60 pictures a second of a shot that fails at 120 alone ($mode, from drawing $offset)', ({ mode, offset }) => {
  const step = stepAt(120), clean = attempt([], offset, false, step)
  const outputs = Array.from({ length: clean.outputs }, (_, k) => k)
  // Outputs that only 120 has, and that lie between the drawings: more than half of what is not a drawing itself.
  const between = (odd: number) => outputs.filter((k) => (clean.first + k) % 2 === odd && (clean.first + k) % 5)
  const flags = [...between(1), ...between(0).slice(0, 8)].sort((a, b) => a - b)
  const refused = attempt(flags, offset, true, step), few = selectShot(refused, offset, mode)
  if (mode === 'strict') expect(few).toBeUndefined()
  else expect(few).toMatchObject({ ...outputsIn(11 + offset, 30 + offset, 48 + offset, stepAt(60)), step: stepAt(60), moved: { held: Array.from({ length: 8 }, () => ({ why: expect.any(String) })) } })
  if (typeof mode === 'string') expect(selectShot(attempt(between(1), offset, true, step), offset, mode)).toMatchObject({ step: stepAt(60), moved: { held: [] } })
  // The 60 fail as well, or were not all read.
  expect(selectShot(attempt(outputs.filter((k) => (clean.first + k) % 5), offset, true, step), offset, mode)).toBeUndefined()
  const { readings } = refused.tried!
  for (const partial of [{ faults: [[1, 'bad pair']] as [number, string][] }, { outputs: readings.outputs.slice(0, 40) }]) {
    refused.tried!.readings = { ...readings, ...partial }
    expect(selectShot(refused, offset, mode)).toBeUndefined()
  }
  // Nothing is taken from a shot that converts.
  if (mode !== 'strict') expect(selectShot(attempt(between(1).slice(0, 3), offset, false, step), offset, mode)).toMatchObject({ step, outputs: clean.outputs, moved: { held: [{}, {}, {}] } })
})

it.for([36, 48] as const)('has no second decision for a shot that fails at %i pictures a second', (rate) => {
  const step = checkedAt(stepAt(rate)), clean = attempt([], 3, false, step), [, q] = step
  // At 36 that is every second one and one more, so a decision on the others alone would find it good.
  const flags = Array.from({ length: clean.outputs }, (_, k) => k).filter((k) => (clean.first + k) % q && ((clean.first + k) % 2 || k === 3))
  const refused = attempt(flags, 3, true, step)
  for (const mode of ['auto', {}] as CadenceMode[]) expect(selectShot(refused, 3, mode)).toBeUndefined()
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
