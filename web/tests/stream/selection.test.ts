import type { CadenceMode } from '../../src/stream/messages.ts'
import type { Reading, Shot } from '../../src/record/index.ts'

import { expect, it } from 'vite-plus/test'
import { decidedShots, START } from '../../src/play/setting.ts'
import { outputsIn, parse } from '../../src/record/index.ts'
import { instantsOf } from '../../src/record/timeline.ts'
import { playbackShot, selectShot } from '../../src/stream/selection.ts'
import { REAL_GOLDEN } from '../gate/policy-real.ts'
import { recordsOf } from '../readings.ts'

const keepChecks = { edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' } as const

const attempt = (flags: number[], offset = 0, refused = false): Shot => {
  const frames: [number, number] = [11, 30]
  const span = outputsIn(frames[0] + offset, frames[1] + offset, 48 + offset, [2, 5])
  const times = instantsOf(frames[0] + offset, span.first, span.outputs, [2, 5])
  const outputs = times.map((t, k): Reading => {
    const c = Number.isInteger(t) ? 0 : [0, 0.3, 0, 0, 0, 0, 0] as const
    return flags.includes(k) ? [c, [17, 25, 9]] : [c]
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

it('uses the very same checked instants across settings, including after a seek to an odd frame', () => {
  const offset = 26949
  const s = attempt([5, 9], offset)
  const pick = (mode: CadenceMode) => selectShot(s, offset, mode)
  expect(pick('auto')?.moved?.held?.map((h) => h.k)).toEqual([5, 9])
  expect(pick('strict')).toBeUndefined()
  expect(pick('original')).toBeUndefined()
  expect(pick({ edge: 'shot' })).toBeUndefined()
  expect(pick('keep')?.moved?.held).toEqual([])
  expect(pick({ edgeDepth: 10 })?.moved?.held).toEqual([])
  expect(pick({ edgeDepth: 9 })?.moved?.held?.map(({ k, t }) => [k, t])).toEqual(s.moved!.held!.map(({ k, t }) => [k, t]))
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

it('holds a drawing carried by over 16 pixels in every mode that asks, as Auto’s own checks do', () => {
  const s = attempt([]), readings = s.moved!.readings!, at = [6, 16]
  const carry = (n: number) => { readings.outputs = readings.outputs.map(([c], k): Reading => [c && [0, 0.3, 0, 0, 0, at.includes(k) ? n : 0, 0]]) }
  const pick = (mode: CadenceMode) => selectShot(s, 0, mode)?.moved?.held?.map((h) => h.k)
  carry(17)
  expect([pick({}), pick('keep'), pick({ carried: 'keep' }), pick({ carried: 'shot' })]).toEqual([at, [], [], undefined])
  carry(16)
  expect([pick({}), pick({ carried: 'shot' })]).toEqual([[], []])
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

it('allows exact reversal limits per shot and per change, with and without a second pass', () => {
  const s = attempt([])
  const r = s.moved!.readings!
  r.changes = [[4, 100, 3]]
  expect(selectShot(s, 0, { reversedPercent: 3 })?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { reversedPercent: 2.99 })?.moved?.held).toHaveLength(4)
  expect(selectShot(s, 0, { reversedPercent: 2.99, dragged: 'shot' })).toBeUndefined()
  expect(selectShot(s, 0, { reversedPercent: 2.99, dragged: 'keep' })?.moved?.held).toEqual([])
  r.changes = [[4, 100, 29], [8, 200, 0]]
  expect(selectShot(s, 0, {})?.moved?.held).toEqual([])
  expect(selectShot(s, 0, { dragEverywhere: true })?.moved?.held).toHaveLength(4)
  expect(selectShot(s, 0, { dragEverywhere: true, reversedPercent: 29 })?.moved?.held).toEqual([])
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

const records = REAL_GOLDEN ? recordsOf(REAL_GOLDEN) : []

it.skipIf(!records.length)('matches the reference player on all 283 attempts at their original instants', () => {
  const custom = { edge: 'keep', stuck: 'shot', dragged: 'shot', torn: 'skip', blob: 'skip', carried: 'keep' } as const
  const modes = [
    ['auto', START],
    ['strict', { ...START, value: 'whole' }],
    [keepChecks, { ...START, value: 'keep' }],
    ['original', { ...START, value: 'none' }],
    [{ edgeDepth: 1 }, { ...START, value: 'each', deep: 1 }],
    [{ ...custom, edgeDepth: 12, fallback: false }, { value: 'each', acts: custom, deep: 12, fallback: false }],
  ] as const
  const counts = modes.map((): [number, number] => [0, 0])
  const display = { additional: 0, whole: 0 }
  let attempts = 0
  for (const record of records) {
    const film = parse(record.json)
    const comparisons = modes.map(([, values]) => decidedShots(film, values).shots)
    for (const [j, s] of film.shots.entries()) {
      if (!s.moved?.readings && !s.tried) continue
      attempts++
      const offset = s.frames[0] > 0 ? 1 : 0
      const shifted: Shot = { ...s, frames: [s.frames[0] - offset, s.frames[1] - offset] }
      // The offline player's Keep still applies the shot average. Live Keep also overrides that limit.
      const kept = selectShot(shifted, offset, 'keep')
      const explicit = selectShot(shifted, offset, { ...keepChecks, shotErrorPercent: 100, independentPercent: 100 })
      expect(kept?.moved?.held ?? null).toEqual(explicit?.moved?.held ?? null)
      for (const [i, [mode]] of modes.entries()) {
        const reference = comparisons[i]![j]!.moved
        const active = selectShot(shifted, offset, mode)
        expect(active?.moved?.held ?? null).toEqual(reference?.held ?? null)
        expect(!!active).toBe(!!reference)
        if (active) {
          counts[i]![0]++
          counts[i]![1] += active.moved!.held?.length ?? 0
          if (mode === 'auto') {
            const planned = playbackShot(active)
            const checked = active.moved!.held ?? []
            if (!planned) display.whole++
            else {
              const holds = new Set(planned.moved!.held?.map((h) => h.k))
              expect(planned.moved!.held).toEqual(active.moved!.held)
              for (const k of planned.sourceHolds ?? []) expect(holds.has(k)).toBe(true)
            }
            display.additional += (planned ? planned.moved!.held?.length ?? 0 : active.outputs) - checked.length
          }
        }
      }
    }
  }
  expect(attempts).toBe(283)
  expect(counts.slice(0, 4)).toEqual([[241, 915], [179, 0], [266, 0], [0, 0]])
  expect(display).toEqual({ additional: 0, whole: 0 })
}, 60_000)
