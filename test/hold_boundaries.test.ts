import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { type Entry } from './extract.ts'
import { raster, writeImage } from './wasm.ts'
import { type BaselineTrack, constrainHolds, loadBaselineTracks } from './hold_boundaries.ts'
const entry = (frame: number, x = 0, width = 4): Entry => { const mask = raster(4, width, 1, Uint8Array); mask.data.fill(1); return { frame, x, y: 0, width, height: 4, mask } }
const track = (layer: number, states: Record<number, number>, x = 0, width = 4): BaselineTrack => ({ layer, states: new Map(Object.entries(states).map(([frame, state]) => [Number(frame), state])), entries: new Map(Object.keys(states).map(frame => [Number(frame), entry(Number(frame), x, width)])) })
test('baseline drawing changes split long holds without joining existing boundaries', () => {
  const baseline = track(7, { 0: 0, 1: 0, 2: 1, 3: 1 }), entries = [0, 1, 2, 3].map(i => entry(i))
  const result = constrainHolds(entries, [[0, 1, 2, 3]], [baseline]); assert.deepEqual(result.runs, [[0, 1], [2, 3]]); assert.equal(result.report.baseline_layer, 7)
  assert.deepEqual(constrainHolds(entries, [[0], [1], [2, 3]], [baseline]).runs, [[0], [1], [2, 3]])
})
test('reordered tracks match mask pixels rather than layer identifiers', () => {
  const left = track(8, { 0: 0, 1: 1 }), right = track(3, { 0: 0, 1: 0 }, 20)
  for (const baseline of [[left, right], [right, left]]) { const result = constrainHolds([entry(0, 20), entry(1, 20)], [[0, 1]], baseline); assert.deepEqual(result.runs, [[0, 1]]); assert.equal(result.report.baseline_layer, 3) }
})
test('new visibility and gaps cannot bridge drawings or reused states', () => {
  const result = constrainHolds([14, 15, 16].map(i => entry(i)), [[14, 15, 16]], [track(4, { 14: 0, 16: 1 })])
  assert.deepEqual(result.runs, [[14], [15], [16]]); assert.deepEqual(result.report.new_visibility_frames, [15])
  assert.deepEqual(constrainHolds([0, 1, 3, 4].map(i => entry(i)), [[0, 1, 3, 4]], [track(1, { 0: 0, 1: 0, 3: 0, 4: 0 })]).runs, [[0, 1], [3, 4]])
  assert.deepEqual(constrainHolds([entry(0), entry(2)], [[0, 2]], [track(1, { 0: 0, 1: 1, 2: 0 })]).runs, [[0], [2]])
  assert.deepEqual(constrainHolds([0, 1, 2, 3, 4, 5].map(i => entry(i)), [[0, 1, 2, 3, 4, 5]], [track(1, { 2: 0, 3: 0 })]).runs, [[0], [1], [2, 3], [4], [5]])
})
test('touching boxes without silhouette overlap cannot establish identity', () => {
  const baseline = track(1, { 0: 0, 1: 0 }), entries = [entry(0), entry(1)]
  for (const e of baseline.entries.values()) e.mask.data.forEach((_, i) => { e.mask.data[i] = Number(i % 4 < 2) })
  for (const e of entries) e.mask.data.forEach((_, i) => { e.mask.data[i] = Number(i % 4 >= 2) })
  assert.equal(constrainHolds(entries, [[0, 1]], [baseline]).report.status, 'unmatched')
})
test('merged characters and identity switches remain ambiguous, including a small competitor', () => {
  const result = constrainHolds([entry(0, 0, 22), entry(1, 0, 22)], [[0, 1]], [track(1, { 0: 0, 1: 0 }, 0, 20), track(2, { 0: 0, 1: 1 }, 20, 2)])
  assert.deepEqual(result.runs, [[0], [1]]); assert.equal(result.report.status, 'ambiguous'); assert.equal(result.report.baseline_layer, null)
  assert.equal(constrainHolds([entry(0), entry(1), entry(2, 20), entry(3, 20)], [[0, 1, 2, 3]], [track(1, { 0: 0, 1: 0 }), track(2, { 2: 0, 3: 0 }, 20)]).report.status, 'ambiguous')
})
test('unrelated boundaries are ignored and identity needs majority overlap in both directions', () => {
  assert.deepEqual(constrainHolds([0, 1, 2].map(i => entry(i)), [[0, 1, 2]], [track(2, { 0: 0, 1: 1, 2: 2 }, 40), track(4, { 0: 0, 1: 0, 2: 0 })]).runs, [[0, 1, 2]])
  assert.equal(constrainHolds([entry(0), entry(1)], [[0, 1]], [track(1, { 0: 0, 1: 0 }, 0, 20)]).report.status, 'unmatched')
  assert.equal(constrainHolds([entry(0, 0, 5), entry(1, 0, 5)], [[0, 1]], [track(1, { 0: 0, 1: 0 })]).report.status, 'matched')
})
test('invalid partitions, duplicate identities and nonbinary masks are refused without mutating inputs', () => {
  const entries = [entry(0), entry(1)]
  for (const runs of [[[0]], [[0, 0, 1]], [[1, 0]], [[0], [], [1]], [[0, 1, 2]], [[false, 1]]]) assert.throws(() => constrainHolds(entries, runs as number[][], []))
  assert.throws(() => constrainHolds([entry(0), entry(0)], [[0]], []), /One entry/)
  const baseline = track(1, { 0: 0 }); assert.throws(() => constrainHolds([entry(0)], [[0]], [baseline, baseline]), /Unique/)
  const before = entries.map(e => e.mask.data.slice()), runs = [[0, 1]], result = constrainHolds(entries, runs, [])
  assert.deepEqual(runs, [[0, 1]]); entries.forEach((e, i) => assert.deepEqual(e.mask.data, before[i])); assert.equal(result.report.singleton_fallback, true)
  entries[0].mask.data[0] = 255; assert.throws(() => constrainHolds(entries, runs, []), /binary/)
})
test('baseline reader clips actual 16-bit alpha and rejects missing alpha', () => {
  const root = mkdtempSync(join(tmpdir(), 'cadence-hold-test-'))
  try {
    const rgba = raster(3, 4, 4, Uint16Array); rgba.data.fill(65535); rgba.data[3] = 0; writeImage(join(root, 'drawing.png'), rgba)
    writeFileSync(join(root, 'layers.json'), JSON.stringify({ size: [5, 4], frames: 3, layers: [{ layer: 9, states: 1, files: ['drawing.png'], placements: [{ frame: 0, state: 0, x: 1, y: 1 }, { frame: 2, state: 0, x: -2, y: 0 }] }] }))
    const loaded = loadBaselineTracks(root); assert.equal(loaded[0].layer, 9); assert.deepEqual(loaded[0].states, new Map([[0, 0], [2, 0]])); assert.equal(loaded[0].entries.get(0)!.mask.data.reduce((a, b) => a + b), 11); assert.equal(loaded[0].entries.get(2)!.width, 2); assert.equal(loaded[0].entries.get(2)!.mask.data.reduce((a, b) => a + b), 6)
    writeImage(join(root, 'drawing.png'), raster(3, 4, 3, Uint8Array)); assert.throws(() => loadBaselineTracks(root), /RGBA/)
  } finally { rmSync(root, { recursive: true, force: true }) }
})
