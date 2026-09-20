import { test } from 'node:test'
import assert from 'node:assert/strict'
import { raster, crop } from './wasm.ts'
import { type Entry } from './extract.ts'
import { type Move } from './playground.ts'
import { GeometryRefusal, integerFit, statesInFittedCoordinates, type GeometryOptions } from './state_geometry.ts'

function fixture(xs: number[], width = 40, spriteWidth = 8) {
  const sprite = raster(8, spriteWidth, 3, Uint16Array)
  for (let i = 0; i < sprite.data.length; i++) sprite.data[i] = (30 + (i * 73 + i * i * 19) % 200) * 257
  const entries: Entry[] = []
  const frames = xs.map((x, frame) => {
    const image = raster(24, width, 3, Uint16Array), left = Math.max(0, x), right = Math.min(width, x + spriteWidth)
    for (let y = 0; y < 8; y++) for (let px = left; px < right; px++) for (let c = 0; c < 3; c++) image.data[((y + 8) * width + px) * 3 + c] = sprite.data[(y * spriteWidth + px - x) * 3 + c]
    const mask = raster(8, right - left, 1, Uint8Array); mask.data.fill(1)
    entries.push({ frame, x: left, y: 8, width: right - left, height: 8, mask })
    return image
  })
  const spots: Move[] = xs.map(() => [0, 0])
  const run = (options: GeometryOptions = {}) => statesInFittedCoordinates(frames, entries, [xs.map((_, i) => i)], spots, { search: 6, maxWrong: 0, ...options })
  return { frames, entries, spots, sprite, run }
}
const halfMasks = (entries: Entry[]) => {
  entries[0].mask.data.forEach((_, p, data) => { if (p % 8 >= 4) data[p] = 0 })
  entries[1].mask.data.forEach((_, p, data) => { if (p % 8 < 4) data[p] = 0 })
}

test('fitted held art keeps one exact source crop and integer placements', () => {
  const f = fixture([8, 10, 12]), result = f.run()
  assert.deepEqual(result.refusals, []); assert.equal(result.states.length, 1)
  assert.deepEqual(result.states[0][0], f.sprite)
  assert.deepEqual(result.placements.map(p => p.x), [8, 10, 12])
})
test('fractional camera seeds do not displace pooled silhouette edges', () => {
  const f = fixture([8, 8]); f.spots[1][0] = .51
  f.entries[0].mask.data.forEach((_, p, data) => { if (p % 8 === 7) data[p] = 0 })
  const result = f.run()
  assert.deepEqual(result.refusals, []); assert.deepEqual(result.states[0][0], f.sprite)
  assert.ok(result.states[0][1].data.every(Boolean)); assert.deepEqual(result.placements.map(p => p.x), [8, 8])
})
test('complementary masks converge through fitted translations without modifying inputs', () => {
  const f = fixture([8, 9]); halfMasks(f.entries)
  const before = f.entries.map(e => e.mask.data.slice()), result = f.run()
  assert.deepEqual(result.refusals, []); assert.deepEqual(result.states[0][0], f.sprite)
  assert.equal(result.states[0][1].data.reduce((sum, v) => sum + v, 0), 64)
  assert.ok(result.diagnostics[0].rounds >= 2)
  f.entries.forEach((e, i) => assert.deepEqual(e.mask.data, before[i]))
})
test('expanding alpha cannot hide a distinct drawing', () => {
  const f = fixture([8, 9]); halfMasks(f.entries)
  for (let y = 8; y < 16; y++) for (let x = 13; x < 17; x++) for (let c = 0; c < 3; c++) { const p = (y * 40 + x) * 3 + c; f.frames[1].data[p] = 65535 - f.frames[1].data[p] }
  const result = f.run()
  assert.deepEqual(result.states, []); assert.deepEqual(result.refusals[0].run, [0, 1])
})
test('entering art chooses a complete later source and permits clipped placements', () => {
  const f = fixture([-4, -2, 0]), result = f.run()
  assert.deepEqual(result.refusals, []); assert.equal(result.diagnostics[0].home, 2)
  assert.deepEqual(result.states[0][0], f.sprite); assert.deepEqual(result.placements.map(p => p.x), [-4, -2, 0])
})
test('geometry refuses a pooled silhouette that no original contains', () => {
  const result = fixture([-4, -1], 8, 12).run()
  assert.deepEqual(result.states, []); assert.deepEqual(result.refusals[0].run, [0, 1])
})
test('integer fitting refuses exact placement ties and invisible search regions', () => {
  const frame = raster(20, 20, 3, Uint8Array); frame.data.fill(50)
  const alpha = raster(4, 4, 1, Uint8Array); alpha.data.fill(1)
  const rgb = crop(frame, 5, 5, 4, 4)
  assert.throws(() => integerFit(frame, rgb, alpha, 5, 5, { search: 2 }), { name: 'GeometryRefusal', message: 'ambiguous integer placement' })
  assert.throws(() => integerFit(frame, rgb, alpha, 500, 500), GeometryRefusal)
  alpha.data[0] = 255
  assert.throws(() => integerFit(frame, rgb, alpha, 5, 5), /binary alpha/)
})
test('nonconverged pooling is refused without emitting a provisional state', () => {
  const f = fixture([8, 9]); halfMasks(f.entries)
  const result = f.run({ maxRounds: 1 })
  assert.deepEqual(result.states, [])
  assert.ok(result.refusals[0].attempts.every(a => a.reason === 'mask and placement did not converge'))
})
test('singleton geometry preserves the raw rectangle including transparent margins', () => {
  const f = fixture([8]); f.entries[0].mask.data.forEach((_, p, data) => { if (p % 8 === 7) data[p] = 0 })
  const result = f.run()
  assert.deepEqual(result.states[0][0], f.sprite); assert.deepEqual(result.states[0][1], f.entries[0].mask)
  assert.equal(result.placements[0].x, 8); assert.equal(result.diagnostics[0].rounds, 0)
})
test('an explicit whole-pixel identity budget can replace the fractional budget', () => {
  const f = fixture([8, 9])
  for (let c = 0; c < 3; c++) { const p = (10 * 40 + 11) * 3 + c; f.frames[1].data[p] = 65535 - f.frames[1].data[p] }
  assert.deepEqual(f.run({ maxWrong: 1, maxWrongFraction: null }).refusals, [])
})
test('geometry rejects invalid run membership, entry masks and nonfinite settings', () => {
  const f = fixture([8, 9])
  for (const runs of [[[0], [0]], [[0, 2]], [[]]]) assert.throws(() => statesInFittedCoordinates(f.frames, f.entries, runs, f.spots))
  assert.throws(() => f.run({ ambiguityCodes: NaN })); assert.throws(() => f.run({ search: .5 }))
  f.entries[0].mask.data[0] = 255; assert.throws(() => f.run())
})
