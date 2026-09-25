import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { cameraPath, worldAtlas } from '../src/pixel-drawings.ts'
import type { MeasuredEvidence } from '../src/pixel-layers.ts'
import { dumpEvidence, loadEvidence } from './evidence-dump.ts'

test('a dumped evidence reloads with its others masks, so a reuse run clears what the full run cleared', async () => {
  // Without the masks, other layers' pixels (street-busy's forest) enter the first silhouettes: 92,608 more
  // pixels at frame 8 in a reuse run than in the full run it reused.
  const camera = cameraPath(40, 30, [{ dx: -1.5, dy: 0 }, { dx: -1.5, dy: 0 }]), atlas = worldAtlas(camera), packed = Math.ceil(40 * 30 / 8)
  const pair = (seed: number) => ({ indices: Uint32Array.from([seed, seed + 7, seed + 90]), flags: Uint8Array.from([1, 2, 5]), before: Uint8Array.from([10, 20, 30]), after: Uint8Array.from([40, 50, 60]) })
  const mask = (seed: number) => Uint8Array.from({ length: packed }, (_, k) => (k * 37 + seed) & 255)
  const evidence: MeasuredEvidence = { camera, atlas, dilation: 1, inkDilation: 0, pairs: [pair(3), pair(11)], summaries: [], options: {} as MeasuredEvidence['options'], others: [mask(1), mask(2)], othersBackward: [mask(3), mask(4)] }
  const dir = await mkdtemp(join(tmpdir(), 'cadence-dump-'))
  try {
    await dumpEvidence(dir, evidence)
    const loaded = await loadEvidence(dir, camera)
    assert.deepEqual(loaded.pairs, evidence.pairs)
    assert.deepEqual(loaded.others, evidence.others)
    assert.deepEqual(loaded.othersBackward, evidence.othersBackward)
    assert.deepEqual(loaded.atlas, atlas)
  } finally { await rm(dir, { recursive: true }) }
})
