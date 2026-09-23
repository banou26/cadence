// Optional cached-footage audit: node --import tsx tests/regional-proximity.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { groupMotionHistories, type MotionHistoryGroups } from '../src/motion-groups.ts'
import type { RegionalTracks } from '../src/regions.ts'

type Snapshot = {
  tracks: RegionalTracks
  families?: MotionHistoryGroups
  motionHistory?: MotionHistoryGroups
  source: unknown
  decode?: string
}
const root = fileURLToPath(new URL('../', import.meta.url))
const output = join(root, 'test/out/layers-market-pan/diagnostics')
const names = ['market-pan-320', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy', 'street-busy']
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const familyLabels = (groups: MotionHistoryGroups) => new Map(groups.families.flatMap(group => group.regionIds.map(id => [id, group.id] as const)))

function checkInvariants(tracks: RegionalTracks, before: MotionHistoryGroups, after: MotionHistoryGroups): void {
  assert.deepEqual(after.families.flatMap(group => group.regionIds).sort((a, b) => a - b),
    tracks.groups.map(group => group.id).sort((a, b) => a - b), 'Region partition changed')
  const evidence = (groups: MotionHistoryGroups) => groups.comparisons.map(({ a, b, overlap, error, maximum, status }) => ({ a, b, overlap, error, maximum, status }))
  assert.deepEqual(evidence(after), evidence(before), 'Velocity/overlap evidence changed')
  const comparisons = new Map(after.comparisons.map(pair => [`${pair.a}:${pair.b}`, pair.status]))
  for (const group of after.families) for (let a = 0; a < group.regionIds.length; a++) {
    for (let b = a + 1; b < group.regionIds.length; b++) {
      assert.equal(comparisons.get(`${group.regionIds[a]}:${group.regionIds[b]}`), 'compatible', 'Unverified pair inside a family')
    }
  }
  assert.deepEqual(after.frames.map(frame => frame.frame), tracks.frames.map(frame => frame.frame))
  for (const [index, frame] of after.frames.entries()) {
    assert.deepEqual(frame.observations.flatMap(observation => observation.cells).sort((a, b) => a - b),
      tracks.frames[index].observations.flatMap(observation => observation.cells).sort((a, b) => a - b), 'Support cells changed')
  }
}

/** Coarse supported-cell transport is a label-stability proxy, not verified correspondence. */
function switches(tracks: RegionalTracks, selected: Set<number>, before: MotionHistoryGroups, after: MotionHistoryGroups) {
  const previousLabels = familyLabels(before), nextLabels = familyLabels(after)
  const columns = Math.ceil(tracks.width / tracks.cellSize), size = tracks.cellSize
  const internal = { compared: 0, before: 0, after: 0 }, anySupportedTarget = { compared: 0, before: 0, after: 0 }
  for (let frame = 0; frame < tracks.frames.length - 1; frame++) {
    const targets = new Map(tracks.frames[frame + 1].observations.flatMap(observation => observation.cells.map(cell => [cell, observation.id] as const)))
    for (const observation of tracks.frames[frame].observations) {
      if (!selected.has(observation.id)) continue
      for (const cell of observation.cells) {
        const left = cell % columns * size, top = Math.floor(cell / columns) * size
        const x = left + Math.min(size, tracks.width - left) / 2 + observation.dx
        const y = top + Math.min(size, tracks.height - top) / 2 + observation.dy
        if (x < 0 || y < 0 || x >= tracks.width || y >= tracks.height) continue
        const target = targets.get(Math.floor(y / size) * columns + Math.floor(x / size))
        if (target === undefined) continue
        const oldSwitch = Number(previousLabels.get(observation.id) !== previousLabels.get(target))
        const newSwitch = Number(nextLabels.get(observation.id) !== nextLabels.get(target))
        anySupportedTarget.compared++; anySupportedTarget.before += oldSwitch; anySupportedTarget.after += newSwitch
        if (selected.has(target)) { internal.compared++; internal.before += oldSwitch; internal.after += newSwitch }
      }
    }
  }
  return { internal, anySupportedTarget }
}

function background(tracks: RegionalTracks, before: MotionHistoryGroups, after: MotionHistoryGroups) {
  const totals = new Map<number, number>()
  for (const frame of tracks.frames) for (const observation of frame.observations) {
    totals.set(observation.id, (totals.get(observation.id) ?? 0) + observation.cells.length)
  }
  const anchor = [...totals].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]?.[0]
  assert(anchor !== undefined, 'Background proxy requires supported regions')
  const previous = before.families.find(group => group.regionIds.includes(anchor))!
  const current = after.families.find(group => group.regionIds.includes(anchor))!
  const oldIds = new Set(previous.regionIds), newIds = new Set(current.regionIds)
  let retained = 0, lost = 0, gained = 0, minimumFrameRetention = 1
  for (const frame of tracks.frames) {
    let framePrior = 0, frameRetained = 0
    for (const observation of frame.observations) {
      if (oldIds.has(observation.id)) {
        framePrior += observation.cells.length
        if (newIds.has(observation.id)) { retained += observation.cells.length; frameRetained += observation.cells.length }
        else lost += observation.cells.length
      } else if (newIds.has(observation.id)) gained += observation.cells.length
    }
    if (framePrior) minimumFrameRetention = Math.min(minimumFrameRetention, frameRetained / framePrior)
  }
  return { anchor, before: previous.regionIds, after: current.regionIds, retained, lost, gained,
    retention: retained / (retained + lost), minimumFrameRetention, switches: switches(tracks, oldIds, before, after) }
}

function dominantChanges(tracks: RegionalTracks, selected: Set<number>, groups: MotionHistoryGroups): number {
  const labels = familyLabels(groups), runs: (number | null)[] = []
  for (const frame of tracks.frames) {
    const counts = new Map<number, number>()
    for (const observation of frame.observations) if (selected.has(observation.id)) {
      const label = labels.get(observation.id)!
      counts.set(label, (counts.get(label) ?? 0) + observation.cells.length)
    }
    const dominant = [...counts].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]?.[0] ?? null
    if (runs.at(-1) !== dominant) runs.push(dominant)
  }
  return Math.max(0, runs.filter(id => id !== null).length - 1)
}

if (process.argv.length > 2) throw new Error('Expected: node --import tsx tests/regional-proximity.ts')
const scenes = []
for (const name of names) {
  const input = join(output, name === 'market-pan-320' ? 'regional-identity-audit.json' : `regional-${name}.json`)
  let encoded: Buffer
  try { encoded = await readFile(input) }
  catch (cause) { throw new Error(`Optional frozen regional report unavailable: ${input}. Restore the local cached baseline; this audit does not decode footage.`, { cause }) }
  const snapshot = JSON.parse(encoded.toString()) as Snapshot, { tracks } = snapshot
  const frozen = snapshot.families ?? snapshot.motionHistory
  assert(tracks && frozen, `${name}: snapshot must contain tracks and frozen motion-only families`)
  const inputTracksHash = hash(JSON.stringify(tracks))
  let started = performance.now()
  const before = groupMotionHistories(tracks), baselineMs = performance.now() - started
  assert.equal(before.options.proximityWeight, 0, 'Shipped default must remain motion-only after rollback')
  assert.deepEqual(before.families, frozen.families, `${name}: zero mode no longer reproduces frozen families`)
  assert.deepEqual(before.frames, frozen.frames, `${name}: zero mode no longer reproduces frozen grouped frames`)
  started = performance.now()
  const after = groupMotionHistories(tracks, { proximityWeight: .25 }), candidateMs = performance.now() - started
  checkInvariants(tracks, before, after)
  assert.equal(hash(JSON.stringify(tracks)), inputTracksHash, `${name}: input tracks mutated`)
  // These IDs were manually located on this specific frozen 320px decode, not detected ground truth.
  const characterIds = new Set([2, 3, 4, 5, 6, 7, 8, 9, 13])
  const character = name === 'market-pan-320' ? {
    regionIds: [...characterIds], switches: switches(tracks, characterIds, before, after),
    dominantChanges: { before: dominantChanges(tracks, characterIds, before), after: dominantChanges(tracks, characterIds, after) },
  } : null
  const summary = { name, input, sha256: hash(encoded), inputTracksHash, source: snapshot.source, decode: snapshot.decode ?? null,
    width: tracks.width, height: tracks.height, frameCount: tracks.frameCount, regions: tracks.groups.length,
    options: after.options, milliseconds: { baseline: baselineMs, candidate: candidateMs },
    families: { before: before.families, after: after.families }, background: background(tracks, before, after), character,
    checks: { zeroModeReproducesSnapshot: true, inputUnchanged: true, exactSupport: true,
      regionPartition: true, completeLinkCompatibility: true, motionEvidenceUnchanged: true } }
  scenes.push(summary)
  console.log(`${name}: ${before.families.length} -> ${after.families.length} families; ${candidateMs.toFixed(1)} ms; `
    + `background-proxy switches ${summary.background.switches.internal.before} -> ${summary.background.switches.internal.after}`
    + (character ? `; character-proxy switches ${character.switches.internal.before} -> ${character.switches.internal.after}` : ''))
}
const path = join(output, 'regional-proximity-check.json')
const report = { schema: 'cadence-regional-proximity-diagnostics', schemaVersion: 1, completedAt: new Date().toISOString(),
  coreSha256: hash(await readFile(join(root, 'src/motion-groups.ts'))),
  auditSha256: hash(await readFile(fileURLToPath(import.meta.url))),
  meaning: [
    'Proximity was rejected for visual ownership errors. Default motion-only is compared against the historical opt-in .25 experiment, not a recommended candidate.',
    'Cached-track structural invariants and label-stability proxies, not semantic layer or silhouette accuracy.',
    'Background proxy is the family containing the original region with the most supported cell samples; it is not annotated background.',
    'Internal background switches are zero before regrouping by construction. Region membership changes need not create temporal switches.',
    'Each original region has one family label for the whole scene by construction; its fixed label is not an independent correctness result.',
    'Character IDs are manually inspected for the frozen market320 snapshot only; decoding differences can change region IDs.',
    'Supported cell-center transport under regional median velocity is not verified pixel correspondence. Unsupported targets are excluded.',
    'Timing measurements cover grouping only, not scene decoding, motion estimation, or rendering.',
  ], scenes }
await writeFile(path, JSON.stringify(report, null, 2) + '\n')
console.log(`Regional proximity diagnostic summary: ${path}`)
