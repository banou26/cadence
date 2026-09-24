// Optional cached-scene audit: node --import tsx tests/regional-completion.ts
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { stripTypeScriptTypes } from 'node:module'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { completeMotionSupport, type MotionCompletion, type MotionCompletionOptions } from '../src/motion-completion.ts'
import { groupMotionHistories, type MotionHistoryGroups } from '../src/motion-groups.ts'
import { regionalFineGrid, type RegionalSupportSequence, type RegionalTracks } from '../src/regions.ts'
import type { MotionCell, MotionGrid } from '../src/regional-types.ts'

type GridPair = { frame: number; grids: MotionGrid[] }
type Snapshot = { tracks: RegionalTracks; source: unknown; decode?: string; families?: MotionHistoryGroups;
  motionHistory?: MotionHistoryGroups; grids?: GridPair[]; motion?: { pairs: GridPair[] } }
type CompletionObservation = MotionCompletion['frames'][number]['observations'][number]
const root = fileURLToPath(new URL('../', import.meta.url)), output = join(root, 'test/out/layers-market-pan/diagnostics')
const names = ['market-pan-320', 'market-pan', 'cart-parallax', 'long-pan', 's1-day-pan', 's1-day-busy', 'street-busy']
const categories = ['measured', 'motion', 'holes', 'border', 'isolated', 'temporal', 'blocked', 'unknown'] as const
const inferredKinds = ['motion', 'holes', 'border', 'isolated', 'temporal'] as const
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const totals = () => ({ measured: 0, motion: 0, holes: 0, border: 0, isolated: 0, temporal: 0, blocked: 0, unknown: 0 })
const beforeLatePasses = (observation: CompletionObservation, cells: number[]) => cells.filter(cell =>
  !observation.enclosedCells?.includes(cell) && !observation.terminalBorderCells?.includes(cell) && !observation.pocketCells?.includes(cell))
// Exact prior-stage outputs, captured before isolated/temporal repairs for these frozen inputs.
const baselineHashes: Record<string, string> = {
  'market-pan-320': 'e1841e9a5dc4e33dd009892b42c2b82ece0f19ba2fee5643e3b770ecbab63726',
  'market-pan': 'b87d84973589b583877c037e30e258aa137dd2365eac35395a8fd8d669ecfdeb',
  'cart-parallax': '73345eb828063eff23343e0214a29e72232ca29b7b3412d2d852fd11940173c4',
  'long-pan': '423b886c96a1572233fa481b7bb9524a23d9e6c38f657fbe5ed0bd6eb491e3b3',
  's1-day-pan': '1b0cd002ade9b50891738cd940ecfd03f5d52c8b14add5eb108e354f373eb00a',
  's1-day-busy': 'bde381f675d52c048149e4912586e1ea7878cbccd520eeb49b425c65a11a278a',
  'street-busy': 'acb7cbcf9af1eb42361e1616c8e98cb147f935074b33427a91fa2589962d1c3f',
  'market-editor': 'e26eeebe6d371505d9065023c695bbb80c4ebe74cbd246c056f1556e53fa657f',
}
const runs: { name: string; options: MotionCompletionOptions }[] = [
  { name: 'default', options: {} },
  { name: 'without-repairs', options: { fillIsolated: false, bridgeTemporal: false } },
  { name: 'isolated-only', options: { bridgeTemporal: false } },
  { name: 'temporal-only', options: { fillIsolated: false } },
  { name: 'shorter-distance', options: { maxHoleDistance: 3, maxBorderDistance: 3 } },
  { name: 'wider-clearance', options: { competitorClearance: 3 } },
  { name: 'no-extra-clearance', options: { competitorClearance: 0 } },
  { name: 'longer-border', options: { maxBorderDistance: 12 } },
  { name: 'longer-border-no-extra-clearance', options: { maxBorderDistance: 12, competitorClearance: 0 } },
]

function baselineView(result: MotionCompletion) {
  return result.frames.map(frame => ({ frame: frame.frame, observations: frame.observations.map(o => ({ id: o.id,
    measuredCells: o.measuredCells, motionCells: o.motionCells, holeCells: o.holeCells, borderCells: o.borderCells })),
  counts: { measured: frame.counts.measured, motion: frame.counts.motion, holes: frame.counts.holes, border: frame.counts.border,
    blocked: frame.counts.blocked, unknown: frame.counts.unknown + frame.counts.isolated + frame.counts.temporal } }))
}

function withoutTerminalBorder(result: MotionCompletion): MotionCompletion {
  return { ...result, frames: result.frames.map(frame => {
    const added = frame.observations.reduce((sum, o) => sum + (o.terminalBorderCells?.length ?? 0), 0)
    return { ...frame, observations: frame.observations.map(({ terminalBorderCells, ...observation }) => ({ ...observation,
      borderCells: observation.borderCells.filter(cell => !terminalBorderCells?.includes(cell)) })),
    counts: { ...frame.counts, border: frame.counts.border - added, unknown: frame.counts.unknown + added } }
  }) }
}

function withoutPockets(result: MotionCompletion): MotionCompletion {
  return { ...result, frames: result.frames.map(frame => {
    let motion = 0, isolated = 0
    const observations = frame.observations.map(({ pocketCells, ...observation }) => {
      motion += observation.motionCells.filter(cell => pocketCells?.includes(cell)).length
      isolated += observation.isolatedCells.filter(cell => pocketCells?.includes(cell)).length
      return { ...observation, motionCells: observation.motionCells.filter(cell => !pocketCells?.includes(cell)),
        isolatedCells: observation.isolatedCells.filter(cell => !pocketCells?.includes(cell)) }
    })
    return { ...frame, observations, counts: { ...frame.counts, motion: frame.counts.motion - motion,
      isolated: frame.counts.isolated - isolated, blocked: frame.counts.blocked + motion, unknown: frame.counts.unknown + isolated } }
  }) }
}

/** Independent convex-hull containment, including a two-seed line segment. */
function inLocalHull(cell: number, seeds: number[], columns: number, radius: number) {
  const points = seeds.map(seed => [seed % columns - cell % columns, Math.floor(seed / columns) - Math.floor(cell / columns)] as const)
    .filter(([x, y]) => Math.max(Math.abs(x), Math.abs(y)) <= radius).sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (points.length < 2) return false
  type Point = (typeof points)[number]
  const cross = (a: Point, b: Point, c: Point) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
  const side = (ordered: Point[]) => {
    const hull: Point[] = []
    for (const p of ordered) {
      while (hull.length > 1 && cross(hull[hull.length - 2], hull[hull.length - 1], p) <= 0) hull.pop()
      hull.push(p)
    }
    return hull.slice(0, -1)
  }
  const hull = [...side(points), ...side([...points].reverse())], origin = [0, 0] as const
  if (hull.length === 2) return cross(hull[0], hull[1], origin) === 0
    && hull[0][0] * hull[1][0] + hull[0][1] * hull[1][1] <= 0
  return hull.every((point, i) => cross(point, hull[(i + 1) % hull.length], origin) >= 0)
}

function validate(sequence: RegionalSupportSequence, families: MotionHistoryGroups, result: MotionCompletion, initial: MotionCompletion) {
  const cells = totals(), area = totals(), outermostCells = totals(), outermostArea = totals(), perFrame = []
  assert.deepEqual(result.frames.map(frame => frame.frame), sequence.pairs.map(pair => pair.frame))
  assert(result.frames.every(frame => frame.frame < sequence.frameCount - 1), 'No inference on the final no-pair frame')
  const { maxHoleDistance, maxBorderDistance, competitorClearance } = result.options
  const limit = Math.max(maxHoleDistance, maxBorderDistance)
  const fits = (cell: MotionCell, velocity: { dx: number; dy: number }) => cell.coherent && cell.accepted > 0
    && cell.dx !== null && cell.dy !== null && cell.spread !== null && Number.isFinite(cell.spread) && cell.spread <= 1
    && cell.spread >= 0
    && Math.hypot(cell.dx - velocity.dx, cell.dy - velocity.dy) <= families.options.tolerance
  const informative = (cell: MotionCell) => cell.coherent || cell.dx !== null || cell.dy !== null
  const contexts = new Map(sequence.pairs.map((pair, index) => [pair.frame, {
    grid: regionalFineGrid(pair),
    observations: new Map(families.frames[index].observations.map(observation => [observation.id, observation])),
    owners: new Map(families.frames[index].observations.flatMap(observation => observation.cells.map(cell => [cell, observation.id] as const))),
    baseOwners: new Map(result.frames[index].observations.flatMap(o =>
      beforeLatePasses(o, [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells]).map(cell => [cell, o.id] as const))),
    donorOwners: new Map(result.frames[index].observations.flatMap(o =>
      beforeLatePasses(o, [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells]).map(cell => [cell, o.id] as const))),
    closureOwners: new Map(result.frames[index].observations.flatMap(o =>
      beforeLatePasses(o, [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells, ...o.temporalCells]).map(cell => [cell, o.id] as const))),
    enclosedOwners: new Map(result.frames[index].observations.flatMap(o => (o.enclosedCells ?? []).map(cell => [cell, o.id] as const))),
    preBorderOwners: new Map(result.frames[index].observations.flatMap(o =>
      [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells, ...o.temporalCells]
        .filter(cell => !o.terminalBorderCells?.includes(cell) && !o.pocketCells?.includes(cell)).map(cell => [cell, o.id] as const))),
    terminalBorderOwners: new Map(result.frames[index].observations.flatMap(o => (o.terminalBorderCells ?? []).map(cell => [cell, o.id] as const))),
    prePocketOwners: new Map(result.frames[index].observations.flatMap(o =>
      [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells, ...o.temporalCells]
        .filter(cell => !o.pocketCells?.includes(cell)).map(cell => [cell, o.id] as const))),
    pocketOwners: new Map(result.frames[index].observations.flatMap(o => (o.pocketCells ?? []).map(cell => [cell, o.id] as const))),
    initialOwners: new Map(initial.frames[index].observations.flatMap(o =>
      [...o.measuredCells, ...o.motionCells, ...o.holeCells, ...o.borderCells, ...o.isolatedCells].map(cell => [cell, o.id] as const))),
    initialMotion: new Map(initial.frames[index].observations.flatMap(o => o.motionCells.map(cell => [cell, o.id] as const))),
  }]))
  const temporalCache = new Map<string, { consistent: boolean; witnesses: number }>()
  // Follow original family translations only; completed labels never enter these witnesses.
  const temporal = (frame: number, cell: number, id: number) => {
    const key = `${frame}:${cell}:${id}`, cached = temporalCache.get(key)
    if (cached) return cached
    const source = contexts.get(frame)!, geometry = source.grid.cells[cell]
    let witnesses = 0
    const done = (consistent: boolean) => {
      const value = { consistent, witnesses }; temporalCache.set(key, value); return value
    }
    for (const direction of [-1, 1]) {
      let x = geometry.x + geometry.width / 2, y = geometry.y + geometry.height / 2
      for (let step = 1; step <= 2; step++) {
        const targetFrame = frame + step * direction, target = contexts.get(targetFrame)
        const transport = contexts.get(direction > 0 ? targetFrame - 1 : targetFrame)?.observations.get(id)
        const targetVelocity = target?.observations.get(id)
        if (!target || !transport) break
        x += direction * transport.dx; y += direction * transport.dy
        if (x < 0 || y < 0 || x >= sequence.width || y >= sequence.height) break
        const projected = Math.floor(y / result.cellSize) * result.columns + Math.floor(x / result.cellSize)
        const owner = target.owners.get(projected), value = target.grid.cells[projected]
        if (owner !== undefined && owner !== id) return done(false)
        if (owner === undefined && informative(value)) {
          if (!value.coherent) return done(false)
          if (!targetVelocity) break
          if (!fits(value, targetVelocity)) return done(false)
        }
        if (owner !== undefined || informative(value)) witnesses++
      }
    }
    return done(true)
  }
  const footprint = (cell: MotionCell, dx: number, dy: number) => {
    const left = cell.x + dx, top = cell.y + dy, right = left + cell.width, bottom = top + cell.height
    if (![left, top, right, bottom].every(Number.isFinite)) return null
    const whole = left >= 0 && top >= 0 && right <= sequence.width && bottom <= sequence.height
    const cells: number[] = []
    const x0 = Math.max(0, left), y0 = Math.max(0, top), x1 = Math.min(sequence.width, right), y1 = Math.min(sequence.height, bottom)
    if (x1 > x0 && y1 > y0) for (let y = Math.floor(y0 / result.cellSize); y < Math.ceil(y1 / result.cellSize); y++) {
      for (let x = Math.floor(x0 / result.cellSize); x < Math.ceil(x1 / result.cellSize); x++) cells.push(y * result.columns + x)
    }
    return { cells, whole }
  }
  const distance = (a: number, b: number) => Math.max(Math.abs(a % result.columns - b % result.columns),
    Math.abs(Math.floor(a / result.columns) - Math.floor(b / result.columns)))
  const nearest = (cell: number, seeds: number[]) => seeds.reduce((best, seed) => Math.min(best, distance(cell, seed)), Infinity)
  // Trace beyond the first positive donor. Even already-labelled raw flow can contradict a placement.
  const trajectoryCache = new Map<string, boolean>()
  const trajectory = (frame: number, cell: number, id: number) => {
    const key = `${frame}:${cell}:${id}`, cached = trajectoryCache.get(key)
    if (cached !== undefined) return cached
    const done = (valid: boolean) => { trajectoryCache.set(key, valid); return valid }
    const geometry = contexts.get(frame)!.grid.cells[cell]
    for (const direction of [-1, 1]) {
      let at = frame, dx = 0, dy = 0
      for (;;) {
        const context = contexts.get(at)!, velocity = context.observations.get(id), projected = footprint(geometry, dx, dy)
        if (!projected) return done(false)
        const usable = velocity && Number.isFinite(velocity.dx) && Number.isFinite(velocity.dy)
        // Visible slivers remain evidence even when a full-cell donor cannot be used.
        for (const q of projected.cells) {
          const owner = context.owners.get(q), raw = context.grid.cells[q]
          if (owner !== undefined && owner !== id || usable && informative(raw) && !fits(raw, velocity)) return done(false)
        }
        if (!usable) break
        const next = at + direction, target = contexts.get(next)
        const transport = contexts.get(direction > 0 ? at : next)?.observations.get(id)
        if (!target || !transport || !Number.isFinite(transport.dx) || !Number.isFinite(transport.dy)) break
        dx += direction * transport.dx; dy += direction * transport.dy; at = next
      }
    }
    return done(true)
  }
  const witnesses = (frame: number, cell: number, id: number, direction: number, firstPass: boolean, required = 1): 'leading' | 'trailing' | 'supported' | 'blocked' => {
    const geometry = contexts.get(frame)!.grid.cells[cell]
    let dx = 0, dy = 0, count = 0, leftViewport = false
    for (let next = frame + direction; ; next += direction) {
      if (next === -1) return 'leading'
      if (next === sequence.frameCount - 1) return 'trailing'
      const target = contexts.get(next), velocity = contexts.get(direction > 0 ? next - 1 : next)?.observations.get(id)
      if (!target || !velocity || !Number.isFinite(velocity.dx) || !Number.isFinite(velocity.dy)) return 'blocked'
      dx += direction * velocity.dx; dy += direction * velocity.dy
      const projected = footprint(geometry, dx, dy), targetVelocity = target.observations.get(id)
      if (!projected) return 'blocked'
      const { cells, whole } = projected
      if (leftViewport && cells.length) return 'blocked'
      if (!cells.length) leftViewport = true
      let complete = whole && cells.length > 0
      for (const q of cells) {
        const owner = (firstPass ? target.initialOwners : target.donorOwners).get(q), raw = target.grid.cells[q]
        if (owner !== undefined && owner !== id || owner === undefined && informative(raw) && (!targetVelocity || !fits(raw, targetVelocity))) return 'blocked'
        if (owner === undefined) complete = false
      }
      if (complete) {
        assert(whole && cells.length > 0 && !leftViewport, 'Clipped, outside or re-entered footprint counted as a donor')
        if (++count >= required) return 'supported'
      }
    }
  }
  const competitorCache = new Map<string, { current: number[]; original: number[] }>()
  const sceneCandidates = (frame: number, cell: number, firstPass: boolean) => {
    const context = contexts.get(frame)!, donors = firstPass ? context.initialOwners : context.donorOwners
    if (donors.has(cell) || informative(context.grid.cells[cell]) !== firstPass) return []
    const candidates: number[] = []
    for (const [id, velocity] of context.observations) {
      if (firstPass && !fits(context.grid.cells[cell], velocity)) continue
      const key = `${frame}:${id}:${firstPass}`
      let competitors = competitorCache.get(key)
      if (!competitors) {
        const current = context.grid.cells.flatMap((raw, q) => {
          const owner = donors.get(q)
          return owner !== undefined ? owner === id ? [] : [q] : informative(raw) && !fits(raw, velocity) ? [q] : []
        })
        const original = firstPass ? context.grid.cells.flatMap((raw, q) => {
          const owner = context.owners.get(q)
          return owner !== undefined ? owner === id ? [] : [q]
            : informative(raw) && (!fits(raw, velocity) || !temporal(frame, q, id).consistent) ? [q] : []
        }) : []
        competitors = { current, original }; competitorCache.set(key, competitors)
      }
      if (nearest(cell, competitors.current) <= Math.max(1, competitorClearance)) continue
      if (firstPass && nearest(cell, competitors.original) <= nearest(cell, velocity.cells) + competitorClearance) continue
      const before = witnesses(frame, cell, id, -1, firstPass)
      if (before === 'blocked') continue
      const after = witnesses(frame, cell, id, 1, firstPass, before === 'leading' ? 2 : 1)
      const anchored = before === 'supported' && after === 'supported'
        || before === 'leading' && after === 'supported'
        || before === 'supported' && after === 'trailing' && witnesses(frame, cell, id, -1, firstPass, 2) === 'supported'
      if (!anchored || !temporal(frame, cell, id).consistent || !trajectory(frame, cell, id)) continue
      candidates.push(id)
    }
    return candidates
  }
  let minimumClearance = Infinity, minimumMotionWitnesses = Infinity, partialCellSamples = 0, inferredPartialCellSamples = 0
  let supplementalMotionCells = 0, newSpatialCells = 0, enclosedMotionCells = 0, enclosedIsolatedCells = 0, terminalBorderCells = 0
  let pocketMotionCells = 0, pocketIsolatedCells = 0
  const pocketComponents: { frame: number; id: number; cells: number[]; externalNeighbors: number[]; kind: 'motion' | 'isolated' }[] = []
  for (const [index, frame] of result.frames.entries()) {
    const grid = regionalFineGrid(sequence.pairs[index]), original = families.frames[index], owners = new Map<number, number>()
    const proposed = new Map<number, { id: number; kind: (typeof inferredKinds)[number] }>()
    assert.deepEqual(frame.observations.map(o => ({ id: o.id, cells: o.measuredCells })),
      [...original.observations].sort((a, b) => a.id - b.id).map(o => ({ id: o.id, cells: [...o.cells].sort((a, b) => a - b) })), 'Measured family cells changed')
    for (const observation of original.observations) for (const cell of observation.cells) {
      assert(!owners.has(cell), 'Original support is multiply owned'); owners.set(cell, observation.id)
    }
    const context = contexts.get(frame.frame)!
    assert.equal(context.enclosedOwners.size, frame.observations.reduce((sum, o) => sum + (o.enclosedCells?.length ?? 0), 0), 'Terminal enclosure metadata is duplicated')
    assert.equal(context.terminalBorderOwners.size, frame.observations.reduce((sum, o) => sum + (o.terminalBorderCells?.length ?? 0), 0), 'Terminal border metadata is duplicated')
    assert.equal(context.pocketOwners.size, frame.observations.reduce((sum, o) => sum + (o.pocketCells?.length ?? 0), 0), 'Terminal pocket metadata is duplicated')
    for (const [cell, id] of context.initialMotion) {
      assert(frame.observations.some(o => o.id === id && o.motionCells.includes(cell)), 'Scene association removed original local motion support')
    }
    for (const observation of frame.observations) {
      if (observation.pocketCells) {
        assert(result.options.fillIsolated && result.options.bridgeTemporal, 'Terminal pockets require both repair flags')
        assert(observation.pocketCells.length > 0, 'Empty terminal pocket metadata should be absent')
        assert.deepEqual(observation.pocketCells, [...observation.pocketCells].sort((a, b) => a - b), 'Pocket metadata is not sorted')
        const velocity = context.observations.get(observation.id)!
        assert(Number.isFinite(velocity.dx) && Number.isFinite(velocity.dy), 'Pocket uses nonfinite family velocity')
        for (const cell of observation.pocketCells) {
          assert(observation.motionCells.includes(cell) !== observation.isolatedCells.includes(cell), 'Terminal pocket must be a subset of exactly one motion or isolated output')
          assert(!observation.enclosedCells?.includes(cell) && !observation.terminalBorderCells?.includes(cell), 'Pocket provenance overlaps an earlier terminal stage')
          for (const priorOwners of [context.baseOwners, context.donorOwners, context.closureOwners, context.preBorderOwners,
            context.initialOwners, context.prePocketOwners]) assert(!priorOwners.has(cell), 'Pocket leaked into prior evidence, donors, or support')
        }
      }
      if (observation.terminalBorderCells) {
        assert(result.options.bridgeTemporal && maxBorderDistance > 0, 'Terminal border requires temporal repair and positive border reach')
        assert(observation.terminalBorderCells.length > 0, 'Empty terminal border metadata should be absent')
        for (const cell of observation.terminalBorderCells) {
          assert(observation.borderCells.includes(cell) && !observation.enclosedCells?.includes(cell), 'Terminal border must be a disjoint subset of border output')
          assert(!context.initialOwners.has(cell) && !context.preBorderOwners.has(cell), 'Terminal border replaced earlier completed support')
        }
      }
      if (observation.enclosedCells) {
        assert(result.options.fillIsolated && result.options.bridgeTemporal, 'Terminal enclosure requires both repair flags')
        assert(observation.enclosedCells.length > 0, 'Empty terminal enclosure metadata should be absent')
        for (const cell of observation.enclosedCells) assert(observation.motionCells.includes(cell) !== observation.isolatedCells.includes(cell),
          'Terminal enclosure must be a subset of exactly one motion or isolated output')
      }
      const competitors = [...owners].filter(([, id]) => id !== observation.id).map(([cell]) => cell)
      const velocity = contexts.get(frame.frame)!.observations.get(observation.id)!
      const contradictory = observation.motionCells.length ? grid.cells.flatMap((value, cell) =>
        !owners.has(cell) && informative(value) && (!fits(value, velocity) || !temporal(frame.frame, cell, observation.id).consistent) ? [cell] : []) : []
      for (const [kind, entries] of [['motion', observation.motionCells], ['holes', observation.holeCells], ['border', observation.borderCells],
        ['isolated', observation.isolatedCells], ['temporal', observation.temporalCells]] as const) for (const cell of entries) {
        assert(Number.isSafeInteger(cell) && cell >= 0 && cell < grid.cells.length, 'Inferred cell outside the lattice')
        assert(!owners.has(cell) && !proposed.has(cell), 'Inference overlaps measured or inferred support')
        const evidence = temporal(frame.frame, cell, observation.id)
        assert(evidence.consistent, 'Inference contradicts transported original evidence')
        if (kind === 'motion') {
          assert(fits(grid.cells[cell], velocity), 'Motion association lacks compatible coherent flow')
          const seedDistance = nearest(cell, observation.measuredCells), competitorDistance = Math.min(nearest(cell, competitors), nearest(cell, contradictory))
          if (context.pocketOwners.has(cell)) {
            const pocketCompetitors = grid.cells.flatMap((raw, q) => {
              const owner = context.prePocketOwners.get(q)
              return owner !== undefined ? owner === observation.id ? [] : [q] : informative(raw) && !fits(raw, velocity) ? [q] : []
            })
            assert(nearest(cell, pocketCompetitors) > Math.max(1, competitorClearance), 'Pocket motion lacks absolute frozen-evidence clearance')
            for (const offset of [-grid.columns - 1, -grid.columns, -grid.columns + 1, -1, 1, grid.columns - 1, grid.columns, grid.columns + 1]) {
              assert(nearest(cell + offset, pocketCompetitors) > Math.max(1, competitorClearance), 'Coherent pocket boundary ring lacks frozen-evidence clearance')
            }
            pocketMotionCells++
          } else if (context.enclosedOwners.has(cell)) {
            assert(competitorDistance > seedDistance + competitorClearance, 'Motion enclosure weakens original seed-relative separation')
            enclosedMotionCells++
          } else if (context.initialMotion.get(cell) === observation.id) {
            assert(competitorDistance > seedDistance + competitorClearance, 'Motion association weakens original seed-relative separation')
            assert(seedDistance <= 2 && evidence.witnesses > 0, 'Local motion association lacks nearby original support or independent evidence')
            minimumMotionWitnesses = Math.min(minimumMotionWitnesses, evidence.witnesses)
          } else {
            assert(competitorDistance > seedDistance + competitorClearance, 'Scene motion association weakens original seed-relative separation')
            assert(result.options.bridgeTemporal, 'Disabled scene association added motion')
            assert.deepEqual(sceneCandidates(frame.frame, cell, true), [observation.id], 'Scene motion association lacks unique frozen first-pass anchors')
            supplementalMotionCells++
          }
          if (!context.pocketOwners.has(cell)) minimumClearance = Math.min(minimumClearance, competitorDistance - seedDistance)
        } else {
          assert(!informative(grid.cells[cell]), 'Geometry consumes unassigned motion evidence')
        }
        const enclosed = context.enclosedOwners.has(cell)
        if (enclosed) {
          assert(!context.initialOwners.has(cell), 'Terminal enclosure relabelled independently computed first-pass support')
          assert(!context.closureOwners.has(cell), 'Terminal enclosure replaced existing support')
          const x = cell % grid.columns, y = Math.floor(cell / grid.columns)
          assert(x > 0 && y > 0 && x + 1 < grid.columns && y + 1 < grid.rows, 'Terminal enclosure touches the frame boundary')
          const neighbors = [cell - grid.columns - 1, cell - grid.columns, cell - grid.columns + 1, cell - 1, cell + 1,
            cell + grid.columns - 1, cell + grid.columns, cell + grid.columns + 1]
          assert(neighbors.every(q => context.closureOwners.get(q) === observation.id), 'Terminal enclosure lacks eight same-family frozen neighbors')
          assert(trajectory(frame.frame, cell, observation.id), 'Terminal enclosure contradicts full raw history')
          if (kind === 'isolated') enclosedIsolatedCells++
        }
        const pocket = context.pocketOwners.has(cell)
        if (pocket) {
          assert(trajectory(frame.frame, cell, observation.id), 'Terminal pocket contradicts full raw history')
          if (kind === 'isolated') pocketIsolatedCells++
        }
        if (!enclosed && !pocket && kind !== 'motion' && kind !== 'temporal' && context.initialOwners.get(cell) !== observation.id) {
          assert(trajectory(frame.frame, cell, observation.id), 'Newly unlocked spatial support contradicts original full-scene evidence')
          if (context.terminalBorderOwners.has(cell)) terminalBorderCells++
          else newSpatialCells++
        }
        if (kind === 'isolated' && !enclosed && !pocket) {
          assert(result.options.fillIsolated, 'Disabled isolated repair added cells')
          const x = cell % grid.columns, y = Math.floor(cell / grid.columns)
          assert(x > 0 && y > 0 && x < grid.columns - 1 && y < grid.rows - 1, 'Isolated repair touches the frame boundary')
          assert(!context.baseOwners.has(cell), 'Isolated repair replaces existing completed support')
          const cardinal = [cell - 1, cell + 1, cell - grid.columns, cell + grid.columns]
          assert(cardinal.every(q => context.baseOwners.get(q) === observation.id), 'Isolated repair lacks four same-family pre-repair neighbors')
          for (const q of [cell - grid.columns - 1, cell - grid.columns + 1, cell + grid.columns - 1, cell + grid.columns + 1]) {
            const owner = context.baseOwners.get(q)
            assert(owner === observation.id || (owner === undefined && !informative(grid.cells[q])), 'Isolated repair ignores diagonal competing evidence')
          }
        }
        if (kind === 'temporal') {
          assert(result.options.bridgeTemporal, 'Disabled temporal repair added cells')
          assert(!context.donorOwners.has(cell), 'Temporal repair replaces pre-temporal support')
          assert.deepEqual(sceneCandidates(frame.frame, cell, false), [observation.id], 'Temporal repair lacks unique full-scene frozen anchors, raw veto or current clearance')
        }
        proposed.set(cell, { id: observation.id, kind })
      }
    }
    // Both late motion subsets were still blockers when earlier paths, clearance and donors were frozen.
    const motionOwners = new Map([...proposed].filter(([cell, value]) => value.kind === 'motion'
      && !context.enclosedOwners.has(cell) && !context.pocketOwners.has(cell)).map(([cell, value]) => [cell, value.id]))
    const blocked = grid.cells.flatMap((value, cell) => !owners.has(cell) && !motionOwners.has(cell) && informative(value) ? [cell] : [])
    const blockedSet = new Set(blocked), evidenceOwners = new Map([...owners, ...motionOwners])
    for (const observation of frame.observations) {
      if (!observation.holeCells.length && !observation.borderCells.length) continue
      const allowed = grid.cells.map((_, cell) => evidenceOwners.has(cell) ? evidenceOwners.get(cell) === observation.id
        : !blockedSet.has(cell) && temporal(frame.frame, cell, observation.id).consistent)
      // Independent breadth layers verify original-seed reach and prohibit diagonal corner cuts.
      const reach = new Int16Array(grid.cells.length).fill(-1)
      let frontier = new Set(observation.measuredCells)
      for (const cell of frontier) reach[cell] = 0
      for (let step = 1; step <= limit && frontier.size; step++) {
        const next = new Set<number>()
        for (const cell of frontier) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const x = cell % grid.columns, y = Math.floor(cell / grid.columns), nx = x + dx, ny = y + dy
          if ((!dx && !dy) || nx < 0 || ny < 0 || nx >= grid.columns || ny >= grid.rows) continue
          const target = ny * grid.columns + nx
          if (!allowed[target] || reach[target] >= 0 || (dx && dy && (!allowed[y * grid.columns + nx] || !allowed[ny * grid.columns + x]))) continue
          reach[target] = step; next.add(target)
        }
        frontier = next
      }
      const competitors = [...blocked, ...[...evidenceOwners].filter(([, id]) => id !== observation.id).map(([cell]) => cell)]
      for (const [kind, entries] of [['holes', observation.holeCells], ['border', observation.borderCells.filter(cell => !observation.terminalBorderCells?.includes(cell))]] as const) for (const cell of entries) {
        const seedDistance = reach[cell], competitorDistance = nearest(cell, competitors)
        assert(seedDistance > 0 && seedDistance <= limit, 'Geometry lacks an original-seeded admissible path')
        assert(competitorDistance > seedDistance + competitorClearance, 'Geometry violates competing evidence clearance')
        minimumClearance = Math.min(minimumClearance, competitorDistance - seedDistance)
        const hole = seedDistance <= maxHoleDistance && inLocalHull(cell, observation.measuredCells, grid.columns, maxHoleDistance)
        const x = cell % grid.columns, y = Math.floor(cell / grid.columns)
        const edge = seedDistance <= maxBorderDistance && Math.min(x + 1, grid.columns - x, y + 1, grid.rows - y) <= maxBorderDistance
        assert(kind === 'holes' ? hole : edge && !hole, 'Geometry lacks local original-seed hull or bounded edge evidence')
      }
    }
    for (const observation of frame.observations) {
      if (!observation.terminalBorderCells?.length) continue
      assert(observation.temporalCells.length > 0, 'Terminal border lacks independently anchored temporal seeds')
      const velocity = context.observations.get(observation.id)!
      assert(Number.isFinite(velocity.dx) && Number.isFinite(velocity.dy), 'Terminal border uses nonfinite motion')
      const atEdge = (cell: number) => Math.min(cell % grid.columns, grid.columns - 1 - cell % grid.columns,
        Math.floor(cell / grid.columns), grid.rows - 1 - Math.floor(cell / grid.columns)) < maxBorderDistance
      const competitors: number[] = []
      const allowed = grid.cells.map((raw, cell) => {
        const owner = context.preBorderOwners.get(cell)
        if (owner === observation.id) return true
        if (owner !== undefined || informative(raw) && !fits(raw, velocity)) { competitors.push(cell); return false }
        return atEdge(cell) && nearest(cell, observation.temporalCells) <= maxBorderDistance
          && temporal(frame.frame, cell, observation.id).consistent && trajectory(frame.frame, cell, observation.id)
      })
      // Only immutable temporal seeds start this breadth search; new border cells never enter it.
      const reach = new Int16Array(grid.cells.length).fill(-1)
      let frontier = new Set(observation.temporalCells)
      for (const cell of frontier) {
        assert.equal(context.preBorderOwners.get(cell), observation.id, 'Temporal border seed is absent from the pre-border raster')
        reach[cell] = 0
      }
      for (let step = 1; step <= maxBorderDistance && frontier.size; step++) {
        const next = new Set<number>()
        for (const cell of frontier) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const x = cell % grid.columns, y = Math.floor(cell / grid.columns), nx = x + dx, ny = y + dy
          if ((!dx && !dy) || nx < 0 || ny < 0 || nx >= grid.columns || ny >= grid.rows) continue
          const target = ny * grid.columns + nx
          if (!allowed[target] || reach[target] >= 0 || dx && dy && (!allowed[y * grid.columns + nx] || !allowed[ny * grid.columns + x])) continue
          reach[target] = step; next.add(target)
        }
        frontier = next
      }
      for (const cell of observation.terminalBorderCells) {
        assert(!informative(grid.cells[cell]) && !context.preBorderOwners.has(cell), 'Terminal border consumes raw flow or prior support')
        assert(atEdge(cell) && reach[cell] > 0 && reach[cell] <= maxBorderDistance, 'Terminal border lacks a bounded temporal-seeded path')
        assert(nearest(cell, competitors) > reach[cell] + competitorClearance, 'Terminal border violates frozen competing evidence clearance')
      }
    }
    const auditedPockets = new Set<number>()
    for (const [seed, id] of context.pocketOwners) {
      if (auditedPockets.has(seed)) continue
      const component = new Set([seed]), frontier = [seed], boundary = new Set<number>()
      for (let next = 0; next < frontier.length; next++) {
        const cell = frontier[next], x = cell % grid.columns, y = Math.floor(cell / grid.columns)
        assert(x > 0 && y > 0 && x + 1 < grid.columns && y + 1 < grid.rows, 'Pocket component reaches the frame edge')
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          if (!dx && !dy) continue
          const q = (y + dy) * grid.columns + x + dx
          if (context.prePocketOwners.has(q)) boundary.add(q)
          else if (!component.has(q)) { component.add(q); frontier.push(q) }
        }
      }
      assert(component.size <= 4, 'Pocket exceeds the fixed four-cell component bound')
      assert(boundary.size > 0 && [...boundary].every(q => context.prePocketOwners.get(q) === id),
        'Pocket external eight-neighbor boundary is not one frozen family')
      for (const cell of component) {
        assert.equal(context.pocketOwners.get(cell), id, 'Pocket component was only partly filled or multiply labelled')
        const raw = grid.cells[cell]
        if (component.size > 1) {
          assert(!informative(raw), 'Multi-cell pocket consumes raw motion evidence')
          const horizontal = context.prePocketOwners.get(cell - 1) === id && context.prePocketOwners.get(cell + 1) === id
          const vertical = context.prePocketOwners.get(cell - grid.columns) === id && context.prePocketOwners.get(cell + grid.columns) === id
          assert(horizontal || vertical, 'Multi-cell pocket lacks opposing frozen cardinal neighbors at every cell')
        }
        auditedPockets.add(cell)
      }
      pocketComponents.push({ frame: frame.frame, id, cells: [...component].sort((a, b) => a - b),
        externalNeighbors: [...boundary].sort((a, b) => a - b), kind: informative(grid.cells[seed]) ? 'motion' : 'isolated' })
    }
    const frameCells = totals(), frameArea = totals()
    for (const [cell, geometry] of grid.cells.entries()) {
      const kind = owners.has(cell) ? 'measured' : proposed.get(cell)?.kind ?? (blockedSet.has(cell) ? 'blocked' : 'unknown')
      frameCells[kind]++; frameArea[kind] += geometry.width * geometry.height
      if (cell % grid.columns === 0 || cell % grid.columns === grid.columns - 1
        || cell < grid.columns || cell >= grid.columns * (grid.rows - 1)) {
        outermostCells[kind]++; outermostArea[kind] += geometry.width * geometry.height
      }
      if (geometry.width * geometry.height !== result.cellSize ** 2) { partialCellSamples++; if (proposed.has(cell)) inferredPartialCellSamples++ }
    }
    assert.deepEqual(frameCells, frame.counts, 'Reported completion counts differ')
    assert.equal(Object.values(frameArea).reduce((sum, value) => sum + value, 0), sequence.width * sequence.height, 'Partial-cell area accounting failed')
    for (const category of categories) { cells[category] += frameCells[category]; area[category] += frameArea[category] }
    perFrame.push({ frame: frame.frame, cells: frameCells, area: frameArea })
  }
  const totalArea = sequence.width * sequence.height * result.frames.length
  const inferredArea = inferredKinds.reduce((sum, kind) => sum + area[kind], 0)
  const outermostInferred = inferredKinds.reduce((sum, kind) => sum + outermostArea[kind], 0)
  return { cells, area, totalArea, outermostCells, outermostArea, supplementalMotionCells, newSpatialCells, enclosedMotionCells, enclosedIsolatedCells, terminalBorderCells,
    pocketMotionCells, pocketIsolatedCells, pocketComponents,
    outermostInferredAreaFraction: outermostInferred / Object.values(outermostArea).reduce((sum, value) => sum + value, 0),
    holeFractionOfInferredArea: inferredArea ? area.holes / inferredArea : null,
    borderFractionOfInferredArea: inferredArea ? area.border / inferredArea : null,
    motionFractionOfInferredArea: inferredArea ? area.motion / inferredArea : null,
    isolatedFractionOfInferredArea: inferredArea ? area.isolated / inferredArea : null,
    temporalFractionOfInferredArea: inferredArea ? area.temporal / inferredArea : null,
    measuredAreaFraction: area.measured / totalArea, blockedAreaFraction: area.blocked / totalArea, unknownAreaFraction: area.unknown / totalArea,
    inferredAreaFraction: inferredArea / totalArea, remainingUnassignedAreaFraction: (area.blocked + area.unknown) / totalArea,
    minimumCompetitorClearance: Number.isFinite(minimumClearance) ? minimumClearance : null,
    minimumMotionWitnesses: Number.isFinite(minimumMotionWitnesses) ? minimumMotionWitnesses : null,
    partialCellSamples, inferredPartialCellSamples, perFrame }
}

function characterExposure(tracks: RegionalTracks, sequence: RegionalSupportSequence, result: MotionCompletion) {
  // These broad envelopes deliberately include adjacent scenery; they are review controls, not ground truth.
  return [{ name: 'central-figures', ids: [2, 3, 4, 5, 6, 7, 8, 9, 13] }, { name: 'right-carriage-area', ids: [10, 11, 12, 14] }].map(guard => {
    let envelopeFrames = 0, envelopeArea = 0, inferredCells = 0, inferredArea = 0
    const byFamily: Record<number, number> = {}, byKind = { motion: 0, holes: 0, border: 0, isolated: 0, temporal: 0 }
    for (const [index, frame] of tracks.frames.entries()) {
      const grid = regionalFineGrid(sequence.pairs[index])
      const cells = frame.observations.filter(observation => guard.ids.includes(observation.id)).flatMap(observation => observation.cells.map(cell => grid.cells[cell]))
      if (!cells.length) continue
      envelopeFrames++
      const left = Math.min(...cells.map(cell => cell.x)), top = Math.min(...cells.map(cell => cell.y))
      const right = Math.max(...cells.map(cell => cell.x + cell.width)), bottom = Math.max(...cells.map(cell => cell.y + cell.height))
      envelopeArea += (right - left) * (bottom - top)
      for (const observation of result.frames[index].observations) for (const [kind, entries] of [
        ['motion', observation.motionCells], ['holes', observation.holeCells], ['border', observation.borderCells],
        ['isolated', observation.isolatedCells], ['temporal', observation.temporalCells],
      ] as const) for (const cell of entries) {
        const geometry = grid.cells[cell], x = geometry.x + geometry.width / 2, y = geometry.y + geometry.height / 2
        if (x < left || x >= right || y < top || y >= bottom) continue
        inferredCells++; inferredArea += geometry.width * geometry.height; byKind[kind]++
        byFamily[observation.id] = (byFamily[observation.id] ?? 0) + 1
      }
    }
    return { name: guard.name, regionIds: guard.ids, envelopeFrames, envelopeArea, inferredCells, inferredArea, byFamily, byKind }
  })
}

function repairExamples(result: MotionCompletion) {
  return (['isolated', 'temporal'] as const).map(kind => {
    const samples = result.frames.flatMap(frame => frame.observations.flatMap(observation => {
      const cells = kind === 'isolated' ? observation.isolatedCells : observation.temporalCells
      if (!cells.length) return []
      const x = cells.map(cell => cell % result.columns * result.cellSize)
      const y = cells.map(cell => Math.floor(cell / result.columns) * result.cellSize)
      return [{ frame: frame.frame, family: observation.id, count: cells.length, cells,
        bbox: [Math.min(...x), Math.min(...y), Math.min(result.width, Math.max(...x) + result.cellSize),
          Math.min(result.height, Math.max(...y) + result.cellSize)] }]
    }))
    return { kind, samples: samples.sort((a, b) => b.count - a.count || a.frame - b.frame || a.family - b.family).slice(0, 8) }
  })
}

function marketControls(tracks: RegionalTracks, sequence: RegionalSupportSequence, families: MotionHistoryGroups,
  result: MotionCompletion, initial: MotionCompletion, prior: MotionCompletion) {
  const targets = [[0, 522], [0, 320], [0, 400], [0, 525], [0, 565], [9, 104], [9, 144],
    [10, 103], [10, 104], [10, 143], [10, 144], [23, 96], [23, 97], [23, 136], [23, 137]]
  const protectedCells = [[63, 514], [78, 590], [66, 491]]
  const owner = (frame: number, cell: number, completion = result) => completion.frames[frame].observations.find(o =>
    [o.measuredCells, o.motionCells, o.holeCells, o.borderCells, o.isolatedCells, o.temporalCells].some(cells => cells.includes(cell)))?.id
  for (const [frame, cell] of targets) assert.equal(owner(frame, cell), 1, `Market background review target ${cell}@${frame} is not repaired`)
  for (const [frame, cell] of protectedCells) assert.equal(owner(frame, cell), undefined, `Market protected review cell ${cell}@${frame} was filled`)
  const exposures = characterExposure(tracks, sequence, result)
  const centralEnvelopeCells = exposures[0].inferredCells, rightEnvelopeCells = exposures[1].inferredCells
  const priorExposures = characterExposure(tracks, sequence, prior)
  assert.equal(priorExposures[0].inferredCells, 38, 'Pre-border central envelope differs from the reviewed baseline')
  assert.equal(priorExposures[1].inferredCells, 328, 'Pre-border right envelope differs from the reviewed baseline')
  const earlierEnclosures = [[20, 123], [20, 242], [22, 122], [82, 405]]
  for (const [frame, cell] of earlierEnclosures) assert.equal(owner(frame, cell), 1, 'Previously repaired enclosure lost support')
  const terminalEnclosures = result.frames.flatMap(frame => frame.observations.flatMap(o => (o.enclosedCells ?? []).map(cell =>
    ({ frame: frame.frame, cell, id: o.id, kind: o.motionCells.includes(cell) ? 'motion' : 'isolated' }))))
  const viewportTop = Array.from({ length: 14 }, (_, i) => i + 20).map(frame => {
    const cells = Array.from({ length: 14 }, (_, i) => Math.floor(i / 7) * result.columns + i % 7)
    const unsupported = cells.filter(cell => owner(frame, cell) !== 1)
    const unsupportedBefore = cells.filter(cell => owner(frame, cell, prior) !== 1)
    assert.deepEqual(unsupportedBefore, frame === 24 ? [0, 1, 2, 3, 4, 5] : [], 'Pre-border native top-edge baseline changed')
    assert(unsupported.every(cell => unsupportedBefore.includes(cell)), 'Terminal border removed top-edge support')
    return { frame, cells, unsupportedBefore, unsupported }
  })
  assert.equal(owner(96, 317), undefined, 'Ambiguous door motion crossed the original family-separation guard')
  const continuousTurret = [[9, 104], [9, 144], [10, 103]].map(([start, cell]) => {
    const geometry = regionalFineGrid(sequence.pairs[start]).cells[cell], frames = []
    let dx = 0, dy = 0
    for (let frame = start; frame <= 27; frame++) {
      if (frame > start) {
        const velocity = families.frames[frame - 1].observations.find(o => o.id === 1)
        assert(velocity, 'Turret control lacks original background motion')
        dx += velocity.dx; dy += velocity.dy
      }
      const left = geometry.x + dx, top = geometry.y + dy, right = left + geometry.width, bottom = top + geometry.height
      assert(left >= 0 && top >= 0 && right <= result.width && bottom <= result.height, 'Turret control left the frame')
      const cells: number[] = []
      for (let y = Math.floor(top / result.cellSize); y < Math.ceil(bottom / result.cellSize); y++) {
        for (let x = Math.floor(left / result.cellSize); x < Math.ceil(right / result.cellSize); x++) cells.push(y * result.columns + x)
      }
      const unsupportedBefore = cells.filter(q => owner(frame, q, initial) !== 1)
      const unsupportedAfter = cells.filter(q => owner(frame, q) !== 1)
      assert.equal(unsupportedAfter.length, 0, `Turret footprint ${cell}@${start} remains unsupported at frame${frame}`)
      frames.push({ frame, cells, unsupportedBefore, unsupportedAfter })
    }
    return { start, cell, end: 27, frameCellSamples: frames.reduce((sum, f) => sum + f.cells.length, 0),
      unsupportedBefore: frames.reduce((sum, f) => sum + f.unsupportedBefore.length, 0), unsupportedAfter: 0, frames }
  })
  return { targets: targets.map(([frame, cell]) => ({ frame, cell, family: owner(frame, cell) })),
    protectedCells: protectedCells.map(([frame, cell]) => ({ frame, cell, family: owner(frame, cell) ?? null })),
    centralEnvelopeCells, rightEnvelopeCells, terminalEnclosures, continuousTurret, viewportTop,
    unresolvedDoor: { frame: 96, cell: 317, family: null },
    limitation: 'Named frozen320 review samples, not a semantic mask or a general ownership guarantee. Prior envelope increases were inspected on adjacent scenery; new terminal additions require separate review. Ambiguous door317 remains unsupported.' }
}

function envelopeDifference(tracks: RegionalTracks, sequence: RegionalSupportSequence, before: MotionCompletion, after: MotionCompletion) {
  assert.equal(after.width, sequence.width); assert.equal(after.height, sequence.height); assert.equal(after.frameCount, sequence.frameCount)
  return [{ name: 'central-figures', ids: [2, 3, 4, 5, 6, 7, 8, 9, 13] }, { name: 'right-carriage-area', ids: [10, 11, 12, 14] }].map(guard => {
    const membership = (result: MotionCompletion) => {
      const members = new Map<string, { frame: number; cell: number; id: number; kind: string; x: number; y: number }>()
      for (const [i, frame] of tracks.frames.entries()) {
        const grid = regionalFineGrid(sequence.pairs[i]), support = frame.observations.filter(o => guard.ids.includes(o.id)).flatMap(o => o.cells.map(cell => grid.cells[cell]))
        if (!support.length) continue
        const left = Math.min(...support.map(c => c.x)), right = Math.max(...support.map(c => c.x + c.width))
        const top = Math.min(...support.map(c => c.y)), bottom = Math.max(...support.map(c => c.y + c.height))
        for (const o of result.frames[i].observations) for (const [kind, cells] of [['motion', o.motionCells], ['holes', o.holeCells],
          ['border', o.borderCells], ['isolated', o.isolatedCells], ['temporal', o.temporalCells]] as const) for (const cell of cells) {
          const g = grid.cells[cell], x = g.x + g.width / 2, y = g.y + g.height / 2
          if (x >= left && x < right && y >= top && y < bottom) members.set(`${frame.frame}:${cell}:${o.id}:${kind}`,
            { frame: frame.frame, cell, id: o.id, kind, x: g.x, y: g.y })
        }
      }
      return members
    }
    const a = membership(before), b = membership(after)
    const added = [...b].filter(([key]) => !a.has(key)).map(([, value]) => value)
    const removed = [...a].filter(([key]) => !b.has(key)).map(([, value]) => value)
    assert.equal(removed.length, 0, 'Terminal border changed an existing inferred envelope membership/provenance')
    return { name: guard.name, before: a.size, after: b.size, added, removed,
      limitation: 'Exact memberships inside broad native320-derived image-coordinate boxes, not semantic masks. For the editor encode the boxes are transferred by coordinates, never by region ID.' }
  })
}

function editorBorderControls(result: MotionCompletion, prior: MotionCompletion) {
  const owner = (frame: number, cell: number, value: MotionCompletion) => value.frames[frame].observations.find(o =>
    [o.measuredCells, o.motionCells, o.holeCells, o.borderCells, o.isolatedCells, o.temporalCells].some(cells => cells.includes(cell)))?.id
  const targets = [113, 114, 115].flatMap(frame => Array.from({ length: 12 }, (_, row) => {
    const cell = row * result.columns + result.columns - 1
    assert.equal(owner(frame, cell, result), 1, 'Actual editor late-border target remains unsupported')
    return { frame, cell, before: owner(frame, cell, prior) ?? null, after: 1 }
  }))
  assert.equal(owner(115, 317, result), undefined, 'Actual editor ambiguous coherent motion was relabelled')
  return { targets, protectedCoherent: { frame: 115, cell: 317, owner: null },
    limitation: 'Actual-encode screenshot controls, not a reviewed semantic character mask; native region IDs were not reused.' }
}

function pocketReviewControls(name: string, result: MotionCompletion, prior: MotionCompletion) {
  const state = (value: MotionCompletion, frame: number, cell: number) => {
    for (const observation of value.frames[frame].observations) {
      for (const [kind, cells] of [['measured', observation.measuredCells], ['motion', observation.motionCells], ['holes', observation.holeCells],
        ['border', observation.borderCells], ['isolated', observation.isolatedCells], ['temporal', observation.temporalCells]] as const) {
        if (cells.includes(cell)) return { id: observation.id, kind, pocket: observation.pocketCells?.includes(cell) ?? false }
      }
    }
    return { id: null, kind: 'unassigned', pocket: false }
  }
  const sample = (frame: number, cell: number) => ({ frame, cell, before: state(prior, frame, cell), after: state(result, frame, cell) })
  if (name === 'market-editor') {
    const targets = Array.from({ length: 6 }, (_, i) => 110 + i).flatMap(frame => [317, 444, 484, 524].map(cell => sample(frame, cell)))
    for (const target of targets) assert.equal(target.after.id, 1, `Actual editor target ${target.cell}@${target.frame} remains unsupported`)
    const protectedCells = Array.from({ length: 6 }, (_, i) => sample(110 + i, 515))
    for (const value of protectedCells) assert.deepEqual(value.after, value.before, 'Editor raw-boundary protected cell changed')
    for (const value of protectedCells) assert.equal(value.after.id, null, 'Editor raw-boundary protected cell became assigned')
    return { targets, protectedCells, priorBorderControls: editorBorderControls(prior, withoutTerminalBorder(prior)),
      limitation: 'Actual browser encode review coordinates; these samples and transferred envelopes are not semantic ownership masks.' }
  }
  if (name === 'market-pan-320') {
    const protectedCells = [[63, 514], [78, 590], [66, 491]].map(([frame, cell]) => sample(frame, cell))
    for (const value of protectedCells) {
      assert.deepEqual(value.after, value.before, `Native protected robe sample ${value.cell}@${value.frame} changed`)
      assert.equal(value.after.id, null, `Native protected robe sample ${value.cell}@${value.frame} became assigned`)
    }
    return { protectedCells, door: sample(96, 317),
      limitation: 'Named native320 review coordinates only; the door sample is reported separately from protected robe samples.' }
  }
  return null
}

/** Audit additive pockets against the complete frozen border-stage implementation. */
async function verifyPockets() {
  const baselineCommit = 'ea88759', baselineCoreCommit = '7a56865'
  const corePath = join(root, 'src/motion-completion.ts'), auditPath = fileURLToPath(import.meta.url)
  const coreSha256 = hash(await readFile(corePath)), auditSha256 = hash(await readFile(auditPath))
  const baselineSource = execFileSync('git', ['show', `${baselineCommit}:src/motion-completion.ts`], { cwd: root, encoding: 'utf8' })
  assert.equal(baselineSource, execFileSync('git', ['show', `${baselineCoreCommit}:src/motion-completion.ts`], { cwd: root, encoding: 'utf8' }),
    'Documented pre-pocket and border-core baselines differ')
  const baselineJavascript = stripTypeScriptTypes(baselineSource, { mode: 'transform' })
    .replace("from './regions.ts'", `from '${pathToFileURL(join(root, 'src/regions.ts')).href}'`)
  const priorCore = await import(`data:text/javascript;base64,${Buffer.from(baselineJavascript).toString('base64')}`) as { completeMotionSupport: typeof completeMotionSupport }
  const historicalReports = []
  for (const [filename, schemaVersion] of [['regional-completion-check.json', 6], ['regional-border-completion-check.json', 7]] as const) {
    const path = join(output, filename), encoded = await readFile(path), report = JSON.parse(encoded.toString())
    assert.equal(report.schemaVersion, schemaVersion, 'Historical audit schema changed')
    if (schemaVersion === 7) assert.equal(report.coreSha256, hash(baselineSource), 'Historical border report does not cover the pre-pocket core')
    historicalReports.push({ path, schemaVersion, sha256: hash(encoded), coreSha256: report.coreSha256 })
  }
  const configurations: { name: string; options: MotionCompletionOptions }[] = [
    { name: 'default', options: {} },
    { name: 'without-repairs', options: { fillIsolated: false, bridgeTemporal: false } },
    { name: 'geometry-disabled', options: { maxHoleDistance: 0, maxBorderDistance: 0 } },
  ]
  const scenes = []
  let nativeControl: { tracks: RegionalTracks; sequence: RegionalSupportSequence } | undefined
  for (const name of [...names, 'market-editor']) {
    const input = join(output, name === 'market-pan-320' ? 'regional-identity-audit.json' : `regional-${name}.json`)
    const encoded = await readFile(input), snapshot = JSON.parse(encoded.toString()) as Snapshot
    const { tracks } = snapshot, pairs = snapshot.grids ?? snapshot.motion?.pairs, frozen = snapshot.families ?? snapshot.motionHistory
    assert(tracks && pairs && frozen, `${name}: frozen scene evidence is incomplete`)
    const sequence: RegionalSupportSequence = { width: tracks.width, height: tracks.height, frameCount: tracks.frameCount,
      pairs: pairs.map(pair => ({ frame: pair.frame, flow: { width: tracks.width, height: tracks.height }, grids: [regionalFineGrid(pair)] })) }
    const families = groupMotionHistories(tracks)
    assert.deepEqual(families.families, frozen.families, `${name}: original motion families changed`)
    assert.deepEqual(families.frames, frozen.frames, `${name}: original measured observations changed`)
    const inputSha256 = hash(JSON.stringify({ tracks, sequence, families })), results = []
    if (name === 'market-pan-320') nativeControl = { tracks, sequence }
    for (const run of configurations) {
      const started = performance.now(), completed = completeMotionSupport(sequence, families, run.options), milliseconds = performance.now() - started
      const prior = priorCore.completeMotionSupport(sequence, families, run.options), stripped = withoutPockets(completed)
      assert.deepEqual(stripped, prior, `${name}/${run.name}: pockets changed earlier support, provenance, donors, or metadata`)
      const initial = completed.options.bridgeTemporal ? completeMotionSupport(sequence, families, { ...run.options, bridgeTemporal: false }) : completed
      if (initial !== completed) validate(sequence, families, initial, initial)
      const metrics = validate(sequence, families, completed, initial)
      if (run.name === 'without-repairs') assert.equal(metrics.pocketMotionCells + metrics.pocketIsolatedCells, 0, 'Disabled cleanup added pockets')
      if (run.name === 'geometry-disabled') assert(completed.frames.every(frame => frame.counts.holes === 0 && frame.counts.border === 0),
        'Disabled geometry added holes or borders')
      const envelopeChanges = name === 'market-pan-320' || name === 'market-editor'
        ? envelopeDifference(nativeControl!.tracks, nativeControl!.sequence, prior, completed) : null
      const additions = completed.frames.flatMap((frame, index) => frame.observations.flatMap(o => (o.pocketCells ?? []).map(cell => {
        const raw = regionalFineGrid(sequence.pairs[index]).cells[cell]
        return { frame: frame.frame, cell, id: o.id, kind: o.motionCells.includes(cell) ? 'motion' : 'isolated',
          x: raw.x, y: raw.y, width: raw.width, height: raw.height, coherent: raw.coherent, accepted: raw.accepted,
          dx: raw.dx, dy: raw.dy, spread: raw.spread }
      })))
      assert.equal(additions.length, metrics.pocketMotionCells + metrics.pocketIsolatedCells, 'Pocket report omitted additions')
      results.push({ name: run.name, options: completed.options, milliseconds,
        priorOutputSha256: hash(JSON.stringify(prior)), strippedOutputSha256: hash(JSON.stringify(stripped)),
        outputSha256: hash(JSON.stringify(completed)), earlierSupportAndProvenanceExactlyPreserved: true, ...metrics,
        additions, envelopeChanges, reviewControls: run.name === 'default' ? pocketReviewControls(name, completed, prior) : null })
      console.log(`${name} ${run.name}: ${metrics.pocketMotionCells} coherent + ${metrics.pocketIsolatedCells} empty pocket cells; prior output exactly preserved`)
    }
    assert.equal(hash(JSON.stringify({ tracks, sequence, families })), inputSha256, `${name}: pocket completion mutated original evidence`)
    scenes.push({ name, input, sha256: hash(encoded), inputSha256, source: snapshot.source, decode: snapshot.decode ?? null,
      width: sequence.width, height: sequence.height, frameCount: sequence.frameCount, results,
      checks: { earlierSupportAndProvenanceExactlyPreserved: true, measuredFamiliesAndOriginalInputsUnchanged: true,
        completeEightConnectedUnassignedComponents: true, atMostFourCellsAndNoFrameEdge: true,
        externalEightNeighborsOneFrozenFamily: true, multiCellPocketsEmptyAndThin: true,
        coherentPocketsSingletonWithOwnFlowAndAbsoluteFrozenRingClearance: true,
        temporalContradictionAndFullRawTrajectoryVeto: true, pocketsExcludedFromPriorEvidenceAndDonors: true,
        optionalSortedDisjointSubsetMetadata: true, priorStageInvariantsRetained: true,
        cleanupDisabledExactlyMatchesBaseline: true, geometryDisabledAfterStrippingPocketsExactlyMatchesBaseline: true,
        fullAdditionsAndExactEnvelopeChangesReported: true } })
  }
  assert.equal(hash(await readFile(corePath)), coreSha256, 'Completion implementation changed during pocket audit; rerun')
  assert.equal(hash(await readFile(auditPath)), auditSha256, 'Audit implementation changed during pocket audit; rerun')
  for (const historical of historicalReports) assert.equal(hash(await readFile(historical.path)), historical.sha256, 'Historical report changed during pocket audit')
  const path = join(output, 'regional-pocket-completion-check.json')
  await writeFile(path, JSON.stringify({ schema: 'cadence-regional-completion-diagnostics', schemaVersion: 8,
    mode: 'pockets-only', completedAt: new Date().toISOString(), coreSha256, auditSha256,
    baselineCommit, baselineCoreCommit, baselineCoreSha256: hash(baselineSource), historicalReports,
    limitations: [
      'Structural inference checks and frozen coordinate controls, not semantic ownership or recovered source pixels.',
      'Pockets are final additive subsets of motion or isolated cells. Removing them restores every prior output field exactly, including counts and provenance.',
      'Pocket components are computed from the frozen post-border raster, including unresolved coherent and mixed motion cells. No accepted pocket can become a donor, seed, border path, or new boundary.',
      'Coherent pockets use their own compatible flow and require the complete eight-neighbor boundary ring to exceed the absolute competitor margin against frozen final owners and unassigned incompatible raw flow. Earlier motion stages retain their original seed-relative margins.',
      'Every added cell retains the local transported contradiction veto and full visible raw-history veto. These are rejection checks, not ownership proof.',
      'Geometry-disabled runs may retain pockets because the isolated and temporal repair flags remain enabled. Exact baseline equality is checked after removing pocket additions.',
      'All additions and full exact envelope membership changes are listed for visual review. Native320 coordinate envelopes include nearby scenery and are transferred to the editor snapshot by coordinates, never by region IDs.',
      'Named native robe samples and browser raw-boundary samples remain unassigned. Other additions still require visual review; numerical checks do not certify character boundaries.',
      'Historical schema6 and schema7 reports are preserved byte-for-byte and are not rewritten by this audit.',
    ], scenes }, null, 2) + '\n')
  console.log(`Pocket completion diagnostic summary: ${path}`)
}

/** Verify a reject-only finite-input guard without repeating the full invariant audit. */
async function verifyFiniteGuard(reference: string) {
  assert(/^[a-f\d]{7,40}$/i.test(reference), 'Expected the audited pre-guard commit hash')
  const historical = (path: string) => execFileSync('git', ['show', `${reference}:${path}`], { cwd: root, encoding: 'utf8' })
  const beforeSource = historical('src/motion-completion.ts'), corePath = join(root, 'src/motion-completion.ts')
  const afterSource = await readFile(corePath, 'utf8'), auditPath = fileURLToPath(import.meta.url), verifierHash = hash(await readFile(auditPath))
  const anchor = '      const id = observation.id, velocity = context.velocities.get(id)!\n'
  const guard = '      if (![velocity.dx, velocity.dy].every(Number.isFinite)) continue\n'
  assert.equal(beforeSource.split(anchor).length, 2, 'Guard insertion point is not unique')
  assert.equal(afterSource, beforeSource.replace(anchor, anchor + guard), 'Core contains changes beyond the exact finite-input guard')
  const reportPath = join(output, 'regional-completion-check.json'), reportBytes = await readFile(reportPath)
  type AuditedScene = { name: string; sha256: string; inputHash: string; results: { name: string }[]; checks: Record<string, boolean> }
  const report = JSON.parse(reportBytes.toString()) as { schemaVersion: number; coreSha256: string; auditSha256: string; scenes: AuditedScene[] }
  assert.equal(report.schemaVersion, 6, 'Expected the completed frozen schema6 audit')
  assert.equal(report.coreSha256, hash(beforeSource), 'Full report did not audit this pre-guard core')
  assert.equal(report.auditSha256, hash(historical('tests/regional-completion.ts')), 'Full report audit source differs from the baseline commit')
  assert.deepEqual(report.scenes.map(scene => scene.name), names, 'Full report lacks the seven cached datasets')
  const importPath = pathToFileURL(join(root, 'src/regions.ts')).href
  const javascript = stripTypeScriptTypes(beforeSource, { mode: 'transform' }).replace("from './regions.ts'", `from '${importPath}'`)
  const before = await import(`data:text/javascript;base64,${Buffer.from(javascript).toString('base64')}`) as { completeMotionSupport: typeof completeMotionSupport }
  const checks = []
  for (const audited of report.scenes) {
    assert.deepEqual(audited.results.map(run => run.name), runs.map(run => run.name), 'Full report configuration coverage changed')
    assert(Object.values(audited.checks).every(value => value === true), 'Full report has an unsuccessful invariant check')
    assert(audited.checks.geometryDisableWorks, 'Full report lacks the geometry-disabled control')
    const input = join(output, audited.name === 'market-pan-320' ? 'regional-identity-audit.json' : `regional-${audited.name}.json`)
    const encoded = await readFile(input)
    assert.equal(hash(encoded), audited.sha256, 'Cached input differs from the full audit')
    const snapshot = JSON.parse(encoded.toString()) as Snapshot, { tracks } = snapshot, pairs = snapshot.grids ?? snapshot.motion?.pairs
    const frozen = snapshot.families ?? snapshot.motionHistory
    assert(pairs && frozen, 'Cached motion histories are unavailable')
    const sequence: RegionalSupportSequence = { width: tracks.width, height: tracks.height, frameCount: tracks.frameCount,
      pairs: pairs.map(pair => ({ frame: pair.frame, flow: { width: tracks.width, height: tracks.height }, grids: [regionalFineGrid(pair)] })) }
    const families = groupMotionHistories(tracks)
    assert.deepEqual(families.frames, frozen.frames, 'Generated family velocities changed')
    const finite = (frames: RegionalTracks['frames']) => {
      let count = 0
      for (const frame of frames) for (const observation of frame.observations) {
        assert(Number.isFinite(observation.dx) && Number.isFinite(observation.dy), `${audited.name}: guard could reject original observation ${observation.id}@${frame.frame}`)
        count++
      }
      return count
    }
    const finiteObservations = { regional: finite(tracks.frames), frozenFamilies: finite(frozen.frames), generatedFamilies: finite(families.frames) }
    assert.equal(hash(JSON.stringify({ tracks, sequence, families })), audited.inputHash, 'Regenerated input differs from the full audit')
    const prior = JSON.stringify(before.completeMotionSupport(sequence, families)), current = JSON.stringify(completeMotionSupport(sequence, families))
    assert.equal(current, prior, `${audited.name}: default output bytes changed after the guard`)
    assert.equal(hash(JSON.stringify({ tracks, sequence, families })), audited.inputHash, 'Default replay mutated input')
    checks.push({ name: audited.name, input, inputSha256: audited.sha256, finiteObservations,
      inheritedConfigurations: audited.results.length + 1, defaultOutputSha256: hash(current), defaultByteEquality: true })
    console.log(`${audited.name}: finite original/generated velocities; default output byte-identical`)
  }
  assert.equal(hash(await readFile(corePath)), hash(afterSource), 'Core changed during guard verification')
  assert.equal(hash(await readFile(auditPath)), verifierHash, 'Verifier changed during guard verification')
  assert.equal(hash(await readFile(reportPath)), hash(reportBytes), 'Full report changed during guard verification')
  const path = join(output, 'regional-completion-finite-guard-check.json')
  await writeFile(path, JSON.stringify({ schema: 'cadence-regional-completion-finite-guard', completedAt: new Date().toISOString(),
    baselineCommit: reference, beforeCoreSha256: hash(beforeSource), afterCoreSha256: hash(afterSource),
    fullReportPath: reportPath, fullReportSha256: hash(reportBytes), fullAuditSha256: report.auditSha256, verifierSha256: verifierHash,
    exactAddedGuard: guard.trim(), exactInsertionAnchor: anchor.trim(), exactGuardOnlySourceDelta: true,
    guardInapplicableToAllAuditedInputs: true, inheritedConfigurations: checks.reduce((sum, row) => sum + row.inheritedConfigurations, 0),
    directByteEqualityReplays: checks.length, checks,
    limitation: 'The 63 configurations and 7 geometry-disabled controls were independently audited on the pre-guard core. This exact reject-only guard cannot reject any of their unchanged finite family velocities, independent of completion settings. Only the seven defaults are directly replayed byte-for-byte here; the full invariant audit is not rerun. This is not a pixel-ownership claim.',
  }, null, 2) + '\n')
  console.log(`Finite-guard attestation: ${path}`)
}

if (process.argv[2] === '--verify-finite-guard' && process.argv.length === 4) {
  await verifyFiniteGuard(process.argv[3])
  process.exit(0)
}
if (process.argv.length === 3 && process.argv[2] === '--pockets-only') {
  await verifyPockets()
  process.exit(0)
}
const defaultsOnly = process.argv.length === 3 && process.argv[2] === '--defaults-only'
if (process.argv.length > 2 && !defaultsOnly) throw new Error('Expected: node --import tsx tests/regional-completion.ts [--pockets-only | --defaults-only | --verify-finite-guard <pre-guard commit>]')
const corePath = join(root, 'src/motion-completion.ts'), coreHash = hash(await readFile(corePath))
const auditPath = fileURLToPath(import.meta.url), auditHash = hash(await readFile(auditPath)), scenes = []
const priorReference = '1fc282a', priorSource = execFileSync('git', ['show', `${priorReference}:src/motion-completion.ts`], { cwd: root, encoding: 'utf8' })
const priorJavascript = stripTypeScriptTypes(priorSource, { mode: 'transform' })
  .replace("from './regions.ts'", `from '${pathToFileURL(join(root, 'src/regions.ts')).href}'`)
const priorCore = await import(`data:text/javascript;base64,${Buffer.from(priorJavascript).toString('base64')}`) as { completeMotionSupport: typeof completeMotionSupport }
let nativeControl: { tracks: RegionalTracks; sequence: RegionalSupportSequence } | undefined
for (const name of [...names, 'market-editor']) {
  const input = join(output, name === 'market-pan-320' ? 'regional-identity-audit.json' : `regional-${name}.json`)
  const encoded = await readFile(input).catch(cause => { throw new Error(`Optional cached scene unavailable: ${input}. Restore the local frozen report; this audit does not decode footage.`, { cause }) })
  const snapshot = JSON.parse(encoded.toString()) as Snapshot, { tracks } = snapshot, pairs = snapshot.grids ?? snapshot.motion?.pairs
  assert(pairs && tracks, `${name}: missing cached tracks or motion grids`)
  const sequence: RegionalSupportSequence = { width: tracks.width, height: tracks.height, frameCount: tracks.frameCount,
    pairs: pairs.map(pair => ({ frame: pair.frame, flow: { width: tracks.width, height: tracks.height }, grids: [regionalFineGrid(pair)] })) }
  if (name === 'market-pan-320') nativeControl = { tracks, sequence }
  const families = groupMotionHistories(tracks), frozen = snapshot.families ?? snapshot.motionHistory
  assert(frozen, `${name}: missing original motion families`)
  assert.deepEqual(families.families, frozen.families, `${name}: completion must start from unchanged motion-only families`)
  assert.deepEqual(families.frames, frozen.frames, `${name}: original measured support changed`)
  const originalHash = hash(JSON.stringify({ tracks, sequence, families })), results = []
  let defaultCompletion: MotionCompletion | undefined, defaultInitial: MotionCompletion | undefined
  for (const run of defaultsOnly ? runs.slice(0, 2) : runs) {
    const started = performance.now(), completed = completeMotionSupport(sequence, families, run.options), milliseconds = performance.now() - started
    const initial = completed.options.bridgeTemporal ? completeMotionSupport(sequence, families, { ...run.options, bridgeTemporal: false }) : completed
    if (run.name === 'default') { defaultCompletion = completed; defaultInitial = initial }
    const priorStageSha256 = hash(JSON.stringify(baselineView(initial)))
    if (['default', 'without-repairs', 'isolated-only', 'temporal-only'].includes(run.name)) {
      assert.equal(priorStageSha256, baselineHashes[name], `${name}: disabled-temporal spatial baseline changed`)
    }
    if (initial !== completed) validate(sequence, families, initial, initial)
    const metrics = validate(sequence, families, completed, initial)
    const prior = run.name === 'default' ? priorCore.completeMotionSupport(sequence, families, run.options) : undefined
    const prePocket = withoutPockets(completed)
    if (prior) assert.deepEqual(withoutTerminalBorder(prePocket), prior, 'Terminal stage altered earlier support or provenance')
    const envelopeChanges = prior && (name === 'market-pan-320' || name === 'market-editor')
      ? envelopeDifference(nativeControl!.tracks, nativeControl!.sequence, prior, prePocket) : null
    results.push({ name: run.name, options: completed.options, milliseconds, priorStageSha256, ...metrics,
      repairExamples: run.name === 'default' ? repairExamples(completed) : null,
      characterExposure: name === 'market-pan-320' ? characterExposure(tracks, sequence, completed) : null,
      reviewControls: name === 'market-pan-320' && prior ? marketControls(tracks, sequence, families, prePocket, initial, prior)
        : name === 'market-editor' && prior ? editorBorderControls(prePocket, prior) : null,
      preBorderOutputSha256: prior ? hash(JSON.stringify(prior)) : null,
      earlierSupportAndProvenanceExactlyPreserved: prior ? true : null, envelopeChanges,
      terminalBorderAdditions: run.name === 'default' ? completed.frames.flatMap(frame => frame.observations.flatMap(o =>
        o.terminalBorderCells?.length ? [{ frame: frame.frame, id: o.id, cells: o.terminalBorderCells }] : [])) : null })
    console.log(`${name} ${run.name}: ${metrics.cells.measured} measured + ${metrics.cells.motion} motion + ${metrics.cells.holes} hole + ${metrics.cells.border} border cells; `
      + `${metrics.cells.isolated} isolated + ${metrics.cells.temporal} temporal; ${(metrics.inferredAreaFraction * 100).toFixed(2)}% inferred area; ${milliseconds.toFixed(1)} ms`)
  }
  const disabled = completeMotionSupport(sequence, families, { maxHoleDistance: 0, maxBorderDistance: 0 })
  assert(disabled.frames.every(frame => frame.counts.holes === 0 && frame.counts.border === 0), 'Disabled geometry inferred cells')
  assert.deepEqual(withoutPockets(disabled), priorCore.completeMotionSupport(sequence, families, { maxHoleDistance: 0, maxBorderDistance: 0 }),
    'Zero border reach changed pre-terminal output')
  assert(defaultCompletion && defaultInitial)
  const disabledInitial = completeMotionSupport(sequence, families, { maxHoleDistance: 0, maxBorderDistance: 0, bridgeTemporal: false })
  const motionAssignments = (value: MotionCompletion) => value.frames.map(frame => ({ frame: frame.frame,
    observations: frame.observations.map(observation => ({ id: observation.id, cells: observation.motionCells })) }))
  assert.deepEqual(motionAssignments(disabledInitial), motionAssignments(defaultInitial), 'Geometry settings affected original local motion associations')
  validate(sequence, families, disabledInitial, disabledInitial)
  validate(sequence, families, disabled, disabledInitial)
  assert.equal(hash(JSON.stringify({ tracks, sequence, families })), originalHash, `${name}: raw inputs mutated`)
  scenes.push({ name, input, sha256: hash(encoded), inputHash: originalHash, source: snapshot.source, decode: snapshot.decode ?? null,
    width: tracks.width, height: tracks.height, frameCount: tracks.frameCount, familyCount: families.families.length, results,
    checks: { motionOnlyBaseline: true, originalInputsUnchanged: true, measuredIdsAndCellsPreserved: true, remainingMotionBlockersPreserved: true,
      inferredDisjoint: true, originalSeededPathsWithoutCornerCuts: true, localOriginalSeedHulls: true, competitorClearance: true,
      localMotionAssociationsPreserved: true, motionAssociationsHaveValidatedEvidence: true, transportedContradictionVeto: true,
      disabledTemporalSpatialBaselineUnchanged: true, isolatedImmutableCardinalAndDiagonalGuard: true, temporalFullFootprintImmutableDonors: true,
      supplementalMotionUsesFirstPassOnly: true, sceneRepairsHaveFullRawTrajectoryVeto: true, originalSeedRelativeMotionSeparation: true,
      clippedFootprintsNeverPositiveDonors: true, visibleHistoryCheckedBeyondClipping: true,
      witnessPathsRejectViewportReentry: true, leadingAndTrailingRunsRequireTwoFullDonors: true,
      terminalEnclosuresUseFrozenEightNeighborRing: true, terminalEnclosuresAbsentFromIndependentFirstPass: true,
      terminalEnclosuresExcludedFromEarlierEvidenceAndDonors: true,
      terminalBorderExcludedFromEarlierEvidenceAndDonors: true, terminalBorderUsesOnlyFrozenTemporalSeeds: true,
      terminalBorderPathsAndCurrentClearance: true, terminalBorderCandidatesHaveNoRawVector: true,
      defaultEarlierSupportAndProvenanceExactlyPreserved: true, geometryDisabledWithoutPocketsExactlyMatchesPriorCore: true,
      historicalReviewControlsExcludePockets: true,
      actualCellAreas: true, finalNoPairFrameAbsent: true, geometryDisableWorks: true, localMotionIndependentOfGeometry: true } })
}
assert.equal(hash(await readFile(corePath)), coreHash, 'Completion implementation changed during this run; rerun the audit')
assert.equal(hash(await readFile(auditPath)), auditHash, 'Audit implementation changed during this run; rerun the audit')
const path = join(output, defaultsOnly ? 'regional-border-completion-check.json' : 'regional-completion-check.json')
await writeFile(path, JSON.stringify({ schema: 'cadence-regional-completion-diagnostics', schemaVersion: 7, completedAt: new Date().toISOString(),
  mode: defaultsOnly ? 'defaults-only' : 'parameter-matrix',
  coreSha256: coreHash, auditSha256: auditHash, preBorderCommit: priorReference, preBorderCoreSha256: hash(priorSource),
  limitations: [
    'Structural invariants and geometric inference coverage, not recovered layers or pixel-accurate ownership.',
    'Motion cells associate existing coherent flow with a family; holes and borders have no measured vector. Neither category changes original tracking, timing or seed reach.',
    'Background and character regions may already share motion families. Preserving observed labels does not certify their semantic correctness.',
    'Market320 character envelopes use manually inspected region IDs and include adjacent background. Exposure is a review counter, not an error rate.',
    'The character envelope regression controls compare aggregate inferred-cell counts, not exact membership masks. Named protected cells are checked separately.',
    'Zero inferred character-envelope cells does not imply complete background coverage. Low-evidence interiors, sky and borders can remain unknown.',
    'All wholly unobserved objects remain ambiguous; competing observed-family clearance cannot protect objects with no accepted evidence.',
    'Sparse accepted samples without a vector remain unknown, not contradictory motion. Geometry may infer their owner but cannot certify it.',
    'Original local inference retains its two-pair center veto. New scene repairs also inspect every visible raw footprint, including clipped slivers and already-labelled flow after an earlier donor; this scan is only a veto, not proof of ownership.',
    'Scene motion association uses frozen first-pass spatial and isolated donors, then spatial completion reruns once with unchanged original seeds. Empty-run repair uses this frozen second pass; temporal repairs never become donors.',
    'Interior repairs require full-footprint donors on both sides. Leading/trailing runs require two whole donors on the observed side and an uncontradicted path to the true opposite scene endpoint. Missing history is not an endpoint.',
    'Clipped footprints are traversal/veto evidence only, never positive donors. Fully outside paths must continue to a true scene endpoint without re-entering; empty intersections are not witnesses.',
    'Matching full-cell footprints reduces sampling ambiguity, but donors may themselves be inferred. Same-motion held drawings can still remain ambiguous.',
    'Scene-wide motion associations depend on spatial donor settings; only original local motion is independent of geometry. Their original seed-relative competitor and contradiction margins remain enforced.',
    'Terminal enclosures require eight agreeing frozen neighbors after temporal repair. Their metadata marks a subset of motion/isolated outputs, never additional cells; they cannot become geometry evidence or donors.',
    'Terminal border additions are separately marked border-cell subsets. They use same-frame frozen temporal seeds, never feed earlier passes, and do not claim new observed pixels.',
    'Terminal border paths may cross existing same-family completed support. Newly traversed unknown or compatible unassigned flow requires local and full visible-history vetoes; candidates themselves must have no vector.',
    'Terminal border clearance uses the frozen completed raster and incompatible raw motion. Original measured-seed distance does not apply to this separate temporal-seeded stage.',
    'Local and scene-supported motion use temporal witnesses. Terminal enclosed motion instead uses its own coherent flow, eight spatial neighbors, original separation and temporal contradiction vetoes; it does not require temporal donor anchors.',
    'Before terminal border completion, native320 top-edge source24 lacks six cells with only one whole-footprint donor. Door317 remains ambiguous. Browser/native evidence differs; fixing reviewed samples does not prove all holes are repaired.',
    'Editor snapshot envelope comparisons transfer native320 image-coordinate boxes, not region IDs. Full added/removed membership lists are review controls, not semantic ownership truth.',
    'Historical border-mode ownership controls and baseline comparisons remove terminal pockets. Use --pockets-only for the separate pocket additions, exact envelope changes and protected-sample audit.',
    'Coverage uses actual analysis-cell area, including the half-height final row at 320x180. It is not source-pixel accuracy; cells are counted per frame.',
    'Nondefault runs are sensitivity controls, not recommended settings. Comparing coverage totals does not imply one inferred-cell set contains another.',
    'Reported timings cover completion only; cached report parsing, flow estimation, video decode and rendering are excluded.',
  ], scenes }, null, 2) + '\n')
console.log(`Completion diagnostic summary: ${path}`)
