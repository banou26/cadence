// Optional exact-editor diagnostic: node --import tsx tests/regional-remaining-holes.ts
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { completeMotionSupport } from '../src/motion-completion.ts'
import type { MotionHistoryGroups } from '../src/motion-groups.ts'
import { regionalFineGrid, type RegionalSupportSequence } from '../src/regions.ts'
import type { MotionGrid } from '../src/regional-types.ts'

const output = fileURLToPath(new URL('../test/out/layers-market-pan/diagnostics/', import.meta.url))
const encoded = await readFile(`${output}regional-market-editor.json`)
const snapshot = JSON.parse(encoded.toString()) as {
  source: { fps: number; frameCount: number; path: string; sha256: string }
  tracks: { width: number; height: number; frameCount: number }
  grids: { frame: number; grids: MotionGrid[] }[]
  families?: MotionHistoryGroups; motionHistory?: MotionHistoryGroups
}
const families = (snapshot.families ?? snapshot.motionHistory)!
const { width, height, frameCount } = snapshot.tracks
const sequence: RegionalSupportSequence = { width, height, frameCount, pairs: snapshot.grids.map(pair => ({
  frame: pair.frame, flow: { width, height }, grids: [regionalFineGrid(pair)],
})) }
const completion = completeMotionSupport(sequence, families)
const columns = completion.columns, cellSize = completion.cellSize
const kinds = ['measuredCells', 'motionCells', 'holeCells', 'borderCells', 'isolatedCells', 'temporalCells'] as const
const measured = new Map(families.frames.map(frame => [frame.frame,
  new Map(frame.observations.flatMap(o => o.cells.map(p => [p, o.id] as const)))]))
const velocities = new Map(families.frames.map(frame => [frame.frame, new Map(frame.observations.map(o => [o.id, o]))]))
const completed = new Map(completion.frames.map(frame => [frame.frame, new Map(frame.observations.flatMap(o =>
  kinds.flatMap(kind => o[kind].map(p => [p, { id: o.id, kind,
    enclosed: o.enclosedCells?.includes(p) ?? false,
    terminalBorder: o.terminalBorderCells?.includes(p) ?? false }] as const))))]))
const grids = new Map(sequence.pairs.map(pair => [pair.frame, regionalFineGrid(pair)]))
const informative = (raw: MotionGrid['cells'][number]) => raw.coherent || raw.dx !== null || raw.dy !== null
const fits = (raw: MotionGrid['cells'][number], velocity: { dx: number; dy: number }) => raw.coherent
  && raw.accepted > 0 && raw.dx !== null && raw.dy !== null && raw.spread !== null
  && Number.isFinite(raw.spread) && raw.spread >= 0 && raw.spread <= 1
  && Math.hypot(raw.dx - velocity.dx, raw.dy - velocity.dy) <= families.options.tolerance
const distance = (a: number, b: number) => Math.max(Math.abs(a % columns - b % columns),
  Math.abs(Math.floor(a / columns) - Math.floor(b / columns)))

function state(frame: number, cell: number) {
  const raw = grids.get(frame)!.cells[cell]
  return { cell, raw, measuredFamily: measured.get(frame)!.get(cell) ?? null,
    completion: completed.get(frame)!.get(cell) ?? null }
}

function component(frame: number, start: number, frozen: boolean) {
  const labels = completed.get(frame)!
  const label = (cell: number) => {
    const value = labels.get(cell)
    return frozen && (value?.enclosed || value?.terminalBorder) ? undefined : value
  }
  if (label(start)) return null
  const cells = new Set([start]), frontier = new Set<number>(), queue = [start]
  let touchesEdge = false
  for (const cell of queue) {
    const x = cell % columns, y = Math.floor(cell / columns)
    if (x === 0 || x === columns - 1 || y === 0 || y === completion.rows - 1) touchesEdge = true
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if ((!dx && !dy) || x + dx < 0 || x + dx >= columns || y + dy < 0 || y + dy >= completion.rows) continue
      const other = (y + dy) * columns + x + dx
      if (label(other)) frontier.add(other)
      else if (!cells.has(other)) { cells.add(other); queue.push(other) }
    }
  }
  return { frozen, touchesEdge, cells: [...cells].sort((a, b) => a - b).map(cell => state(frame, cell)),
    frontier: [...frontier].sort((a, b) => a - b).map(cell => state(frame, cell)),
    frontierFamilies: [...new Set([...frontier].map(cell => label(cell)!.id))] }
}

function trajectory(frame: number, cell: number, family: number, direction: number) {
  const geometry = grids.get(frame)!.cells[cell], rows = []
  let dx = 0, dy = 0, at = frame
  for (;;) {
    const velocity = velocities.get(at)?.get(family)
    const left = geometry.x + dx, top = geometry.y + dy
    const right = left + geometry.width, bottom = top + geometry.height
    const projected = []
    for (let y = Math.floor(Math.max(0, top) / cellSize); y < Math.ceil(Math.min(height, bottom) / cellSize); y++) {
      for (let x = Math.floor(Math.max(0, left) / cellSize); x < Math.ceil(Math.min(width, right) / cellSize); x++) {
        const q = y * columns + x, s = state(at, q)
        const overlap = Math.max(0, Math.min(right, s.raw.x + s.raw.width) - Math.max(left, s.raw.x))
          * Math.max(0, Math.min(bottom, s.raw.y + s.raw.height) - Math.max(top, s.raw.y))
        projected.push({ ...s, overlap, fraction: overlap / (geometry.width * geometry.height),
          contradictory: s.measuredFamily !== null && s.measuredFamily !== family
            || !!velocity && informative(s.raw) && !fits(s.raw, velocity) })
      }
    }
    rows.push({ frame: at, dx, dy, velocity: velocity ? { dx: velocity.dx, dy: velocity.dy } : null,
      whole: left >= 0 && top >= 0 && right <= width && bottom <= height,
      fullSpatialDonor: projected.length > 0 && projected.every(p => p.completion?.id === family
        && !p.completion.enclosed && !p.completion.terminalBorder && p.completion.kind !== 'temporalCells'),
      projected })
    const next = at + direction, transport = velocities.get(direction > 0 ? at : next)?.get(family)
    if (!velocity || !grids.has(next) || !transport) break
    dx += direction * transport.dx; dy += direction * transport.dy; at = next
  }
  return { direction, firstBlocker: rows.find(row => row.projected.some(p => p.contradictory)) ?? null,
    firstSpatialDonor: rows.find(row => row.frame !== frame && row.fullSpatialDonor) ?? null, rows }
}

const targets = [
  { name: 'door-apex', cell: 317 }, { name: 'door-crop-left', cell: 515 },
  { name: 'turret-top', cell: 444 }, { name: 'turret-middle', cell: 484 }, { name: 'turret-bottom', cell: 524 },
]
const report = {
  schema: 'cadence-remaining-hole-diagnostic', head: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(),
  completionSourceSha256: createHash('sha256').update(await readFile(new URL('../src/motion-completion.ts', import.meta.url))).digest('hex'),
  snapshotSha256: createHash('sha256').update(encoded).digest('hex'), source: snapshot.source,
  screenshotMapping: {
    method: 'OpenCV TM_SQDIFF_NORMED against candidate completed panels, best integer-percent scale 96%',
    door: { screenshot: '/home/banou/screenshots/2026-09/2026-09-24-05-24-04-imf0mn.png',
      panelCropAtScale: { x: 808, y: 14 }, cells: [317, 515],
      candidateMatches: [{ frame: 115, error: 0.0006992818671278656 }, { frame: 114, error: 0.0007047607214190066 },
        { frame: 113, error: 0.0007081925286911428 }, { frame: 110, error: 0.00071175821358338 }] },
    turret: { screenshot: '/home/banou/screenshots/2026-09/2026-09-24-05-28-25-8byldl.png',
      panelCropAtScale: { x: 36, y: 187 }, cells: [444, 484, 524],
      candidateMatches: [{ frame: 110, error: 0.0006295803468674421 }, { frame: 113, error: 0.0006325348513200879 },
        { frame: 114, error: 0.0006332217599265277 }, { frame: 115, error: 0.0006344100693240762 }] },
    limitation: 'Held pixels make source 110/113/114/115 nearly indistinguishable. Crops do not uniquely identify source frame. Source116 has no completion and cannot match.',
  },
  targets: targets.map(target => {
    const frame = 114, family = 1, current = state(frame, target.cell)
    const seeds = families.frames.find(f => f.frame === frame)!.observations.find(o => o.id === family)!.cells
    const nearSeeds = seeds.map(cell => ({ cell, distance: distance(cell, target.cell) })).sort((a, b) => a.distance - b.distance).slice(0, 12)
    const fixedCellHistory = completion.frames.map(f => ({ frame: f.frame, ...state(f.frame, target.cell) }))
    return { ...target, column: target.cell % columns, row: Math.floor(target.cell / columns), frame, family, current,
      nearSeeds, components: [false, true].map(frozen => component(frame, target.cell, frozen)),
      neighbors: [-columns - 1, -columns, -columns + 1, -1, 1, columns - 1, columns, columns + 1]
        .map(offset => state(frame, target.cell + offset)),
      fixedCellHistory, trajectories: [-1, 1].map(direction => trajectory(frame, target.cell, family, direction)),
      lateFrames: fixedCellHistory.filter(h => h.frame >= 100).map(h => ({ frame: h.frame, raw: h.raw,
        completion: h.completion, outputFrames60: Array.from({ length: 293 }, (_, i) => i)
          .filter(i => Math.floor(i * snapshot.source.fps / 60) === h.frame) })),
    }
  }),
}
await writeFile(`${output}regional-remaining-holes.json`, JSON.stringify(report, null, 2) + '\n')
console.log(JSON.stringify(report.targets.map(t => ({ name: t.name, cell: t.cell, current: t.current,
  trajectories: t.trajectories.map(({ direction, firstBlocker, firstSpatialDonor }) => ({ direction,
    firstBlocker: firstBlocker ? { frame: firstBlocker.frame, cells: firstBlocker.projected.filter(p => p.contradictory) } : null,
    firstSpatialDonor: firstSpatialDonor?.frame ?? null })) })), null, 2))
