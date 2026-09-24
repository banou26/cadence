// Compare motion hypotheses using identical, genuinely observed source pixels.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { CV_8UC3, INTER_AREA, Mat, initOpenCV, matFromArray, resize } from '@banou/opencv-wasm'
import { estimateVectorCandidates, poolVectorCandidates } from '../src/vector-candidates.ts'
import { groupFrameVectors } from '../src/vector-frame-groups.ts'
import { refineVectorBorders } from '../src/vector-border.ts'
import type { AnalysisFrame } from '../src/types.ts'

assert.equal(process.argv.length, 2)
const root = fileURLToPath(new URL('../', import.meta.url)), clip = 'test/media/5dcf6038-bf63-488a-9ded-3b50893bcd10-market-pan.mp4'
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex')
const pairs = [0, 15, 16, 17, 18, 19, 20, 40, 46, 52, 72, 73, 94, 95, 100, 101, 103, 104, 106, 107]
const indices = [...new Set(pairs.flatMap(pair => [pair, pair + 1]))].sort((a, b) => a - b)
const files = ['tests/vector-border-evidence.ts', 'src/vector-candidates.ts', 'src/vector-frame-groups.ts',
  'src/vector-proximity.ts', 'src/vector-modes.ts', 'src/vector-border.ts', 'src/regional-types.ts', 'src/flow.ts']
const codeHashes = []
for (const file of files) codeHashes.push({ file, sha256: hash(await readFile(join(root, file))) })
const clipSha256 = hash(await readFile(join(root, clip)))
await initOpenCV()

async function decodeClip(): Promise<Map<number, AnalysisFrame>> {
  const frames = new Map<number, AnalysisFrame>(), bytesPerFrame = 1920 * 1080 * 3
  const frameBytes = Buffer.alloc(bytesPerFrame), wanted = indices.map(index => `eq(n\\,${index})`).join('+')
  const child = spawn('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-nostdin', '-i', join(root, clip),
    '-vf', `select=${wanted}`, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'],
  { stdio: ['ignore', 'pipe', 'pipe'] })
  let stderr = '', used = 0, frameIndex = 0
  child.stderr.on('data', (chunk: Buffer) => { stderr = (stderr + chunk.toString()).slice(-65536) })
  const closed = new Promise<number | null>((resolve, reject) => { child.on('error', reject); child.on('close', resolve) })
  for await (const chunk of child.stdout) {
    let offset = 0
    while (offset < chunk.length) {
      const count = Math.min(bytesPerFrame - used, chunk.length - offset)
      chunk.copy(frameBytes, used, offset, offset + count); used += count; offset += count
      if (used !== bytesPerFrame) continue
      assert(frameIndex < indices.length)
      using source = matFromArray(1080, 1920, CV_8UC3, frameBytes), target = new Mat()
      resize(source, target, { width: 320, height: 180 }, 0, 0, INTER_AREA)
      frames.set(indices[frameIndex++], { width: 320, height: 180, data: target.data.slice() }); used = 0
    }
  }
  assert.equal(await closed, 0, stderr); assert.equal(used, 0); assert.equal(frameIndex, indices.length)
  return frames
}
type Velocity = { dx: number; dy: number }
type Box = { x: number; y: number; width: number; height: number }
type EvidenceFrame = Omit<AnalysisFrame, 'data'> & { data: Uint8Array | Float32Array }
function score(a: EvidenceFrame, b: EvidenceFrame, box: Box, candidates: Record<'local' | 'phase' | 'dominant', Velocity>, mask?: Set<number>, margin = 0) {
  const entries = Object.entries(candidates).map(([name, velocity]) => ({ name, ...velocity, visiblePixels: 0, absolute: [0, 0, 0], squared: [0, 0, 0] }))
  let pixels = 0
  for (let y = Math.max(margin, box.y); y < Math.min(a.height - margin, box.y + box.height); y++) {
    for (let x = Math.max(margin, box.x); x < Math.min(a.width - margin, box.x + box.width); x++) {
      if (mask && !mask.has(y * a.width + x)) continue
      const visible = entries.map(v => x + v.dx >= margin && y + v.dy >= margin && x + v.dx <= b.width - 1 - margin && y + v.dy <= b.height - 1 - margin)
      for (const [index, accepted] of visible.entries()) if (accepted) entries[index].visiblePixels++
      if (!visible.every(Boolean)) continue
      pixels++
      for (const v of entries) {
        const qx = x + v.dx, qy = y + v.dy, x0 = Math.floor(qx), y0 = Math.floor(qy), fx = qx - x0, fy = qy - y0
        for (let channel = 0; channel < 3; channel++) {
          const sample = (px: number, py: number) => b.data[(py * b.width + px) * 3 + channel]
          const x1 = Math.min(b.width - 1, x0 + 1), y1 = Math.min(b.height - 1, y0 + 1)
          const interpolated = (sample(x0, y0) * (1 - fx) + sample(x1, y0) * fx) * (1 - fy)
            + (sample(x0, y1) * (1 - fx) + sample(x1, y1) * fx) * fy
          const error = a.data[(y * a.width + x) * 3 + channel] - interpolated
          v.absolute[channel] += Math.abs(error); v.squared[channel] += error * error
        }
      }
    }
  }
  return { box, pixels, scores: entries.map(v => ({ name: v.name, dx: v.dx, dy: v.dy, visiblePixels: v.visiblePixels,
    mae: pixels ? v.absolute.reduce((sum, value) => sum + value, 0) / pixels / 3 : null,
    mse: pixels ? v.squared.reduce((sum, value) => sum + value, 0) / pixels / 3 : null,
    channelMae: v.absolute.map(value => pixels ? value / pixels : null),
    channelMse: v.squared.map(value => pixels ? value / pixels : null) })) }
}
const median = (values: number[]) => { const sorted = values.toSorted((a, b) => a - b); return sorted.length ? sorted[Math.floor(sorted.length / 2)] : null }
function observedBinomial(frame: AnalysisFrame, kernel: number[]): EvidenceFrame {
  const radius = Math.floor(kernel.length / 2), divisor = kernel.reduce((sum, value) => sum + value, 0) ** 2, data = new Float32Array(frame.data.length)
  for (let y = radius; y < frame.height - radius; y++) for (let x = radius; x < frame.width - radius; x++) for (let channel = 0; channel < 3; channel++) {
    let value = 0
    for (let j = -radius; j <= radius; j++) for (let i = -radius; i <= radius; i++) value += frame.data[((y + j) * frame.width + x + i) * 3 + channel] * kernel[i + radius] * kernel[j + radius]
    data[(y * frame.width + x) * 3 + channel] = value / divisor
  }
  return { ...frame, data }
}
function descriptorScore(a: AnalysisFrame, b: AnalysisFrame, filteredA: EvidenceFrame, filteredB: EvidenceFrame, box: Box, original: Velocity, reference: Velocity) {
  const candidates = { local: original, phase: reference, dominant: reference }
  return { rawCommonPixels: score(a, b, box, candidates).pixels,
    descriptor: score(filteredA, filteredB, box, candidates, undefined, 2) }
}
function inspectHighResidual(a: AnalysisFrame, b: AnalysisFrame, box: Box, original: Velocity, reference: Velocity) {
  const offsets = Array.from({ length: 13 }, (_, index) => (index - 6) / 8)
  const alternatives = offsets.flatMap(dy => offsets.map(dx => ({ dx: reference.dx + dx, dy: reference.dy + dy })))
  const velocities = [original, reference, ...alternatives], pixels = new Set<number>(), smoothPixels = new Set<number>()
  const visible = (x: number, y: number, v: Velocity, margin = 0) => x + v.dx >= margin && y + v.dy >= margin
    && x + v.dx < b.width - 1 - margin && y + v.dy < b.height - 1 - margin
  let candidateVisible = 0, referenceVisible = 0
  const source = [], gradients = []
  for (let y = box.y; y < box.y + box.height; y++) for (let x = box.x; x < box.x + box.width; x++) {
    const p = y * a.width + x
    if (visible(x, y, original)) candidateVisible++
    if (visible(x, y, reference)) referenceVisible++
    if (velocities.every(v => visible(x, y, v))) pixels.add(p)
    if (x >= 1 && y >= 1 && x < a.width - 1 && y < a.height - 1 && velocities.every(v => visible(x, y, v, 1))) smoothPixels.add(p)
    source.push({ x, y, bgr: Array.from(a.data.slice(p * 3, p * 3 + 3)) })
    const horizontal = [], vertical = []
    for (let c = 0; c < 3; c++) {
      horizontal.push(x + 1 < a.width ? Math.abs(a.data[(p + 1) * 3 + c] - a.data[p * 3 + c]) : 0)
      vertical.push(y + 1 < a.height ? Math.abs(a.data[(p + a.width) * 3 + c] - a.data[p * 3 + c]) : 0)
    }
    gradients.push({ x, y, horizontal, vertical })
  }
  const search = alternatives.map(alternative => {
    const result = score(a, b, box, { local: original, phase: alternative, dominant: reference }, pixels)
    assert.equal(result.pixels, pixels.size)
    return result.scores[1]
  }).sort((left, right) => left.mae! - right.mae!)
  const lowpass = (frame: AnalysisFrame) => {
    const data = frame.data.slice(), weights = [1, 2, 1]
    for (let y = 1; y < frame.height - 1; y++) for (let x = 1; x < frame.width - 1; x++) for (let channel = 0; channel < 3; channel++) {
      let value = 0
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) value += frame.data[((y + j) * frame.width + x + i) * 3 + channel] * weights[i + 1] * weights[j + 1]
      data[(y * frame.width + x) * 3 + channel] = Math.round(value / 16)
    }
    return { ...frame, data }
  }
  const blurredA = lowpass(a), blurredB = lowpass(b)
  return { candidateVisible, referenceVisible, sharedSearchPixels: pixels.size,
    baseline: score(a, b, box, { local: original, phase: reference, dominant: reference }, pixels), search,
    observedOnlyLowpass: { description: '3x3 separable [1,2,1]/4 kernel; scores require every contributing sample in bounds, no reflected or clamped border pixels',
      score: score(blurredA, blurredB, box, { local: original, phase: reference, dominant: reference }, smoothPixels) }, source, gradients }
}
function inspectPair(sourcePair: number, a: AnalysisFrame, b: AnalysisFrame) {
  const aHash = hash(a.data), bHash = hash(b.data)
  const flow = estimateVectorCandidates(a, b), grid = poolVectorCandidates(flow, 8)
  const raw = hash(JSON.stringify(grid)), grouped = groupFrameVectors({ width: a.width, height: a.height, frameCount: 2,
    pairs: [{ frame: 0, flow: { width: a.width, height: a.height }, grids: [grid] }] }).frames[0]
  const dominant = grouped.observations.find(group => group.id === 0)!
  let descriptorFrames = [16, 19, 46].includes(sourcePair) ? [observedBinomial(a, [1, 4, 6, 4, 1]), observedBinomial(b, [1, 4, 6, 4, 1])] : null
  const refined = refineVectorBorders(a, b, grid), corrections = new Map(refined.corrections.map(correction => [correction.cell, correction]))
  assert.equal(corrections.size, refined.corrections.length)
  assert.deepEqual(refineVectorBorders(a, b, grid), refined)
  if (corrections.size) {
    assert.deepEqual(refined.grid.refinement, { originalCells: grid.cells, correctedCells: [...corrections.keys()] })
    assert.notEqual(refined.grid.refinement!.originalCells, grid.cells)
  } else assert.equal(refined.grid.refinement, undefined)
  const coarse = groupFrameVectors({ width: a.width, height: a.height, frameCount: 2,
    pairs: [{ frame: 0, flow: { width: a.width, height: a.height }, grids: [grid] }] }, { splitSubtleMotion: false, splitDistantRegions: false }).frames[0]
  const interior = (index: number) => {
    const cell = grid.cells[index]
    return [0, 1].every(t => cell.x + t * cell.dx! >= 16 && cell.y + t * cell.dy! >= 16
      && cell.x + cell.width + t * cell.dx! <= a.width - 16 && cell.y + cell.height + t * cell.dy! <= a.height - 16)
  }
  const protectedCells = new Set<number>(), remaining = new Set(coarse.observations.flatMap(group => group.cells)), components = []
  while (remaining.size) {
    const first = remaining.values().next().value!, cells = [first]
    remaining.delete(first)
    for (let cursor = 0; cursor < cells.length; cursor++) {
      const cell = cells[cursor], x = cell % grid.columns, y = Math.floor(cell / grid.columns)
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if (x + dx < 0 || x + dx >= grid.columns || y + dy < 0 || y + dy >= grid.rows) continue
        const next = (y + dy) * grid.columns + x + dx
        if (coarse.labels[next] === coarse.labels[first] && remaining.delete(next)) cells.push(next)
      }
    }
    const coherentInteriorWitnesses = cells.filter(index => grid.cells[index].coherent && interior(index)).length
    if (coherentInteriorWitnesses) for (const cell of cells) protectedCells.add(cell)
    components.push({ motionId: coarse.labels[first], cells, coherentInteriorWitnesses })
  }
  for (const [index, cell] of grid.cells.entries()) {
    const changed = corrections.get(index), output = refined.grid.cells[index]
    if (!changed) { assert.deepEqual(output, cell); continue }
    assert(cell.dx !== null && cell.dy !== null && !protectedCells.has(index) && !interior(index))
    assert.deepEqual(changed.original, { dx: cell.dx, dy: cell.dy })
    assert.deepEqual(output, { ...cell, ...changed.replacement })
    assert.equal(changed.footprint.compared, changed.footprint.candidateVisible)
    const bounds = [{ x: cell.x, y: cell.y, width: cell.width, height: cell.height },
      { x: Math.floor(cell.x + cell.width / 2 - 12), y: Math.floor(cell.y + cell.height / 2 - 12), width: 24, height: 24 }]
    const improves = (measured: typeof changed.footprint) => measured.candidate.mae - measured.reference.mae >= .5
      && measured.reference.mae <= measured.candidate.mae * .5 && measured.reference.mse <= measured.candidate.mse * .5
    const receipts = [{ measurements: [changed.footprint, changed.context], margin: changed.filterRadius ?? 0 }]
    if (changed.filterRadius) {
      assert.equal(changed.filterRadius, 2); assert(changed.rawFootprint && changed.rawContext)
      assert.equal(changed.rawFootprint.compared, changed.rawFootprint.candidateVisible)
      assert(changed.rawFootprint.compared >= 8 && changed.rawFootprint.reference.mae > 4 && improves(changed.rawFootprint))
      assert(changed.rawContext.compared >= 32 && changed.rawContext.reference.mae <= 8 && improves(changed.rawContext))
      receipts.push({ measurements: [changed.rawFootprint, changed.rawContext], margin: 0 })
      descriptorFrames ??= [observedBinomial(a, [1, 4, 6, 4, 1]), observedBinomial(b, [1, 4, 6, 4, 1])]
    } else { assert.equal(changed.rawFootprint, undefined); assert.equal(changed.rawContext, undefined) }
    for (const [measured, minimum, maximum] of [[changed.footprint, 8, 4], [changed.context, 32, 8]] as const) {
      assert(measured.compared >= minimum && measured.reference.mae <= maximum && improves(measured))
    }
    for (const receipt of receipts) for (const [patch, measured] of receipt.measurements.entries()) {
      const [sampleA, sampleB] = receipt.margin ? descriptorFrames! : [a, b]
      const independent = score(sampleA, sampleB, bounds[patch], { local: changed.original, dominant: changed.replacement, phase: changed.replacement }, undefined, receipt.margin)
      assert.equal(independent.pixels, measured.compared); assert.equal(independent.scores[0].visiblePixels, measured.candidateVisible)
      assert(Math.abs(independent.scores[0].mae! - measured.candidate.mae) < 1e-8)
      assert(Math.abs(independent.scores[0].mse! - measured.candidate.mse) < 1e-8)
      assert(Math.abs(independent.scores[2].mae! - measured.reference.mae) < 1e-8)
      assert(Math.abs(independent.scores[2].mse! - measured.reference.mse) < 1e-8)
    }
  }
  for (const [before, options] of [[grouped, {}], [coarse, { splitSubtleMotion: false, splitDistantRegions: false }]] as const) {
    const after = groupFrameVectors({ width: a.width, height: a.height, frameCount: 2,
      pairs: [{ frame: 0, flow: { width: a.width, height: a.height }, grids: [refined.grid] }] }, options).frames[0]
    const partition = (groups: typeof grouped) => groups.observations.map(group => group.cells.filter(cell => !corrections.has(cell)).toSorted((a, b) => a - b))
      .filter(cells => cells.length).sort((a, b) => a[0] - b[0])
    assert.deepEqual(partition(before), partition(after))
    assert.deepEqual(before.confidence, after.confidence)
    assert.equal(after.observations.length, before.observations.filter(group => group.id === 0 || group.cells.some(cell => !corrections.has(cell))).length)
    for (const group of before.observations) {
      const cells = (group.id === 0 ? [...new Set([...group.cells, ...corrections.keys()])] : group.cells.filter(cell => !corrections.has(cell))).sort((a, b) => a - b)
      const actual = after.observations.find(value => value.id === group.id)
      if (!cells.length) { assert.equal(actual, undefined); continue }
      assert.deepEqual(actual, { ...group, cells, strongCells: cells.filter(cell => grid.cells[cell].coherent).length })
    }
    for (const [cell, id] of before.labels.entries()) {
      assert.equal(after.labels[cell], corrections.has(cell) ? 0 : id)
      if (id < 0) continue
      const group = after.observations.find(group => group.id === after.labels[cell])!, vector = refined.grid.cells[cell]
      assert(Math.hypot(vector.dx! - group.dx, vector.dy! - group.dy) <= .75 + 1e-9)
    }
  }
  if ([0, 20, 94, 103, 100, 106, 101, 107].includes(sourcePair)) assert.equal(corrections.size, 0, 'Previously approved early, held and moving fixtures must remain unchanged')
  if ([16, 19].includes(sourcePair)) for (const cell of corrections.keys()) assert(grid.cells[cell].x < 16, 'Entering right-side actor measurements must remain unchanged')
  const cells = grid.cells.flatMap((cell, index) => {
    if (cell.dx === null || cell.dy === null) return []
    const id = grouped.labels[index], cx = cell.x + cell.width / 2, cy = cell.y + cell.height / 2
    const hoodedControl = sourcePair >= 94 && cx >= 1310 / 6 && cx < 1504 / 6 && cy >= 472 / 6 && cy < 697 / 6
    if (id === 0 && cell.x >= 16 && !hoodedControl) return []
    const candidates = { local: { dx: cell.dx, dy: cell.dy }, phase: flow.pan, dominant }
    const boxes = [{ name: 'cell', box: { x: cell.x, y: cell.y, width: cell.width, height: cell.height } },
      ...[4, 8, 12].map(radius => ({ name: `radius${radius}`, box: { x: Math.floor(cx - radius), y: Math.floor(cy - radius), width: radius * 2, height: radius * 2 } }))]
    return [{ index, id, x: cell.x, y: cell.y, dx: cell.dx, dy: cell.dy, coherent: cell.coherent,
      hoodedControl, depthCells: Math.min(cell.x / 8, cell.y / 8, (a.width - cell.x - cell.width) / 8, (a.height - cell.y - cell.height) / 8),
      patches: boxes.map(({ name, box }) => ({ name, ...score(a, b, box, candidates) })),
      descriptor5x5: descriptorFrames && id > 0 ? boxes.filter(box => ['cell', 'radius12'].includes(box.name)).map(({ name, box }) => ({
        name, ...descriptorScore(a, b, descriptorFrames[0], descriptorFrames[1], box, candidates.local, coarse.observations[0]),
      })) : undefined }]
  })
  const summaries = [...new Set(cells.map(cell => cell.id))].flatMap(id => ['cell', 'radius4', 'radius8', 'radius12'].map(patch => {
    const sampled = cells.filter(cell => cell.id === id).map(cell => cell.patches.find(value => value.name === patch)!).filter(value => value.pixels > 0)
    const comparisons = sampled.map(value => {
      const local = value.scores.find(score => score.name === 'local')!, phase = value.scores.find(score => score.name === 'phase')!, global = value.scores.find(score => score.name === 'dominant')!
      return { local: local.mae!, phase: phase.mae!, dominant: global.mae!,
        localMse: local.mse!, phaseMse: phase.mse!, dominantMse: global.mse!, pixels: value.pixels }
    })
    return { id, patch, cells: sampled.length, medianPixels: median(comparisons.map(value => value.pixels)),
      dominantMaeWins: comparisons.filter(value => value.dominant < value.local).length,
      dominantMseWins: comparisons.filter(value => value.dominantMse < value.localMse).length,
      phaseMaeWins: comparisons.filter(value => value.phase < value.local).length,
      medianLocalMae: median(comparisons.map(value => value.local)), medianDominantMae: median(comparisons.map(value => value.dominant)),
      medianPhaseMae: median(comparisons.map(value => value.phase)),
      medianDominantRelativeGain: median(comparisons.map(value => (value.local - value.dominant) / Math.max(1e-9, value.local))) }
  }))
  assert.equal(hash(JSON.stringify(grid)), raw); assert.equal(hash(a.data), aHash); assert.equal(hash(b.data), bHash)
  const result = { sourcePair, frameHashes: [aHash, bHash], pan: flow.pan, dominant: { dx: dominant.dx, dy: dominant.dy },
    groups: grouped.observations.map(group => ({ id: group.id, dx: group.dx, dy: group.dy, cells: group.cells,
      interiorBoth: group.cells.filter(index => {
        const cell = grid.cells[index], x = cell.x + cell.width / 2, y = cell.y + cell.height / 2
        return x >= 16 && y >= 16 && x < a.width - 16 && y < a.height - 16
          && x + group.dx >= 16 && y + group.dy >= 16 && x + group.dx < a.width - 16 && y + group.dy < a.height - 16
      }).length })), cells, summaries, components, corrections: refined.corrections,
    highResidual: sourcePair === 46 ? [760, 800, 721, 761, 801, 841].map(index => {
      const cell = grid.cells[index]
      assert(cell.dx !== null && cell.dy !== null)
      return { cell: index, group: grouped.labels[index], ...inspectHighResidual(a, b,
        { x: cell.x, y: cell.y, width: cell.width, height: cell.height }, { dx: cell.dx, dy: cell.dy }, coarse.observations[0]) }
    }) : undefined }
  console.log(JSON.stringify({ sourcePair, corrected: [...corrections.keys()], summaries: summaries.filter(summary => summary.id !== 0 && ['cell', 'radius12'].includes(summary.patch)) }))
  return result
}
const frames = await decodeClip()
const results = pairs.map(pair => inspectPair(pair, frames.get(pair)!, frames.get(pair + 1)!))
const thresholdExperiments = [.25, .5, .65].flatMap(relativeGain => ['phase', 'dominant'].map(hypothesis => ({
  relativeGain, minimumAbsoluteGain: .5, hypothesis,
  results: results.map(result => ({ sourcePair: result.sourcePair,
    groups: result.groups.filter(group => group.id > 0).map(group => {
      const boundaryCells = result.cells.filter(cell => cell.id === group.id && cell.depthCells < 2)
      const passed = boundaryCells.filter(cell => ['cell', 'radius12'].every(name => {
        const patch = cell.patches.find(patch => patch.name === name)!, local = patch.scores.find(score => score.name === 'local')!, model = patch.scores.find(score => score.name === hypothesis)!
        return patch.pixels > 0 && local.mae! - model.mae! >= .5 && model.mae! <= local.mae! * (1 - relativeGain)
      })).map(cell => cell.index)
      return { id: group.id, interiorBoth: group.interiorBoth, boundaryCells: boundaryCells.map(cell => cell.index), passed }
    }) })),
})))
const falseStripFixtures = [{ sourcePair: 16, cells: [400, 440, 480] }, { sourcePair: 17, cells: [560] }, { sourcePair: 19, cells: [800, 801] },
  { sourcePair: 40, cells: [280] }, { sourcePair: 46, cells: [760, 800] }, { sourcePair: 52, cells: [760] }]
for (const fixture of falseStripFixtures) for (const index of fixture.cells) {
  const cell = results.find(result => result.sourcePair === fixture.sourcePair)!.cells.find(cell => cell.index === index)
  assert(cell && cell.id > 0 && cell.depthCells < 2, 'The diagnosed false-strip fixtures must actually be sampled')
  assert(results.find(result => result.sourcePair === fixture.sourcePair)!.corrections.some(correction => correction.cell === index), 'The repair must correct every diagnosed false-strip cell')
}
for (const entry of codeHashes) assert.equal(hash(await readFile(join(root, entry.file))), entry.sha256)
assert.equal(hash(await readFile(join(root, clip))), clipSha256)
await writeFile(join(root, 'test/out/layers-market-pan/diagnostics/vector-border-evidence.json'), JSON.stringify({
  schema: 'cadence-vector-border-evidence', completedAt: new Date().toISOString(), codeHashes,
  source: { clip, sha256: clipSha256, decoder: 'FFmpeg BGR8; OpenCV INTER_AREA320x180', pairs },
  meaning: 'Each cell compares raw local vector, phase pan and dominant group against exactly the same source pixels; every nonzero bilinear B sample must lie inside the observed image for every candidate. No reflected pixels or temporal averaging. Production corrections and their raw/filtered receipts are independently checked. Patches may include multiple drawings; photometric preference is evidence, not pixel ownership. Positive dominantRelativeGain favors the dominant group. Sample selection includes every non-dominant cell, the leftmost16px and late hooded-character control box.',
  checks: { equalObservationSupportPerComparison: true, noReflectedSamples: true, sourcePixelsUnchanged: true, rawGridsUnchanged: true,
    protectedConnectedInteriorComponentsUnchanged: true, interiorCellsUnchanged: true, finiteCoverageAndConfidenceUnchanged: true,
    earlyAndHeldAndMovingControlsUnchanged: true, earlyRightActorUnchanged: true, allTenPhotometricallyAcceptedStripCellsCorrected: true,
    rawAndFilteredCorrectionScoresIndependentlyVerified: true, unchangedCoarseAndApprovedPartitions: true,
    exactUnchangedIdsAndMotionModels: true, frozenOriginalGridProvenance: true, velocityRadiusPreserved: true, deterministicRefinement: true },
  falseStripFixtures, thresholdExperiments,
  descriptor5x5: 'Analysis-only separable [1,4,6,4,1]/16 kernel on both frames, stored as Float32 without8bit rounding. Every active A and B tap must be genuinely observed. RawCommonPixels and descriptor.pixels explicitly distinguish reduced center support. Kernels still use observed surrounding pixels outside those centers. Correction fallback requires raw footprint full visibility and strong relative gains, unchanged raw context gates, and unchanged4/8code filtered caps. Independent diagnostic accumulation uses the full2D kernel, not the production helper.',
  limitations: 'Diagnostic thresholds are not production acceptance rules. At25% relative and0.5code absolute improvement on both cell and radius12, a cell of the early right-side actor region also qualifies; its group has interior evidence. Late moving regions include background pixels and may favor the global hypothesis photometrically. Compare group geometry and observed drawing support before changing ownership.', results,
}, null, 2) + '\n')
