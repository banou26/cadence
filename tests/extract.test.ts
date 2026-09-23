import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { before, test } from 'node:test'
import { CV_16UC3, IMREAD_UNCHANGED, decodeImage, encodeImage, exceptionFromPtr, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { atlasGeometry, composite, displayRgba, extractScene } from '../src/extract.ts'

before(async () => { await initOpenCV() })

async function temporary(run: (directory: string) => Promise<void>): Promise<void> {
  const directory = await mkdtemp(join(tmpdir(), 'cadence-extract-'))
  try { await run(directory) } finally { await rm(directory, { recursive: true, force: true }) }
}

function fixture(frame: number, width: number, height: number): Uint16Array {
  const data = new Uint16Array(width * height * 3)
  const state = Math.floor(frame / 4)
  const characterX = 64 + state * 20
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const worldX = x + frame * 2
    const cellX = Math.floor(worldX / 7), cellY = Math.floor(y / 7)
    const hash = (Math.imul(cellX + 1, 73856093) ^ Math.imul(cellY + 1, 19349663)) >>> 0
    const texture = 50 + hash % 150
    let color = [texture, texture, texture]
    if (worldX >= 50 && worldX < 212 && y >= 62 && y < 139) color = [184, 188, 192]
    const body = worldX >= characterX && worldX < characterX + 30 && y >= 78 && y < 114
    const head = worldX >= characterX + 6 && worldX < characterX + 24 && y >= 67 && y < 79
    const legs = y >= 114 && y < 127
      && ((worldX >= characterX + 2 && worldX < characterX + 11) || (worldX >= characterX + 19 && worldX < characterX + 28))
    if (body || head || legs) {
      color = state === 1 ? [34, 115, 42] : [39, 44, 155]
      if ((body && (worldX < characterX + 2 || worldX >= characterX + 28 || y >= 112)) || legs) color = [21, 24, 28]
    }
    for (let channel = 0; channel < 3; channel++) {
      data[(y * width + x) * 3 + channel] = color[channel] * 257 + ((worldX + y + channel) % 17)
    }
  }
  return data
}

async function rgba(path: string): Promise<{ width: number; height: number; data: Uint16Array }> {
  using image = decodeImage(await readFile(path), IMREAD_UNCHANGED)
  assert.equal(image.channels(), 4)
  return { width: image.cols, height: image.rows, data: image.data16U.slice() }
}

test('whole-shot extraction writes source-exact drawing states and transparent unknown plate sites', async t => {
  await temporary(async directory => {
    const source = join(directory, 'source'), output = join(directory, 'diagnostics')
    await mkdir(source)
    await mkdir(output)
    await writeFile(join(output, 'unrelated.txt'), 'keep this result')
    await writeFile(join(output, 'ts-layers.json'), 'old manifest')
    const width = 256, height = 192
    const originals: Uint16Array[] = []
    for (let frame = 0; frame < 12; frame++) {
      const pixels = fixture(frame, width, height)
      originals.push(pixels)
      using image = matFromArray(height, width, CV_16UC3, pixels)
      await writeFile(join(source, `f${String(frame).padStart(5, '0')}.png`), encodeImage('.png', image))
    }
    let stage = ''
    const result = await extractScene({ source, output, analysisWidth: width, fps: { numerator: 24, denominator: 1 }, video: false, progress: message => { stage = message } })
      .catch(error => { throw new Error(`${stage}: ${typeof error === 'number' ? exceptionFromPtr(error).msg : error}`, { cause: error }) })
    assert.equal(result.schema, 'cadence-scene-layers')
    assert.equal(result.source.frames.length, originals.length)
    assert.deepEqual(result.source.fps, { numerator: 24, denominator: 1 })
    assert.equal(result.review.length, originals.length)
    assert(result.layers.length > 0, 'changing foreground must produce a layer hypothesis')
    assert(result.layers.flatMap(layer => layer.states).length >= 3, 'distinct drawings must not collapse to a single exposure')
    assert.deepEqual(result.motion.map(pose => [pose.x, pose.y]), originals.map((_, index) => [index * 2, 0]))
    assert.equal(await readFile(join(output, 'unrelated.txt'), 'utf8'), 'keep this result')
    assert.deepEqual(JSON.parse(await readFile(join(output, 'ts-layers.json'), 'utf8')), result)
    assert.deepEqual(JSON.parse(await readFile(join(output, 'ts-run.json'), 'utf8')), {
      runId: result.runId, status: 'complete', manifest: 'ts-layers.json',
    })
    assert(!(await readdir(output)).includes('ts-comparison.mp4'))

    const background = await rgba(join(output, result.background.file))
    let known = 0, unknown = 0
    for (let p = 0; p < background.width * background.height; p++) {
      const alpha = background.data[p * 4 + 3]
      assert(alpha === 0 || alpha === 65535)
      if (alpha) known++
      else {
        unknown++
        assert.deepEqual(background.data.slice(p * 4, p * 4 + 3), new Uint16Array(3))
      }
    }
    assert(known > width * height / 2, 'background must not become an entirely unknown plate')
    assert(unknown > 0, 'edge sites with fewer than three observations must remain unsupported')

    const verifyDonors = async (filename: string, plate: Awaited<ReturnType<typeof rgba>>, origin: [number, number]) => {
      using donors = decodeImage(await readFile(join(output, filename)), IMREAD_UNCHANGED)
      assert.equal(donors.channels(), 1)
      assert.deepEqual([donors.cols, donors.rows], [plate.width, plate.height])
      const receipt = donors.data16U.slice()
      for (let y = 0; y < plate.height; y++) for (let x = 0; x < plate.width; x++) {
        const p = y * plate.width + x
        if (!plate.data[p * 4 + 3]) {
          assert.equal(receipt[p], 0, 'unknown plate pixels must have no donor')
          continue
        }
        const frame = receipt[p] - 1
        assert(frame >= 0 && frame < originals.length, 'opaque plate pixels require a source frame')
        const sourceX = x + origin[0] - result.motion[frame].x
        const sourceY = y + origin[1] - result.motion[frame].y
        assert(sourceX >= 0 && sourceY >= 0 && sourceX < width && sourceY < height)
        const source = (sourceY * width + sourceX) * 3
        assert.deepEqual(plate.data.slice(p * 4, p * 4 + 3), originals[frame].slice(source, source + 3))
      }
    }
    await verifyDonors(result.background.donors, background, result.background.origin)
    for (const layer of result.layers) {
      const plate = await rgba(join(output, layer.plate))
      await verifyDonors(layer.donors, plate, [layer.box[0], layer.box[1]])
    }

    const states = new Map<string, Awaited<ReturnType<typeof rgba>>>()
    for (const layer of result.layers) for (const state of layer.states) {
      const drawing = await rgba(join(output, state.file))
      states.set(`${layer.id}:${state.id}`, drawing)
      assert.deepEqual([drawing.width, drawing.height], state.box.slice(2))
      const pose = result.motion[state.home]
      const homeX = state.box[0] - pose.x, homeY = state.box[1] - pose.y
      let opaque = 0
      for (let y = 0; y < drawing.height; y++) for (let x = 0; x < drawing.width; x++) {
        const p = (y * drawing.width + x) * 4
        const from = ((y + homeY) * width + homeX + x) * 3
        assert.deepEqual(drawing.data.slice(p, p + 3), originals[state.home].slice(from, from + 3))
        assert(drawing.data[p + 3] === 0 || drawing.data[p + 3] === 65535)
        if (drawing.data[p + 3]) opaque++
      }
      assert.equal(opaque, state.pixels)
      assert(opaque < width * height / 4, 'a copied full frame must not pass as an extracted foreground')
      assert(state.frames.includes(state.home))
    }

    const silhouetteAudit = { trueForeground: 0, falsePositive: 0, falseNegative: 0 }
    for (let frame = 0; frame < originals.length; frame++) {
      const drawings = result.layers.flatMap(layer => layer.placements.filter(placement => placement.frame === frame).map(placement => {
        const drawing = states.get(`${layer.id}:${placement.state}`)!
        assert(drawing)
        return { rgba: drawing.data, width: drawing.width, height: drawing.height, x: placement.x, y: placement.y }
      }))
      const reconstructed = composite(width, height, {
        width: background.width, height: background.height,
        origin: result.background.origin, rgba: background.data,
      }, result.motion[frame], drawings)
      const foreground = new Uint8Array(width * height)
      for (const drawing of drawings) {
        for (let y = 0; y < drawing.height; y++) for (let x = 0; x < drawing.width; x++) {
          const targetX = drawing.x + x, targetY = drawing.y + y
          if (targetX >= 0 && targetY >= 0 && targetX < width && targetY < height
            && drawing.rgba[(y * drawing.width + x) * 4 + 3]) foreground[targetY * width + targetX] = 1
        }
      }
      let observed = 0, over30 = 0, errorSum = 0
      for (let p = 0; p < width * height; p++) {
        // The fixture's character blue codes are <50; its background is >=50.
        // This is fixture ground truth only and never enters the extractor.
        const actualForeground = originals[frame][p * 3] < 50 * 257
        if (actualForeground) silhouetteAudit.trueForeground++
        if (foreground[p] && !actualForeground) silhouetteAudit.falsePositive++
        if (!foreground[p] && actualForeground) silhouetteAudit.falseNegative++
        if (reconstructed[p * 4 + 3] === 65535) {
          observed++
          let error = 0
          for (let channel = 0; channel < 3; channel++) error = Math.max(error, Math.abs(reconstructed[p * 4 + channel] - originals[frame][p * 3 + channel]) / 257)
          errorSum += error
          if (error > 30) over30++
        }
      }
      assert.deepEqual(result.review[frame], { frame, observed, unknown: width * height - observed, over30, meanError: observed ? errorSum / observed : 0 })
      assert(observed > width * height / 2)
    }
    t.diagnostic(`Synthetic silhouette ownership: ${JSON.stringify(silhouetteAudit)}`)
    assert.equal(silhouetteAudit.falsePositive, 0, 'fixture scenery must not leak into foreground drawings')
    assert.equal(silhouetteAudit.falseNegative, 0, 'fixture drawing silhouettes must be complete')

    let replacedSource = false
    await assert.rejects(extractScene({
      source, output, analysisWidth: width, video: false,
      progress: message => {
        if (!replacedSource && message.startsWith('Extract/recompose 1/')) {
          replacedSource = true
          writeFileSync(join(source, 'f00001.png'), 'source replaced during extraction')
        }
      },
    }), /Source frame changed.*SHA-256 mismatch/)
    assert(replacedSource, 'the failed-refresh control must reach publication before source replacement')
    const failedRun = JSON.parse(await readFile(join(output, 'ts-run.json'), 'utf8'))
    assert.equal(failedRun.status, 'incomplete')
    assert.notEqual(failedRun.runId, result.runId)
    assert.equal(JSON.parse(await readFile(join(output, 'ts-layers.json'), 'utf8')).runId, result.runId)
    assert.equal(await readFile(join(output, 'unrelated.txt'), 'utf8'), 'keep this result')
  })
})

test('atlas geometry preserves signed integer placement extents', () => {
  assert.deepEqual(atlasGeometry(4, 3, [{ x: -2, y: 1 }, { x: 3, y: -2 }]), { width: 9, height: 6, origin: [-2, -2] })
  assert.throws(() => atlasGeometry(4, 3, []), /integer placements/)
  assert.throws(() => atlasGeometry(4, 3, [{ x: 0.5, y: 0 }]), /integer placements/)
})

test('composite preserves unknowns, clips drawings, and never blends artwork', () => {
  const plate = { width: 2, height: 1, origin: [1, 0] as [number, number], rgba: new Uint16Array([100, 200, 300, 65535, 0, 0, 0, 0]) }
  const drawing = { width: 2, height: 1, x: -1, y: 0, rgba: new Uint16Array([500, 600, 700, 65535, 111, 222, 333, 65535]) }
  const result = composite(3, 2, plate, { x: 0, y: 0 }, [drawing])
  assert.deepEqual(Array.from(result), [111, 222, 333, 65535, 100, 200, 300, 65535, 0, 0, 0, 0, ...new Array(12).fill(0)])
  const clear = { ...drawing, x: 1, rgba: new Uint16Array(8) }
  assert.deepEqual(composite(3, 2, plate, { x: 0, y: 0 }, [drawing, clear]), result)
  assert.deepEqual(displayRgba(new Uint16Array([65535, 0, 65535, 0]), 1, 1), new Uint8Array([128, 128, 128]))
})

test('extraction rejects parent output directories without touching their contents', async () => {
  await temporary(async directory => {
    await writeFile(join(directory, 'sentinel.txt'), 'still here')
    await assert.rejects(extractScene({ source: join(directory, 'absent'), output: directory, video: false }), /aligned\/ or diagnostics\//)
    assert.deepEqual(await readdir(directory), ['sentinel.txt'])
  })
})

test('unsupported motion refuses before replacing published results', async () => {
  await temporary(async directory => {
    const source = join(directory, 'source'), output = join(directory, 'diagnostics')
    await mkdir(source)
    await mkdir(output)
    await writeFile(join(output, 'ts-layers.json'), 'previous accepted manifest')
    for (let frame = 0; frame < 3; frame++) {
      using image = matFromArray(32, 32, CV_16UC3, new Uint16Array(32 * 32 * 3).fill(30000))
      await writeFile(join(source, `f${String(frame).padStart(5, '0')}.png`), encodeImage('.png', image))
    }
    await assert.rejects(extractScene({ source, output, video: false }), /Cannot register frame/)
    assert.deepEqual(await readdir(output), ['ts-layers.json'])
    assert.equal(await readFile(join(output, 'ts-layers.json'), 'utf8'), 'previous accepted manifest')
  })
})

test('source geometry changes refuse before publishing any artifacts', async () => {
  await temporary(async directory => {
    const source = join(directory, 'source'), output = join(directory, 'diagnostics')
    await mkdir(source)
    await mkdir(output)
    for (let frame = 0; frame < 3; frame++) {
      const width = frame === 1 ? 33 : 32
      using image = matFromArray(32, width, CV_16UC3, new Uint16Array(width * 32 * 3).fill(30000))
      await writeFile(join(source, `f${String(frame).padStart(5, '0')}.png`), encodeImage('.png', image))
    }
    await assert.rejects(extractScene({ source, output, video: false }), /Scene dimensions change/)
    assert.deepEqual(await readdir(output), [])
  })
})
