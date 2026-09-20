/** Re-run the optimized WASM extraction in isolation and compare it with the saved first run. */
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createHash } from 'node:crypto'
import { runExtraction } from './extract.ts'
import { ROOT, readImage } from './wasm.ts'
import { readNpz } from './numpy.ts'

const temporary = mkdtempSync(join(tmpdir(), 'cadence-wasm-extraction-'))
const saved = join(ROOT, 'test/out/layers-market-pan/aligned')
const start = performance.now()
try {
  const scene = runExtraction(join(ROOT, 'work/shots/market-pan'), temporary)
  if (!scene) throw new Error('The benchmark unexpectedly refused the source shot')
  const seconds = (performance.now() - start) / 1000
  const hash = (data: ArrayBufferView) => createHash('sha256').update(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)).digest('hex')
  const images = readdirSync(temporary).filter(name => name.endsWith('.png')).map(name => {
    const actual = readImage(join(temporary, name)), previous = readImage(join(saved, name))
    return { name, sameShape: actual.rows === previous.rows && actual.cols === previous.cols && actual.channels === previous.channels, samePixels: hash(actual.data) === hash(previous.data) }
  })
  const manifestEqual = JSON.stringify(scene) === JSON.stringify(JSON.parse(readFileSync(join(saved, 'wasm-layers.json'), 'utf8')))
  const current = readNpz(join(temporary, 'wasm-plate-evidence.npz')), previous = readNpz(join(saved, 'wasm-plate-evidence.npz'))
  const evidence = Object.fromEntries(Object.keys(current).map(key => [key, hash(current[key].data) === hash(previous[key].data)]))
  const report = { seconds, frames: scene.frames, states: scene.layers.reduce((sum, layer) => sum + layer.states, 0), manifestEqual, images, evidence, matchesFirstRun: manifestEqual && images.every(i => i.sameShape && i.samePixels) && Object.values(evidence).every(Boolean) }
  writeFileSync(join(ROOT, 'test/out/layers-market-pan/diagnostics/wasm-extraction-benchmark.json'), JSON.stringify(report, null, 2) + '\n')
  console.log(JSON.stringify({ seconds, matchesFirstRun: report.matchesFirstRun }))
  if (!report.matchesFirstRun) process.exitCode = 1
} finally { rmSync(temporary, { recursive: true, force: true }) }
