import { readFile, writeFile } from 'node:fs/promises'
import { initOpenCV } from '@banou/opencv-wasm'
import { discoverFrames, readFrame } from '../src/io.ts'
import { pixelFrame, type PixelFrame } from '../src/pixel-frame.ts'
import type { MeasuredCamera, PixelFrameSource, SceneSilhouettes } from '../src/pixel-layers.ts'
import { createPool } from '../src/pixel-pool.ts'
import { carveStill } from '../src/pixel-still.ts'
import { loadEvidence } from './evidence-dump.ts'
// Usage: node --import tsx tests/pixel-vote-check.ts <dump directory> bgr:<8-bit BGR cache> | png:<shot> [pool] [off | vote:<json>] [write:<carve.bin>] [ref:<carve.bin>]...
// Runs carveStill on a scene driver dump (DUMP=), the frames read from an 8-bit BGR cache of every frame back to
// back (as tests/pixel-still-why.ts reads it) or decoded from work/shots/<shot>, and compares every frame's packed
// mask with each reference carve.bin (every frame's packed mask back to back, as `write:` saves one):
// per reference, the frames that differ and the pixels each side keeps alone. The shots' PNGs are 16-bit, so a
// carve on png: is not one on the 8-bit cache. `pool` runs the carve on a worker pool, every frame held as floats;
// `off` runs the rule without the vote, the control that must differ from a voted reference, and `vote:` runs it
// with those `VoteOptions` (vote:{"chain":0} without following a value across other values, {"minVotes":1},
// {"layerSides":0} without the sides reading's say), each a market-pan check of that part; `write:` saves the carve.
// Exit 1 when a reference differs.
await initOpenCV()
const [dump, sourceText, ...flags] = process.argv.slice(2)
const camera: MeasuredCamera = JSON.parse(await readFile(`${dump}/camera.json`, 'utf8')), evidence = await loadEvidence(dump, camera)
const { width, height } = camera, size = width * height, packedSize = Math.ceil(size / 8), count = camera.positions.length
let source: PixelFrameSource
const pool = flags.includes('pool') ? await createPool() : undefined
const bgr = sourceText.startsWith('bgr:') ? new Uint8Array((await readFile(sourceText.slice(4))).buffer) : undefined
if (bgr && !pool) {
  const cache = new Map<number, PixelFrame>()
  source = { count, width, height, frame: async s => {
    let f = cache.get(s)
    if (!f) { f = { width, height, data: Float32Array.from(bgr.subarray(s * size * 3, (s + 1) * size * 3)) }; cache.set(s, f); if (cache.size > 4) cache.delete(cache.keys().next().value!) }
    return f
  } }
} else {
  const frames = bgr ? Array.from({ length: count }, (_, s) => ({ width, height, data: Float32Array.from(bgr.subarray(s * size * 3, (s + 1) * size * 3)) }))
    : await Promise.all((await discoverFrames(`work/shots/${sourceText.slice(4)}`)).map(async path => pixelFrame(await readFrame(path))))
  if (pool) { await pool.setFrames(frames); source = pool.source } else source = { count, width, height, frame: async s => frames[s] }
}
const bytes = await readFile(`${dump}/silhouettes.bin`)
const silhouettes: SceneSilhouettes = { width, height, options: { minimumArea: 800 }, frames: Array.from({ length: count }, (_, s) => ({ packed: new Uint8Array(bytes.buffer, bytes.byteOffset + s * packedSize, packedSize), area: 0, components: [] })) }
const t0 = Date.now()
const voteText = flags.find(flag => flag.startsWith('vote:'))?.slice(5), vote = flags.includes('off') ? false as const : voteText ? JSON.parse(voteText) : undefined
const result = await carveStill(source, camera, evidence, silhouettes, { ...(vote !== undefined ? { vote } : {}), ...(pool ? { pool } : {}) })
console.log(`carve ${((Date.now() - t0) / 1000).toFixed(1)} s${pool ? ` on ${pool.size} threads` : ''}${vote === false ? ', without the vote' : voteText ? `, vote ${voteText}` : ''}`)
await pool?.close()
const carve = new Uint8Array(count * packedSize)
result.frames.forEach((frame, t) => carve.set(frame.packed, t * packedSize))
const out = flags.find(flag => flag.startsWith('write:'))
if (out) { await writeFile(out.slice(6), carve); console.log(`wrote ${out.slice(6)}`) }
const bits = (x: number) => { let n = 0; for (; x; x &= x - 1) n++; return n }
let failed = false
for (const flag of flags.filter(flag => flag.startsWith('ref:'))) {
  const ref = new Uint8Array(await readFile(flag.slice(4)))
  if (ref.length !== carve.length) { console.log(`${flag.slice(4)}: ${ref.length} bytes against ${carve.length}`); failed = true; continue }
  const lines: string[] = []
  let mine = 0, theirs = 0
  for (let t = 0; t < count; t++) {
    let a = 0, b = 0
    for (let k = t * packedSize; k < (t + 1) * packedSize; k++) if (carve[k] !== ref[k]) { a += bits(carve[k] & ~ref[k] & 255); b += bits(ref[k] & ~carve[k] & 255) }
    if (a || b) lines.push(`  frame ${t}: ${a} kept here alone, ${b} in the reference alone`)
    mine += a; theirs += b
  }
  console.log(`${flag.slice(4)}: ${count - lines.length} of ${count} frames identical, ${mine} pixels kept here alone, ${theirs} in the reference alone`)
  for (const line of lines.slice(0, 20)) console.log(line)
  if (lines.length) failed = true
}
process.exitCode = failed ? 1 : 0
