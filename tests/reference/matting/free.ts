// Usage: node --import tsx tests/reference/matting/free.ts <matte dir> <out dir> [first] [last]
// market-pan's matting candidate: each frame's v20 animated mask (work/reference/market-pan/framed/v/v20) with the
// framed background freed by src/pixel-matting.ts from the matte run's f<t>.alpha.u8 and f<t>.evidence.u8
// (tests/reference/matting/matte.py). Knobs ALPHA, DRAW, EVIDENCE, GROW, CORE, BETWEEN override mattingDefaults.
// FILL=1 (default) then gives back the pixels of drawn fills (src/pixel-matting.ts keepFills): the fills are the line-art
// regions of src/pixel-lineart.ts at its defaults over the mask grown by REACH (40) px, the world plate is PLATE (the
// line-art driver's PLATE_OUT, three floats an atlas point, default work/reference/market-pan/lineart/v/c3-plate.f32),
// knobs PROTECT_KNOWN, DRAWN, MISMATCH, WHOLE override fillDefaults. FILL=0 is the rule of matting/v/final-ts.
// DUMP=<frames> writes, for those frames, each fill with freed pixels as JSON lines (<out>/fills-f<t>.jsonl).
// Reads no reference label.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { frameOffset, type CameraPath, type WorldAtlas } from '../../../src/pixel-drawings.ts'
import { outsideRings, paletteDefaults, sceneryColoured } from '../../../src/pixel-ensemble.ts'
import { inkMap, lineRegions } from '../../../src/pixel-lineart.ts'
import { drawnFill, fillDefaults, fillEvidence, freeMatted, keepFills, mattingDefaults } from '../../../src/pixel-matting.ts'
const [matte, out, firstText = '0', lastText = '116'] = process.argv.slice(2)
if (!matte || !out) { console.error('usage: free.ts <matte dir> <out dir> [first] [last]'); process.exit(1) }
const W = 1920, H = 1080, ref = 'work/reference/market-pan', v20 = `${ref}/framed/v/v20`
const env = (key: string, fallback: number) => Number(process.env[key] ?? fallback)
const options = { alpha: env('ALPHA', mattingDefaults.alpha), draw: env('DRAW', mattingDefaults.draw), evidence: env('EVIDENCE', mattingDefaults.evidence), grow: env('GROW', mattingDefaults.grow), core: env('CORE', mattingDefaults.core), between: env('BETWEEN', mattingDefaults.between) }
const fill = process.env.FILL !== '0', reach = env('REACH', 40), plateFile = process.env.PLATE ?? `${ref}/lineart/v/c3-plate.f32`
const fillOptions = { protectKnown: env('PROTECT_KNOWN', fillDefaults.protectKnown), drawnShare: env('DRAWN', fillDefaults.drawnShare), match: env('MATCH', fillDefaults.match), mismatch: env('MISMATCH', fillDefaults.mismatch), wholeShare: env('WHOLE', fillDefaults.wholeShare) }
const dump = new Set((process.env.DUMP ?? '').split(',').filter(Boolean).map(Number))
const saved = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8')), atlas: WorldAtlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8'))
const camera: CameraPath = { width: W, height: H, positions: saved.positions }
const plateBytes = fill ? readFileSync(plateFile) : undefined
const worldPlate = plateBytes ? new Float32Array(plateBytes.buffer, plateBytes.byteOffset, plateBytes.byteLength / 4) : new Float32Array(0)
mkdirSync(out, { recursive: true })
let total = 0, restoredTotal = 0
for (let t = Number(firstText); t <= Number(lastText); t++) {
  const mask = new Uint8Array(readFileSync(`${v20}/f${t}.mask.bin`))
  if (!existsSync(`${matte}/f${t}.alpha.u8`)) { writeFileSync(`${out}/f${t}.mask.bin`, mask); continue }
  const alpha = new Uint8Array(readFileSync(`${matte}/f${t}.alpha.u8`)), evidence = new Uint8Array(readFileSync(`${matte}/f${t}.evidence.u8`))
  const matted = freeMatted(mask, alpha, evidence, W, H, options)
  let result = matted.mask, restored = 0
  if (fill && matted.freed) {
    const rgba = new Uint8Array(readFileSync(`${ref}/labeler-cache/f${t}.rgba`)), o = frameOffset(camera, atlas, t)
    const plate = new Float32Array(W * H * 3).fill(Number.NaN)
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const u = x + o.x, v = y + o.y
      if (u < 0 || v < 0 || u >= atlas.width || v >= atlas.height) continue
      const a = (v * atlas.width + u) * 3
      if (!Number.isNaN(worldPlate[a])) plate.set(worldPlate.subarray(a, a + 3), (y * W + x) * 3)
    }
    const active = Uint8Array.from(outsideRings(mask, W, H, reach), v => Number(v <= reach))
    const { labels, count } = lineRegions(rgba, inkMap(rgba, W, H), W, H, undefined, active)
    const scenic = sceneryColoured(mask, rgba, W, H, paletteDefaults, Uint8Array.from(mask, (v, p) => Number(v !== 0 && !matted.mask[p])))
    const fills = fillEvidence(labels, count, mask, matted.mask, rgba, plate, scenic, fillOptions)
    const kept = keepFills(mask, matted.mask, labels, fills, rgba, plate, fillOptions)
    result = kept.mask; restored = kept.restored
    if (dump.has(t)) {
      const box = new Map<number, number[]>()
      for (let p = 0; p < W * H; p++) {
        const l = labels[p]
        if (!l || !fills[l].freed) continue
        const x = p % W, y = (p - x) / W, b = box.get(l)
        if (!b) box.set(l, [x, y, x, y]); else { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y) }
      }
      writeFileSync(`${out}/fills-f${t}.jsonl`, [...box].map(([l, b]) => JSON.stringify({ l, box: b, back: drawnFill(fills[l], fillOptions), ...fills[l] })).join('\n'))
    }
  }
  writeFileSync(`${out}/f${t}.mask.bin`, result)
  total += matted.freed - restored; restoredTotal += restored
  console.log(`f${t} freed ${matted.freed - restored}${fill ? ` (matted ${matted.freed}, given back ${restored})` : ''}`)
}
writeFileSync(`${out}/knobs.json`, JSON.stringify({ matte, v20, options, fill, ...(fill ? { plateFile, reach, fillOptions } : {}), freed: total, restored: restoredTotal, command: process.argv.slice(1).join(' ') }, null, 1))
console.log(`freed ${total}${fill ? `, given back ${restoredTotal}` : ''}`)
