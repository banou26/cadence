// Usage: node --import tsx tests/reference/matting/combine.ts <out dir> <candidate dir> <candidate dir> [first] [last]
// The combination of two framed-background candidates that were each built from the same animated masks (IN_DIR,
// default work/reference/market-pan/framed/v/v20) by removing pixels only, such as the line-art candidate
// (tests/reference/lineart-framed.ts) and the matting candidate (tests/reference/matting/free.ts): a pixel stays animated
// only where both candidates keep it, so the result frees what either frees. It checks, frame by frame, that each input
// lies inside IN_DIR's mask (a candidate that added a pixel stops the run, since the union of two removals would then
// no longer be one) and writes f<t>.mask.bin plus knobs.json (inputs, per candidate and combined freed counts, and how
// many freed pixels the two share). Reads no reference label.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
const [out, a, b, firstText = '0', lastText = '116'] = process.argv.slice(2)
if (!out || !a || !b) { console.error('usage: combine.ts <out dir> <candidate dir> <candidate dir> [first] [last]'); process.exit(1) }
const inDir = process.env.IN_DIR ?? 'work/reference/market-pan/framed/v/v20'
mkdirSync(out, { recursive: true })
const totals = { a: 0, b: 0, both: 0, combined: 0 }, frames: number[] = []
for (let t = Number(firstText); t <= Number(lastText); t++) {
  if (!existsSync(`${inDir}/f${t}.mask.bin`)) continue
  const base = readFileSync(`${inDir}/f${t}.mask.bin`), ma = readFileSync(`${a}/f${t}.mask.bin`), mb = readFileSync(`${b}/f${t}.mask.bin`)
  const mask = new Uint8Array(base.length)
  for (let p = 0; p < base.length; p++) {
    if ((ma[p] && !base[p]) || (mb[p] && !base[p])) { console.error(`frame ${t}: a candidate holds pixel ${p}, which ${inDir} does not`); process.exit(1) }
    if (!base[p]) continue
    const keepA = ma[p] !== 0, keepB = mb[p] !== 0
    if (!keepA) totals.a++
    if (!keepB) totals.b++
    if (!keepA && !keepB) totals.both++
    if (keepA && keepB) mask[p] = 1; else totals.combined++
  }
  writeFileSync(`${out}/f${t}.mask.bin`, mask)
  frames.push(t)
}
writeFileSync(`${out}/knobs.json`, JSON.stringify({ rule: 'a pixel stays animated only where both candidates keep it', inDir, candidates: [a, b], freed: totals, frames: [frames[0], frames[frames.length - 1]], command: process.argv.slice(1).join(' ') }, null, 1))
console.log(`wrote ${frames.length} masks to ${out}: freed ${totals.a} by the first, ${totals.b} by the second, ${totals.both} by both, ${totals.combined} combined`)
