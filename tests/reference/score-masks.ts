import { existsSync, readFileSync } from 'node:fs'
// Usage: node --import tsx tests/reference/score-masks.ts <truth frames dir> <layer> <candidate dir> [first] [last]
// One layer's masks against hand labels, frame by frame (frames 12 to 97 by default). The truth is
// <truth>/f<t>.labels.bin, one byte a pixel in frame coordinates, the layer's id where it is. A candidate frame is
// <candidate>/f<t>.mask.bin (nonzero where the layer is) or <candidate>/f<t>.labels.bin (the same id); a frame with
// neither counts as empty. A wrong pixel is an edge disagreement when the truth changes within its 3x3 (the owner's
// own hand is that uncertain about a soft line) and gross otherwise. JSON=1 prints one JSON line of totals last.
const [truthDir, layerText, candidateDir, firstText = '12', lastText = '97'] = process.argv.slice(2)
const layer = Number(layerText), W = 1920, H = 1080
let truthTotal = 0, candidateTotal = 0, missedTotal = 0, extraTotal = 0, edgeTotal = 0, grossTotal = 0, iouSum = 0, frames = 0, absent = 0
const rows: string[] = []
for (let t = Number(firstText); t <= Number(lastText); t++) {
  const truthFile = `${truthDir}/f${t}.labels.bin`
  if (!existsSync(truthFile)) continue
  const truth = readFileSync(truthFile), mask = `${candidateDir}/f${t}.mask.bin`, labels = `${candidateDir}/f${t}.labels.bin`
  const candidate = existsSync(mask) ? readFileSync(mask).map(v => Number(v !== 0)) : existsSync(labels) ? readFileSync(labels).map(v => Number(v === layer)) : undefined
  if (!candidate) absent++
  const inTruth = (p: number) => truth[p] === layer
  let n = 0, c = 0, missed = 0, extra = 0, edge = 0
  for (let p = 0; p < W * H; p++) {
    const a = inTruth(p), b = candidate ? candidate[p] === 1 : false
    if (a) n++
    if (b) c++
    if (a === b) continue
    if (a) missed++; else extra++
    const x = p % W, y = (p - x) / W
    let boundary = false
    for (let j = -1; j <= 1 && !boundary; j++) for (let i = -1; i <= 1; i++) {
      const xx = x + i, yy = y + j
      if (xx >= 0 && yy >= 0 && xx < W && yy < H && inTruth(yy * W + xx) !== a) { boundary = true; break }
    }
    if (boundary) edge++
  }
  const wrong = missed + extra, iou = n + c - (n - missed) > 0 ? (n - missed) / (n + extra) : 1
  truthTotal += n; candidateTotal += c; missedTotal += missed; extraTotal += extra; edgeTotal += edge; grossTotal += wrong - edge; iouSum += iou; frames++
  rows.push(`${String(t).padStart(3)}  truth ${String(n).padStart(6)}  got ${String(c).padStart(6)}  missed ${String(missed).padStart(5)}  extra ${String(extra).padStart(5)}  edge ${String(edge).padStart(5)}  gross ${String(wrong - edge).padStart(5)}  IoU ${(100 * iou).toFixed(2)}%${candidate ? '' : '  (no candidate)'}`)
}
console.log(rows.join('\n'))
const wrong = missedTotal + extraTotal
console.log(`frames ${frames}${absent ? ` (${absent} without a candidate)` : ''}  truth ${truthTotal}  wrong ${wrong} (${(100 * wrong / Math.max(1, truthTotal)).toFixed(2)}% of the truth): missed ${missedTotal}, extra ${extraTotal}; edge ${edgeTotal}, gross ${grossTotal}  mean IoU ${(100 * iouSum / Math.max(1, frames)).toFixed(2)}%`)
if (process.env.JSON) console.log(JSON.stringify({ frames, absent, truth: truthTotal, candidate: candidateTotal, missed: missedTotal, extra: extraTotal, edge: edgeTotal, gross: grossTotal, wrong, meanIoU: iouSum / Math.max(1, frames) }))
