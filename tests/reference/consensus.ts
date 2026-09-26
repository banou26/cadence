import { readFile, writeFile } from 'node:fs/promises'
// Usage: node --import tsx tests/reference/consensus.ts <reference directory> <spec directory> <consensus.json>
// A drawing that holds still in the world over several key frames must be labelled the same on each, and where
// they disagree the majority is right more often than any one of them. consensus.json lists `groups`, each
// { layers: [names], frames: [key frames showing the same drawings of those layers], exclude: [[u0, v0, u1, v1]] }
// (world boxes where the drawing does not hold, such as a weapon redrawn on threes, kept as each frame has it).
// Per group, every world point takes the label most of the frames that see it give it among the group's layers
// and "other"; on each frame a point the vote gives one of the layers becomes it, and a point the frame gave one of
// them but the vote does not takes the most common other label around it (repeated outward), scenery if none.
// Reads each entry's <reference>/labels/<entry>.labels.bin (tests/reference/segment.ts) through the frame's spec
// (<spec>/f<frame>.json) and writes <entry>.final.bin next to it, which tests/reference/sheet.ts prefers. Entries
// no group touches are copied unchanged, so every entry has a final map. Prints each frame's changes.
const [reference, specs, consensusFile] = process.argv.slice(2)
const names = ['', 'scenery', 'woman', 'girl', 'green', 'red', 'armored', 'hood']
type Group = { layers: string[]; frames: number[]; exclude?: number[][] }
const { groups, frames: allFrames } = JSON.parse(await readFile(consensusFile, 'utf8')) as { groups: Group[]; frames: number[] }
type Entry = { name: string; box: number[]; labels: Uint8Array }
const entries = new Map<number, Entry[]>()
for (const t of allFrames) {
  const spec = JSON.parse(await readFile(`${specs}/f${t}.json`, 'utf8')) as Record<string, { box: number[] }>
  const list: Entry[] = []
  for (const [name, { box }] of Object.entries(spec)) list.push({ name, box, labels: new Uint8Array((await readFile(`${reference}/labels/${name}.labels.bin`)).buffer).slice() })
  entries.set(t, list)
}
/** The label frame t gives world point (u, v), 0 when no entry of the frame covers it or the frame does not see it. */
const labelAt = (t: number, u: number, v: number) => {
  for (const e of entries.get(t)!) {
    const [u0, v0, w, h] = e.box, x = u - u0, y = v - v0
    if (x >= 0 && y >= 0 && x < w && y < h && e.labels[y * w + x]) return e.labels[y * w + x]
  }
  return 0
}
for (const group of groups) {
  const ids = group.layers.map(n => names.indexOf(n)), excluded = (u: number, v: number) => (group.exclude ?? []).some(([a0, b0, a1, b1]) => u >= a0 && v >= b0 && u < a1 && v < b1)
  // The group's world box: the union of its frames' entry boxes.
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity
  for (const t of group.frames) for (const e of entries.get(t)!) { u0 = Math.min(u0, e.box[0]); v0 = Math.min(v0, e.box[1]); u1 = Math.max(u1, e.box[0] + e.box[2]); v1 = Math.max(v1, e.box[1] + e.box[3]) }
  const w = u1 - u0, h = v1 - v0, vote = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (excluded(u0 + x, v0 + y)) continue
    const tally = new Map<number, number>()
    let seen = 0
    for (const t of group.frames) {
      const l = labelAt(t, u0 + x, v0 + y)
      if (!l) continue
      seen++
      const key = ids.includes(l) ? l : 0
      tally.set(key, (tally.get(key) ?? 0) + 1)
    }
    if (seen < 2) continue
    const [best, n] = [...tally.entries()].sort((a, b) => b[1] - a[1])[0]
    // A strict majority, or no say; 255 marks "other" by vote.
    if (2 * n > seen) vote[y * w + x] = best || 255
  }
  for (const t of group.frames) {
    let gained = 0, lost = 0
    for (const e of entries.get(t)!) {
      const [eu, ev, ew, eh] = e.box, labels = e.labels, freed: number[] = []
      for (let y = 0; y < eh; y++) for (let x = 0; x < ew; x++) {
        const k = y * ew + x, l = labels[k], gx = eu + x - u0, gy = ev + y - v0
        if (!l || gx < 0 || gy < 0 || gx >= w || gy >= h) continue
        const say = vote[gy * w + gx]
        if (!say) continue
        if (say !== 255 && l !== say) { labels[k] = say; gained++ }
        else if (say === 255 && ids.includes(l)) { labels[k] = 0; freed.push(k); lost++ }
      }
      // What the vote took from the group's layers goes to the labels around it, outward from their edge.
      let left = freed
      while (left.length) {
        const next: number[] = [], assign: [number, number][] = []
        for (const k of left) {
          const x = k % ew, y = (k - x) / ew, tally = new Map<number, number>()
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx, yy = y + dy
            if (xx < 0 || yy < 0 || xx >= ew || yy >= eh) continue
            const l = labels[yy * ew + xx]
            if (l && !ids.includes(l)) tally.set(l, (tally.get(l) ?? 0) + 1)
          }
          const best = [...tally.entries()].sort((a, b) => b[1] - a[1])[0]
          if (best) assign.push([k, best[0]]); else next.push(k)
        }
        if (!assign.length) { for (const k of next) labels[k] = 1; break }
        for (const [k, l] of assign) labels[k] = l
        left = next
      }
    }
    console.log(`${group.layers.join('+')} over f${group.frames.join(',f')}: frame ${t} gained ${gained}, gave up ${lost}`)
  }
}
for (const [, list] of entries) for (const e of list) await writeFile(`${reference}/labels/${e.name}.final.bin`, e.labels)
