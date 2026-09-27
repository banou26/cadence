import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { CC_STAT_AREA, CV_8UC1, Mat, connectedComponentsWithStats, initOpenCV, matFromArray } from '@banou/opencv-wasm'
import { denseChanges, dilateMask, maskDistances } from '../../src/pixel-extract.ts'
import { carveBackground, redrawShare } from '../../src/pixel-track.ts'

// Usage: node --import tsx tests/reference/novel-wild.ts <stage>
// The 'wildcard' approach on market-pan: a promptable video object tracker (SAM 2.1) decides which pixels belong with a
// redrawn drawing, and the shot's own redraws decide what it is asked to track. No label or reference is read.
// Stages:
//   evidence  per world point, the pairs at which it changes densely (schedule.bin, 4 words a point) and whether it ever
//             does (ever.bin); per frame, the transient points (changed at the pair into the frame and again within
//             SPAN frames: the drawing held there, on threes or twos); their components, linked over frames into tracks
//             (one per redrawn figure, or several that touch); crops around the tracks and each track's prompts on
//             its strongest frames (positive points well inside its transient pixels, negative points on scenery that
//             never changes), to seeds.json. Pictures of the transient points and prompts under PICTURES.
//   masks     reads the tracker's per object probabilities (tools/track.py, <run>/crop<c>/obj<k>.u8) and writes
//             f<t>.mask.bin in frame coordinates for tests/reference/score-animated.ts (see the stage for knobs).
//   layer     the same from a tracking run, with the objects chosen by their own redraws (src/pixel-track.ts
//             redrawShare) and each frame's mask cut to the colour edge (carveBackground), frames 0 to 116.
// Everything is written under work/reference/market-pan/novel/wildcard/ of the tree this file sits in, so a copy in a
// fresh tree (tests/reference/market-pan-masks.ts) reads and writes that tree only.
await initOpenCV()
const stage = process.argv[2]
const ref = fileURLToPath(new URL('../../work/reference/market-pan', import.meta.url)), out = `${ref}/novel/wildcard`
const pictures = process.env.PICTURES ?? '/home/banou/.claude/jobs/db5d2481/tmp/novel-wildcard'
mkdirSync(out, { recursive: true }); mkdirSync(pictures, { recursive: true })
const atlas = JSON.parse(readFileSync(`${ref}/camera/atlas.json`, 'utf8')), camera = JSON.parse(readFileSync(`${ref}/camera/camera.json`, 'utf8'))
const AW: number = atlas.width, AH: number = atlas.height, N = AW * AH, W = 1920, H = 1080, T: number = camera.positions.length, pairs = T - 1
const packed = Math.ceil(N / 8)
// Frame t's pixel (x, y) shows world point (x - ox[t], y - oy[t]), sub-pixel.
const ox = camera.positions.map((p: { dx: number }) => p.dx + atlas.x) as number[], oy = camera.positions.map((p: { dy: number }) => p.dy + atlas.y) as number[]
const clock = performance.now()
const log = (...text: unknown[]) => console.log(`[${((performance.now() - clock) / 1000).toFixed(1)} s]`, ...text)
const has = (schedule: Uint32Array, a: number, pair: number) => (schedule[a * 4 + ((pair - 1) >> 5)] >>> ((pair - 1) & 31)) & 1
/** Whether world point a lies inside frame t, with a pixel's margin for the bilinear read. */
const visible = (a: number, t: number) => { const u = a % AW, v = (a - u) / AW, x = u + ox[t], y = v + oy[t]; return x >= 0 && y >= 0 && x <= W - 1 && y <= H - 1 }

const components = (mask: Uint8Array, width: number, height: number) => {
  using m = matFromArray(height, width, CV_8UC1, mask), labels = new Mat(), stats = new Mat(), centroids = new Mat()
  const n = connectedComponentsWithStats(m, labels, stats, centroids, 8)
  const area = Array.from({ length: n }, (_, i) => stats.data32S[i * 5 + CC_STAT_AREA])
  return { n, labels: labels.data32S.slice(), area }
}
/** Up to k of `points` (world indices) far apart from each other, the first the one deepest in `depth`. */
const spread = (points: number[], k: number, depth?: Float32Array) => {
  if (!points.length) return []
  let first = points[0]
  if (depth) for (const a of points) if (depth[a] > depth[first]) first = a
  const chosen = [first], best = new Float64Array(points.length).fill(Infinity)
  while (chosen.length < Math.min(k, points.length)) {
    const c = chosen[chosen.length - 1], cu = c % AW, cv = (c - cu) / AW
    let far = -1, at = -1
    for (let i = 0; i < points.length; i++) {
      const a = points[i], u = a % AW, v = (a - u) / AW, d = (u - cu) ** 2 + (v - cv) ** 2
      if (d < best[i]) best[i] = d
      if (best[i] > far) { far = best[i]; at = a }
    }
    if (far <= 0) break
    chosen.push(at)
  }
  return chosen
}

if (stage === 'evidence') {
  // SPAN (4): a transient stretch lasts at most this many frames. MIN_AREA (600): a component's points at its frame.
  // LINK (0.3): components of frames up to 6 apart join a track when the smaller has this share within 3 px of the
  // other. SEEDS (3) frames a track, SEED_GAP (12) frames apart; POSITIVE (6) and NEGATIVE (8) points a seed frame.
  const span = Number(process.env.SPAN ?? 4), minArea = Number(process.env.MIN_AREA ?? 600), link = Number(process.env.LINK ?? 0.3)
  const seedCount = Number(process.env.SEEDS ?? 3), seedGap = Number(process.env.SEED_GAP ?? 12)
  const positiveCount = Number(process.env.POSITIVE ?? 6), negativeCount = Number(process.env.NEGATIVE ?? 8)
  const changes = readFileSync(`${ref}/motion/changes.bin`)
  const schedule = new Uint32Array(N * 4), ever = new Uint8Array(N)
  for (let t = 1; t <= pairs; t++) {
    const d = denseChanges(changes.subarray((t - 1) * packed, t * packed), AW, AH)
    for (let a = 0; a < N; a++) if (d[a]) { schedule[a * 4 + ((t - 1) >> 5)] |= 1 << ((t - 1) & 31); ever[a] = 1 }
  }
  writeFileSync(`${out}/schedule.bin`, schedule); writeFileSync(`${out}/ever.bin`, ever)
  const changing: number[] = []
  for (let a = 0; a < N; a++) if (ever[a]) changing.push(a)
  log(`${changing.length} world points ever change`)
  // Transient points per frame, as world index lists.
  const transient: number[][] = Array.from({ length: T }, () => [])
  for (const a of changing) {
    let last = -1
    for (let t = 1; t <= pairs; t++) {
      if (!has(schedule, a, t)) continue
      if (last > 0 && t - last <= span) transient[last].push(a)
      last = t
    }
  }
  // Components per frame (transient points closed by 2 px), linked into tracks.
  type Component = { frame: number; points: number[]; id: number }
  const all: Component[] = [], parent: number[] = []
  const find = (i: number): number => { while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i] } return i }
  const recent: { frame: number; labels: Int32Array; base: number }[] = []
  for (let t = 1; t < T; t++) {
    const mask = new Uint8Array(N)
    for (const a of transient[t]) mask[a] = 1
    const closed = dilateMask(mask, AW, AH, 2)
    const { labels, area } = components(closed, AW, AH)
    const list: Component[] = []
    const byLabel = new Map<number, Component>()
    for (const a of transient[t]) {
      const l = labels[a]
      if (area[l] < minArea) continue
      let c = byLabel.get(l)
      if (!c) { c = { frame: t, points: [], id: all.length + byLabel.size }; byLabel.set(l, c) }
      c.points.push(a)
    }
    for (const c of byLabel.values()) if (c.points.length >= minArea / 2) list.push(c)
    list.forEach((c, i) => { c.id = all.length + i; parent.push(c.id) })
    all.push(...list)
    // Dilated labels of this frame's components, for linking the next frames.
    const grown = new Int32Array(N).fill(-1)
    // A square grow of 3 px, each component within its own box.
    for (const c of list) for (const a of c.points) {
      const u = a % AW, v = (a - u) / AW
      for (let dv = -3; dv <= 3; dv++) for (let du = -3; du <= 3; du++) {
        const uu = u + du, vv = v + dv
        if (uu >= 0 && vv >= 0 && uu < AW && vv < AH) grown[vv * AW + uu] = c.id
      }
    }
    for (const r of recent) for (const c of list) {
      const counts = new Map<number, number>()
      for (const a of c.points) { const o = r.labels[a]; if (o >= 0) counts.set(o, (counts.get(o) ?? 0) + 1) }
      for (const [o, n] of counts) if (n >= link * Math.min(c.points.length, all[o].points.length)) parent[find(c.id)] = find(o)
    }
    recent.push({ frame: t, labels: grown, base: 0 })
    while (recent.length && recent[0].frame <= t - 6) recent.shift()
  }
  const tracks = new Map<number, Component[]>()
  for (const c of all) { const r = find(c.id); const list = tracks.get(r) ?? []; list.push(c); tracks.set(r, list) }
  const ordered = [...tracks.values()].map(list => {
    const envelope = new Set<number>()
    for (const c of list) for (const a of c.points) envelope.add(a)
    let u0 = AW, v0 = AH, u1 = -1, v1 = -1
    for (const a of envelope) { const u = a % AW, v = (a - u) / AW; u0 = Math.min(u0, u); v0 = Math.min(v0, v); u1 = Math.max(u1, u); v1 = Math.max(v1, v) }
    return { list, envelope, box: { u0, v0, u1, v1 }, frames: list.length }
  }).filter(k => k.envelope.size >= 3000).sort((x, y) => y.envelope.size - x.envelope.size)
  for (const [i, k] of ordered.entries()) log(`track ${i}: ${k.frames} components over frames ${Math.min(...k.list.map(c => c.frame))} to ${Math.max(...k.list.map(c => c.frame))}, envelope ${k.envelope.size} points, box ${k.box.u0},${k.box.v0} to ${k.box.u1},${k.box.v1}`)
  // Crops: track boxes padded by PAD (60) and merged where they overlap.
  const pad = Number(process.env.PAD ?? 60)
  let boxes = ordered.map((k, i) => ({ u0: Math.max(0, k.box.u0 - pad), v0: Math.max(0, k.box.v0 - pad), u1: Math.min(AW - 1, k.box.u1 + pad), v1: Math.min(AH - 1, k.box.v1 + pad), tracks: [i] }))
  for (let merged = true; merged;) {
    merged = false
    outer: for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j]
      if (a.u0 > b.u1 || b.u0 > a.u1 || a.v0 > b.v1 || b.v0 > a.v1) continue
      boxes[i] = { u0: Math.min(a.u0, b.u0), v0: Math.min(a.v0, b.v0), u1: Math.max(a.u1, b.u1), v1: Math.max(a.v1, b.v1), tracks: [...a.tracks, ...b.tracks] }
      boxes = boxes.filter((_, k) => k !== j); merged = true; break outer
    }
  }
  // Certain scenery: never changes and lies over SCENERY (30) px from any point that does.
  const everDistance = maskDistances(ever, AW, AH).outside, sceneryReach = Number(process.env.SCENERY ?? 30)
  const crops = boxes.map((b, c) => ({
    x: b.u0, y: b.v0, width: b.u1 - b.u0 + 1, height: b.v1 - b.v0 + 1,
    objects: b.tracks.map(i => {
      const k = ordered[i], chosen: Component[] = []
      for (const comp of [...k.list].sort((x, y) => y.points.length - x.points.length)) {
        if (chosen.length >= seedCount) break
        if (chosen.every(o => Math.abs(o.frame - comp.frame) >= seedGap)) chosen.push(comp)
      }
      const envelopeMask = new Uint8Array(N)
      for (const a of k.envelope) envelopeMask[a] = 1
      const reach = maskDistances(envelopeMask, AW, AH).outside
      const seeds = chosen.sort((x, y) => x.frame - y.frame).map(comp => {
        const m = new Uint8Array(N)
        for (const a of comp.points) m[a] = 1
        const depth = maskDistances(dilateMask(m, AW, AH, 1), AW, AH).inside
        const deep = comp.points.filter(a => depth[a] >= 3)
        const positive = spread(deep.length >= positiveCount ? deep : comp.points, positiveCount, depth)
        const candidates: number[] = []
        for (let v = b.v0; v <= b.v1; v++) for (let u = b.u0; u <= b.u1; u++) {
          const a = v * AW + u
          if (!ever[a] && everDistance[a] > sceneryReach && reach[a] < sceneryReach + 90 && visible(a, comp.frame)) candidates.push(a)
        }
        const negative = spread(candidates, negativeCount)
        const local = (a: number) => [a % AW - b.u0, Math.floor(a / AW) - b.v0]
        return { frame: comp.frame, points: comp.points.length, positive: positive.map(local), negative: negative.map(local) }
      })
      return { id: i, envelope: k.envelope.size, seeds }
    }),
  }))
  writeFileSync(`${out}/seeds.json`, JSON.stringify({ span, minArea, link, crops }, null, 1))
  for (const [c, crop] of crops.entries()) log(`crop ${c}: ${crop.x},${crop.y} ${crop.width}x${crop.height}, objects ${crop.objects.map(o => `${o.id} seeds at ${o.seeds.map(s => `${s.frame} (${s.points})`).join(' ')}`).join('; ')}`)
  // Transient points of each frame, for pictures: one byte a world point, the frame of its transient stretch start.
  const stamp = new Uint8Array(N)
  for (let t = 1; t < T; t++) for (const a of transient[t]) stamp[a] = Math.max(stamp[a], 1)
  writeFileSync(`${out}/transient-ever.bin`, stamp)
  writeFileSync(`${out}/transient.json`, JSON.stringify(transient.map(list => list.length)))
  const transientPacked = new Uint8Array(T * packed)
  for (let t = 1; t < T; t++) for (const a of transient[t]) transientPacked[t * packed + (a >> 3)] |= 0x80 >> (a & 7)
  writeFileSync(`${out}/transient.bin`, transientPacked)
  log('done')
} else if (stage === 'masks') {
  // Usage: masks <run> <variant> [first last]. SAM's own answer, per world point and frame, is whether any tracked
  // object's logit there exceeds THRESH (0) (SKIP='c:k,...' leaves objects out). With CLASSES=1 it only votes:
  // - a point that ever changes has its frames cut into stretches at its dense changes, stretches within TOLERANCE (12)
  //   codes of one another form a colour class, and the class SAM votes least for is the plate when its vote is under
  //   PLATE_VOTE (0.4); every other class is a drawing. So a drawing's changing pixels, anti-aliased ramp included, are
  //   decided by their colour, and SAM only has to say which colour is the scenery behind. With no class under
  //   PLATE_VOTE the point keeps SAM's answer per frame (NO_PLATE=drawing: a drawing on every frame);
  // - a point that never changes shows one thing all shot: a drawing on every frame when SAM's vote over the frames
  //   showing it reaches STILL_VOTE (0.5), else scenery.
  // Frame pixel (x, y) then reads world point (x - ox, y - oy) rounded. GROW (0) px grows each frame's mask.
  const [run, variant, firstText = '0', lastText = String(T - 1)] = process.argv.slice(3)
  const threshold = Number(process.env.THRESH ?? 0), growBy = Number(process.env.GROW ?? 0), classes = process.env.CLASSES === '1'
  const tolerance = Number(process.env.TOLERANCE ?? 12), plateVote = Number(process.env.PLATE_VOTE ?? 0.4), stillVote = Number(process.env.STILL_VOTE ?? 0.5)
  const skip = new Set((process.env.SKIP ?? '').split(',').filter(Boolean))
  const dir = `${out}/${variant}`
  mkdirSync(dir, { recursive: true })
  type Crop = { x: number; y: number; w: number; h: number; sam: Uint8Array; label?: Uint8Array }
  const crops: Crop[] = []
  for (let c = 0; existsSync(`${out}/${run}/crop${c}/meta.json`); c++) {
    const meta = JSON.parse(readFileSync(`${out}/${run}/crop${c}/meta.json`, 'utf8')), plane = meta.width * meta.height
    const sam = new Uint8Array(T * plane)
    for (let k = 0; k < meta.objects; k++) {
      if (skip.has(`${c}:${k}`)) continue
      const b = readFileSync(`${out}/${run}/crop${c}/obj${k}.f16`), o = new Float16Array(b.buffer, b.byteOffset, b.byteLength / 2)
      for (let i = 0; i < sam.length; i++) if (o[i] > threshold) sam[i] = 1
    }
    crops.push({ x: meta.x, y: meta.y, w: meta.width, h: meta.height, sam })
  }
  if (classes) {
    const schedule = new Uint32Array(readFileSync(`${out}/schedule.bin`).buffer.slice(0))
    for (const crop of crops) {
      const plane = crop.w * crop.h, label = new Uint8Array(T * plane), points: number[] = []
      for (let i = 0; i < plane; i++) { const a = (crop.y + Math.floor(i / crop.w)) * AW + crop.x + i % crop.w; if (schedule[a * 4] | schedule[a * 4 + 1] | schedule[a * 4 + 2] | schedule[a * 4 + 3]) points.push(i) }
      // Colours of the changing points on every frame that shows them (bilinear); 255 alpha marks a visible sample.
      const colour = new Uint8Array(points.length * T * 4)
      for (let t = 0; t < T; t++) {
        const raw = readFileSync(`${ref}/labeler-cache/f${t}.rgba`)
        for (let j = 0; j < points.length; j++) {
          const i = points[j], x = crop.x + i % crop.w + ox[t], y = crop.y + Math.floor(i / crop.w) + oy[t]
          if (x < 0 || y < 0 || x > W - 1.001 || y > H - 1.001) continue
          const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, p = (y0 * W + x0) * 4, o = (j * T + t) * 4
          for (let ch = 0; ch < 3; ch++) colour[o + ch] = Math.round((1 - fy) * ((1 - fx) * raw[p + ch] + fx * raw[p + 4 + ch]) + fy * ((1 - fx) * raw[p + W * 4 + ch] + fx * raw[p + W * 4 + 4 + ch]))
          colour[o + 3] = 255
        }
      }
      let decided = 0, noPlate = 0
      for (let j = 0; j < points.length; j++) {
        const i = points[j], a = (crop.y + Math.floor(i / crop.w)) * AW + crop.x + i % crop.w
        // Stretches: frames [start, end) between dense changes.
        const cuts = [0]
        for (let p = 1; p < T; p++) if (has(schedule, a, p)) cuts.push(p)
        cuts.push(T)
        type Stretch = { start: number; end: number; n: number; rgb: number[]; vote: number; cls: number }
        const stretches: Stretch[] = []
        for (let k = 0; k + 1 < cuts.length; k++) {
          const st: Stretch = { start: cuts[k], end: cuts[k + 1], n: 0, rgb: [0, 0, 0], vote: 0, cls: -1 }
          for (let t = st.start; t < st.end; t++) {
            const o = (j * T + t) * 4
            if (!colour[o + 3]) continue
            st.n++; st.rgb[0] += colour[o]; st.rgb[1] += colour[o + 1]; st.rgb[2] += colour[o + 2]; st.vote += crop.sam[t * plane + i]
          }
          if (st.n) { st.rgb = st.rgb.map(v => v / st.n); stretches.push(st) }
        }
        if (!stretches.length) continue
        const classList: { rgb: number[]; n: number; vote: number }[] = []
        for (const st of [...stretches].sort((p, q) => q.n - p.n)) {
          let k = classList.findIndex(c => Math.max(...c.rgb.map((v, ch) => Math.abs(v - st.rgb[ch]))) <= tolerance)
          if (k < 0) { k = classList.length; classList.push({ rgb: st.rgb, n: 0, vote: 0 }) }
          st.cls = k; classList[k].n += st.n; classList[k].vote += st.vote
        }
        // CLASS_RULE=independent: every class is a drawing when its own vote reaches CLASS_VOTE (0.5), else scenery; the
        // classes then only pool SAM's answer over the frames showing one colour.
        if (process.env.CLASS_RULE === 'independent') {
          const cut = Number(process.env.CLASS_VOTE ?? 0.5)
          decided++
          for (const st of stretches) if (classList[st.cls].vote / classList[st.cls].n >= cut) for (let t = st.start; t < st.end; t++) label[t * plane + i] = 1
          if (process.env.ADD_ONLY === '1') for (let t = 0; t < T; t++) label[t * plane + i] |= crop.sam[t * plane + i]
          continue
        }
        let plate = -1
        if (classList.length === 1) plate = classList[0].vote / classList[0].n >= stillVote ? -1 : 0
        else {
          let least = Infinity
          classList.forEach((c, k) => { const v = c.vote / c.n; if (v < least) { least = v; plate = k } })
          if (least >= plateVote) { plate = -1; noPlate++ }
        }
        // No class plate enough: SAM's own answer per frame (NO_PLATE=drawing takes every frame as the drawing).
        if (plate < 0 && classList.length > 1 && process.env.NO_PLATE !== 'drawing') { for (let t = 0; t < T; t++) label[t * plane + i] = crop.sam[t * plane + i]; continue }
        decided++
        for (const st of stretches) if (st.cls !== plate) for (let t = st.start; t < st.end; t++) label[t * plane + i] = 1
        // ADD_ONLY=1: colour classes only add to SAM's answer, never take from it.
        if (process.env.ADD_ONLY === '1') for (let t = 0; t < T; t++) label[t * plane + i] |= crop.sam[t * plane + i]
      }
      // Points that never change: one decision for the shot.
      const changing = new Uint8Array(plane)
      for (const i of points) changing[i] = 1
      for (let i = 0; i < plane; i++) {
        if (changing[i]) continue
        const u = crop.x + i % crop.w, v = crop.y + Math.floor(i / crop.w)
        let n = 0, vote = 0
        for (let t = 0; t < T; t++) { const x = u + ox[t], y = v + oy[t]; if (x < 0 || y < 0 || x > W - 1 || y > H - 1) continue; n++; vote += crop.sam[t * plane + i] }
        if (n && vote / n >= stillVote) for (let t = 0; t < T; t++) label[t * plane + i] = 1
      }
      // ATTACH=1: of what the colour classes add to SAM's answer, keep only pieces connected to SAM's mask on that frame
      // (a walker's ground shadow, a drawing's anti-aliased rim), never a piece standing alone.
      if (process.env.ATTACH === '1') for (let t = 0; t < T; t++) {
        const plane8 = new Uint8Array(plane)
        for (let i = 0; i < plane; i++) plane8[i] = label[t * plane + i] | crop.sam[t * plane + i]
        const { n, labels } = components(plane8, crop.w, crop.h), keep = new Uint8Array(n)
        for (let i = 0; i < plane; i++) if (crop.sam[t * plane + i]) keep[labels[i]] = 1
        for (let i = 0; i < plane; i++) label[t * plane + i] = plane8[i] && keep[labels[i]] ? 1 : 0
      }
      crop.label = label
      log(`crop at ${crop.x},${crop.y}: ${points.length} changing points, ${decided} decided by colour classes, ${noPlate} with no class plate enough`)
    }
  }
  for (let t = Number(firstText); t <= Number(lastText); t++) {
    let mask: Uint8Array = new Uint8Array(W * H)
    for (const crop of crops) {
      const plane = crop.w * crop.h, base = t * plane, source = crop.label ?? crop.sam
      for (let y = 0; y < H; y++) {
        const v = Math.round(y - oy[t]) - crop.y
        if (v < 0 || v >= crop.h) continue
        for (let x = 0; x < W; x++) {
          const u = Math.round(x - ox[t]) - crop.x
          if (u >= 0 && u < crop.w && source[base + v * crop.w + u]) mask[y * W + x] = 1
        }
      }
    }
    if (growBy > 0) mask = dilateMask(mask, W, H, growBy)
    writeFileSync(`${dir}/f${t}.mask.bin`, mask)
  }
  writeFileSync(`${dir}/run.json`, JSON.stringify({ run, threshold, grow: growBy, classes, tolerance, plateVote, stillVote, skip: [...skip], command: process.argv.slice(1).join(' ') }))
  log(`masks for frames ${firstText} to ${lastText} in ${dir}`)
} else if (stage === 'layer') {
  // Usage: layer <run> <variant> [first last]: the animated mask of every frame (default 0 to 116) from a tracking run
  // (<run>/crop<c>/obj<k>.f16, tools/discover.py; d2 is tools/discover_d2.py), for tests/reference/score-animated.ts and extract-layer.ts.
  // Which tracked objects count: AUTO (1) keeps an object when some frame shows over SUPPORT (0.15) of its mask,
  // eroded by EROSION (3) px, transient (src/pixel-track.ts redrawShare): a drawing redraws, scenery the tracker
  // spilled onto only changes where something in front of it moves. SKIP='c:k,...' leaves objects out by hand instead.
  // A frame's score is the kept objects' largest logit, read bilinearly through the camera. CARVE=1 cuts the mask to
  // the colour edge (carveBackground: INCLUDE -2, GROW 2, SEED -1, SURE 2, TOLERANCE 12, RADIUS 4, REACH 40, NEAR 12, RIM 3, SCENERY -6,
  // SHARE 0.5, MARGIN 4);
  // CARVE=0
  // takes the score above INCLUDE grown by GROW px.
  const [run, variant, firstText = '0', lastText = String(T - 1)] = process.argv.slice(3)
  const env = (name: string, fallback: number) => Number(process.env[name] ?? fallback)
  const auto = process.env.AUTO !== '0', support = env('SUPPORT', 0.15), erosion = env('EROSION', 3), carve = process.env.CARVE === '1'
  const options = { include: env('INCLUDE', -2), grow: env('GROW', 2), seed: env('SEED', -1), sure: env('SURE', 2), tolerance: env('TOLERANCE', 12), radius: env('RADIUS', 4), reach: env('REACH', 40), near: env('NEAR', 12), rim: env('RIM', 3), scenery: env('SCENERY', -6), share: env('SHARE', 0.5), margin: env('MARGIN', 4) }
  const skip = new Set((process.env.SKIP ?? '').split(',').filter(Boolean))
  const dir = `${out}/${variant}`
  mkdirSync(dir, { recursive: true })
  const transientBits = readFileSync(`${out}/transient.bin`)
  type Crop = { x: number; y: number; w: number; h: number; best: Float16Array; held?: Uint8Array }
  const crops: Crop[] = [], decisions: { object: string; share: number; kept: boolean }[] = []
  for (let c = 0; existsSync(`${out}/${run}/crop${c}/meta.json`); c++) {
    const meta = JSON.parse(readFileSync(`${out}/${run}/crop${c}/meta.json`, 'utf8')), w: number = meta.width, h: number = meta.height, plane = w * h
    const best = new Float16Array(T * plane).fill(-Infinity)
    // Crop pixel i at frame q is world point (x + i % w, y + i / w): whether the frame shows it, and whether it is transient there.
    const shows = (q: number) => { const m = new Uint8Array(plane); for (let i = 0; i < plane; i++) { const u = meta.x + i % w + ox[q], v = meta.y + Math.floor(i / w) + oy[q]; m[i] = Number(u >= 0 && v >= 0 && u <= W - 1 && v <= H - 1) } return m }
    const transientAt = (q: number) => { const m = new Uint8Array(plane); for (let i = 0; i < plane; i++) { const a = (meta.y + Math.floor(i / w)) * AW + meta.x + i % w; m[i] = (transientBits[q * packed + (a >> 3)] >> (7 - (a & 7))) & 1 } return m }
    const transientPlanes = auto ? Array.from({ length: T }, (_, q) => transientAt(q)) : []
    const showPlanes = auto ? Array.from({ length: T }, (_, q) => shows(q)) : []
    for (let k = 0; k < meta.objects; k++) {
      const b = readFileSync(`${out}/${run}/crop${c}/obj${k}.f16`), o = new Float16Array(b.buffer, b.byteOffset, b.byteLength / 2)
      let kept = !skip.has(`${c}:${k}`), share = NaN
      if (auto) {
        share = redrawShare(T, w, h, q => { const m = new Uint8Array(plane), s = showPlanes[q]; for (let i = 0; i < plane; i++) m[i] = Number(o[q * plane + i] > 0 && s[i] === 1); return m }, q => transientPlanes[q], erosion)
        kept = share >= support
      }
      decisions.push({ object: `${c}:${k}`, share, kept })
      if (!kept) continue
      for (let i = 0; i < best.length; i++) if (o[i] > best[i]) best[i] = o[i]
    }
    // KEEP=1: per frame, the points whose stretch between dense changes around the frame lasts at most SPAN (4)
    // frames, a drawing held on twos or threes, are kept from the carve where the tracker scores them above INCLUDE.
    let held: Uint8Array | undefined
    if (process.env.KEEP === '1') {
      const span = env('SPAN', 4), schedule = new Uint32Array(readFileSync(`${out}/schedule.bin`).buffer.slice(0))
      held = new Uint8Array(T * plane)
      for (let i = 0; i < plane; i++) {
        const a = (meta.y + Math.floor(i / w)) * AW + meta.x + i % w
        if (!(schedule[a * 4] | schedule[a * 4 + 1] | schedule[a * 4 + 2] | schedule[a * 4 + 3])) continue
        // Stretch starts: frame 0 and every pair with a dense change; a stretch runs to the next start.
        const starts = [0]
        for (let p = 1; p < T; p++) if (has(schedule, a, p)) starts.push(p)
        starts.push(T)
        for (let k = 1; k + 1 < starts.length; k++) if (starts[k + 1] - starts[k] <= span) for (let q = starts[k]; q < starts[k + 1]; q++) held[q * plane + i] = 1
      }
    }
    crops.push({ x: meta.x, y: meta.y, w, h, best, held })
  }
  log(`objects: ${decisions.map(d => `${d.object} ${Number.isNaN(d.share) ? '' : d.share.toFixed(2) + ' '}${d.kept ? 'kept' : 'dropped'}`).join(', ')}`)
  const carved: number[] = []
  // FRAMES='24,48,...' writes only those frames of the range (for tuning on a few).
  const only = process.env.FRAMES ? new Set(process.env.FRAMES.split(',').map(Number)) : undefined
  for (let t = Number(firstText); t <= Number(lastText); t++) {
    if (only && !only.has(t)) continue
    const score = new Float32Array(W * H).fill(-Infinity)
    for (const crop of crops) {
      const plane = crop.w * crop.h, base = t * plane
      for (let y = 0; y < H; y++) {
        const v = y - oy[t] - crop.y, v0 = Math.floor(v), fv = v - v0
        if (v0 < 0 || v0 + 1 >= crop.h) continue
        for (let x = 0; x < W; x++) {
          const u = x - ox[t] - crop.x, u0 = Math.floor(u), fu = u - u0
          if (u0 < 0 || u0 + 1 >= crop.w) continue
          const i = base + v0 * crop.w + u0
          const value = (1 - fv) * ((1 - fu) * crop.best[i] + fu * crop.best[i + 1]) + fv * ((1 - fu) * crop.best[i + crop.w] + fu * crop.best[i + crop.w + 1])
          if (value > score[y * W + x]) score[y * W + x] = value
        }
      }
    }
    if (process.env.DUMP_SCORE === '1') writeFileSync(`${dir}/f${t}.score.f32`, score)
    let keep: Uint8Array | undefined
    if (process.env.KEEP === '1') {
      keep = new Uint8Array(W * H)
      for (const crop of crops) {
        if (!crop.held) continue
        const plane = crop.w * crop.h
        for (let y = 0; y < H; y++) {
          const v = Math.round(y - oy[t]) - crop.y
          if (v < 0 || v >= crop.h) continue
          for (let x = 0; x < W; x++) {
            const u = Math.round(x - ox[t]) - crop.x
            if (u >= 0 && u < crop.w && crop.held[t * plane + v * crop.w + u] && score[y * W + x] > options.include) keep[y * W + x] = 1
          }
        }
      }
    }
    let mask: Uint8Array
    if (carve) {
      const raw = readFileSync(`${ref}/labeler-cache/f${t}.rgba`)
      mask = carveBackground(raw, 4, score, W, H, { ...options, keep })
      let before = 0, after = 0
      const plain = options.grow > 0 ? dilateMask(Uint8Array.from(score, s => Number(s > options.include)), W, H, options.grow) : undefined
      if (plain) for (let p = 0; p < W * H; p++) { before += plain[p]; after += mask[p] }
      carved.push(before - after)
    } else {
      mask = new Uint8Array(W * H)
      for (let p = 0; p < W * H; p++) mask[p] = Number(score[p] > options.include)
      if (options.grow > 0) mask = dilateMask(mask, W, H, options.grow)
    }
    writeFileSync(`${dir}/f${t}.mask.bin`, mask)
  }
  writeFileSync(`${dir}/run.json`, JSON.stringify({ run, auto, support, erosion, skip: [...skip], carve, options, decisions, carved, command: process.argv.slice(1).join(' '), env: Object.fromEntries(['AUTO', 'SUPPORT', 'EROSION', 'SKIP', 'CARVE', 'INCLUDE', 'GROW', 'SEED', 'SURE', 'TOLERANCE', 'RADIUS', 'REACH', 'NEAR', 'RIM', 'SCENERY', 'SHARE', 'MARGIN', 'KEEP', 'SPAN'].filter(k => process.env[k] !== undefined).map(k => [k, process.env[k]])) }, null, 1))
  log(`frames ${firstText} to ${lastText} in ${dir}${carve ? `, carved ${carved.reduce((a, b) => a + b, 0)} px` : ''}`)
} else {
  console.error('stages: evidence, masks, layer')
  process.exit(1)
}
