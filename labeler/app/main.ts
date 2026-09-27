import { bucketFill, inkMap, plateDifference, wandFill } from './bucket.ts'
import { flowLayer, heldMask } from './flow.ts'
import { carryUnchanged, copyLayer, exactOffsets, moveLabels, carryShift, spreadLayer } from './propagate.ts'
import type { BucketOptions, FramePixels, Patch, Plate, Shot, Views } from './types.ts'

type Tool = 'brush' | 'fill' | 'wand' | 'lasso' | 'move'
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
const shot: Shot = await (await fetch('/api/shot')).json()
const { width, height, count } = shot, size = width * height, SCENERY = 1

// ---- state
const state = {
  frame: 0, layer: shot.layers[0].id, tool: 'brush' as Tool, brush: 6, protect: true,
  zoom: 1, panX: 0, panY: 0, wand: 12, space: false,
  bucket: { tolerance: 18, ink: 80, claim: 5 } as BucketOptions,
}
const views: Views = { tint: true, outline: false, solo: false, diff: false, onion: false, changes: false, world: true, smooth: true }
const hidden = new Set<number>()
let overlayStale = true, scheduled = false

// ---- data: frames and their derived maps are kept for the last few frames visited, labels for every frame touched
const bitmaps = new Map<number, ImageBitmap>(), pixels = new Map<number, FramePixels>(), inks = new Map<number, Uint8Array>(), diffs = new Map<number, Int16Array>()
const labels = new Map<number, Uint8Array>(), undo = new Map<number, Patch[]>(), redo = new Map<number, Patch[]>(), dirty = new Set<number>()
const counts = new Map<number, Map<number, number>>(), changeBits = new Map<number, Uint8Array>()
const saved = new Set(shot.saved), keyframes = new Set(shot.keyframes)
/**
 * Where each frame sits in the world, to the sub-pixel: frame t's pixel (x, y) shows world point (x + exact[t].x,
 * y + exact[t].y). Drawn there, what holds still in the scene holds still on screen; `shot.offsets` is the same
 * rounded, for the atlas-grid maps (the change map, the plate).
 */
const exact = exactOffsets(shot.positions, shot.atlas)
/** The whole-pixel shift that carries frame `from`'s labels onto frame `to`'s grid through the world. */
const shift = (from: number, to: number) => ({ from: { x: 0, y: 0 }, to: carryShift(exact[from], exact[to]) })
let plate: Plate | undefined
// Frames are kept for the last 40 visited or fetched ahead: 8 MB of pixels each.
const recent: number[] = []
function touch(t: number) {
  const i = recent.indexOf(t)
  if (i >= 0) recent.splice(i, 1)
  recent.push(t)
  while (recent.length > 40) {
    const old = recent.find(r => Math.abs(r - state.frame) > 12) ?? recent[0]
    recent.splice(recent.indexOf(old), 1)
    bitmaps.get(old)?.close(); bitmaps.delete(old); pixels.delete(old); inks.delete(old); diffs.delete(old)
  }
}
const loading = new Map<number, Promise<void>>()
function loadFrame(t: number): Promise<void> {
  if (bitmaps.has(t) && labels.has(t)) { touch(t); return Promise.resolve() }
  if (!loading.has(t)) loading.set(t, (async () => {
    const [frame, stored] = await Promise.all([
      bitmaps.has(t) ? undefined : fetch(`/api/frame/${t}.rgba`).then(r => r.arrayBuffer()),
      labels.has(t) ? undefined : fetch(`/api/labels/${t}`).then(async r => r.status === 200 ? new Uint8Array(await r.arrayBuffer()) : undefined),
    ])
    if (frame) {
      // Raw RGBA from the server: no decode, straight into a bitmap for drawing and kept for the tools.
      const rgba = new Uint8ClampedArray(frame)
      bitmaps.set(t, await createImageBitmap(new ImageData(rgba, width, height)))
      pixels.set(t, { width, height, rgba })
    }
    if (!labels.has(t)) { labels.set(t, stored?.length === size ? stored : new Uint8Array(size)); recount(t) }
    touch(t)
  })().finally(() => loading.delete(t)))
  return loading.get(t)!
}
/** Frames likely next, fetched two at a time: ahead in the direction of travel first. */
let ahead: number[] = [], fetching = 0
function prefetch(t: number, direction: number) {
  const order: number[] = []
  for (let k = 1; k <= 8; k++) order.push(t + direction * k)
  for (let k = 1; k <= 4; k++) order.push(t - direction * k)
  ahead = order.filter(n => n >= 0 && n < count && !(bitmaps.has(n) && labels.has(n)))
  for (let i = fetching; i < 2; i++) pump()
}
function pump() {
  const n = ahead.shift()
  if (n === undefined) return
  fetching++
  loadFrame(n).finally(() => { fetching--; pump(); drawTimeline() })
}
const ink = (t: number) => { let m = inks.get(t); if (!m) { m = inkMap(pixels.get(t)!, state.bucket); inks.set(t, m) } return m }
const difference = (t: number) => { let d = diffs.get(t); if (!d && plate) { d = plateDifference(pixels.get(t)!, plate, exact[t]); diffs.set(t, d) } return d }
async function changesAt(t: number) {
  if (!shot.changes || t < 1) return undefined
  if (!changeBits.has(t)) { const res = await fetch(`/api/changes/${t}`); if (!res.ok) return undefined; changeBits.set(t, new Uint8Array(await res.arrayBuffer())) }
  return changeBits.get(t)
}
function recount(t: number) {
  const l = labels.get(t)!, c = new Map<number, number>()
  for (let p = 0; p < size; p++) if (l[p] > SCENERY) c.set(l[p], (c.get(l[p]) ?? 0) + 1)
  counts.set(t, c)
}
if (shot.plate) (async () => {
  const bitmap = await createImageBitmap(await (await fetch('/api/plate.png')).blob())
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height), c = canvas.getContext('2d')!
  c.drawImage(bitmap, 0, 0)
  plate = { width: bitmap.width, height: bitmap.height, rgba: c.getImageData(0, 0, bitmap.width, bitmap.height).data }
  diffs.clear(); overlayStale = true; schedule()
})()
// Counts of what is saved, for the timeline, without loading every frame.
fetch('/api/stats').then(r => r.ok ? r.json() : {}).then((stats: Record<string, Record<string, number>>) => {
  for (const [t, c] of Object.entries(stats)) if (!counts.has(Number(t))) counts.set(Number(t), new Map(Object.entries(c).map(([k, v]) => [Number(k), v])))
  drawTimeline()
})

// ---- edits
function apply(t: number, indices: Int32Array, before: Uint8Array, after: Uint8Array) {
  if (!indices.length) return
  const l = labels.get(t)!
  for (let i = 0; i < indices.length; i++) l[indices[i]] = after[i]
  const stack = undo.get(t) ?? []
  stack.push({ indices, before, after }); if (stack.length > 200) stack.shift()
  undo.set(t, stack); redo.set(t, [])
  changed(t)
}
function changed(t: number) { dirty.add(t); recount(t); overlayStale = true; schedule(); drawTimeline(); queueSave() }
/** What a paint of `value` over `indices` does under the protect rule: the pixels it may change, with their old labels. */
function paintable(t: number, indices: Int32Array | number[], value: number) {
  const l = labels.get(t)!, keep: number[] = [], before: number[] = []
  for (const p of indices) {
    const old = l[p], current = old <= SCENERY ? SCENERY : old
    if (current === value) continue
    if (state.protect && value > SCENERY && current > SCENERY && current !== value) continue
    if (state.protect && value === SCENERY && current !== state.layer && state.layer > SCENERY) continue
    keep.push(p); before.push(old)
  }
  return { indices: Int32Array.from(keep), before: Uint8Array.from(before), after: new Uint8Array(keep.length).fill(value) }
}
function undoStep(t: number, back: boolean) {
  const from = (back ? undo : redo).get(t), patch = from?.pop()
  if (!patch) return toast(back ? 'nothing to undo' : 'nothing to redo')
  const l = labels.get(t)!
  for (let i = 0; i < patch.indices.length; i++) l[patch.indices[i]] = back ? patch.before[i] : patch.after[i]
  const to = (back ? redo : undo).get(t) ?? []; to.push(patch); (back ? redo : undo).set(t, to)
  changed(t)
}

// ---- saving: every touched frame a moment after its last edit
let saveTimer = 0
function queueSave() { clearTimeout(saveTimer); saveTimer = window.setTimeout(saveAll, 700) }
async function saveAll() {
  for (const t of [...dirty]) {
    const body = labels.get(t)!.map(v => v || SCENERY)
    const res = await fetch(`/api/labels/${t}`, { method: 'PUT', body })
    if (res.ok) { dirty.delete(t); saved.add(t) } else toast(`saving frame ${t} failed: ${await res.text()}`)
  }
  drawTimeline(); status()
}
window.addEventListener('beforeunload', e => { if (dirty.size) { saveAll(); e.preventDefault() } })

// ---- view
const view = $<HTMLCanvasElement>('view'), ctx = view.getContext('2d')!
const overlay = new OffscreenCanvas(width, height), octx = overlay.getContext('2d')!, overlayImage = octx.createImageData(width, height)
let mouse = { x: -1, y: -1, inside: false }, lasso: { x: number; y: number }[] | undefined
const rgb = (hex: string) => [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)]
const colors = new Map(shot.layers.map(l => [l.id, rgb(l.color)]))
// One RGBA word per label value for the tint (little-endian ABGR), rebuilt when a layer is hidden or shown.
const tintWords = new Uint32Array(256), overlayWords = new Uint32Array(overlayImage.data.buffer)
function buildOverlay() {
  const t = state.frame, l = labels.get(t), px = pixels.get(t), out = overlayImage.data
  out.fill(0)
  if (!l || !px) return
  // The usual view, labels tinted and nothing else: one table lookup a pixel (the general loop below took about 5 times as long).
  if (views.tint && !views.outline && !views.solo && !views.diff && !views.changes) {
    tintWords.fill(0)
    for (const [id, c] of colors) if (!hidden.has(id)) tintWords[id] = (105 << 24 | c[2] << 16 | c[1] << 8 | c[0]) >>> 0
    for (let p = 0; p < size; p++) overlayWords[p] = tintWords[l[p]]
    octx.putImageData(overlayImage, 0, 0)
    return
  }
  const diff = views.diff ? difference(t) : undefined, bits = views.changes ? changeBits.get(t) : undefined, o = shot.offsets[t], A = shot.atlas.width
  for (let p = 0; p < size; p++) {
    const v = l[p], q = p * 4
    if (views.solo) {
      const x = p % width, y = (p - x) / width
      if (v === state.layer) { out[q] = px.rgba[q]; out[q + 1] = px.rgba[q + 1]; out[q + 2] = px.rgba[q + 2] }
      else { const c = ((x >> 3) + (y >> 3)) % 2 ? 70 : 45; out[q] = out[q + 1] = out[q + 2] = c }
      out[q + 3] = 255
      continue
    }
    if (v > SCENERY && !hidden.has(v)) {
      const c = colors.get(v)!
      let draw = views.tint, alpha = 105
      if (views.outline) {
        const x = p % width, border = (x > 0 && l[p - 1] !== v) || (x < width - 1 && l[p + 1] !== v) || (p >= width && l[p - width] !== v) || (p < size - width && l[p + width] !== v)
        if (border) { draw = true; alpha = 255 } else if (!views.tint) draw = false
      }
      if (draw) { out[q] = c[0]; out[q + 1] = c[1]; out[q + 2] = c[2]; out[q + 3] = alpha; continue }
    }
    if (diff && diff[p] > state.wand) { out[q] = 255; out[q + 1] = 0; out[q + 2] = 255; out[q + 3] = Math.min(200, 60 + diff[p] * 2) }
    if (bits) {
      const x = p % width, y = (p - x) / width, a = (y + o.y) * A + x + o.x
      if (a >= 0 && (bits[a >> 3] >> (7 - (a & 7))) & 1) { out[q] = 255; out[q + 1] = 220; out[q + 2] = 0; out[q + 3] = 170 }
    }
  }
  octx.putImageData(overlayImage, 0, 0)
}
function schedule() { if (!scheduled) { scheduled = true; requestAnimationFrame(draw) } }
function origin() { const o = views.world ? exact[state.frame] : { x: 0, y: 0 }; return { x: state.panX + o.x * state.zoom, y: state.panY + o.y * state.zoom } }
function draw() {
  scheduled = false
  const dpr = devicePixelRatio, cw = Math.round(view.clientWidth * dpr), ch = Math.round(view.clientHeight * dpr)
  if (view.width !== cw || view.height !== ch) { view.width = cw; view.height = ch }
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#0b0c0d'; ctx.fillRect(0, 0, cw, ch)
  const t = state.frame, bitmap = bitmaps.get(t)
  if (!bitmap) return
  if (overlayStale) { buildOverlay(); overlayStale = false }
  const o = origin()
  ctx.setTransform(state.zoom * dpr, 0, 0, state.zoom * dpr, o.x * dpr, o.y * dpr)
  ctx.imageSmoothingEnabled = views.smooth; ctx.imageSmoothingQuality = 'high'
  if (!views.solo) ctx.drawImage(bitmap, 0, 0)
  ctx.imageSmoothingEnabled = false
  const before = bitmaps.get(t - 1)
  if (views.onion && before && !views.solo) {
    const d = views.world ? { x: exact[t - 1].x - exact[t].x, y: exact[t - 1].y - exact[t].y } : { x: 0, y: 0 }
    ctx.globalAlpha = .38; ctx.drawImage(before, d.x, d.y); ctx.globalAlpha = 1
  }
  ctx.drawImage(overlay, 0, 0)
  // The brush and the lasso, in screen pixels.
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  if (mouse.inside && state.tool === 'brush') {
    ctx.strokeStyle = shot.layers.find(l => l.id === state.layer)?.color ?? '#fff'
    ctx.beginPath(); ctx.arc(o.x + (mouse.x + .5) * state.zoom, o.y + (mouse.y + .5) * state.zoom, Math.max(1, state.brush * state.zoom), 0, Math.PI * 2); ctx.stroke()
  }
  if (selection && selection.frame === state.frame && selection.polygon.length > 1) {
    const d = dragging ? { x: dragging.dx, y: dragging.dy } : { x: 0, y: 0 }
    ctx.strokeStyle = '#7aa7ff'; ctx.setLineDash([6, 4]); ctx.beginPath()
    selection.polygon.forEach((q, i) => { const sx = o.x + (q.x + d.x + .5) * state.zoom, sy = o.y + (q.y + d.y + .5) * state.zoom; if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy) })
    ctx.closePath(); ctx.stroke(); ctx.setLineDash([])
  }
  if (lasso && lasso.length > 1) {
    ctx.strokeStyle = '#fff'; ctx.setLineDash([4, 3]); ctx.beginPath()
    lasso.forEach((q, i) => { const sx = o.x + (q.x + .5) * state.zoom, sy = o.y + (q.y + .5) * state.zoom; if (i) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy) })
    ctx.closePath(); ctx.stroke(); ctx.setLineDash([])
  }
  status()
}
new ResizeObserver(() => { schedule(); drawTimeline() }).observe(view)

// ---- frames
let wanted = 0
async function goto(t: number, keepView = true) {
  t = Math.max(0, Math.min(count - 1, t))
  const direction = t < state.frame ? -1 : 1
  wanted = t
  prefetch(t, direction)
  await loadFrame(t)
  // Arrows held down ask for frames faster than they load: only the last one asked for is shown.
  if (wanted !== t) return
  state.frame = t
  if (views.changes) await changesAt(t)
  if (views.onion && t > 0) loadFrame(t - 1).then(schedule)
  if (!keepView) fit()
  overlayStale = true; schedule(); drawTimeline(); buildLayers()
  const input = document.querySelector<HTMLInputElement>('#toolbar input[type=number]')
  if (input) input.value = String(t)
  prefetch(t, direction)
}
function fit() {
  const w = view.clientWidth, h = view.clientHeight, z = Math.min(w / width, h / height)
  state.zoom = z; const o = views.world ? exact[state.frame] : { x: 0, y: 0 }
  state.panX = (w - width * z) / 2 - o.x * z; state.panY = (h - height * z) / 2 - o.y * z
  schedule()
}

// ---- pointer
function toImage(e: { clientX: number; clientY: number }) {
  const r = view.getBoundingClientRect(), o = origin()
  return { x: Math.floor((e.clientX - r.left - o.x) / state.zoom), y: Math.floor((e.clientY - r.top - o.y) / state.zoom) }
}
let stroke: { value: number; before: Map<number, number>; last: { x: number; y: number } } | undefined, panning: { x: number; y: number } | undefined
/**
 * The move tool's selection: a lassoed part of the frame (its polygon, for drawing it, and its pixels) whose pixels of
 * the current layer a move takes; without one, a move takes the whole layer.
 */
let selection: { frame: number; polygon: { x: number; y: number }[]; mask: Uint8Array } | undefined, selecting = false
let dragging: { client: { x: number; y: number }; snapshot: Uint8Array; moving: Int32Array; dx: number; dy: number; dropped: number } | undefined
/** What a move takes on frame t: the current layer's pixels, inside the selection when there is one on this frame. */
function movable(t: number) {
  const l = labels.get(t)!, inside = selection?.frame === t ? selection.mask : undefined, out: number[] = []
  for (let p = 0; p < size; p++) if (l[p] === state.layer && (!inside || inside[p])) out.push(p)
  return Int32Array.from(out)
}
/** The frame's labels as `moveLabels` leaves them, recorded as one undo step against `snapshot`. */
function commitMove(t: number, snapshot: Uint8Array, dx: number, dy: number, dropped: number) {
  const l = labels.get(t)!, indices: number[] = [], before: number[] = [], after: number[] = []
  for (let p = 0; p < size; p++) if (l[p] !== snapshot[p]) { indices.push(p); before.push(snapshot[p]); after.push(l[p]) }
  l.set(snapshot)
  apply(t, Int32Array.from(indices), Uint8Array.from(before), Uint8Array.from(after))
  if (selection?.frame === t) {
    // The selection travels with what it held.
    const mask = new Uint8Array(size)
    for (let p = 0; p < size; p++) if (selection.mask[p]) { const x = p % width + dx, y = Math.floor(p / width) + dy; if (x >= 0 && y >= 0 && x < width && y < height) mask[y * width + x] = 1 }
    selection = { frame: t, polygon: selection.polygon.map(q => ({ x: q.x + dx, y: q.y + dy })), mask }
  }
  toast(`moved ${name(state.layer)} by ${dx}, ${dy}${dropped ? `; ${dropped} px landed on another layer or off the frame and were dropped (Q lets them cover it)` : ''}`)
}
/** Alt+arrows: the layer, or the selected part of it, nudged by (dx, dy) at once. */
function nudge(dx: number, dy: number) {
  const t = state.frame, l = labels.get(t)
  if (!l) return
  if (state.layer <= SCENERY) return toast('pick the layer to move')
  const moving = movable(t)
  if (!moving.length) return toast(`${name(state.layer)} is not ${selection?.frame === t ? 'in the selection' : 'on this frame'}`)
  const snapshot = l.slice(), moved = moveLabels(snapshot, width, height, moving, dx, dy, state.layer, state.protect)
  l.set(moved.labels)
  commitMove(t, snapshot, dx, dy, moved.dropped)
}
function stamp(x0: number, y0: number, value: number) {
  const t = state.frame, l = labels.get(t)!, r = state.brush, candidates: number[] = []
  for (let y = Math.max(0, y0 - r); y <= Math.min(height - 1, y0 + r); y++) for (let x = Math.max(0, x0 - r); x <= Math.min(width - 1, x0 + r); x++) {
    if ((x - x0) ** 2 + (y - y0) ** 2 > r * r + r * .8) continue
    candidates.push(y * width + x)
  }
  const { indices, before } = paintable(t, candidates, value)
  for (let i = 0; i < indices.length; i++) { const p = indices[i]; if (!stroke!.before.has(p)) stroke!.before.set(p, before[i]); l[p] = value }
  if (indices.length) { overlayStale = true; schedule() }
}
function line(a: { x: number; y: number }, b: { x: number; y: number }, value: number) {
  const steps = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y) / Math.max(1, state.brush / 2)))
  for (let i = 1; i <= steps; i++) stamp(Math.round(a.x + (b.x - a.x) * i / steps), Math.round(a.y + (b.y - a.y) * i / steps), value)
}
view.addEventListener('contextmenu', e => e.preventDefault())
view.addEventListener('pointerdown', e => {
  view.setPointerCapture(e.pointerId)
  if (e.button === 1 || (e.button === 0 && state.space)) { panning = { x: e.clientX, y: e.clientY }; return }
  const t = state.frame, at = toImage(e), erase = e.button === 2 || e.altKey, value = erase ? SCENERY : state.layer
  if (!labels.has(t) || !pixels.has(t)) return
  if (state.tool === 'move') {
    if (e.button === 2) { lasso = [at]; selecting = true; return }
    if (state.layer <= SCENERY) return toast('pick the layer to move')
    const moving = movable(t)
    if (!moving.length) return toast(`${name(state.layer)} is not ${selection?.frame === t ? 'in the selection' : 'on this frame'}`)
    dragging = { client: { x: e.clientX, y: e.clientY }, snapshot: labels.get(t)!.slice(), moving, dx: 0, dy: 0, dropped: 0 }
    return
  }
  if (state.tool === 'brush') { stroke = { value, before: new Map(), last: at }; stamp(at.x, at.y, value); return }
  if (state.tool === 'lasso') { lasso = [at]; stroke = { value, before: new Map(), last: at }; return }
  if (at.x < 0 || at.y < 0 || at.x >= width || at.y >= height) return
  if (state.tool === 'fill') {
    const region = bucketFill(pixels.get(t)!, ink(t), at.x, at.y, state.bucket), edit = paintable(t, region, value)
    apply(t, edit.indices, edit.before, edit.after)
    toast(`${erase ? 'cleared' : 'filled'} ${edit.indices.length} px`)
  }
  if (state.tool === 'wand') {
    const d = difference(t)
    if (!d) return toast('the plate is not loaded')
    const region = wandFill(d, width, height, at.x, at.y, state.wand), edit = paintable(t, region, value)
    apply(t, edit.indices, edit.before, edit.after)
    toast(region.length ? `took ${edit.indices.length} px off the plate` : 'that pixel matches the plate')
  }
})
view.addEventListener('pointermove', e => {
  const at = toImage(e)
  mouse = { ...at, inside: true }
  if (panning) { state.panX += e.clientX - panning.x; state.panY += e.clientY - panning.y; panning = { x: e.clientX, y: e.clientY }; schedule(); return }
  if (dragging) {
    const dx = Math.round((e.clientX - dragging.client.x) / state.zoom), dy = Math.round((e.clientY - dragging.client.y) / state.zoom)
    if (dx !== dragging.dx || dy !== dragging.dy) {
      const moved = moveLabels(dragging.snapshot, width, height, dragging.moving, dx, dy, state.layer, state.protect)
      labels.get(state.frame)!.set(moved.labels)
      dragging.dx = dx; dragging.dy = dy; dragging.dropped = moved.dropped
      overlayStale = true
    }
  }
  if (stroke && state.tool === 'brush') { line(stroke.last, at, stroke.value); stroke.last = at }
  if (lasso) lasso.push(at)
  schedule()
})
view.addEventListener('pointerleave', () => { mouse.inside = false; schedule() })
view.addEventListener('pointerup', () => {
  panning = undefined
  const t = state.frame
  if (stroke && state.tool === 'brush') {
    const indices = Int32Array.from(stroke.before.keys()), before = Uint8Array.from(stroke.before.values()), l = labels.get(t)!
    // The stroke already wrote the labels; record it for undo.
    const after = Uint8Array.from(indices, p => l[p])
    for (let i = 0; i < indices.length; i++) l[indices[i]] = before[i]
    apply(t, indices, before, after)
  }
  if (dragging) {
    const { snapshot, dx, dy, dropped } = dragging
    dragging = undefined
    if (dx || dy) commitMove(t, snapshot, dx, dy, dropped)
  }
  if (selecting && lasso) {
    const inside = rasterize(lasso), mask = new Uint8Array(size)
    for (const p of inside) mask[p] = 1
    selection = inside.length ? { frame: t, polygon: lasso, mask } : undefined
    selecting = false; lasso = undefined
    toast(selection ? `selected: a drag now moves only ${name(state.layer)} inside it; Esc drops the selection` : 'selection dropped')
  }
  if (stroke && lasso && state.tool === 'lasso') {
    const inside = rasterize(lasso), edit = paintable(t, inside, stroke.value)
    apply(t, edit.indices, edit.before, edit.after)
    lasso = undefined
  }
  stroke = undefined; schedule()
})
function rasterize(points: { x: number; y: number }[]) {
  const xs = points.map(q => q.x), ys = points.map(q => q.y), x0 = Math.max(0, Math.min(...xs)), y0 = Math.max(0, Math.min(...ys))
  const x1 = Math.min(width - 1, Math.max(...xs)), y1 = Math.min(height - 1, Math.max(...ys)), w = x1 - x0 + 1, h = y1 - y0 + 1
  if (w <= 0 || h <= 0) return new Int32Array()
  const canvas = new OffscreenCanvas(w, h), c = canvas.getContext('2d')!
  c.fillStyle = '#fff'; c.beginPath(); points.forEach((q, i) => i ? c.lineTo(q.x - x0 + .5, q.y - y0 + .5) : c.moveTo(q.x - x0 + .5, q.y - y0 + .5)); c.closePath(); c.fill()
  const data = c.getImageData(0, 0, w, h).data, out: number[] = []
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (data[(y * w + x) * 4 + 3] > 127) out.push((y + y0) * width + x + x0)
  return Int32Array.from(out)
}
view.addEventListener('wheel', e => {
  e.preventDefault()
  const r = view.getBoundingClientRect(), sx = e.clientX - r.left, sy = e.clientY - r.top, factor = Math.exp(-e.deltaY * .0015)
  const zoom = Math.max(.1, Math.min(48, state.zoom * factor)), k = zoom / state.zoom
  state.panX = sx - (sx - state.panX) * k; state.panY = sy - (sy - state.panY) * k; state.zoom = zoom
  schedule()
}, { passive: false })

// ---- moving a layer across frames
async function take(fromNext: boolean) {
  const t = state.frame, step = fromNext ? 1 : -1
  for (let s = t + step; s >= 0 && s < count && Math.abs(s - t) <= 30; s += step) {
    if (!(counts.get(s)?.get(state.layer))) continue
    await loadFrame(s)
    const move = shift(s, t), { indices, before } = copyLayer(labels.get(s)!, move.from, labels.get(t)!, move.to, width, height, state.layer, state.protect)
    apply(t, indices, before, new Uint8Array(indices.length).fill(state.layer))
    return toast(`took ${name(state.layer)} from frame ${s}: ${indices.length} px`)
  }
  toast(`no ${fromNext ? 'later' : 'earlier'} frame within 30 has ${name(state.layer)}`)
}
/**
 * The current layer carried to the next frame (the previous one with `back`), and the view with it: that frame's copy
 * of the layer is replaced by this one's, moved through the world, and with protect on never over another layer. Where
 * the change map says the drawing held, the layer is copied as it is; where it was redrawn or moved, each pixel takes
 * the label of the patch it came from (labeler/app/flow.ts), which on market-pan's woman left half the pixels to fix
 * that the plain copy did. One step on that frame's undo. The message gives the held share (99 to 100% between
 * redraws of the woman, 93 to 96% where her weapon is redrawn) when there is something to look at.
 */
async function carry(back = false) {
  const t = state.frame, s = t + (back ? -1 : 1), layer = state.layer
  if (layer <= SCENERY) return toast('pick a layer to carry')
  if (s < 0 || s >= count) return toast(back ? 'this is the first frame' : 'this is the last frame')
  if (!(counts.get(t)?.get(layer))) return toast(`${name(layer)} is not on this frame`)
  await loadFrame(s)
  // The change map's pair is the two frames either way round: (t, t + 1) forward, (t - 1, t) back.
  const bits = await changesAt(Math.max(t, s)), move = shift(t, s).to
  const from = labels.get(t)!, to = labels.get(s)!, held = bits ? heldMask(bits, shot.offsets[s], width, height, shot.atlas.width, shot.atlas.height) : undefined
  const { mask, motion } = flowLayer(pixels.get(t)!, from, pixels.get(s)!, move, layer, held)
  const indices: number[] = [], before: number[] = [], after: number[] = []
  for (let p = 0; p < size; p++) {
    const old = to[p], value = mask[p] ? (state.protect && old > SCENERY && old !== layer ? old : layer) : old === layer ? SCENERY : old
    if (value !== old) { indices.push(p); before.push(old); after.push(value) }
  }
  apply(s, Int32Array.from(indices), Uint8Array.from(before), Uint8Array.from(after))
  let note = ''
  if (bits) {
    const kept = carryUnchanged(from, shot.offsets[t], to, shot.offsets[s], width, height, layer, false, bits, shot.atlas.width, shot.atlas.height)
    const share = kept.carried / Math.max(1, kept.source), percent = Math.round(100 * share)
    const walked = motion.x || motion.y ? `, it moved ${motion.x}, ${motion.y}` : ''
    note = share < .97 ? `: redrawn here (${percent}% held${walked}), the redrawn part was matched, C shows it` : ''
  }
  await goto(s)
  toast(`carried ${name(layer)} to frame ${s}${note}`)
}
/**
 * The current layer's selected part (all of it without a selection) added to every other frame of the shot where it
 * still shows, to the sub-pixel (`spreadLayer`): a ground shadow or a held part drawn once, given to the rest. Each
 * frame takes one undo step; Shift+A takes the last spread, or the last start of the whole shot from the proposal,
 * back from every frame it reached.
 */
let lastSpread: { t: number; patch: Patch }[] = []
async function spread() {
  const t = state.frame, layer = state.layer
  if (layer <= SCENERY) return toast('pick the layer to spread')
  const picked = movable(t), source = pixels.get(t)!, from = labels.get(t)!
  if (!picked.length) return toast(`${name(layer)} is not ${selection?.frame === t ? 'in the selection' : 'on this frame'}`)
  const targets = [...Array(count).keys()].filter(s => s !== t), reached: { t: number; patch: Patch }[] = []
  let done = 0, added = 0
  // Four frames at a time; their pixels are read once and not kept, so the frames being worked on stay loaded.
  const one = async (s: number) => {
    const [rgba] = await Promise.all([
      pixels.get(s)?.rgba ?? fetch(`/api/frame/${s}.rgba`).then(async r => new Uint8ClampedArray(await r.arrayBuffer())),
      labels.has(s) ? undefined : fetch(`/api/labels/${s}`).then(async r => {
        const stored = r.status === 200 ? new Uint8Array(await r.arrayBuffer()) : undefined
        if (!labels.has(s)) { labels.set(s, stored?.length === size ? stored : new Uint8Array(size)); recount(s) }
      }),
    ])
    const exactShift = { x: exact[s].x - exact[t].x, y: exact[s].y - exact[t].y }
    const { indices, before } = spreadLayer(source, from, picked, { width, height, rgba }, labels.get(s)!, shift(t, s).to, exactShift, layer, 14, state.protect)
    if (indices.length) { apply(s, indices, before, new Uint8Array(indices.length).fill(layer)); reached.push({ t: s, patch: undo.get(s)!.at(-1)! }); added += indices.length }
    toast(`spreading ${name(layer)}: ${++done} of ${targets.length} frames`)
  }
  const queue = targets.slice()
  await Promise.all([0, 1, 2, 3].map(async () => { for (let s = queue.shift(); s !== undefined; s = queue.shift()) await one(s) }))
  lastSpread = reached
  overlayStale = true; schedule()
  toast(`added ${name(layer)}${selection?.frame === t ? "'s selected part" : ''} to ${reached.length} frames where it still shows (${added} px); Shift+A takes it back`)
}
/**
 * The current layer started from the proposal (the server's PROPOSAL masks, by default where the anime segmenter and
 * SAM 2.1 agree): on this frame the proposal's pixels become the layer and the layer's others scenery; with `all`,
 * every frame that has none of the layer yet takes the proposal's pixels. With protect on, other layers stay. One undo
 * step a frame; a whole-shot start goes back with Shift+A.
 */
async function startFromProposal(all: boolean) {
  const layer = state.layer
  if (layer <= SCENERY) return toast('pick the layer to start from the proposal (7 is animated)')
  const targets = all ? [...Array(count).keys()].filter(t => !(counts.get(t)?.get(layer))) : [state.frame], reached: { t: number; patch: Patch }[] = []
  let done = 0, missing = 0, changedPixels = 0
  const one = async (t: number) => {
    const [res] = await Promise.all([
      fetch(`/api/proposal/${t}`),
      labels.has(t) ? undefined : fetch(`/api/labels/${t}`).then(async r => {
        const stored = r.status === 200 ? new Uint8Array(await r.arrayBuffer()) : undefined
        if (!labels.has(t)) { labels.set(t, stored?.length === size ? stored : new Uint8Array(size)); recount(t) }
      }),
    ])
    done++
    if (res.status !== 200) { missing++; return }
    const mask = new Uint8Array(await res.arrayBuffer()), l = labels.get(t)!, indices: number[] = [], before: number[] = [], after: number[] = []
    for (let p = 0; p < size; p++) {
      const old = l[p], v = mask[p] ? (state.protect && old > SCENERY && old !== layer ? old : layer) : old === layer ? SCENERY : old
      if (v !== old) { indices.push(p); before.push(old); after.push(v) }
    }
    if (!indices.length) return
    apply(t, Int32Array.from(indices), Uint8Array.from(before), Uint8Array.from(after))
    reached.push({ t, patch: undo.get(t)!.at(-1)! }); changedPixels += indices.length
    if (all) toast(`starting ${name(layer)} from the proposal: ${done} of ${targets.length} frames`)
  }
  const queue = targets.slice()
  await Promise.all([0, 1, 2, 3].map(async () => { for (let t = queue.shift(); t !== undefined; t = queue.shift()) await one(t) }))
  if (all) lastSpread = reached
  overlayStale = true; schedule()
  const none = missing ? `; ${missing} frame${missing === 1 ? ' has' : 's have'} no proposal` : ''
  toast(all ? `started ${name(layer)} from the proposal on ${reached.length} frames (${changedPixels} px)${none}; Shift+A takes it back` : reached.length ? `started ${name(layer)} on frame ${state.frame} from the proposal (${changedPixels} px changed; undo takes it back)` : `no proposal for frame ${state.frame}`)
}
function unspread() {
  let back = 0, kept = 0
  for (const { t, patch } of lastSpread) { if (undo.get(t)?.at(-1) === patch) { undoStep(t, true); back++ } else kept++ }
  lastSpread = []
  toast(back ? `took it back from ${back} frames${kept ? `; ${kept} were edited since and kept it (undo there)` : ''}` : 'nothing to take back')
}
/** The current layer cleared from this frame (every layer with `all`), one undo step. */
function clearFrame(all: boolean) {
  const t = state.frame, l = labels.get(t)
  if (!l) return
  if (!all && state.layer <= SCENERY) return toast('pick the layer to clear, or Shift+Delete for all of them')
  const indices: number[] = [], before: number[] = []
  for (let p = 0; p < size; p++) if (all ? l[p] > SCENERY : l[p] === state.layer) { indices.push(p); before.push(l[p]) }
  if (!indices.length) return toast(all ? 'this frame has no layers' : `${name(state.layer)} is not on this frame`)
  apply(t, Int32Array.from(indices), Uint8Array.from(before), new Uint8Array(indices.length).fill(SCENERY))
  toast(`cleared ${all ? 'every layer' : name(state.layer)} from frame ${t} (${indices.length} px; Ctrl+Z brings it back)`)
}
/** The earlier reference labels of this frame for the current layer (every layer with `all`), one undo step. */
async function importEarlier(all: boolean) {
  const t = state.frame, layer = state.layer, res = await fetch(`/api/import/${t}`)
  if (res.status !== 200) return toast(`no earlier labels for frame ${t} (they exist for ${[...keyframes].join(', ')})`)
  if (!all && layer <= SCENERY) return toast('pick the layer to start from the earlier labels, or Shift+I for all of them')
  const incoming = new Uint8Array(await res.arrayBuffer()), l = labels.get(t)!, indices: number[] = [], before: number[] = [], after: number[] = []
  for (let p = 0; p < size; p++) {
    const old = l[p] <= SCENERY ? SCENERY : l[p], theirs = incoming[p] <= SCENERY ? SCENERY : incoming[p]
    const v = all ? theirs : theirs === layer ? (state.protect && old > SCENERY && old !== layer ? old : layer) : old === layer ? SCENERY : old
    if (v !== old) { indices.push(p); before.push(l[p]); after.push(v) }
  }
  apply(t, Int32Array.from(indices), Uint8Array.from(before), Uint8Array.from(after))
  toast(`started ${all ? 'frame' : name(layer) + ' on frame'} ${t} from the earlier labels (${indices.length} px changed; undo takes it back)`)
}
const name = (id: number) => id <= SCENERY ? 'scenery' : shot.layers.find(l => l.id === id)?.name ?? `layer ${id}`

// ---- keys
window.addEventListener('keydown', async e => {
  if ((e.target as HTMLElement).tagName === 'INPUT') return
  const k = e.key
  if (k === ' ') { state.space = true; e.preventDefault(); return }
  if ((e.ctrlKey || e.metaKey) && (k === 'z' || k === 'Z')) { e.preventDefault(); return undoStep(state.frame, !e.shiftKey) }
  if ((e.ctrlKey || e.metaKey) && k === 'y') { e.preventDefault(); return undoStep(state.frame, false) }
  if ((e.ctrlKey || e.metaKey) && k === 's') { e.preventDefault(); await saveAll(); return toast('saved') }
  if (e.ctrlKey || e.metaKey) return
  const layer = shot.layers.find(l => l.key === k)
  if (layer) { state.layer = layer.id; return refresh() }
  if (k === '0' || k === '`') { state.layer = SCENERY; return refresh() }
  const tools: Record<string, Tool> = { b: 'brush', f: 'fill', w: 'wand', l: 'lasso', v: 'move' }
  if (tools[k.toLowerCase()]) { state.tool = tools[k.toLowerCase()]; return refresh() }
  if (k === '[') { state.brush = Math.max(0, state.brush - (state.brush > 10 ? 2 : 1)); return refresh() }
  if (k === ']') { state.brush = Math.min(80, state.brush + (state.brush >= 10 ? 2 : 1)); return refresh() }
  if (e.altKey && k.startsWith('Arrow')) {
    e.preventDefault()
    const step = e.shiftKey ? 10 : 1
    return nudge(k === 'ArrowLeft' ? -step : k === 'ArrowRight' ? step : 0, k === 'ArrowUp' ? -step : k === 'ArrowDown' ? step : 0)
  }
  if (k === 'Escape') { if (selection) { selection = undefined; schedule(); toast('selection dropped') } return }
  if (k === 'ArrowLeft' || k === 'ArrowRight') { e.preventDefault(); return goto(state.frame + (k === 'ArrowLeft' ? -1 : 1) * (e.shiftKey ? 3 : 1)) }
  if (k === 'Home') return goto(0)
  if (k === 'End') return goto(count - 1)
  const toggles: Record<string, keyof Views> = { t: 'tint', o: 'outline', s: 'solo', d: 'diff', c: 'changes', n: 'onion', m: 'smooth' }
  const view = toggles[k.toLowerCase()]
  if (view) {
    views[view] = !views[view]
    if (view === 'changes' && views.changes) await changesAt(state.frame)
    if (view === 'onion' && views.onion && state.frame > 0) await loadFrame(state.frame - 1)
    overlayStale = true; return refresh()
  }
  if (k === 'g' || k === 'G') {
    const o = exact[state.frame]
    views.world = !views.world
    state.panX += (views.world ? -1 : 1) * o.x * state.zoom; state.panY += (views.world ? -1 : 1) * o.y * state.zoom
    return refresh()
  }
  if (k === 'q' || k === 'Q') { state.protect = !state.protect; return refresh() }
  if (k === 'h' || k === 'H') return take(e.shiftKey)
  if (k === 'j' || k === 'J') return carry(e.shiftKey)
  if (k === 'i' || k === 'I') return importEarlier(e.shiftKey)
  if (k === 'a' || k === 'A') return e.shiftKey ? unspread() : spread()
  if (k === 'p' || k === 'P') return startFromProposal(e.shiftKey)
  if (k === 'Delete' || k === 'Backspace' || k === 'x' || k === 'X') { e.preventDefault(); return clearFrame(e.shiftKey) }
  if (k === 'z' || k === 'Z') return fit()
})
window.addEventListener('keyup', e => { if (e.key === ' ') state.space = false })

// ---- panels
function refresh() { buildToolbar(); buildLayers(); overlayStale = true; schedule(); drawTimeline() }
function button(label: string, key: string, on: boolean, click: () => void) {
  const b = document.createElement('button'); b.className = on ? 'on' : ''; b.innerHTML = `${label}${key ? `<kbd>${key}</kbd>` : ''}`; b.onclick = click; return b
}
function knob(label: string, min: number, max: number, value: number, set: (v: number) => void) {
  const l = document.createElement('label'); l.className = 'knob'
  l.innerHTML = `${label} <input type="range" min="${min}" max="${max}" value="${value}"><output>${value}</output>`
  const input = l.querySelector('input')!, out = l.querySelector('output')!
  input.oninput = () => { out.textContent = input.value; set(Number(input.value)) }
  return l
}
function sep() { const d = document.createElement('div'); d.className = 'sep'; return d }
function buildToolbar() {
  const bar = $('toolbar'); bar.replaceChildren()
  bar.append(button('&larr;', '', false, () => goto(state.frame - 1)), button('&rarr;', '', false, () => goto(state.frame + 1)))
  const input = document.createElement('input'); input.type = 'number'; input.min = '0'; input.max = String(count - 1); input.value = String(state.frame); input.style.width = '58px'
  input.onchange = () => goto(Number(input.value)); bar.append(input, sep())
  for (const [tool, label, key] of [['brush', 'Brush', 'B'], ['fill', 'Fill', 'F'], ['wand', 'Wand', 'W'], ['lasso', 'Lasso', 'L'], ['move', 'Move', 'V']] as const)
    bar.append(button(label, key, state.tool === tool, () => { state.tool = tool; refresh() }))
  bar.append(sep())
  if (state.tool === 'brush') bar.append(knob('size', 0, 80, state.brush, v => { state.brush = v; schedule() }))
  if (state.tool === 'fill') bar.append(knob('tolerance', 2, 80, state.bucket.tolerance, v => { state.bucket.tolerance = v }), knob('ink', 20, 160, state.bucket.ink, v => { state.bucket.ink = v; inks.clear() }), knob('edge', 0, 10, state.bucket.claim, v => { state.bucket.claim = v }))
  if (state.tool === 'wand') bar.append(knob('off plate by', 2, 60, state.wand, v => { state.wand = v; if (views.diff) { overlayStale = true; schedule() } }))
  bar.append(sep(), button('Protect', 'Q', state.protect, () => { state.protect = !state.protect; refresh() }))
  bar.append(sep())
  for (const [v, label, key] of [['tint', 'Tint', 'T'], ['outline', 'Outline', 'O'], ['solo', 'Solo', 'S'], ['diff', 'Off plate', 'D'], ['changes', 'Changed', 'C'], ['onion', 'Onion', 'N'], ['smooth', 'Smooth', 'M'], ['world', 'Hold scene', 'G']] as const)
    bar.append(button(label, key, views[v], () => window.dispatchEvent(new KeyboardEvent('keydown', { key: key.toLowerCase() }))))
  bar.append(sep(), button('Take', 'H', false, () => take(false)), button('Carry', 'J', false, () => carry()), button('Start from earlier', 'I', false, () => importEarlier(false)), button('Spread', 'A', false, () => spread()), button('Start from the proposal', 'P', false, () => startFromProposal(false)), button('Clear layer', 'Del', false, () => clearFrame(false)))
}
function buildLayers() {
  const box = $('layers'); box.replaceChildren()
  const c = counts.get(state.frame)
  const rows = [...shot.layers, { id: SCENERY, name: 'scenery (erase)', color: '#808080', key: '0' }]
  for (const l of rows) {
    const row = document.createElement('div'); row.className = `layer${state.layer === l.id ? ' current' : ''}${hidden.has(l.id) ? ' hidden' : ''}`
    row.innerHTML = `<span class="swatch" style="background:${l.color}"></span><span class="name">${l.name}</span><span class="count">${l.id > SCENERY ? (c?.get(l.id) ?? 0) : ''}</span>${l.id > SCENERY ? '<span class="eye" title="hide">&#9673;</span>' : ''}<kbd>${l.key}</kbd>`
    row.onclick = e => {
      if ((e.target as HTMLElement).classList.contains('eye')) { if (hidden.has(l.id)) hidden.delete(l.id); else hidden.add(l.id) }
      else state.layer = l.id
      refresh()
    }
    box.append(row)
  }
}

// ---- timeline: a column per frame, a row per layer, filled where the frame has that layer
const timeline = $<HTMLCanvasElement>('timeline'), tctx = timeline.getContext('2d')!
function drawTimeline() {
  const dpr = devicePixelRatio, w = timeline.clientWidth, h = timeline.clientHeight
  if (timeline.width !== Math.round(w * dpr) || timeline.height !== Math.round(h * dpr)) { timeline.width = Math.round(w * dpr); timeline.height = Math.round(h * dpr) }
  tctx.setTransform(dpr, 0, 0, dpr, 0, 0); tctx.clearRect(0, 0, w, h)
  const cw = w / count, top = 16, rowH = (h - top - 4) / shot.layers.length
  tctx.font = '10px system-ui'; tctx.fillStyle = '#9a9ca3'
  for (let t = 0; t < count; t++) {
    const x = t * cw
    if (t % 10 === 0) tctx.fillText(String(t), x + 1, 10)
    if (keyframes.has(t)) { tctx.fillStyle = '#7aa7ff'; tctx.fillRect(x, 12, Math.max(1, cw - 1), 2) }
    if (dirty.has(t)) { tctx.fillStyle = '#ffb14d'; tctx.fillRect(x, 14, Math.max(1, cw - 1), 2) } else if (saved.has(t)) { tctx.fillStyle = '#3ddc84'; tctx.fillRect(x, 14, Math.max(1, cw - 1), 2) }
    tctx.fillStyle = '#9a9ca3'
    const c = counts.get(t)
    shot.layers.forEach((l, i) => {
      const y = top + i * rowH
      tctx.fillStyle = c?.get(l.id) ? l.color : '#26282e'
      tctx.fillRect(x + .5, y + 1, Math.max(1, cw - 1), rowH - 2)
    })
    tctx.fillStyle = '#9a9ca3'
  }
  tctx.strokeStyle = '#fff'; tctx.lineWidth = 1.5; tctx.strokeRect(state.frame * cw + .5, top - 1, Math.max(2, cw - 1), h - top - 2)
}
timeline.addEventListener('pointerdown', e => { const r = timeline.getBoundingClientRect(); goto(Math.floor((e.clientX - r.left) / (r.width / count))) })

// ---- status and messages
function status() {
  const t = state.frame, l = labels.get(t), at = mouse.inside && mouse.x >= 0 && mouse.y >= 0 && mouse.x < width && mouse.y < height ? mouse : undefined
  const here = at && l ? name(l[at.y * width + at.x] || SCENERY) : ''
  const o = shot.offsets[t]
  $('status').textContent = `frame ${t} / ${count - 1}   ${name(state.layer)}   ${state.tool}${state.tool === 'brush' ? ` ${state.brush}` : ''}   zoom ${state.zoom.toFixed(2)}${at ? `   x ${at.x} y ${at.y}  world ${at.x + o.x}, ${at.y + o.y}  ${here}` : ''}   ${dirty.size ? 'saving' : 'saved'}${state.protect ? '   protect' : ''}`
}
let toastTimer = 0
function toast(text: string) { const el = $('toast'); el.textContent = text; el.style.opacity = '1'; clearTimeout(toastTimer); toastTimer = window.setTimeout(() => { el.style.opacity = '0' }, 2600) }

// For scripted checks of the tool (labeler/README.md): the live state, read only by convention.
Object.assign(window, { labeller: { state, views, labels, counts, dirty, goto, fit, origin, shot } })
refresh()
await goto(Math.min(...(shot.saved.length ? shot.saved : [12])), false)
fit()
