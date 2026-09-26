/**
 * Moving labels between frames through the world: a drawing that holds still in the scene sits at the same world
 * points on every frame of its hold, so frame t's pixel (x, y) is frame s's (x + ox[t] - ox[s], y + oy[t] - oy[s]): a
 * copy into frame `to` reads `from` at (x + to.x - from.x, y + to.y - from.y).
 */
export type Offset = { x: number; y: number }

/**
 * Copy `layer`'s pixels from one frame's labels into another's through the world. With `protect`, only pixels that
 * are scenery (0 or 1) or already `layer` take it. Returns the changed indices of `to` and what they held.
 */
export function copyLayer(from: Uint8Array, fromOffset: Offset, to: Uint8Array, toOffset: Offset, width: number, height: number, layer: number, protect: boolean) {
  const dx = toOffset.x - fromOffset.x, dy = toOffset.y - fromOffset.y, indices: number[] = [], before: number[] = []
  for (let y = 0; y < height; y++) {
    const sy = y + dy
    if (sy < 0 || sy >= height) continue
    for (let x = 0; x < width; x++) {
      const sx = x + dx
      if (sx < 0 || sx >= width || from[sy * width + sx] !== layer) continue
      const p = y * width + x, l = to[p]
      if (l === layer || (protect && l > 1)) continue
      indices.push(p); before.push(l)
    }
  }
  return { indices: Int32Array.from(indices), before: Uint8Array.from(before) }
}

/**
 * How much of a drawing changed between two consecutive frames: of `layer`'s pixels on frame t (eroded by one, so a
 * neighbour's moving edge does not count), how many world points the change map marks for the pair (t - 1, t) or
 * (t, t + 1). `changes` is that pair's packed bits in atlas order, `atlasWidth` the atlas row length.
 */
export function changedUnder(labels: Uint8Array, offset: Offset, width: number, height: number, layer: number, changes: Uint8Array, atlasWidth: number, atlasHeight: number) {
  let inside = 0, changed = 0
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const p = y * width + x
    if (labels[p] !== layer || labels[p - 1] !== layer || labels[p + 1] !== layer || labels[p - width] !== layer || labels[p + width] !== layer) continue
    const u = x + offset.x, v = y + offset.y
    if (u < 0 || v < 0 || u >= atlasWidth || v >= atlasHeight) continue
    inside++
    const a = v * atlasWidth + u
    if ((changes[a >> 3] >> (7 - (a & 7))) & 1) changed++
  }
  return { inside, changed }
}

/**
 * Carry `layer` from frame s - 1 onto frame s where the drawing held: a pixel of s takes the layer when its world
 * point had it on s - 1 and neither it nor any point within `margin` changed densely between the two frames (the
 * change map's bits for the pair, `changes`). What a redraw changed stays for the hand, so a still body with a weapon redrawn on
 * threes keeps the body. With `protect`, only scenery pixels (0 or 1) take it. Returns the changed pixels of `to`,
 * what they held, and how many of the source's pixels were carried out of how many.
 */
export function carryUnchanged(from: Uint8Array, fromOffset: Offset, to: Uint8Array, toOffset: Offset, width: number, height: number, layer: number, protect: boolean,
  changes: Uint8Array, atlasWidth: number, atlasHeight: number, margin = 1) {
  const bit = (u: number, v: number) => { if (u < 0 || v < 0 || u >= atlasWidth || v >= atlasHeight) return 1; const a = v * atlasWidth + u; return (changes[a >> 3] >> (7 - (a & 7))) & 1 }
  // A point changed when changes are dense around it (5 or more of its 3x3): the one pixel lines the camera's
  // sub-pixel phase leaves along still edges every frame do not count, a redraw's solid patch does.
  const dense = (u: number, v: number) => { let n = 0; for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) n += bit(u + i, v + j); return n >= 5 }
  const dx = toOffset.x - fromOffset.x, dy = toOffset.y - fromOffset.y, indices: number[] = [], before: number[] = []
  let source = 0, carried = 0
  for (let y = 0; y < height; y++) {
    const sy = y + dy
    if (sy < 0 || sy >= height) continue
    for (let x = 0; x < width; x++) {
      const sx = x + dx
      if (sx < 0 || sx >= width || from[sy * width + sx] !== layer) continue
      source++
      const u = x + toOffset.x, v = y + toOffset.y
      let still = true
      for (let my = -margin; my <= margin && still; my++) for (let mx = -margin; mx <= margin; mx++) if (dense(u + mx, v + my)) { still = false; break }
      if (!still) continue
      carried++
      const p = y * width + x, l = to[p]
      if (l === layer || (protect && l > 1)) continue
      indices.push(p); before.push(l)
    }
  }
  return { indices: Int32Array.from(indices), before: Uint8Array.from(before), source, carried }
}

/**
 * Where each frame sits in the world, to the sub-pixel: frame t's pixel (x, y) shows world point
 * (x + exact[t].x, y + exact[t].y), from the solved camera's positions and the atlas origin.
 */
export function exactOffsets(positions: { dx: number; dy: number }[], atlas: { x: number; y: number }): Offset[] {
  return positions.map(p => ({ x: -p.dx - atlas.x, y: -p.dy - atlas.y }))
}

/**
 * The whole-pixel shift carrying frame `from`'s labels onto frame `to`'s grid: the exact shift between them, rounded
 * once. Rounding each frame's offset first and subtracting can be a pixel off (12.4 and 16.6 give 5, not 4), which is
 * how the first labeller jumped the scene a pixel between frames.
 */
export function shiftBetween(from: Offset, to: Offset): Offset {
  return { x: Math.round(to.x - from.x), y: Math.round(to.y - from.y) }
}

/**
 * `layer`'s pixels among `moving` (indices into `labels`) moved by (dx, dy) whole pixels on the same frame: where they
 * were becomes scenery, where they land becomes the layer. With `protect`, a pixel landing on another layer leaves that
 * layer be and is dropped; `dropped` counts them. Returns a new label map, `labels` untouched.
 */
export function moveLabels(labels: Uint8Array, width: number, height: number, moving: Int32Array, dx: number, dy: number, layer: number, protect: boolean) {
  const out = labels.slice(), taken: number[] = []
  for (const p of moving) if (labels[p] === layer) { out[p] = 1; taken.push(p) }
  let dropped = 0
  for (const p of taken) {
    const x = p % width + dx, y = Math.floor(p / width) + dy
    if (x < 0 || y < 0 || x >= width || y >= height) { dropped++; continue }
    const q = y * width + x
    if (protect && out[q] > 1 && out[q] !== layer) { dropped++; continue }
    out[q] = layer
  }
  return { labels: out, dropped }
}
