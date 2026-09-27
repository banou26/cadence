// Framed background taken out of an animated mask by alpha, not by colour. A trimap matting network (ViTMatte, run by
// tests/reference/matting/matte.py) gives every pixel of a crop round the figures an alpha, with the mask's rim and the
// holes a second segmenter (ToonOut) opens inside the mask left unknown. This module holds the rule that turns that
// alpha into freed pixels: a pixel leaves the mask only when it is mostly background, a hole vote backs it, it lies well
// inside the silhouette and it sits between two parts of the drawing (the gap between boots, between a leg and a
// sword). Only a pixel under a quarter drawing can leave, so the ramp of a rim over that stays; by ViTMatte's own alpha
// about half the pixels market-pan's candidate freed are partial (0.05 to 0.25), so the threshold, not the network, draws
// that line. The market-pan driver is tests/reference/matting/free.ts.

/**
 * The rule's knobs. `alpha` (0..255): a pixel is background under it. `draw` (0..255): a pixel is drawing at or over
 * it. `evidence` bits select which hole votes back a free (1 colour, 2 segmenter, 4 ToonOut, 8 plate, as matte.py
 * writes them) and `grow` (px) spreads them. `core` (px): a freed pixel lies deeper than this inside the mask with its
 * holes filled, so a silhouette's own rim is never cut, while the rim of a hole an earlier step freed may be. `between`
 * (px): a freed pixel needs drawing on both sides within this reach along its row or its column.
 */
export type MattingOptions = { alpha: number; draw: number; evidence: number; grow: number; core: number; between: number }

/**
 * The defaults, tuned on market-pan's key frames 24, 48, 72 and 96 only. `alpha` was swept there over 0.05 to 0.5 of
 * full drawing (13 to 128) before 0.25 (64) was chosen, the value that keeps a pixel over a quarter drawing with the
 * drawing (at 0.5 the framed shares fall further but ramp pixels of the drawing go); `between` 20 was picked over 15 and 30.
 */
export const mattingDefaults: MattingOptions = { alpha: 64, draw: 128, evidence: 4, grow: 2, core: 3, between: 20 }

/** `mask` grown by a (2r + 1) square. */
export const dilateSquare = (mask: Uint8Array, width: number, height: number, r: number): Uint8Array => {
  if (r <= 0) return mask.slice()
  const rows = new Uint8Array(mask.length), out = new Uint8Array(mask.length)
  for (let y = 0; y < height; y++) {
    let last = -1e9
    for (let x = 0; x < width; x++) { if (mask[y * width + x]) last = x; if (x - last <= r) rows[y * width + x] = 1 }
    last = 1e9
    for (let x = width - 1; x >= 0; x--) { if (mask[y * width + x]) last = x; if (last - x <= r) rows[y * width + x] = 1 }
  }
  for (let x = 0; x < width; x++) {
    let last = -1e9
    for (let y = 0; y < height; y++) { if (rows[y * width + x]) last = y; if (y - last <= r) out[y * width + x] = 1 }
    last = 1e9
    for (let y = height - 1; y >= 0; y--) { if (rows[y * width + x]) last = y; if (last - y <= r) out[y * width + x] = 1 }
  }
  return out
}

/** `mask` eroded by a (2r + 1) square, the image's outside counted as empty. */
export const erodeSquare = (mask: Uint8Array, width: number, height: number, r: number): Uint8Array => {
  if (r <= 0) return mask.slice()
  const inverse = new Uint8Array((width + 2 * r) * (height + 2 * r)).fill(1), w = width + 2 * r, h = height + 2 * r
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) inverse[(y + r) * w + x + r] = mask[y * width + x] ? 0 : 1
  const grown = dilateSquare(inverse, w, h, r), out = new Uint8Array(mask.length)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) out[y * width + x] = grown[(y + r) * w + x + r] ? 0 : 1
  return out
}

/** `mask` with its holes filled: every empty pixel that no 4-connected path of empty pixels joins to the image's border. */
export const fillHoles = (mask: Uint8Array, width: number, height: number): Uint8Array => {
  const out = Uint8Array.from(mask, v => Number(v !== 0) * 2), stack: number[] = []
  const seed = (p: number) => { if (out[p] === 0) { out[p] = 1; stack.push(p) } }
  for (let x = 0; x < width; x++) { seed(x); seed((height - 1) * width + x) }
  for (let y = 0; y < height; y++) { seed(y * width); seed(y * width + width - 1) }
  while (stack.length) {
    const p = stack.pop()!, x = p % width, y = (p - x) / width
    if (x > 0) seed(p - 1)
    if (x < width - 1) seed(p + 1)
    if (y > 0) seed(p - width)
    if (y < height - 1) seed(p + width)
  }
  return Uint8Array.from(out, v => Number(v !== 1))
}

/**
 * Where a pixel has a pixel of `drawing` within `reach` px on both sides along its row, or on both sides along its
 * column, and is not drawing itself: the pixels a gap between two parts of a drawing holds.
 */
export const betweenParts = (drawing: Uint8Array, width: number, height: number, reach: number): Uint8Array => {
  const out = new Uint8Array(drawing.length)
  const scan = (count: number, length: number, at: (line: number, i: number) => number) => {
    const before = new Int32Array(length)
    for (let line = 0; line < count; line++) {
      let last = -1e9
      for (let i = 0; i < length; i++) { if (drawing[at(line, i)]) last = i; before[i] = last }
      let next = 1e9
      for (let i = length - 1; i >= 0; i--) {
        const p = at(line, i)
        if (drawing[p]) { next = i; continue }
        if (i - before[i] <= reach && next - i <= reach) out[p] = 1
      }
    }
  }
  scan(height, width, (y, x) => y * width + x)
  scan(width, height, (x, y) => y * width + x)
  return out
}

/**
 * `mask` without the framed background its matted alpha finds, and how many pixels that freed. `alpha` is one byte a
 * pixel (255 drawing, 0 background) in the mask's frame, `evidence` the hole votes as bits. A mask pixel leaves when its
 * alpha is under `options.alpha`, a selected vote within `options.grow` px backs it, it lies deeper than `options.core`
 * inside the hole-filled mask, and drawing (mask pixels of alpha at least `options.draw`) lies within
 * `options.between` px on both sides of it along its row or its column. Everything else stays, the rim ramp included,
 * and no pixel is ever added.
 */
export const freeMatted = (mask: Uint8Array, alpha: Uint8Array, evidence: Uint8Array, width: number, height: number, options: MattingOptions = mattingDefaults): { mask: Uint8Array; freed: number } => {
  const voted = dilateSquare(Uint8Array.from(evidence, v => Number((v & options.evidence) !== 0)), width, height, options.grow)
  const inner = erodeSquare(fillHoles(mask, width, height), width, height, options.core)
  const drawing = Uint8Array.from(mask, (v, p) => Number(v !== 0 && alpha[p] >= options.draw))
  const gap = betweenParts(drawing, width, height, options.between), out = mask.slice()
  let freed = 0
  for (let p = 0; p < mask.length; p++) if (mask[p] && inner[p] && voted[p] && alpha[p] < options.alpha && gap[p]) { out[p] = 0; freed++ }
  return { mask: out, freed }
}

/**
 * The fill rule's knobs, the step after `freeMatted` that gives back pixels of a drawing's fill. A fill is one paint
 * bounded by ink (a region of src/pixel-lineart.ts lineRegions), so the matting's pixels in it are taken whole: they go
 * back to the mask when the fill's world says drawing (at least `protectKnown` of its mask pixels have a world plate
 * and over `drawnShare` of those differ from it by over `mismatch` codes, greatest channel), or when the matting freed
 * under `wholeShare` of the fill's mask pixels (it cut through one paint, as it did through the armored man's pale
 * arm armour on market-pan, 85 to 97, which ToonOut and ViTMatte read as the wagon canvas behind it). A freed pixel on
 * ink or outside every region goes back when its own world plate differs by over `mismatch`. `match` (codes) only
 * counts the fill's pixels that show their plate, for the record: a match is no evidence of background here, since the
 * matting's gaps are the points the plate knows least.
 */
export type FillOptions = { protectKnown: number; drawnShare: number; match: number; mismatch: number; wholeShare: number }

/** The fill rule's defaults: the world test's are those of src/pixel-lineart.ts (3, 0.5, 10, 20). */
export const fillDefaults: FillOptions = { protectKnown: 3, drawnShare: 0.5, match: 10, mismatch: 20, wholeShare: 0.5 }

/**
 * What one fill holds, counted over its pixels in the mask: `inside` all of them, `freed` those the matting freed,
 * `known` those with a world plate, `match` and `mismatch` those of the known within the fill rule's `match` of it and
 * over its `mismatch`; `scenic` the freed ones that show a colour the scenery shows nearby.
 */
export type FillEvidence = { inside: number; freed: number; known: number; match: number; mismatch: number; scenic: number }

/** Greatest channel difference between pixel `p` of an RGBA frame and three plate floats, NaN where the plate is unknown. */
const offPlate = (rgba: Uint8Array, p: number, plate: Float32Array) =>
  Math.max(Math.abs(rgba[p * 4] - plate[p * 3]), Math.abs(rgba[p * 4 + 1] - plate[p * 3 + 1]), Math.abs(rgba[p * 4 + 2] - plate[p * 3 + 2]))

/**
 * Each fill's evidence (index 0 unused). `labels` 1..`count` are the fills (0 on ink), `freedMask` the mask after
 * `freeMatted`, `plate` three floats a pixel (NaN where the world gives none).
 */
export const fillEvidence = (labels: Int32Array, count: number, mask: Uint8Array, freedMask: Uint8Array, rgba: Uint8Array, plate: Float32Array, scenic: Uint8Array, options: FillOptions = fillDefaults): FillEvidence[] => {
  const out = Array.from({ length: count + 1 }, () => ({ inside: 0, freed: 0, known: 0, match: 0, mismatch: 0, scenic: 0 }))
  for (let p = 0; p < labels.length; p++) {
    const l = labels[p]
    if (!l || !mask[p]) continue
    const e = out[l]
    e.inside++
    if (!freedMask[p]) { e.freed++; if (scenic[p]) e.scenic++ }
    if (Number.isNaN(plate[p * 3])) continue
    e.known++
    const d = offPlate(rgba, p, plate)
    if (d <= options.match) e.match++
    else if (d > options.mismatch) e.mismatch++
  }
  return out
}

/** Whether a fill with this evidence is a drawing whose matted pixels go back (see `FillOptions`). */
export const drawnFill = (e: FillEvidence, options: FillOptions = fillDefaults): boolean =>
  (e.known >= options.protectKnown && e.mismatch > options.drawnShare * e.known) || e.freed < options.wholeShare * e.inside

/**
 * `freedMask` with the pixels of drawn fills given back to `mask` (see `FillOptions`), and how many. Only pixels
 * `freeMatted` freed can come back, so the result lies between the two masks.
 */
export const keepFills = (mask: Uint8Array, freedMask: Uint8Array, labels: Int32Array, evidence: FillEvidence[], rgba: Uint8Array, plate: Float32Array, options: FillOptions = fillDefaults): { mask: Uint8Array; restored: number } => {
  const drawn = evidence.map(e => drawnFill(e, options)), out = freedMask.slice()
  let restored = 0
  for (let p = 0; p < mask.length; p++) {
    if (!mask[p] || freedMask[p]) continue
    const l = labels[p]
    const back = l ? drawn[l] : !Number.isNaN(plate[p * 3]) && offPlate(rgba, p, plate) > options.mismatch
    if (back) { out[p] = 1; restored++ }
  }
  return { mask: out, restored }
}
