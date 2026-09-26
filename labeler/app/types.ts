/**
 * The labeller's shared shapes. Label maps are one byte a pixel in FRAME coordinates, row after row: 0 unlabelled
 * (saved as scenery), 1 scenery, then the layers by id (2 woman, 3 girl, 4 green, 5 red, 6 armored, 7 hood on
 * market-pan), the format tests/reference/sheet.ts and tests/reference/score.ts read.
 */
export type LayerDef = { id: number; name: string; color: string; key: string }

/** What /api/shot answers. `offsets[t]` maps frame t's pixel (x, y) to the world point (x + offsets[t].x, y + offsets[t].y). */
export type Shot = {
  shot: string
  count: number
  width: number
  height: number
  atlas: { x: number; y: number; width: number; height: number }
  offsets: { x: number; y: number }[]
  positions: { dx: number; dy: number }[]
  layers: LayerDef[]
  /** Frames with hand labels on disk. */
  saved: number[]
  /** Frames with the earlier reference labels, importable as a start. */
  keyframes: number[]
  plate: boolean
  changes: boolean
}

/** A frame's pixels as the browser holds them: RGBA, straight from the served PNG. */
export type FramePixels = { width: number; height: number; rgba: Uint8ClampedArray }

/** An edit: which pixels changed and what they held before, for undo. */
export type Patch = { indices: Int32Array; before: Uint8Array; after: Uint8Array }

/** The bucket's knobs (labeler/app/bucket.ts). */
export type BucketOptions = {
  /** Largest color distance (max over R, G, B) from the clicked pixel a filled pixel may have (18). */
  tolerance: number
  /** Luma under which a pixel counts as ink, a wall the fill does not cross but claims when it borders the fill (80). */
  ink: number
  /** How many pixels of outline (the anti-aliased ramp, then the ink line) next to the fill it claims (5). */
  claim: number
}

/** The world as the plate knows it (/api/plate.png): RGBA over the atlas, alpha 0 where unknown. */
export type Plate = { width: number; height: number; rgba: Uint8ClampedArray }

/** Views the canvas draws; each a toggle. */
export type Views = {
  /** Labels as tinted fills. */
  tint: boolean
  /** Labels as their borders only. */
  outline: boolean
  /** Only the current layer, cut out over a checkerboard. */
  solo: boolean
  /** Pixels off the reference plate, where the plate knows the scenery. */
  diff: boolean
  /** The previous frame faintly over this one. */
  onion: boolean
  /** Points that changed since the previous frame (a new drawing or a passing one). */
  changes: boolean
  /** Place frames in the world, so what holds still in the scene holds still on screen. */
  world: boolean
  /**
   * Draw the frame interpolated rather than as pixel squares. Each frame sits in the world to the sub-pixel, so its
   * squares are offset from the last frame's by the fraction of a pixel the camera moved; smoothed, still scenery looks
   * wholly still. The labels stay on the frame's own pixels either way.
   */
  smooth: boolean
}
