// Scenery a figure frames, taken back out of an animated mask: the snow between a woman's leg and her sword, the ground
// between a girl's boots. Object priors bridge such gaps, so a mask built from them holds scenery that a layer would
// drag along with the figure. A gap is found by what it shows, the scenery's own colour, and freed by the character
// segmenter's own vote on it, which sees a gap it cannot resolve at the tracker's scale. The market-pan driver is
// tests/reference/ensemble-layer.ts (FRAMED=1).
import { componentLabels, erode, outsideRings, paletteDefaults, sceneryColoured, type PaletteOptions } from './pixel-ensemble.ts'

/**
 * The framed step's knobs. The palette test (`sceneryColoured`) decides which mask pixels show the scenery's colour.
 * `plateTolerance` (codes, greatest channel) is how close a pixel must be to its own world point's plate, where that is
 * known, to count as showing it too; a component of such pixels is freed when the segmenter saw at least `minSeen` of
 * its pixels and their mean vote is under `vote`. A component of pixels that each show their own world point's plate is
 * freed under `plateVote` instead: the same point shown with that colour where both priors call it plate is stronger
 * evidence than a colour seen nearby, so the segmenter only has to fall short of calling it a character. `open` (px) is
 * the opening the scenery pixels get first: a strip thinner than 2 * open + 1 px stays with the drawing, since frames
 * are soft (market-pan's lines are 2 to 3 px and blurred) and a gap that thin shows no pure scenery, only a ramp.
 */
export type FramedOptions = { palette: PaletteOptions; plateTolerance: number; vote: number; plateVote: number; minSeen: number; open: number }

/**
 * The framed step's defaults (market-pan's tuning frames 24, 48, 72 and 96). The votes are 0.2: at 0.3 the step freed
 * the armored man's grey shoulder plate on frames 65 to 73 (its mean vote 0.24 to 0.29), a drawing sent to the plate,
 * while 0.2 frees the same framed background and only about 100 more scenery pixels stay animated.
 */
export const framedDefaults: FramedOptions = { palette: paletteDefaults, plateTolerance: 8, vote: 0.2, plateVote: 0.2, minSeen: 8, open: 1 }

/**
 * `mask` without the scenery it holds, and how many pixels that freed. A mask pixel shows scenery when its colour is one
 * the frame shows as scenery round it (`sceneryColoured`) or, where `plate` knows it (three floats a pixel, NaN where
 * unknown: the colour this pixel's world point shows on the frames both priors call it plate), within `plateTolerance`
 * of its own plate. Such pixels group into 8-connected pieces; a piece is scenery, and leaves the mask, when the
 * segmenter's mean vote over the pixels it saw (`vote`, 0..1 a pixel, NaN where unseen) is under `options.vote`. A piece
 * the segmenter saw under `minSeen` pixels of stays: no vote is no evidence. Anti-aliased rims stay by construction: a
 * blend of a drawing and the scenery is not the scenery's colour, so the ramp at a gap's rim remains with the drawing.
 * A drawing's own fill of a scenery-like colour stays too, as long as the segmenter calls it a character.
 */
export const freeFramed = (mask: Uint8Array, rgba: Uint8Array, width: number, height: number, vote: Float32Array, options: FramedOptions = framedDefaults, plate?: Float32Array): { mask: Uint8Array; freed: number } => {
  const scenic = sceneryColoured(mask, rgba, width, height, options.palette), own = new Uint8Array(mask.length)
  if (plate) for (let p = 0; p < mask.length; p++) {
    if (!mask[p] || Number.isNaN(plate[p * 3])) continue
    const d = Math.max(Math.abs(rgba[p * 4] - plate[p * 3]), Math.abs(rgba[p * 4 + 1] - plate[p * 3 + 1]), Math.abs(rgba[p * 4 + 2] - plate[p * 3 + 2]))
    if (d <= options.plateTolerance) { scenic[p] = 1; own[p] = 1 }
  }
  const out = mask.slice()
  let freed = 0
  if (options.open > 0) for (const pixels of [scenic, own]) {
    const core = outsideRings(erode(pixels, width, height, options.open), width, height, options.open)
    for (let p = 0; p < pixels.length; p++) if (core[p] > options.open) pixels[p] = 0
  }
  // Pieces of the scenery's colour under `vote`, then pieces of each pixel's own plate under `plateVote`.
  for (const [pixels, limit] of [[scenic, options.vote], [own, options.plateVote]] as const) {
    const { labels, areas } = componentLabels(pixels, width, height), sum = new Float64Array(areas.length), seen = new Float64Array(areas.length)
    for (let p = 0; p < mask.length; p++) {
      const l = labels[p]
      if (!l || Number.isNaN(vote[p])) continue
      sum[l] += vote[p]; seen[l]++
    }
    const free = Uint8Array.from(areas, (_, l) => Number(l > 0 && seen[l] >= options.minSeen && sum[l] / seen[l] < limit))
    for (let p = 0; p < mask.length; p++) if (out[p] && free[labels[p]]) { out[p] = 0; freed++ }
  }
  return { mask: out, freed }
}
