import type { Track } from '../../src/record/track.ts'

// (slice 6, step 5) The made-up case of stuck and torn on the card: no golden attempt of the 283 has a torn pixel, so
// torn's rule is held on this one, whose answer is stated by hand here and made again by tests/gate/follows-model.ts.
//
// Three frames of 1,920 x 1,080, 0 everywhere but (all three channels alike, codes 0 or 65535):
// - rows 500 to 529: frame 1 is 1 at columns 957, 958, 960 and 971, 972, 974, and the pattern moves 6 px right a frame
//   (frame k is frame 1 moved by 6 (k - 1)): one track, the lead, M(k) = translation(6 k, 0);
// - rows 533 to 537, columns 975 to 979: 1 in every frame, held still while the track moves.
// The outputs at t = 0.4 and 1.4 read frame n = 0 and 1 moved by -2.4 px: Lanczos at a fraction of 0.6 over a 1 at
// x - 3, x - 2 and x puts output pixel x at about 1.29, which render.at clamps to 1, frame n's own pixel there (within
// tau of it, `held`), though the track moves it 2.4 px (REACH 2) and changes it by about 0.29 (over NEAR and 2 tau).
// So x = 960 and 974 in frame 1 (954 and 968 in frame 0) are held in place though they move: the pixels stuck and torn
// count, a column each. In frame 1 both neighbours prove they follow the track (strict, so stuck); in frame 0, the
// shot's first, only frame 1 can, so there is no strict pixel and nothing stuck (ev:347), but lone ones. The block
// below holds still while its neighbours under the track read other paint (held): ALONE's 13 x 13 dilation of it takes
// the lone pixels of the column beside it off in the rows within 6 of its held rows.
//
// The answer by hand: at t = 1.4 stuck at columns 960 and 974 of rows 500 to 529 (60 pixels; the most in a 15 x 15
// window 30, both columns 14 apart over 15 rows); torn the same less column 974's rows 527 to 529, within 6 rows of
// the block's top row 533, held where frame 2 under the track reads below the block's right end (57; window 30). At
// t = 0.4 nothing stuck; torn at columns 954 of rows 500 to 529 and 968 of rows 500 to 527 (58; window 30): there the
// held pixels nearest column 968 are 970 to 972 of rows 534 to 536 (0 where frame 1 under the track reads the block),
// which take off rows 528 and 529.

export const MADE_UP = { count: 3, tau: 0.02, instants: [0.4, 1.4], speed: 6 }
const ONES = new Set([957, 958, 960, 971, 972, 974])

/** Frame k's value at (x, y): 0 or 1. */
export const madeUpAt = (k: number, x: number, y: number) =>
  (y >= 533 && y < 538 && x >= 975 && x < 980) || (y >= 500 && y < 530 && ONES.has(x + 6 * (1 - k))) ? 1 : 0

/** The lead: M(k) = translation(6 k, 0). */
export const madeUpTrack = (w: number, h: number): Track => ({
  model: 'translation', support: 0.5, size: [h, w], frames: MADE_UP.count,
  matrices: Float64Array.from({ length: 9 * MADE_UP.count }, (_, i) => {
    const k = Math.floor(i / 9), j = i % 9
    return j === 2 ? MADE_UP.speed * k : j === 0 || j === 4 || j === 8 ? 1 : 0
  }),
})

/** The answer by hand, a pixel list of each mask: columns over rows [y0, y1). */
const columns = (w: number, parts: [number, number, number][]) => parts.flatMap(([x, y0, y1]) => Array.from({ length: y1 - y0 }, (_, i) => (y0 + i) * w + x)).sort((a, b) => a - b)
export const madeUpAnswer = (w: number) => ({
  1.4: { stuck: columns(w, [[960, 500, 530], [974, 500, 530]]), torn: columns(w, [[960, 500, 530], [974, 500, 527]]), stuckMost: 30, tornMost: 30 },
  0.4: { stuck: [] as number[], torn: columns(w, [[954, 500, 530], [968, 500, 528]]), stuckMost: 0, tornMost: 30 },
})
