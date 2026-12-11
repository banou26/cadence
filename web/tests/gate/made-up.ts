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

// (the review of step 5, findings 3 and 4) The made-up case of two moving tracks at the frame's edge: what the first
// case cannot tell, the switch (gate.wgsl `judged`: a pixel made up or a ghost is judged on frame n's own pixel, ev:572),
// and torn across tracks (claimed by any track's lone pixel, then EVERY moving track must move it far, inside frame n
// and over NEAR). Three frames of codes (values 0, 0.2, 0.4, 0.6 or 1, all three channels alike):
// - the lead L (index 0, support 0.6): M(k) = translation(6 k, 0); frame 1 is 1 at columns 957, 958, 960, 971, 972, 974
//   of rows 1 to 1079 (row 0 is 0), moved 6 px right a frame;
// - track B (index 1, support 0.4): M(k) = translation(0, 6 k); frame 1's row 900 is 0.4 at column 0 and 1 at columns 1
//   to 7, moved 6 px down a frame;
// - frame 2's rows 680 to 1079 are lifted by 0.2 (to 1 at most): over OFF on 3,200 of the left ring's 8,640 pixels, so
//   frame 2 is refused for the left side and the border is left to the moved frame (render.wgsl borderA).
// The output at t = 1.4 reads frame 1 by L at x - 2.4 and by B at y - 2.4: L shows columns 3 on, B rows 3 on.
//
// The switch, by hand: at (1, 900) the border's image is the moved frame's, frame 1's edge repeated: 0.954 of column 0
// (0.4), 0.064 of column 1 and -0.015 of column 2 (1), 0.429, which no reading explains (B's of frame 1 reads 0 around
// row 897.6 and 0.064 itself, L's of frame 2 0.2, B's of frame 2 0.2 and 0.25; L's of frame 1 lies outside): made up.
// B strictly follows it (rows 894 and 906 of frames 0 and 2 hold its paint, neither holds it in place) and L does not
// (frame 2's row 900 under L's step reads 0.2), and B moves it 2.4 px and changes it by 0.94: judged on frame 1's own
// pixel (1) it is stuck; judged on the moved frame's 0.429 it would not be (0.57 over tau). (0, 900) is made up and
// stuck either way (its image 0.391 lies within tau of 0.4); (2, 900) is not made up (L's reading of frame 1 lies
// inside there, and its range holds the image, 0.324), so it is judged on that image and is not stuck.
// Torn, by hand: L's lone pixels at columns 960 and 974 (from row 1 on) are each held by the clamp at 1 though L's
// Lanczos reads 1.29 there, as in the first case, so with L alone they would be torn. B moves them along their column:
// it changes a pixel by over NEAR only near row 0's 0 (rows 1 to 4 by 0.95, 1.13, 0.38 and 0.10; row 5 by 0.042), and
// it shows rows 3 on. So torn is rows 3 and 4 of both columns, 4 pixels: rows 1 and 2 are left out for B not showing
// them, rows 5 on for B not changing them.
export const TWO = { count: 3, tau: 0.02, instants: [1.4], speed: 6, row: 900, lifted: 680 }
const ONES_TWO = new Set([957, 958, 960, 971, 972, 974])

/** Frame k's code at (x, y) (0 to 65535). */
export const twoAt = (k: number, x: number, y: number) => {
  const l = y >= 1 && ONES_TWO.has(x + TWO.speed * (1 - k)) ? 1 : 0
  const b = y === TWO.row + TWO.speed * (k - 1) && x < 8 ? (x === 0 ? 0.4 : 1) : 0
  const v = Math.max(l, b) + (k === 2 && y >= TWO.lifted ? 0.2 : 0)
  return Math.round(Math.min(1, v) * 65535)
}

/** L and B. */
export const twoTracks = (w: number, h: number): Track[] => [[TWO.speed, 0, 0.6], [0, TWO.speed, 0.4]].map(([sx, sy, support]) => ({
  model: 'translation' as const, support: support!, size: [h, w] as [number, number], frames: TWO.count,
  matrices: Float64Array.from({ length: 9 * TWO.count }, (_, i) => {
    const k = Math.floor(i / 9), j = i % 9
    return j === 2 ? sx! * k : j === 5 ? sy! * k : j === 0 || j === 4 || j === 8 ? 1 : 0
  }),
}))

/** The answer by hand at t = 1.4: the border's pixels made up and stuck, the one the switch decides, and torn. */
export const twoAnswer = (w: number) => ({
  bad: [TWO.row * w, TWO.row * w + 1], notBad: [TWO.row * w + 2],
  stuck: [TWO.row * w, TWO.row * w + 1], notStuck: [TWO.row * w + 2],
  switched: TWO.row * w + 1,
  torn: [3 * w + 960, 3 * w + 974, 4 * w + 960, 4 * w + 974],
})
