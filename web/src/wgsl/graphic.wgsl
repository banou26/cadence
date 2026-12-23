// A graphic that keeps its place on the screen while the picture behind it moves: letterbox bars, captions, credits,
// lyrics. A pan that carries the whole picture would shake it. At a sample of the still track markGraphic marks the
// pixels that belong to one: sharp, shown in place by a neighbour, and claimed by the camera's step in neither. A drawing
// that moves or is redrawn is marked somewhere else at the next sample. A pixel's word in `list` holds what its marks count
// for in the low byte (by how far the camera carries it), and above it how many there were. countGraphic sums the pixels
// marked often enough. Compiled after evidence.wgsl.

// Marked pixels that a block of 16 x 16 may hold as noise. A bar's edge along the block's side marks 16 (a 4:3 picture's side
// bars are 240 px wide), and a few of those can be missing.
const SPECKS: u32 = 13u;

// What a sample counts for. An in-between picture lies at most 0.4 of a step from the frame it is made of, so a step of
// 1.25 px carries the pixel by a half, which counts once, and one of 2.5 px by a whole pixel, which counts twice. With
// `at` set the sample lies close to the last one and counts only from 7.5 px, a carry of 3.
fn carry(o: u32, x: i32, y: i32) -> u32 {
  let z = u.zero;
  let d = displaced(o, x, y);
  let far = padd(pmul(d.x, d.x, z), pmul(d.y, d.y, z), z);
  if (u.at != 0u) { return select(0u, 2u, far >= 56.25); }
  return select(select(0u, 1u, far >= 1.5625), 2u, far >= 6.25);
}

// The sampled frame is bound as the neighbour, which the shared window of three pixels reads.
@compute @workgroup_size(16, 16)
fn markGraphic(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  let i = y * W + g.x;
  // What either neighbour says: 1 it shows the pixel in place, 2 the camera's step explains it there.
  if (((masks[i] | masks[W * H + i]) & 3u) != 1u) { return; }
  let at = vec2i(i32(g.x), i32(y));
  let far = max(carry(u.back, at.x, at.y), carry(u.front, at.x, at.y));
  let r = joinedRange(joinedRange(twoRanges(0u, at.x, at.y - 1)[0], twoRanges(0u, at.x, at.y)[0]), twoRanges(0u, at.x, at.y + 1)[0]);
  if (amax3(pin3(r.hi - r.lo, u.zero)) > u.off) { list[i] += far + 256u; }
}

// The graphic's pixels, those of them with `marked` marks or more, then a bit for each block to keep in place. That takes in
// the pixels with as many marks that the camera hardly carries: a zoom moves one side of a text less than the other.
var<workgroup> found: atomic<u32>;
var<workgroup> lasting: atomic<u32>;
var<workgroup> still: atomic<u32>;
@compute @workgroup_size(16, 16)
fn countGraphic(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    atomicStore(&found, 0u);
    atomicStore(&lasting, 0u);
    atomicStore(&still, 0u);
  }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H) {
    let word = list[y * W + g.x];
    let carried = (word & 255u) >= u.at;
    let often = (word >> 8u) >= u.p0;
    if (carried) { atomicAdd(&found, 1u); }
    if (carried && often) { atomicAdd(&lasting, 1u); }
    if (carried || often) { atomicAdd(&still, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let pixels = atomicLoad(&found);
    if (pixels > SPECKS) {
      atomicAdd(&counts[0], pixels);
      atomicAdd(&counts[1], atomicLoad(&lasting));
    }
    let block = y / 16u * (W / 16u) + g.x / 16u;
    if (atomicLoad(&still) > SPECKS) { atomicOr(&counts[2u + (block >> 5u)], 1u << (block & 31u)); }
  }
}
