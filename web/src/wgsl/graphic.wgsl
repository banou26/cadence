// A graphic that keeps its place on the screen while the picture behind it moves: letterbox bars, captions, credits,
// lyrics. A pan that carries the whole picture would shake it. markGraphic counts for every pixel the samples of the
// still track at which it belongs to one: sharp, shown in place by a neighbour, claimed by the camera's step in neither,
// and carried by a pixel or more. A drawing that moves or is redrawn is marked somewhere else at the next sample.
// countGraphic sums the pixels marked at two samples or more. Compiled after evidence.wgsl.

// Marked pixels that a block of 16 x 16 may hold as noise.
const SPECKS: u32 = 16u;

// An in-between picture lies at most 0.4 of a step from the frame it is made of, so 2.5 px a step carry a pixel by one.
fn carried(o: u32, x: i32, y: i32) -> bool {
  let z = u.zero;
  let d = displaced(o, x, y);
  return padd(pmul(d.x, d.x, z), pmul(d.y, d.y, z), z) >= 6.25;
}

// The sampled frame is bound as the neighbour, which the shared window of three pixels reads.
@compute @workgroup_size(16, 16)
fn markGraphic(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  let i = y * W + g.x;
  let p = masks[i];
  let n = masks[W * H + i];
  let still = ((p | n) & 1u) != 0u || (p & n & 16u) != 0u;
  if (!still || ((p | n) & 2u) != 0u) { return; }
  let at = vec2i(i32(g.x), i32(y));
  if (!carried(u.back, at.x, at.y) && !carried(u.front, at.x, at.y)) { return; }
  let r = joinedRange(joinedRange(twoRanges(0u, at.x, at.y - 1)[0], twoRanges(0u, at.x, at.y)[0]), twoRanges(0u, at.x, at.y + 1)[0]);
  if (amax3(pin3(r.hi - r.lo, u.zero)) > u.off) { list[i] += 1u; }
}

var<workgroup> lasting: atomic<u32>;
@compute @workgroup_size(16, 16)
fn countGraphic(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&lasting, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H && list[y * W + g.x] > 1u) { atomicAdd(&lasting, 1u); }
  workgroupBarrier();
  if (li == 0u) {
    let pixels = atomicLoad(&lasting);
    if (pixels > SPECKS) { atomicAdd(&counts[0], pixels); }
  }
}
