// A graphic that keeps its place on the screen while the picture behind it moves: letterbox bars, captions, credits,
// lyrics. A pan that carries the whole picture would shake it. A look compares two frames between which the camera has come
// some way. markGraphic goes over each look twice, once with either frame as its own, and marks the pixels on an edge that
// both show in place and that the camera's step does not explain. A pixel's word in `list` has a bit for each look.
// countGraphic counts the pixels marked at three looks in a row, or at two that `lasting` allows (src/gate/order.ts): a drawing
// that moves or is redrawn is marked somewhere else at the next one. Compiled after evidence.wgsl.

// Marked pixels that a block of 16 x 16 may hold as noise. A bar's edge along the block's side marks 16 (a 4:3 picture's side
// bars are 240 px wide), and a few of those can be missing.
const SPECKS: u32 = 13u;

// The most codes, as a part of 1, that film grain and compression change in a place where nothing moved.
const SAME: f32 = 8.0 / 255.0;

// The shared window of three pixels reads the other frame, where the edge is as sharp if it stands.
@compute @workgroup_size(16, 16)
fn markGraphic(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  let at = vec2i(i32(g.x), i32(y));
  let own = texA(at.x, at.y);
  if (amax3(abs(pin3(own - texC(at.x, at.y), u.zero))) > SAME) { return; }
  let r = joinedRange(joinedRange(twoRanges(0u, at.x, at.y - 1)[0], twoRanges(0u, at.x, at.y)[0]), twoRanges(0u, at.x, at.y + 1)[0]);
  if (amax3(pin3(r.hi - r.lo, u.zero)) <= u.off) { return; }
  let there = placeOf(u.back, at.x, at.y, 0, 0);
  if (there.inside && rough(there, own) > u.off) { list[y * W + g.x] |= 1u << u.slot; }
}

// The graphic's pixels, then a bit for each block that holds some. `at` has the pairs of looks that do, 0 for a single look.
var<workgroup> found: atomic<u32>;
@compute @workgroup_size(16, 16)
fn countGraphic(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H) {
    let word = list[y * W + g.x];
    let two = word & (word >> 1u);
    if (select(two & (u.at | (two >> 1u)), word, u.at == 0u) != 0u) { atomicAdd(&found, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let pixels = atomicLoad(&found);
    if (pixels > SPECKS) {
      let block = y / 16u * (W / 16u) + g.x / 16u;
      atomicAdd(&counts[0], pixels);
      atomicOr(&counts[1u + (block >> 5u)], 1u << (block & 31u));
    }
  }
}
