// A graphic that keeps its place on the screen while the picture behind it moves: letterbox bars, captions, credits,
// lyrics. A pan that carries the whole picture would shake it. A look compares two frames between which the camera has come
// some way. markGraphic goes over each look twice, once with either frame as its own, and marks the pixels on an edge that
// both show in place, also while it fades, and that the camera's step explains worse. A pixel's word in `list` has a bit for each look.
// countGraphic counts the pixels marked at three looks in a row, or at two that `lasting` allows (src/gate/order.ts): a drawing
// that moves or is redrawn is marked somewhere else at the next one. Compiled after evidence.wgsl.

// Marked pixels that a block of 16 x 16 may hold as noise. A bar's edge along the block's side marks 16 (a 4:3 picture's side
// bars are 240 px wide), and a few of those can be missing.
const SPECKS: u32 = 13u;

fn light(d: vec3f) -> f32 { return padd(padd(d.r, d.b, u.zero), padd(d.g, d.g, u.zero), u.zero); }
// How the light, R + 2 G + B, changes over two pixels to the right and two down.
fn slopeA(x: i32, y: i32) -> vec2f {
  return vec2f(light(pin3(texA(x + 1, y) - texA(x - 1, y), u.zero)), light(pin3(texA(x, y + 1) - texA(x, y - 1), u.zero)));
}
fn slopeC(x: i32, y: i32) -> vec2f {
  return vec2f(light(pin3(texC(x + 1, y) - texC(x - 1, y), u.zero)), light(pin3(texC(x, y + 1) - texC(x, y - 1), u.zero)));
}
fn product(a: vec2f, b: vec2f) -> f32 { return padd(pmul(a.x, b.x, u.zero), pmul(a.y, b.y, u.zero), u.zero); }

@compute @workgroup_size(16, 16)
fn markGraphic(@builtin(global_invocation_id) g: vec3u) {
  let row = g.y + u.y0;
  if (g.x >= W || row >= H || g.y >= u.rows) { return; }
  let x = i32(g.x);
  let y = i32(row);
  let a = slopeA(x, y);
  let b = slopeC(x, y);
  let least = pmul(4.0, u.off, u.zero);
  if (min(product(a, a), product(b, b)) <= pmul(least, least, u.zero)) { return; }
  // A text that fades keeps the direction of its edges, here within 18 degrees (a tangent of 1 / 3).
  if (pmul(3.0, abs(product(a, vec2f(-b.y, b.x))), u.zero) > product(a, b)) { return; }
  let own = texA(x, y);
  let there = placeOf(u.back, x, y, 0, 0);
  let apart = amax3(abs(pin3(own - texC(x, y), u.zero)));
  if (there.inside && padd(rough(there, own), -apart, u.zero) > u.off) { list[row * W + g.x] |= 1u << u.slot; }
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
