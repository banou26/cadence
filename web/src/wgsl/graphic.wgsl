// A graphic that keeps its place on the screen while the picture behind it moves: letterbox bars, captions, credits,
// lyrics. A pan that carries the whole picture would shake it. A look compares two frames between which the camera has come
// some way. markGraphic tests the shape once per look and marks the pixels on an edge that
// both show in place, also while it fades, and that the camera's step explains worse. A pixel's word in `list` has a bit for each look.
// countGraphic counts the pixels marked at three looks in a row, or at two that `lastingOf` allows (src/gate/order.ts): a drawing
// that moves or is redrawn is marked somewhere else at the next one. And it counts those that last longer (`longOf`), since a part of a
// drawing can rest for a moment. Compiled after evidence.wgsl.

// Marked pixels that a block of 16 x 16 may hold as noise. A bar's edge along the block's side marks 16 (a 4:3 picture's side
// bars are 240 px wide), and a few of those can be missing.
const SPECKS: u32 = 13u;

// The shape of the picture at a pixel, for each colour: how it changes from the left neighbour to the right one and from the upper to the
// lower, and how far the pixel lies from the mean of either two. A line of one pixel shows only in the last.
fn shapeOf(own: vec3f, left: vec3f, right: vec3f, up: vec3f, down: vec3f) -> array<vec3f, 4> {
  return array(pin3(right - left, u.zero), pin3(down - up, u.zero),
    pin3(own - pin3(0.5 * pin3(left + right, u.zero), u.zero), u.zero), pin3(own - pin3(0.5 * pin3(up + down, u.zero), u.zero), u.zero));
}
fn products(a: array<vec3f, 4>, b: array<vec3f, 4>) -> vec3f {
  var sum = vec3f(0.0);
  for (var i = 0; i < 4; i++) { sum = pin3(sum + pin3(a[i] * b[i], u.zero), u.zero); }
  return sum;
}

@compute @workgroup_size(16, 16)
fn markGraphic(@builtin(global_invocation_id) g: vec3u) {
  let row = g.y + u.y0;
  if (g.x >= W || row >= H || g.y >= u.rows) { return; }
  let x = i32(g.x);
  let y = i32(row);
  let own = texA(x, y);
  let other = texC(x, y);
  let a = shapeOf(own, texA(x - 1, y), texA(x + 1, y), texA(x, y - 1), texA(x, y + 1));
  let b = shapeOf(other, texC(x - 1, y), texC(x + 1, y), texC(x, y - 1), texC(x, y + 1));
  let aa = products(a, a);
  let bb = products(b, b);
  let ab = products(a, b);
  let edge = min(aa, bb) > vec3f(pmul(u.off, u.off, u.zero));
  // A text that fades keeps its shape: the angle between the four numbers of both frames is 18 degrees at most (0.9 is its cosine
  // squared). One colour is enough: a red text can be as light as the picture behind it.
  let stands = pin3(ab * abs(ab), u.zero) >= pin3(0.9 * pin3(aa * bb, u.zero), u.zero);
  if (!any(edge & stands)) { return; }
  let there = placeOf(u.back, x, y, 0, 0);
  let apart = amax3(abs(pin3(own - other, u.zero)));
  // Either direction sets the same bit. Only the projected sample depends on direction.
  if (!(there.inside && padd(rough(there, own), -apart, u.zero) > u.off)) {
    let back = placeOf(u.front, x, y, 0, 0);
    if (!(back.inside && padd(roughAgainst(1u, back, other), -apart, u.zero) > u.off)) { return; }
  }
  list[row * W + g.x] |= 1u << u.slot;
}

// The graphic's pixels, those that last, then a bit for each block that holds some of the first. `at` has the pairs of looks that show a
// graphic, 0 for a single look. `back`, `front` and `side` have the first of two, three and four looks in a row that last.
var<workgroup> found: atomic<u32>;
var<workgroup> lasting: atomic<u32>;
@compute @workgroup_size(16, 16)
fn countGraphic(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found, 0u); atomicStore(&lasting, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H) {
    let word = list[y * W + g.x];
    let two = word & (word >> 1u);
    let three = two & (two >> 1u);
    if (select((two & u.at) | three, word, u.at == 0u) != 0u) { atomicAdd(&found, 1u); }
    if (((two & u.back) | (three & u.front) | (three & (three >> 1u) & u.side)) != 0u) { atomicAdd(&lasting, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let pixels = atomicLoad(&found);
    if (pixels > SPECKS) {
      let block = y / 16u * (W / 16u) + g.x / 16u;
      atomicAdd(&counts[0], pixels);
      atomicOr(&counts[2u + (block >> 5u)], 1u << (block & 31u));
    }
    let long = atomicLoad(&lasting);
    if (long > SPECKS) { atomicAdd(&counts[1], long); }
  }
}
