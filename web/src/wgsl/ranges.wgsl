struct Range { lo: vec3f, hi: vec3f }

// The two horizontal windows share their middle pixels. Clamping a read to the image
// edge repeats an existing value, which cannot change either extremum.
fn twoRanges(layer: u32, x: i32, y: i32) -> array<Range, 2> {
  let a = texel(layer, x - 1, y);
  let b = texel(layer, x, y);
  let c = texel(layer, x + 1, y);
  let d = texel(layer, x + 2, y);
  let l = min(b, c);
  let h = max(b, c);
  return array<Range, 2>(Range(min(l, a), max(h, a)), Range(min(l, d), max(h, d)));
}

fn joinedRange(a: Range, b: Range) -> Range {
  return Range(min(a.lo, b.lo), max(a.hi, b.hi));
}

// The four bilinear corners share the two middle rows. At the last pixel on either axis
// both corners use the same window, including its neighbour inside the frame.
fn ranges4(layer: u32, b: Bi) -> array<Range, 4> {
  let x = i32(b.x0);
  let y = i32(b.y0);
  let top = twoRanges(layer, x, y - 1);
  let middle0 = twoRanges(layer, x, y);
  let middle1 = twoRanges(layer, x, y + 1);
  let bottom = twoRanges(layer, x, y + 2);
  let l = joinedRange(middle0[0], middle1[0]);
  let r = joinedRange(middle0[1], middle1[1]);
  let nw = joinedRange(top[0], l);
  var ne = joinedRange(top[1], r);
  var sw = joinedRange(bottom[0], l);
  var se = joinedRange(bottom[1], r);
  if (b.x1 == b.x0) { ne = nw; se = sw; }
  if (b.y1 == b.y0) { sw = nw; se = ne; }
  return array<Range, 4>(nw, ne, sw, se);
}

// Interpolate the extrema in the same order as a single bilinear read.
fn sampledRange(layer: u32, b: Bi, z: f32) -> Range {
  let r = ranges4(layer, b);
  let lo = vec3f(mix4(b, r[0].lo.r, r[1].lo.r, r[2].lo.r, r[3].lo.r, z), mix4(b, r[0].lo.g, r[1].lo.g, r[2].lo.g, r[3].lo.g, z), mix4(b, r[0].lo.b, r[1].lo.b, r[2].lo.b, r[3].lo.b, z));
  let hi = vec3f(mix4(b, r[0].hi.r, r[1].hi.r, r[2].hi.r, r[3].hi.r, z), mix4(b, r[0].hi.g, r[1].hi.g, r[2].hi.g, r[3].hi.g, z), mix4(b, r[0].hi.b, r[1].hi.b, r[2].hi.b, r[3].hi.b, z));
  return Range(lo, hi);
}
