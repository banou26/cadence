// Shared by the scan and the compact display history. The first two even lines
// have their own end weights. Both depths use the same signed colour sums.
fn filteredUV(a: vec2i, b: vec2i, c: vec2i, d: vec2i, y: u32, ten: bool) -> vec2i {
  var sum = -346 * a + 3572 * b + 985 * c - 115 * d;
  if (y == 0u) { sum = 4432 * b - 336 * a; }
  if (y == 2u) { sum = -336 * a + 3473 * b + 959 * c; }
  return (sum >> vec2u(select(3u, 5u, ten))) - vec2i(65536);
}

fn uvColour(pair: vec2i) -> vec3i {
  return vec3i(14686 * pair.y, -1747 * pair.x - 4366 * pair.y, 17305 * pair.x);
}

// Centering ten-bit Y at 512 keeps the signed sum in i32 even outside the gamut.
fn rgbCodes(y10: i32, colour: vec3i) -> vec3u {
  let y = (y10 - 512) * (9539 * 128);
  let scaled = ((vec3i(y) + colour) >> vec3u(14u)) + vec3i(33387);
  return vec3u(clamp(scaled, vec3i(0), vec3i(65535)));
}
