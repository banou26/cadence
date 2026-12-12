// The reference's 8 bit BT.709 limited range to rgb48le at 1920 x 1080. Two adjacent pixels
// share chroma. The vertical filter and colour coefficients are measured in web/NOTES.md.
@group(0) @binding(0) var<storage, read> planes: array<u32>;
@group(0) @binding(1) var<storage, read_write> rgb: array<vec2u>;

fn byteAt(i: u32) -> i32 {
  return i32((planes[i >> 2u] >> (8u * (i & 3u))) & 255u);
}

fn uv(x: u32, row: i32) -> vec2i {
  let i = W * H + u32(clamp(row, 0, i32(H / 2u) - 1)) * (W / 2u) + x;
  return vec2i(byteAt(i), byteAt(i + W * H / 4u));
}

// The first two even lines have their own end weights. Discard three low bits before centering.
fn chroma(x: u32, y: u32) -> vec2i {
  let row = i32(y / 2u);
  let step = select(-1, 1, (y & 1u) != 0u);
  let a = uv(x, row - step);
  let b = uv(x, row);
  let c = uv(x, row + step);
  let d = uv(x, row + 2 * step);
  var sum = -346 * a + 3572 * b + 985 * c - 115 * d;
  if (y == 0u) { sum = 4432 * b - 336 * a; }
  if (y == 2u) { sum = -336 * a + 3473 * b + 959 * c; }
  return (sum >> vec2u(3u)) - vec2i(65536);
}

// Centering Y at 128 keeps the signed sum in i32 even outside the gamut. At neutral
// chroma, Y=128 gives 33386.5, so adding the half unit for rounding leaves an integer.
fn pixel(i: u32, colour: vec3i) -> vec2u {
  let y = (byteAt(i) - 128) * (9539 * 512);
  let scaled = ((vec3i(y) + colour) >> vec3u(14u)) + vec3i(33387);
  let c = vec3u(clamp(scaled, vec3i(0), vec3i(65535)));
  return vec2u(c.r | (c.g << 16u), c.b | 0xffff0000u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 2u || g.y >= H) { return; }
  let pair = chroma(g.x, g.y);
  let colour = vec3i(14686 * pair.y, -1747 * pair.x - 4366 * pair.y, 17305 * pair.x);
  let i = g.y * W + 2u * g.x;
  rgb[i] = pixel(i, colour);
  rgb[i + 1u] = pixel(i + 1u, colour);
}
