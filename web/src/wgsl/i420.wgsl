// The reference's 8 or 10 bit BT.709 limited range to rgb48le at 1920 x 1080. Two adjacent pixels
// share chroma. The vertical filter and colour coefficients are measured in web/NOTES.md.
// (pin1, step 3) The colour is integers alone; the luma is arithmetic.wgsl's luma16P (the same rounded operations as
// luma16), its zero `lumaRow.zero`, the uniform scan and linkLuma already bind (the host writes the bits 0x00000000).
// Its rounding to half precision (arithmetic.wgsl's half) is not pinned yet.
@group(0) @binding(0) var<storage, read> planes: array<u32>;
@group(0) @binding(1) var<storage, read_write> rgb: array<vec2u>;
struct Row { weights: vec3f, gain: f32, zero: f32 }
@group(0) @binding(2) var<uniform> lumaRow: Row;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;
override TEN: bool = false;

fn sampleAt(i: u32) -> i32 {
  if (TEN) { return i32((planes[i >> 1u] >> (16u * (i & 1u))) & 1023u); }
  return i32((planes[i >> 2u] >> (8u * (i & 3u))) & 255u);
}

fn uv(x: u32, row: i32) -> vec2i {
  let i = W * H + u32(clamp(row, 0, i32(H / 2u) - 1)) * (W / 2u) + x;
  return vec2i(sampleAt(i), sampleAt(i + W * H / 4u));
}

// The first two even lines have their own end weights. Both depths enter the matrix on the same scale.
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
  return (sum >> vec2u(select(3u, 5u, TEN))) - vec2i(65536);
}

// Centering Y at 128 keeps the signed sum in i32 even outside the gamut. At neutral
// chroma, Y=128 gives 33386.5, so adding the half unit for rounding leaves an integer.
fn pixel(i: u32, colour: vec3i) -> vec2u {
  let y = (sampleAt(i) - select(128, 512, TEN)) * (9539 * select(512, 128, TEN));
  let scaled = ((vec3i(y) + colour) >> vec3u(14u)) + vec3i(33387);
  let c = vec3u(clamp(scaled, vec3i(0), vec3i(65535)));
  return vec2u(c.r | (c.g << 16u), c.b | 0xffff0000u);
}

fn convertPair(g: vec3u, i: u32) -> vec4u {
  let pair = chroma(g.x, g.y);
  let colour = vec3i(14686 * pair.y, -1747 * pair.x - 4366 * pair.y, 17305 * pair.x);
  return vec4u(pixel(i, colour), pixel(i + 1u, colour));
}

fn storePair(i: u32, p: vec4u) {
  rgb[i] = p.xy;
  rgb[i + 1u] = p.zw;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 2u || g.y >= H) { return; }
  let i = g.y * W + 2u * g.x;
  storePair(i, convertPair(g, i));
}

// Use the clipped RGB codes, including the chroma filter's rounding, exactly as rgba.wgsl reads them.
@compute @workgroup_size(16, 16)
fn scan(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 2u || g.y >= H) { return; }
  let i = g.y * W + 2u * g.x;
  let p = convertPair(g, i);
  storePair(i, p);
  let a = half(luma16P(p.x, p.y, lumaRow.weights, lumaRow.zero));
  let b = half(luma16P(p.z, p.w, lumaRow.weights, lumaRow.zero));
  frame[i >> 1u] = a | (b << 16u);
}

// For linking only. Keep both sums in full precision, with no RGBA surface or half conversion.
@compute @workgroup_size(16, 16)
fn linkLuma(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 2u || g.y >= H) { return; }
  let i = g.y * W + 2u * g.x;
  let p = convertPair(g, i);
  frame[i] = bitcast<u32>(luma16P(p.x, p.y, lumaRow.weights, lumaRow.zero));
  frame[i + 1u] = bitcast<u32>(luma16P(p.z, p.w, lumaRow.weights, lumaRow.zero));
}
