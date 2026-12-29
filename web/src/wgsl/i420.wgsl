// The reference's 8 or 10 bit BT.709 limited range to rgb48le. Two adjacent pixels
// share chroma. The vertical filter and colour coefficients are measured in web/NOTES.md.
// (pin1, step 3) The colour is integers alone; the luma is arithmetic.wgsl's luma16P (the same rounded operations as
// luma16), its zero `lumaRow.zero`, the uniform scan and linkLuma already bind (the host writes the bits 0x00000000).
// Its rounding to half precision (arithmetic.wgsl's half) is not pinned yet.
@group(0) @binding(0) var<storage, read> planes: array<u32>;
@group(0) @binding(1) var<storage, read_write> rgb: array<vec2u>;
@group(0) @binding(1) var cells: texture_storage_2d<rg32uint, write>;
@group(0) @binding(1) var history: texture_storage_2d<rgba16uint, write>;
struct Row { weights: vec3f, gain: f32, zero: f32 }
@group(0) @binding(2) var<uniform> lumaRow: Row;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;
override TEN: bool = false;

fn sampleAt(i: u32) -> i32 {
  if (TEN) { return i32((planes[i >> 1u] >> (16u * (i & 1u))) & 1023u); }
  return i32((planes[i >> 2u] >> (8u * (i & 3u))) & 255u);
}

fn uv(x: u32, row: i32) -> vec2i {
  let stride = (W + 1u) / 2u;
  let rows = (H + 1u) / 2u;
  let i = W * H + u32(clamp(row, 0, i32(rows) - 1)) * stride + x;
  return vec2i(sampleAt(i), sampleAt(i + stride * rows));
}

// The first two even lines have their own end weights. Both depths enter the matrix on the same scale.
fn chroma(x: u32, y: u32) -> vec2i {
  let row = i32(y / 2u);
  let step = select(-1, 1, (y & 1u) != 0u);
  let a = uv(x, row - step);
  let b = uv(x, row);
  let c = uv(x, row + step);
  let d = uv(x, row + 2 * step);
  return filteredUV(a, b, c, d, y, TEN);
}

fn codesAt(i: u32, colour: vec3i) -> vec3u {
  return rgbCodes(sampleAt(i) * select(4, 1, TEN), colour);
}

fn pixel(i: u32, colour: vec3i) -> vec2u {
  let c = codesAt(i, colour);
  return vec2u(c.r | (c.g << 16u), c.b | 0xffff0000u);
}

fn convertPair(g: vec3u, i: u32) -> vec4u {
  let pair = chroma(g.x, g.y);
  let colour = uvColour(pair);
  return vec4u(pixel(i, colour), pixel(i + 1u, colour));
}

// Preserve all six samples of a 2 by 2 cell in one rg32uint texel.
fn packedRow(i: u32, last: u32, chromaCode: i32) -> u32 {
  let scale = select(4u, 1u, TEN);
  return (u32(sampleAt(i)) * scale) | ((u32(sampleAt(last)) * scale) << 10u) | ((u32(chromaCode) * scale) << 20u);
}

@compute @workgroup_size(16, 16)
fn pack420(@builtin(global_invocation_id) g: vec3u) {
  let x = 2u * g.x;
  let y = 2u * g.y;
  if (x >= W || y >= H) { return; }
  let pair = uv(g.x, i32(g.y));
  let next = select(0u, 1u, x + 1u < W);
  let a = y * W + x;
  let b = min(y + 1u, H - 1u) * W + x;
  textureStore(cells, g.xy, vec4u(packedRow(a, a + next, pair.x), packedRow(b, b + next, pair.y), 0u, 0u));
}

// Four eight-bit samples sum directly to their ten-bit mean. Ten-bit inputs
// round once, as in resize.wgsl with two equal weights on each axis.
fn reducedCode(i: u32, stride: u32) -> u32 {
  let sum = sampleAt(i) + sampleAt(i + 1u) + sampleAt(i + stride) + sampleAt(i + stride + 1u);
  return u32(select(sum, (sum + 2) >> 2u, TEN));
}

@compute @workgroup_size(16, 16)
fn halfCells(@builtin(global_invocation_id) g: vec3u) {
  let x = 2u * g.x;
  let y = 2u * g.y;
  if (x >= W || y >= H) { return; }
  let a = 4u * y * W + 2u * x;
  let b = a + 4u * W;
  let u = 4u * W * H + y * W + x;
  let first = reducedCode(a, 2u * W) | (reducedCode(a + 2u, 2u * W) << 10u) | (reducedCode(u, W) << 20u);
  let other = reducedCode(b, 2u * W) | (reducedCode(b + 2u, 2u * W) << 10u) | (reducedCode(u + W * H, W) << 20u);
  textureStore(cells, g.xy, vec4u(first, other, 0u, 0u));
}

fn storePair(i: u32, p: vec4u) {
  rgb[i] = p.xy;
  rgb[i + 1u] = p.zw;
}

@compute @workgroup_size(16, 16)
fn storeHistory(@builtin(global_invocation_id) g: vec3u) {
  let x = 2u * g.x;
  if (x >= W || g.y >= H) { return; }
  let colour = uvColour(chroma(g.x, g.y));
  let i = g.y * W + x;
  textureStore(history, vec2u(x, g.y), vec4u(codesAt(i, colour), 65535u));
  if (x + 1u < W) {
    textureStore(history, vec2u(x + 1u, g.y), vec4u(codesAt(i + 1u, colour), 65535u));
  }
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (2u * g.x >= W || g.y >= H) { return; }
  let i = g.y * W + 2u * g.x;
  let at = g.y * ((W + 31u) & ~31u) + 2u * g.x;
  let pair = convertPair(g, i);
  rgb[at] = pair.xy;
  if (2u * g.x + 1u < W) { rgb[at + 1u] = pair.zw; }
}

fn storeLuma(i: u32, p: vec4u) {
  let a = half(luma16P(p.x, p.y, lumaRow.weights, lumaRow.zero));
  let b = half(luma16P(p.z, p.w, lumaRow.weights, lumaRow.zero));
  frame[i >> 1u] = a | (b << 16u);
}

// Use the clipped RGB codes, including the chroma filter's rounding, exactly as rgba.wgsl reads them.
@compute @workgroup_size(16, 16)
fn scan(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 2u || g.y >= H) { return; }
  let i = g.y * W + 2u * g.x;
  let p = convertPair(g, i);
  storePair(i, p);
  storeLuma(i, p);
}

@group(0) @binding(1) var<storage, read_write> small: array<u32>;
@group(0) @binding(4) var<uniform> cutSlot: u32;

fn cutPair(x: u32, y: u32) -> vec3u {
  let i = y * W + 2u * x;
  let p = convertPair(vec3u(x, y, 0u), i);
  storeLuma(i, p);
  return vec3u(p.x & 65535u, p.x >> 16u, p.y & 65535u) + vec3u(p.z & 65535u, p.z >> 16u, p.w & 65535u);
}

// The 4 by 4 mean rounds to nearest even, including a sum exactly halfway between codes.
fn mean16(s: vec3u) -> vec3u {
  return (s + vec3u(7u) + ((s >> vec3u(4u)) & vec3u(1u))) >> vec3u(4u);
}

// The fixed analysis raster is a whole number of 64 by 8 tiles. Each lane
// makes a 2 by 2 sum. The upper left lane of each 8 by 4 block packs two means.
var<workgroup> sums: array<vec3u, 128>;
@compute @workgroup_size(32, 4)
fn cutScan(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) i: u32) {
  sums[i] = cutPair(g.x, 2u * g.y) + cutPair(g.x, 2u * g.y + 1u);
  workgroupBarrier();
  if (g.x % 4u != 0u || g.y % 2u != 0u) { return; }
  let a = sums[i] + sums[i + 1u] + sums[i + 32u] + sums[i + 33u];
  let b = sums[i + 2u] + sums[i + 3u] + sums[i + 34u] + sums[i + 35u];
  let v = mean16(a) | (mean16(b) << vec3u(16u));
  let plane = (W / 8u) * (H / 4u);
  let at = cutSlot * 3u * plane + (g.y / 2u) * (W / 8u) + g.x / 4u;
  small[at] = v.x;
  small[at + plane] = v.y;
  small[at + 2u * plane] = v.z;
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
