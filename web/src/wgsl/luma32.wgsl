// (wire2) A frame's float32 luma from the RGBA bytes VideoFrame.copyTo gives: rgba.wgsl's sum before its rounding to
// half precision (every product rounded alone, the sums in order), as tracks._luma gives `_measure` its frames.

struct Row { r: f32, g: f32, b: f32, gain: f32, zero: f32, words: f32 }

@group(0) @binding(0) var<storage, read> rgba: array<u32>;
@group(0) @binding(1) var<storage, read> unit: array<f32>;   // a byte's value c / 255, made on the host
@group(0) @binding(2) var<uniform> row: Row;
@group(0) @binding(3) var<storage, read_write> frame: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 256u;
  if (i >= W * H) { return; }
  if (row.words != 0.0) {
    frame[i] = luma16(rgba[2u * i], rgba[2u * i + 1u], vec3f(row.r, row.g, row.b), row.zero);
    return;
  }
  let p = rgba[i];
  let s = prod(row.r, unit[p & 0xffu], row.zero) + prod(row.g, unit[(p >> 8u) & 0xffu], row.zero) + prod(row.b, unit[(p >> 16u) & 0xffu], row.zero);
  frame[i] = prod(row.gain, s, row.zero);
}
