// BT.601's luma row of a frame Chrome converted to 8 bit RGB with BT.601 (the probe), times the reference's gain (its
// 16 bit RGB puts white at io.WHITE, 65283, of 65535): (Y - 64) / 876 back but for the 8 bit rounding, as float32. The host rounds
// it to half precision, ties to even, as tracks._levels stores luma.

override GAIN: f32 = 0.99615473;

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> luma: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let size = textureDimensions(frame);
  if (g.x >= size.x || g.y >= size.y) { return; }
  let c = textureLoad(frame, g.xy, 0);
  luma[g.y * size.x + g.x] = GAIN * (0.299 * c.r + 0.587 * c.g + 0.114 * c.b);
}
