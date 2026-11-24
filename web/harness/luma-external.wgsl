// luma.wgsl's row on an external texture (importExternalTexture of the frame): the same 8 bit BT.601 RGB, read in place.

override GAIN: f32 = 0.99610895;

@group(0) @binding(0) var frame: texture_external;
@group(0) @binding(1) var<storage, read_write> luma: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let size = textureDimensions(frame);
  if (g.x >= size.x || g.y >= size.y) { return; }
  let c = textureLoad(frame, g.xy);
  luma[g.y * size.x + g.x] = GAIN * (0.299 * c.r + 0.587 * c.g + 0.114 * c.b);
}
