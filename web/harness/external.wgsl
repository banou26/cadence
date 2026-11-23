@group(0) @binding(0) var frame: texture_external;
@group(0) @binding(1) var<storage, read_write> out: array<vec4f>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(frame);
  if (id.x < size.x && id.y < size.y) {
    out[id.y * size.x + id.x] = textureLoad(frame, id.xy);
  }
}
