struct Params { iterations: u32 }

@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  var x = f32(id.x) * 1e-6 + 0.5;
  for (var i = 0u; i < params.iterations; i++) {
    x = fract(x * 1.000173 + 0.3183099);
  }
  out[id.x] = x;
}
