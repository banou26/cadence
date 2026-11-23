// A frame's luma from its decoded Y plane (two codes a word): the half precision value of each code comes from the
// host's table (host.lumaTable), made in doubles and rounded once, so no rounding happens here.

@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> table: array<u32>;   // two half precision values a word, one a code
@group(0) @binding(2) var<storage, read_write> frame: array<u32>;

fn entry(code: u32) -> u32 {
  return (table[code >> 1u] >> ((code & 1u) * 16u)) & 0xffffu;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 256u;
  if (i >= W * H / 2u) { return; }
  let c = codes[i];
  frame[i] = entry(c & 0xffffu) | (entry(c >> 16u) << 16u);
}
