// Each output plane is filtered separately. A ten-bit code times 2048 squared
// plus half a unit fits in u32. Keep both axes at full precision until then.
override SW: u32;
override SH: u32;
override DW: u32;
override DH: u32;
override TEN: bool;
@group(0) @binding(0) var<storage, read> raw: array<u32>;
@group(0) @binding(1) var<storage, read> taps: array<u32>;
@group(0) @binding(2) var<storage, read_write> resized: array<u32>;

fn code(i: u32) -> u32 {
  if (TEN) { return (raw[i / 2u] >> (16u * (i % 2u))) & 1023u; }
  return ((raw[i / 4u] >> (8u * (i % 4u))) & 255u) * 4u;
}

fn filtered(i: u32) -> u32 {
  let chroma = i >= DW * DH;
  let cw = (DW + 1u) / 2u;
  let uv = cw * ((DH + 1u) / 2u);
  let third = i >= DW * DH + uv;
  let offset = select(0u, DW * DH + select(0u, uv, third), chroma);
  let w = select(DW, cw, chroma);
  let origin = select(0u, DW + DH, chroma);
  let x = origin + (i - offset) % w;
  let y = origin + w + (i - offset) / w;
  let stride = select(SW, (SW + 1u) / 2u, chroma);
  let base = select(0u, SW * SH + select(0u, stride * ((SH + 1u) / 2u), third), chroma);
  var sum = 0u;
  for (var b = taps[y]; b < taps[y + 1u]; b++) {
    let row = base + (taps[b] & 65535u) * stride;
    var line = 0u;
    for (var a = taps[x]; a < taps[x + 1u]; a++) {
      line += code(row + (taps[a] & 65535u)) * (taps[a] >> 16u);
    }
    sum += line * (taps[b] >> 16u);
  }
  return (sum + 2097152u) >> 22u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = 2u * g.x;
  let count = DW * DH + 2u * ((DW + 1u) / 2u) * ((DH + 1u) / 2u);
  if (i >= count) { return; }
  var word = filtered(i);
  if (i + 1u < count) { word |= filtered(i + 1u) << 16u; }
  resized[g.x] = word;
}
