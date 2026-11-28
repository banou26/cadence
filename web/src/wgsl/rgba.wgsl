// A frame's luma from the RGBA bytes VideoFrame.copyTo gives (one pixel a word, R in the low byte): the luma row of the
// matrix the browser converted with (hardware frames here: BT.601, whatever colorSpace says; host.ts `rowOf`) gives Y
// back but for the 8 bit rounding, times the reference's gain (its 16 bit RGB puts white at io.WHITE, 65283, of 65535), rounded to
// half precision, ties to even, as tracks._levels stores luma: two pixels a word. Every product is rounded alone (prod)
// and the sums in order, so the host's `lumaOf` gives the same bits.

struct Row { r: f32, g: f32, b: f32, gain: f32, zero: f32 }

@group(0) @binding(0) var<storage, read> rgba: array<u32>;
@group(0) @binding(1) var<storage, read> unit: array<f32>;   // a byte's value c / 255, made on the host
@group(0) @binding(2) var<uniform> row: Row;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;

// f32 to half precision bits, round to nearest, ties to even, for 0 and the normal range a luma lies in (the least
// non-zero luma is 0.114 / 255 times the gain, over the half precision's least normal).
fn half(x: f32) -> u32 {
  if (x <= 0.0) { return 0u; }
  let b = bitcast<u32>(x);
  let e = i32((b >> 23u) & 0xffu) - 127 + 15;
  let m = b & 0x7fffffu;
  let h = (u32(e) << 10u) | (m >> 13u);
  let rest = m & 0x1fffu;
  return h + select(0u, 1u, rest > 0x1000u || (rest == 0x1000u && (h & 1u) == 1u));
}

fn lumaAt(i: u32) -> u32 {
  let p = rgba[i];
  let s = prod(row.r, unit[p & 0xffu], row.zero) + prod(row.g, unit[(p >> 8u) & 0xffu], row.zero) + prod(row.b, unit[(p >> 16u) & 0xffu], row.zero);
  return half(prod(row.gain, s, row.zero));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 65535u * 256u;
  if (i >= W * H / 2u) { return; }
  frame[i] = lumaAt(2u * i) | (lumaAt(2u * i + 1u) << 16u);
}
