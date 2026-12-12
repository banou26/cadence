// A frame's luma from the RGBA bytes VideoFrame.copyTo gives (one pixel a word, R in the low byte): the luma row of the
// matrix the browser converted with (hardware frames here: BT.601, whatever colorSpace says; host.ts `rowOf`) gives Y
// back but for the 8 bit rounding, times the reference's gain (its 16 bit RGB puts white at io.WHITE, 65283, of 65535), rounded to
// half precision, ties to even, as tracks._levels stores luma: two pixels a word. Every product is rounded alone (prod)
// and the sums in order, so the host's `lumaOf` gives the same bits.

struct Row { r: f32, g: f32, b: f32, gain: f32, zero: f32, words: f32 }

@group(0) @binding(0) var<storage, read> rgba: array<u32>;
@group(0) @binding(1) var<storage, read> unit: array<f32>;   // a byte's value c / 255, made on the host
@group(0) @binding(2) var<uniform> row: Row;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;

fn lumaAt(i: u32) -> u32 {
  if (row.words != 0.0) { return half(luma16(rgba[2u * i], rgba[2u * i + 1u], vec3f(row.r, row.g, row.b), row.zero)); }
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
