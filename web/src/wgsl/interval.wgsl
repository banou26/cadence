// (pin1, step 5) Pinned. range3 has no rounded operation (the minimum and maximum of the luma read as it is). outside
// reads the four corners' ranges bilinear by arithmetic.wgsl's twins: biP (each difference and weight rounded alone, as
// bi) and mix4P (one product, then three fused multiply-adds by fmaExact: the reference's kernel fuses them), and the
// residual's differences and sum are padd. The luma is lumaP. The zero is the caller's (identity.wgsl's and
// still.wgsl's `params.zero`).

fn lumaA(x: u32, y: u32, z: f32) -> f32 {
  let i = y * W + x;
  return lumaP(a[wordAt(i)], i, z);
}
fn lumaB(x: u32, y: u32, z: f32) -> f32 {
  let i = y * W + x;
  return lumaP(b[wordAt(i)], i, z);
}

// The 3 x 3 range of a frame around a pixel, over the pixels inside (max_pool2d pads with -inf).
fn range3(x: u32, y: u32, z: f32) -> vec2f {
  var lo = 65504.0;
  var hi = -65504.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let px = i32(x) + dx;
      let py = i32(y) + dy;
      if (px >= 0 && px < i32(W) && py >= 0 && py < i32(H)) {
        let v = lumaB(u32(px), u32(py), z);
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
  }
  return vec2f(lo, hi);
}

// How far `a` lies outside the 3 x 3 range of the second frame read bilinear at (ix, iy): the interval residual of one
// channel. At most one of the two terms is not 0 (lo <= hi), so the sum is exact.
fn outside(a: f32, ix: f32, iy: f32, zero: f32) -> f32 {
  let b = biP(ix, iy, zero);
  let nw = range3(b.x0, b.y0, zero);
  let ne = range3(b.x1, b.y0, zero);
  let sw = range3(b.x0, b.y1, zero);
  let se = range3(b.x1, b.y1, zero);
  let lo = mix4P(b, nw.x, ne.x, sw.x, se.x, zero);
  let hi = mix4P(b, nw.y, ne.y, sw.y, se.y, zero);
  return padd(max(padd(lo, -a, zero), 0.0), max(padd(a, -hi, zero), 0.0), zero);
}
