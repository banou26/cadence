// (pin1, step 5) Pinned. The range has no rounded operation (the minimum and maximum of the luma read as it is). outside
// reads the four corners' ranges bilinear by arithmetic.wgsl's twins: biP (each difference and weight rounded alone, as
// bi) and mix4P (one product, then three fused multiply-adds by fmaP: the reference's kernel fuses them), and the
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

// The two 3-wide ranges overlap in their middle two values. At the far edge
// both centres coincide, so the outer values must both be the pixel before them.
fn neighbours(first: u32, second: u32, end: u32) -> vec4u {
  let low = max(first, 1u) - 1u;
  return vec4u(low, first, second, select(min(second + 1u, end - 1u), low, first == second));
}

fn rowRanges(x: vec4u, y: u32, z: f32) -> vec4f {
  let left = lumaB(x.x, y, z);
  let u = lumaB(x.y, y, z);
  let v = lumaB(x.z, y, z);
  let right = lumaB(x.w, y, z);
  let edges = vec2f(left, right);
  return vec4f(min(edges, vec2f(min(u, v))), max(edges, vec2f(max(u, v))));
}

// How far `a` lies outside the 3 x 3 range of the second frame read bilinear at (ix, iy): the interval residual of one
// channel. At most one of the two terms is not 0 (lo <= hi), so the sum is exact.
fn outside(a: f32, ix: f32, iy: f32, zero: f32) -> f32 {
  let b = biP(ix, iy, zero);
  let x = neighbours(b.x0, b.x1, W);
  let y = neighbours(b.y0, b.y1, H);
  let n = rowRanges(x, y.x, zero);
  let a0 = rowRanges(x, y.y, zero);
  let a1 = rowRanges(x, y.z, zero);
  let s = rowRanges(x, y.w, zero);
  let low = min(a0.xy, a1.xy);
  let high = max(a0.zw, a1.zw);
  let lows = min(vec4f(low, low), vec4f(n.xy, s.xy));
  let highs = max(vec4f(high, high), vec4f(n.zw, s.zw));
  let lo = mix4P(b, lows.x, lows.y, lows.z, lows.w, zero);
  let hi = mix4P(b, highs.x, highs.y, highs.z, highs.w, zero);
  return padd(max(padd(lo, -a, zero), 0.0), max(padd(a, -hi, zero), 0.0), zero);
}
