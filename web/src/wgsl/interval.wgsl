fn lumaA(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return luma(a[wordAt(i)], i);
}
fn lumaB(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return luma(b[wordAt(i)], i);
}

// The 3 x 3 range of a frame around a pixel, over the pixels inside (max_pool2d pads with -inf).
fn range3(x: u32, y: u32) -> vec2f {
  var lo = 65504.0;
  var hi = -65504.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let px = i32(x) + dx;
      let py = i32(y) + dy;
      if (px >= 0 && px < i32(W) && py >= 0 && py < i32(H)) {
        let v = lumaB(u32(px), u32(py));
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
  }
  return vec2f(lo, hi);
}

// How far `a` lies outside the 3 x 3 range of the second frame read bilinear at (ix, iy): the interval residual of one channel.
fn outside(a: f32, ix: f32, iy: f32, zero: f32) -> f32 {
  let b = bi(ix, iy);
  let nw = range3(b.x0, b.y0);
  let ne = range3(b.x1, b.y0);
  let sw = range3(b.x0, b.y1);
  let se = range3(b.x1, b.y1);
  let lo = mix4(b, nw.x, ne.x, sw.x, se.x, zero);
  let hi = mix4(b, nw.y, ne.y, sw.y, se.y, zero);
  return max(lo - a, 0.0) + max(a - hi, 0.0);
}
