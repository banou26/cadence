// The compact display may finish the last translation axis as it samples a pixel.
// A whole other axis needs only its clamped address. Otherwise the vertical filter
// has already run. The exposed border reads the same pixels as the canvas.
fn finalPixel(x: u32, y: u32) -> vec3f {
  let axis = plan.flags & 6u;
  if (axis == 0u) { return moved[y * W + x].rgb; }
  let v = axis == 4u;
  let m = plan.lead;
  let col = u32(clamp(i32(x) + m.baseX, 0, i32(W) - 1));
  let row = u32(clamp(i32(y) + select(0, m.baseY, m.wholeY != 0u), 0, i32(H) - 1));
  let origin = select(row * W, col, v);
  let stride = select(1u, W, v);
  let last = i32(select(W, H, v)) - 1;
  let base = i32(select(x, y, v)) + select(m.baseX, m.baseY, v);
  if (v && m.wholeY != 0u) { return moved[row * W + col].rgb; }
  let z = vec3f(plan.zero);
  var sum = fma(moved[origin + u32(clamp(base - 3, 0, last)) * stride].rgb, vec3f(select(m.wx[0], m.wy[0], v)), z);
  for (var k = 1; k < 8; k++) {
    let p = origin + u32(clamp(base + k - 3, 0, last)) * stride;
    sum = sum + fma(moved[p].rgb, vec3f(select(m.wx[k], m.wy[k], v)), z);
  }
  return sum;
}

fn written(x: u32, y: u32) -> vec3f {
  if (shows(plan.lead, i32(x), i32(y))) { return clamp(finalPixel(x, y), vec3f(0.0), vec3f(1.0)); }
  return sideN[y * W + x].rgb;
}
