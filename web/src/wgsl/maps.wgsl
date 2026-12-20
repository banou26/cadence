// The seeds' maps, equal to the reference's bits (spec 4.1, 4.2, 4.4, 4.7): half and quarter resolution luma (avg_pool2d
// of 2: the four values added in raster order, divided by 4), the 9 x 9 high pass (the window clipped to the map added
// in raster order from 0, one correctly rounded division by the count inside, then taken from the point: never a
// separable or running sum, whose rounding on flat paint phase correlation would turn into a peak), the 3 x 3 mean of a
// frame, and the 41 zoomed maps of the scale search (bilinear, as grid_sample reads).
//
// (pin1, step 3) Pinned: every f32 + - * is one named function of arithmetic.wgsl (pmul, padd), each rounded alone
// behind the barrier; the means of whole counts are divOdd (correctly rounded, in integers: the count stays a u32); the
// bilinear read's three fused multiply-adds are fmaP (step 5b; step 3 made them fmaExact): the card's own fma through
// the barrier, or fmaExact, by arithmetic.wgsl's one switch. The zero is `size.zero`, a field of the uniform at binding 3, written by the host as the
// bits 0x00000000 (src/seeds/transform.ts). halveFrame and means did not read that uniform before: the host now binds it
// to them too (one more uniform in their bind groups, the buffer already made; nothing else is added).

struct Size { w: u32, h: u32, count: u32, zero: f32, first: u32, p0: u32, p1: u32, p2: u32 }   // zoomed: scales first + z

@group(0) @binding(0) var<storage, read> frame: array<u32>;   // full resolution luma, two half precision values a word
@group(0) @binding(1) var<storage, read> src: array<f32>;     // size.w x size.h, or (2 size.w) x (2 size.h) for halveMap
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> size: Size;
@group(0) @binding(4) var<storage, read> places: array<f32>;  // zoomed: the columns of every scale, then the rows

// the seeds' frame is half precision luma, two pixels a word: arithmetic.wgsl's luma() without FULL_LUMA, which only
// the links' cards set (its other arm rounds a float32 luma to half precision, arithmetic the lint counts)
fn frameAt(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  let pair = unpack2x16float(frame[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) == 1u);
}

// half[i][j] from the frame: (((f(2i, 2j) + f(2i, 2j + 1)) + f(2i + 1, 2j)) + f(2i + 1, 2j + 1)) / 4 (times 1/4, exact)
@compute @workgroup_size(16, 16)
fn halveFrame(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 2u || g.y >= H / 2u) { return; }
  let z = size.zero;
  let x = 2u * g.x;
  let y = 2u * g.y;
  let s = padd(padd(padd(frameAt(x, y), frameAt(x + 1u, y), z), frameAt(x, y + 1u), z), frameAt(x + 1u, y + 1u), z);
  dst[g.y * (W / 2u) + g.x] = pmul(s, 0.25, z);
}

// the same of a map of (2 size.w) x (2 size.h) into size.w x size.h
@compute @workgroup_size(16, 16)
fn halveMap(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= size.w || g.y >= size.h) { return; }
  let z = size.zero;
  let w2 = 2u * size.w;
  let i = 2u * g.y * w2 + 2u * g.x;
  let s = padd(padd(padd(src[i], src[i + 1u], z), src[i + w2], z), src[i + w2 + 1u], z);
  dst[g.y * size.w + g.x] = pmul(s, 0.25, z);
}

// y - avg_pool2d(y, 9, 1, 4, count_include_pad=False)
@compute @workgroup_size(16, 16)
fn highpass(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= size.w || g.y >= size.h) { return; }
  let z = size.zero;
  let r0 = max(i32(g.y) - 4, 0);
  let r1 = min(i32(g.y) + 4, i32(size.h) - 1);
  let c0 = max(i32(g.x) - 4, 0);
  let c1 = min(i32(g.x) + 4, i32(size.w) - 1);
  var s = 0.0;
  for (var r = r0; r <= r1; r++) {
    for (var c = c0; c <= c1; c++) {
      s = padd(s, src[u32(r) * size.w + u32(c)], z);
    }
  }
  let mean = divOdd(s, u32((r1 - r0 + 1) * (c1 - c0 + 1)));
  dst[g.y * size.w + g.x] = padd(src[g.y * size.w + g.x], -mean, z);
}

// The 3 x 3 mean of a frame around a pixel over the pixels inside (avg_pool2d(b, 3, 1, 1, count_include_pad=False)).
fn mean3(x: u32, y: u32, z: f32) -> f32 {
  let r0 = max(i32(y) - 1, 0);
  let r1 = min(i32(y) + 1, i32(H) - 1);
  let c0 = max(i32(x) - 1, 0);
  let c1 = min(i32(x) + 1, i32(W) - 1);
  var s = 0.0;
  for (var r = r0; r <= r1; r++) {
    for (var c = c0; c <= c1; c++) {
      s = padd(s, frameAt(u32(c), u32(r)), z);
    }
  }
  return divOdd(s, u32((r1 - r0 + 1) * (c1 - c0 + 1)));
}

@compute @workgroup_size(16, 16)
fn means(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  dst[g.y * W + g.x] = mean3(g.x, g.y, size.zero);
}

// grid_sample's bilinear read (align_corners, border) of a map of w x h at a place already unnormalized and clipped:
// one rounded product and three fused multiply-adds, as the kernel accumulates (fmaP: arithmetic.wgsl's one switch,
// the card's own fma through the barrier or fmaExact).
fn bilinear(w: u32, h: u32, ix: f32, iy: f32, z: f32) -> f32 {
  let fx = floor(ix);
  let fy = floor(iy);
  let x0 = u32(fx);
  let y0 = u32(fy);
  let x1 = min(x0 + 1u, w - 1u);
  let y1 = min(y0 + 1u, h - 1u);
  let ex = padd(fx, 1.0, z);
  let ey = padd(fy, 1.0, z);
  let west = padd(ex, -ix, z);
  let east = padd(ix, -fx, z);
  let north = padd(ey, -iy, z);
  let south = padd(iy, -fy, z);
  var acc = pmul(src[y0 * w + x0], pmul(west, north, z), z);
  acc = fmaP(src[y0 * w + x1], pmul(east, north, z), acc, z);
  acc = fmaP(src[y1 * w + x0], pmul(west, south, z), acc, z);
  return fmaP(src[y1 * w + x1], pmul(east, south, z), acc, z);
}

// moved[j][y][x] = hb read at (places[j w + x], places[count w + j h + y]): the zoom of scale j about the centre
@compute @workgroup_size(16, 16)
fn zoomed(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= size.w || g.y >= size.h) { return; }
  let j = g.z + size.first;
  let ix = places[j * size.w + g.x];
  let iy = places[size.count * size.w + j * size.h + g.y];
  dst[(j * size.h + g.y) * size.w + g.x] = bilinear(size.w, size.h, ix, iy, size.zero);
}
