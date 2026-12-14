// Arithmetic that gives the reference's bits (out/agents/slice1 notes, section 3; the reference runs on CUDA).
// Pixel (row i, column j) has its centre at x = j, y = i. A frame's luma is half precision, two pixels a word.

override W: u32 = 1920u;
override H: u32 = 1080u;
override FULL_LUMA: bool = false;

// A product the reference rounds before it adds is made as fma(a, b, zero), zero a uniform the compiler cannot fold:
// the NVIDIA driver contracts a * b + c inside real shaders, which rounds once where the reference rounds twice.
fn prod(a: f32, b: f32, zero: f32) -> f32 {
  return fma(a, b, zero);
}

// a / b correctly rounded, as CUDA divides: WGSL allows 2.5 ulp, so the nearest of the candidates around the quotient is
// taken by its exact remainder (fma), ties to the even one.
fn div(a: f32, b: f32) -> f32 {
  let q = a / b;
  var best = q;
  var err = abs(fma(-q, b, a));
  for (var k = -3; k <= 3; k++) {
    if (k == 0) { continue; }
    let bits = bitcast<i32>(q) + k;
    let c = bitcast<f32>(bits);
    let e = abs(fma(-c, b, a));
    if (e < err || (e == err && (bits & 1) == 0)) {
      best = c;
      err = e;
    }
  }
  return best;
}

// tracks._luma multiplies the uint16 channels by weights already divided by 65535, in RGB order.
fn luma16(rg: u32, ba: u32, weights: vec3f, z: f32) -> f32 {
  let red = prod(f32(rg & 65535u), weights.x, z);
  let green = prod(f32(rg >> 16u), weights.y, z);
  let blue = prod(f32(ba & 65535u), weights.z, z);
  // Metal can regroup the two sums when the colour conversion is in this same pass.
  return fma(1.0 + z, fma(1.0 + z, red, green), blue);
}

// Luma is in [0, 1]. The smallest positive results from 16 bit RGB can be subnormal in half precision.
fn half(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  if (b < 0x38800000u) { return u32(round(x * 16777216.0)); }
  return ((b + 0xfffu + ((b >> 13u) & 1u)) >> 13u) - (112u << 10u);
}

fn wordAt(i: u32) -> u32 { return select(i >> 1u, i, FULL_LUMA); }

fn luma(word: u32, i: u32) -> f32 {
  if (FULL_LUMA) { return unpack2x16float(half(bitcast<f32>(word))).x; }
  let pair = unpack2x16float(word);
  return select(pair.x, pair.y, (i & 1u) == 1u);
}

// geometry.sample rounds the normalized coordinate once. Keep the part lost when adding the displacement
// and the remainder of the division. Clip to the border at both quotients to keep the compiler from folding
// the correction into the unnormalization (on the integrated GPU even an identity read could differ).
fn samplePosition(i: i32, d: vec2f, end: f32, zero: f32) -> f32 {
  let a = f32(2 * i) - end;
  let sum = fma(2.0, d.x, a);
  let tail = fma(2.0, d.y, fma(2.0, d.x, a - sum));
  let q = clamp(sum / end, -1.0, 1.0);
  // Round the correction itself before adding it. A rounded reciprocal alone breaks exact halfway ties.
  let r = fma(-q, end, sum) + tail;
  let h = r / end;
  let g = q + clamp(fma(1.0 / end, fma(-h, end, r), h), -1.0, 1.0);
  // Round g + 1 before scaling. NVIDIA otherwise folds the addition into the scale for a projected move.
  let shifted = fma(1.0 + zero, clamp(g, -1.0, 1.0), 1.0);
  return prod(shifted, end * 0.5, zero);
}

// The weights of grid_sample's bilinear read (align_corners, border) at a position already unnormalized and clipped.
struct Bi { x0: u32, y0: u32, x1: u32, y1: u32, nw: f32, ne: f32, sw: f32, se: f32 }

fn bi(ix: f32, iy: f32) -> Bi {
  let fx = floor(ix);
  let fy = floor(iy);
  let ex = fx + 1.0;
  let ey = fy + 1.0;
  let x0 = u32(fx);
  let y0 = u32(fy);
  return Bi(x0, y0, min(x0 + 1u, W - 1u), min(y0 + 1u, H - 1u),
    (ex - ix) * (ey - iy), (ix - fx) * (ey - iy), (ex - ix) * (iy - fy), (ix - fx) * (iy - fy));
}

// The kernel's accumulation: acc = value * weight for the north-west corner, then three fused multiply-adds. A corner
// past the edge has weight 0, so reading the clamped one adds nothing.
fn mix4(b: Bi, nw: f32, ne: f32, sw: f32, se: f32, zero: f32) -> f32 {
  var acc = prod(nw, b.nw, zero);
  acc = fma(ne, b.ne, acc);
  acc = fma(sw, b.sw, acc);
  return fma(se, b.se, acc);
}
