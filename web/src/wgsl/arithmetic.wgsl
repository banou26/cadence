// Arithmetic that gives the reference's bits (out/agents/slice1 notes, section 3; the reference runs on CUDA).
// Pixel (row i, column j) has its centre at x = j, y = i. A frame's luma is half precision, two pixels a word.

// (pin1, step 2) The pinned functions at the end of this file (pin, pmul, padd, pin3, pin4, twoSumP, twoProdP, prcp,
// divN, divCR, divOdd, pinSqrt, fmaExact, samplePositionP; step 3: wholeP, luma16P; step 5: biP, mix4P, halfP, lumaP;
// step 5b: fmaP, the one switch of a fused step)
// give the same bits on every card that rounds each f32 + - * alone to nearest. Their host model is src/link/pinned.ts;
// the words of exactOf hold a card to it.
//
// WHAT THE SPECIFICATION PROMISES, read on 20 Dec 2026 in the W3C Candidate Recommendation Draft of 28 November 2026
// (https://www.w3.org/TR/WGSL/):
// - 15.7.4.1 "Accuracy of Concrete Floating Point Expressions": x + y, x - y, x * y and -x of f32 are "Correctly
//   rounded", and 15.7.4 defines that as the exact result when it is an f32, else "the smallest value in T greater
//   than x, or the largest value in T less than x": EITHER NEIGHBOUR. 15.7.2 "Differences from IEEE-754": "No rounding
//   mode is specified. An implementation may round an intermediate result up or down." So round to nearest is NOT
//   promised: the model assumes it, and the words catch a card that rounds otherwise.
// - x / y: "2.5 ULP for |y| in the range [2^-126, 2^126]". sqrt: "Inherited from 1.0 / inverseSqrt(x)", and
//   inverseSqrt is "2 ULP". fma(x, y, z): "Inherited from x * y + z", and 17.5.32 "fma" says it may be "an ordinary
//   multiply to the target type followed by an ordinary addition". None of the three is used inside these functions.
// - 15.7.5 "Reassociation and Fusion": "An implementation may reassociate operations" and "may fuse operations if the
//   transformed expression is at least as accurate". This is why every operation here goes through the barrier.
// - Subnormals, 15.7.2: "Any inputs or outputs of operations listed in 15.7.4 Floating Point Accuracy may be flushed to
//   zero", and so may "intermediate result values of operations listed in 17.2 Bit Reinterpretation Built-in
//   Functions" (bitcast). So a subnormal is never certain, even through the barrier: these functions flush the ones
//   they make by bits (a zero), and keep their intermediates normal over their domains.
// - 15.7.2 also: "Implementations may ignore the sign field of a floating point zero value", and under the "Finite
//   Math Assumption" a runtime overflow, infinity or NaN gives "an indeterminate value". The words compare zeros
//   without their sign and use no infinity or NaN.
// - Integers to f32, 15.7.6 "Floating Point Conversion": exact when the integer is an f32; else "WGSL does not specify
//   whether the higher or lower representable value is chosen, and different instances of such a conversion may choose
//   differently". samplePositionP converts 2 i only, exact for |i| under 2^23; the others convert none.
// - The barrier, pin(x, z) = bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)) with z a uniform +0 (bits 0x00000000):
//   17.2.1 "bitcast" is "Reinterpretation of bits", and the OR is u32 arithmetic, not a floating point operation, so
//   15.7.5 gives no leave to fuse or regroup float operations across it. It relies on the compiler not knowing z: a
//   uniform buffer is written by the host after the pipeline is made, while an override is a pipeline constant (7.2: its
//   value is fixed "at pipeline-creation time") that a compiler may fold, so the zero is NEVER an override.
//   The specification promises nothing about what an optimizer can prove; the barrier rests on measurement (machine2:
//   two Vulkan drivers; Metal), and the words check it on each card.
// - (pin1, step 5c) WHY AN OR AND NOT AN XOR. A compiler may fold a pinned operation away: 0 + x to x (15.7.2 lets it
//   ignore the sign of a zero; a sum started from the literal 0.0, on an unrolled loop's first step), x * 1.0 to x,
//   x - 0.0 to x. The barriers before and after it then meet, and x ^ z ^ z is x by integer algebra alone, whatever z
//   is: the two XORs cancel, the product before reaches the next sum bare, and a compiler may contract the two into one
//   fma (seen on an integrated AMD adapter in pairs.wgsl decisive, and on this Mac's Metal in a kernel of these shapes:
//   tests/kernels.gpu.test.ts, `barrier`). x | z | z is x | z: a folded operation leaves one barrier, never none. With
//   z = +0 both give x's bits, so the model is the same.
// The zero reaches every function as its last parameter `z`: a module-scope uniform here would take a binding in every
// module that imports this file (15 files of src import it, each module with its own bindings), and an override is
// refused above. The names of the helpers (struct Two, splitP, twoProdS, squareLimbs, roundOddP) are new in every module.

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

// ---------------------------------------------------------------------------------------------------------------
// (pin1, step 2) The pinned functions. Each f32 + - * is one operation whose result goes through the barrier; no fma,
// no card division, no card root. Their domain is written with each; signs and zeros are handled on the bits. The model,
// operation by operation: src/link/pinned.ts; the proofs: tools/pinned-proofs.ts (web/NOTES.md, 20 Dec 2026).

// the barrier: x's bits OR a uniform +0. Not an XOR (vote.wgsl's and measure.wgsl's `opaque`): x ^ z ^ z is x, so two
// barriers that meet where a compiler folds the operation between them cancel (the header above)
fn pin(x: f32, z: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) | bitcast<u32>(z)); }
fn pmul(a: f32, b: f32, z: f32) -> f32 { return pin(a * b, z); }
fn padd(a: f32, b: f32, z: f32) -> f32 { return pin(a + b, z); }
fn pin3(x: vec3f, z: f32) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(x) | vec3u(bitcast<u32>(z))); }
fn pin4(x: vec4f, z: f32) -> vec4f { return bitcast<vec4f>(bitcast<vec4u>(x) | vec4u(bitcast<u32>(z))); }

// hi + lo
struct Two { hi: f32, lo: f32 }

// Knuth's two-sum: hi + lo = a + b exactly (6 pinned operations)
fn twoSumP(a: f32, b: f32, z: f32) -> Two {
  let s = padd(a, b, z);
  let bv = padd(s, -a, z);
  let av = padd(s, -bv, z);
  return Two(s, padd(padd(a, -av, z), padd(b, -bv, z), z));
}

// Veltkamp's split by 4097 = 2^12 + 1: hi of 12 bits, lo of 12 bits with its sign (4 pinned operations)
fn splitP(a: f32, z: f32) -> Two {
  let c = pmul(4097.0, a, z);
  let hi = padd(c, -padd(c, -a, z), z);
  return Two(hi, padd(a, -hi, z));
}

// Dekker's product a b with b's split given (13 pinned operations)
fn twoProdS(a: f32, b: f32, sb: Two, z: f32) -> Two {
  let p = pmul(a, b, z);
  let x = splitP(a, z);
  let e = padd(padd(padd(padd(pmul(x.hi, sb.hi, z), -p, z), pmul(x.hi, sb.lo, z), z), pmul(x.lo, sb.hi, z), z), pmul(x.lo, sb.lo, z), z);
  return Two(p, e);
}

// Dekker's product: hi + lo = a b exactly, no fma (17 pinned operations). Domain: no overflow (|a| and |b| under
// 2^115), and the error term not under 2^-126 (the product at least about 2^-78)
fn twoProdP(a: f32, b: f32, z: f32) -> Two { return twoProdS(a, b, splitP(b, z), z); }

// A reciprocal, deterministic, NOT correctly rounded (at most 1.15 ulp: web/NOTES.md). b = m 2^(e - 127), m in [1, 2):
// a start (32 m^2 - 144 m + 210) / 99, whose error 1 - m y is -T3(2m - 3) / 99, two Newton steps, then the exponent by
// bits (12 pinned operations). Zero or subnormal b: an infinity of its sign; an infinite b: a zero; NaN: NaN; |b| over
// about 2^126 (a result under 2^-126): a zero, flushed by bits. The constants are the f32 of 32/99, -144/99, 210/99.
fn prcp(b: f32, z: f32) -> f32 {
  let u = bitcast<u32>(b);
  let e = (u >> 23u) & 0xffu;
  let m = bitcast<f32>((u & 0x7fffffu) | 0x3f800000u);
  var y = padd(pmul(padd(pmul(bitcast<f32>(0x3ea57eb5u), m, z), bitcast<f32>(0xbfba2e8cu), z), m, z), bitcast<f32>(0x4007c1f0u), z);
  y = padd(y, pmul(y, padd(1.0, -pmul(m, y, z), z), z), z);
  y = padd(y, pmul(y, padd(1.0, -pmul(m, y, z), z), z), z);
  let yb = bitcast<u32>(y);
  let ex = i32(yb >> 23u) - (i32(e) - 127);
  let sign = u & 0x80000000u;
  var out = sign | (u32(ex) << 23u) | (yb & 0x7fffffu);
  if (e == 0u) {
    out = sign | 0x7f800000u;
  } else if (e == 255u) {
    if ((u & 0x7fffffu) != 0u) { out = 0x7fc00000u; } else { out = sign; }
  } else if (ex <= 0) {
    out = sign;
  }
  return bitcast<f32>(out);
}

// a / b deterministic, NOT correctly rounded: a prcp(b) (13 pinned operations)
fn divN(a: f32, b: f32, z: f32) -> f32 { return pmul(a, prcp(b, z), z); }

// a / b correctly rounded to nearest (no tie can occur), with no card division (49 pinned operations, branch-free on its
// domain). On the significands ma, mb in [1, 2): y = prcp(mb), q = ma y, the remainder by Dekker's product, q1 = q + r y
// (within an ulp), then q1's exact remainder r1 = ma - q1 mb (exact: q1 mb is Dekker's pair and ma - hi is exact by
// Sterbenz) against the midpoints q1 +- ulp/2, which lie at r1 = -+ mb ulp / 2 (h, made by bits; below a power of two
// half of it); q1 moved one ulp on its bits; then the exponent by bits. Domain: a and b normal, the quotient normal.
// Outside it: a zero or subnormal a gives a zero (a subnormal is flushed by bits), a quotient under 2^-126 a zero, at or
// over 2^128 an infinity; an infinity or a NaN as IEEE gives them (0/0 and inf/inf NaN). Signs by bits.
fn divCR(a: f32, b: f32, z: f32) -> f32 {
  let ua = bitcast<u32>(a);
  let ub = bitcast<u32>(b);
  let ea = (ua >> 23u) & 0xffu;
  let eb = (ub >> 23u) & 0xffu;
  let sign = (ua ^ ub) & 0x80000000u;
  let ma = bitcast<f32>((ua & 0x7fffffu) | 0x3f800000u);
  let mb = bitcast<f32>((ub & 0x7fffffu) | 0x3f800000u);
  let sb = splitP(mb, z);
  let y = prcp(mb, z);
  let q = pmul(ma, y, z);
  let t = twoProdS(q, mb, sb, z);
  let r = padd(padd(ma, -t.hi, z), -t.lo, z);
  let q1 = padd(q, pmul(r, y, z), z);
  let t1 = twoProdS(q1, mb, sb, z);
  let r1 = padd(padd(ma, -t1.hi, z), -t1.lo, z);
  let qb = bitcast<u32>(q1);
  let eq = (qb >> 23u) & 0xffu;
  let h = bitcast<f32>(((eq - 24u) << 23u) | (ub & 0x7fffffu));
  var hLow = h;
  if ((qb & 0x7fffffu) == 0u) { hLow = bitcast<f32>(((eq - 25u) << 23u) | (ub & 0x7fffffu)); }
  var qf = qb;
  if (r1 > h) { qf = qb + 1u; } else if (r1 < -hLow) { qf = qb - 1u; }
  let ex = i32((qf >> 23u) & 0xffu) + i32(ea) - i32(eb);
  var out = sign | (u32(ex) << 23u) | (qf & 0x7fffffu);
  if (ex >= 255) { out = sign | 0x7f800000u; } else if (ex <= 0) { out = sign; }
  let aNaN = ea == 255u && (ua & 0x7fffffu) != 0u;
  let bNaN = eb == 255u && (ub & 0x7fffffu) != 0u;
  let aInf = ea == 255u && !aNaN;
  let bInf = eb == 255u && !bNaN;
  if (aNaN || bNaN || (aInf && bInf) || (ea == 0u && eb == 0u)) {
    out = 0x7fc00000u;
  } else if (aInf || (eb == 0u && ea != 0u)) {
    out = sign | 0x7f800000u;
  } else if (bInf || ea == 0u) {
    out = sign;
  }
  return bitcast<f32>(out);
}

// s / n for a whole count n whose odd part o is under 2^16, correctly rounded, in integers alone (vote.wgsl's `ninth`
// made general; no f32 operation, so no zero is needed): n = o 2^k; s's significand shifted by sh so that the quotient
// has 24 bits, divided by o in two u32 steps (the first remainder under o, shifted by sh <= 16 bits, stays under 2^32),
// rounded to nearest (o odd: no tie), then 2^k taken from the exponent. A zero or subnormal s: a zero of its sign (a
// subnormal flushed by bits); a quotient under 2^-126: a zero; an infinite or NaN s: s; n = 0: s / 0 as IEEE gives it.
fn divOdd(s: f32, n: u32) -> f32 {
  let b = bitcast<u32>(s);
  let e = (b >> 23u) & 0xffu;
  let sign = b & 0x80000000u;
  let k = countTrailingZeros(n);
  let o = n >> min(k, 31u);
  let L = 32u - countLeadingZeros(o);
  let m = (b & 0x7fffffu) | 0x800000u;
  var sh = L;
  if (m >= (o << (24u - L))) { sh = L - 1u; }
  let qa = m / o;
  let rb = (m % o) << sh;
  let q0 = (qa << sh) + rb / o;
  var q = q0;
  if (2u * (rb % o) > o) { q = q0 + 1u; }
  let ex = i32(e) - i32(sh) - i32(k) - 1 + i32(q >> 23u);
  var out = sign | (u32(ex) << 23u) | (q & 0x7fffffu);
  if (ex <= 0 || e == 0u) { out = sign; }
  if (e == 255u) { out = b; }
  if (n == 0u) {
    if (e == 0u || (e == 255u && (b & 0x7fffffu) != 0u)) { out = 0x7fc00000u; } else { out = sign | 0x7f800000u; }
  }
  return bitcast<f32>(out);
}

// q^2 for q < 2^26 as two u32 limbs (hi, lo), from 13 bit halves (small.wgsl's againstSquare)
fn squareLimbs(q: u32) -> vec2u {
  let qh = q >> 13u;
  let ql = q & 0x1fffu;
  let hh = qh * qh;
  let mid = 2u * qh * ql;
  let ll = ql * ql;
  let lo1 = ll + ((mid & 0x7ffffu) << 13u);
  let lo = lo1 + ((hh & 0x3fu) << 26u);
  var hi = (hh >> 6u) + (mid >> 19u);
  if (lo1 < ll) { hi = hi + 1u; }
  if (lo < lo1) { hi = hi + 1u; }
  return vec2u(hi, lo);
}

// The square root correctly rounded, the card's root never used (19 pinned operations and the walk). x = mx 2^(2h) with
// mx in [1, 4) (a subnormal x normalized by its leading zeros first, so its root is exact too): a start of three pinned
// Newton steps for 1/sqrt(mx) from the integer seed 0x5f375a86, s = mx y with one correction, then small.wgsl's walk in
// integers alone: the root's significand C (C 2^-23 in [1, 2)) moved while mx 2^48 lies past (2C + 1)^2 or under
// (2C - 1)^2, squared exactly in limbs; an odd square never equals mx 2^48, so no midpoint is a root. The walk ends in
// at most one move over every f32 (tools/pinned-proofs.ts); its bound is 4. Zero: x; a negative x: NaN; an infinity or
// a NaN: x.
fn pinSqrt(x: f32, z: f32) -> f32 {
  let b = bitcast<u32>(x);
  let e = (b >> 23u) & 0xffu;
  let frac = b & 0x7fffffu;
  var X = frac | 0x800000u;
  var E = i32(e) - 127;
  if (e == 0u) {
    let lz = countLeadingZeros(frac) - 8u;
    X = frac << lz;
    E = -126 - i32(lz);
  }
  let p = u32(E & 1);
  let X2 = X << p;
  let mx = bitcast<f32>(((127u + p) << 23u) | (X & 0x7fffffu));
  var y = bitcast<f32>(0x5f375a86u - (bitcast<u32>(mx) >> 1u));
  let hx = pmul(0.5, mx, z);
  for (var k = 0; k < 3; k++) { y = pmul(y, padd(1.5, -pmul(hx, pmul(y, y, z), z), z), z); }
  let s0 = pmul(mx, y, z);
  let s = padd(s0, pmul(pmul(0.5, y, z), padd(mx, -pmul(s0, s0, z), z), z), z);
  var C = (clamp(bitcast<u32>(s), 0x3f800000u, 0x3fffffffu) & 0x7fffffu) | 0x800000u;
  let xh = X2 >> 7u;
  let xl = X2 << 25u;
  for (var k = 0; k < 4; k++) {
    let up = squareLimbs(2u * C + 1u);
    if (xh > up.x || (xh == up.x && xl > up.y)) {
      C = C + 1u;
      continue;
    }
    if (C > 0x800000u) {
      let dn = squareLimbs(2u * C - 1u);
      if (xh < dn.x || (xh == dn.x && xl < dn.y)) {
        C = C - 1u;
        continue;
      }
    }
    break;
  }
  var out = (u32(127 + (E >> 1u)) << 23u) | (C & 0x7fffffu);
  if ((b & 0x7fffffffu) == 0u) {
    out = b;
  } else if ((b >> 31u) == 1u) {
    out = 0x7fc00000u;
  } else if (e == 255u) {
    out = b;
  }
  return bitcast<f32>(out);
}

// a + b rounded to odd: two-sum's hi, moved one ulp toward the exact sum when the sum is not an f32 and hi's last bit is 0
fn roundOddP(a: f32, b: f32, z: f32) -> f32 {
  let s = twoSumP(a, b, z);
  let u = bitcast<u32>(s.hi);
  var out = u;
  if (s.lo != 0.0 && (u & 1u) == 0u) {
    if ((s.lo > 0.0) == (s.hi > 0.0)) { out = u + 1u; } else { out = u - 1u; }
  }
  return bitcast<f32>(out);
}

// a b + c rounded once, as a true fused multiply-add, with no fma (30 pinned operations): Boldo and Melquiond's
// emulation by rounding to odd. (ph, pl) = a b exactly, (th, tl) = c + ph exactly, v = RO(tl + pl), the result th + v.
// Domain: twoProdP's, and no overflow.
fn fmaExact(a: f32, b: f32, c: f32, z: f32) -> f32 {
  let p = twoProdP(a, b, z);
  let t = twoSumP(c, p.hi, z);
  return padd(t.hi, roundOddP(t.lo, p.lo, z), z);
}

// (pin1, step 5b) ONE SWITCH for a fused step of the reference (a b + c rounded once where the reference's kernel fuses:
// mix4P's three steps, maps.wgsl's bilinear read). FUSED_BY_CARD is a const of the module's text, never an override or a
// uniform, so that a compiler sees it and drops the other arm. The host writes its one line before this file wherever a
// module is joined (src/wgsl/arithmetic.ts; the card's own fma by default):
// - true: the card's own fma, its result through the barrier (1 operation). Where the card's fma is a true fma this is
//   the fused step; WGSL (17.5.32) lets a card make it a product and a sum, and exactOf's words tell such a card apart
//   (src/link/words.ts, the family `fused`);
// - false: fmaExact, the fused step by emulation on every card that rounds each + - * to nearest (30 pinned operations).
// Both give the same number (the model's fmaExact) wherever the card's fma is a true fma. Domain: fmaExact's.
fn fmaP(a: f32, b: f32, c: f32, z: f32) -> f32 {
  if (FUSED_BY_CARD) { return pin(fma(a, b, c), z); }
  return fmaExact(a, b, c, z);
}

// samplePosition above with every operation pinned (the old one stays for its callers, the renderer among them): the
// quotients by divCR; 1 / end the host's f32 (`inv`); the remainders fma(-q, end, sum) and fma(-h, end, r) by Dekker's
// product (exact: the remainder of a correctly rounded quotient is an f32, sum - p is exact by Sterbenz, and a clipped q
// gives p = end with no error); fma(2.0, x, y) as (x + x) + y (2 x is exact); the last correction fma(1 / end, ., h) by
// fmaExact; g + 1 and (end / 2) times it pinned. Domain: |i| under 2^23 (2 i is an f32), d and end as the kernels give.
// (pin1, step 5b) The correction stays fmaExact whatever FUSED_BY_CARD says: it is not a fused step of the reference
// (the reference rounds the normalized coordinate once; this function reaches that one rounding by an exact remainder and
// a correction), so it needs the fused value on every card, and a card's split fma would move it.
fn samplePositionP(i: i32, d: vec2f, end: f32, inv: f32, z: f32) -> f32 {
  let a = padd(f32(2 * i), -end, z);
  let sum = padd(padd(d.x, d.x, z), a, z);
  let tail = padd(padd(d.y, d.y, z), padd(padd(d.x, d.x, z), padd(a, -sum, z), z), z);
  let q = clamp(divCR(sum, end, z), -1.0, 1.0);
  let t = twoProdP(q, end, z);
  let r = padd(padd(padd(sum, -t.hi, z), -t.lo, z), tail, z);
  let h = divCR(r, end, z);
  let u = twoProdP(h, end, z);
  let inner = padd(padd(r, -u.hi, z), -u.lo, z);
  let g = padd(q, clamp(fmaExact(inv, inner, h, z), -1.0, 1.0), z);
  return pmul(padd(clamp(g, -1.0, 1.0), 1.0, z), pmul(end, 0.5, z), z);
}

// (pin1, step 3) n as an f32, exactly, with no integer conversion: the bits of 2^23 + n, less 2^23 (1 pinned
// operation). WGSL converts an integer exactly only where it is an f32, and the lint cannot see a range, so the kernels
// make their whole numbers here. Domain: n under 2^23.
fn wholeP(n: u32, z: f32) -> f32 { return padd(bitcast<f32>(0x4b000000u | n), -8388608.0, z); }

// (pin1, step 3) luma16 above with every operation pinned (luma16 stays for its other callers): each 16 bit channel
// made an f32 by wholeP, each product rounded alone, then (red + green) + blue. These are luma16's rounded operations
// in its order (fma(a, b, +0) is a b rounded; fma(1, a, b) is a + b rounded), so on a card that rounds each to nearest
// both give the same bits (8 pinned operations). Domain: weights and channels not negative.
fn luma16P(rg: u32, ba: u32, weights: vec3f, z: f32) -> f32 {
  let red = pmul(wholeP(rg & 65535u, z), weights.x, z);
  let green = pmul(wholeP(rg >> 16u, z), weights.y, z);
  let blue = pmul(wholeP(ba & 65535u, z), weights.z, z);
  return padd(padd(red, green, z), blue, z);
}

// (pin1, step 5) bi above with every operation pinned (bi stays for its other callers): the four differences from the
// floors, then each weight their product, each rounded alone, as grid_sample's kernel makes them (no sum follows a
// product there, so nothing is fused) (10 pinned operations). Domain: ix and iy clipped to [0, W - 1] and [0, H - 1].
fn biP(ix: f32, iy: f32, z: f32) -> Bi {
  let fx = floor(ix);
  let fy = floor(iy);
  let x0 = u32(fx);
  let y0 = u32(fy);
  let west = padd(padd(fx, 1.0, z), -ix, z);
  let east = padd(ix, -fx, z);
  let north = padd(padd(fy, 1.0, z), -iy, z);
  let south = padd(iy, -fy, z);
  return Bi(x0, y0, min(x0 + 1u, W - 1u), min(y0 + 1u, H - 1u), pmul(west, north, z), pmul(east, north, z), pmul(west, south, z),
    pmul(east, south, z));
}

// (pin1, step 5) mix4 above with every operation pinned (mix4 stays for its other callers): the first corner's product
// rounded alone, then three fused multiply-adds, as the reference's kernel accumulates (nvcc contracts `acc += v * w`;
// tests/scout.gpu.test.ts holds the fused read to the reference, and measured the plain one apart on the AMD part).
// (pin1, step 5b) The three fused steps are fmaP: the card's own fma through the barrier by default (4 pinned operations;
// mix4's bits where the card's fma is a true fma), or fmaExact (91 pinned operations; the fused value on every card).
// Domain: fmaExact's (a product under about 2^-78 can lose its error term).
fn mix4P(b: Bi, nw: f32, ne: f32, sw: f32, se: f32, z: f32) -> f32 {
  var acc = pmul(nw, b.nw, z);
  acc = fmaP(ne, b.ne, acc, z);
  acc = fmaP(sw, b.sw, acc, z);
  return fmaP(se, b.se, acc, z);
}

// (pin1, step 5) half above with its one product pinned (half stays for its other callers): under 2^-14, x 2^24 is
// exact (a power of two, no overflow), so this is half's rounding to nearest even (1 pinned operation). Domain: x in
// [0, 65504].
fn halfP(x: f32, z: f32) -> u32 {
  let b = bitcast<u32>(x);
  if (b < 0x38800000u) { return u32(round(pmul(x, 16777216.0, z))); }
  return ((b + 0xfffu + ((b >> 13u) & 1u)) >> 13u) - (112u << 10u);
}

// (pin1, step 5) luma above with halfP (luma stays for its other callers): pixel i's luma from its word, a half
// precision pair, or with FULL_LUMA an f32 rounded to half precision first.
fn lumaP(word: u32, i: u32, z: f32) -> f32 {
  if (FULL_LUMA) { return unpack2x16float(halfP(bitcast<f32>(word), z)).x; }
  let pair = unpack2x16float(word);
  if ((i & 1u) == 1u) { return pair.y; }
  return pair.x;
}
