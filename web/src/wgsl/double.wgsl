// A double-float is the sum of two f32 values, with the low part at most half an ulp of the high part.
// Alignment and projection use the same operations. The low parts depend on rounding each operation
// before the next one reads its error. z comes from the caller's uniform.
fn fastTwoSum(a: f32, b: f32, z: f32) -> Two {
  let s = padd(a, b, z);
  return Two(s, padd(b, -padd(s, -a, z), z));
}

fn dfAdd(a: Two, b: Two, z: f32) -> Two {
  let s = twoSumP(a.hi, b.hi, z);
  let t = twoSumP(a.lo, b.lo, z);
  let u = fastTwoSum(s.hi, padd(s.lo, t.hi, z), z);
  return fastTwoSum(u.hi, padd(u.lo, t.lo, z), z);
}

fn dfNeg(a: Two) -> Two { return Two(-a.hi, -a.lo); }
fn dfSub(a: Two, b: Two, z: f32) -> Two { return dfAdd(a, dfNeg(b), z); }

fn dfMul(a: Two, b: Two, z: f32) -> Two {
  let t = twoProdP(a.hi, b.hi, z);
  let crossTerms = padd(pmul(a.hi, b.lo, z), pmul(a.lo, b.hi, z), z);
  return fastTwoSum(t.hi, padd(t.lo, crossTerms, z), z);
}

fn dfMulF(a: Two, b: f32, z: f32) -> Two {
  let t = twoProdP(a.hi, b, z);
  return fastTwoSum(t.hi, padd(t.lo, pmul(a.lo, b, z), z), z);
}

// Reuse one reciprocal of b.hi. Each correction reads the remainder against the original b,
// including b.lo. The last correction recomputes the remainder of the combined quotient.
fn dfQuotient(a: Two, b: Two, inv: f32, z: f32) -> Two {
  let q1 = pmul(a.hi, inv, z);
  let r1 = dfSub(a, dfMulF(b, q1, z), z);
  let q2 = pmul(r1.hi, inv, z);
  let r2 = dfSub(r1, dfMulF(b, q2, z), z);
  let q3 = pmul(r2.hi, inv, z);
  let q = dfAdd(fastTwoSum(q1, q2, z), Two(q3, z), z);
  let r3 = dfSub(a, dfMul(b, q, z), z);
  return dfAdd(q, Two(pmul(r3.hi, inv, z), z), z);
}

fn dfDiv(a: Two, b: Two, z: f32) -> Two {
  return dfQuotient(a, b, prcp(b.hi, z), z);
}
