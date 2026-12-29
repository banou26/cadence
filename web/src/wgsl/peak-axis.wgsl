// The subpixel fit and circular shift for one coordinate of a correlation peak.
// Preserve the two roundings around the half extent, even away from a wrap.
fn peakAxis(at: u32, lo: f32, mid: f32, hi: f32, extent: f32, half: f32, tiny: f32, z: f32) -> f32 {
  let d = padd(padd(lo, -pmul(2.0, mid, z), z), hi, z);
  let delta = clamp(divCR(padd(lo, -hi, z), min(pmul(2.0, d, z), tiny), z), -0.5, 0.5);
  var t = padd(padd(wholeP(at, z), delta, z), half, z);
  if (t >= extent) { t = padd(t, -extent, z); }
  return padd(t, -half, z);
}
