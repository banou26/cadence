// The identity's reading of a pair on every other row and column (tracks._readings with the identity alone), and what
// the seed-free scout counts on it: m4, the points over 4 codes (no seed can move a pick with m4 under MOVES), and the
// bound B of out/agents/carbon1/stopbound/proof.txt: the points the identity fails (over tau) or whose cell's
// Geman-McClure energy is over twice the least, which bounds every candidate's decisive support.

// tau2 is f32(tau * tau) and inv f32(1 / f32(tau)): torch divides by a scalar as a multiply by its float reciprocal.
// (pin1, step 5) Pinned: every product and sum of the bound rounded alone (pmul, padd) in the order written before, the
// energy's quotient r^2 / (1 + q^2) by divCR (correctly rounded, as CUDA divides), 2 tau^2 by pmul (exact). The zero is
// `params.zero` (binding 2, byte 16), written by the host as the bits of +0 (src/seeds/index.ts bounds,
// src/scout/index.ts). The reading's arithmetic is interval.wgsl's.
struct Params { four: f32, tau: f32, tau2: f32, inv: f32, zero: f32, slot: u32, p0: u32, p1: u32 }

const PW: u32 = 960u;
const PH: u32 = 540u;
const CELL: u32 = 4u;

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> xs: array<f32>;            // the identity's positions, columns then rows
@group(0) @binding(4) var<storage, read_write> r0: array<f32>;      // PH * PW
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;

var<workgroup> found: atomic<u32>;

// r0 at every point, and the count of points over 4 codes (m4) into counts[slot].
@compute @workgroup_size(16, 16)
fn reading(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found, 0u); }
  workgroupBarrier();
  if (g.x < PW && g.y < PH) {
    let x = 2u * g.x;
    let y = 2u * g.y;
    let r = outside(lumaA(x, y, params.zero), xs[x], xs[W + y], params.zero);
    r0[g.y * PW + g.x] = r;
    if (r > params.four) { atomicAdd(&found, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let c = atomicLoad(&found);
    if (c > 0u) { atomicAdd(&counts[params.slot], c); }
  }
}

// One invocation a cell of 4 x 4 points: tracks._energy of r0 over the cell (summed in raster order, as avg_pool2d
// does), then the count of its points that the identity fails or whose cell energy is over twice the least.
@compute @workgroup_size(16, 16)
fn bound(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found, 0u); }
  workgroupBarrier();
  if (g.x < PW / CELL && g.y < PH / CELL) {
    let z = params.zero;
    var sum = 0.0;
    var failed = 0u;
    for (var dy = 0u; dy < CELL; dy++) {
      for (var dx = 0u; dx < CELL; dx++) {
        let r = r0[(CELL * g.y + dy) * PW + CELL * g.x + dx];
        let q = pmul(r, params.inv, z);
        let e = divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z);
        sum = padd(sum, e, z);
        if (!(r <= params.tau)) { failed++; }
      }
    }
    let energy = padd(sum, params.tau2, z);
    let n = select(failed, CELL * CELL, energy > pmul(2.0, params.tau2, z));
    if (n > 0u) { atomicAdd(&found, n); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let c = atomicLoad(&found);
    if (c > 0u) { atomicAdd(&counts[params.slot], c); }
  }
}
