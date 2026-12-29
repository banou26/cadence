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
const CELL: u32 = 4u;

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> xs: array<f32>;            // the identity's positions, columns then rows
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> failures: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> r0: array<f32>;

var<workgroup> found: atomic<u32>;

fn residual(g: vec3u) -> f32 {
  let x = 2u * g.x;
  let y = 2u * g.y;
  return outside(lumaA(x, y, params.zero), xs[x], xs[W + y], params.zero);
}

@compute @workgroup_size(64, 4)
fn residuals(@builtin(global_invocation_id) g: vec3u) {
  r0[g.y * PW + g.x] = residual(g);
}

@compute @workgroup_size(64, 4)
fn reading(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found, 0u); }
  let r = residual(g);
  workgroupBarrier();
  if (r > params.four) { atomicAdd(&found, 1u); }
  workgroupBarrier();
  if (li == 0u) {
    let n = atomicLoad(&found);
    if (n > 0u) { atomicAdd(&counts[params.slot], n); }
  }
}

// 64 by 4 points cover sixteen complete cells. Form each term in parallel,
// then add the sixteen terms of each cell in the reference's raster order.
var<workgroup> terms: array<f32, 256>;
var<workgroup> misses: array<u32, 256>;
var<workgroup> over: atomic<u32>;

fn countCells(r: f32, li: u32) -> f32 {
  if (li == 0u) {
    atomicStore(&found, 0u);
    atomicStore(&over, 0u);
  }
  let z = params.zero;
  let q = pmul(r, params.inv, z);
  terms[li] = divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z);
  misses[li] = u32(r > params.tau);
  workgroupBarrier();
  var energy = z;
  if (li < 16u) {
    var sum = z;
    var failed = 0u;
    for (var dy = 0u; dy < CELL; dy++) {
      for (var dx = 0u; dx < CELL; dx++) {
        let i = dy * 64u + li * CELL + dx;
        sum = padd(sum, terms[i], z);
        failed += misses[i];
      }
    }
    energy = padd(sum, params.tau2, z);
    let n = select(failed, CELL * CELL, energy > pmul(2.0, params.tau2, z));
    if (n > 0u) { atomicAdd(&found, n); }
    if (failed > 0u) { atomicAdd(&over, failed); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let n = atomicLoad(&found);
    let failed = atomicLoad(&over);
    if (n > 0u) { atomicAdd(&counts[params.slot], n); }
    if (failed > 0u) { atomicAdd(&failures[params.slot], failed); }
  }
  return energy;
}

@compute @workgroup_size(64, 4)
fn bound(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  countCells(residual(g), li);
}
