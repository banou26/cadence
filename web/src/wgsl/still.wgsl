// The still test on luma (spec 3.2: episode.still with the luma for the three channels).
// samples: |L[k + 1] - L[k]| at every 7th pixel in raster order, as keys for the radix select of its 30th percentile.
// count: the pixels of L[k] outside the 3 x 3 range of L[k + 1] read under the identity by more than the threshold.
// (pin1, step 5) interval.wgsl's luma and range read take the zero, `params.zero`; this file's own difference is not
// pinned (the luma is read as it is, the same value).

struct Params { threshold: f32, zero: f32, pick: u32, len: u32 }

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> keys: array<u32>;   // samples: pick * len + sample
@group(0) @binding(4) var<storage, read> xs: array<f32>;           // count: the identity's positions, columns then rows
@group(0) @binding(5) var<storage, read_write> counts: array<atomic<u32>>;

var<workgroup> found: atomic<u32>;

@compute @workgroup_size(256)
fn samples(@builtin(global_invocation_id) g: vec3u) {
  let s = g.x + g.y * 65535u * 256u;
  if (s >= params.len) { return; }
  let i = 7u * s;
  let d = abs(lumaB(i % W, i / W, params.zero) - lumaA(i % W, i / W, params.zero));
  keys[params.pick * params.len + s] = bitcast<u32>(d);   // d >= 0: the bits order as the values
}

@compute @workgroup_size(16, 16)
fn count(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found, 0u); }
  workgroupBarrier();
  if (g.x < W && g.y < H) {
    let r = outside(lumaA(g.x, g.y, params.zero), xs[g.x], xs[W + g.y], params.zero);
    if (r > params.threshold) { atomicAdd(&found, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let c = atomicLoad(&found);
    if (c > 0u) { atomicAdd(&counts[params.pick], c); }
  }
}
