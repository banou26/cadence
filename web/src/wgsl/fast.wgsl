// Fast Track 2 + Track 3 compute kernels for Cadence on 960x540 luma pyramids.
// Only line comments are used (vite build rejects block comments in WGSL).

override tiledVotes: bool = false;

struct GateParams {
  // Affine transform mapping frame n (x, y) -> frame n+1 (x', y') at 540p
  // Forward warp of prev onto curr samples prev at M^{-1} * curr_p.
  // So inv0/inv1 hold M^{-1} rows: (a, b, tx, movedFlag) and (c, d, ty, tau)
  inv0: vec4f,
  inv1: vec4f,
  // Frame dimensions and control flags: (w, h, hasPrevStat, isFirst)
  dims: vec4u,
}

struct PyrParams {
  srcW: u32,
  srcH: u32,
  dstW: u32,
  dstH: u32,
}

@group(0) @binding(0) var<storage, read> lumaSrc: array<u32>;
@group(0) @binding(1) var dstTex: texture_storage_2d<rgba8unorm, write>;

// Unpack one f16 luma pixel from packed 1920x1080 f16 pairs stored by i420.wgsl storeLuma.
fn readLuma1080(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(lumaSrc[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

@compute @workgroup_size(16, 16)
fn lumaTo540(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 960u || gid.y >= 540u) { return; }
  let sx = gid.x * 2u;
  let sy = gid.y * 2u;
  let a = readLuma1080(sx, sy);
  let b = readLuma1080(sx + 1u, sy);
  let c = readLuma1080(sx, sy + 1u);
  let d = readLuma1080(sx + 1u, sy + 1u);
  let y = clamp((a + b + c + d) * 0.25, 0.0, 1.0);
  textureStore(dstTex, gid.xy, vec4f(y, y, y, 1.0));
}

@group(0) @binding(0) var pyrSrc: texture_2d<f32>;
@group(0) @binding(1) var pyrDst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> pyrP: PyrParams;

@compute @workgroup_size(16, 16)
fn pyrDown(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= pyrP.dstW || gid.y >= pyrP.dstH) { return; }
  let maxS = vec2i(i32(pyrP.srcW) - 1, i32(pyrP.srcH) - 1);
  let bx = i32(gid.x) * 2;
  let by = i32(gid.y) * 2;
  let p00 = textureLoad(pyrSrc, clamp(vec2i(bx, by), vec2i(0), maxS), 0).x;
  let p10 = textureLoad(pyrSrc, clamp(vec2i(bx + 1, by), vec2i(0), maxS), 0).x;
  let p01 = textureLoad(pyrSrc, clamp(vec2i(bx, by + 1), vec2i(0), maxS), 0).x;
  let p11 = textureLoad(pyrSrc, clamp(vec2i(bx + 1, by + 1), vec2i(0), maxS), 0).x;
  let y = (p00 + p10 + p01 + p11) * 0.25;
  textureStore(pyrDst, gid.xy, vec4f(y, y, y, 1.0));
}

// Local high-pass contrast normalization for fade/flash fallback (rezero-fade).
@group(0) @binding(0) var normSrc: texture_2d<f32>;
@group(0) @binding(1) var normDst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> normP: PyrParams;

var<workgroup> normTile: array<f32, 1380>;  // 32 by 16 outputs and a seven-pixel halo.

fn contrastCode(center: f32, sum: f32, sumSq: f32) -> vec4f {
  let mean = sum * (1.0 / 225.0);
  let sigma = sqrt(max(0.0, sumSq * (1.0 / 225.0) - mean * mean));
  let v = clamp((center - mean) / max(sigma, 0.015) * 0.22 + 0.5, 0.0, 1.0);
  return vec4f(v, v, v, 1.0);
}

@compute @workgroup_size(16, 16)
fn contrastNorm(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let maxC = vec2i(i32(normP.dstW) - 1, i32(normP.dstH) - 1);
  let base = vec2i(wid.xy * vec2u(32u, 16u)) - vec2i(7, 7);
  for (var k = li; k < 1380u; k += 256u) {
    let tx = i32(k % 46u);
    let ty = i32(k / 46u);
    normTile[k] = textureLoad(normSrc, clamp(base + vec2i(tx, ty), vec2i(0), maxC), 0).x;
  }
  workgroupBarrier();
  let x = lid.x * 2u;
  let p = vec2u(gid.x * 2u, gid.y);
  if (p.x >= normP.dstW || p.y >= normP.dstH) { return; }
  // Two neighbouring windows use 16 samples per row in the original order.
  var sum = vec2f(0.0);
  var sumSq = vec2f(0.0);
  for (var dy = 0u; dy < 15u; dy++) {
    let row = (lid.y + dy) * 46u + x;
    var previous = normTile[row];
    for (var dx = 0u; dx < 15u; dx++) {
      let value = vec2f(previous, normTile[row + dx + 1u]);
      sum += value;
      sumSq += value * value;
      previous = value.y;
    }
  }
  let center = (lid.y + 7u) * 46u + x + 7u;
  textureStore(normDst, p, contrastCode(normTile[center], sum.x, sumSq.x));
  if (p.x + 1u < normP.dstW) {
    textureStore(normDst, p + vec2u(1u, 0u), contrastCode(normTile[center + 1u], sum.y, sumSq.y));
  }
}

// Bucketed Shi-Tomasi corner extraction: 30x17 tiles of 32x32 px.
// Picks the top 2 corners per tile (top half + bottom half) = up to 1,020 well-spaced ink corners.
@group(0) @binding(0) var cornerImg: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> outCorners: array<vec4f>;

var<workgroup> cLuma: array<f32, 1296>; // 36x36 (32x32 tile + 2px halo on each side)
var<workgroup> cBestScore: array<f32, 256>;
var<workgroup> cBestPos: array<vec2f, 256>;

fn shLuma(x: i32, y: i32) -> f32 {
  return cLuma[y * 36 + x];
}

fn shiTomasiAt(lx: i32, ly: i32) -> f32 {
  var ixx = 0.0;
  var iyy = 0.0;
  var ixy = 0.0;
  for (var oy = -1; oy <= 1; oy++) {
    for (var ox = -1; ox <= 1; ox++) {
      let cx = lx + ox;
      let cy = ly + oy;
      let p00 = shLuma(cx - 1, cy - 1);
      let p10 = shLuma(cx,     cy - 1);
      let p20 = shLuma(cx + 1, cy - 1);
      let p01 = shLuma(cx - 1, cy);
      let p21 = shLuma(cx + 1, cy);
      let p02 = shLuma(cx - 1, cy + 1);
      let p12 = shLuma(cx,     cy + 1);
      let p22 = shLuma(cx + 1, cy + 1);
      let gx = ((p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02)) * 0.25;
      let gy = ((p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20)) * 0.25;
      ixx += gx * gx;
      iyy += gy * gy;
      ixy += gx * gy;
    }
  }
  let tr = ixx + iyy;
  let diff = ixx - iyy;
  let disc = sqrt(max(0.0, diff * diff + 4.0 * ixy * ixy));
  return 0.5 * (tr - disc);
}

@compute @workgroup_size(16, 16)
fn harrisBuckets(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let maxC = vec2i(959, 539);
  let base = vec2i(wid.xy * 32u) - vec2i(2, 2);
  for (var k = li; k < 1296u; k += 256u) {
    let tx = i32(k % 36u);
    let ty = i32(k / 36u);
    cLuma[k] = textureLoad(cornerImg, clamp(base + vec2i(tx, ty), vec2i(0), maxC), 0).x;
  }
  workgroupBarrier();

  var bestS = -1.0;
  var bestP = vec2f(0.0);
  for (var sy = 0; sy < 2; sy++) {
    for (var sx = 0; sx < 2; sx++) {
      let px = i32(lid.x) * 2 + sx;
      let py = i32(lid.y) * 2 + sy;
      let gx = i32(wid.x) * 32 + px;
      let gy = i32(wid.y) * 32 + py;
      if (gx >= 4 && gx < 956 && gy >= 4 && gy < 536) {
        let s = shiTomasiAt(px + 2, py + 2);
        if (s > bestS) {
          bestS = s;
          bestP = vec2f(f32(gx), f32(gy));
        }
      }
    }
  }
  cBestScore[li] = bestS;
  cBestPos[li] = bestP;
  workgroupBarrier();

  // Reduce within top half (li 0..127) and bottom half (li 128..255) independently.
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    let sub = li & 127u;
    if (sub < stride) {
      let other = li + stride;
      if (cBestScore[other] > cBestScore[li]) {
        cBestScore[li] = cBestScore[other];
        cBestPos[li] = cBestPos[other];
      }
    }
    workgroupBarrier();
  }

  let tileIdx = wid.y * 30u + wid.x;
  if (li == 0u) {
    let ok = select(0.0, 1.0, cBestScore[0] > 0.0005);
    outCorners[tileIdx * 2u] = vec4f(cBestPos[0], cBestScore[0], ok);
  }
  if (li == 128u) {
    let ok = select(0.0, 1.0, cBestScore[128] > 0.0005);
    outCorners[tileIdx * 2u + 1u] = vec4f(cBestPos[128], cBestScore[128], ok);
  }
}

// Workgroup-per-corner 4-level forward-backward pyramidal Lucas-Kanade tracker.
// Each workgroup has 32 lanes; lanes 0..24 evaluate the 5x5 patch in parallel.
@group(0) @binding(0) var prev0: texture_2d<f32>;
@group(0) @binding(1) var prev1: texture_2d<f32>;
@group(0) @binding(2) var prev2: texture_2d<f32>;
@group(0) @binding(3) var prev3: texture_2d<f32>;
@group(0) @binding(4) var curr0: texture_2d<f32>;
@group(0) @binding(5) var curr1: texture_2d<f32>;
@group(0) @binding(6) var curr2: texture_2d<f32>;
@group(0) @binding(7) var curr3: texture_2d<f32>;
struct LkParams {
  initDx: f32,
  initDy: f32,
  pad0: f32,
  pad1: f32,
}

@group(0) @binding(8) var lkSamp: sampler;
@group(0) @binding(9) var<storage, read> lkPts: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> lkFlows: array<vec4f>;
@group(0) @binding(11) var<uniform> lkP: LkParams;

var<workgroup> lkPatch: array<vec4f, 32>;
var<workgroup> lkMean: array<f32, 32>;
var<workgroup> lkResidual: array<vec2f, 32>;
var<workgroup> lkCurP: vec2f;
var<workgroup> lkFwdP: vec2f;
var<workgroup> lkValid: f32;

fn sampleLv(isCurr: bool, lv: u32, p: vec2f) -> f32 {
  let dims = select(
    select(
      select(vec2f(120.0, 68.0), vec2f(240.0, 135.0), lv == 2u),
      vec2f(480.0, 270.0),
      lv == 1u
    ),
    vec2f(960.0, 540.0),
    lv == 0u
  );
  let uv = (p + 0.5) / dims;
  if (!isCurr) {
    if (lv == 0u) { return textureSampleLevel(prev0, lkSamp, uv, 0.0).x; }
    if (lv == 1u) { return textureSampleLevel(prev1, lkSamp, uv, 0.0).x; }
    if (lv == 2u) { return textureSampleLevel(prev2, lkSamp, uv, 0.0).x; }
    return textureSampleLevel(prev3, lkSamp, uv, 0.0).x;
  } else {
    if (lv == 0u) { return textureSampleLevel(curr0, lkSamp, uv, 0.0).x; }
    if (lv == 1u) { return textureSampleLevel(curr1, lkSamp, uv, 0.0).x; }
    if (lv == 2u) { return textureSampleLevel(curr2, lkSamp, uv, 0.0).x; }
    return textureSampleLevel(curr3, lkSamp, uv, 0.0).x;
  }
}

// Keep the five stages explicit. Merging additions between barriers can
// change rounding enough to affect a marginal corner.
fn reducePatch(li: u32) {
  workgroupBarrier();
  if (li < 16u) { lkPatch[li] += lkPatch[li + 16u]; }
  workgroupBarrier();
  if (li < 8u) { lkPatch[li] += lkPatch[li + 8u]; }
  workgroupBarrier();
  if (li < 4u) { lkPatch[li] += lkPatch[li + 4u]; }
  workgroupBarrier();
  if (li < 2u) { lkPatch[li] += lkPatch[li + 2u]; }
  workgroupBarrier();
  if (li < 1u) { lkPatch[li] += lkPatch[li + 1u]; }
  workgroupBarrier();
}

fn reduceMean(li: u32) {
  workgroupBarrier();
  if (li < 16u) { lkMean[li] += lkMean[li + 16u]; }
  workgroupBarrier();
  if (li < 8u) { lkMean[li] += lkMean[li + 8u]; }
  workgroupBarrier();
  if (li < 4u) { lkMean[li] += lkMean[li + 4u]; }
  workgroupBarrier();
  if (li < 2u) { lkMean[li] += lkMean[li + 2u]; }
  workgroupBarrier();
  if (li < 1u) { lkMean[li] += lkMean[li + 1u]; }
  workgroupBarrier();
}

fn reduceResidual(li: u32) {
  workgroupBarrier();
  if (li < 16u) { lkResidual[li] += lkResidual[li + 16u]; }
  workgroupBarrier();
  if (li < 8u) { lkResidual[li] += lkResidual[li + 8u]; }
  workgroupBarrier();
  if (li < 4u) { lkResidual[li] += lkResidual[li + 4u]; }
  workgroupBarrier();
  if (li < 2u) { lkResidual[li] += lkResidual[li + 2u]; }
  workgroupBarrier();
  if (li < 1u) { lkResidual[li] += lkResidual[li + 1u]; }
  workgroupBarrier();
}

fn runDir(pStart: vec2f, pInit: vec2f, forward: bool, li: u32) -> vec3f {
  var solved = 0.0;
  if (li == 0u) { lkCurP = pInit; }
  workgroupBarrier();
  let isActive = li < 25u;
  let dx = f32(i32(li % 5u) - 2);
  let dy = f32(i32(li / 5u) - 2);
  let off = vec2f(dx, dy);

  for (var ilv = 0u; ilv < 4u; ilv++) {
    let lv = 3u - ilv;
    let scale = f32(1u << lv);
    let q0 = pStart / scale;
    let invS = 1.0 / scale;
    var i0 = 0.0;
    var ix = 0.0;
    var iy = 0.0;
    var gxx = 0.0;
    var gyy = 0.0;
    var gxy = 0.0;
    if (isActive) {
      i0 = sampleLv(!forward, lv, q0 + off);
      ix = (sampleLv(!forward, lv, q0 + off + vec2f(1.0, 0.0)) - sampleLv(!forward, lv, q0 + off - vec2f(1.0, 0.0))) * 0.5;
      iy = (sampleLv(!forward, lv, q0 + off + vec2f(0.0, 1.0)) - sampleLv(!forward, lv, q0 + off - vec2f(0.0, 1.0))) * 0.5;
      gxx = ix * ix;
      gyy = iy * iy;
      gxy = ix * iy;
    }
    // Only the target samples change while refining this level. Sum
    // the source gradient products once, in the same tree as its mean.
    lkPatch[li] = vec4f(gxx, gyy, gxy, i0);
    reducePatch(li);
    let h = workgroupUniformLoad(&lkPatch[0]);
    let mean0 = h.w * (1.0 / 25.0);
    let det = h.x * h.y - h.z * h.z;
    if (!(det > 1e-6)) { continue; }
    solved = 1.0;
    let iters = select(6, 7, lv == 0u);
    for (var it = 0; it < iters; it++) {
      let q1 = lkCurP * invS;
      var i1 = 0.0;
      if (isActive) {
        i1 = sampleLv(forward, lv, q1 + off);
      }
      lkMean[li] = select(0.0, i1, isActive);
      reduceMean(li);
      let mean1 = lkMean[0] * (1.0 / 25.0);
      var bx = 0.0;
      var by = 0.0;
      if (isActive) {
        let dt = (i0 - mean0) - (i1 - mean1);
        bx = ix * dt;
        by = iy * dt;
      }
      lkResidual[li] = vec2f(bx, by);
      reduceResidual(li);
      if (li == 0u) {
        let b = lkResidual[0];
        let ux = (h.y * b.x - h.z * b.y) / det;
        let uy = (-h.z * b.x + h.x * b.y) / det;
        let step = clamp(vec2f(ux, uy), vec2f(-4.0), vec2f(4.0)) * scale;
        lkCurP = clamp(lkCurP + step, vec2f(0.0), vec2f(959.0, 539.0));
      }
      workgroupBarrier();
    }
  }
  return vec3f(lkCurP, solved);
}

@compute @workgroup_size(32)
fn pyrlkFB(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let idx = wid.x;
  let pt = lkPts[idx];
  if (pt.w < 0.5) {
    if (li == 0u) { lkFlows[idx] = vec4f(0.0); }
    return;
  }
  let p0 = pt.xy;
  let pInit = clamp(p0 + vec2f(lkP.initDx, lkP.initDy), vec2f(0.0), vec2f(959.0, 539.0));
  let p1 = runDir(p0, pInit, true, li);
  if (li == 0u) { lkFwdP = p1.xy; }
  workgroupBarrier();
  let pb = runDir(lkFwdP, p0, false, li);
  if (li == 0u) {
    let err = length(p0 - pb.xy);
    let inb = lkFwdP.x >= 1.0 && lkFwdP.x < 959.0 && lkFwdP.y >= 1.0 && lkFwdP.y < 539.0;
    // If every level was singular, the output is only the initial
    // guess. The reverse guess starts exactly at the original corner.
    let ok = inb && p1.z > 0.0 && pb.z > 0.0 && err < 0.55;
    // Corners are at least four pixels from the boundary. Zero x means
    // no corner, zero y means the return trip rejected its motion.
    lkFlows[idx] = vec4f(lkFwdP - p0, p0.x, select(0.0, p0.y, ok));
  }
}

// Pass A of Track 3 gate: per-32x32-tile mean (curr - warped) and (curr - prev) + flat |diff| sum for tau.
@group(0) @binding(0) var gPrev: texture_2d<f32>;
@group(0) @binding(1) var gCurr: texture_2d<f32>;
@group(0) @binding(2) var gSamp: sampler;
@group(0) @binding(3) var<uniform> gp: GateParams;
struct TileMeans {
  offsets: array<vec4f, 510>,
  flat: array<vec2f, 510>,
}
@group(0) @binding(4) var<storage, read_write> tileMeans: TileMeans;

var<workgroup> tmAcc: array<vec4f, 256>;
var<workgroup> tmFirst: vec4f;

// Each 32 by 32 tile also reads its right and lower neighbours.
var<workgroup> meanPixels: array<f32, 1089>;

@compute @workgroup_size(16, 16)
fn tileMean540(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  var dw = 0.0;
  var ds = 0.0;
  var vc = 0.0;
  var diffs = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var flats = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  let wF = f32(gp.dims.x);
  let hF = f32(gp.dims.y);
  if (tiledVotes) {
    for (var i = li; i < 1089u; i += 256u) {
      let p = vec2f(wid.xy * 32u + vec2u(i % 33u, i / 33u)) + 0.5;
      meanPixels[i] = textureSampleLevel(gCurr, gSamp, p / vec2f(wF, hF), 0.0).x;
    }
    workgroupBarrier();
  }
  for (var sy = 0u; sy < 2u; sy++) {
    for (var sx = 0u; sx < 2u; sx++) {
      let k = sy * 2u + sx;
      let x = wid.x * 32u + lid.x * 2u + sx;
      let y = wid.y * 32u + lid.y * 2u + sy;
      if (x < gp.dims.x && y < gp.dims.y) {
        let p = vec2f(f32(x), f32(y)) + 0.5;
        let uvC = p / vec2f(wF, hF);
        let wp = vec2f(gp.inv0.x * p.x + gp.inv0.y * p.y + gp.inv0.z, gp.inv1.x * p.x + gp.inv1.y * p.y + gp.inv1.z);
        let pixel = (2u * lid.y + sy) * 33u + 2u * lid.x + sx;
        var c: f32;
        if (tiledVotes) { c = meanPixels[pixel]; }
        else { c = textureSampleLevel(gCurr, gSamp, uvC, 0.0).x; }
        let s = textureSampleLevel(gPrev, gSamp, uvC, 0.0).x;
        ds += c - s;
        if (wp.x >= 2.5 && wp.x < wF - 2.5 && wp.y >= 2.5 && wp.y < hF - 2.5) {
          let w = textureSampleLevel(gPrev, gSamp, wp / vec2f(wF, hF), 0.0).x;
          let diff = c - w;
          dw += diff;
          vc += 1.0;
          diffs[k] = diff;
          // Approximate flatness using neighbor delta
          var cr: f32;
          var cd: f32;
          if (tiledVotes) {
            cr = meanPixels[pixel + 1u];
            cd = meanPixels[pixel + 33u];
          } else {
            cr = textureSampleLevel(gCurr, gSamp, (p + vec2f(1.0, 0.0)) / vec2f(wF, hF), 0.0).x;
            cd = textureSampleLevel(gCurr, gSamp, (p + vec2f(0.0, 1.0)) / vec2f(wF, hF), 0.0).x;
          }
          if (abs(cr - c) + abs(cd - c) < 0.025) {
            flats[k] = 1.0;
          }
        }
      }
    }
  }
  tmAcc[li] = vec4f(dw, ds, vc, 0.0);
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (li < stride) { tmAcc[li] += tmAcc[li + stride]; }
    workgroupBarrier();
  }
  if (li == 0u) { tmFirst = tmAcc[0]; }
  workgroupBarrier();
  let tileDelta = select(0.0, tmFirst.x / tmFirst.z, tmFirst.z > 16.0);
  var fa = 0.0;
  var fc = 0.0;
  for (var k = 0u; k < 4u; k++) {
    fa += flats[k] * abs(diffs[k] - tileDelta);
    fc += flats[k];
  }
  tmAcc[li] = vec4f(fa, fc, 0.0, 0.0);
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (li < stride) { tmAcc[li] += tmAcc[li + stride]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    let tIdx = wid.y * 30u + wid.x;
    // The still sum covers every in-frame sample, even where the warp is invalid.
    let size = min(vec2u(32u), gp.dims.xy - wid.xy * 32u);
    tileMeans.offsets[tIdx] = vec4f(tmFirst.xyz, f32(size.x * size.y));
    tileMeans.flat[tIdx] = tmAcc[0].xy;
  }
}

// Pass B of Track 3 gate: shared-memory +/-0.5 px (540p, +/-1.0 px at 1080p) interval residuals,
// 3-frame persistent stationary check, bidirectional 3-frame unsupported check,
// and per-16x16-block counts (JS aggregates 2x2 blocks for 32x32 window max with zero write races).
@group(0) @binding(0) var gPrev2: texture_2d<f32>;
@group(0) @binding(1) var gCurr2: texture_2d<f32>;
@group(0) @binding(2) var gSamp2: sampler;
@group(0) @binding(3) var<uniform> gp2: GateParams;
@group(0) @binding(4) var<storage, read> tileMeansIn: TileMeans;
@group(0) @binding(5) var<storage, read> prevStatBits: array<u32>;
@group(0) @binding(6) var<storage, read_write> currStatBits: array<u32>;
@group(0) @binding(7) var<storage, read_write> outBlocks: array<u32>;
@group(0) @binding(8) var<storage, read> prevUnsupBits: array<u32>;
@group(0) @binding(9) var<storage, read_write> currUnsupBits: array<u32>;

var<workgroup> wTile: array<f32, 324>; // 18x18 warped prev + deltaL
var<workgroup> cTile: array<f32, 324>; // current samples including the gradient halo
var<workgroup> sTile: array<f32, 324>; // 18x18 still prev + deltaS

var<workgroup> red0: array<vec4u, 256>; // stationary, unsupported, changed, valid
var<workgroup> redBoth: array<u32, 256>; // bothUnsup
var<workgroup> wgStatOk: array<u32, 256>;
var<workgroup> wgUnsupOk: array<u32, 256>;

// Each 32-pixel word needs six bits per count. The upper two bits
// carry a separate flag that is used only for the stationary mask.
var<workgroup> gateFlags: array<u32, 256>;
var<workgroup> gateParts: array<vec3u, 32>;
var<workgroup> wordCounts: array<u32, 8>;

// Valid warped positions are two or more pixels from the edge. Each
// word holds two 16-pixel rows. Only a tile edge needs an adjacent word.
fn nearbyUnsupported(x: u32, y: u32) -> u32 {
  let column = x >> 4u;
  let bit = x & 15u;
  let mask = (7u << bit) >> 1u;
  var hit = 0u;
  for (var row = y - 1u; row <= y + 1u; row++) {
    let word = ((row >> 4u) * 60u + column) * 8u + ((row & 15u) >> 1u);
    let shift = (row & 1u) * 16u;
    hit |= (prevUnsupBits[word] >> shift) & 65535u & mask;
    if (bit == 0u) {
      hit |= (prevUnsupBits[word - 8u] >> (shift + 15u)) & 1u;
    } else if (bit == 15u) {
      hit |= (prevUnsupBits[word + 8u] >> shift) & 1u;
    }
  }
  return min(hit, 1u);
}

fn smoothedOffset(tx: i32, ty: i32) -> vec2f {
  var sw = 0.0;
  var ss = 0.0;
  var vc = 0.0;
  var sc = 0.0;
  for (var oy = -1; oy <= 1; oy++) {
    let yy = clamp(ty + oy, 0, 16);
    for (var ox = -1; ox <= 1; ox++) {
      let xx = clamp(tx + ox, 0, 29);
      let m = tileMeansIn.offsets[u32(yy * 30 + xx)];
      sw += m.x;
      ss += m.y;
      vc += m.z;
      sc += m.w;
    }
  }
  return vec2f(select(0.0, sw / vc, vc > 16.0), ss / sc);
}

@compute @workgroup_size(16, 16)
fn gate540(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let wF = f32(gp2.dims.x);
  let hF = f32(gp2.dims.y);
  let base = vec2i(wid.xy * 16u) - vec2i(1, 1);
  let offs = smoothedOffset(i32(wid.x >> 1u), i32(wid.y >> 1u));
  let deltaL = offs.x;
  let deltaS = offs.y;

  for (var k = li; k < 324u; k += 256u) {
    let tx = i32(k % 18u);
    let ty = i32(k / 18u);
    let p = vec2f(base + vec2i(tx, ty)) + 0.5;
    let wp = vec2f(gp2.inv0.x * p.x + gp2.inv0.y * p.y + gp2.inv0.z, gp2.inv1.x * p.x + gp2.inv1.y * p.y + gp2.inv1.z);
    wTile[k] = textureSampleLevel(gPrev2, gSamp2, wp / vec2f(wF, hF), 0.0).x + deltaL;
    if (tiledVotes) { cTile[k] = textureSampleLevel(gCurr2, gSamp2, p / vec2f(wF, hF), 0.0).x; }
    sTile[k] = textureSampleLevel(gPrev2, gSamp2, p / vec2f(wF, hF), 0.0).x + deltaS;
  }
  workgroupBarrier();

  let wgIdx = wid.y * 60u + wid.x;
  var isSt3 = 0u;
  var isUnsup = 0u;
  var isBothUnsup = 0u;
  var isChanged = 0u;
  var isValid = 0u;
  var esOkFlag = 0u;

  if (gid.x < gp2.dims.x && gid.y < gp2.dims.y) {
    let p = vec2f(gid.xy) + 0.5;
    let wp = vec2f(gp2.inv0.x * p.x + gp2.inv0.y * p.y + gp2.inv0.z, gp2.inv1.x * p.x + gp2.inv1.y * p.y + gp2.inv1.z);
    let valid = wp.x >= 2.5 && wp.x < wF - 2.5 && wp.y >= 2.5 && wp.y < hF - 2.5;
    let lx = lid.x + 1u;
    let ly = lid.y + 1u;
    let rU = (ly - 1u) * 18u;
    let rC = ly * 18u;
    let rD = (ly + 1u) * 18u;
    var c: f32;
    if (tiledVotes) { c = cTile[rC + lx]; }
    else { c = textureSampleLevel(gCurr2, gSamp2, p / vec2f(wF, hF), 0.0).x; }

    // 9 bilinear samples at +/-0.5 px (540p, matching +/-1.0 px at 1080p) inside wTile.
    let wc = wTile[rC + lx];
    let wl = wTile[rC + lx - 1u];
    let wr = wTile[rC + lx + 1u];
    let wu = wTile[rU + lx];
    let wd = wTile[rD + lx];
    let wul = wTile[rU + lx - 1u];
    let wur = wTile[rU + lx + 1u];
    let wdl = wTile[rD + lx - 1u];
    let wdr = wTile[rD + lx + 1u];
    let whl = 0.5 * (wc + wl);
    let whr = 0.5 * (wc + wr);
    let whu = 0.5 * (wc + wu);
    let whd = 0.5 * (wc + wd);
    let wqul = 0.25 * (wc + wl + wu + wul);
    let wqur = 0.25 * (wc + wr + wu + wur);
    let wqdl = 0.25 * (wc + wl + wd + wdl);
    let wqdr = 0.25 * (wc + wr + wd + wdr);
    var loW = min(wc, min(min(whl, whr), min(whu, whd)));
    loW = min(loW, min(min(wqul, wqur), min(wqdl, wqdr)));
    var hiW = max(wc, max(max(whl, whr), max(whu, whd)));
    hiW = max(hiW, max(max(wqul, wqur), max(wqdl, wqdr)));

    // 9 bilinear samples at +/-0.5 px inside sTile.
    let sc = sTile[rC + lx];
    let sl = sTile[rC + lx - 1u];
    let sr = sTile[rC + lx + 1u];
    let su = sTile[rU + lx];
    let sd = sTile[rD + lx];
    let sul = sTile[rU + lx - 1u];
    let sur = sTile[rU + lx + 1u];
    let sdl = sTile[rD + lx - 1u];
    let sdr = sTile[rD + lx + 1u];
    let shl = 0.5 * (sc + sl);
    let shr = 0.5 * (sc + sr);
    let shu = 0.5 * (sc + su);
    let shd = 0.5 * (sc + sd);
    let squl = 0.25 * (sc + sl + su + sul);
    let squr = 0.25 * (sc + sr + su + sur);
    let sqdl = 0.25 * (sc + sl + sd + sdl);
    let sqdr = 0.25 * (sc + sr + sd + sdr);
    var loS = min(sc, min(min(shl, shr), min(shu, shd)));
    loS = min(loS, min(min(squl, squr), min(sqdl, sqdr)));
    var hiS = max(sc, max(max(shl, shr), max(shu, shd)));
    hiS = max(hiS, max(max(squl, squr), max(sqdl, sqdr)));

    let tau = gp2.inv1.w; // normalized [0, 1] scale
    let emMargin = max(3.0 / 255.0, 1.5 * tau);
    let emBadThr = max(7.0 / 255.0, 3.0 * tau);
    let chgThr = max(3.5 / 255.0, 2.2 * tau);
    let okThr = max(4.5 / 255.0, 2.0 * tau);
    let em = max(0.0, max(c - (hiW + emMargin), (loW - emMargin) - c));
    let esHalf = max(0.0, max(c - hiS, loS - c));
    let es = max(0.0, max(c - (hiS + emMargin), (loS - emMargin) - c));

    let gxS = sr - sl;
    let gyS = sd - su;
    let gradS = sqrt(gxS * gxS + gyS * gyS) * 0.5;
    var cr: f32;
    var cl: f32;
    var cd: f32;
    var cu: f32;
    if (tiledVotes) {
      cr = cTile[rC + lx + 1u];
      cl = cTile[rC + lx - 1u];
      cd = cTile[rD + lx];
      cu = cTile[rU + lx];
    } else {
      cr = textureSampleLevel(gCurr2, gSamp2, (p + vec2f(1.0, 0.0)) / vec2f(wF, hF), 0.0).x;
      cl = textureSampleLevel(gCurr2, gSamp2, (p - vec2f(1.0, 0.0)) / vec2f(wF, hF), 0.0).x;
      cd = textureSampleLevel(gCurr2, gSamp2, (p + vec2f(0.0, 1.0)) / vec2f(wF, hF), 0.0).x;
      cu = textureSampleLevel(gCurr2, gSamp2, (p - vec2f(0.0, 1.0)) / vec2f(wF, hF), 0.0).x;
    }
    let gradC = sqrt((cr - cl) * (cr - cl) + (cd - cu) * (cd - cu)) * 0.5;
    let edgeHi = max(gradS, gradC) > (14.0 / 255.0);

    let esOk = es <= okThr;
    if (esOk && gradC > (14.0 / 255.0)) { esOkFlag = 1u; }
    if (valid) {
      isValid = 1u;
      if (esHalf > chgThr) { isChanged = 1u; }
      if (em > emBadThr) {
        isUnsup = 1u;
        if (gp2.dims.z != 0u) {
          let previous = vec2u(round(wp - 0.5));
          isBothUnsup = nearbyUnsupported(previous.x, previous.y);
        }
      }
      let moved = gp2.inv0.w > 0.5;
      if (moved && edgeHi && esOk && em > es + (10.0 / 255.0) && gp2.dims.z != 0u) {
        let word = prevStatBits[wgIdx * 8u + (li >> 5u)];
        if (((word >> (li & 31u)) & 1u) != 0u) {
          isSt3 = 1u;
        }
      }
    }
  }

  storeGate(wgIdx, li, isSt3, isUnsup, isBothUnsup, isChanged, isValid, esOkFlag);
}

// Five counts up to 256. The host adds four blocks in the first word
// and a complete row of 60 blocks in the second before unpacking.
fn writeCounts(tileIndex: u32, marks: vec3u, pixels: vec2u) {
  outBlocks[2u * tileIndex] = marks.x | (marks.y << 11u) | (marks.z << 22u);
  outBlocks[2u * tileIndex + 1u] = pixels.x | (pixels.y << 16u);
}

fn storeGate(tileIndex: u32, li: u32, still: u32, unsupported: u32, both: u32, changed: u32, valid: u32, stationary: u32) {
  if (!tiledVotes) {
    wgStatOk[li] = stationary;
    wgUnsupOk[li] = unsupported;
    red0[li] = vec4u(still, unsupported, changed, valid);
    redBoth[li] = both;
    workgroupBarrier();

    if (li < 8u) {
      var maskS = 0u;
      var maskU = 0u;
      let baseI = li * 32u;
      for (var b = 0u; b < 32u; b++) {
        maskS |= (wgStatOk[baseI + b] << b);
        maskU |= (wgUnsupOk[baseI + b] << b);
      }
      currStatBits[tileIndex * 8u + li] = maskS;
      currUnsupBits[tileIndex * 8u + li] = maskU;
    }

    for (var stride = 128u; stride > 0u; stride >>= 1u) {
      if (li < stride) {
        red0[li] += red0[li + stride];
        redBoth[li] += redBoth[li + stride];
      }
      workgroupBarrier();
    }
    if (li == 0u) {
      writeCounts(tileIndex, vec3u(red0[0].xy, redBoth[0]), red0[0].zw);
    }
    return;
  }

  gateFlags[li] = still | (unsupported << 6u) | (both << 12u) |
    (changed << 18u) | (valid << 24u) | (stationary << 30u);
  workgroupBarrier();
  // Four lanes share a word. Each lane sets a disjoint set of eight bits.
  if (li < 32u) {
    let word = li / 4u;
    var total = 0u;
    var maskS = 0u;
    var maskU = 0u;
    for (var i = li % 4u; i < 32u; i += 4u) {
      let v = gateFlags[word * 32u + i];
      total += v & 0x3fffffffu;
      maskS |= (v >> 30u) << i;
      maskU |= ((v >> 6u) & 1u) << i;
    }
    gateParts[li] = vec3u(total, maskS, maskU);
  }
  workgroupBarrier();
  if (li < 8u) {
    var count = 0u;
    var region = vec2u(0u);
    for (var i = 0u; i < 4u; i++) {
      let part = gateParts[li * 4u + i];
      count += part.x;
      region |= part.yz;
    }
    wordCounts[li] = count;
    currStatBits[tileIndex * 8u + li] = region.x;
    currUnsupBits[tileIndex * 8u + li] = region.y;
  }
  workgroupBarrier();
  // Unpack before adding the eight words. A full block needs nine bits.
  if (li == 0u) {
    var first = vec3u(0u);
    var last = vec2u(0u);
    for (var i = 0u; i < 8u; i++) {
      let w = wordCounts[i];
      first += (vec3u(w) >> vec3u(0u, 6u, 12u)) & vec3u(63u);
      last += (vec2u(w) >> vec2u(18u, 24u)) & vec2u(63u);
    }
    writeCounts(tileIndex, first, last);
  }
}

// Compact 1080p 3x3 rough(id) still-motion counter (2x2 strided interior, matches still-rgb.wgsl semantics on luma).
@group(0) @binding(0) var<storage, read> stillA: array<u32>;
@group(0) @binding(1) var<storage, read> stillB: array<u32>;
@group(0) @binding(2) var<storage, read_write> stillOut: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> stillP: vec4u;

var<workgroup> stAcc: array<u32, 256>;

fn readStillA(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(stillA[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn readStillB(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(stillB[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

@compute @workgroup_size(16, 16)
fn still1080(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  var hit = 0u;
  if (gid.x < 958u && gid.y < 538u) {
    let x = gid.x * 2u + 1u;
    let y = gid.y * 2u + 1u;
    let a = readStillA(x, y);
    var loB = 10.0;
    var hiB = -10.0;
    for (var dy = -1; dy <= 1; dy++) {
      let py = u32(i32(y) + dy);
      for (var dx = -1; dx <= 1; dx++) {
        let px = u32(i32(x) + dx);
        let b = readStillB(px, py);
        loB = min(loB, b);
        hiB = max(hiB, b);
      }
    }
    let d = max(0.0, max(a - hiB, loB - a));
    hit = select(0u, 1u, d > (3.0 / 255.0));
  }
  stAcc[li] = hit;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (li < stride) { stAcc[li] += stAcc[li + stride]; }
    workgroupBarrier();
  }
  if (li == 0u && stAcc[0] != 0u) {
    atomicAdd(&stillOut[stillP.x], stAcc[0]);
  }
}

// 1080p static graphic mask matching src/wgsl/graphic.wgsl semantics on packed f16 luma.
struct GraphicMarkParams {
  fwd0: vec4f,
  fwd1: vec4f,
  inv0: vec4f,
  inv1: vec4f,
  info: vec4u,
}

struct GraphicCountParams {
  at: u32,
  back: u32,
  front: u32,
  side: u32,
}

@group(0) @binding(0) var<storage, read> gmLumaA: array<u32>;
@group(0) @binding(1) var<storage, read> gmLumaB: array<u32>;
@group(0) @binding(2) var<storage, read_write> gmList: array<u32>;
@group(0) @binding(3) var<uniform> gmP: GraphicMarkParams;

fn readGmA(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(gmLumaA[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn readGmB(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(gmLumaB[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn shape1(own: f32, l: f32, r: f32, u: f32, d: f32) -> vec4f {
  return vec4f(r - l, d - u, own - 0.5 * (l + r), own - 0.5 * (u + d));
}

fn roughGmB(tx: f32, ty: f32, refVal: f32) -> f32 {
  let cx = i32(round(tx));
  let cy = i32(round(ty));
  var lo = 10.0;
  var hi = -10.0;
  for (var dy = -1; dy <= 1; dy++) {
    let py = u32(cy + dy);
    for (var dx = -1; dx <= 1; dx++) {
      let px = u32(cx + dx);
      let v = readGmB(px, py);
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  return max(0.0, max(refVal - hi, lo - refVal));
}

fn roughGmA(bx: f32, by: f32, refVal: f32) -> f32 {
  let cx = i32(round(bx));
  let cy = i32(round(by));
  var lo = 10.0;
  var hi = -10.0;
  for (var dy = -1; dy <= 1; dy++) {
    let py = u32(cy + dy);
    for (var dx = -1; dx <= 1; dx++) {
      let px = u32(cx + dx);
      let v = readGmA(px, py);
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  return max(0.0, max(refVal - hi, lo - refVal));
}

@compute @workgroup_size(16, 16)
fn markGraphic1080(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < 1u || gid.x >= 1919u || gid.y < 1u || gid.y >= 1079u) { return; }
  let x = gid.x;
  let y = gid.y;
  let own = readGmA(x, y);
  let other = readGmB(x, y);
  let sa = shape1(own, readGmA(x - 1u, y), readGmA(x + 1u, y), readGmA(x, y - 1u), readGmA(x, y + 1u));
  let sb = shape1(other, readGmB(x - 1u, y), readGmB(x + 1u, y), readGmB(x, y - 1u), readGmB(x, y + 1u));
  let aa = dot(sa, sa);
  let bb = dot(sb, sb);
  let ab = dot(sa, sb);
  let off = gmP.fwd0.w;
  if (min(aa, bb) <= off * off || ab * abs(ab) < 0.9 * aa * bb) { return; }
  let xf = f32(x);
  let yf = f32(y);
  let apart = abs(own - other);
  let tx = gmP.fwd0.x * xf + gmP.fwd0.y * yf + gmP.fwd0.z;
  let ty = gmP.fwd1.x * xf + gmP.fwd1.y * yf + gmP.fwd1.z;
  var mark = tx >= 1.5 && tx <= 1917.5 && ty >= 1.5 && ty <= 1077.5 && (roughGmB(tx, ty, own) - apart) > off;
  if (!mark) {
    let bx = gmP.inv0.x * xf + gmP.inv0.y * yf + gmP.inv0.z;
    let by = gmP.inv1.x * xf + gmP.inv1.y * yf + gmP.inv1.z;
    mark = bx >= 1.5 && bx <= 1917.5 && by >= 1.5 && by <= 1077.5 && (roughGmA(bx, by, other) - apart) > off;
  }
  if (mark) {
    gmList[y * 1920u + x] |= (1u << gmP.info.x);
  }
}

@group(0) @binding(0) var<storage, read> gcList: array<u32>;
@group(0) @binding(1) var<storage, read_write> gcCounts: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> gcP: GraphicCountParams;

var<workgroup> gcFound: atomic<u32>;
var<workgroup> gcLast: atomic<u32>;

@compute @workgroup_size(16, 16)
fn countGraphic1080(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    atomicStore(&gcFound, 0u);
    atomicStore(&gcLast, 0u);
  }
  workgroupBarrier();
  if (gid.x < 1920u && gid.y < 1080u) {
    let word = gcList[gid.y * 1920u + gid.x];
    let two = word & (word >> 1u);
    let three = two & (two >> 1u);
    if (select((two & gcP.at) | three, word, gcP.at == 0u) != 0u) { atomicAdd(&gcFound, 1u); }
    if (((two & gcP.back) | (three & gcP.front) | (three & (three >> 1u) & gcP.side)) != 0u) { atomicAdd(&gcLast, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let pixels = atomicLoad(&gcFound);
    if (pixels > 13u) {
      let block = wid.y * 120u + wid.x;
      atomicAdd(&gcCounts[0], pixels);
      atomicOr(&gcCounts[2u + (block >> 5u)], 1u << (block & 31u));
    }
    let lng = atomicLoad(&gcLast);
    if (lng > 13u) { atomicAdd(&gcCounts[1], lng); }
  }
}

// Compact 1080p 3-frame periodic and +/-0.25 px stationary detail detector (2x2 strided interior).
struct PeriodicParams {
  prev0: vec4f,
  prev1: vec4f,
  next0: vec4f,
  next1: vec4f,
  info: vec4u,
}

@group(0) @binding(0) var<storage, read> perPrev: array<u32>;
@group(0) @binding(1) var<storage, read> perCurr: array<u32>;
@group(0) @binding(2) var<storage, read> perNext: array<u32>;
@group(0) @binding(3) var<storage, read_write> perCounts: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> perU: PeriodicParams;

var<workgroup> perRed: array<vec3u, 256>;

fn readPerPrev(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(perPrev[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn readPerCurr(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(perCurr[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn readPerNext(x: u32, y: u32) -> f32 {
  let i = y * 1920u + x;
  let pair = unpack2x16float(perNext[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn biPerPrev(fx: f32, fy: f32) -> f32 {
  let x = clamp(fx, 0.0, 1919.0);
  let y = clamp(fy, 0.0, 1079.0);
  let x0 = min(u32(floor(x)), 1918u);
  let y0 = min(u32(floor(y)), 1078u);
  let tx = x - f32(x0);
  let ty = y - f32(y0);
  let v00 = readPerPrev(x0, y0);
  let v10 = readPerPrev(x0 + 1u, y0);
  let v01 = readPerPrev(x0, y0 + 1u);
  let v11 = readPerPrev(x0 + 1u, y0 + 1u);
  return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn biPerNext(fx: f32, fy: f32) -> f32 {
  let x = clamp(fx, 0.0, 1919.0);
  let y = clamp(fy, 0.0, 1079.0);
  let x0 = min(u32(floor(x)), 1918u);
  let y0 = min(u32(floor(y)), 1078u);
  let tx = x - f32(x0);
  let ty = y - f32(y0);
  let v00 = readPerNext(x0, y0);
  let v10 = readPerNext(x0 + 1u, y0);
  let v01 = readPerNext(x0, y0 + 1u);
  let v11 = readPerNext(x0 + 1u, y0 + 1u);
  return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

fn rough025Prev(fx: f32, fy: f32, a: f32) -> f32 {
  var lo = 10.0;
  var hi = -10.0;
  for (var oy = -1; oy <= 1; oy++) {
    let sy = fy + 0.25 * f32(oy);
    for (var ox = -1; ox <= 1; ox++) {
      let v = biPerPrev(fx + 0.25 * f32(ox), sy);
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  return max(0.0, max(a - hi, lo - a));
}

fn rough025Next(fx: f32, fy: f32, a: f32) -> f32 {
  var lo = 10.0;
  var hi = -10.0;
  for (var oy = -1; oy <= 1; oy++) {
    let sy = fy + 0.25 * f32(oy);
    for (var ox = -1; ox <= 1; ox++) {
      let v = biPerNext(fx + 0.25 * f32(ox), sy);
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  return max(0.0, max(a - hi, lo - a));
}

@compute @workgroup_size(16, 16)
fn periodic1080(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  var isPer = 0u;
  var isStat = 0u;
  var isValid = 0u;
  if (gid.x < 958u && gid.y < 538u) {
    let x = gid.x * 2u + 1u;
    let y = gid.y * 2u + 1u;
    let xf = f32(x);
    let yf = f32(y);
    let px = perU.prev0.x * xf + perU.prev0.y * yf + perU.prev0.z;
    let py = perU.prev1.x * xf + perU.prev1.y * yf + perU.prev1.z;
    let nx = perU.next0.x * xf + perU.next0.y * yf + perU.next0.z;
    let ny = perU.next1.x * xf + perU.next1.y * yf + perU.next1.z;
    if (px >= 2.0 && px <= 1917.0 && py >= 2.0 && py <= 1077.0 && nx >= 2.0 && nx <= 1917.0 && ny >= 2.0 && ny <= 1077.0) {
      isValid = 1u;
      let a = readPerCurr(x, y);
      let sPrev = readPerPrev(x, y);
      let sNext = readPerNext(x, y);
      let thr = perU.prev0.w;
      let perThr = perU.prev1.w;
      if (abs(a - sPrev) < thr && abs(a - sNext) < thr) {
        let wPrev = biPerPrev(px, py);
        let wNext = biPerNext(nx, ny);
        if (abs(a - wPrev) < thr && abs(a - wNext) < thr) {
          let hPrev = biPerPrev(0.5 * (xf + px), 0.5 * (yf + py));
          let hNext = biPerNext(0.5 * (xf + nx), 0.5 * (yf + ny));
          if (abs(hPrev - sPrev) > perThr && abs(hNext - sNext) > perThr) {
            isPer = 1u;
          }
        } else {
          let provP = abs(a - wPrev) > 2.0 * thr && rough025Prev(px, py, a) >= thr;
          let provN = abs(a - wNext) > 2.0 * thr && rough025Next(nx, ny, a) >= thr;
          if (provP || provN) {
            isStat = 1u;
          }
        }
      }
    }
  }
  perRed[li] = vec3u(isPer, isStat, isValid);
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (li < stride) { perRed[li] += perRed[li + stride]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    let base = perU.info.x * 4u;
    if (perRed[0].x != 0u) { atomicAdd(&perCounts[base], perRed[0].x); }
    if (perRed[0].y != 0u) { atomicAdd(&perCounts[base + 1u], perRed[0].y); }
    if (perRed[0].z != 0u) { atomicAdd(&perCounts[base + 2u], perRed[0].z); }
  }
}
