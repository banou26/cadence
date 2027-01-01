// Zero-copy WebCodecs VideoFrame ingest: importExternalTexture to 1920x1080 f16 luma
// and 480x270 small picture for cutScan, with transfer-curve calibration and GPU verify.

const W: u32 = 1920u;
const H: u32 = 1080u;
const SMALL_W: u32 = 240u;
const SMALL_PLANE: u32 = 240u * 270u;

fn srgbToLin(v: f32) -> f32 {
  let c = clamp(v, 0.0, 1.0);
  return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

fn srgbToLin3(c: vec3f) -> vec3f {
  return vec3f(srgbToLin(c.r), srgbToLin(c.g), srgbToLin(c.b));
}

fn linToBt709(l: f32) -> f32 {
  let v = max(l, 0.0);
  return select(1.099 * pow(v, 0.45) - 0.099, 4.5 * v, v < 0.018);
}

fn calRgb(c: vec3f, mode: u32) -> vec3f {
  let clamped = clamp(c, vec3f(0.0), vec3f(1.0));
  if (mode == 0u) {
    return clamped;
  }
  let lin = srgbToLin3(clamped);
  if (mode == 1u) {
    return pow(max(lin, vec3f(0.0)), vec3f(1.0 / 1.961));
  }
  if (mode == 2u) {
    return vec3f(linToBt709(lin.r), linToBt709(lin.g), linToBt709(lin.b));
  }
  return pow(max(lin, vec3f(0.0)), vec3f(1.0 / 2.2));
}

fn luma709(rgb: vec3f) -> f32 {
  return clamp(dot(rgb, vec3f(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
}

fn sampleCal(tex: texture_external, samp: sampler, x: u32, y: u32, mode: u32) -> vec3f {
  let uv = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(f32(W), f32(H));
  return calRgb(textureSampleBaseClampToEdge(tex, samp, uv).rgb, mode);
}

fn mean16(s: vec3u) -> vec3u {
  return (s + vec3u(7u) + ((s >> vec3u(4u)) & vec3u(1u))) >> vec3u(4u);
}

@group(0) @binding(0) var extTex: texture_external;
@group(0) @binding(1) var extSamp: sampler;
@group(0) @binding(2) var<storage, read_write> small: array<u32>;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;
@group(0) @binding(4) var<uniform> cutSlot: u32;
@group(0) @binding(5) var<uniform> calP: vec4u;

var<workgroup> sums: array<vec3u, 64>;

@compute @workgroup_size(16, 4)
fn extCutScan(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let x0 = g.x * 4u;
  let y0 = g.y * 2u;
  let mode = calP.x;
  var acc = vec3u(0u);

  for (var dy = 0u; dy < 2u; dy++) {
    let y = y0 + dy;
    let c0 = sampleCal(extTex, extSamp, x0, y, mode);
    let c1 = sampleCal(extTex, extSamp, x0 + 1u, y, mode);
    let c2 = sampleCal(extTex, extSamp, x0 + 2u, y, mode);
    let c3 = sampleCal(extTex, extSamp, x0 + 3u, y, mode);
    let rowBase = (y * W + x0) >> 1u;
    frame[rowBase] = pack2x16float(vec2f(luma709(c0), luma709(c1)));
    frame[rowBase + 1u] = pack2x16float(vec2f(luma709(c2), luma709(c3)));
    acc += vec3u(clamp(c0 * 65535.0 + 0.5, vec3f(0.0), vec3f(65535.0)));
    acc += vec3u(clamp(c1 * 65535.0 + 0.5, vec3f(0.0), vec3f(65535.0)));
    acc += vec3u(clamp(c2 * 65535.0 + 0.5, vec3f(0.0), vec3f(65535.0)));
    acc += vec3u(clamp(c3 * 65535.0 + 0.5, vec3f(0.0), vec3f(65535.0)));
  }

  sums[li] = acc;
  workgroupBarrier();
  if ((g.x & 1u) != 0u || (g.y & 1u) != 0u) { return; }
  let a = sums[li] + sums[li + 16u];
  let b = sums[li + 1u] + sums[li + 17u];
  let v = mean16(a) | (mean16(b) << vec3u(16u));
  let at = cutSlot * 3u * SMALL_PLANE + (g.y >> 1u) * SMALL_W + (g.x >> 1u);
  small[at] = v.x;
  small[at + SMALL_PLANE] = v.y;
  small[at + 2u * SMALL_PLANE] = v.z;
}

@group(0) @binding(0) var verTex: texture_external;
@group(0) @binding(1) var verSamp: sampler;
@group(0) @binding(2) var<storage, read> verFrame: array<u32>;
@group(0) @binding(3) var<storage, read_write> errOut: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> verCalP: vec4u;

@compute @workgroup_size(16, 16)
fn extVerify(@builtin(global_invocation_id) gid: vec3u) {
  let x = gid.x * 4u + 1u;
  let y = gid.y * 4u + 1u;
  if (x >= W || y >= H) { return; }
  let y2 = luma709(sampleCal(verTex, verSamp, x, y, verCalP.x));
  let i = y * W + x;
  let pair = unpack2x16float(verFrame[i >> 1u]);
  let y1 = select(pair.x, pair.y, (x & 1u) != 0u);
  if (abs(y2 - y1) > (2.0 / 255.0)) {
    atomicAdd(&errOut[0], 1u);
  }
}

@group(0) @binding(0) var calTex: texture_external;
@group(0) @binding(1) var calSamp: sampler;
@group(0) @binding(2) var<storage, read_write> calOut: array<vec4f>;

@compute @workgroup_size(16, 16)
fn extCalSample(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= 60u || gid.y >= 34u) { return; }
  let x = gid.x * 32u + 16u;
  let y = gid.y * 32u + 16u;
  let uv = (vec2f(f32(x), f32(y)) + 0.5) / vec2f(f32(W), f32(H));
  calOut[gid.y * 60u + gid.x] = textureSampleBaseClampToEdge(calTex, calSamp, uv);
}
