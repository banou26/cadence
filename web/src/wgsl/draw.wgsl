// The codes of an output onto a canvas: one triangle over the canvas, each fragment the code of its pixel as c / 255
// (the canvas is configured srgb, opaque, at the frame's size: the compositor shows every code unchanged, spec 5.5).

struct View { width: u32, height: u32, x0: u32, y0: u32, colour: u32 }

@group(0) @binding(0) var<storage, read> pixelCodes: array<u32>;
@group(0) @binding(1) var<uniform> view: View;

@vertex
fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(i & 2u) * 2.0 - 1.0;
  return vec4f(x, y, 0.0, 1.0);
}

fn displayColour(c: u32, colour: u32) -> vec4f {
  let rgb = vec3f(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u)) / 255.0;
  if (colour == 0u) { return vec4f(rgb, 1.0); }

  // The measured low bits in source/host.ts, in the opposite direction from the reader's repair.
  let low = vec3f(0.40 / 219.0, 0.51 / 224.0, 0.49 / 224.0);
  if (colour == 3u || colour == 4u) {
    var v = rgb;
    if (colour == 4u) {
      let r = low.x + 1.5748 * low.z;
      let b = low.x + 1.8556 * low.y;
      v = max(v - vec3f(r, (low.x - 0.2126 * r - 0.0722 * b) / 0.7152, b), vec3f(0.0));
    }
    let linear = pow(v, vec3f(1.96));
    let high = 1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055;
    return vec4f(select(high, 12.92 * linear, linear <= vec3f(0.0031308)), 1.0);
  }

  // Only when the video surface has demonstrated a different conversion.
  let luma = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
  var p = vec3f(luma, (rgb.b - luma) / 1.8556, (rgb.r - luma) / 1.5748);
  if (colour == 2u) { p -= low; }
  let r = p.x + 1.402 * p.z;
  let b = p.x + 1.772 * p.y;
  return vec4f(r, (p.x - 0.299 * r - 0.114 * b) / 0.587, b, 1.0);
}

@fragment
fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let x = u32(at.x) + view.x0;
  let y = u32(at.y) + view.y0;
  let c = pixelCodes[y * view.width + x];
  return displayColour(c, view.colour);
}
