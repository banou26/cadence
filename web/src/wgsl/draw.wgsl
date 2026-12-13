@group(0) @binding(0) var<storage, read> pixelCodes: array<u32>;

@fragment
fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let x = u32(at.x) + view.x0;
  let y = u32(at.y) + view.y0;
  let c = pixelCodes[y * view.width + x];
  return displayColour(c, view.colour);
}
