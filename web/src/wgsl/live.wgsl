// Read the very same clamped picture and border as the gate's codes pass, on the way to the canvas.
@fragment
fn live(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let x = u32(at.x) + view.x0;
  let y = u32(at.y) + view.y0;
  return displayColour(codes4(written(x, y)), view.colour);
}
