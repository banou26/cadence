// A 16 by 16 output needs the same 23 by 23 source samples for its two
// eight-tap filters. Stage the 23 vertical sums of each output row before
// reading them across. Every lane participates even on the final partial band.
var<workgroup> shiftTile: array<vec3f, 529>;
var<workgroup> shiftCols: array<vec3f, 368>;

fn tilePair(k: u32) -> array<Range, 2> {
  return rangePair(shiftTile[k], shiftTile[k + 1u], shiftTile[k + 2u], shiftTile[k + 3u]);
}

// Bound the full four by four read after clamping and float32 rounding.
// Keep the original corner indices for coincident centres at the image edge.
fn tileCorners(b: Bi, base: vec2i) -> Corners {
  let q = vec2i(i32(b.x0), i32(b.y0)) - base + vec2i(3);
  if (any(q < vec2i(1)) || any(q > vec2i(20))) { return Corners(); }
  let k = u32(q.y - 1) * 23u + u32(q.x - 1);
  return Corners(true, ranges4(b, tilePair(k), tilePair(k + 23u), tilePair(k + 46u), tilePair(k + 69u)));
}

fn shiftProduct(v: vec3f, w: f32, z: f32) -> vec3f {
  // Keep the same zero sign as the two-pass filter's product with +0.
  return vec3f(fmaP(v.x, w, z, z), fmaP(v.y, w, z, z), fmaP(v.z, w, z, z));
}

fn shiftRows(base: vec2i, whole: bool, l: u32, z: f32) {
  // Assign one row to 32 consecutive lanes. Only the first 23 read the picture.
  for (var i = l; i < 23u * 32u; i += 256u) {
    let x = i % 32u;
    let y = i / 32u;
    if (x < 23u) { shiftTile[y * 23u + x] = shiftPixel(base.x + i32(x) - 3, base.y + i32(y) - 3); }
  }
  workgroupBarrier();
  for (var k = l; k < 368u; k += 256u) {
    if (whole) {
      shiftCols[k] = shiftTile[k + 23u * 3u];
      continue;
    }
    var v = shiftProduct(shiftTile[k], shiftY(0u), z);
    for (var j = 1u; j < 8u; j++) {
      v = pin3(v + shiftProduct(shiftTile[k + 23u * j], shiftY(j), z), z);
    }
    shiftCols[k] = v;
  }
  workgroupBarrier();
}

fn shiftColumn(l: u32, whole: bool, z: f32) -> vec3f {
  let k = l / 16u * 23u + l % 16u;
  if (whole) { return shiftCols[k + 3u]; }
  var v = shiftProduct(shiftCols[k], shiftX(0u), z);
  for (var j = 1u; j < 8u; j++) {
    v = pin3(v + shiftProduct(shiftCols[k + j], shiftX(j), z), z);
  }
  return v;
}
