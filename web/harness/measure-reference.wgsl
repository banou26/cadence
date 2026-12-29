// Reference for measure.wgsl's step. Count every block and perform the pivoted solve and
// all three matrix products serially, using the same double-float primitives.
fn mul3(a: array<DF, 9>, b: array<DF, 9>) -> array<DF, 9> {
  var r: array<DF, 9>;
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      r[3u * i + j] = dfAdd(dfAdd(dfMul(a[3u * i], b[j]), dfMul(a[3u * i + 1u], b[3u + j])), dfMul(a[3u * i + 2u], b[6u + j]));
    }
  }
  return r;
}

var<workgroup> total: array<DF, 20>;

@compute @workgroup_size(32)
fn step(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  if (li < 20u) {
    var s = DF(0.0, 0.0);
    for (var b = 0u; b < 128u; b++) {
      s = dfAdd(s, DF(partial[(j * 128u + b) * 20u + li], 0.0));
    }
    total[li] = s;
  }
  workgroupBarrier();
  if (li != 0u) { return; }
  let n = select(3u, 5u, call.model == 1u);
  var a: array<array<DF, 6>, 5>;
  var k = 0u;
  for (var r = 0u; r < n; r++) {
    for (var c = r; c < n; c++) {
      a[r][c] = total[k];
      a[c][r] = total[k];
      k++;
    }
    a[r][n] = total[15u + r];
  }
  var mean = DF(0.0, 0.0);
  for (var r = 0u; r < n; r++) { mean = dfAdd(mean, a[r][r]); }
  mean = dfDiv(mean, DF(f32(n), 0.0));
  let eps = dfAdd(dfMul(DF(consts[36], consts[37]), mean), DF(consts[38], consts[39]));
  for (var r = 0u; r < n; r++) { a[r][r] = dfAdd(a[r][r], eps); }
  // Gaussian elimination with partial pivoting (chains.ts `solve`, in doubles there)
  for (var c = 0u; c < n; c++) {
    var p = c;
    for (var r = c + 1u; r < n; r++) { if (dfGt(dfAbs(a[r][c]), dfAbs(a[p][c]))) { p = r; } }
    let row = a[c];
    a[c] = a[p];
    a[p] = row;
    for (var r = c + 1u; r < n; r++) {
      let f = dfDiv(a[r][c], a[c][c]);
      for (var q = c + 1u; q <= n; q++) { a[r][q] = dfSub(a[r][q], dfMul(f, a[c][q])); }
    }
  }
  var x: array<DF, 5>;
  for (var i = 0u; i < n; i++) {
    let r = n - 1u - i;
    var s = a[r][n];
    for (var q = r + 1u; q < n; q++) { s = dfSub(s, dfMul(a[r][q], x[q])); }
    x[r] = dfDiv(s, a[r][r]);
  }
  // the step's matrix about the map's centre (tracks._update): d of v = -x / s, then c d c^-1
  let sc = DF(consts[40], 0.0);
  var d: array<DF, 9>;
  for (var i = 0u; i < 9u; i++) { d[i] = DF(select(0.0, 1.0, i == 0u || i == 4u || i == 8u), 0.0); }
  d[2] = dfDiv(dfNeg(x[0]), sc);
  d[5] = dfDiv(dfNeg(x[1]), sc);
  if (n == 5u) {
    let z = dfDiv(dfNeg(x[2]), sc);
    let t = dfDiv(dfNeg(x[3]), sc);
    d[0] = dfAdd(DF(1.0, 0.0), z);
    d[4] = d[0];
    d[1] = dfNeg(t);
    d[3] = t;
  }
  var m: array<DF, 9>;
  for (var i = 0u; i < 9u; i++) { m[i] = DF(state[20u * j + i], state[20u * j + 9u + i]); }
  var cm: array<DF, 9>;
  var ci: array<DF, 9>;
  for (var i = 0u; i < 9u; i++) {
    cm[i] = constant(0u, i);
    ci[i] = constant(18u, i);
  }
  m = mul3(mul3(mul3(cm, d), ci), m);
  let off = state[20u * j + 18u] + dfNeg(x[n - 1u]).hi;
  for (var i = 0u; i < 9u; i++) {
    state[20u * j + i] = m[i].hi;
    state[20u * j + 9u + i] = m[i].lo;
  }
  state[20u * j + 18u] = off;
  var job = jobsRW[j];
  job.m0 = vec4f(m[0].hi, m[1].hi, m[2].hi, m[3].hi);
  job.m1 = vec4f(m[4].hi, m[5].hi, m[6].hi, m[7].hi);
  job.m2 = vec4f(m[8].hi, off, next.inv, job.m2.w);
  jobsRW[j] = job;
}
