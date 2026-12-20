import type { Page } from 'playwright'

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'
import { call, openHarness, writeResult } from './rig.ts'

// (pin1, step 2) The pinned functions of src/wgsl/arithmetic.wgsl on the card it runs on (the `gpu` project: the rig's
// default and low-power adapters; `gpu-local`: this Mac's GPU, through Playwright's Chromium):
// - exactOf's words (src/link/words.ts) equal the exact host model (src/link/pinned.ts) in every held family, and its
//   host word (src/link/host-word.ts, pin1 step 1) the stored results in the browser's own engine;
// - divCR equal to the machine2 study's pinDiv on 2^20 pairs, and pinSqrt to the study's on 2^16 values (both also
//   against the model and the host's Math.fround). The study's functions are in THIS file only (STUDY, from
//   out/agents/lead/machine2/pins-only.diff, renamed): they use the card's own division and root and never enter src;
// - exactOf's time with and without the words on fresh devices, and the words' pipeline made from a text no cache has
//   seen, written to results/pinned-times-<power>.json.

/** the study's pinAgainst, pinSqrt, pinAgainstProduct and pinDiv (machine2's pinned build), renamed */
const STUDY = `
fn studyAgainst(x: f32, q: u32, t: i32) -> i32 {
  let bits = bitcast<u32>(x);
  let mx = (bits & 0x7fffffu) | 0x800000u;
  let s = i32((bits >> 23u) & 0xffu) - 150 - 2 * t;
  // q^2 = qh^2 2^26 + 2 qh ql 2^13 + ql^2 (13 bit halves) in two limbs
  let qh = q >> 13u;
  let ql = q & 0x1fffu;
  let hh = qh * qh;
  let mid = 2u * qh * ql;
  let ll = ql * ql;
  let lo1 = ll + ((mid & 0x7ffffu) << 13u);
  let lo = lo1 + ((hh & 0x3fu) << 26u);
  let hi = (hh >> 6u) + (mid >> 19u) + select(0u, 1u, lo1 < ll) + select(0u, 1u, lo < lo1);
  // x = mx 2^s against q^2: s lies in 0 .. 40 for a root within a few ulps
  var xh = 0u;
  var xl = 0u;
  if (s >= 32) { xh = mx << u32(s - 32); } else if (s > 0) { xh = mx >> u32(32 - s); xl = mx << u32(s); } else if (s == 0) { xl = mx; } else { return select(-1, 1, f32(mx) * exp2(f32(s)) > f32(q) * f32(q)); }
  if (xh != hi) { return select(-1, 1, xh > hi); }
  if (xl != lo) { return select(-1, 1, xl > lo); }
  return 0;
}

// the square root rounded to nearest: the card's root moved by ulps while x lies past a midpoint between it and its
// neighbour, the midpoints squared exactly (studyAgainst); no tie can fall on a midpoint
fn studySqrt(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  if (x <= 0.0 || ((b >> 23u) & 0xffu) == 0u) { return sqrt(max(x, 0.0)); }
  var c = sqrt(x);
  for (var k = 0; k < 6; k++) {
    let cb = bitcast<u32>(c);
    let e = i32((cb >> 23u) & 0xffu);
    let m = (cb & 0x7fffffu) | 0x800000u;
    // the midpoint above: (2m + 1) 2^(e - 151); below: (2m - 1) 2^(e - 151), or (4m - 1) 2^(e - 152) at a power of two
    if (studyAgainst(x, 2u * m + 1u, e - 151) > 0) { c = bitcast<f32>(cb + 1u); continue; }
    let under = select(studyAgainst(x, 2u * m - 1u, e - 151), studyAgainst(x, 4u * m - 1u, e - 152), m == 0x800000u);
    if (under < 0) { c = bitcast<f32>(cb - 1u); continue; }
    break;
  }
  return c;
}

// machine2 (pinned build): x against q 2^t y, exactly, in 32 bit integer limbs (x, y positive and normal, q < 2^26):
// -1 under, 0 equal, 1 over. No fma: the AMD part's compiler does not always fuse one.
fn studyAgainstProduct(x: f32, q: u32, t: i32, y: f32) -> i32 {
  let bx = bitcast<u32>(x);
  let by = bitcast<u32>(y);
  let mx = (bx & 0x7fffffu) | 0x800000u;
  let my = (by & 0x7fffffu) | 0x800000u;
  let s = i32((bx >> 23u) & 0xffu) - i32((by >> 23u) & 0xffu) - t;
  if (s < 0) { return -1; }
  if (s > 40) { return 1; }
  // q my in two limbs, from 13 bit halves of q and 12 bit halves of my
  let qh = q >> 13u;
  let ql = q & 0x1fffu;
  let mh = my >> 12u;
  let ml = my & 0xfffu;
  let a = qh * mh;
  let b = qh * ml;
  let c = ql * mh;
  var lo = ql * ml;
  var hi = 0u;
  var n = lo + (b << 13u);
  hi = hi + (b >> 19u) + select(0u, 1u, n < lo);
  lo = n;
  n = lo + (c << 12u);
  hi = hi + (c >> 20u) + select(0u, 1u, n < lo);
  lo = n;
  n = lo + (a << 25u);
  hi = hi + (a >> 7u) + select(0u, 1u, n < lo);
  lo = n;
  var xh = 0u;
  var xl = 0u;
  if (s >= 32) { xh = mx << u32(s - 32); } else if (s > 0) { xh = mx >> u32(32 - s); xl = mx << u32(s); } else { xl = mx; }
  if (xh != hi) { return select(-1, 1, xh > hi); }
  if (xl != lo) { return select(-1, 1, xl > lo); }
  return 0;
}

// a / b rounded to nearest, ties to even, by the midpoints of the card's quotient tested exactly (studyAgainstProduct);
// a zero, subnormal, infinite or NaN operand or result falls back to the card's division
fn studyDiv(a: f32, b: f32) -> f32 {
  let x = abs(a);
  let y = abs(b);
  var c = x / y;
  let ok = ((bitcast<u32>(x) >> 23u) & 0xffu) != 0u && ((bitcast<u32>(y) >> 23u) & 0xffu) != 0u && x <= 3.0e38 && y <= 3.0e38;
  if (!ok || ((bitcast<u32>(c) >> 23u) & 0xffu) == 0u || c > 3.0e38) { return a / b; }
  for (var k = 0; k < 8; k++) {
    let cb = bitcast<u32>(c);
    let e = i32((cb >> 23u) & 0xffu);
    let m = (cb & 0x7fffffu) | 0x800000u;
    let above = studyAgainstProduct(x, 2u * m + 1u, e - 151, y);
    if (above > 0 || (above == 0 && (m & 1u) == 1u)) { c = bitcast<f32>(cb + 1u); continue; }
    let below = select(studyAgainstProduct(x, 2u * m - 1u, e - 151, y), studyAgainstProduct(x, 4u * m - 1u, e - 152, y), m == 0x800000u);
    if (below < 0 || (below == 0 && (m & 1u) == 1u)) { c = bitcast<f32>(cb - 1u); continue; }
    break;
  }
  return select(c, -c, (a < 0.0) != (b < 0.0));
}
`

/** our function against the study's, a case a thread: two words in, two out (ours, then theirs) */
const KERNELS = STUDY + `
struct AgainstParams { count: u32, p0: u32, p1: u32, p2: u32, zero: f32, q0: f32, q1: f32, q2: f32 }
@group(0) @binding(0) var<uniform> ap: AgainstParams;
@group(0) @binding(1) var<storage, read> againstIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> againstOut: array<u32>;

@compute @workgroup_size(64)
fn againstDiv(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= ap.count) { return; }
  let a = bitcast<f32>(againstIn[2u * g.x]);
  let b = bitcast<f32>(againstIn[2u * g.x + 1u]);
  againstOut[2u * g.x] = bitcast<u32>(divCR(a, b, ap.zero));
  againstOut[2u * g.x + 1u] = bitcast<u32>(studyDiv(a, b));
}

@compute @workgroup_size(64)
fn againstSqrt(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= ap.count) { return; }
  let x = bitcast<f32>(againstIn[2u * g.x]);
  againstOut[2u * g.x] = bitcast<u32>(pinSqrt(x, ap.zero));
  againstOut[2u * g.x + 1u] = bitcast<u32>(studySqrt(x));
}
`

const POWERS = ['default', 'low-power'] as const

let page: Page, close: () => Promise<void>
beforeAll(async () => { ({ page, close } = await openHarness()) }, 180_000)
afterAll(async () => { await close?.() })

describe.for(POWERS)('the pinned functions on %s', (power) => {
  it('exactOf\'s words equal the exact model in every held family; the check itself as before', async () => {
    const r = await call(page, 'pinnedWords', [power], 120_000)
    writeResult(`pinned-words-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect(r.exact).toBe(true)
    expect(r.words.ran, r.words.why).toBe(true)
    expect(r.words.cases).toBeGreaterThan(3500)
    expect({ differ: r.words.differ, first: r.words.first }).toEqual({ differ: 0, first: r.words.subnormal ? expect.anything() : [] })
    // (pin1, step 5b) the family `fused` in the session's mode (CADENCE_FUSED, the default 'card'): in 'card' this card's
    // own fused step is a true one on its cases, in 'exact' the emulation's chains are the model's
    expect(r.words.fused).toEqual({ mode: process.env.CADENCE_FUSED ?? 'card', cases: 12, apart: 0, says: expect.any(String) })
    // (pin1, step 5c) the family `barrier`: no barrier passed where an operation between two folds
    expect(r.words.barrier).toEqual({ cases: 20, apart: 0, says: 'no barrier was passed on the 20 cases where a compiler may fold an operation between two' })
    // (pin1, step 1) the host word in this browser's own engine: its fixture's results the stored ones, to the bit
    expect({ ran: r.host.ran, why: r.host.why, differ: r.host.differ, first: r.host.first }).toEqual({ ran: true, why: undefined, differ: 0, first: [] })
    expect(r.host.cases).toBeGreaterThan(150)
  })

  it('a host word that differs is reported only: the check\'s verdict, its words and its run as they are', async () => {
    // (pin1-1, the repair) REPORT mode in exactOf itself: the stored word planted one bit off
    const plain = await call(page, 'pinnedWords', [power], 120_000)
    const r = await call(page, 'pinnedWords', [power, false, true], 120_000)
    writeResult(`pinned-words-planted-${power}.json`, r)
    expect({ exact: r.exact, ran: r.ran, why: r.why, off: r.off, uncaptured: r.uncaptured }).toEqual({ exact: true, ran: true, why: undefined, off: [], uncaptured: [] })
    expect({ ran: r.words.ran, differ: r.words.differ }).toEqual({ ran: plain.words.ran, differ: plain.words.differ })
    expect({ ran: r.host.ran, differ: r.host.differ, cases: r.host.cases }).toEqual({ ran: true, differ: 1, cases: plain.host.cases })
  })

  it('an error of the words\' pass alone leaves the check\'s verdict as it is: exact, run, and no error on the device', async () => {
    const r = await call(page, 'pinnedWords', [power, true], 120_000)
    writeResult(`pinned-words-broken-${power}.json`, r)
    expect({ exact: r.exact, ran: r.ran, why: r.why, off: r.off, uncaptured: r.uncaptured }).toEqual({ exact: true, ran: true, why: undefined, off: [], uncaptured: [] })
    expect(r.words.ran).toBe(false)
    expect(r.words.why).toMatch(/^its pass: /)
  })

  it('divCR equals the study\'s pinDiv on 2^20 pairs, and both the host\'s Math.fround(a / b)', async () => {
    const r = await call(page, 'pinnedAgainst', [power, 'div', KERNELS, 'againstDiv', 1 << 20, 20261220], 180_000)
    writeResult(`pinned-div-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect({ apart: r.apart, oursOff: r.oursOff, theirsOff: r.theirsOff, first: r.first }).toEqual({ apart: 0, oursOff: 0, theirsOff: 0, first: [] })
  })

  it('pinSqrt equals the study\'s on 2^16 values, and both the host\'s Math.fround(Math.sqrt(x))', async () => {
    const r = await call(page, 'pinnedAgainst', [power, 'sqrt', KERNELS, 'againstSqrt', 1 << 16, 20261221], 120_000)
    writeResult(`pinned-sqrt-${power}.json`, r)
    expect(r.uncaptured).toEqual([])
    expect({ apart: r.apart, oursOff: r.oursOff, theirsOff: r.theirsOff, first: r.first }).toEqual({ apart: 0, oursOff: 0, theirsOff: 0, first: [] })
  })

  it('exactOf\'s time on fresh devices with and without the words, cold and cached (written, not held)', async () => {
    const r = await call(page, 'pinnedTimes', [power, 5], 240_000)
    const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!
    // addedFirstVisit is the figure for the plan's 50 ms stop line (harness/pinned.ts, pinnedTimes)
    const addedCold = median(r.coldWith) - median(r.coldWithout)
    writeResult(`pinned-times-${power}.json`, {
      ...r, medianColdWith: median(r.coldWith), medianColdWithout: median(r.coldWithout), addedCold, addedFirstVisit: addedCold + r.casesMs,
      addedFirst: r.firstWith - r.firstWithout, medianWith: median(r.withWords), medianWithout: median(r.without), added: median(r.withWords) - median(r.without),
      medianCold: median(r.cold),
    })
    expect(r.coldWith).toHaveLength(6)
    expect(r.coldWithout).toHaveLength(6)
    expect(r.withWords).toHaveLength(5)
    expect(r.without).toHaveLength(5)
    expect(r.cold).toHaveLength(5)
  })
})
