import type { Role, Source } from './lint.ts'

/** The files the plan pins (pin1 plan, "Pinned"): every float + - * in them goes through a named function by step 10.
 * i420 and luma32 joined in step 3, when their luma became luma16P (i420's rounding to half precision is still counted);
 * interval.wgsl in step 5, audited and pinned (the scout's and the bound's interval residual). */
export const PINNED = ['fft.wgsl', 'peak-axis.wgsl', 'peaks.wgsl', 'maps.wgsl', 'align.wgsl', 'normal.wgsl', 'pairs.wgsl', 'identity.wgsl',
  'measure.wgsl', 'vote.wgsl', 'tracks.wgsl', 'evidence.wgsl', 'colour-buffer.wgsl', 'graphic.wgsl', 'drag.wgsl', 'gate.wgsl', 'holds.wgsl', 'shift.wgsl', 'small.wgsl',
  'i420.wgsl', 'yuv.wgsl', 'resize.wgsl', 'luma32.wgsl', 'interval.wgsl']

/** The files the plan audits (steps 5 and 9): pinned where they decide, else moved to NOT_PINNED with the reason. */
export const AUDITED = ['seam.wgsl', 'output.wgsl']

/** The library: the named functions will live here (step 2). Arithmetic inside their bodies is theirs and is not
 * counted. The old shared functions (prod, div, luma16, samplePosition, bi, mix4, half) are counted here, and a call of
 * any of them from another file is counted there as `call <name>`. The plan keeps prod and div for the renderer, so
 * this file's counts fall but do not reach zero. */
export const LIBRARY = ['arithmetic.wgsl']

/** Not pinned, each with the reason. A new shader file fails the lint until it is put in one list. A call from a pinned
 * file into one of these that hides arithmetic is still counted in the caller as `call <name>`. */
export const NOT_PINNED: Record<string, string> = {
  'render.wgsl': 'presentation: the rendered output pixels (the plan leaves them out)',
  'finish.wgsl': 'presentation: sample the last translation axis for compact displays',
  'draw.wgsl': 'presentation: presents a packed picture',
  'colour.wgsl': 'presentation: the display colour',
  'live.wgsl': 'presentation: live display',
  'smear.wgsl': 'presentation: motion blur of a finished picture',
  'ranges.wgsl': 'shared 3 x 3 minimum and maximum (no rounding); compiled with render and evidence',
  'rgba.wgsl': 'input: the tab\'s RGBA frame to luma, held to the reference by its own words (plan step 3)',
  'select.wgsl': 'radix select on bit patterns (integer only)',
  'still.wgsl': 'the scout\'s still test; not in the plan\'s pinned list (the plan names it as missed)',
  'still-rgb.wgsl': 'the evidence\'s still count; not in the plan\'s pinned list',
  'judged.wgsl': 'the host\'s doubles in integers; the host works the one comparison in float32 out again',
  'fast.wgsl': 'fast 540p KLT/RANSAC and direct gate kernels (unpinned f32)',
  'ext-cut.wgsl': 'zero-copy VideoFrame external texture ingest and verification (unpinned f32)',
}

/** Texts the host adds to a module (src/render/shaders.ts): only their names and types matter here. */
export const VIRTUAL: Source[] = [
  { name: 'layout', text: 'const READINGS: u32 = 1u; const CANDIDATES: u32 = 1u;' },
  { name: 'size', text: 'const W: u32 = 1u; const H: u32 = 1u;' },
  { name: 'steps', text: 'const MOST_STEPS: u32 = 1u;' },
]

/** Every module the host compiles (the files joined in order), read from src: seeds, scout, link, gate, analyse,
 * render and source. A file's names resolve in the modules it is compiled in; a site counts if it counts in any. */
export const MODULES: string[][] = [
  ['arithmetic.wgsl', 'yuv.wgsl', 'i420.wgsl'],
  ['resize.wgsl'],
  ['arithmetic.wgsl', 'rgba.wgsl'],
  ['arithmetic.wgsl', 'output.wgsl', 'finish.wgsl', 'ranges.wgsl', 'layout', 'yuv.wgsl', 'render.wgsl'],
  ['arithmetic.wgsl', 'output.wgsl', 'finish.wgsl', 'ranges.wgsl', 'layout', 'yuv.wgsl', 'render.wgsl', 'shift.wgsl', 'gate.wgsl'],
  ['arithmetic.wgsl', 'output.wgsl', 'finish.wgsl', 'ranges.wgsl', 'layout', 'yuv.wgsl', 'render.wgsl', 'seam.wgsl'],
  ['colour.wgsl', 'draw.wgsl'],
  ['size', 'output.wgsl', 'finish.wgsl', 'colour.wgsl', 'live.wgsl'],
  ['steps', 'colour.wgsl', 'smear.wgsl'],
  ['arithmetic.wgsl', 'luma32.wgsl'],
  ['arithmetic.wgsl', 'select.wgsl'],
  ['arithmetic.wgsl', 'interval.wgsl', 'still.wgsl'],
  ['arithmetic.wgsl', 'interval.wgsl', 'identity.wgsl'],
  ['arithmetic.wgsl', 'interval.wgsl', 'pairs.wgsl'],
  ['arithmetic.wgsl', 'peak-axis.wgsl', 'fft.wgsl'],
  ['arithmetic.wgsl', 'maps.wgsl'],
  ['arithmetic.wgsl', 'peak-axis.wgsl', 'peaks.wgsl'],
  ['arithmetic.wgsl', 'normal.wgsl', 'align.wgsl'],
  ['arithmetic.wgsl', 'normal.wgsl', 'measure.wgsl'],
  ['arithmetic.wgsl', 'vote.wgsl'],
  ['arithmetic.wgsl', 'vote.wgsl', 'tracks.wgsl'],
  ['judged.wgsl'],
  ['arithmetic.wgsl', 'small.wgsl'],
  ['arithmetic.wgsl', 'peak-axis.wgsl', 'fft.wgsl', 'drag.wgsl'],
  ['arithmetic.wgsl', 'ranges.wgsl', 'evidence.wgsl', 'colour-buffer.wgsl'],
  ['arithmetic.wgsl', 'ranges.wgsl', 'evidence.wgsl', 'shift.wgsl', 'holds.wgsl'],
  ['arithmetic.wgsl', 'ranges.wgsl', 'evidence.wgsl', 'colour-buffer.wgsl', 'still-rgb.wgsl'],
  ['arithmetic.wgsl', 'ranges.wgsl', 'evidence.wgsl', 'colour-buffer.wgsl', 'graphic.wgsl'],
  ['fast.wgsl'],
  ['ext-cut.wgsl'],
]

export const ROLES: Record<string, Role> = {
  ...Object.fromEntries(PINNED.map((f) => [f, 'pinned'])),
  ...Object.fromEntries(AUDITED.map((f) => [f, 'audited'])),
  ...Object.fromEntries(LIBRARY.map((f) => [f, 'library'])),
  ...Object.fromEntries(Object.keys(NOT_PINNED).map((f) => [f, 'presentation'])),
  ...Object.fromEntries(VIRTUAL.map((s) => [s.name, 'virtual'])),
}
