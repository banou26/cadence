import { H, W } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import colour from '../wgsl/colour.wgsl?raw'
import draw from '../wgsl/draw.wgsl?raw'
import live from '../wgsl/live.wgsl?raw'
import output from '../wgsl/output.wgsl?raw'
import ranges from '../wgsl/ranges.wgsl?raw'
import render from '../wgsl/render.wgsl?raw'

/** The compute renderer shared by playback, the motion checks and their tests. */
export const renderShader = [arithmetic, output, ranges, render].join('\n')

/** Present an already packed picture. */
export const drawShader = [colour, draw].join('\n')

/** Present a checked picture directly. Keep the fragment independent of compute overrides and
 * give each canvas pipeline a single fragment entry with consecutive read-only bindings. */
const size = `const W: u32 = ${W}u; const H: u32 = ${H}u;`
export const liveShader = [size, output, colour, live].join('\n')
