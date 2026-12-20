import { H, MOST_TRACKS, W } from '../host.ts'
import { FAR } from './host.ts'
import { arithmetic } from '../wgsl/arithmetic.ts'
import colour from '../wgsl/colour.wgsl?raw'
import draw from '../wgsl/draw.wgsl?raw'
import live from '../wgsl/live.wgsl?raw'
import output from '../wgsl/output.wgsl?raw'
import ranges from '../wgsl/ranges.wgsl?raw'
import render from '../wgsl/render.wgsl?raw'

/** Both source frames supply every track. Up to FAR other frames on each side can fill an edge. */
export const READINGS = 2 * MOST_TRACKS
export const CANDIDATES = 2 * FAR
const layout = `const READINGS: u32 = ${READINGS}u; const CANDIDATES: u32 = ${CANDIDATES}u;`

/** The compute renderer shared by playback, the motion checks and their tests, joined when a module is made, so that it
 * takes the session's mode of the fused step as every other module does (src/wgsl/arithmetic.ts). */
export const renderShader = () => [arithmetic(), output, ranges, layout, render].join('\n')

/** Present an already packed picture. */
export const drawShader = [colour, draw].join('\n')

/** Present a checked picture directly. Keep the fragment independent of compute overrides and
 * give each canvas pipeline a single fragment entry with consecutive read-only bindings. */
const size = `const W: u32 = ${W}u; const H: u32 = ${H}u;`
export const liveShader = [size, output, colour, live].join('\n')
