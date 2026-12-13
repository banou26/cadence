import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import draw from '../wgsl/draw.wgsl?raw'
import live from '../wgsl/live.wgsl?raw'
import output from '../wgsl/output.wgsl?raw'
import render from '../wgsl/render.wgsl?raw'

/** The compute renderer shared by playback, the motion checks and their tests. */
export const renderShader = [arithmetic, output, render].join('\n')

/** The display shares the pixel arithmetic. Its bindings are distinct and read-only even in
 * browsers that inspect the entire module when building a pipeline for a single entry point. */
export const liveShader = [arithmetic, output, draw, live].join('\n')
