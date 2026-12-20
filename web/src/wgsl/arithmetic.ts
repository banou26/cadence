/** (pin1, step 5b) arithmetic.wgsl as every module joins it, with THE SWITCH of a fused step: arithmetic.wgsl's `fmaP`
 * is the card's own fma through the barrier where `FUSED_BY_CARD` is true, and fmaExact where it is false. The const is
 * not in the file: the one line that sets it is written here, before the file, and every module of the library that
 * compiles arithmetic.wgsl takes its text from `arithmetic()` (a module made from the file alone does not compile). It
 * is a const of the module's text, never an override or a uniform, so a compiler sees it and drops the other arm. */

import file from './arithmetic.wgsl?raw'

/** How the fused steps are made: 'card', the card's own fma (a true fma on every card measured so far); 'exact',
 * fmaExact (the fused value on every card that rounds each + - * to nearest, at about 30 operations a step). */
export type Fused = 'card' | 'exact'

/** THE DEFAULT: the card's own fma. An exact build is this one line made 'exact'. */
export const FUSED: Fused = 'card'

let asked: Fused | undefined

/** (diagnostic) The mode for the rest of the session, asked before the session's first module is made (the worker's
 * diagnostic ask, src/stream/worker.ts; the harness's `askFused`); undefined goes back to the default. No text of the
 * library is joined at import, so every module of the session takes this mode (tests/wgsl/modes.test.ts). */
export const askFused = (mode?: Fused) => { asked = mode }

/** The session's mode: the one asked, else the default. */
export const fusedMode = (): Fused => asked ?? FUSED

/** The switch's one line for a mode. */
export const fusedLine = (mode: Fused) => `const FUSED_BY_CARD: bool = ${mode === 'card' ? 'true' : 'false'};`

/** arithmetic.wgsl's text as a module joins it: the switch's line, then the file (`text`: the file's text, or a test's
 * planted copy of it). */
export const arithmetic = (mode: Fused = fusedMode(), text: string = file) => `${fusedLine(mode)}\n${text}`
