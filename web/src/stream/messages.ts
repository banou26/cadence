/** The conversion performed by the host's actual video surface. The measurements and the gate always use
 * the original planes and the reference matrix. This choice affects only the final display pass. */
export type DisplayColour = 'bt709' | 'bt601' | 'bt601-truncated' | 'bt709-srgb' | 'bt709-srgb-truncated'

export type Swatch = {
  type: 'swatch', time: number, depth: 8 | 10, width: number, height: number,
  codes: Uint16Array<ArrayBuffer>, neutral?: boolean,
  matrix?: 'bt709' | 'bt601',
}

/** A final range of this source that survived a backwards seek, on the media clock. */
export type BufferedEnd = { from: number, to: number }

/** The parts of @banou/media-player's PlaybackOutput used by Cadence. Buffers always belong to the caller. */
export type PlaybackOutput =
  | { type: 'init', data: ArrayBuffer }
  | { type: 'run', pts: number, from: number, bufferedEnd?: BufferedEnd }
  | ({ type: 'buffered-end' } & BufferedEnd)
  | { type: 'fragment', data: ArrayBuffer }
  | { type: 'end' }

/** Times use the video clock. A long shot can emit one event per completed core before the next cut.
 * The reported output indices exclude its analysis margins. A later join can add holds to the live plan. */
export type CadenceEvent =
  | { type: 'ready', decoder: 'webcodecs' | 'wasm' }
  | { type: 'original', reason: string }
  | {
    type: 'shot', start: number, end: number, converted: boolean, reason: string,
    piece?: { index: number, final: boolean, shotStart: number },
    /** Number of planned outputs, and the zero-based positions left original within this shot. */
    outputs: number, held: number, heldOutputs: number[],
  }

export type CadenceCheck = 'edge' | 'blob' | 'stuck' | 'torn' | 'carried' | 'dragged'
/** Skip just the flagged picture, leave the shot original, or keep the interpolation despite the warning. */
export type CadenceAction = 'skip' | 'shot' | 'keep'
/** Omitted checks use skip. Edge depth is in pixels, from 1 to 32. Percentages from 0 to 100
 * are inclusive. Omit them for the conservative defaults. */
export type CadenceChecks = Readonly<Partial<Record<CadenceCheck, CadenceAction>> & {
  edgeDepth?: number, fallback?: boolean
  /** Percent of in-between pictures allowed to be held before falling back. Default 50. */
  heldPercent?: number
  /** Unsupported pixels allowed on one frame. Replaces the local blob test only when specified. */
  frameErrorPercent?: number
  /** Mean unsupported pixels across the shot, in percent. Default 1. */
  shotErrorPercent?: number
  /** Reversed motions allowed among measured motions, in percent. Default 10. */
  reversedPercent?: number
  /** Check individual reversals even when the shot average passes. */
  dragEverywhere?: boolean
  /** Allow a whole-image attempt despite this much independent motion, in percent. It replaces Auto's limit (3%, or 0.5%
   * in a small video), and lets through a shot whose still graphic, such as credits, cannot be kept in place, also when it
   * is lower. Raising this limit can trigger checks on buffered shots and move drawings that should stay still. */
  independentPercent?: number
}>

/** Auto holds individual damaged pictures. Strict holds the entire affected shot. Keep allows independent
 * motion and flagged pictures on a verified camera move, which can show artifacts. Original keeps analysing
 * for comparison while showing only the host video. */
export type CadenceMode = 'auto' | 'strict' | 'original' | 'keep' | CadenceChecks

/** An eligible shot in the current buffer under the selected checks. Times use the video element's clock.
 * Held indices start at zero within this shot. */
export type CadencePlan = Readonly<{ start: number, end: number, outputs: number, heldOutputs: readonly number[], piece?: number }>

/** A completed decision for the selected mode, including shots left original. Times are media seconds.
 * Independent motion is the largest measured share that disagrees with the camera. A positive decision
 * can precede presentation. Only stats().visible reports that the canvas is on screen. */
export type CadenceDecision = Readonly<{
  start: number, end: number, converted: boolean, reason: string, independentPercent?: number, piece?: number,
}>

export type Sample = { time: number, key: boolean, open?: boolean, data: Uint8Array<ArrayBuffer> }

export type Clock = {
  type: 'clock', epoch: number, time: number, playing: boolean, rate: number, mode: CadenceMode,
  /** A paused video ready for playback. A stall or seek cannot request preparation. */
  paused?: boolean,
  /** Target lead for finished pictures, in milliseconds at normal speed. */
  bufferMs?: number,
  /** Enable overlapping analysis windows for complete shots longer than 360 frames. */
  pieces?: boolean,
  /** First frame of the shot the page has actually shown in this epoch. */
  joined?: number,
  /** The page needs continuous coverage again before resuming the joined shot. */
  recovering?: boolean,
  colour?: DisplayColour, measuringColour?: boolean, sampleColour?: boolean, revision: number, background?: boolean, ended?: boolean,
}
export type Input =
  | ({ type: 'give-end' } & BufferedEnd)
  | { type: 'restore-end', samples: Sample[] }
  | { type: 'start', init: ArrayBuffer, pts: number, from: number, zero?: number, decoderUrl?: string }
  | { type: 'fragment', data: ArrayBuffer }
  | { type: 'end' }
  | { type: 'surface', time: number, frame: VideoFrame }
  | Clock

/** Only a boundary between consecutive checked drawings may use the video's presentation report. */
export type Edge = { pts: number, side: 'first' | 'last' }
export type Picture = {
  type: 'picture', epoch: number, from: number, to: number, edge?: Edge, image: ImageBitmap
  /** A verified drawing shown unmoved during a planned hold. */
  sourceOnly?: boolean
  /** The last on-canvas hold must have ended on the video clock or its confirmed surface. */
  holdEnd?: number
  /** The unpredicted media clock must have reached the start of this uninterrupted run of checked pictures. */
  notBefore: number
  /** Only the opening drawing can arrive in time for a direct cut. Otherwise the page
   * needs a matching whole source instant. On a stepped track even a whole instant
   * can move. Only an unmoved one can stand in for a copy of that same drawing. */
  join: { shot: number, pts: number | null, cut?: number, unmoved?: true }
}
/** A DIAGNOSTIC, NOT A STABLE INTERFACE: it may change or go in any release. Sent to the worker before its first
 * message, it asks for the stage tap (src/stages.ts) and the adapter the analysis opens. Without it the worker
 * opens the default adapter and posts no diagnostic. (pin1, step 5b) `fused`: the mode of arithmetic.wgsl's switch for
 * the session (src/wgsl/arithmetic.ts), 'exact' for fmaExact in place of the card's own fma; absent, the default. */
export type DiagnosticAsk = { type: 'diagnostic-stages', on: boolean, power?: 'default' | 'low-power', fused?: 'card' | 'exact' }
/** A diagnostic: a stage of a shot's analysis, `seq` its order, `text` the canonical text of its value and `hash`
 * that text's SHA-256. */
export type DiagnosticStage = { type: 'diagnostic-stage', seq: number, stage: string, hash: string, text: string, at: number }
/** A diagnostic: one GPU submit of the link card or of the evidence, `ms` on the GPU's clock or the wall as `clock`
 * says, `after` the last stage posted before it. */
export type DiagnosticSubmit = {
  type: 'diagnostic-submit', seq: number, after: number, at: number, where: 'card' | 'evidence', kind: string,
  size: Record<string, number>, ms: number, clock: 'gpu' | 'wall', est?: number,
}
export type Diagnostic = DiagnosticStage | DiagnosticSubmit

export type Output = CadenceEvent | Picture | Swatch | { type: 'received', bytes: number } | { type: 'origin', time: number }
  | Diagnostic
  | { type: 'saved-end', samples: Sample[] }
  | { type: 'surface', time: number, grid?: Uint8ClampedArray<ArrayBuffer> }
  | { type: 'plans', revision: number, plans: CadencePlan[], decisions: CadenceDecision[] }
