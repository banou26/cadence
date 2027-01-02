/** Pictures a second made from 24 drawings. */
export const CADENCE_PICTURE_RATES = Object.freeze([30, 36, 40, 48, 60, 120] as const)
export type CadencePictureRate = typeof CADENCE_PICTURE_RATES[number]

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
    outputs: number, held: number, heldOutputs: number[], effectivePictureRate?: CadencePictureRate,
  }

export type CadenceCheck = 'edge' | 'blob' | 'stuck' | 'torn' | 'carried' | 'dragged'
/** Skip just the flagged picture, leave the shot original, or keep the interpolation despite the warning. */
export type CadenceAction = 'skip' | 'shot' | 'keep'
/** Omitted checks use skip. Fast reports blob, carried and dragged. The reference worker also checks
 * edge, stuck and torn. Percentages from 0 to 100 are inclusive. Omit them for the conservative defaults. */
export type CadenceChecks = Readonly<Partial<Record<CadenceCheck, CadenceAction>> & {
  /** Reference worker only. Edge depth in pixels, from 1 to 32, default 16. */
  edgeDepth?: number
  fallback?: boolean
  /** Percent of in-between pictures allowed to be held before falling back. Default 50. */
  heldPercent?: number
  /** Unsupported pixels allowed on one frame. Replaces the local blob test only when specified. */
  frameErrorPercent?: number
  /** Mean unsupported pixels across the shot, in percent. Default 1. */
  shotErrorPercent?: number
  /** Reference worker only. Reversed motions allowed among measured motions, in percent. Default 10. */
  reversedPercent?: number
  /** Reference worker only. Check individual reversals even when the shot average passes. Default true. */
  dragEverywhere?: boolean
  /** Allow a whole-image attempt despite this much independent motion, in percent. It replaces Auto's limit (3%, or 0.5%
   * in a small video). Raising this limit may move drawings that should stay still. */
  independentPercent?: number
}>

/** Auto holds individual damaged pictures. Strict holds the entire affected shot. Keep allows independent
 * motion and flagged pictures on a verified camera move, which can show artifacts. Original keeps analysing
 * for comparison while showing only the host video. */
export type CadenceMode = 'auto' | 'strict' | 'original' | 'keep' | CadenceChecks

/** Motion blur along the camera's path while the shutter is open. Defaults to off. */
export type CadenceMotionBlur = 'off' | 'light' | 'sphinx30'

/** An eligible shot in the current buffer under the selected checks. Times use the video element's clock.
 * Held indices start at zero within this shot. An omitted effective rate means 60. */
export type CadencePlan = Readonly<{ start: number, end: number, outputs: number, heldOutputs: readonly number[], piece?: number, effectivePictureRate?: CadencePictureRate }>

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
  /** Motion blur mode for newly drawn pictures. */
  motionBlur?: CadenceMotionBlur,
  /** Use overlapping sections after 48 source frames with Fast or 360 with the reference worker. */
  pieces?: boolean,
  /** First frame of the shot the page has actually shown in this epoch. */
  joined?: number,
  /** The page needs continuous coverage again before resuming the joined shot. */
  recovering?: boolean,
  /** The page tells the drawings of the video by their pixels, so it can enter a shot only at a picture without motion blur. */
  compares?: boolean,
  /** Latest colour sample the page has considered, including a grey it no longer needs. */
  sampledThrough?: number,
  colour?: DisplayColour, measuringColour?: boolean, sampleColour?: boolean, revision: number, background?: boolean, ended?: boolean,
}
export type Input =
  | ({ type: 'give-end', packed?: boolean } & BufferedEnd)
  | { type: 'restore-end', samples: Sample[] }
  | { type: 'start', init: ArrayBuffer, pts: number, from: number, zero?: number, decoderUrl?: string, pictureRate?: CadencePictureRate }
  | { type: 'picture-rate', pictureRate: CadencePictureRate }
  | { type: 'fragment', data: ArrayBuffer }
  /** Diagnostic confirmation of the plans after the final buffered searches. */
  | { type: 'end', confirm?: true }
  | { type: 'surface', time: number, frame: VideoFrame }
  | Clock

export type Picture = {
  /** `from` and `to` bound the picture's own part of its drawing's time. */
  type: 'picture', epoch: number, from: number, to: number, image: ImageBitmap
  /** Rate of this picture, 60 when omitted. A queued picture can outlive the request that made it. */
  pictureRate?: CadencePictureRate
  /** The page shows it from `at` on, once its turn comes, and drops it at `until`. */
  at: number, until: number
  /** A verified drawing shown unmoved during a planned hold. */
  sourceOnly?: boolean
  /** The last on-canvas hold must have ended on the video clock or its confirmed surface. */
  holdEnd?: number
  /** The unpredicted media clock must have reached the start of this uninterrupted run of checked pictures. */
  notBefore: number
  /** Only the opening drawing can arrive in time for a direct cut. Otherwise the page
   * needs a matching whole source instant. On a stepped track even a whole instant
   * can move. Only a sharp, unmoved one can stand in for a copy of that same drawing.
   * Blur permits a timestamp match but excludes the picture from pixel comparison. */
  join: { shot: number, pts: number | null, cut?: number, unmoved?: true, blurred?: true }
}
/** A DIAGNOSTIC, NOT A STABLE INTERFACE: it may change or go in any release. Sent to the worker before its first
 * message, it asks for the stage tap (src/stages.ts) and the adapter the analysis opens. Without it the worker
 * opens the default adapter and posts no diagnostic. A low-power scan can request the default
 * adapter for display to keep shared video textures on the presenting device. */
export type DiagnosticAsk = {
  type: 'diagnostic-stages', on: boolean, power?: 'default' | 'low-power', displayPower?: 'default',
}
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
  /** Found while the packets were read, so a new worker finds it too. After any other failure one may do better. */
  | { type: 'original', reason: string, final: true }
  | Diagnostic
  | { type: 'saved-end', samples: Sample[] }
  | { type: 'surface', time: number, grid?: Uint8ClampedArray<ArrayBuffer> }
  | { type: 'plans', revision: number, plans: CadencePlan[], decisions: CadenceDecision[], settled?: true }
