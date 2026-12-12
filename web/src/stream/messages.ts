/** The conversion performed by the host's actual video surface. The measurements and the gate always use
 * the original planes and the reference matrix. This choice affects only the final display pass. */
export type DisplayColour = 'bt709' | 'bt601' | 'bt601-truncated'

export type Swatch = { type: 'swatch', time: number, depth: 8 | 10, width: number, height: number, codes: Uint16Array<ArrayBuffer> }

/** The parts of @banou/media-player's PlaybackOutput used by Cadence. Buffers always belong to the caller. */
export type PlaybackOutput =
  | { type: 'init', data: ArrayBuffer }
  | { type: 'run', pts: number, from: number }
  | { type: 'fragment', data: ArrayBuffer }
  | { type: 'end' }

/** Shot positions are in seconds on the video element's clock. A decision is available only after the cut
 * that ends the shot or the end of the stream. Playback can still keep the original if a picture arrives late. */
export type CadenceEvent =
  | { type: 'ready', decoder: 'webcodecs' | 'wasm' }
  | { type: 'original', reason: string }
  | {
    type: 'shot', start: number, end: number, converted: boolean, reason: string,
    /** Number of planned outputs, and the zero-based positions left original within this shot. */
    outputs: number, held: number, heldOutputs: number[],
  }

/** Auto holds individual damaged pictures. Strict holds the entire affected shot. Original keeps analysing
 * for comparison while showing only the host video. */
export type CadenceMode = 'auto' | 'strict' | 'original'

export type Clock = { type: 'clock', epoch: number, time: number, playing: boolean, rate: number, mode: CadenceMode, colour?: DisplayColour }
export type Input =
  | { type: 'start', init: ArrayBuffer, pts: number, from: number, zero?: number, decoderUrl?: string }
  | { type: 'fragment', data: ArrayBuffer }
  | { type: 'end' }
  | Clock

/** Only a boundary between consecutive checked drawings may use the video's presentation report. */
export type Edge = { pts: number, side: 'first' | 'last' }
export type Picture = {
  type: 'picture', epoch: number, from: number, to: number, edge?: Edge, image: ImageBitmap
  /** The unpredicted media clock must have reached the start of this uninterrupted run of checked pictures. */
  notBefore: number
}
export type Output = CadenceEvent | Picture | Swatch | { type: 'received', bytes: number } | { type: 'origin', time: number }
