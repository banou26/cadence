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
  | { type: 'shot', start: number, end: number, converted: boolean, reason: string, held: number }

export type Clock = { type: 'clock', epoch: number, time: number, playing: boolean, rate: number }
export type Input =
  | { type: 'start', init: ArrayBuffer, pts: number, from: number, decoderUrl?: string }
  | { type: 'fragment', data: ArrayBuffer }
  | { type: 'end' }
  | Clock

export type Picture = { type: 'picture', epoch: number, from: number, to: number, image: ImageBitmap }
export type Output = CadenceEvent | Picture | { type: 'received', bytes: number }
