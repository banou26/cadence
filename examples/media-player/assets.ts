import jassubWorkerUrl from 'jassub/dist/worker/worker.js?worker&url'
import jassubWasmUrl from 'jassub/dist/wasm/jassub-worker-modern.wasm?no-inline&url'
import jassubWasmWorkerUrl from 'jassub/dist/wasm/jassub-worker-modern.js?no-inline&url'
import jassubLegacyWasmUrl from 'jassub/dist/wasm/jassub-worker.wasm?no-inline&url'
import jassubLegacyWasmWorkerUrl from 'jassub/dist/wasm/jassub-worker.js?no-inline&url'
import defaultFontUrl from 'jassub/dist/default.woff2?no-inline&url'
import cjkFontUrl from '@banou/media-player/noto-sans-jp.otf?no-inline&url'
import bundledDecoderUrl from '@banou/media-player/cadence-video.wasm?no-inline&url'
import normalizerWorkletUrl from '@banou/media-player/volume-normalizer-worklet.js?no-inline&url'

export const playerAssets = {
  publicPath: new URL('./', document.baseURI).href,
  libavWorkerUrl: new URL('libav-worker.js', document.baseURI).href,
  jassubWorkerUrl, jassubWasmUrl, jassubWasmWorkerUrl, jassubLegacyWasmUrl, jassubLegacyWasmWorkerUrl,
  defaultFontUrl, cjkFontUrl, normalizerWorkletUrl,
}

const optional = import.meta.glob<string>('./packages/cadence-video.wasm', { eager: true, query: '?no-inline&url', import: 'default' })
export const decoderUrl = optional['./packages/cadence-video.wasm'] ?? bundledDecoderUrl
