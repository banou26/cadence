// Usage: GPU=1 SIDE=720 FLIP=1 node --import tsx tests/reference/street-seg-infer.ts <out name> [first] [last]
// Runs the pretrained anime character segmenter (skytnt anime-seg ISNet, isnetis.onnx, the environment of
// tests/reference/novel-seg-infer.ts in work/reference/market-pan/novel/seg/env) on street-busy's cached frames, over
// square tiles of SIDE px covering the whole frame and overlapping by half, and writes f<t>.mean.bin (the tiles' mean,
// one byte a pixel, 0 to 255) into work/reference/street-busy/seg/<out name>/. FLIP=1 averages each tile with its mirror.
// SIDE=1080 is one row of tiles. GPU=1 needs LD_LIBRARY_PATH=<env>/cuda/lib:/run/opengl-driver/lib.
import { createRequire } from 'node:module'
import { mkdirSync, writeFileSync } from 'node:fs'
import { CV_32FC1, CV_32FC3, INTER_AREA, INTER_LINEAR, Mat, initOpenCV, matFromArray, resize } from '@banou/opencv-wasm'
import { H, W, readRgba, root, streetDir } from './street-common.ts'

const envDir = `${root}work/reference/market-pan/novel/seg/env`
const ort = createRequire(`${envDir}/package.json`)('onnxruntime-node')
await initOpenCV()
const [name = 'isnet720', firstText = '0', lastText = '99'] = process.argv.slice(2)
const side = Number(process.env.SIDE ?? 720), flip = process.env.FLIP === '1', S = 1024, out = `${streetDir}/seg/${name}`
mkdirSync(out, { recursive: true })
const session = await ort.InferenceSession.create(`${envDir}/isnetis.onnx`,
  { intraOpNumThreads: 6, executionProviders: process.env.GPU === '1' ? [{ name: 'cuda', deviceId: 0 }, 'cpu'] : ['cpu'] })

const resized = (data: Float32Array, w: number, h: number, channels: 1 | 3, ow: number, oh: number) => {
  if (w === ow && h === oh) return data
  using m = matFromArray(h, w, channels === 3 ? CV_32FC3 : CV_32FC1, data), r = new Mat()
  resize(m, r, { width: ow, height: oh }, 0, 0, ow < w ? INTER_AREA : INTER_LINEAR)
  return r.data32F.slice()
}
/** The model on a w x h RGB crop (0..1), letterboxed into its square input; the mask back at w x h. */
const run = async (crop: Float32Array, w: number, h: number, mirror: boolean) => {
  const scale = S / Math.max(w, h), sw = Math.round(w * scale), sh = Math.round(h * scale), px = (S - sw) >> 1, py = (S - sh) >> 1
  const small = resized(crop, w, h, 3, sw, sh), input = new Float32Array(3 * S * S)
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
    const from = (y * sw + (mirror ? sw - 1 - x : x)) * 3
    for (let c = 0; c < 3; c++) input[c * S * S + (y + py) * S + x + px] = small[from + c]
  }
  const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, S, S]) })
  const mask: Float32Array = result[session.outputNames[0]].data, cut = new Float32Array(sw * sh)
  for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) cut[y * sw + x] = mask[(y + py) * S + (mirror ? sw - 1 - x : x) + px]
  return resized(cut, sw, sh, 1, w, h)
}
/** Tile starts over [0, limit): tiles of `size` overlapping by half, the last flush with the end. */
const starts = (limit: number, size: number) => {
  if (limit <= size) return [0]
  const n = Math.ceil((limit - size) / (size / 2)) + 1
  return Array.from({ length: n }, (_, i) => Math.round(i * (limit - size) / (n - 1)))
}
for (let t = Number(firstText); t <= Number(lastText); t++) {
  const raw = readRgba(t), began = performance.now(), sum = new Float32Array(W * H), hits = new Uint16Array(W * H)
  let tiles = 0
  for (const y0 of starts(H, Math.min(side, H))) for (const x0 of starts(W, Math.min(side, W))) {
    const w = Math.min(side, W - x0), h = Math.min(side, H - y0), crop = new Float32Array(w * h * 3)
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) crop[(y * w + x) * 3 + c] = raw[((y0 + y) * W + x0 + x) * 4 + c] / 255
    let m = await run(crop, w, h, false)
    if (flip) { const n = await run(crop, w, h, true); m = m.map((v, k) => (v + n[k]) / 2) }
    tiles++
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const p = (y0 + y) * W + x0 + x; sum[p] += m[y * w + x]; hits[p]++ }
  }
  writeFileSync(`${out}/f${t}.mean.bin`, Uint8Array.from(sum, (v, p) => Math.max(0, Math.min(255, Math.round(255 * v / Math.max(1, hits[p]))))))
  console.log(`${name} f${t} ${tiles} tiles ${(performance.now() - began).toFixed(0)} ms`)
}
